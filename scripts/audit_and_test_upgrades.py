import os
import sys
import re
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    load_history,
    build_futures_dataset,
    apply_derived_features,
    safe_eval_condition,
    calc_futures_trade_pnl,
    send_telegram_text
)
from quant_upgrades import calc_parkinson_range_pts

MC_PERMUTATIONS = 5000
MC_BOOTSTRAPS = 5000
MC_JITTER_RUNS = 500
BLOCK_LEN_TRADES = 3


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    if gl > 1e-9:
        return round(gw / gl, 2)
    return 9.99 if gw > 0 else 0.0


def _circular_block_bootstrap_mdd(eq_arr, block_len, n_iter, target_len, rng):
    n = len(eq_arr)
    if n < 3:
        return 0.0, 0.0, 0.0
    b = max(1, min(block_len, n))
    n_blocks = int(np.ceil(target_len / float(b)))
    starts = rng.integers(0, n, size=(n_iter, n_blocks))
    offsets = np.arange(b)[None, None, :]
    idx = ((starts[:, :, None] + offsets) % n).reshape(n_iter, -1)[:, :target_len]

    paths = eq_arr[idx]
    cum = np.cumsum(paths, axis=1)
    with_zero = np.hstack([np.zeros((n_iter, 1)), cum])
    peaks = np.maximum.accumulate(with_zero, axis=1)
    mdds = np.max(peaks - with_zero, axis=1)

    return (
        round(float(np.percentile(mdds, 95)), 2),
        round(float(np.percentile(mdds, 99)), 2),
        round(float((cum[:, -1] > 0.0).mean() * 100.0), 1)
    )


def _apply_non_overlapping_cooldown(mask_series, hold_days):
    """實盤不疊倉過濾：一旦觸發抱 N 日部位，持倉期間內的新訊號不重複疊加口數"""
    arr = np.asarray(mask_series, dtype=bool).copy()
    if hold_days <= 1:
        return arr
    next_free_idx = 0
    for i in range(len(arr)):
        if arr[i]:
            if i < next_free_idx:
                arr[i] = False
            else:
                next_free_idx = i + int(hold_days)
    return arr


def _shift_expr_thresholds(expr, work_df, mode="tight", scale=1.0):
    """自動對條件式中的連續數值門檻做 ±15% 鄰域微調（保留 == 0/1 類別旗標與欄位對比）"""
    pattern = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)")

    def _repl(m):
        col, op, val_s = m.group(1), m.group(2), m.group(3)
        if col not in work_df.columns:
            return m.group(0)
        ser = pd.to_numeric(work_df[col], errors="coerce").dropna()
        if ser.nunique() <= 5:
            return m.group(0)
        val = float(val_s)
        std_c = float(ser.std(ddof=1) or 1.0)
        delta = max(abs(val) * 0.15, std_c * 0.08) * scale
        if mode == "tight":
            new_v = (val + delta) if op in (">", ">=") else (val - delta)
        else:
            new_v = (val - delta) if op in (">", ">=") else (val + delta)
        return f"{col} {op} {new_v:.4f}"

    return pattern.sub(_repl, expr)


def _extract_continuous_cols_in_expr(expr, work_df):
    tokens = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", expr))
    noisy = []
    for t in sorted(tokens):
        if t in work_df.columns and t != "date":
            ser = pd.to_numeric(work_df[t], errors="coerce").dropna()
            if len(ser) > 20 and ser.nunique() > 5:
                noisy.append(t)
    return noisy


def run_candidate_5_gate_trial(
    label,
    expr,
    pool_df,
    hold_d,
    use_park,
    sl_mult,
    sl_cap,
    non_overlap,
    risk_pct,
    rng
):
    pts_col = f"fwd_{hold_d}d_dayopen_pts"
    w = pool_df.dropna(subset=[pts_col]).sort_values("date").reset_index(drop=True).copy()
    if w.empty:
        return f"• {label}：無有效樣本", None

    vol_col = "park5_pts" if use_park else "atr3_pts"

    def _compute_r_series(mult_v, cost_p):
        sl_s = (w[vol_col] * mult_v).clip(lower=80.0, upper=sl_cap)
        pts_s = calc_futures_trade_pnl(
            w, hold_d, is_long=True, dyn_sl_series=sl_s,
            use_intraday=False, use_day_open=True, cost_pts=cost_p, use_trailing=True
        )
        return pts_s.to_numpy(dtype=float) / sl_s.to_numpy(dtype=float), pts_s.to_numpy(dtype=float)

    w["r6"], w["pts6"] = _compute_r_series(sl_mult, 6.0)
    w["r12"], _ = _compute_r_series(sl_mult, 12.0)
    w["r6_slt"], _ = _compute_r_series(sl_mult * 0.85, 6.0)
    w["r6_sll"], _ = _compute_r_series(sl_mult * 1.15, 6.0)

    raw_mask = safe_eval_condition(w, expr).to_numpy(dtype=bool)
    mask_b = _apply_non_overlapping_cooldown(raw_mask, hold_d) if non_overlap else raw_mask
    sub_b = w[mask_b].copy()
    n_tr = len(sub_b)
    if n_tr < 15:
        return f"• <b>{label}</b>：樣本過少 ({n_tr}筆 < 15筆)", None

    r_arr = sub_b["r6"].to_numpy(dtype=float)
    s_arr = sub_b["r12"].to_numpy(dtype=float)
    eq_arr = r_arr * risk_pct

    base_pf = _calc_pf(r_arr)
    base_wr = round(float((r_arr > 0).mean() * 100.0), 1)
    avg_pts = round(float(sub_b["pts6"].mean()), 1)
    cum_eq = np.insert(np.cumsum(eq_arr), 0, 0.0)
    act_mdd = round(float(np.max(np.maximum.accumulate(cum_eq) - cum_eq)), 2)

    # G1: 時序盲測 (60/40) + 3分段存活
    sp = max(4, int(n_tr * 0.60))
    r_is, r_oos = r_arr[:sp], r_arr[sp:]
    pf_oos = _calc_pf(r_oos)
    pos_terc = sum(1 for tc in np.array_split(r_arr, 3) if len(tc) > 0 and float(tc.sum()) > 0.0)
    g1_ok = (float(r_is.sum()) > 0.0) and (float(r_oos.sum()) > 0.0) and (pf_oos >= 1.15) and (pos_terc >= 2)

    # G2: 剃除前 5% (至少2筆) 暴利單 + 雙倍滑價 (12點)
    k_cut = max(2, int(np.ceil(n_tr * 0.05)))
    cens_r = np.sort(r_arr)[:-k_cut]
    pf_ex = _calc_pf(cens_r)
    pf_2x = _calc_pf(s_arr)
    g2_ok = (float(cens_r.sum()) > 0.0) and (pf_ex >= 1.05) and (float(s_arr.sum()) > 0.0) and (pf_2x >= 1.10)

    # G3: 2D 參數高原 (訊號門檻 tight/loose × 停損寬度 tight/loose)
    t_expr = _shift_expr_thresholds(expr, w, mode="tight", scale=1.0)
    l_expr = _shift_expr_thresholds(expr, w, mode="loose", scale=1.0)
    mt = safe_eval_condition(w, t_expr).to_numpy(dtype=bool)
    if int(mt.sum()) < 8:
        t_expr = _shift_expr_thresholds(expr, w, mode="tight", scale=0.5)
        mt = safe_eval_condition(w, t_expr).to_numpy(dtype=bool)
    ml = safe_eval_condition(w, l_expr).to_numpy(dtype=bool)
    if non_overlap:
        mt = _apply_non_overlapping_cooldown(mt, hold_d)
        ml = _apply_non_overlapping_cooldown(ml, hold_d)

    p_list = [w[mt]["r6"].to_numpy(), w[ml]["r6"].to_numpy(), sub_b["r6_slt"].to_numpy(), sub_b["r6_sll"].to_numpy()]
    p_pfs = [_calc_pf(x) for x in p_list if len(x) >= 5]
    med_ppf = round(float(np.median(p_pfs)), 2) if p_pfs else 0.0
    min_ppf = round(float(np.min(p_pfs)), 2) if p_pfs else 0.0
    g3_ok = (len(p_pfs) == 4) and all(x > 1.0 for x in p_pfs) and (med_ppf >= 1.15)

    # G4: 蒙地卡羅 I — 5,000 次同持倉天數、同風控隨機進場置換
    pool_r = w["r6"].to_numpy(dtype=float)
    obs_tot = float(r_arr.sum())
    rand_tots = np.empty(MC_PERMUTATIONS, dtype=float)
    for i in range(MC_PERMUTATIONS):
        rand_tots[i] = float(rng.choice(pool_r, size=n_tr, replace=False).sum())
    p_val = round(float((np.sum(rand_tots >= obs_tot) + 1) / (MC_PERMUTATIONS + 1)), 4)
    g4_ok = (p_val <= 0.05)

    # G5: 蒙地卡羅 II & III — 5,000 次區塊重抽回撤 + 500 次特徵雜訊微擾
    mc95_mdd, mc99_mdd, pos_rate = _circular_block_bootstrap_mdd(
        eq_arr, block_len=BLOCK_LEN_TRADES, n_iter=MC_BOOTSTRAPS, target_len=len(eq_arr), rng=rng
    )
    noisy_cols = _extract_continuous_cols_in_expr(expr, w)
    stds = {c: float(w[c].std(ddof=1) or 1e-6) * 0.08 for c in noisy_cols}
    jit_pfs = []
    for _ in range(MC_JITTER_RUNS):
        w_noisy = w.copy()
        for c in noisy_cols:
            w_noisy[c] = w[c].to_numpy(dtype=float) + rng.normal(0.0, stds[c], size=len(w))
        mj = safe_eval_condition(w_noisy, expr).to_numpy(dtype=bool)
        if non_overlap:
            mj = _apply_non_overlapping_cooldown(mj, hold_d)
        jit_pfs.append(_calc_pf(w["r6"].to_numpy()[mj]) if np.any(mj) else 0.0)
    jit_p05 = round(float(np.percentile(jit_pfs, 5)), 2) if jit_pfs else 0.0
    g5_ok = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (pos_rate >= 90.0) and (jit_p05 >= 1.05)

    gates = [g1_ok, g2_ok, g3_ok, g4_ok, g5_ok]
    g_cnt = int(sum(gates))
    if g_cnt == 5:
        badge = "🏆 5/5 達標可升格主力"
    elif g_cnt == 4 and g4_ok:
        badge = "✅ 4/5 準主力(G4顯著・可升B級)"
    elif g_cnt == 4:
        badge = "🟡 4/5 邊緣(G4隨機檢定未過)"
    else:
        badge = f"❌ {g_cnt}/5 維持候補不升格"

    txt = (
        f"• <b>{label}</b>｜<b>{badge}</b>\n"
        f"  ├ {n_tr}筆｜勝率 {base_wr}%｜均 <b>{avg_pts:+.1f}點</b>｜R-PF <b>{base_pf}</b>｜實測淨值MDD -{act_mdd}%\n"
        f"  ├ G1時序({'✅' if g1_ok else '❌'} OOS-PF {pf_oos}/分段{pos_terc}/3)｜"
        f"G2去極值&2x滑價({'✅' if g2_ok else '❌'} 去Top{k_cut} {pf_ex}/12點成本 {pf_2x})\n"
        f"  ├ G3高原({'✅' if g3_ok else '❌'} 中位 {med_ppf}/最差 {min_ppf})｜"
        f"G4隨機置換MC({'✅' if g4_ok else '❌'} p={p_val:.4f})\n"
        f"  └ G5區塊&雜訊MC({'✅' if g5_ok else '❌'} MC95 -{mc95_mdd}%/勝徑{pos_rate}%/雜訊P05 {jit_p05})"
    )
    return txt, {"label": label, "expr": expr, "hold_d": hold_d, "gates": g_cnt, "g4_ok": g4_ok, "pf": base_pf, "p": p_val}


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261221)

    history = load_history()
    cand_item = next(
        (x for x in history.get("experiments", []) if "法人雙作多" in str(x.get("name", ""))),
        None
    )

    if cand_item and cand_item.get("pandas_expr"):
        c_name = str(cand_item.get("name"))
        base_expr = str(cand_item["pandas_expr"]).strip()
        base_derived = cand_item.get("derived_features", [])
        base_hold = int(cand_item.get("hold_days", 3) or 3)
        if base_hold not in (1, 3, 5):
            base_hold = 3
    else:
        c_name = "法人雙作多預設基準"
        base_expr = "(foreign_yi > 0) & (trust_yi > 0) & (bias_ma20 > 0)"
        base_derived = []
        base_hold = 3

    df_raw, _ = build_futures_dataset(start_5y, today_str)
    if df_raw.empty:
        print("⚠️ 無法載入台指 5 年日 K 資料。")
        return

    df_raw = df_raw.sort_values("date").reset_index(drop=True)
    work_df, _ = apply_derived_features(df_raw, base_derived, group_col=None)
    work_df["above_ma60"] = (work_df["close"] > work_df["ma60"]).astype(int)

    # 計算截至當日收盤之 5 日 Parkinson 波動點數（供隔日 08:45 進場無偷看使用）
    hi_a = work_df["max"].to_numpy(dtype=float)
    lo_a = work_df["min"].to_numpy(dtype=float)
    cl_a = work_df["close"].to_numpy(dtype=float)
    p5_list = [
        calc_parkinson_range_pts(hi_a[max(0, i - 4):i + 1], lo_a[max(0, i - 4):i + 1], cl_a[max(0, i - 4):i + 1], window=5)
        if i >= 4 else np.nan
        for i in range(len(work_df))
    ]
    work_df["park5_pts"] = pd.Series(p5_list, index=work_df.index).fillna(work_df["atr3_pts"])

    txo_sub = work_df[work_df["txo_pc_bias20"].notna() & work_df["txo_vix_chg"].notna()].copy()

    trials = [
        ("C0a｜候補原版 (抱3日・允許疊倉對照)", f"({base_expr})", work_df, base_hold, False, 0.80, 600.0, False),
        ("C0b｜候補原版 (抱3日・實盤不疊倉)", f"({base_expr})", work_df, base_hold, False, 0.80, 600.0, True),
        ("C1 ｜季線順勢版 (原版＋站上MA60・抱3日不疊倉)", f"({base_expr}) & (above_ma60 == 1)", work_df, base_hold, False, 0.80, 600.0, True),
        ("C2 ｜Parkinson緊縮版 (原版＋MA60＋0.6×Park5上限420・抱3日)", f"({base_expr}) & (above_ma60 == 1)", work_df, base_hold, True, 0.60, 420.0, True),
        ("C3 ｜期權支撐版 (原版＋MA60＋PC乖離>-1.5 & VIX≤0.5・抱3日)", f"({base_expr}) & (above_ma60 == 1) & (txo_pc_bias20 > -1.5) & (txo_vix_chg <= 0.5)", txo_sub, base_hold, True, 0.65, 450.0, True),
        ("C4 ｜隔日快閃版 (原版＋站上MA60・改抱1日不跨多夜)", f"({base_expr}) & (above_ma60 == 1)", work_df, 1, True, 0.60, 450.0, True),
    ]

    lines = [
        f"🔬 <b>【候補策略『{c_name}』調校 ＆ 五關三重蒙地卡羅闖關】</b>（{today_str}）",
        f"📜 原始公式：<code>{base_expr}</code>（原抱 {base_hold} 日｜統一以 B級 0.5% 風險 & 08:45 日盤進場檢驗）",
        "━━━━━━━━━━━━━━━━━━",
    ]

    promotable = []
    for lbl, ex_s, p_df, hd, upk, sm, scap, no_ov in trials:
        txt, meta = run_candidate_5_gate_trial(lbl, ex_s, p_df, hd, upk, sm, scap, no_ov, 0.5, rng)
        lines.append(txt)
        if meta and (lbl != "C0a｜候補原版 (抱3日・允許疊倉對照)") and meta["gates"] >= 4 and meta["g4_ok"]:
            promotable.append(meta)

    lines.append("━━━━━━━━━━━━━━━━━━")
    if promotable:
        promotable.sort(key=lambda x: (x["gates"], x["pf"], -x["p"]), reverse=True)
        best = promotable[0]
        lines.append(
            f"🎯 <b>闖關結論：有達標版本可升格！</b>\n"
            f"最佳實盤不疊倉版為 <b>{best['label']}</b>（通過 <b>{best['gates']}/5 關</b>｜R-PF <b>{best['pf']}</b>｜隨機置換 p={best['p']:.4f}），"
            f"可隨本次調倉直接升格遞補 I5！"
        )
    else:
        lines.append(
            "🛡️ <b>闖關結論：建議維持候補觀察、不硬升格</b>\n"
            "原版與低自由度調校版在實盤不疊倉下尚未同時跨過 G4 同風控隨機置換 (p≤0.05) 與 4/5 關門檻，建議直接鎖定最純粹的『6大認證精銳』！"
        )

    msg = "\n".join(lines)
    print(msg)
    send_telegram_text(msg, label="候補法人雙作多五關調校闖關報告")


if __name__ == "__main__":
    main()
