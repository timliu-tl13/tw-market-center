import os
import sys
import warnings
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    send_telegram_text,
    TX_1M_CACHE_PATH,
    BREADTH_FEAT_CACHE,
)
try:
    from quant_upgrades import calc_parkinson_range_pts
except Exception:
    calc_parkinson_range_pts = None

INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"
MC_PERMS = 5000


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    return round(gw / gl, 2) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)


def _calc_payoff(arr):
    a = np.asarray(arr, dtype=float)
    w, l = a[a > 0], np.abs(a[a < 0])
    return round(float(w.mean() / l.mean()), 2) if (len(w) > 0 and len(l) > 0) else 0.0


def _calc_mdd(arr):
    a = np.asarray(arr, dtype=float)
    if len(a) == 0:
        return 0.0
    a = np.where(np.isfinite(a), a, 0.0)
    cum = np.insert(np.cumsum(a), 0, 0.0)
    return round(float(np.max(np.maximum.accumulate(cum) - cum)), 2)


def _park5_fallback(hi_arr, lo_arr):
    hl = np.log(np.maximum(hi_arr, 1.0) / np.maximum(lo_arr, 1.0))
    sigma = np.sqrt(np.mean(hl ** 2) / (4.0 * np.log(2.0)))
    return float(sigma * hi_arr[-1] * 1.6)


def build_panel(start_5y):
    m1 = pd.read_parquet(TX_1M_CACHE_PATH)
    m1["date"] = m1["date"].astype(str).str.strip().str.replace("/", "-", regex=False).str.slice(0, 10)
    m1["t5"] = m1["time"].astype(str).str.strip().str.slice(0, 5)
    for c in ("open", "max", "min", "close"):
        m1[c] = pd.to_numeric(m1[c], errors="coerce")
    day_m = m1[(m1["close"] > 0) & (m1["date"] >= start_5y) & (m1["t5"] >= "08:45") & (m1["t5"] <= "13:45")].copy()

    if "contract_date" in day_m.columns:
        day_m["c_str"] = day_m["contract_date"].astype(str).str.strip()
        day_m = day_m[~day_m["c_str"].str.contains("/") & (day_m["c_str"].str.len() <= 6)].copy()
        if not day_m.empty and "volume" in day_m.columns:
            day_m["vol_n"] = pd.to_numeric(day_m["volume"], errors="coerce").fillna(0.0)
            dom_c = (
                day_m.groupby(["date", "c_str"])["vol_n"].sum().reset_index()
                .sort_values(["date", "vol_n", "c_str"], ascending=[True, False, True])
                .drop_duplicates("date", keep="first").set_index("date")["c_str"]
            )
            day_m = day_m[day_m["c_str"] == day_m["date"].map(dom_c)].copy()

    day_m = day_m.sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="last").reset_index(drop=True)
    day_ohlc = day_m.groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    day_ohlc = day_ohlc[day_ohlc["cnt"] >= 60].sort_values("date").reset_index(drop=True)

    s15 = day_m[day_m["t5"] <= "09:15"].groupby("date", as_index=False).agg(
        hi15=("max", "max"), lo15=("min", "min"), cl15=("close", "last")
    )
    day_ohlc = day_ohlc.merge(s15, on="date", how="left")

    hi_d, lo_d, cl_d = day_ohlc["d_hi"].to_numpy(float), day_ohlc["d_lo"].to_numpy(float), day_ohlc["d_cl"].to_numpy(float)
    p5_list = []
    for i in range(len(day_ohlc)):
        if i < 4:
            p5_list.append(250.0)
        elif calc_parkinson_range_pts is not None:
            v = calc_parkinson_range_pts(hi_d[i - 4:i + 1], lo_d[i - 4:i + 1], cl_d[i - 4:i + 1], window=5)
            p5_list.append(float(v) if (v and v > 0) else _park5_fallback(hi_d[i - 4:i + 1], lo_d[i - 4:i + 1]))
        else:
            p5_list.append(_park5_fallback(hi_d[i - 4:i + 1], lo_d[i - 4:i + 1]))
    day_ohlc["park5"] = p5_list
    day_ohlc["ma20"] = day_ohlc["d_cl"].rolling(20).mean()
    day_ohlc["bias_ma20"] = (day_ohlc["d_cl"] - day_ohlc["ma20"]) / day_ohlc["ma20"].replace(0, np.nan) * 100.0

    b_df = pd.read_parquet(BREADTH_FEAT_CACHE)
    b_df["date"] = b_df["date"].astype(str).str.slice(0, 10)
    b_keep = [c for c in ("date", "tech_up_ratio", "tech_bk_ratio", "elec_fin_foreign_yi") if c in b_df.columns]
    day_ohlc = day_ohlc.merge(b_df[b_keep].drop_duplicates("date"), on="date", how="left")
    day_ohlc["tech_drain_spread"] = day_ohlc["tech_bk_ratio"] - day_ohlc["tech_up_ratio"]

    if os.path.exists(INTRADAY_FEAT_PATH):
        ibf = pd.read_parquet(INTRADAY_FEAT_PATH)
        ibf["date"] = ibf["date"].astype(str).str.slice(0, 10)
        ib_keep = [c for c in ("date", "tx_gap_pct", "s15_tsmc_ret", "s15_tech_bk", "s15_core_bk") if c in ibf.columns]
        day_ohlc = day_ohlc.merge(ibf[ib_keep].drop_duplicates("date"), on="date", how="left")

    day_1m_dict = {str(d): g[["t5", "open", "max", "min", "close"]].reset_index(drop=True) for d, g in day_m.groupby("date", sort=False)}
    return day_ohlc, day_1m_dict


def sim_short_1m(day_1m_df, sl_pts, be_r=None, tr_trig_r=None, tr_back_r=0.85, tp_r=None):
    sub = day_1m_df[(day_1m_df["t5"] >= "09:16") & (day_1m_df["t5"] <= "13:30")]
    if len(sub) < 20:
        return None
    ops, his, los, cls = sub["open"].to_numpy(float), sub["max"].to_numpy(float), sub["min"].to_numpy(float), sub["close"].to_numpy(float)
    en_p = float(ops[0])
    if en_p <= 0:
        return None
    cur_sl, best_pnl = float(sl_pts), 0.0
    tp_pts = (sl_pts * tp_r) if (tp_r is not None) else 1e9
    raw_pnl = None
    for k in range(len(ops)):
        if k > 0:
            op_pnl = en_p - ops[k]
            if op_pnl <= -cur_sl:
                raw_pnl = op_pnl
                break
            if op_pnl >= tp_pts:
                raw_pnl = op_pnl
                break
        worst_pnl = en_p - his[k]
        peak_bar = en_p - los[k]
        if worst_pnl <= -cur_sl:
            raw_pnl = -cur_sl
            break
        if peak_bar >= tp_pts:
            raw_pnl = tp_pts
            break
        if peak_bar > best_pnl:
            best_pnl = peak_bar
        if be_r is not None and best_pnl >= be_r * sl_pts:
            cur_sl = min(cur_sl, -0.08 * sl_pts)
        if tr_trig_r is not None and best_pnl >= tr_trig_r * sl_pts:
            cur_sl = min(cur_sl, -(best_pnl - tr_back_r * sl_pts))
    if raw_pnl is None:
        raw_pnl = en_p - float(cls[-1])
    return {"sl_pts": sl_pts, "net6": raw_pnl - 6.0, "net12": raw_pnl - 12.0, "r6": (raw_pnl - 6.0) / sl_pts, "r12": (raw_pnl - 12.0) / sl_pts}


def eval_variant(panel, day_1m_dict, mode, drain_thr=0.25, ef_thr=-15.0, sl_mult=0.55, noise_d=None, noise_e=None):
    n = len(panel)
    pool_all = [None] * n
    trades = []
    ov_i2b = 0

    for i in range(20, n - 1):
        sig_row = panel.iloc[i]
        trd_row = panel.iloc[i + 1]
        d_trd = str(trd_row["date"])
        df_1m = day_1m_dict.get(d_trd)
        if df_1m is None or pd.isna(sig_row.get("tech_drain_spread")) or pd.isna(sig_row.get("elec_fin_foreign_yi")):
            continue
        if datetime.strptime(d_trd, "%Y-%m-%d").weekday() == 2:
            continue
        if mode == "F4_chip_intra" and pd.isna(trd_row.get("s15_tech_bk")):
            continue

        sl_pts = float(np.clip(float(sig_row["park5"]) * sl_mult, 70.0, 900.0))
        if mode in ("F2_e1_tp15", "F4_chip_intra"):
            sim = sim_short_1m(df_1m, sl_pts, be_r=None, tr_trig_r=None, tp_r=1.5)
        else:
            sim = sim_short_1m(df_1m, sl_pts, be_r=1.0, tr_trig_r=1.6, tr_back_r=0.85, tp_r=None)
        if sim is None:
            continue
        sim["date"] = d_trd
        pool_all[i] = sim

        d_val = float(sig_row["tech_drain_spread"]) + (float(noise_d[i]) if noise_d is not None else 0.0)
        e_val = float(sig_row["elec_fin_foreign_yi"]) + (float(noise_e[i]) if noise_e is not None else 0.0)
        bias20 = float(sig_row["bias_ma20"]) if pd.notna(sig_row["bias_ma20"]) else 0.0
        prev_cl = float(sig_row["d_cl"])
        op_0845 = float(trd_row["d_op"])
        gap_pct = (op_0845 - prev_cl) / prev_cl * 100.0

        cl15 = float(trd_row["cl15"]) if pd.notna(trd_row.get("cl15")) else op_0845
        hi15 = float(trd_row["hi15"]) if pd.notna(trd_row.get("hi15")) else op_0845
        lo15 = float(trd_row["lo15"]) if pd.notna(trd_row.get("lo15")) else op_0845
        ret15 = (cl15 - op_0845) / op_0845 * 100.0
        pos15 = (cl15 - lo15) / (hi15 - lo15) if hi15 > lo15 else 0.5

        is_i2b = False
        if pd.notna(trd_row.get("s15_tsmc_ret")) and pd.notna(trd_row.get("s15_tech_bk")):
            g_i2b = float(trd_row["tx_gap_pct"]) if pd.notna(trd_row["tx_gap_pct"]) else gap_pct
            is_i2b = (g_i2b >= 0.15) and (float(trd_row["s15_tsmc_ret"]) <= 0.0) and (float(trd_row["s15_tech_bk"]) >= 0.65)

        base_ok = (d_val >= drain_thr) and (e_val <= ef_thr) and (bias20 < 2.5) and (gap_pct > -0.35)
        if not base_ok:
            continue

        if mode in ("F1_e1_trail", "F2_e1_tp15"):
            hit = True
        elif mode == "F3_bulltrap":
            hit = ((pos15 >= 0.45) or (cl15 >= prev_cl)) and (ret15 <= 0.85)
        elif mode == "F4_chip_intra":
            hit = float(trd_row["s15_tech_bk"]) >= 0.50
        else:
            hit = ret15 <= 0.60

        if hit:
            if is_i2b:
                ov_i2b += 1
            trades.append(sim)

    valid_pool = [x for x in pool_all if x is not None]
    return trades, valid_pool, ov_i2b


def audit_gates(name, trades, valid_pool, nb_fn, noise_fn, rng, risk_pct=0.50):
    n_tr = len(trades)
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    dates_tr = [t["date"] for t in trades]

    sp60 = int(n_tr * 0.60)
    is_r, oos_r = r6[:sp60], r6[sp60:]
    oos_pf = _calc_pf(oos_r)
    eras = np.array_split(r6, 3)
    era_pos = sum(1 for e in eras if e.sum() > 0)
    g1_ok = (is_r.sum() > 0) and (oos_r.sum() > 0) and (oos_pf >= 1.15) and (era_pos >= 2)

    k_top = max(2, int(np.ceil(n_tr * 0.05)))
    pf_trim = _calc_pf(np.sort(r6)[:-k_top]) if n_tr > k_top else 0.0
    pf_2x = _calc_pf(r12)
    yr_s = pd.Series(r6).groupby([d[:4] for d in dates_tr]).sum()
    max_yr_share = float(yr_s.max() / max(1e-9, r6.sum())) if r6.sum() > 0 else 1.0
    g2_ok = (pf_2x >= 1.10) and ((pf_trim >= 1.05) or (max_yr_share <= 0.65))

    nb_pfs = nb_fn()
    g3_ok = len(nb_pfs) >= 4 and all(p > 1.0 for p in nb_pfs) and (float(np.median(nb_pfs)) >= 1.15)

    valid_all_r = np.array([x["r6"] for x in valid_pool], float)
    sample_sz = min(n_tr, len(valid_all_r))
    rand_sums = np.array([float(rng.choice(valid_all_r, size=sample_sz, replace=False).sum()) for _ in range(MC_PERMS)])
    p_val = round(float((np.sum(rand_sums >= float(r6.sum())) + 1) / (MC_PERMS + 1)), 4)
    g4_ok = p_val <= 0.05

    mc_mdds, mc_pos = [], 0
    for _ in range(MC_PERMS):
        starts = rng.integers(0, n_tr, size=int(np.ceil(n_tr / 3)))
        idx_b = np.concatenate([(s + np.arange(3)) % n_tr for s in starts])[:n_tr]
        path_eq = r6[idx_b] * risk_pct
        if path_eq.sum() > 0:
            mc_pos += 1
        mc_mdds.append(_calc_mdd(path_eq))
    mc95_mdd = round(float(np.percentile(mc_mdds, 95)), 2)
    mc99_mdd = round(float(np.percentile(mc_mdds, 99)), 2)
    pos_rate = round(mc_pos / MC_PERMS * 100.0, 1)

    noise_pfs = noise_fn()
    p05_pf = round(float(np.percentile(noise_pfs, 5)), 2) if noise_pfs else _calc_pf(r6)
    g5_ok = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (pos_rate >= 90.0) and (p05_pf >= 1.05)

    passed_cnt = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    is_cert = (passed_cnt >= 4) and g4_ok
    verdict = "🏆 通過五關認證（可正式晉升！）" if is_cert else "❌ 未過五關（改作 I2b 共振加分標籤）"

    return [
        f"⚖️ <b>【{name.split('｜')[0]}】五關審計：{passed_cnt}/5 關｜{verdict}</b>",
        f"  ├ G1 時序盲測：{'✅' if g1_ok else '❌'} (後40% OOS-PF <b>{oos_pf}</b>｜3分段獲利 {era_pos}/3)",
        f"  ├ G2 極端與滑價：{'✅' if g2_ok else '❌'} (去Top5% PF <b>{pf_trim}</b>｜單年佔比 {max_yr_share*100:.0f}%｜12點滑價PF <b>{pf_2x}</b>)",
        f"  ├ G3 2D參數高原：{'✅' if g3_ok else '❌'} (鄰域4組中位PF <b>{np.median(nb_pfs):.2f}</b> / 最低 {min(nb_pfs):.2f})",
        f"  ├ G4 隨機進場MC：{'✅' if g4_ok else '❌'} (5,000次同風控隨機進場 <b>p={p_val:.4f}</b>｜隨機基準均 {valid_all_r.mean():+.2f}R)",
        f"  └ G5 區塊MC與微擾：{'✅' if g5_ok else '❌'} ({risk_pct:.2f}%倉位 MC95 MDD <b>-{mc95_mdd}%</b> / 正路徑 {pos_rate}%｜微擾P05-PF <b>{p05_pf}</b>)",
    ]


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261224)

    panel, day_1m_dict = build_panel(start_5y)
    d_sd = float(max(0.02, panel["tech_drain_spread"].std() * 0.08))
    e_sd = float(max(2.0, panel["elec_fin_foreign_yi"].std() * 0.08))

    specs = [
        ("F1｜E1全保留(123筆不誤砍拉高段)＋保本移動鎖利(+1R保本/+1.6R吊燈)", "F1_e1_trail"),
        ("F2｜E1全保留(123筆)＋對齊I2b固定1.5R停利箱型", "F2_e1_tp15"),
        ("F3｜專抓『早盤拉高誘多高點』(pos15≥45%或平盤上)＋保本吊燈", "F3_bulltrap"),
        ("F4｜昨電子失血×今09:15電子即時翻黑(≥50%)雙重共振＋1.5R停利", "F4_chip_intra"),
        ("F5｜E1保本吊燈＋僅剔除極端暴衝軋空(ret15≤+0.60%)", "F5_cap_runaway"),
    ]

    lines = [
        f"🎯 <b>【電子失血擴散空 R2：救回被 E2 誤砍之早盤拉高誘多段(+50.3點/筆)】</b>（{today_str}）",
        "━━━━━━━━━━━━━━━━━━",
    ]
    audits = ["━━━━━━━━━━━━━━━━━━", "🏛️ <b>【自營商五關 ＋ 5,000次隨機進場蒙地卡羅終審】</b>"]
    any_audit = False

    for title, mc in specs:
        trs, v_pool, ov_cnt = eval_variant(panel, day_1m_dict, mc)
        if len(trs) < 15:
            lines.append(f"• {title}：樣本不足 ({len(trs)}筆)")
            continue
        r6 = np.array([t["r6"] for t in trs], float)
        r12 = np.array([t["r12"] for t in trs], float)
        p6 = np.array([t["net6"] for t in trs], float)
        oos_r6 = r6[np.array([t["date"] for t in trs], str) >= "2024-01-01"]
        pf6, pf12 = _calc_pf(r6), _calc_pf(r12)
        oos_pf = _calc_pf(oos_r6) if len(oos_r6) >= 8 else _calc_pf(r6[int(len(r6) * 0.6):])
        wr = round(float((p6 > 0).mean() * 100.0), 1)
        lines.append(
            f"• <b>{title}</b>\n"
            f"  └ {len(trs)}筆(重疊I2b {ov_cnt}筆)｜勝率 <b>{wr}%</b>｜賺賠比 <b>{_calc_payoff(p6)}:1</b>｜"
            f"均 <b>{p6.mean():+.1f}點</b>｜總 <b>{int(round(p6.sum())):+,}點</b> (MDD -{int(round(_calc_mdd(p6)))}點)｜"
            f"R-PF <b>{pf6}</b> (OOS <b>{oos_pf}</b> / 12點PF <b>{pf12}</b>)"
        )
        if pf6 >= 1.25 and oos_pf >= 1.15 and pf12 >= 1.10:
            any_audit = True
            nb_fn = (lambda m=mc: [_calc_pf([t["r6"] for t in eval_variant(panel, day_1m_dict, m, dt, -15.0, sm)[0]]) for dt in (0.21, 0.29) for sm in (0.47, 0.63)])
            ns_fn = (lambda m=mc: [_calc_pf([t["r6"] for t in eval_variant(panel, day_1m_dict, m, 0.25, -15.0, 0.55, rng.normal(0, d_sd, len(panel)), rng.normal(0, e_sd, len(panel)))[0]]) for _ in range(50)])
            audits.extend(audit_gates(title, trs, v_pool, nb_fn, ns_fn, rng))

    if not any_audit:
        audits.append("ℹ️ 無變體達標送審門檻。")
    out = "\n".join(lines + audits)
    print(out)
    send_telegram_text(out, label="電子失血空R2終審")


if __name__ == "__main__":
    main()
