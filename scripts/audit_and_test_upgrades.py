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
    w = a[a > 0]
    l = np.abs(a[a < 0])
    if len(w) == 0 or len(l) == 0:
        return 0.0
    return round(float(w.mean() / l.mean()), 2)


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


def send_chunked_telegram(sections):
    buf, cur_len, part = [], 0, 1
    for sec in sections:
        if not sec:
            continue
        txt_sec = "\n".join(sec)
        if cur_len + len(txt_sec) > 3500 and buf:
            out = "\n".join(buf)
            print(out)
            send_telegram_text(out, label=f"電子失血擴散1m驗真與延伸({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"電子失血擴散1m驗真與延伸({part})")


def build_tech_drain_1m_panel(start_5y):
    """載入台指 1m 日盤序列與 17 大電金權值日頻廣度快取，嚴格對齊 T 日盤後訊號 ➔ T+1 早盤執行"""
    if not os.path.exists(TX_1M_CACHE_PATH):
        raise FileNotFoundError(f"找不到 {TX_1M_CACHE_PATH}")
    if not os.path.exists(BREADTH_FEAT_CACHE):
        raise FileNotFoundError(f"找不到 {BREADTH_FEAT_CACHE}")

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
    s30 = day_m[day_m["t5"] <= "09:30"].groupby("date", as_index=False).agg(
        hi30=("max", "max"), lo30=("min", "min"), cl30=("close", "last")
    )
    day_ohlc = day_ohlc.merge(s15, on="date", how="left").merge(s30, on="date", how="left")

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
    prev_c = day_ohlc["d_cl"].shift(1)
    tr = pd.concat([day_ohlc["d_hi"] - day_ohlc["d_lo"], (day_ohlc["d_hi"] - prev_c).abs(), (day_ohlc["d_lo"] - prev_c).abs()], axis=1).max(axis=1)
    day_ohlc["atr3_pts"] = tr.rolling(3).mean().fillna(250.0)
    day_ohlc["ma20"] = day_ohlc["d_cl"].rolling(20).mean()
    day_ohlc["bias_ma20"] = (day_ohlc["d_cl"] - day_ohlc["ma20"]) / day_ohlc["ma20"].replace(0, np.nan) * 100.0

    b_df = pd.read_parquet(BREADTH_FEAT_CACHE)
    b_df["date"] = b_df["date"].astype(str).str.slice(0, 10)
    b_keep = [c for c in ("date", "tech_up_ratio", "tech_bk_ratio", "elec_fin_foreign_yi", "tech_foreign_yi", "core_bk_ratio") if c in b_df.columns]
    day_ohlc = day_ohlc.merge(b_df[b_keep].drop_duplicates("date"), on="date", how="left")
    day_ohlc["tech_drain_spread"] = day_ohlc["tech_bk_ratio"] - day_ohlc["tech_up_ratio"]

    if os.path.exists(INTRADAY_FEAT_PATH):
        ibf = pd.read_parquet(INTRADAY_FEAT_PATH)
        ibf["date"] = ibf["date"].astype(str).str.slice(0, 10)
        ib_keep = [c for c in ("date", "tx_gap_pct", "s15_tsmc_ret", "s15_tech_bk") if c in ibf.columns]
        day_ohlc = day_ohlc.merge(ibf[ib_keep].drop_duplicates("date"), on="date", how="left")

    day_1m_dict = {}
    for d_str, g in day_m.groupby("date", sort=False):
        day_1m_dict[str(d_str)] = g[["t5", "open", "max", "min", "close"]].reset_index(drop=True)

    return day_ohlc, day_1m_dict


def sim_1m_intraday_path(
    day_1m_df,
    entry_t5="09:16",
    exit_t5="13:30",
    direction=-1,
    sl_pts=200.0,
    be_r=None,
    tr_trig_r=None,
    tr_back_r=0.85,
    tp_r=None,
):
    sub = day_1m_df[(day_1m_df["t5"] >= entry_t5) & (day_1m_df["t5"] <= exit_t5)]
    if len(sub) < 20:
        return None
    ops = sub["open"].to_numpy(float)
    his = sub["max"].to_numpy(float)
    los = sub["min"].to_numpy(float)
    cls = sub["close"].to_numpy(float)
    en_p = float(ops[0])
    if en_p <= 0:
        return None

    cur_sl = float(sl_pts)
    best_pnl = 0.0
    tp_pts = (sl_pts * tp_r) if (tp_r is not None) else 1e9
    raw_pnl = None

    for k in range(len(ops)):
        if k > 0:
            op_pnl = direction * (ops[k] - en_p)
            if op_pnl <= -cur_sl:
                raw_pnl = op_pnl
                break
            if op_pnl >= tp_pts:
                raw_pnl = op_pnl
                break

        worst_pnl = direction * ((los[k] - en_p) if direction == 1 else (his[k] - en_p))
        peak_bar = direction * ((his[k] - en_p) if direction == 1 else (los[k] - en_p))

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
        raw_pnl = direction * (float(cls[-1]) - en_p)

    net6 = raw_pnl - 6.0
    net12 = raw_pnl - 12.0
    return {
        "sl_pts": sl_pts,
        "net6": net6,
        "net12": net12,
        "r6": net6 / sl_pts,
        "r12": net12 / sl_pts,
    }


def evaluate_drain_variant(
    panel,
    day_1m_dict,
    mode,
    drain_thr=0.25,
    ef_yi_thr=-15.0,
    sl_mult=0.55,
    noise_drain=None,
    noise_ef=None,
):
    n = len(panel)
    direction = 1 if mode == "E5_mirror_long" else -1
    entry_t = "09:31" if mode == "E5_mirror_long" else "09:16"

    pool_all = [None] * n
    trades = []
    i2b_overlap_cnt = 0

    for i in range(20, n - 1):
        sig_row = panel.iloc[i]
        trd_row = panel.iloc[i + 1]
        d_trd = str(trd_row["date"])
        df_1m = day_1m_dict.get(d_trd)
        if df_1m is None or pd.isna(sig_row.get("tech_drain_spread")) or pd.isna(sig_row.get("elec_fin_foreign_yi")):
            continue

        wd = datetime.strptime(d_trd, "%Y-%m-%d").weekday()
        if mode not in ("E0_raw", "E5_mirror_long") and wd == 2:
            continue

        if mode == "E0_raw":
            sl_pts = float(np.clip(float(sig_row["atr3_pts"]) * 0.60, 80.0, 500.0))
            be_r, tr_r, tb_r, tp_r = None, None, 0.85, None
        elif mode in ("E1_p5_wed", "E2_exhaust"):
            sl_pts = float(np.clip(float(sig_row["park5"]) * sl_mult, 70.0, 900.0))
            be_r, tr_r, tb_r, tp_r = None, None, 0.85, None
        else:
            sl_pts = float(np.clip(float(sig_row["park5"]) * sl_mult, 70.0, 900.0))
            be_r, tr_r, tb_r, tp_r = 1.0, 1.6, 0.85, None

        sim = sim_1m_intraday_path(
            df_1m, entry_t5=entry_t, exit_t5="13:30", direction=direction,
            sl_pts=sl_pts, be_r=be_r, tr_trig_r=tr_r, tr_back_r=tb_r, tp_r=tp_r
        )
        if sim is None:
            continue
        sim["date"] = d_trd
        pool_all[i] = sim

        drain_val = float(sig_row["tech_drain_spread"]) + (float(noise_drain[i]) if noise_drain is not None else 0.0)
        ef_val = float(sig_row["elec_fin_foreign_yi"]) + (float(noise_ef[i]) if noise_ef is not None else 0.0)
        bias20 = float(sig_row["bias_ma20"]) if pd.notna(sig_row["bias_ma20"]) else 0.0
        prev_cl = float(sig_row["d_cl"])
        op_0845 = float(trd_row["d_op"])
        gap_pct = (op_0845 - prev_cl) / prev_cl * 100.0

        is_i2b_day = False
        if pd.notna(trd_row.get("s15_tsmc_ret")) and pd.notna(trd_row.get("s15_tech_bk")):
            g_i2b = float(trd_row["tx_gap_pct"]) if pd.notna(trd_row["tx_gap_pct"]) else gap_pct
            is_i2b_day = (wd != 2) and (g_i2b >= 0.15) and (float(trd_row["s15_tsmc_ret"]) <= 0.0) and (float(trd_row["s15_tech_bk"]) >= 0.65)

        if mode == "E5_mirror_long":
            cl30 = float(trd_row["cl30"]) if pd.notna(trd_row.get("cl30")) else op_0845
            hit = (drain_val <= -drain_thr) and (ef_val >= abs(ef_yi_thr)) and (-0.40 <= gap_pct <= 0.85) and (bias20 > -3.0) and (cl30 >= op_0845)
        else:
            base_hit = (drain_val >= drain_thr) and (ef_val <= ef_yi_thr) and (bias20 < 2.5) and (gap_pct > -0.35)
            if not base_hit:
                hit = False
            elif mode in ("E0_raw", "E1_p5_wed"):
                hit = True
            else:
                cl15 = float(trd_row["cl15"]) if pd.notna(trd_row.get("cl15")) else op_0845
                hi15 = float(trd_row["hi15"]) if pd.notna(trd_row.get("hi15")) else op_0845
                lo15 = float(trd_row["lo15"]) if pd.notna(trd_row.get("lo15")) else op_0845
                ret15 = (cl15 - op_0845) / op_0845 * 100.0
                pos15 = (cl15 - lo15) / (hi15 - lo15) if hi15 > lo15 else 0.5
                exhaust_ok = (ret15 <= 0.15) and (pos15 <= 0.60)
                hit = (exhaust_ok and (not is_i2b_day)) if mode == "E4_no_i2b" else exhaust_ok

        if hit:
            if is_i2b_day:
                i2b_overlap_cnt += 1
            trades.append(sim)

    valid_pool = [x for x in pool_all if x is not None]
    return trades, valid_pool, i2b_overlap_cnt


def format_variant_line(name, trades, overlap_cnt=0):
    if len(trades) < 15:
        return f"• {name}：樣本不足 ({len(trades)}筆)", None
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    p6 = np.array([t["net6"] for t in trades], float)
    dates = np.array([t["date"] for t in trades], str)
    oos_r6 = r6[dates >= "2024-01-01"]

    pf6 = _calc_pf(r6)
    pf12 = _calc_pf(r12)
    oos_pf = _calc_pf(oos_r6) if len(oos_r6) >= 8 else _calc_pf(r6[int(len(r6) * 0.6):])
    payoff = _calc_payoff(p6)
    wr = round(float((p6 > 0).mean() * 100.0), 1)
    avg_p = round(float(p6.mean()), 1)
    tot_p = int(round(float(p6.sum()), 0))
    mdd_p = int(round(_calc_mdd(p6), 0))
    ov_note = f"｜與I2b重疊 {overlap_cnt}筆" if overlap_cnt > 0 else ""

    tag = "🏆送審五關" if (pf6 >= 1.25 and oos_pf >= 1.15 and pf12 >= 1.10) else ("🔍觀察" if pf6 >= 1.12 else "❌退化")
    line = (
        f"• <b>{name}</b>｜<b>{tag}</b>\n"
        f"  └ {len(trades)}筆{ov_note}｜勝率 <b>{wr}%</b>｜賺賠比 <b>{payoff}:1</b>｜均 <b>{avg_p:+.1f}點</b>｜"
        f"總 <b>{tot_p:+,}點</b> (MDD -{mdd_p}點)｜R-PF <b>{pf6}</b> (OOS <b>{oos_pf}</b> / 12點滑價 <b>{pf12}</b>)"
    )
    return line, {"name": name, "n": len(trades), "pf6": pf6, "pf12": pf12, "oos_pf": oos_pf}


def run_5gates_audit(name, trades, valid_pool, nb_fn, noise_fn, rng, risk_pct=0.50):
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
    verdict = "🏆 通過五關認證（具備正式納編／09:15雷達聯防資格！）" if is_cert else "❌ 未過五關（留存候補池觀察）"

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

    panel, day_1m_dict = build_tech_drain_1m_panel(start_5y)
    drain_sd = float(max(0.02, panel["tech_drain_spread"].std() * 0.08))
    ef_sd = float(max(2.0, panel["elec_fin_foreign_yi"].std() * 0.08))

    specs = [
        ("E0｜實驗室原版(1m逐棒真實觸損驗真・0.6×ATR3・無週三避險)", "E0_raw"),
        ("E1｜升級Parkinson5停損＋週三結算SKIP休兵(09:16-13:30)", "E1_p5_wed"),
        ("E2｜加入09:15早盤誘多竭盡確認(拒空強軋空早盤・抱至13:30)", "E2_exhaust"),
        ("E3｜高盈虧比移動鎖利版(+1R保本/+1.6R吊燈・衝刺高賺賠比)", "E3_trail"),
        ("E4｜I2b正交補位版(僅在I2b未觸發之平開/微開低失血日出手)", "E4_no_i2b"),
        ("E5｜鏡像翻多：電子吸金擴散＋外資買電勝金(09:31站穩開盤順勢多)", "E5_mirror_long"),
    ]

    sec_overview = [
        f"⚡ <b>【電子權值失血擴散日內空：1分K逐棒觸損驗真 ＆ 5大延伸變體實測】</b>（{today_str}）",
        f"📦 樣本：{len(panel)} 交易日｜檢驗實驗室日線快篩在真實 1m 盤中洗盤下之存活率、與 I2b 重疊度及五關表現",
        "━━━━━━━━━━━━━━━━━━",
    ]

    qualified = []
    best_fb = None

    for title, m_code in specs:
        trs, v_pool, ov_cnt = evaluate_drain_variant(panel, day_1m_dict, m_code, 0.25, -15.0, 0.55)
        txt, info = format_variant_line(title, trs, overlap_cnt=ov_cnt)
        sec_overview.append(txt)
        if info is None:
            continue

        def _make_nb(mc):
            return lambda: [
                _calc_pf([t["r6"] for t in evaluate_drain_variant(panel, day_1m_dict, mc, dt, -15.0, sm)[0]])
                for dt in (0.21, 0.29) for sm in (0.47, 0.63)
            ]

        def _make_noise(mc):
            return lambda: [
                _calc_pf([t["r6"] for t in evaluate_drain_variant(
                    panel, day_1m_dict, mc, 0.25, -15.0, 0.55,
                    noise_drain=rng.normal(0, drain_sd, len(panel)),
                    noise_ef=rng.normal(0, ef_sd, len(panel)),
                )[0]])
                for _ in range(60)
            ]

        bundle = (info, title, trs, v_pool, _make_nb(m_code), _make_noise(m_code))
        if info["pf6"] >= 1.25 and info["oos_pf"] >= 1.15 and info["pf12"] >= 1.10 and info["n"] >= 20:
            qualified.append(bundle)
        if best_fb is None or info["pf6"] > best_fb[0]["pf6"]:
            best_fb = bundle

    sec_audits = ["━━━━━━━━━━━━━━━━━━", "🏛️ <b>【自營商五關 ＋ 5,000次同風控隨機進場蒙地卡羅審計】</b>"]
    targets = qualified if qualified else ([best_fb] if (best_fb and best_fb[0]["pf6"] >= 1.15) else [])

    if not targets:
        sec_audits.append("ℹ️ 真實 1 分 K 逐棒檢核後無變體跨過 R-PF ≥ 1.15 送審門檻。")
    else:
        for info, title, trs, v_pool, nb_fn, ns_fn in targets:
            sec_audits.extend(run_5gates_audit(title, trs, v_pool, nb_fn, ns_fn, rng, risk_pct=0.50))

    send_chunked_telegram([sec_overview, sec_audits])


if __name__ == "__main__":
    main()
