import os
import sys
import warnings
import subprocess
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "scikit-learn", "scipy"])
    import lightgbm as lgb

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    send_telegram_text,
    STOCK_CACHE_PATH,
    TX_1M_CACHE_PATH,
)
from quant_upgrades import calc_parkinson_range_pts
from run_t20_forward_lgb import (
    build_candidate_factors,
    time_decay_weights,
    LGB_CLS_PARAMS,
    LGB_REG_PARAMS,
    MAX_FACTOR_CORR,
)
from sync_sponsor_chips_and_cb_radar import sync_m1_universe_sponsor_caches

TXO_CACHE_PATH = "data/txo_features_5y.parquet"
MC_PERMS = 5000


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    return round(gw / gl, 2) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)


def _calc_mdd(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    cum = np.insert(np.cumsum(a), 0, 0.0)
    return round(float(np.max(np.maximum.accumulate(cum) - cum)), 2)


# ==============================================================================
# 審計一：台指夜盤 N1（93.5 萬根 1 分 K 逐棒回測 ＋ 自營商五關與 5,000 次蒙地卡羅審計）
# ==============================================================================
def audit_tx_night_1m_5gates(start_5y, today_str, rng):
    lines = ["🌙 <b>【審計一：台指夜盤 N1（93.5萬根 1分K 逐棒回測 ＋ 五關蒙地卡羅審計）】</b>"]
    if not os.path.exists(TX_1M_CACHE_PATH):
        return lines + ["⚠️ 找不到 tx_1m_5y.parquet。"]

    m1 = pd.read_parquet(TX_1M_CACHE_PATH)
    m1["date"] = m1["date"].astype(str).str.slice(0, 10)
    m1["t5"] = m1["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close"):
        m1[c] = pd.to_numeric(m1[c], errors="coerce")
    m1 = m1[(m1["close"] > 0) & (m1["date"] >= start_5y)].sort_values(["date", "t5"]).reset_index(drop=True)

    # 擷取每日日盤 OHLC (08:45~13:45) 計算決策日收盤與無偷看 Parkinson5
    day_bars = m1[(m1["t5"] >= "08:45") & (m1["t5"] <= "13:45")]
    day_ohlc = day_bars.groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    day_ohlc = day_ohlc[day_ohlc["cnt"] >= 60].sort_values("date").reset_index(drop=True)
    td_list = day_ohlc["date"].tolist()
    if len(td_list) < 200:
        return lines + ["⚠️ 日盤有效交易日不足。"]

    hi_a, lo_a, cl_a = day_ohlc["d_hi"].to_numpy(float), day_ohlc["d_lo"].to_numpy(float), day_ohlc["d_cl"].to_numpy(float)
    day_ohlc["park5"] = [
        calc_parkinson_range_pts(hi_a[max(0, i - 4):i + 1], lo_a[max(0, i - 4):i + 1], cl_a[max(0, i - 4):i + 1], window=5)
        if i >= 4 else 250.0
        for i in range(len(day_ohlc))
    ]
    day_ohlc["ret_d"] = (day_ohlc["d_cl"] - day_ohlc["d_cl"].shift(1)) / day_ohlc["d_cl"].shift(1) * 100.0
    day_ohlc["ma20"] = day_ohlc["d_cl"].rolling(20).mean()
    day_ohlc["bias20"] = (day_ohlc["d_cl"] - day_ohlc["ma20"]) / day_ohlc["ma20"] * 100.0

    # 自動校驗 1m 快取夜盤日期標籤是『日曆日』還是『期交所 T+1 交易日』
    op1500 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = day_ohlc[["date", "d_cl"]].merge(op1500, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    gap_cal = float((chk["op15"] - chk["d_cl"]).abs().median())
    gap_taifex = float((chk["op15"] - chk["prev_cl"]).abs().median())
    is_calendar_ts = gap_cal <= gap_taifex
    ts_mode_txt = f"日曆日時間戳 (15:00與同日13:45收盤中位差 {gap_cal:.0f}點)" if is_calendar_ts else f"期交所T+1時間戳 (中位差 {gap_taifex:.0f}點)"
    lines.append(f"🧭 1分K夜盤時間戳校驗：<b>{ts_mode_txt}</b>｜進場點設 <b>15:15</b>（確保法人與期權數據已出爐）")

    # 建立按日字典加速 1,200+ 夜盤逐分鐘路徑模擬
    aft_by_d = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] >= "15:15"].groupby("date", sort=False)}
    morn_by_d = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] <= "05:00"].groupby("date", sort=False)}
    open0845_map = dict(zip(day_ohlc["date"], day_ohlc["d_op"]))
    all_1m_dates = sorted(m1["date"].unique().tolist())

    def _sim_one_night(idx_i, sl_mult=0.60, exit_at_0845=True):
        d_cur = td_list[idx_i]
        d_nxt = td_list[idx_i + 1]
        p5 = float(day_ohlc.iloc[idx_i]["park5"])
        sl_pts = float(np.clip(p5 * sl_mult, 90.0, 500.0))

        segs = []
        if is_calendar_ts:
            if d_cur in aft_by_d:
                segs.append(aft_by_d[d_cur])
            # 涵蓋跨午夜 (含週五夜盤跨至週六 00:00~05:00)
            for dm in all_1m_dates:
                if d_cur < dm <= d_nxt and dm in morn_by_d:
                    segs.append(morn_by_d[dm])
        else:
            if d_nxt in aft_by_d:
                segs.append(aft_by_d[d_nxt])
            if d_nxt in morn_by_d:
                segs.append(morn_by_d[d_nxt])

        if not segs:
            return None
        path = pd.concat(segs, ignore_index=True)
        if len(path) < 30:
            return None

        ops = path["open"].to_numpy(float)
        los = path["min"].to_numpy(float)
        cls = path["close"].to_numpy(float)
        en_p = float(ops[0])
        if en_p <= 0:
            return None

        raw_pnl = None
        for k in range(len(ops)):
            if k > 0 and (ops[k] - en_p) <= -sl_pts:
                raw_pnl = float(ops[k] - en_p)
                break
            if (los[k] - en_p) <= -sl_pts:
                raw_pnl = -sl_pts
                break

        if raw_pnl is None:
            if exit_at_0845 and d_nxt in open0845_map:
                ex_p = float(open0845_map[d_nxt])
                # 檢核 05:00 -> 08:45 休市跳空是否跌破停損
                raw_pnl = ex_p - en_p
            else:
                raw_pnl = float(cls[-1] - en_p)

        return {
            "date": d_cur,
            "sl_pts": sl_pts,
            "net6": raw_pnl - 6.0,
            "net12": raw_pnl - 12.0,
            "r6": (raw_pnl - 6.0) / sl_pts,
            "r12": (raw_pnl - 12.0) / sl_pts,
        }

    # 併入三大法人與 TXO 特徵
    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_5y, end_date=today_str)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        day_ohlc = day_ohlc.merge(
            inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("f_yi"),
            on="date", how="left",
        )
    else:
        day_ohlc["f_yi"] = 0.0
    day_ohlc["f_yi"] = day_ohlc["f_yi"].fillna(0.0)

    if os.path.exists(TXO_CACHE_PATH):
        txo = pd.read_parquet(TXO_CACHE_PATH)[["date", "txo_pc_bias20"]].drop_duplicates("date")
        day_ohlc = day_ohlc.merge(txo, on="date", how="left")
    day_ohlc["txo_pc_bias20"] = pd.to_numeric(day_ohlc.get("txo_pc_bias20", 0.0), errors="coerce").fillna(0.0)

    # 預計算全交易日 08:45 出場與 04:55 夜盤收盤前出場之 1m 結果
    pool_0845 = [_sim_one_night(i, 0.60, True) for i in range(len(td_list) - 1)] + [None]
    pool_0455 = [_sim_one_night(i, 0.60, False) for i in range(len(td_list) - 1)] + [None]

    base_cond = (day_ohlc["f_yi"] >= 150.0) & (day_ohlc["bias20"] > 0.0) & (day_ohlc["ret_d"] > 0.0)
    txo_cond = base_cond & (day_ohlc["txo_pc_bias20"] >= -3.0)

    variants = [
        ("N1a｜15:15進 ➔ 隔早08:45日盤開盤平", base_cond, pool_0845, True),
        ("N1b｜15:15進 ➔ 清晨04:55夜盤尾平 (零早盤保證金衝突)", base_cond, pool_0455, False),
        ("N1c｜15:15進 ➔ 08:45平 ＋ TXO防恐慌濾網(PC乖離≥-3)", txo_cond, pool_0845, True),
    ]

    best_var = None
    for v_name, cond_s, pool, ex_845 in variants:
        trs = [pool[i] for i in np.where(cond_s.to_numpy(bool))[0] if pool[i] is not None]
        if len(trs) < 15:
            continue
        r6 = np.array([t["r6"] for t in trs], float)
        r12 = np.array([t["r12"] for t in trs], float)
        p6 = np.array([t["net6"] for t in trs], float)
        pf_all = _calc_pf(r6)
        pf_2x = _calc_pf(r12)
        lines.append(
            f"• <b>{v_name}</b>：{len(trs)}筆｜勝率 <b>{(p6>0).mean()*100:.1f}%</b>｜"
            f"均 <b>{p6.mean():+.1f}點</b>｜R-PF <b>{pf_all}</b>｜12點雙倍滑價PF <b>{pf_2x}</b>"
        )
        if best_var is None or pf_all > best_var["pf"]:
            best_var = {"name": v_name, "trs": trs, "pool": pool, "ex_845": ex_845, "use_txo": ("N1c" in v_name), "pf": pf_all}

    if best_var is None:
        return lines + ["⚠️ 無達標夜盤變體可供五關審計。"]

    # 對最佳變體執行完整自營商五關 ＋ 5,000 次蒙地卡羅審計
    trs = best_var["trs"]
    n_tr = len(trs)
    r6 = np.array([t["r6"] for t in trs], float)
    r12 = np.array([t["r12"] for t in trs], float)
    dates_tr = [t["date"] for t in trs]

    # Gate 1: IS (前60%) / OOS (後40%) & 3等分區間
    sp60 = int(n_tr * 0.60)
    is_r, oos_r = r6[:sp60], r6[sp60:]
    oos_pf = _calc_pf(oos_r)
    eras = np.array_split(r6, 3)
    era_pos = sum(1 for e in eras if e.sum() > 0)
    g1_ok = (is_r.sum() > 0) and (oos_r.sum() > 0) and (oos_pf >= 1.15) and (era_pos >= 2)

    # Gate 2: 去極端值 (剃除 Top 5% 大單 & 單年佔比) ＋ 12 點雙倍滑價 PF >= 1.10
    k_top = max(2, int(np.ceil(n_tr * 0.05)))
    pf_trim = _calc_pf(np.sort(r6)[:-k_top])
    pf_2x = _calc_pf(r12)
    yr_s = pd.Series(r6).groupby([d[:4] for d in dates_tr]).sum()
    max_yr_share = float(yr_s.max() / max(1e-9, r6.sum())) if r6.sum() > 0 else 1.0
    g2_ok = (pf_2x >= 1.10) and ((pf_trim >= 1.05) or (max_yr_share <= 0.65))

    # Gate 3: 2D 參數高原 (外資門檻 ±15%: 127.5/172.5億 × 停損倍數 ±15%: 0.51/0.69)
    nb_pfs = []
    for f_thr in (127.5, 172.5):
        for sl_m in (0.51, 0.69):
            c_nb = (day_ohlc["f_yi"] >= f_thr) & (day_ohlc["bias20"] > 0.0) & (day_ohlc["ret_d"] > 0.0)
            if best_var["use_txo"]:
                c_nb = c_nb & (day_ohlc["txo_pc_bias20"] >= -3.0)
            nb_r = []
            for idx_hit in np.where(c_nb.to_numpy(bool))[0]:
                if idx_hit < len(td_list) - 1:
                    rs = _sim_one_night(int(idx_hit), sl_m, best_var["ex_845"])
                    if rs:
                        nb_r.append(rs["r6"])
            nb_pfs.append(_calc_pf(nb_r))
    g3_ok = all(p > 1.0 for p in nb_pfs) and (float(np.median(nb_pfs)) >= 1.15)

    # Gate 4: 蒙地卡羅 I — 全母體同風控無放回隨機進場置換 5,000 次 (必要條件 p <= 0.05)
    valid_all_r = np.array([x["r6"] for x in best_var["pool"] if x is not None], float)
    rand_sums = np.array([float(rng.choice(valid_all_r, size=n_tr, replace=False).sum()) for _ in range(MC_PERMS)])
    p_val = round(float((np.sum(rand_sums >= float(r6.sum())) + 1) / (MC_PERMS + 1)), 4)
    g4_ok = p_val <= 0.05

    # Gate 5: 蒙地卡羅 II (Block=3 環狀重抽 5,000 次 @ B級 0.5% 單筆風險預算) & III (特徵 8% 高斯微擾 500 次)
    risk_pct = 0.50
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

    f_std, b_std, r_std = float(day_ohlc["f_yi"].std()), float(day_ohlc["bias20"].dropna().std()), float(day_ohlc["ret_d"].dropna().std())
    pool_arr = best_var["pool"]
    noise_pfs = []
    for _ in range(500):
        nf = day_ohlc["f_yi"].to_numpy(float) + rng.normal(0, 0.08 * f_std, len(day_ohlc))
        nb = day_ohlc["bias20"].fillna(0).to_numpy(float) + rng.normal(0, 0.08 * b_std, len(day_ohlc))
        nr = day_ohlc["ret_d"].fillna(0).to_numpy(float) + rng.normal(0, 0.08 * r_std, len(day_ohlc))
        hit_n = (nf >= 150.0) & (nb > 0.0) & (nr > 0.0)
        if best_var["use_txo"]:
            hit_n = hit_n & (day_ohlc["txo_pc_bias20"].to_numpy(float) >= -3.0)
        nr_list = [pool_arr[i]["r6"] for i in np.where(hit_n)[0] if pool_arr[i] is not None]
        noise_pfs.append(_calc_pf(nr_list))
    p05_pf = round(float(np.percentile(noise_pfs, 5)), 2)
    g5_ok = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (pos_rate >= 90.0) and (p05_pf >= 1.05)

    passed_cnt = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    cert_verdict = "🏆 通過五關審計（可晉升第8支夜盤主力）" if (passed_cnt >= 4 and g4_ok) else "❌ 未過五關（不納編正式主力）"

    lines.extend([
        f"⚖️ <b>最佳夜盤候選【{best_var['name'].split('｜')[0]}】五關審計結果：{passed_cnt}/5 關｜{cert_verdict}</b>",
        f"  ├ G1 時序盲測：{'✅' if g1_ok else '❌'} (OOS-PF <b>{oos_pf}</b>｜3分段獲利 {era_pos}/3)",
        f"  ├ G2 極端與滑價：{'✅' if g2_ok else '❌'} (去Top5% PF <b>{pf_trim}</b>｜單年佔比 {max_yr_share*100:.0f}%｜12點雙倍滑價PF <b>{pf_2x}</b>)",
        f"  ├ G3 2D參數高原：{'✅' if g3_ok else '❌'} (鄰域4組中位PF <b>{np.median(nb_pfs):.2f}</b> / 最低 {min(nb_pfs):.2f})",
        f"  ├ G4 隨機進場MC：{'✅' if g4_ok else '❌'} (5,000次同風控夜盤隨機抽樣 <b>p={p_val:.4f}</b>｜全夜盤基準均 {(valid_all_r.mean()):+.2f}R)",
        f"  └ G5 區塊MC與微擾：{'✅' if g5_ok else '❌'} (0.5%倉位 MC95 MDD <b>-{mc95_mdd}%</b> / 正路徑 {pos_rate}%｜微擾P05-PF <b>{p05_pf}</b>)",
    ])
    return lines


# ==============================================================================
# 審計二：M1 v2.0 (Sponsor完全體 + 方案B首日起吊燈 + 冷卻3日防呆) vs v1.0 逐月盲測
# ＆ 審計三：C3a 集保大戶吸籌『限定週一開盤進場』無時差穩健度
# ==============================================================================
def audit_m1_v2_chandelier_and_tdcc_monday(start_5y, today_str):
    lines = ["━━━━━━━━━━━━━━━━━━", "🤖 <b>【審計二：M1 v2.0 (Sponsor完全體＋方案B吊燈＋冷卻3日) 3年36次逐月盲測】</b>"]
    if not os.path.exists(STOCK_CACHE_PATH):
        return lines + ["⚠️ 找不到 stock_5y_cache.parquet。"]

    # 若本地尚無 4 份 Sponsor 快取則自動呼叫增量同步建立
    if not os.path.exists("data/chip_margin_5y.parquet"):
        sync_m1_universe_sponsor_caches(start_5y, today_str)

    raw = pd.read_parquet(STOCK_CACHE_PATH)
    id_c = "code" if "code" in raw.columns else "stock_id"
    raw["code"] = raw[id_c].astype(str).str.strip()
    raw["date"] = raw["date"].astype(str).str.slice(0, 10)
    for c in ("open", "max", "min", "close"):
        raw[c] = raw[c].apply(sfloat)
    raw = raw[raw["close"] > 0].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    raw["vol_lots"] = raw["vol_lots"].apply(sfloat) if "vol_lots" in raw.columns else (raw["Trading_Volume"].apply(sfloat) / 1000.0)

    code_bars = {}
    for code, grp in raw.groupby("code", sort=False):
        gs = grp.sort_values("date").reset_index(drop=True)
        code_bars[str(code)] = {
            "d2i": {d: idx for idx, d in enumerate(gs["date"].astype(str))},
            "dates": gs["date"].astype(str).to_numpy(),
            "op": gs["open"].to_numpy(float), "hi": gs["max"].to_numpy(float),
            "lo": gs["min"].to_numpy(float), "cl": gs["close"].to_numpy(float),
        }

    df, all_factors = build_candidate_factors(raw)
    df["end_t20"] = df.groupby("code")["date"].shift(-20)
    df["fwd_long_20d"] = df["fwd_ret_20d"]

    sponsor_cols = {"m_chg_5d_pct", "m_chg_10d_pct", "sr_ratio_pct", "tdcc_big400_pct", "tdcc_big_chg1w", "tdcc_big_chg2w", "tdcc_holder_chg2w_pct", "cb_vol_r20", "cb_sweet_vol", "cbas_z60"}
    v1_factors = [f for f in all_factors if f not in sponsor_cols]

    work = df.dropna(subset=["mom_60d", "ret_std_40d"]).reset_index(drop=True)
    for f in all_factors:
        work[f] = pd.to_numeric(work[f], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    rank_f = work.groupby("date")[all_factors].rank(pct=True) - 0.5
    rank_y = work.groupby("date")["fwd_ret_20d"].rank(pct=True) - 0.5
    work["_ym"] = work["date"].str.slice(0, 7)
    oos_months = sorted(work[work["date"] >= "2024-01-01"]["_ym"].unique().tolist())

    work["p_v1"], work["e_v1"] = np.nan, np.nan
    work["p_v2"], work["e_v2"] = np.nan, np.nan

    for ym in oos_months:
        m_idx = work[work["_ym"] == ym].index
        m_start = str(work.loc[m_idx, "date"].min())
        tr = work[(work["end_t20"] < m_start) & work["fwd_ret_20d"].notna()]
        if len(tr) < 5000:
            continue

        ic_day = rank_f.loc[tr.index].multiply(rank_y.loc[tr.index], axis=0).groupby(tr["date"]).mean()
        icir_s = (ic_day.mean() / ic_day.std().replace(0, np.nan)).abs().dropna().sort_values(ascending=False)
        u_d = sorted(tr["date"].unique().tolist())
        rec_tr = tr[tr["date"] >= (u_d[-240] if len(u_d) >= 240 else u_d[0])]
        sw = time_decay_weights(tr["date"], m_start, 365.0, 0.30)

        for pool_f, p_col, e_col in [(v1_factors, "p_v1", "e_v1"), (all_factors, "p_v2", "e_v2")]:
            cands = [c for c in icir_s.index if c in pool_f]
            cmat = rec_tr[cands].corr(method="spearman").abs().fillna(0.0)
            top9 = []
            for fn in cands:
                if not any(float(cmat.loc[fn, sf]) >= MAX_FACTOR_CORR for sf in top9):
                    top9.append(fn)
                if len(top9) >= 9:
                    break
            mc = lgb.LGBMClassifier(**LGB_CLS_PARAMS)
            mc.fit(tr[top9], tr["target_win_20d"].astype(int))
            mr = lgb.LGBMRegressor(**LGB_REG_PARAMS)
            mr.fit(tr[top9], np.clip(tr["fwd_ret_20d"].to_numpy(float), -15.0, 25.0), sample_weight=sw)
            work.loc[m_idx, p_col] = mc.predict_proba(work.loc[m_idx, top9])[:, 1]
            work.loc[m_idx, e_col] = mr.predict(work.loc[m_idx, top9])

    oos_sub = work[(work["date"] >= "2024-01-01") & work["p_v1"].notna() & work["end_t20"].notna()].copy()
    cal_dates = sorted(raw[raw["date"] >= "2024-01-01"]["date"].astype(str).unique().tolist())
    cal_d2i = {d: i for i, d in enumerate(cal_dates)}

    def _sim_plan_b_portfolio(p_col, e_col):
        top5 = oos_sub.sort_values(["date", p_col, e_col], ascending=[True, False, False]).groupby("date", sort=False).head(5)
        by_d = {str(d): g for d, g in top5.groupby("date", sort=False)}
        mtm = {d: 0.0 for d in cal_dates}
        active_until, last_stop_idx, rets = {}, {}, []

        for d_sig in sorted(oos_sub["date"].astype(str).unique()):
            active_until = {c: ex for c, ex in active_until.items() if ex > d_sig}
            if len(active_until) >= 5 or d_sig not in by_d:
                continue
            cur_cal_i = cal_d2i.get(d_sig, 0)
            added = 0
            for _, row in by_d[d_sig].iterrows():
                if len(active_until) >= 5 or added >= 2:
                    break
                c = str(row["code"])
                if c in active_until or c not in code_bars:
                    continue
                # 實盤防呆：同股吊燈停損後冷卻 3 個交易日且當日收紅才准買回
                if c in last_stop_idx:
                    if (cur_cal_i - last_stop_idx[c]) < 3 or float(row["ret_1d"]) <= 0.0:
                        continue

                cg = code_bars[c]
                si = cg["d2i"].get(d_sig)
                if si is None or si + 1 >= len(cg["op"]):
                    continue
                en_i = si + 1
                last_j = min(si + 20, len(cg["op"]) - 1)
                en_p = float(cg["op"][en_i])
                if en_p <= 0:
                    continue
                sl_w = float(np.clip(1.8 * float(row["atr10_pct"] or 5.0), 8.0, 14.0)) / 100.0
                cur_stop = en_p * (1.0 - sl_w)
                peak_hi = en_p
                ex_p, ex_i, is_stop = float(cg["cl"][last_j]), last_j, False
                pts_mtm = []

                for j in range(en_i, last_j + 1):
                    b_op, b_hi, b_lo, b_cl = float(cg["op"][j]), float(cg["hi"][j]), float(cg["lo"][j]), float(cg["cl"][j])
                    if j > en_i and b_op <= cur_stop:
                        ex_p, ex_i, is_stop = b_op, j, True
                        break
                    if b_lo <= cur_stop:
                        ex_p, ex_i, is_stop = cur_stop, j, True
                        break
                    if j == last_j:
                        ex_p, ex_i, is_stop = b_cl, j, False
                        break
                    pts_mtm.append((str(cg["dates"][j]), b_cl / en_p))
                    if b_hi > peak_hi:
                        peak_hi = b_hi
                    cur_stop = max(cur_stop, peak_hi * (1.0 - sl_w))

                net_r = (ex_p - en_p) / en_p * 100.0 - 0.25
                ex_d_str = str(cg["dates"][ex_i])
                pts_mtm.append((ex_d_str, 1.0 + net_r / 100.0))
                active_until[c] = ex_d_str
                if is_stop and ex_d_str in cal_d2i:
                    last_stop_idx[c] = cal_d2i[ex_d_str]
                added += 1
                rets.append(net_r)

                pv = 1.0
                for dm, cv in pts_mtm:
                    if dm in mtm:
                        mtm[dm] += 10.0 * (cv - pv)
                    pv = cv

        ra = np.array(rets, float)
        ms = pd.Series([mtm[d] for d in cal_dates], index=cal_dates)
        s26 = ms[ms.index >= "2026-07-01"]
        mdd = _calc_mdd(ms.to_numpy(float))
        return (
            len(ra), (ra > 0).mean() * 100.0, ra.mean(), _calc_pf(ra),
            ms.sum(), mdd, (ms.sum() / mdd if mdd > 0 else 0), s26.sum()
        )

    for lbl, pc, ec in [("① M1 v1.0 (原44因子＋吊燈防呆)", "p_v1", "e_v1"), ("② M1 v2.0 (54因子Sponsor完全體＋吊燈防呆)", "p_v2", "e_v2")]:
        n, wr, avg, pf, eq, mdd, cal, eq26 = _sim_plan_b_portfolio(pc, ec)
        lines.append(
            f"• <b>{lbl}</b>\n"
            f"  └ {n}筆｜勝率 <b>{wr:.1f}%</b>｜均 <b>{avg:+.2f}%</b>｜PF <b>{pf}</b>｜"
            f"3年淨值 <b>{eq:+.1f}%</b> (盯市MDD -{mdd:.1f}% / 報風比 <b>{cal:.2f}x</b>)｜2026H2 <b>{eq26:+.1f}%</b>"
        )

    # 審計三：集保 C3a 週六生效後『僅在週五訊號 -> 次週一 09:00 開盤進場』無時差檢驗
    lines.extend(["━━━━━━━━━━━━━━━━━━", "🏦 <b>【審計三：集保大戶 C3a 週末公布後『統一週一開盤進場』無時差穩健度】</b>"])
    if "tdcc_big_chg2w" in df.columns:
        df["_wd"] = pd.to_datetime(df["date"]).dt.weekday
        # 週一收盤決策 (T+1 週二開盤進) vs 週五收盤引用前週 vs 僅每週首個交易日決策
        g_c = df.groupby("code", group_keys=False)
        df["_is_week_first"] = (pd.to_datetime(df["date"]).dt.to_period("W") != pd.to_datetime(g_c["date"].shift(1)).dt.to_period("W"))
        c3_cond = (df["tdcc_big_chg2w"] >= 1.0) & (df["tdcc_holder_chg2w_pct"] <= -1.0) & (df["bias_ma20"] >= -0.01) & (df["bias_ma20"] <= 0.07) & df["_is_week_first"]
        sub_c3 = df[c3_cond & df["fwd_ret_20d"].notna()].sort_values(["code", "date"])
        # 同股 20 交易日不疊倉
        picked_r, picked_d, last_dt = [], [], {}
        for _, r in sub_c3.iterrows():
            c, d = str(r["code"]), str(r["date"])
            if c in last_dt and (pd.to_datetime(d) - pd.to_datetime(last_dt[c])).days < 28:
                continue
            picked_r.append(float(r["fwd_ret_20d"]))
            picked_d.append(d)
            last_dt[c] = d
        ra = np.array(picked_r, float)
        oos_a = np.array([x for x, d in zip(picked_r, picked_d) if d >= "2024-01-01"], float)
        lines.append(
            f"• <b>C3a 嚴格週末生效後每週僅檢核一次 (不疊倉抱20日)</b>：5年 <b>{len(ra)}筆</b>｜"
            f"勝率 <b>{(ra>0).mean()*100:.1f}%</b>｜單筆均 <b>{ra.mean():+.2f}%</b>｜5年PF <b>{_calc_pf(ra)}</b>｜近3年OOS({len(oos_a)}筆) PF <b>{_calc_pf(oos_a)}</b>"
        )
    return lines


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261223)

    s1 = audit_tx_night_1m_5gates(start_5y, today_str, rng)
    s2 = audit_m1_v2_chandelier_and_tdcc_monday(start_5y, today_str)

    msg1 = "\n".join([f"🔬 <b>【夜盤 N1 五關審計 ＆ M1 v2.0 吊燈完全體實測】</b>（{today_str}）", "━━━━━━━━━━━━━━━━━━", *s1])
    msg2 = "\n".join(s2)
    print(msg1)
    print(msg2)
    send_telegram_text(msg1, label="夜盤N1五關1m審計")
    send_telegram_text(msg2, label="M1_v2吊燈與集保無時差審計")


if __name__ == "__main__":
    main()
