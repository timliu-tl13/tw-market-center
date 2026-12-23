import os
import sys
import warnings
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    send_telegram_text,
    TX_1M_CACHE_PATH,
)

MC_PERMS = 5000
NY_TZ = ZoneInfo("America/New_York")
TW_TZ = ZoneInfo("Asia/Taipei")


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


def get_us_open_tw_hm(date_str):
    """依美東夏令/冬令時制，自動換算該日美股 09:30 開盤對應之台灣時間 (21:30 或 22:30)"""
    dt_d = datetime.strptime(date_str, "%Y-%m-%d")
    ny_open = datetime(dt_d.year, dt_d.month, dt_d.day, 9, 30, tzinfo=NY_TZ)
    tw_open = ny_open.astimezone(TW_TZ)
    return tw_open.hour, tw_open.minute


def _hm_to_night_min(t5_str):
    """將夜盤時間 HH:MM 轉為自 15:00 起算之連續分鐘數 (15:00=0, 00:00=540, 05:00=840)"""
    hh = int(t5_str[:2])
    mm = int(t5_str[3:5])
    if hh >= 15:
        return (hh - 15) * 60 + mm
    return (hh + 9) * 60 + mm


def _hm_to_day_min(t5_str):
    """將日盤時間 HH:MM 轉為自 08:45 起算之連續分鐘數"""
    hh = int(t5_str[:2])
    mm = int(t5_str[3:5])
    return (hh * 60 + mm) - (8 * 60 + 45)


def prepare_tx_1m_sessions(start_5y):
    """載入 tx_1m_5y.parquet，自動校驗時間戳並切分出每個交易日的日盤與夜盤 1m 序列"""
    if not os.path.exists(TX_1M_CACHE_PATH):
        raise FileNotFoundError(f"找不到 {TX_1M_CACHE_PATH}")

    m1 = pd.read_parquet(TX_1M_CACHE_PATH)
    m1["date"] = m1["date"].astype(str).str.slice(0, 10)
    m1["t5"] = m1["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close"):
        m1[c] = pd.to_numeric(m1[c], errors="coerce")
    m1 = m1[(m1["close"] > 0) & (m1["date"] >= start_5y)].sort_values(["date", "t5"]).reset_index(drop=True)

    # 日盤 OHLC 與 MA20 趨勢基準（嚴格用前一日收盤確立 MA20，零偷看）
    day_bars = m1[(m1["t5"] >= "08:45") & (m1["t5"] <= "13:45")].copy()
    day_ohlc = day_bars.groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    day_ohlc = day_ohlc[day_ohlc["cnt"] >= 60].sort_values("date").reset_index(drop=True)
    day_ohlc["ma20"] = day_ohlc["d_cl"].rolling(20).mean()
    day_ohlc["prev_above_ma20"] = (day_ohlc["d_cl"].shift(1) > day_ohlc["ma20"].shift(1))
    day_ohlc["curr_above_ma20"] = (day_ohlc["d_cl"] > day_ohlc["ma20"])

    # 自動校驗夜盤時間戳歸屬
    op1500 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = day_ohlc[["date", "d_cl"]].merge(op1500, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    gap_cal = float((chk["op15"] - chk["d_cl"]).abs().median())
    gap_taifex = float((chk["op15"] - chk["prev_cl"]).abs().median())
    is_calendar_ts = gap_cal <= gap_taifex

    td_list = day_ohlc["date"].tolist()
    day_by_d = {str(d): g[["t5", "open", "max", "min", "close"]].reset_index(drop=True) for d, g in day_bars.groupby("date", sort=False)}
    aft_by_d = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] >= "15:00"].groupby("date", sort=False)}
    morn_by_d = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] <= "05:00"].groupby("date", sort=False)}
    all_1m_dates = sorted(m1["date"].unique().tolist())

    night_sessions = {}
    for i in range(len(td_list) - 1):
        d_cur = td_list[i]
        d_nxt = td_list[i + 1]
        segs = []
        if is_calendar_ts:
            if d_cur in aft_by_d:
                segs.append(aft_by_d[d_cur])
            for dm in all_1m_dates:
                if d_cur < dm <= d_nxt and dm in morn_by_d:
                    segs.append(morn_by_d[dm])
        else:
            if d_nxt in aft_by_d:
                segs.append(aft_by_d[d_nxt])
            if d_nxt in morn_by_d:
                segs.append(morn_by_d[d_nxt])
        if segs:
            ndf = pd.concat(segs, ignore_index=True)
            if len(ndf) >= 60:
                ndf["nmin"] = [_hm_to_night_min(t) for t in ndf["t5"].to_numpy(str)]
                night_sessions[d_cur] = ndf

    day_sessions = {}
    for d_cur, ddf in day_by_d.items():
        if len(ddf) >= 60:
            ddf = ddf.copy()
            ddf["dmin"] = [_hm_to_day_min(t) for t in ddf["t5"].to_numpy(str)]
            day_sessions[d_cur] = ddf

    return day_ohlc, day_sessions, night_sessions, is_calendar_ts


def simulate_ib_extension_session(
    sess_df,
    min_col,
    ib_start_m,
    ib_end_m,
    cutoff_m,
    exit_m,
    buf_ratio=0.15,
    sl_ratio=0.50,
    tp_ratio=1.00,
    min_ib_pts=30.0,
    max_ib_pts=450.0,
    min_sl_pts=50.0,
    max_sl_pts=350.0,
    side_mode="both",
    scale_out_tp1=None,
    breakeven_trig=None,
):
    """
    嚴格逐分鐘 1m 模擬『區間緩衝突破 (IB/ORB Extension Breakout)』：
    - 建立 [ib_start_m, ib_end_m) 區間高低點
    - 在 [ib_end_m, cutoff_m] 之間等待價格突破區間外緣 buf_ratio * IB_Range（過濾邊緣洗盤）
    - 觸發當根以觸發價（跳空則以開盤價）進場，逐分鐘檢核 SL / TP / 分批停利 / 保本，並於 exit_m 準時平倉
    """
    mins = sess_df[min_col].to_numpy(int)
    ops = sess_df["open"].to_numpy(float)
    his = sess_df["max"].to_numpy(float)
    los = sess_df["min"].to_numpy(float)
    cls = sess_df["close"].to_numpy(float)

    ib_mask = (mins >= ib_start_m) & (mins < ib_end_m)
    if ib_mask.sum() < 5:
        return None
    ib_hi = float(his[ib_mask].max())
    ib_lo = float(los[ib_mask].min())
    ib_rng = ib_hi - ib_lo
    if ib_rng < min_ib_pts or ib_rng > max_ib_pts:
        return None

    long_trig = ib_hi + buf_ratio * ib_rng
    short_trig = ib_lo - buf_ratio * ib_rng
    sl_pts = float(np.clip(sl_ratio * ib_rng, min_sl_pts, max_sl_pts))
    tp_pts = float(tp_ratio * ib_rng)
    tp1_pts = float(scale_out_tp1 * ib_rng) if scale_out_tp1 is not None else None
    be_pts = float(breakeven_trig * ib_rng) if breakeven_trig is not None else None

    en_idx, direction, en_p = None, None, None
    allow_long = side_mode in ("both", "long")
    allow_short = side_mode in ("both", "short")

    for k in range(len(mins)):
        mk = mins[k]
        if mk < ib_end_m:
            continue
        if mk > cutoff_m:
            break
        hit_l = allow_long and (his[k] >= long_trig)
        hit_s = allow_short and (los[k] <= short_trig)
        if hit_l and hit_s:
            return None
        if hit_l:
            en_idx = k
            direction = 1
            en_p = max(float(ops[k]), long_trig)
            break
        if hit_s:
            en_idx = k
            direction = -1
            en_p = min(float(ops[k]), short_trig)
            break

    if en_idx is None:
        return None

    cur_sl = sl_pts
    tp1_done = False
    half_pnl = 0.0
    raw_pnl = None
    last_valid_cl = en_p

    for k in range(en_idx, len(mins)):
        mk = mins[k]
        if mk > exit_m:
            break
        last_valid_cl = float(cls[k])

        if k > en_idx:
            op_pnl = direction * (float(ops[k]) - en_p)
            if op_pnl <= -cur_sl:
                rem = op_pnl
                raw_pnl = (0.5 * half_pnl + 0.5 * rem) if tp1_done else rem
                break
            if op_pnl >= tp_pts:
                rem = op_pnl
                raw_pnl = (0.5 * half_pnl + 0.5 * rem) if tp1_done else rem
                break

        worst_pnl = direction * ((float(los[k]) - en_p) if direction == 1 else (float(his[k]) - en_p))
        best_pnl = direction * ((float(his[k]) - en_p) if direction == 1 else (float(los[k]) - en_p))

        # 保守原則：同根同時觸及停損與停利時，優先判停損
        if worst_pnl <= -cur_sl:
            rem = -cur_sl
            raw_pnl = (0.5 * half_pnl + 0.5 * rem) if tp1_done else rem
            break

        if (tp1_pts is not None) and (not tp1_done) and (best_pnl >= tp1_pts):
            tp1_done = True
            half_pnl = tp1_pts
            cur_sl = min(cur_sl, 0.0)

        if (be_pts is not None) and (best_pnl >= be_pts):
            cur_sl = min(cur_sl, 0.0)

        if best_pnl >= tp_pts:
            rem = tp_pts
            raw_pnl = (0.5 * half_pnl + 0.5 * rem) if tp1_done else rem
            break

    if raw_pnl is None:
        rem = direction * (last_valid_cl - en_p)
        raw_pnl = (0.5 * half_pnl + 0.5 * rem) if tp1_done else rem

    net6 = raw_pnl - 6.0
    net12 = raw_pnl - 12.0
    return {
        "dir": direction,
        "ib_rng": ib_rng,
        "sl_pts": sl_pts,
        "net6": net6,
        "net12": net12,
        "r6": net6 / sl_pts,
        "r12": net12 / sl_pts,
    }


def run_strategy_variant(day_ohlc, day_sessions, night_sessions, cfg):
    """跑完指定策略配置之全 5 年逐分鐘回測"""
    trades = []
    mode_sess = cfg["session"]
    trend_filter = cfg.get("trend_filter", False)

    for _, row in day_ohlc.iterrows():
        d_str = str(row["date"])
        if mode_sess in ("us_night", "eu_night"):
            sdf = night_sessions.get(d_str)
            if sdf is None:
                continue
            above_ma = bool(row["curr_above_ma20"]) if pd.notna(row["curr_above_ma20"]) else None
            if mode_sess == "us_night":
                us_h, us_m = get_us_open_tw_hm(d_str)
                ib_s = (us_h - 15) * 60 + us_m
            else:
                ib_s = 0  # 15:00
            ib_e = ib_s + cfg["ib_mins"]
            cut_m = ib_e + cfg["cutoff_after_ib"]
            ex_m = cfg["exit_m"]
            min_col = "nmin"
        else:
            sdf = day_sessions.get(d_str)
            if sdf is None:
                continue
            above_ma = bool(row["prev_above_ma20"]) if pd.notna(row["prev_above_ma20"]) else None
            ib_s = 0  # 08:45
            ib_e = cfg["ib_mins"]
            cut_m = ib_e + cfg["cutoff_after_ib"]
            ex_m = 285  # 13:30
            min_col = "dmin"

        side_m = cfg.get("side_mode", "both")
        if trend_filter:
            if above_ma is None:
                continue
            if side_m == "both":
                side_m = "long" if above_ma else "short"
            elif side_m == "long" and not above_ma:
                continue
            elif side_m == "short" and above_ma:
                continue

        res = simulate_ib_extension_session(
            sdf,
            min_col=min_col,
            ib_start_m=ib_s,
            ib_end_m=ib_e,
            cutoff_m=cut_m,
            exit_m=ex_m,
            buf_ratio=cfg["buf_ratio"],
            sl_ratio=cfg["sl_ratio"],
            tp_ratio=cfg["tp_ratio"],
            side_mode=side_m,
            scale_out_tp1=cfg.get("scale_out_tp1"),
            breakeven_trig=cfg.get("breakeven_trig"),
        )
        if res is not None:
            res["date"] = d_str
            trades.append(res)
    return trades


def summarize_trades(name, trades):
    if len(trades) < 15:
        return f"• {name}：樣本不足 ({len(trades)}筆)", None
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    p6 = np.array([t["net6"] for t in trades], float)
    dates = np.array([t["date"] for t in trades], str)
    oos_r6 = r6[dates >= "2024-01-01"]

    pf6 = _calc_pf(r6)
    pf12 = _calc_pf(r12)
    oos_pf = _calc_pf(oos_r6) if len(oos_r6) >= 10 else 0.0
    wr = round(float((p6 > 0).mean() * 100.0), 1)
    avg_p = round(float(p6.mean()), 1)
    tot_p = int(round(float(p6.sum()), 0))

    tag = "🏆進五關" if (pf6 >= 1.25 and oos_pf >= 1.20 and pf12 >= 1.10) else ("🔍觀察" if pf6 >= 1.10 else "❌無效")
    line = (
        f"• <b>{name}</b>｜<b>{tag}</b>\n"
        f"  └ {len(trades)}筆｜勝率 <b>{wr}%</b>｜均 <b>{avg_p:+.1f}點</b>｜總 <b>{tot_p:+,}點</b>｜"
        f"R-PF <b>{pf6}</b> (近3年OOS <b>{oos_pf}</b> / 12點滑價 <b>{pf12}</b>)"
    )
    return line, {"name": name, "trades": trades, "pf6": pf6, "pf12": pf12, "oos_pf": oos_pf, "n": len(trades)}


def run_5gates_audit_on_best(best_info, cfg, day_ohlc, day_sessions, night_sessions, rng):
    """對最強候選執行自營商五關 ＋ 蒙地卡羅審計"""
    trs = best_info["trades"]
    n_tr = len(trs)
    r6 = np.array([t["r6"] for t in trs], float)
    r12 = np.array([t["r12"] for t in trs], float)
    dates_tr = [t["date"] for t in trs]

    # Gate 1: 前 60% IS / 後 40% OOS & 3 等分區間
    sp60 = int(n_tr * 0.60)
    is_r, oos_r = r6[:sp60], r6[sp60:]
    oos_pf = _calc_pf(oos_r)
    eras = np.array_split(r6, 3)
    era_pos = sum(1 for e in eras if e.sum() > 0)
    g1_ok = (is_r.sum() > 0) and (oos_r.sum() > 0) and (oos_pf >= 1.15) and (era_pos >= 2)

    # Gate 2: 去極端值 (去 Top 5%) ＋ 12 點雙倍滑價 PF >= 1.10
    k_top = max(2, int(np.ceil(n_tr * 0.05)))
    pf_trim = _calc_pf(np.sort(r6)[:-k_top])
    pf_2x = _calc_pf(r12)
    yr_s = pd.Series(r6).groupby([d[:4] for d in dates_tr]).sum()
    max_yr_share = float(yr_s.max() / max(1e-9, r6.sum())) if r6.sum() > 0 else 1.0
    g2_ok = (pf_2x >= 1.10) and ((pf_trim >= 1.05) or (max_yr_share <= 0.65))

    # Gate 3: 2D 參數高原 (buf_ratio ±15% × sl_ratio ±15%)
    nb_pfs = []
    for bm in (0.85, 1.15):
        for sm in (0.85, 1.15):
            nb_cfg = dict(cfg)
            nb_cfg["buf_ratio"] = round(cfg["buf_ratio"] * bm, 4)
            nb_cfg["sl_ratio"] = round(cfg["sl_ratio"] * sm, 4)
            nb_trs = run_strategy_variant(day_ohlc, day_sessions, night_sessions, nb_cfg)
            nb_pfs.append(_calc_pf([t["r6"] for t in nb_trs]))
    g3_ok = all(p > 1.0 for p in nb_pfs) and (float(np.median(nb_pfs)) >= 1.15)

    # Gate 4: 蒙地卡羅 I — 符號隨機翻轉檢定 (5,000 次，檢驗方向選時是否顯著優於隨機猜方向)
    real_sum = float(r6.sum())
    signs = rng.choice([-1.0, 1.0], size=(MC_PERMS, n_tr))
    cost_r = np.array([6.0 / t["sl_pts"] for t in trs], float)
    gross_r = r6 + cost_r
    rand_sums = (signs * gross_r[None, :] - cost_r[None, :]).sum(axis=1)
    p_val = round(float((np.sum(rand_sums >= real_sum) + 1) / (MC_PERMS + 1)), 4)
    g4_ok = p_val <= 0.05

    # Gate 5: 蒙地卡羅 II (Block=3 環狀重抽 5,000 次 @ B級 0.50% 單筆風險預算)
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
    g5_ok = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (pos_rate >= 90.0)

    passed_cnt = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    verdict = "🏆 通過五關審計（具備上線潛力）" if (passed_cnt >= 4 and g4_ok) else "❌ 未過五關（淘汰不納編）"

    return [
        "━━━━━━━━━━━━━━━━━━",
        f"⚖️ <b>最強候選【{best_info['name'].split('｜')[0]}】五關審計：{passed_cnt}/5 關｜{verdict}</b>",
        f"  ├ G1 時序盲測：{'✅' if g1_ok else '❌'} (後40% OOS-PF <b>{oos_pf}</b>｜3分段獲利 {era_pos}/3)",
        f"  ├ G2 極端與滑價：{'✅' if g2_ok else '❌'} (去Top5% PF <b>{pf_trim}</b>｜單年佔比 {max_yr_share*100:.0f}%｜12點雙倍滑價PF <b>{pf_2x}</b>)",
        f"  ├ G3 2D參數高原：{'✅' if g3_ok else '❌'} (鄰域4組中位PF <b>{np.median(nb_pfs):.2f}</b> / 最低 {min(nb_pfs):.2f})",
        f"  ├ G4 隨機方向MC：{'✅' if g4_ok else '❌'} (5,000次隨機翻轉檢定 <b>p={p_val:.4f}</b>)",
        f"  └ G5 區塊MC風控：{'✅' if g5_ok else '❌'} (0.5%倉位 MC95 MDD <b>-{mc95_mdd}%</b> / MC99 -{mc99_mdd}% / 正路徑 {pos_rate}%)",
    ]


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261223)

    day_ohlc, day_sessions, night_sessions, _ = prepare_tx_1m_sessions(start_5y)

    configs = [
        # 1. 美股開盤 30m IB 緩衝突破 (Edgeful #6 / #2 改良：自動適配夏令21:30/冬令22:30，NY 12:00截止)
        {
            "name": "US1a｜美股開盤30m IB緩衝突破(雙向・高盈虧比2:1)",
            "session": "us_night", "ib_mins": 30, "cutoff_after_ib": 120, "exit_m": 830,
            "buf_ratio": 0.15, "sl_ratio": 0.50, "tp_ratio": 1.00, "side_mode": "both",
        },
        {
            "name": "US1b｜美股開盤30m IB緩衝突破(順日線MA20趨勢)",
            "session": "us_night", "ib_mins": 30, "cutoff_after_ib": 120, "exit_m": 830,
            "buf_ratio": 0.15, "sl_ratio": 0.50, "tp_ratio": 1.00, "side_mode": "both", "trend_filter": True,
        },
        {
            "name": "US1c｜美股開盤30m IB緩衝突破(純做多・防台指多頭漂移)",
            "session": "us_night", "ib_mins": 30, "cutoff_after_ib": 120, "exit_m": 830,
            "buf_ratio": 0.15, "sl_ratio": 0.50, "tp_ratio": 1.00, "side_mode": "long",
        },
        {
            "name": "US1d｜美股開盤30m IB緩衝突破(2口分批停利0.5x/1.0x)",
            "session": "us_night", "ib_mins": 30, "cutoff_after_ib": 120, "exit_m": 830,
            "buf_ratio": 0.15, "sl_ratio": 0.60, "tp_ratio": 1.00, "side_mode": "both", "scale_out_tp1": 0.50,
        },
        # 2. 美股開盤 15m ORB 窄停損高盈虧比 (Edgeful #5 改良)
        {
            "name": "US2｜美股開盤15m ORB緩衝窄停損(雙向・2:1)",
            "session": "us_night", "ib_mins": 15, "cutoff_after_ib": 105, "exit_m": 830,
            "buf_ratio": 0.10, "sl_ratio": 0.40, "tp_ratio": 0.80, "side_mode": "both",
        },
        # 3. 歐盤/台指夜盤 15:00 開盤 30m IB 緩衝突破 (Edgeful #3/#4 倫敦盤改良，21:25美股前平倉)
        {
            "name": "EU1｜台指夜盤15:00開盤30m IB緩衝突破(21:25美股前平)",
            "session": "eu_night", "ib_mins": 30, "cutoff_after_ib": 120, "exit_m": 385,
            "buf_ratio": 0.15, "sl_ratio": 0.50, "tp_ratio": 1.00, "side_mode": "both",
        },
        # 4. 台指日盤 08:45 開盤 30m IB 緩衝突破 (09:15後突破、10:30截止、13:30平)
        {
            "name": "TW1a｜台指日盤08:45開盤30m IB緩衝突破(雙向・10:30截止)",
            "session": "tw_day", "ib_mins": 30, "cutoff_after_ib": 75, "exit_m": 285,
            "buf_ratio": 0.15, "sl_ratio": 0.50, "tp_ratio": 1.00, "side_mode": "both",
        },
        {
            "name": "TW1b｜台指日盤08:45開盤30m IB緩衝突破(順MA20趨勢)",
            "session": "tw_day", "ib_mins": 30, "cutoff_after_ib": 75, "exit_m": 285,
            "buf_ratio": 0.15, "sl_ratio": 0.50, "tp_ratio": 1.00, "side_mode": "both", "trend_filter": True,
        },
    ]

    lines = [
        f"🔬 <b>【Edgeful 結構啟發：台指日/夜盤 IB 緩衝突破 ＋ 進場截止時間 1分K 5年無偷看實測】</b>（{today_str}）",
        f"📦 樣本：日盤 <b>{len(day_sessions)}</b> 日｜夜盤 <b>{len(night_sessions)}</b> 晚（美股夏令21:30／冬令22:30自動校準・不依星期擬合）",
        "━━━━━━━━━━━━━━━━━━",
    ]

    best_info, best_cfg = None, None
    for cfg in configs:
        trs = run_strategy_variant(day_ohlc, day_sessions, night_sessions, cfg)
        txt, info = summarize_trades(cfg["name"], trs)
        lines.append(txt)
        if info is not None and info["n"] >= 40:
            if best_info is None or info["pf6"] > best_info["pf6"]:
                best_info, best_cfg = info, cfg

    if best_info is not None and best_info["pf6"] >= 1.15:
        lines.extend(run_5gates_audit_on_best(best_info, best_cfg, day_ohlc, day_sessions, night_sessions, rng))
    else:
        lines.extend([
            "━━━━━━━━━━━━━━━━━━",
            "⚖️ <b>五關審計判決</b>：全數變體 5 年 R-PF 皆未達 1.15 基本門檻，證實純價量 IB/ORB 緩衝突破在台指期（含 6 點摩擦）缺乏穩定 Alpha，無須納編。"
        ])

    out = "\n".join(lines)
    print(out)
    send_telegram_text(out, label="台指IB緩衝突破1m實測")


if __name__ == "__main__":
    main()
