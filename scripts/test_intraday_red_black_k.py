import os
import sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import send_telegram_text, TX_1M_CACHE_PATH, STOCK_CACHE_PATH
from build_and_backtest_intraday_breadth import (
    INTRADAY_FEAT_PATH,
    _clean_tx_1m_frame,
    simulate_tx_1m_intraday_trade,
    _summarize_trade_df
)
from quant_upgrades import calc_parkinson_range_pts

TSMC_5M_PATH = "data/kbar5m/2330.parquet"
WEEKDAY_ZH = {0: "週一", 1: "週二", 2: "週三", 3: "週四", 4: "週五"}


def _load_tsmc_intraday_map():
    """從本地 data/kbar5m/2330.parquet 提取台積電昨收與 09:00/09:15/09:30 即時報酬（0 API）"""
    if not os.path.exists(TSMC_5M_PATH):
        return {}
    try:
        df = pd.read_parquet(TSMC_5M_PATH)
        col_map = {}
        for c in df.columns:
            cl = str(c).lower().strip()
            if cl in ("minute", "kbar_time") and "time" not in df.columns:
                col_map[c] = "time"
        if col_map:
            df = df.rename(columns=col_map)
        if not {"date", "time", "open", "close"}.issubset(set(df.columns)):
            return {}

        df["date"] = df["date"].astype(str).str.slice(0, 10)
        df["t5"] = df["time"].astype(str).str.strip().str.slice(0, 5)
        df["open"] = pd.to_numeric(df["open"], errors="coerce")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df[(df["t5"] >= "09:00") & (df["t5"] <= "13:30") & (df["close"] > 0)].sort_values(["date", "t5"])

        daily_rows = []
        for d, g in df.groupby("date", sort=True):
            op = float(g.iloc[0]["open"])
            cl = float(g.iloc[-1]["close"])
            g15 = g[g["t5"] <= "09:15"]
            g30 = g[g["t5"] <= "09:30"]
            if op <= 0 or g15.empty or g30.empty:
                continue
            p15 = float(g15.iloc[-1]["close"])
            p30 = float(g30.iloc[-1]["close"])
            daily_rows.append({
                "date": str(d),
                "tsmc_open": op,
                "tsmc_close": cl,
                "tsmc_p15": p15,
                "tsmc_p30": p30,
                "tsmc_r15_open": (p15 - op) / op * 100.0,
                "tsmc_r30_open": (p30 - op) / op * 100.0,
            })
        tdf = pd.DataFrame(daily_rows).sort_values("date").reset_index(drop=True)
        tdf["tsmc_prev_c"] = tdf["tsmc_close"].shift(1)
        tdf["tsmc_chg15"] = (tdf["tsmc_p15"] - tdf["tsmc_prev_c"]) / tdf["tsmc_prev_c"] * 100.0
        tdf["tsmc_chg30"] = (tdf["tsmc_p30"] - tdf["tsmc_prev_c"]) / tdf["tsmc_prev_c"] * 100.0
        return tdf.set_index("date").to_dict("index")
    except Exception as e:
        print(f"⚠️ 讀取台積電 5m 快取警告：{e}")
        return {}


def build_study_dataset():
    """組裝 3 年台指 1m + 電金 5m + 動態合成『扣除台積電指數』+ Parkinson5 + 星期幾研究表"""
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        return pd.DataFrame(), {}

    tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
    tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
    tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])
    tx_day_groups = {str(d): grp for d, grp in tx_day.groupby("date", sort=False)}

    tsmc_map = _load_tsmc_intraday_map()

    rows = []
    for d, g in tx_day.groupby("date", sort=True):
        if len(g) < 60:
            continue
        open_0845 = float(g.iloc[0]["open"])
        d_high = float(g["max"].max())
        d_low = float(g["min"].min())
        close_1345 = float(g.iloc[-1]["close"])
        g_1330 = g[g["t5"] <= "13:30"]
        if g_1330.empty or open_0845 <= 0:
            continue
        close_1330 = float(g_1330.iloc[-1]["close"])

        def _snap(hhmm):
            sub = g[g["t5"] <= hhmm]
            if sub.empty:
                return None, None, None
            px = float(sub.iloc[-1]["close"])
            hi = float(sub["max"].max())
            lo = float(sub["min"].min())
            pos = (px - lo) / (hi - lo) if hi > lo else 0.5
            ret = (px - open_0845) / open_0845 * 100.0
            return px, ret, pos

        p15, r15, pos15 = _snap("09:15")
        p30, r30, pos30 = _snap("09:30")
        if None in (p15, p30):
            continue

        rows.append({
            "date": str(d),
            "open_0845": open_0845,
            "d_high": d_high,
            "d_low": d_low,
            "close_1330": close_1330,
            "close_1345": close_1345,
            "day_pts": close_1330 - open_0845,
            "is_red_k": int(close_1330 > open_0845),
            "is_black_k": int(close_1330 < open_0845),
            "p15": p15, "r15_tx": r15, "pos15": pos15, "rem15_pts": close_1330 - p15,
            "p30": p30, "r30_tx": r30, "pos30": pos30, "rem30_pts": close_1330 - p30,
        })

    base_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    base_df["tx_prev_c"] = base_df["close_1345"].shift(1)

    # 嚴格無偷看計算截至 T-1 日之 5 日 Parkinson 波動點數
    highs = base_df["d_high"].to_numpy(dtype=float)
    lows = base_df["d_low"].to_numpy(dtype=float)
    closes = base_df["close_1345"].to_numpy(dtype=float)
    park_list = [np.nan]
    for i in range(1, len(base_df)):
        pk = calc_parkinson_range_pts(highs[max(0, i - 5):i], lows[max(0, i - 5):i], closes[max(0, i - 5):i], window=5)
        park_list.append(pk if pk else np.nan)
    base_df["prev_park5_pts"] = park_list

    feat_df = pd.read_parquet(INTRADAY_FEAT_PATH)
    feat_df["date"] = feat_df["date"].astype(str).str.slice(0, 10)
    merged = base_df.merge(feat_df, on="date", how="inner").sort_values("date").reset_index(drop=True)
    merged["prev_park5_pts"] = merged["prev_park5_pts"].fillna(merged["prev_atr3_pts"])
    merged["weekday"] = pd.to_datetime(merged["date"]).dt.weekday

    # 合成「扣除台積電指數」盤中報酬（以 T-1 收盤動態估算台積電市值權重 w_tsmc，零未來函數）
    ex15_open_list, ex30_open_list = [], []
    ex15_chg_list, ex30_chg_list = [], []
    w_list = []

    for _, r in merged.iterrows():
        d = str(r["date"])
        t_info = tsmc_map.get(d, {})
        tx_prev = float(r["tx_prev_c"]) if pd.notna(r["tx_prev_c"]) and float(r["tx_prev_c"]) > 0 else 0.0
        tsmc_prev = float(t_info.get("tsmc_prev_c") or 0.0) if pd.notna(t_info.get("tsmc_prev_c")) else 0.0

        # 台積電約 259.3 億股，每 1 元約影響加權 7.9 點 -> 動態權重 = 7.9 * 2330昨收 / 指數昨收
        if tx_prev > 0 and tsmc_prev > 0:
            w = float(np.clip(7.9 * tsmc_prev / tx_prev, 0.24, 0.48))
        else:
            w = 0.35
        w_list.append(w)

        tsmc_r15 = float(t_info["tsmc_r15_open"]) if "tsmc_r15_open" in t_info else float(r.get("s15_tsmc_ret", 0.0))
        tsmc_r30 = float(t_info["tsmc_r30_open"]) if "tsmc_r30_open" in t_info else float(r.get("s30_tsmc_ret", tsmc_r15))

        ex15_open = (float(r["r15_tx"]) - w * tsmc_r15) / (1.0 - w)
        ex30_open = (float(r["r30_tx"]) - w * tsmc_r30) / (1.0 - w)
        ex15_open_list.append(ex15_open)
        ex30_open_list.append(ex30_open)

        if tx_prev > 0 and pd.notna(t_info.get("tsmc_chg15")):
            tx_chg15 = (float(r["p15"]) - tx_prev) / tx_prev * 100.0
            tx_chg30 = (float(r["p30"]) - tx_prev) / tx_prev * 100.0
            ex15_chg_list.append((tx_chg15 - w * float(t_info["tsmc_chg15"])) / (1.0 - w))
            ex30_chg_list.append((tx_chg30 - w * float(t_info["tsmc_chg30"])) / (1.0 - w))
        else:
            ex15_chg_list.append(np.nan)
            ex30_chg_list.append(np.nan)

    merged["w_tsmc"] = w_list
    merged["ex_tsmc_r15"] = ex15_open_list
    merged["ex_tsmc_r30"] = ex30_open_list
    merged["ex_tsmc_chg15"] = ex15_chg_list
    merged["ex_tsmc_chg30"] = ex30_chg_list
    merged["div15_tsmc"] = merged["s15_tsmc_ret"] - merged["ex_tsmc_r15"]

    return merged, tx_day_groups


def study_weekday_black_k(df, tx_day_groups):
    """實驗一：週一至週五黑K機率（台指3年＋個股5年＋I2b/I5-C各星期績效拆解）"""
    split_idx = int(len(df) * 0.60)
    df_oos = df.iloc[split_idx:]

    lines = ["<b>一、週一至週五「黑K日曆效應」實證</b>"]
    lines.append("📊 <b>台指日盤 (08:45➔13:30) 各星期收黑K率：</b>")
    for wd in range(5):
        sub_all = df[df["weekday"] == wd]
        sub_oos = df_oos[df_oos["weekday"] == wd]
        if sub_all.empty:
            continue
        bk_all = sub_all["is_black_k"].mean() * 100.0
        pts_all = sub_all["day_pts"].mean()
        bk_oos = sub_oos["is_black_k"].mean() * 100.0 if not sub_oos.empty else 0.0
        mark = "🖤" if bk_all >= 53.0 else ("❤️" if bk_all <= 47.0 else "⚪")
        lines.append(
            f"• {mark} <b>{WEEKDAY_ZH[wd]}</b>({len(sub_all)}日)：全期黑K <b>{bk_all:.1f}%</b> (均 {pts_all:+.1f}點)｜近期盲測黑K <b>{bk_oos:.1f}%</b>"
        )

    # 若本地有個股 5 年日 K 快取，同步驗證現貨個股哪一天最容易開高走低收黑 K
    if os.path.exists(STOCK_CACHE_PATH):
        try:
            sdf = pd.read_parquet(STOCK_CACHE_PATH, columns=["date", "open", "close"])
            sdf["open"] = pd.to_numeric(sdf["open"], errors="coerce")
            sdf["close"] = pd.to_numeric(sdf["close"], errors="coerce")
            sdf = sdf[(sdf["open"] > 0) & (sdf["close"] > 0)].copy()
            sdf["wd"] = pd.to_datetime(sdf["date"]).dt.weekday
            sdf["is_bk"] = (sdf["close"] < sdf["open"]).astype(float)
            st_parts = []
            for wd in range(5):
                g = sdf[sdf["wd"] == wd]
                if not g.empty:
                    st_parts.append(f"{WEEKDAY_ZH[wd]} <b>{g['is_bk'].mean()*100:.1f}%</b>")
            if st_parts:
                lines.append(f"📈 <b>個股現貨5年 ({len(sdf):,}筆) 收黑K率</b>：" + "｜".join(st_parts))
        except Exception:
            pass

    # 主力策略 I2b 與 I5-C 在週一至週五的表現拆解
    i2b_mask = df.eval("(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65)", engine="python").fillna(False)
    i2b_rows = []
    for _, r in df[i2b_mask].iterrows():
        d = str(r["date"])
        tx_g = tx_day_groups.get(d)
        if tx_g is None:
            continue
        sl = float(np.clip(float(r["prev_park5_pts"]) * 0.55, 70.0, 900.0))
        res = simulate_tx_1m_intraday_trade(tx_g, "09:16", "short", sl_pts=sl, tp_pts=sl * 1.5, exit_time_str="13:30", cost_pts=6.0)
        if res:
            i2b_rows.append({"weekday": int(r["weekday"]), "net_pts": res["net_pts"], "r_mult": res["net_pts"] / sl})

    if i2b_rows:
        idf = pd.DataFrame(i2b_rows)
        w_strs = []
        for wd in range(5):
            g = idf[idf["weekday"] == wd]
            if not g.empty:
                wr = (g["net_pts"] > 0).mean() * 100.0
                tot_r = g["r_mult"].sum()
                w_strs.append(f"• {WEEKDAY_ZH[wd]}：{len(g)}筆｜勝率 <b>{wr:.1f}%</b>｜均 {g['net_pts'].mean():+.1f}點｜累計 <b>{tot_r:+.1f}R</b>")
        lines.append("⚡ <b>09:15 I2b 台指空 (96筆) 各星期拆解：</b>")
        lines.extend(w_strs)

    return lines


def study_ex_tsmc_index(df, tx_day_groups):
    """實驗二：合成『大盤/台指扣除台積電指數』微結構對決"""
    split_idx = int(len(df) * 0.60)
    df_oos = df.iloc[split_idx:]
    all_dates = sorted(df["date"].unique().tolist())

    lines = [
        "━━━━━━━━━━━━━━━━━━",
        f"<b>二、合成「扣除台積電指數」微結構實測</b>（台積動態權重 {df['w_tsmc'].min()*100:.0f}%➔{df['w_tsmc'].max()*100:.0f}%）"
    ]

    # 1. 紅黑K與盤中續航對決
    scenarios = [
        ("09:15 真拉積假紅盤 (台指>開盤 但 扣台積≤-0.20%)", "(r15_tx > 0.0) & (ex_tsmc_r15 <= -0.20)", "black", "rem15_pts"),
        ("09:15 扣台積重挫共振 (台積≤0 & 扣台積≤-0.30%)", "(s15_tsmc_ret <= 0.0) & (ex_tsmc_r15 <= -0.30)", "black", "rem15_pts"),
        ("09:30 扣台積真擴散強多 (扣台積較開盤≥+0.35%)", "(ex_tsmc_r30 >= 0.35) & (s30_core_bk <= 0.25)", "red", "rem30_pts"),
        ("09:30 殺積盤非台積抗跌 (台指跳空≤-0.25% 但 扣台積≥+0.20%)", "(tx_gap_pct <= -0.25) & (ex_tsmc_r30 >= 0.20)", "red", "rem30_pts"),
    ]
    for label, expr, tdir, rcol in scenarios:
        m_all = df.eval(expr, engine="python").fillna(False)
        m_oos = df_oos.eval(expr, engine="python").fillna(False)
        h_all, h_oos = df[m_all], df_oos[m_oos]
        if len(h_all) < 12:
            lines.append(f"• {label}：3年僅觸發 {len(h_all)} 日（樣本過少）")
            continue
        if tdir == "black":
            k_all, rem_all, avg_all = h_all["is_black_k"].mean() * 100, (h_all[rcol] < 0).mean() * 100, (-h_all[rcol]).mean()
            k_oos = h_oos["is_black_k"].mean() * 100 if len(h_oos) > 0 else 0.0
            rem_oos = (h_oos[rcol] < 0).mean() * 100 if len(h_oos) > 0 else 0.0
            avg_oos = (-h_oos[rcol]).mean() if len(h_oos) > 0 else 0.0
            k_lbl, r_lbl = "收黑K", "續跌"
        else:
            k_all, rem_all, avg_all = h_all["is_red_k"].mean() * 100, (h_all[rcol] > 0).mean() * 100, h_all[rcol].mean()
            k_oos = h_oos["is_red_k"].mean() * 100 if len(h_oos) > 0 else 0.0
            rem_oos = (h_oos[rcol] > 0).mean() * 100 if len(h_oos) > 0 else 0.0
            avg_oos = h_oos[rcol].mean() if len(h_oos) > 0 else 0.0
            k_lbl, r_lbl = "收紅K", "續漲"

        lines.append(
            f"• <b>{label}</b>\n"
            f"  ├ 全期({len(h_all)}日)：{k_lbl} <b>{k_all:.1f}%</b>｜{r_lbl} <b>{rem_all:.1f}%</b> (均 {avg_all:+.1f}點)\n"
            f"  └ 盲測({len(h_oos)}日)：{k_lbl} <b>{k_oos:.1f}%</b>｜{r_lbl} <b>{rem_oos:.1f}%</b> (均 {avg_oos:+.1f}點)"
        )

    # 2. 直接用 1m 逐棒回測對決：I2b 與 I5-C 若換成/加入「扣除台積電指數」會不會更強？
    def _bt_1m(expr, entry_t, exit_t, direction, use_park, sl_mult, tp_r):
        sub = df[df.eval(expr, engine="python").fillna(False)]
        t_rows = []
        for _, r in sub.iterrows():
            tx_g = tx_day_groups.get(str(r["date"]))
            if tx_g is None:
                continue
            v_ref = float(r["prev_park5_pts"]) if use_park else float(r["prev_atr3_pts"])
            sl = float(np.clip(v_ref * sl_mult, 70.0, 900.0))
            tp = (sl * tp_r) if tp_r is not None else None
            res = simulate_tx_1m_intraday_trade(tx_g, entry_t, direction, sl_pts=sl, tp_pts=tp, exit_time_str=exit_t, cost_pts=6.0)
            if res:
                t_rows.append({"date": str(r["date"]), **res})
        return _summarize_trade_df(pd.DataFrame(t_rows), all_dates) if len(t_rows) >= 15 else None

    lines.append("⚔️ <b>1分K策略實戰對決（6大電子廣度 vs. 扣除台積電指數）：</b>")
    duels = [
        ("I2b 現有主力 (6大電子≥65%黑)", "(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65)", "09:16", "13:30", "short", True, 0.55, 1.5),
        ("I2b 改看扣台積 (扣台積≤-0.15%)", "(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (ex_tsmc_r15 <= -0.15)", "09:16", "13:30", "short", True, 0.55, 1.5),
        ("I2b 雙重確認 (6大電子≥65%黑 & 扣台積<0)", "(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65) & (ex_tsmc_r15 < 0.0)", "09:16", "13:30", "short", True, 0.55, 1.5),
        ("I5-C 現有主力 (電金≤30%黑 & 電子≥+0.3%)", "(tx_gap_pct <= -0.25) & (s30_core_bk <= 0.30) & (s30_tech_ret >= 0.30)", "09:31", "11:30", "long", False, 0.60, None),
        ("I5-C 改看扣台積 (扣台積≥+0.25% & 電金≤30%黑)", "(tx_gap_pct <= -0.25) & (s30_core_bk <= 0.30) & (ex_tsmc_r30 >= 0.25)", "09:31", "11:30", "long", False, 0.60, None),
    ]
    for title, expr, ent, ext, dirc, upk, sm, tpr in duels:
        s = _bt_1m(expr, ent, ext, dirc, upk, sm, tpr)
        if s:
            lines.append(
                f"• <b>{title}</b>：{s['n']}筆｜勝率 <b>{s['wr']}%</b>｜R-PF <b>{s['pf_r']}</b>｜R-夏普 <b>{s['sh_r']}</b>｜總 <b>{s['tot_r']:+.1f}R</b>｜MDD -{s['mdd_r']}R"
            )

    return lines


def run_combined_study():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    df, tx_day_groups = build_study_dataset()
    if df.empty or len(df) < 80:
        print("⚠️ 本地 1m/5m 樣本不足，無法執行研究。")
        return

    split_d = df.iloc[int(len(df) * 0.60)]["date"]
    header = [
        f"🧪 <b>【星期幾黑K效應 ＋ 扣除台積電指數 實證報告】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📊 樣本：{df['date'].iloc[0]} ~ {df['date'].iloc[-1]}（共 <b>{len(df)} 日</b>｜盲測起點 {split_d}）",
        "━━━━━━━━━━━━━━━━━━",
    ]
    part1 = study_weekday_black_k(df, tx_day_groups)
    part2 = study_ex_tsmc_index(df, tx_day_groups)

    msg = "\n".join(header + part1 + part2)
    print(msg)
    send_telegram_text(msg, label="星期效應與扣除台積電實證報告")


if __name__ == "__main__":
    run_combined_study()
