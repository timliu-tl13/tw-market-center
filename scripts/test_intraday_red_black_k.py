import os
import sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import send_telegram_text, TX_1M_CACHE_PATH
from build_and_backtest_intraday_breadth import (
    INTRADAY_FEAT_PATH,
    _clean_tx_1m_frame,
    simulate_tx_1m_intraday_trade,
    _summarize_trade_df
)
from quant_upgrades import calc_parkinson_range_pts

WEEKDAY_ZH = {0: "週一", 1: "週二", 2: "週三", 3: "週四", 4: "週五"}


def build_i2b_weekday_audit_data():
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        return pd.DataFrame(), {}

    tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
    tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
    tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])
    tx_day_groups = {str(d): grp for d, grp in tx_day.groupby("date", sort=False)}

    daily_ohlc = tx_day.groupby("date", as_index=False).agg(
        d_high=("max", "max"), d_low=("min", "min"), d_close=("close", "last")
    ).sort_values("date").reset_index(drop=True)

    highs = daily_ohlc["d_high"].to_numpy(dtype=float)
    lows = daily_ohlc["d_low"].to_numpy(dtype=float)
    closes = daily_ohlc["d_close"].to_numpy(dtype=float)
    dates = daily_ohlc["date"].astype(str).tolist()

    park_map = {}
    for i in range(1, len(dates)):
        pk = calc_parkinson_range_pts(highs[max(0, i - 5):i], lows[max(0, i - 5):i], closes[max(0, i - 5):i], window=5)
        park_map[dates[i]] = pk

    feat_df = pd.read_parquet(INTRADAY_FEAT_PATH).sort_values("date").reset_index(drop=True)
    feat_df["date"] = feat_df["date"].astype(str).str.slice(0, 10)
    feat_df["prev_park5_pts"] = feat_df["date"].map(park_map).fillna(feat_df["prev_atr3_pts"])
    feat_df["weekday"] = pd.to_datetime(feat_df["date"]).dt.weekday
    feat_df["year"] = feat_df["date"].str.slice(0, 4)
    return feat_df, tx_day_groups


def run_plan_b_verification():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    df, tx_day_groups = build_i2b_weekday_audit_data()
    if df.empty:
        print("⚠️ 找不到本地 1m/5m 快取，無法執行方案B跨年驗證。")
        return

    all_dates = sorted(df["date"].unique().tolist())
    i2b_mask = df.eval("(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65)", engine="python").fillna(False)

    full_rows = []
    half_wed_rows = []
    skip_wed_rows = []
    unshrinkable_wed_cnt = 0
    total_wed_cnt = 0

    for _, r in df[i2b_mask].iterrows():
        d = str(r["date"])
        wd = int(r["weekday"])
        yr = str(r["year"])
        tx_g = tx_day_groups.get(d)
        if tx_g is None:
            continue

        sl = float(np.clip(float(r["prev_park5_pts"]) * 0.55, 70.0, 900.0))
        res = simulate_tx_1m_intraday_trade(tx_g, "09:16", "short", sl_pts=sl, tp_pts=sl * 1.5, exit_time_str="13:30", cost_pts=6.0)
        if not res:
            continue

        row_base = {"date": d, "year": yr, "weekday": wd, "_sl": sl, "_r": float(res["net_pts"]) / sl, **res}
        full_rows.append(row_base)

        if wd == 2:
            total_wed_cnt += 1
            if sl * 10 > 5000:
                unshrinkable_wed_cnt += 1
            row_half = dict(row_base)
            row_half["net_pts"] = float(row_half["net_pts"]) * 0.5
            for k in ("r_mult", "net_r", "r"):
                if k in row_half and row_half[k] is not None:
                    row_half[k] = float(row_half[k]) * 0.5
            half_wed_rows.append(row_half)
        else:
            half_wed_rows.append(dict(row_base))
            skip_wed_rows.append(dict(row_base))

    tdf = pd.DataFrame(full_rows)
    lines = [
        f"🛡️ <b>【方案B 跨年一致性檢驗：I2b 週三結算避險】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📊 樣本區間：{df['date'].iloc[0]} ~ {df['date'].iloc[-1]}（共 {len(df)} 交易日）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>一、2024～2026 各年度「週三 vs. 非週三(一二四五)」表現</b>"
    ]

    for yr, grp in tdf.groupby("year"):
        g_wed = grp[grp["weekday"] == 2]
        g_non = grp[grp["weekday"] != 2]
        wed_txt = (
            f"{len(g_wed)}筆 / 勝率 {(g_wed['net_pts']>0).mean()*100:.1f}% / 均 {g_wed['net_pts'].mean():+.1f}點 / <b>{g_wed['_r'].sum():+.1f}R</b>"
            if not g_wed.empty else "0筆"
        )
        non_txt = (
            f"{len(g_non)}筆 / 勝率 {(g_non['net_pts']>0).mean()*100:.1f}% / 均 {g_non['net_pts'].mean():+.1f}點 / <b>{g_non['_r'].sum():+.1f}R</b>"
            if not g_non.empty else "0筆"
        )
        lines.extend([
            f"• <b>{yr} 年</b>：",
            f"  ├ 非週三：{non_txt}",
            f"  └ 週三結算：{wed_txt}"
        ])

    lines.append(
        f"📌 微台口數現實：週三 {total_wed_cnt} 筆中有 <b>{unshrinkable_wed_cnt} 筆</b> 單口風險 > 5,000元（降 0.5% 半倉仍卡在最低 1 口無法減倉）。"
    )

    lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        "<b>二、三種風控規則 3 年 1m 完整指標對決</b>"
    ])
    for title, rows_list in [
        ("原版 I2b（週一～五全做）", full_rows),
        ("理論半倉（週三 0.5R 權重）", half_wed_rows),
        ("🏆 方案B（週三 SKIP 休兵・僅一二四五）", skip_wed_rows),
    ]:
        s = _summarize_trade_df(pd.DataFrame(rows_list), all_dates)
        if s:
            lines.append(
                f"• <b>{title}</b>：{s['n']}筆｜勝率 <b>{s['wr']}%</b>｜均 <b>{s['avg_pts']:+.1f}點</b>｜"
                f"R-PF <b>{s['pf_r']}</b>｜R-夏普 <b>{s['sh_r']}</b>｜總 <b>{s['tot_r']:+.1f}R</b>｜MDD <b>-{s['mdd_r']}R</b>"
            )

    # 順手確認 09:30 I5-C (做多) 週三表現，確認不需跟著休兵
    i5_mask = df.eval("(tx_gap_pct <= -0.25) & (s30_core_bk <= 0.30) & (s30_tech_ret >= 0.30)", engine="python").fillna(False)
    i5_wed_r = []
    for _, r in df[i5_mask & (df["weekday"] == 2)].iterrows():
        tx_g = tx_day_groups.get(str(r["date"]))
        if tx_g is None:
            continue
        sl = float(np.clip(float(r["prev_atr3_pts"]) * 0.60, 70.0, 900.0))
        res = simulate_tx_1m_intraday_trade(tx_g, "09:31", "long", sl_pts=sl, tp_pts=None, exit_time_str="11:30", cost_pts=6.0)
        if res:
            i5_wed_r.append(float(res["net_pts"]) / sl)
    if i5_wed_r:
        i5_arr = np.asarray(i5_wed_r)
        lines.append(
            f"ℹ️ 附註檢核：09:30 I5-C（做多）於週三觸發 {len(i5_arr)} 筆，勝率 {(i5_arr>0).mean()*100:.1f}%、累計 {i5_arr.sum():+.1f}R，週三維持正常運作。"
        )

    msg = "\n".join(lines)
    print(msg)
    send_telegram_text(msg, label="方案B週三結算避險跨年驗證")


if __name__ == "__main__":
    run_plan_b_verification()
