import os
import sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import send_telegram_text, TX_1M_CACHE_PATH
from build_and_backtest_intraday_breadth import INTRADAY_FEAT_PATH, _clean_tx_1m_frame


def build_red_black_dataset():
    """以本地 3 年台指 1m + 10大電金 5m 特徵庫組裝無未來函數日內紅黑K研究表（0 API）"""
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        return pd.DataFrame()

    tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
    tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
    tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])

    rows = []
    for d, g in tx_day.groupby("date", sort=True):
        if len(g) < 60:
            continue
        open_0845 = float(g.iloc[0]["open"])
        # 取最接近 13:30 的收盤價作為日盤平倉價（對齊實盤 13:30 觀察點）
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
        p60, r60, pos60 = _snap("10:00")
        if None in (p15, p30, p60):
            continue

        rows.append({
            "date": str(d),
            "open_0845": open_0845,
            "close_1330": close_1330,
            "is_red_k": int(close_1330 > open_0845),
            "is_black_k": int(close_1330 < open_0845),
            "r15_tx": r15, "pos15": pos15, "rem15_pts": close_1330 - p15,
            "r30_tx": r30, "pos30": pos30, "rem30_pts": close_1330 - p30,
            "r60_tx": r60, "pos60": pos60, "rem60_pts": close_1330 - p60,
        })

    base_df = pd.DataFrame(rows)
    feat_df = pd.read_parquet(INTRADAY_FEAT_PATH)
    feat_df["date"] = feat_df["date"].astype(str).str.slice(0, 10)
    merged = base_df.merge(feat_df, on="date", how="inner").sort_values("date").reset_index(drop=True)
    return merged


def eval_signal_is_oos(df, label, expr, target_dir, rem_col):
    """將 3 年樣本切為前 60% 訓練期 / 後 40% 盲測期，同時檢驗『全日紅黑K機率』與『剩餘盤中續漲/續跌機率』"""
    split_idx = int(len(df) * 0.60)
    df_is = df.iloc[:split_idx]
    df_oos = df.iloc[split_idx:]

    def _calc(sub_df):
        try:
            m = sub_df.eval(expr, engine="python").fillna(False).astype(bool)
        except Exception:
            return None
        hit = sub_df[m]
        n = len(hit)
        if n == 0:
            return {"n": 0}
        if target_dir == "red":
            k_rate = float(hit["is_red_k"].mean() * 100.0)
            rem_rate = float((hit[rem_col] > 0).mean() * 100.0)
            rem_avg = float(hit[rem_col].mean())
        else:
            k_rate = float(hit["is_black_k"].mean() * 100.0)
            rem_rate = float((hit[rem_col] < 0).mean() * 100.0)
            rem_avg = float((-hit[rem_col]).mean())
        return {"n": n, "k_rate": round(k_rate, 1), "rem_rate": round(rem_rate, 1), "rem_avg": round(rem_avg, 1)}

    s_all = _calc(df)
    s_is = _calc(df_is)
    s_oos = _calc(df_oos)
    if not s_all or s_all["n"] < 15:
        return None

    oos_ok = (s_oos["n"] >= 8) and (s_oos["k_rate"] >= 65.0) and (s_oos["rem_rate"] >= 55.0) and (s_oos["rem_avg"] > 15.0)
    badge = "🔥 可上線" if oos_ok else ("✅ 參考" if (s_oos["n"] >= 8 and s_oos["k_rate"] >= 62.0) else "⚪ 偏隨機")
    k_txt = "收紅K" if target_dir == "red" else "收黑K"
    rem_txt = "續漲" if target_dir == "red" else "續跌"

    return (
        f"• <b>{label}</b>｜{badge}\n"
        f"   ├ 全樣本({s_all['n']}日)：{k_txt} <b>{s_all['k_rate']}%</b>｜剩餘盤中{rem_txt} <b>{s_all['rem_rate']}%</b> (均 {s_all['rem_avg']:+.1f}點)\n"
        f"   └ 盲測OOS({s_oos['n']}日)：{k_txt} <b>{s_oos['k_rate']}%</b>｜剩餘盤中{rem_txt} <b>{s_oos['rem_rate']}%</b> (均 {s_oos['rem_avg']:+.1f}點)"
    )


def run_red_black_k_study():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    df = build_red_black_dataset()
    if df.empty or len(df) < 80:
        print("⚠️ 本地 1m/5m 樣本不足，無法執行紅黑K機率實測。")
        return

    base_red = round(float(df["is_red_k"].mean() * 100.0), 1)
    base_blk = round(float(df["is_black_k"].mean() * 100.0), 1)
    split_d = df.iloc[int(len(df) * 0.60)]["date"]

    tests = [
        # 09:15 判斷
        ("09:15 強多共振 (台指>開+0.3% & 台積>0 & 電子≤20%黑)", "(r15_tx >= 0.30) & (s15_tsmc_ret > 0.0) & (s15_tech_bk <= 0.20)", "red", "rem15_pts"),
        ("09:15 強空共振 (台指<開-0.3% & 台積≤0 & 電子≥65%黑)", "(r15_tx <= -0.30) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65)", "black", "rem15_pts"),
        ("09:15 開高翻黑誘多 (跳空≥0.15% & 台積≤0 & 電子≥65%黑)", "(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65)", "black", "rem15_pts"),
        # 09:30 判斷
        ("09:30 多方主導 (台指>開+0.4% & 站早盤高70% & 電金≤30%黑)", "(r30_tx >= 0.40) & (pos30 >= 0.70) & (s30_core_bk <= 0.30)", "red", "rem30_pts"),
        ("09:30 空方主導 (台指<開-0.4% & 壓早盤低30% & 電金≥70%黑)", "(r30_tx <= -0.40) & (pos30 <= 0.30) & (s30_core_bk >= 0.70)", "black", "rem30_pts"),
        ("09:30 強電子推升 (6大電子均漲≥+0.5% & 電金≤20%黑)", "(s30_tech_ret >= 0.50) & (s30_core_bk <= 0.20)", "red", "rem30_pts"),
        ("09:30 強電子下殺 (6大電子均跌≤-0.5% & 電金≥80%黑)", "(s30_tech_ret <= -0.50) & (s30_core_bk >= 0.80)", "black", "rem30_pts"),
        # 10:00 判斷
        ("10:00 單邊多頭日 (台指>開+0.6% & 站10點高75% & 電金≤30%黑)", "(r60_tx >= 0.60) & (pos60 >= 0.75) & (s30_core_bk <= 0.30)", "red", "rem60_pts"),
        ("10:00 單邊空頭日 (台指<開-0.6% & 壓10點低25% & 電金≥70%黑)", "(r60_tx <= -0.60) & (pos60 <= 0.25) & (s30_core_bk >= 0.70)", "black", "rem60_pts"),
    ]

    lines = [
        f"🔮 <b>【早盤紅黑K機率儀表板・3年盲測實證】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📊 樣本：{df['date'].iloc[0]} ~ {df['date'].iloc[-1]}（共 <b>{len(df)} 日</b>｜盲測起點 {split_d}）",
        f"⚖️ 自然基準率：收紅K <b>{base_red}%</b>｜收黑K <b>{base_blk}%</b>",
        "━━━━━━━━━━━━━━━━━━",
    ]
    for label, expr, tdir, rcol in tests:
        res_line = eval_signal_is_oos(df, label, expr, tdir, rcol)
        if res_line:
            lines.append(res_line)

    lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        "💡 判讀標準：盲測 OOS 達「全日紅黑K ≥65% 且 剩餘盤中續走 ≥55%、均點 >+15點」者，才具備實戰加減碼參考價值，可直接接進 09:15 / 09:30 Telegram 雷達。"
    ])

    msg = "\n".join(lines)
    print(msg)
    send_telegram_text(msg, label="早盤紅黑K機率盲測報告")


if __name__ == "__main__":
    run_red_black_k_study()
