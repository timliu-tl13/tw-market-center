import os
import sys
import pandas as pd
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    send_telegram_text
)


def calc_streak_reversal_stats(df, label_prefix):
    """純粹計算連續 N 根紅/黑K後，第 N+1 根 K 棒相反顏色的機率（不帶任何下單或停損邏輯）"""
    # 口徑 A：K 棒實體紅黑（紅K: close > open；黑K: close < open，十字線不計入延續）
    is_red_bar = (df["close"] > df["open"]).tolist()
    is_green_bar = (df["close"] < df["open"]).tolist()

    # 口徑 B：收盤漲跌紅黑（漲: close > prev_close；跌: close < prev_close）
    prev_c = df["close"].shift(1)
    is_up_day = (df["close"] > prev_c).tolist()
    is_down_day = (df["close"] < prev_c).tolist()

    def count_reversals(bull_flags, bear_flags, target_len):
        bull_events, bull_rev = 0, 0
        bear_events, bear_rev = 0, 0
        streak_bull, streak_bear = 0, 0

        for i in range(len(bull_flags) - 1):
            if bull_flags[i]:
                streak_bull += 1
                streak_bear = 0
            elif bear_flags[i]:
                streak_bear += 1
                streak_bull = 0
            else:
                streak_bull = 0
                streak_bear = 0

            # 嚴格檢查「剛好連 N 根」（或達到第 N 根時觀察第 N+1 根）
            if streak_bull == target_len:
                bull_events += 1
                if bear_flags[i + 1]:
                    bull_rev += 1
            if streak_bear == target_len:
                bear_events += 1
                if bull_flags[i + 1]:
                    bear_rev += 1

        return bull_events, bull_rev, bear_events, bear_rev

    lines = [f"📊 <b>【{label_prefix}】</b>（總樣本 {len(df)} 根K棒）"]
    for n in [6, 7, 8, 9]:
        be, br, se, sr = count_reversals(is_red_bar, is_green_bar, n)
        b_rate = f"{br/be*100:.1f}% ({br}/{be})" if be > 0 else "0次"
        s_rate = f"{sr/se*100:.1f}% ({sr}/{se})" if se > 0 else "0次"
        lines.append(f"• <b>[實體紅黑K] 連{n}根 ➔ 第{n+1}根反轉：</b>\n   連{n}紅後變黑：<b>{b_rate}</b>｜連{n}黑後變紅：<b>{s_rate}</b>")

    be9, br9, se9, sr9 = count_reversals(is_up_day, is_down_day, 9)
    b9_str = f"{br9/be9*100:.1f}% ({br9}/{be9})" if be9 > 0 else "0次"
    s9_str = f"{sr9/se9*100:.1f}% ({sr9/se9*100:.1f}% -> {sr9}/{se9})" if se9 > 0 else "0次"
    lines.append(f"• <b>[收盤漲跌口徑] 連9漲/連9跌 ➔ 第10根反轉：</b>\n   連9漲後轉跌：<b>{b9_str}</b>｜連9跌後轉漲：<b>{sr9}/{se9} ({sr9/se9*100:.1f}%)</b>" if se9 > 0 else f"• <b>[收盤漲跌口徑] 連9漲/連9跌 ➔ 第10根反轉：</b>\n   連9漲後轉跌：<b>{b9_str}</b>｜連9跌後轉漲：<b>0次</b>")
    return lines


def run_pure_kbar_streak_study():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    # 抓取近 10 年（3,650 天）台指期歷史以擴大連 9 根極端樣本數
    start_str = (now_tw - timedelta(days=3650)).strftime("%Y-%m-%d")

    print("🔮 正在抓取台指期近 10 年日K數據，純粹統計連 9 紅/黑 K 第 10 根反轉機率...")
    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    if tx_raw.empty:
        raise RuntimeError("無法從 FinMind 取得台指期資料")

    for col in ["open", "max", "min", "close", "volume"]:
        if col in tx_raw.columns:
            tx_raw[col] = tx_raw[col].apply(sfloat)
    tx_raw = tx_raw[tx_raw["close"] > 0].copy()

    # 1. 純日盤 (08:45 ~ 13:45)
    if "trading_session" in tx_raw.columns:
        day_df = tx_raw[tx_raw["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = tx_raw[tx_raw["trading_session"] == "after_market"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
    else:
        day_df = tx_raw.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = pd.DataFrame()

    day_df = day_df.sort_values("date").reset_index(drop=True)
    night_map = night_df.set_index("date")[["open", "close"]].to_dict("index") if not night_df.empty else {}

    # 2. 日盤＋夜盤合併完整交易日 (15:00 開盤 ~ 隔日 13:45 收盤)
    full_rows = []
    dates_list = day_df["date"].tolist()
    for idx, row in day_df.iterrows():
        prev_d = str(dates_list[idx - 1]) if idx > 0 else ""
        n_bar = night_map.get(prev_d)
        sess_open = n_bar["open"] if n_bar and n_bar["open"] > 0 else row["open"]
        full_rows.append({"date": row["date"], "open": sess_open, "close": row["close"]})
    full_df = pd.DataFrame(full_rows)

    report = [
        f"🔮 <b>【台指期近 10 年（{day_df['date'].iloc[0]} ~ {day_df['date'].iloc[-1]}）連紅/連黑反轉純機率統計】</b>",
        "（無任何下單與停損干擾，純粹檢驗「第10根K棒是否反轉變色」）",
        "━━━━━━━━━━━━━━━━━━",
        *calc_streak_reversal_stats(day_df, "一、看盤軟體標準日K（08:45~13:45）"),
        "━━━━━━━━━━━━━━━━━━",
        *calc_streak_reversal_stats(full_df, "二、日盤＋夜盤合併K線（15:00~隔日13:45）")
    ]

    msg = "\n".join(report)
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(msg, label="神奇九轉K棒反轉純機率統計")


if __name__ == "__main__":
    run_pure_kbar_streak_study()
