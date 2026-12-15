import os
import json
import time
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"


def sfloat(v, default=0.0):
    try:
        val = float(v)
        return default if np.isnan(val) else val
    except Exception:
        return default


def fetch_fm(dataset, data_id="", start_date="", end_date=""):
    params = {"dataset": dataset, "start_date": start_date}
    if data_id:
        params["data_id"] = data_id
    if end_date:
        params["end_date"] = end_date
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN
    for _ in range(3):
        try:
            r = requests.get(FINMIND_URL, params=params, timeout=35)
            js = r.json()
            if js.get("msg") == "success":
                return pd.DataFrame(js.get("data", []))
        except Exception:
            time.sleep(2)
    return pd.DataFrame()


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=20)
    except Exception as e:
        print(f"⚠️ Telegram 發送異常: {e}")


def run_resonance_backtest():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1900)).strftime("%Y-%m-%d")

    print("🚀 啟動【大盤體制分數 × 外資高檔反向誘多波段空（抱3日）】5 年共振回測...")

    # 1. 取得台指期日線 (TX)
    tx_df = fetch_fm("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    if tx_df.empty:
        print("❌ 無法取得 TX 期貨資料")
        return
    if "trading_session" in tx_df.columns:
        tx_df = tx_df[tx_df["trading_session"] == "position"]
    tx_df["vol_n"] = tx_df["volume"].apply(sfloat)
    tx_df = tx_df.sort_values("vol_n", ascending=False).drop_duplicates("date").sort_values("date").reset_index(drop=True)

    for col in ["open", "max", "min", "close"]:
        tx_df[col] = tx_df[col].apply(sfloat)

    tx_df["ma5"] = tx_df["close"].rolling(5).mean()
    tx_df["ma20"] = tx_df["close"].rolling(20).mean()
    tx_df["ma60"] = tx_df["close"].rolling(60).mean()
    tx_df["bias_ma5"] = (tx_df["close"] - tx_df["ma5"]) / tx_df["ma5"] * 100

    # 次日開盤跳空幅度與抱3日放空損益（含手續費滑價 6 點，停損 220 點）
    tx_df["next_open"] = tx_df["open"].shift(-1)
    tx_df["next_gap_pct"] = (tx_df["next_open"] - tx_df["close"]) / tx_df["close"] * 100
    tx_df["exit_3d_close"] = tx_df["close"].shift(-3)
    raw_short_pts = tx_df["next_open"] - tx_df["exit_3d_close"] - 6.0
    tx_df["short_3d_pts"] = raw_short_pts.clip(lower=-220.0)

    # 2. 外資現貨買賣超
    inst_df = fetch_fm("TaiwanStockTotalInstitutionalInvestors", start_date=start_str, end_date=end_str)
    if not inst_df.empty:
        inst_df["diff_yi"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1e8
        f_df = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        tx_df = tx_df.merge(f_df, on="date", how="left")
    else:
        tx_df["foreign_yi"] = 0.0
    tx_df["foreign_yi"] = tx_df["foreign_yi"].fillna(0.0)
    tx_df["foreign_3d_yi"] = tx_df["foreign_yi"].rolling(3).sum()

    # 3. 合併大盤體制分數（透過重新計算或讀取 backtest_market_regime 邏輯）
    # 為了保證獨立可執行，直接引用 backtest_market_regime 的評分邏輯或簡化對齊
    taiex = fetch_fm("TaiwanStockPrice", data_id="TAIEX", start_date=start_str, end_date=end_str)
    tpex = fetch_fm("TaiwanStockPrice", data_id="TPEx", start_date=start_str, end_date=end_str)
    t_idx = taiex[["date", "close", "Trading_money"]].copy()
    t_idx["idx_c"] = t_idx["close"].apply(sfloat)
    t_idx["amt_yi"] = t_idx["Trading_money"].apply(sfloat) / 1e8
    t_idx = t_idx.sort_values("date").drop_duplicates("date")
    t_idx["idx_ma20"] = t_idx["idx_c"].rolling(20).mean()
    t_idx["idx_ma60"] = t_idx["idx_c"].rolling(60).mean()
    t_idx["idx_ma60_slope"] = t_idx["idx_ma60"].diff(5)
    t_idx["amt_ma20"] = t_idx["amt_yi"].rolling(20).mean()
    t_idx["vol_ratio"] = t_idx["amt_yi"] / t_idx["amt_ma20"].replace(0, np.nan)
    t_idx["high_20"] = t_idx["idx_c"].rolling(20).max()
    t_idx["idx_ret1"] = t_idx["idx_c"].pct_change(1) * 100

    tx_df = tx_df.merge(t_idx[["date", "idx_c", "idx_ma20", "idx_ma60", "idx_ma60_slope", "vol_ratio", "high_20", "idx_ret1"]], on="date", how="left")

    if not tpex.empty:
        t2 = tpex[["date", "close"]].copy()
        t2["tpex_c"] = t2["close"].apply(sfloat)
        t2 = t2.sort_values("date").drop_duplicates("date")
        t2["tpex_ma20"] = t2["tpex_c"].rolling(20).mean()
        t2["tpex_ma60"] = t2["tpex_c"].rolling(60).mean()
        tx_df = tx_df.merge(t2[["date", "tpex_c", "tpex_ma20", "tpex_ma60"]], on="date", how="left")
    else:
        tx_df["tpex_c"] = tx_df["idx_c"]
        tx_df["tpex_ma20"] = tx_df["idx_ma20"]
        tx_df["tpex_ma60"] = tx_df["idx_ma60"]

    # 計算核心體制得分（趨勢 + 櫃買 + 量價 + 法人，折算 0~16 分等比例）
    s1 = np.where((tx_df["idx_c"] > tx_df["idx_ma20"]) & (tx_df["idx_c"] > tx_df["idx_ma60"]) & (tx_df["idx_ma60_slope"] > 0), 4,
         np.where((tx_df["idx_c"] > tx_df["idx_ma60"]) | (tx_df["idx_c"] > tx_df["idx_ma20"]), 2, 0))
    s2 = np.where((tx_df["tpex_c"] > tx_df["tpex_ma20"]) & (tx_df["tpex_c"] > tx_df["tpex_ma60"]), 4,
         np.where((tx_df["tpex_c"] > tx_df["tpex_ma20"]) | (tx_df["tpex_c"] > tx_df["tpex_ma60"]), 2, 0))
    is_hollow = (tx_df["idx_c"] >= tx_df["high_20"] * 0.995) & (tx_df["vol_ratio"] < 0.85)
    is_dump = (tx_df["idx_ret1"] < -1.2) & (tx_df["vol_ratio"] > 1.25)
    s3 = np.where(is_hollow | is_dump, 0, np.where((tx_df["idx_ret1"] > 0) & (tx_df["vol_ratio"] >= 0.95), 4, 2))
    s4 = np.where(tx_df["foreign_3d_yi"] > 150, 4, np.where(tx_df["foreign_3d_yi"] > 0, 2, 0))
    tx_df["regime_score_16"] = s1 + s2 + s3 + s4

    # 基礎空方訊號：外資近3日與當日賣超 + 隔日開高誘多 (0% ~ 1.5%) + 5日乖離偏弱 (< 0.8%)
    base_cond = (
        (tx_df["foreign_3d_yi"] < 0)
        & (tx_df["foreign_yi"] < 0)
        & (tx_df["next_gap_pct"] > 0.0)
        & (tx_df["next_gap_pct"] <= 1.5)
        & (tx_df["bias_ma5"] < 0.8)
    )

    scenarios = [
        ("① 原始基準版（不限大盤體制分數）", base_cond),
        ("② 排除強勢主升段（大盤體制 ≤ 12 分才空）", base_cond & (tx_df["regime_score_16"] <= 12)),
        ("③ 警戒/空頭體制共振（大盤體制 ≤ 8 分才空）", base_cond & (tx_df["regime_score_16"] <= 8)),
        ("④ 櫃買破月線＋體制 ≤ 8 分（弱勢結構重擊空）", base_cond & (tx_df["regime_score_16"] <= 8) & (tx_df["tpex_c"] < tx_df["tpex_ma20"]))
    ]

    valid = tx_df.dropna(subset=["short_3d_pts", "idx_ma60"]).copy()
    lines = [
        f"🔬 <b>【大盤體制 × 外資反向誘多波段空（抱3日）】5 年共振實測</b>（{end_str}）",
        "📌 基準訊號：外資3日/當日賣超 ＋ 隔日開高 0~1.5% 誘多 ＋ 抱3日（扣6點成本）",
        "━━━━━━━━━━━━━━━━━━"
    ]

    for title, cond in scenarios:
        sub = valid[cond.loc[valid.index]]
        if sub.empty:
            continue
        cnt = len(sub)
        pts = sub["short_3d_pts"]
        wr = round((pts > 0).mean() * 100, 1)
        avg_p = round(pts.mean(), 1)
        tot_p = round(pts.sum(), 0)
        wins = pts[pts > 0]
        losses = pts[pts <= 0].abs()
        pf = round(wins.sum() / losses.sum(), 2) if losses.sum() > 0 else 99.0
        pr = round(wins.mean() / losses.mean(), 2) if (len(wins) > 0 and len(losses) > 0) else 99.0
        cum = pts.cumsum()
        mdd = round((cum.cummax() - cum).max(), 0)
        sharpe = round((pts.mean() / pts.std()) * np.sqrt(cnt / 5.0), 2) if pts.std() > 0 else 0.0

        lines.extend([
            f"<b>{title}</b>",
            f"   ├ 次數：<b>{cnt} 次</b>｜勝率 <b>{wr}%</b>｜賺賠比 <b>{pr}:1</b>",
            f"   ├ 均賺：<b>{avg_p:+.1f} 點</b>｜累計 <b>{tot_p:+.0f} 點</b>",
            f"   └ PF：<b>{pf}</b>｜夏普：<b>{sharpe}</b>｜MDD：<b>-{mdd:.0f} 點</b>"
        ])

    msg_out = "\n".join(lines)
    send_tg(msg_out)
    print(msg_out)


if __name__ == "__main__":
    run_resonance_backtest()
