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

API_URL = "https://api.finmindtrade.com/api/v4/data"
FRICTION_COST = 0.0025  # 單趟來回交易成本 (0.15%當沖證交稅 + 約0.1%手續費)

# 排除權值與金融股（與主系統一致）
HEAVY_EXCLUDE = {
    "2330", "2317", "2454", "2412", "2308", "2382", "3045", "4904",
    "6505", "1301", "1303", "2002", "1216", "2633", "2912", "9904"
}

def is_excluded(code: str) -> bool:
    c = str(code).strip()
    return c.startswith(("28", "58", "60")) or c in HEAVY_EXCLUDE or len(c) != 4

def fetch_finmind(dataset: str, start_date: str, end_date: str, data_id: str = "") -> pd.DataFrame:
    params = {
        "dataset": dataset,
        "start_date": start_date,
        "end_date": end_date,
        "token": FINMIND_TOKEN
    }
    if data_id:
        params["data_id"] = data_id
    resp = requests.get(API_URL, params=params, timeout=30)
    res_json = resp.json()
    if res_json.get("msg") != "success":
        return pd.DataFrame()
    return pd.DataFrame(res_json.get("data", []))

def notify_tg(msg: str):
    print(msg)
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=15
        )
    except Exception as e:
        print(f"TG 推播失敗: {e}")

def run_backtest():
    if not FINMIND_TOKEN:
        print("❌ 缺少 FINMIND_TOKEN 環境變數")
        return

    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=240)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    print(f"📥 正在下載 {start_str} ~ {end_str} 全市場日K與法人/融資資料...")
    df_price = fetch_finmind("TaiwanStockPrice", start_str, end_str)
    df_inst = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", start_str, end_str)
    df_margin = fetch_finmind("TaiwanStockMarginPurchaseShortSale", start_str, end_str)

    if df_price.empty:
        print("❌ 無法取得股價資料")
        return

    # 過濾一般上市櫃 4 碼非金融權值股
    df_price = df_price[~df_price["stock_id"].apply(is_excluded)].copy()
    df_price = df_price.sort_values(["stock_id", "date"])

    # 計算漲跌幅、ATR%(14日)、隔日開盤與收盤報酬
    df_price["prev_close"] = df_price.groupby("stock_id")["close"].shift(1)
    df_price["chg_pct"] = (df_price["close"] - df_price["prev_close"]) / df_price["prev_close"] * 100
    df_price["tr"] = np.maximum(
        df_price["max"] - df_price["min"],
        np.maximum(
            abs(df_price["max"] - df_price["prev_close"]),
            abs(df_price["min"] - df_price["prev_close"])
        )
    )
    df_price["atr14_pct"] = (df_price.groupby("stock_id")["tr"].transform(lambda s: s.rolling(14).mean()) / df_price["close"]) * 100
    df_price["amt_k"] = df_price["Trading_Volume"] * df_price["close"] / 1000.0

    # 隔日交易表現（T+1 開高進場放空、收盤回補）
    df_price["next_open"] = df_price.groupby("stock_id")["open"].shift(-1)
    df_price["next_close"] = df_price.groupby("stock_id")["close"].shift(-1)
    df_price["next_max"] = df_price.groupby("stock_id")["max"].shift(-1)
    df_price["next_gap_pct"] = (df_price["next_open"] - df_price["close"]) / df_price["close"] * 100

    # 篩選成交值大於 5,000 萬的熱門流動性標的
    df_liq = df_price[df_price["amt_k"] >= 50000].copy()

    # 整理投信近5日賣超金額（元）
    if not df_inst.empty:
        trust = df_inst[df_inst["name"] == "Investment_Trust"].copy()
        trust["trust_net_amt"] = (trust["buy"] - trust["sell"])
        trust = trust.sort_values(["stock_id", "date"])
        trust["trust_5d"] = trust.groupby("stock_id")["trust_net_amt"].transform(lambda s: s.rolling(5).sum())
        df_liq = df_liq.merge(trust[["stock_id", "date", "trust_5d"]], on=["stock_id", "date"], how="left")
    else:
        df_liq["trust_5d"] = 0

    # 整理融資激增條件
    if not df_margin.empty:
        df_margin = df_margin.sort_values(["stock_id", "date"])
        df_margin["margin_chg"] = df_margin["MarginPurchaseTodayBalance"] - df_margin["MarginPurchaseYesterdayBalance"]
        df_liq = df_liq.merge(df_margin[["stock_id", "date", "margin_chg"]], on=["stock_id", "date"], how="left")
    else:
        df_liq["margin_chg"] = 0

    # 模擬籌碼惡化核心特徵（投信5日大賣 + 融資增加 + 爆量）
    df_liq["vol_ma5"] = df_liq.groupby("stock_id")["Trading_Volume"].transform(lambda s: s.rolling(5).mean())
    df_liq["is_chip_weak"] = (
        (df_liq["trust_5d"].fillna(0) < -500) &
        (df_liq["margin_chg"].fillna(0) > 0) &
        (df_liq["Trading_Volume"] > df_liq["vol_ma5"] * 1.1)
    )

    # 僅保留隔日有開盤資料且「隔日開平/開高（next_gap_pct >= 0%）」進場打黑K的樣本
    base = df_liq[
        df_liq["is_chip_weak"] &
        df_liq["next_open"].notna() &
        df_liq["next_close"].notna() &
        (df_liq["next_gap_pct"] >= 0.0) &
        (df_liq["next_gap_pct"] <= 6.0)  # 排除隔日直接跳空鎖漲停
    ].copy()

    # 計算放空損益（開盤空 -> 收盤補，並模擬盤中漲破進場價 +3.5% 硬停損）
    def calc_short_ret(row):
        entry = row["next_open"]
        stop_price = entry * 1.035  # 3.5% 硬停損
        if row["next_max"] >= stop_price:
            raw_ret = -0.035
        else:
            raw_ret = (entry - row["next_close"]) / entry
        return (raw_ret - FRICTION_COST) * 100

    base["short_ret_pct"] = base.apply(calc_short_ret, axis=1)
    base["is_black_k"] = base["next_close"] < base["next_open"]

    scenarios = [
        ("A. 現行規則 (chg >= -2.0%)", base[base["chg_pct"] >= -2.0]),
        ("B. 適度放寬 (chg >= -4.5%)", base[base["chg_pct"] >= -4.5]),
        ("C. 剛破線大跌 (-5.5% ~ -2.0%)", base[(base["chg_pct"] >= -5.5) & (base["chg_pct"] < -2.0)]),
        ("D. ATR動態 (chg >= -0.8*ATR%)", base[base["chg_pct"] >= -0.8 * base["atr14_pct"]])
    ]

    lines = [
        f"📊 <b>【打黑K門檻歷史回測報告】</b>",
        f"期間：{start_str} ~ {end_str}",
        f"進場條件：籌碼惡化＋隔日開平高(0%~+6%)放空＋3.5%停損＋尾盤回補\n"
    ]

    for name, sub in scenarios:
        cnt = len(sub)
        if cnt == 0:
            lines.append(f"• <b>{name}</b>：無樣本")
            continue
        win_rate = (sub["short_ret_pct"] > 0).mean() * 100
        black_k_rate = sub["is_black_k"].mean() * 100
        avg_ret = sub["short_ret_pct"].mean()
        total_ret = sub["short_ret_pct"].sum()
        lines.append(
            f"• <b>{name}</b>\n"
            f"  樣本數：<b>{cnt} 筆</b>｜收黑K率：<b>{black_k_rate:.1f}%</b>\n"
            f"  扣成本勝率：<b>{win_rate:.1f}%</b>｜單筆均報酬：<b>{avg_ret:+.2f}%</b>｜累計：<b>{total_ret:+.1f}%</b>"
        )

    report = "\n".join(lines)
    notify_tg(report)

if __name__ == "__main__":
    run_backtest()
