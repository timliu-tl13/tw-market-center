import os
import json
import time
import html
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

API_URL = "https://api.finmindtrade.com/api/v4/data"
FRICTION_COST = 0.0025  # 單趟來回交易成本 (0.15%當沖證交稅 + 約0.1%手續費)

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
    try:
        resp = requests.get(API_URL, params=params, timeout=30)
        res_json = resp.json()
        if res_json.get("msg") != "success":
            return pd.DataFrame()
        return pd.DataFrame(res_json.get("data", []))
    except Exception:
        return pd.DataFrame()

def notify_tg(msg: str):
    print("====== 回測報告輸出 ======")
    print(msg)
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("⚠️ 缺少 TG_BOT_TOKEN 或 TG_CHAT_ID")
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=15
        )
        if resp.status_code != 200:
            print(f"❌ TG API 回傳錯誤 ({resp.status_code}): {resp.text}")
            # 退回純文字模式再發送一次，確保一定收得到
            plain_msg = msg.replace("<b>", "").replace("</b>", "")
            requests.post(
                f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
                json={"chat_id": TG_CHAT_ID, "text": plain_msg},
                timeout=15
            )
        else:
            print("✅ Telegram 報告推播成功！")
    except Exception as e:
        print(f"TG 推播例外錯誤: {e}")

def get_target_stocks() -> list:
    """取出全市場成交值前 70 大的非權值熱門股作為 2 年回測樣本池"""
    stocks = []
    if os.path.exists("public/market_dashboard_data.json"):
        try:
            with open("public/market_dashboard_data.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            quotes = data.get("all_quotes", {})
            ranked = []
            for code, info in quotes.items():
                if not is_excluded(code):
                    amt = float(info.get("v", 0)) * float(info.get("p", 0))
                    ranked.append((amt, code))
            ranked.sort(reverse=True)
            stocks = [c for _, c in ranked[:70]]
        except Exception as e:
            print(f"讀取 all_quotes 失敗: {e}")

    if not stocks:
        stocks = [
            "3037", "3661", "3231", "2376", "2356", "3017", "3324", "2383", "6274", "2368",
            "3443", "3533", "2313", "3711", "2449", "3035", "4966", "6415", "5274", "3529",
            "2603", "2609", "2615", "2618", "2610", "1513", "1519", "1503", "1504", "1605",
            "2327", "2492", "3008", "3406", "2345", "3044", "6239", "6176", "5347", "8069"
        ]
    return stocks

def calc_short_ret(row, stop_pct: float) -> float:
    entry = row["next_open"]
    stop_price = entry * (1.0 + stop_pct)
    if row["next_max"] >= stop_price:
        raw_ret = -stop_pct
    else:
        raw_ret = (entry - row["next_close"]) / entry
    return (raw_ret - FRICTION_COST) * 100

def run_backtest():
    if not FINMIND_TOKEN:
        print("❌ 缺少 FINMIND_TOKEN 環境變數")
        return

    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=730)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    target_stocks = get_target_stocks()
    print(f"📥 開始抓取 2 年歷史資料 ({start_str} ~ {end_str})，共 {len(target_stocks)} 檔...")

    all_dfs = []
    for idx, code in enumerate(target_stocks, 1):
        df_p = fetch_finmind("TaiwanStockPrice", start_str, end_str, data_id=code)
        if df_p.empty or len(df_p) < 60:
            continue

        df_i = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", start_str, end_str, data_id=code)
        df_m = fetch_finmind("TaiwanStockMarginPurchaseShortSale", start_str, end_str, data_id=code)

        df_p = df_p.sort_values("date").copy()
        df_p["prev_close"] = df_p["close"].shift(1)
        df_p["prev_vol"] = df_p["Trading_Volume"].shift(1)
        df_p["chg_pct"] = (df_p["close"] - df_p["prev_close"]) / df_p["prev_close"] * 100
        df_p["vol_ratio_prev"] = df_p["Trading_Volume"] / df_p["prev_vol"].replace(0, np.nan)
        df_p["vol_ma5"] = df_p["Trading_Volume"].rolling(5).mean()
        df_p["amt_k"] = df_p["Trading_Volume"] * df_p["close"] / 1000.0

        k_range = (df_p["max"] - df_p["min"]).replace(0, np.nan)
        upper_shadow = df_p["max"] - np.maximum(df_p["open"], df_p["close"])
        df_p["upper_shadow_ratio"] = upper_shadow / k_range

        df_p["next_open"] = df_p["open"].shift(-1)
        df_p["next_close"] = df_p["close"].shift(-1)
        df_p["next_max"] = df_p["max"].shift(-1)
        df_p["next_vol"] = df_p["Trading_Volume"].shift(-1)
        df_p["next_gap_pct"] = (df_p["next_open"] - df_p["close"]) / df_p["close"] * 100
        df_p["next_vol_ratio"] = df_p["next_vol"] / df_p["Trading_Volume"].replace(0, np.nan)

        if not df_i.empty and "name" in df_i.columns:
            trust = df_i[df_i["name"] == "Investment_Trust"].copy()
            if not trust.empty:
                trust["trust_net_lots"] = (trust["buy"] - trust["sell"]) / 1000.0
                trust_daily = trust.groupby("date", as_index=False)["trust_net_lots"].sum().sort_values("date")
                trust_daily["trust_5d_lots"] = trust_daily["trust_net_lots"].rolling(5, min_periods=1).sum()
                df_p = df_p.merge(trust_daily[["date", "trust_5d_lots"]], on="date", how="left")
        if "trust_5d_lots" not in df_p.columns:
            df_p["trust_5d_lots"] = 0.0

        if not df_m.empty and "MarginPurchaseTodayBalance" in df_m.columns:
            df_m = df_m.sort_values("date").copy()
            df_m["margin_chg"] = df_m["MarginPurchaseTodayBalance"] - df_m["MarginPurchaseYesterdayBalance"]
            df_p = df_p.merge(df_m[["date", "margin_chg"]], on="date", how="left")
        if "margin_chg" not in df_p.columns:
            df_p["margin_chg"] = 0.0

        all_dfs.append(df_p)
        if idx % 20 == 0:
            print(f"已完成 {idx}/{len(target_stocks)} 檔...")
        time.sleep(0.15)

    if not all_dfs:
        notify_tg("❌ 無法取得歷史資料，請檢查 FINMIND_TOKEN。")
        return

    df_all = pd.concat(all_dfs, ignore_index=True)

    df_all["is_chip_weak"] = (
        (df_all["amt_k"] >= 50000) &
        (df_all["Trading_Volume"] > df_all["vol_ma5"] * 1.1) &
        ((df_all["trust_5d_lots"].fillna(0) < -100) | (df_all["margin_chg"].fillna(0) > 100))
    )

    base = df_all[
        df_all["is_chip_weak"] &
        (df_all["chg_pct"] >= -2.0) &
        df_all["next_open"].notna() &
        df_all["next_close"].notna() &
        (df_all["next_gap_pct"] >= 0.0) &
        (df_all["next_gap_pct"] <= 6.0)
    ].copy()

    base["ret_sl35"] = base.apply(lambda r: calc_short_ret(r, 0.035), axis=1)
    base["ret_sl22"] = base.apply(lambda r: calc_short_ret(r, 0.022), axis=1)
    base["is_black_k"] = base["next_close"] < base["next_open"]

    scenarios = [
        ("1. 基準組 (現行漲跌 -2% 以上)", base),
        ("2. 前日量增 1 倍以上 (2.0x)", base[base["vol_ratio_prev"] >= 2.0]),
        ("3. 隔日預估量暴增 (1.2x 以上)", base[base["next_vol_ratio"] >= 1.2]),
        ("4. 隔日預估量急縮 (0.75x 以下)", base[base["next_vol_ratio"] <= 0.75]),
        ("5. 當日長上影線 (佔比 50% 以上)", base[base["upper_shadow_ratio"] >= 0.50]),
        ("6. 逆勢大漲誘多 (漲幅 +1.5% 以上)", base[base["chg_pct"] >= 1.5]),
    ]

    lines = [
        f"📊 <b>【打黑K 2年期多維度濾網回測】</b>",
        f"區間：{start_str} ~ {end_str}（熱門 {len(all_dfs)} 檔）",
        f"交易：隔日開盤空＋尾盤補（已扣0.25%成本）\n"
    ]

    for name, sub in scenarios:
        cnt = len(sub)
        if cnt == 0:
            lines.append(f"• <b>{html.escape(name)}</b>：無樣本")
            continue
        bk_rate = sub["is_black_k"].mean() * 100
        win35 = (sub["ret_sl35"] > 0).mean() * 100
        avg35 = sub["ret_sl35"].mean()
        sum35 = sub["ret_sl35"].sum()
        avg22 = sub["ret_sl22"].mean()
        lines.append(
            f"• <b>{html.escape(name)}</b>（{cnt}筆）\n"
            f"  收黑K率：<b>{bk_rate:.1f}%</b>｜3.5%停損勝率：<b>{win35:.1f}%</b>\n"
            f"  均報酬(3.5%停損)：<b>{avg35:+.2f}%</b>（累計 {sum35:+.1f}%）\n"
            f"  均報酬(2.2%窄停損)：<b>{avg22:+.2f}%</b>"
        )

    notify_tg("\n".join(lines))

if __name__ == "__main__":
    run_backtest()
