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
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=15
        )
        if resp.status_code != 200:
            plain_msg = msg.replace("<b>", "").replace("</b>", "")
            requests.post(
                f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
                json={"chat_id": TG_CHAT_ID, "text": plain_msg},
                timeout=15
            )
    except Exception as e:
        print(f"TG 推播例外錯誤: {e}")

def get_target_stocks() -> list:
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
        except Exception:
            pass

    if not stocks:
        stocks = [
            "3037", "3661", "3231", "2376", "2356", "3017", "3324", "2383", "6274", "2368",
            "3443", "3533", "2313", "3711", "2449", "3035", "4966", "6415", "5274", "3529",
            "2603", "2609", "2615", "2618", "2610", "1513", "1519", "1503", "1504", "1605",
            "2327", "2492", "3008", "3406", "2345", "3044", "6239", "6176", "5347", "8069"
        ]
    return stocks

def calc_short_ret(row, stop_pct: float = 0.035) -> float:
    entry = row["next_open"]
    stop_price = entry * (1.0 + stop_pct)
    if row["next_max"] >= stop_price:
        raw_ret = -stop_pct
    else:
        raw_ret = (entry - row["next_close"]) / entry
    return (raw_ret - FRICTION_COST) * 100

def format_score_lines(df_sub: pd.DataFrame) -> list:
    out = []
    for sc in [5, 4, 3, 2, 1]:
        sub = df_sub[df_sub["weak_score"] == sc]
        cnt = len(sub)
        if cnt == 0:
            out.append(f"• <b>{sc} 分</b>：0 筆")
            continue
        bk = sub["is_black_k"].mean() * 100
        win = (sub["ret_sl35"] > 0).mean() * 100
        avg = sub["ret_sl35"].mean()
        tot = sub["ret_sl35"].sum()
        out.append(
            f"• <b>{sc} 分</b>（{cnt}筆）｜黑K率：<b>{bk:.1f}%</b>｜勝率：<b>{win:.1f}%</b>｜均報：<b>{avg:+.2f}%</b>（累計 {tot:+.0f}%）"
        )
    return out

def run_backtest():
    if not FINMIND_TOKEN:
        print("❌ 缺少 FINMIND_TOKEN 環境變數")
        return

    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=730)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    target_stocks = get_target_stocks()
    print(f"📥 開始執行黑K分數(5~1分) 2年期驗證 ({start_str} ~ {end_str})...")

    all_dfs = []
    for idx, code in enumerate(target_stocks, 1):
        df_p = fetch_finmind("TaiwanStockPrice", start_str, end_str, data_id=code)
        if df_p.empty or len(df_p) < 60:
            continue

        df_i = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", start_str, end_str, data_id=code)
        df_m = fetch_finmind("TaiwanStockMarginPurchaseShortSale", start_str, end_str, data_id=code)

        df_p = df_p.sort_values("date").copy()
        df_p["prev_close"] = df_p["close"].shift(1)
        df_p["chg_pct"] = (df_p["close"] - df_p["prev_close"]) / df_p["prev_close"] * 100
        df_p["vol_ma5"] = df_p["Trading_Volume"].rolling(5).mean()
        df_p["ma5"] = df_p["close"].rolling(5).mean()
        df_p["ma10"] = df_p["close"].rolling(10).mean()
        df_p["ma20"] = df_p["close"].rolling(20).mean()
        df_p["amt_k"] = df_p["Trading_Volume"] * df_p["close"] / 1000.0

        # 隔日交易表現（T+1）
        df_p["next_open"] = df_p["open"].shift(-1)
        df_p["next_close"] = df_p["close"].shift(-1)
        df_p["next_max"] = df_p["max"].shift(-1)
        df_p["next_vol"] = df_p["Trading_Volume"].shift(-1)
        df_p["next_gap_pct"] = (df_p["next_open"] - df_p["close"]) / df_p["close"] * 100
        df_p["next_vol_ratio"] = df_p["next_vol"] / df_p["Trading_Volume"].replace(0, np.nan)

        # 三大法人（外資、投信、自營商 5日與當日買賣超）
        if not df_i.empty and "name" in df_i.columns:
            df_i["net_lots"] = (df_i["buy"] - df_i["sell"]) / 1000.0
            piv = df_i.pivot_table(index="date", columns="name", values="net_lots", aggfunc="sum").fillna(0).sort_index()
            piv["trust_5d"] = piv.get("Investment_Trust", pd.Series(0, index=piv.index)).rolling(5, min_periods=1).sum()
            piv["total_inst_1d"] = piv.sum(axis=1)
            piv["total_inst_5d"] = piv["total_inst_1d"].rolling(5, min_periods=1).sum()
            piv = piv.reset_index()[["date", "trust_5d", "total_inst_1d", "total_inst_5d"]]
            df_p = df_p.merge(piv, on="date", how="left")

        for col in ["trust_5d", "total_inst_1d", "total_inst_5d"]:
            if col not in df_p.columns:
                df_p[col] = 0.0

        # 融資增減與券資比
        if not df_m.empty and "MarginPurchaseTodayBalance" in df_m.columns:
            df_m = df_m.sort_values("date").copy()
            df_m["margin_chg"] = df_m["MarginPurchaseTodayBalance"] - df_m["MarginPurchaseYesterdayBalance"]
            df_m["margin_3d"] = df_m["margin_chg"].rolling(3, min_periods=1).sum()
            df_p = df_p.merge(df_m[["date", "margin_chg", "margin_3d"]], on="date", how="left")

        for col in ["margin_chg", "margin_3d"]:
            if col not in df_p.columns:
                df_p[col] = 0.0

        all_dfs.append(df_p)
        time.sleep(0.15)

    if not all_dfs:
        notify_tg("❌ 無法取得歷史資料，請檢查 FINMIND_TOKEN。")
        return

    df_all = pd.concat(all_dfs, ignore_index=True)

    # ================= 還原戰情室 5 大籌碼惡化評分項目 (滿分 5 分) =================
    # 1. 主力倒貨：三大法人當日大賣或近5日累計賣超
    c1_inst_sell = (df_all["total_inst_1d"].fillna(0) < -300) & (df_all["total_inst_5d"].fillna(0) < -500)
    # 2. 投信倒貨：投信近5日連續減碼
    c2_trust_sell = df_all["trust_5d"].fillna(0) < -150
    # 3. 融資暴增（散戶接刀）：當日融資大增且近3日融資增加
    c3_margin_up = (df_all["margin_chg"].fillna(0) > 150) & (df_all["margin_3d"].fillna(0) > 200)
    # 4. 高檔爆量出貨：成交量大於5日均量1.2倍，且當日收黑K（收盤 < 開盤）
    c4_vol_distrib = (df_all["Trading_Volume"] > df_all["vol_ma5"] * 1.2) & (df_all["close"] < df_all["open"])
    # 5. 技術面轉弱破短均：收盤跌破 5日線 或 10日線
    c5_break_ma = (df_all["close"] < df_all["ma5"]) | (df_all["close"] < df_all["ma10"])

    df_all["weak_score"] = (
        c1_inst_sell.astype(int) +
        c2_trust_sell.astype(int) +
        c3_margin_up.astype(int) +
        c4_vol_distrib.astype(int) +
        c5_break_ma.astype(int)
    )

    # 篩選流動性充足、漲跌幅 >= -2.0%、隔日開平高 (0% ~ +6%)
    base = df_all[
        (df_all["amt_k"] >= 50000) &
        (df_all["chg_pct"] >= -2.0) &
        df_all["next_open"].notna() &
        df_all["next_close"].notna() &
        (df_all["next_gap_pct"] >= 0.0) &
        (df_all["next_gap_pct"] <= 6.0)
    ].copy()

    base["ret_sl35"] = base.apply(lambda r: calc_short_ret(r, 0.035), axis=1)
    base["is_black_k"] = base["next_close"] < base["next_open"]

    # 子集：疊加「隔日預估量急縮 (<= 0.75x)」黃金濾網
    shrink = base[base["next_vol_ratio"] <= 0.75].copy()

    lines = [
        f"📊 <b>【黑K惡化分數 5~1分 2年期驗證報告】</b>",
        f"區間：{start_str} ~ {end_str}（熱門 {len(all_dfs)} 檔）",
        f"交易：隔日開平高空＋3.5%停損＋尾盤補（扣0.25%）\n",
        f"<b>【一、全樣本分級表現（不限隔日量能）】</b>"
    ]
    lines.extend(format_score_lines(base))

    lines.append(f"\n<b>【二、疊加「隔日預估量急縮 0.75x以下」分級表現】</b>")
    lines.extend(format_score_lines(shrink))

    notify_tg("\n".join(lines))

if __name__ == "__main__":
    run_backtest()
