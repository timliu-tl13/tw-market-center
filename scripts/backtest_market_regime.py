import os
import json
import time
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np

FINMIND_TOKEN = (
    os.environ.get("FINMIND_TOKEN", "").strip()
    or os.environ.get("FINMIND_API_TOKEN", "").strip()
)
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
FORCE_FULL_REPORT = os.environ.get("FORCE_FULL_REPORT", "0").strip() == "1"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
OUT_JSON_PATH = "public/market_regime_backtest.json"
TXO_CACHE_PATH = "data/txo_features_5y.parquet"

DIM_NAMES = {
    "1_taiex_trend": "加權趨勢",
    "2_tpex_trend": "櫃買趨勢",
    "3_us_tech_sox_ixic": "美股科技(SOX/IXIC)",
    "4_market_breadth": "全市場廣度",
    "5_volume_price_health": "量價健康度",
    "6_spot_inst": "現貨三大法人",
    "7_futures_oi_basis": "期貨未平倉+價差",
    "8_option_pc_margin": "選擇權P/C+融資"
}

REGIME_TIERS = [
    (81, 100, "81~100分｜🟢強力做多",        180, "🟢 強力做多（多單滿水位、禁止逆勢放空）"),
    (66,  80, "66~80分｜🟡偏多輪動",         120, "🟡 偏多輪動（順勢偏多、逢回布局）"),
    (46,  65, "46~65分｜⚪中性震盪",          50, "⚪ 中性震盪（多空雙向、嚴控筆數）"),
    (31,  45, "31~45分｜🟠偏弱警戒",           0, "🟠 偏弱警戒（降倉觀望、輕倉短空）"),
    (11,  30, "11~30分｜🔴悲觀偏空",         -80, "🔴 悲觀偏空（空單主攻、多單退場）"),
    ( 0,  10, "0~10分｜🟣過度悲觀(醞釀反彈)",  20, "🟣 過度悲觀（停止追空、留意右側止跌反彈）"),
]


def _json_default(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def sfloat(v, default=0.0):
    if v is None:
        return default
    s = str(v).replace(",", "").replace("+", "").replace("%", "").strip()
    if s in ["", "-", "--", "---", "N/A", "nan", "None", "X"]:
        return default
    try:
        val = float(s)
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
            if "limit" in str(js.get("msg", "")).lower():
                time.sleep(15)
        except Exception:
            time.sleep(2)
    return pd.DataFrame()


def fetch_us_index_history(symbol, years=6):
    """免金鑰直接抓取美股費半(^SOX)與那指(^IXIC)近6年日線"""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"range": f"{years}y", "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0"}
    for _ in range(3):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=20)
            if r.status_code == 200:
                res = r.json()["chart"]["result"][0]
                ts = res["timestamp"]
                closes = res["indicators"]["quote"][0]["close"]
                rows = []
                for t, c in zip(ts, closes):
                    if c is not None:
                        d_str = datetime.utcfromtimestamp(t).strftime("%Y-%m-%d")
                        rows.append({"us_date": d_str, "close": float(c)})
                df_us = pd.DataFrame(rows).drop_duplicates("us_date").sort_values("us_date")
                df_us["ma20"] = df_us["close"].rolling(20).mean()
                df_us["ma60"] = df_us["close"].rolling(60).mean()
                df_us["above_ma20"] = (df_us["close"] > df_us["ma20"]).astype(int)
                return df_us
        except Exception:
            time.sleep(2)
    return pd.DataFrame()


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    safe_html = (
        msg.replace("<b>", "__B_O__").replace("</b>", "__B_C__")
        .replace("<i>", "__I_O__").replace("</i>", "__I_C__")
        .replace("<code>", "__C_O__").replace("</code>", "__C_C__")
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace("__B_O__", "<b>").replace("__B_C__", "</b>")
        .replace("__I_O__", "<i>").replace("__I_C__", "</i>")
        .replace("__C_O__", "<code>").replace("__C_C__", "</code>")
    )
    try:
        r = requests.post(
            url,
            json={"chat_id": TG_CHAT_ID, "text": safe_html, "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=20
        )
        if r.status_code != 200:
            print(f"⚠️ Telegram 發送失敗: {r.status_code} {r.text[:140]}")
    except Exception as e:
        print(f"⚠️ Telegram 發送異常: {e}")


def spearman_ic(s_feat, s_target):
    """純 pandas 計算斯皮爾曼等級相關係數（免 scipy 依賴）"""
    tmp = pd.concat([s_feat, s_target], axis=1).dropna()
    if len(tmp) < 30 or tmp.iloc[:, 0].nunique() < 2:
        return 0.0
    val = tmp.iloc[:, 0].rank().corr(tmp.iloc[:, 1].rank())
    return 0.0 if pd.isna(val) else float(val)


def calc_data_driven_weights(train_df, dim_cols, shrinkage=0.30):
    """
    依歷史樣本內（前 70%）的 Rank IC 自動計算 0~100 分權重：
    - 綜合預測力 = 0.4 * IC(T+5) + 0.6 * IC(T+20)
    - 正向截斷（負相關維度不給予反向加分）
    - 與等權重做 30% 平滑縮減（shrinkage），防止過度擬合
    """
    n_dims = len(dim_cols)
    equal_w = 1.0 / n_dims
    ic_stats = {}
    raw_scores = {}

    for col in dim_cols:
        ic5 = spearman_ic(train_df[col], train_df["fwd_5d"])
        ic20 = spearman_ic(train_df[col], train_df["fwd_20d"])
        comb_ic = 0.4 * ic5 + 0.6 * ic20
        hi_ret = train_df.loc[train_df[col] >= 0.99, "fwd_20d"].mean()
        lo_ret = train_df.loc[train_df[col] <= 0.01, "fwd_20d"].mean()
        edge20 = (hi_ret - lo_ret) if (pd.notna(hi_ret) and pd.notna(lo_ret)) else 0.0

        ic_stats[col] = {
            "ic_5d": round(ic5, 4),
            "ic_20d": round(ic20, 4),
            "combined_ic": round(comb_ic, 4),
            "edge_20d_pct": round(float(edge20), 2)
        }
        raw_scores[col] = max(0.0, comb_ic)

    tot_pos = sum(raw_scores.values())
    raw_w = {}
    for col in dim_cols:
        ic_w = (raw_scores[col] / tot_pos) if tot_pos > 1e-6 else equal_w
        raw_w[col] = (1.0 - shrinkage) * ic_w + shrinkage * equal_w

    scaled = {k: v * 100.0 for k, v in raw_w.items()}
    int_w = {k: int(np.floor(v)) for k, v in scaled.items()}
    rem = 100 - sum(int_w.values())
    for k in sorted(scaled.keys(), key=lambda x: scaled[x] - int_w[x], reverse=True)[:rem]:
        int_w[k] += 1

    return int_w, ic_stats


def _match_tier(temp):
    t = max(0, min(100, int(round(float(temp)))))
    for lo, hi, lbl, exp_pct, cmd in REGIME_TIERS:
        if lo <= t <= hi:
            return lbl, exp_pct, cmd
    return REGIME_TIERS[2][2], REGIME_TIERS[2][3], REGIME_TIERS[2][4]


def calc_target_exposure(temp):
    return _match_tier(temp)[1]


def classify_temp(temp):
    return _match_tier(temp)[0]


def get_action_cmd(temp):
    return _match_tier(temp)[2]


def run_market_regime_backtest():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1900)).strftime("%Y-%m-%d")
    show_full_history = (now_tw.weekday() == 0) or FORCE_FULL_REPORT

    print("🚀 啟動【純 0–100 市場溫度計（回測 IC 自動權重｜6 段非線性曝險）5 年量化引擎】...")

    # 1. 加權指數 (TAIEX) & 櫃買指數 (TPEx)
    taiex = fetch_fm("TaiwanStockPrice", data_id="TAIEX", start_date=start_str, end_date=end_str)
    tpex = fetch_fm("TaiwanStockPrice", data_id="TPEx", start_date=start_str, end_date=end_str)
    if taiex.empty:
        print("❌ 無法取得 TAIEX 資料")
        return

    df = taiex[["date", "open", "close", "Trading_money"]].copy()
    df["open"] = df["open"].apply(sfloat)
    df["close"] = df["close"].apply(sfloat)
    df["amt_yi"] = df["Trading_money"].apply(sfloat) / 1e8
    df = df[df["close"] > 0].sort_values("date").drop_duplicates("date").reset_index(drop=True)

    df["ma20"] = df["close"].rolling(20).mean()
    df["ma60"] = df["close"].rolling(60).mean()
    df["ma60_slope"] = df["ma60"].diff(5)
    df["amt_ma20"] = df["amt_yi"].rolling(20).mean()
    df["vol_ratio_20"] = df["amt_yi"] / df["amt_ma20"].replace(0, np.nan)
    df["high_20"] = df["close"].rolling(20).max()
    df["ret_1d"] = df["close"].pct_change(1) * 100
    df["ret_5d"] = df["close"].pct_change(5) * 100

    df["fwd_5d"] = (df["close"].shift(-5) / df["close"] - 1.0) * 100
    df["fwd_20d"] = (df["close"].shift(-20) / df["close"] - 1.0) * 100

    # 2. 櫃買指數 (TPEx)
    if not tpex.empty:
        t2 = tpex[["date", "close"]].copy()
        t2["tpex_close"] = t2["close"].apply(sfloat)
        t2 = t2[t2["tpex_close"] > 0].sort_values("date").drop_duplicates("date")
        t2["tpex_ma20"] = t2["tpex_close"].rolling(20).mean()
        t2["tpex_ma60"] = t2["tpex_close"].rolling(60).mean()
        df = df.merge(t2[["date", "tpex_close", "tpex_ma20", "tpex_ma60"]], on="date", how="left")
        for c_tp in ["tpex_close", "tpex_ma20", "tpex_ma60"]:
            df[c_tp] = df[c_tp].ffill(limit=2)
    else:
        df["tpex_close"] = df["close"]
        df["tpex_ma20"] = df["ma20"]
        df["tpex_ma60"] = df["ma60"]

    # 3. 美股主流電子股位階（費半 ^SOX + 那指 ^IXIC，嚴格取 us_date < 台股日期 d）
    sox_df = fetch_us_index_history("%5ESOX", years=6)
    ixic_df = fetch_us_index_history("%5EIXIC", years=6)
    sox_above_list, ixic_above_list = [], []
    for d in df["date"]:
        s_sub = sox_df[sox_df["us_date"] < d] if not sox_df.empty else pd.DataFrame()
        i_sub = ixic_df[ixic_df["us_date"] < d] if not ixic_df.empty else pd.DataFrame()
        sox_above_list.append(int(s_sub.iloc[-1]["above_ma20"]) if not s_sub.empty else 1)
        ixic_above_list.append(int(i_sub.iloc[-1]["above_ma20"]) if not i_sub.empty else 1)
    df["sox_above_ma20"] = sox_above_list
    df["ixic_above_ma20"] = ixic_above_list

    # 4. 全市場廣度
    cache_path = "data/stock_5y_cache.parquet"
    if os.path.exists(cache_path):
        sdf = pd.read_parquet(cache_path)
        id_col = "code" if "code" in sdf.columns else ("stock_id" if "stock_id" in sdf.columns else None)
        if id_col and "date" in sdf.columns and "close" in sdf.columns:
            sdf["close"] = sdf["close"].apply(sfloat)
            sdf = sdf[sdf["close"] > 0].sort_values([id_col, "date"]).copy()
            if "bias_ma20" in sdf.columns:
                b20 = pd.to_numeric(sdf["bias_ma20"], errors="coerce")
                sdf["above_ma20"] = np.where(b20.notna(), (b20 > 0).astype(float), np.nan)
            else:
                sdf["s_ma20"] = sdf.groupby(id_col)["close"].transform(lambda s: s.rolling(20).mean())
                sdf["above_ma20"] = np.where(sdf["s_ma20"].notna(), (sdf["close"] > sdf["s_ma20"]).astype(float), np.nan)

            if "open" in sdf.columns:
                op_s = sdf["open"].apply(sfloat)
                sdf["is_red"] = np.where(op_s > 0, (sdf["close"] > op_s).astype(float), np.nan)
            elif "ret_1d" in sdf.columns:
                r1_s = pd.to_numeric(sdf["ret_1d"], errors="coerce")
                sdf["is_red"] = np.where(r1_s.notna(), (r1_s > 0).astype(float), np.nan)
            else:
                sdf["is_red"] = sdf["above_ma20"]

            brd = sdf.groupby("date").agg(
                pct_above_ma20=("above_ma20", "mean"),
                pct_red=("is_red", "mean")
            ).reset_index()
            df = df.merge(brd, on="date", how="left")
    else:
        df["pct_above_ma20"] = np.where(df["close"] > df["ma20"], 0.58, 0.35)
        df["pct_red"] = np.where(df["ret_1d"] > 0, 0.55, 0.40)

    df["pct_above_ma20"] = df["pct_above_ma20"].ffill(limit=2).fillna(0.5)
    df["pct_red"] = df["pct_red"].ffill(limit=2).fillna(0.5)

    # 5. 三大法人現貨買賣超
    inst_df = fetch_fm("TaiwanStockTotalInstitutionalInvestors", start_date=start_str, end_date=end_str)
    if not inst_df.empty:
        inst_df["diff_yi"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1e8
        inst_dates = sorted(inst_df["date"].unique().tolist())
        inst_daily = pd.DataFrame({"date": inst_dates})
        f_map = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum()
        t_map = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["diff_yi"].sum()
        inst_daily["f_net"] = inst_daily["date"].map(f_map).fillna(0.0)
        inst_daily["t_net"] = inst_daily["date"].map(t_map).fillna(0.0)
        inst_daily["f_net_5d"] = inst_daily["f_net"].rolling(5, min_periods=1).sum()
        inst_daily["t_net_5d"] = inst_daily["t_net"].rolling(5, min_periods=1).sum()
        df = df.merge(inst_daily[["date", "f_net", "t_net", "f_net_5d", "t_net_5d"]], on="date", how="left")
    else:
        df["f_net_5d"] = 0.0
        df["t_net_5d"] = 0.0

    df["f_net_5d"] = df["f_net_5d"].ffill(limit=2).fillna(0.0)
    df["t_net_5d"] = df["t_net_5d"].ffill(limit=2).fillna(0.0)

    # 6. 台指期價差 + 外資台指期未平倉淨口數
    tx_df = fetch_fm("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    if not tx_df.empty:
        if "trading_session" in tx_df.columns:
            tx_df = tx_df[tx_df["trading_session"] == "position"].copy()
        tx_df["vol_n"] = tx_df["volume"].apply(sfloat)
        tx_df["tx_close"] = tx_df["close"].apply(sfloat)
        tx_df = tx_df[tx_df["tx_close"] > 0].sort_values(["date", "vol_n"], ascending=[True, False]).drop_duplicates("date")
        df = df.merge(tx_df[["date", "tx_close"]], on="date", how="left")
        df["basis_pct"] = np.where(df["tx_close"].notna(), (df["tx_close"] - df["close"]) / df["close"] * 100.0, np.nan)
    else:
        df["basis_pct"] = 0.0
    df["basis_pct"] = df["basis_pct"].ffill(limit=2).fillna(0.0)

    fut_inst = fetch_fm("TaiwanFuturesInstitutionalInvestors", data_id="TX", start_date=start_str, end_date=end_str)
    if not fut_inst.empty:
        inv_col = (
            "institutional_investors" if "institutional_investors" in fut_inst.columns
            else ("name" if "name" in fut_inst.columns else None)
        )
        if inv_col:
            inv_str = fut_inst[inv_col].astype(str)
            f_oi = fut_inst[inv_str.str.contains("外資|Foreign", case=False, na=False)].copy()
            if not f_oi.empty:
                if (
                    "long_open_interest_balance_volume" in f_oi.columns
                    and "short_open_interest_balance_volume" in f_oi.columns
                ):
                    f_oi["f_oi_net"] = (
                        f_oi["long_open_interest_balance_volume"].apply(sfloat)
                        - f_oi["short_open_interest_balance_volume"].apply(sfloat)
                    )
                elif "open_interest_balance" in f_oi.columns:
                    f_oi["f_oi_net"] = f_oi["open_interest_balance"].apply(sfloat)

                if "f_oi_net" in f_oi.columns:
                    f_oi_daily = f_oi.groupby("date")["f_oi_net"].sum().reset_index().sort_values("date")
                    df = df.merge(f_oi_daily, on="date", how="left")
                    print(f"✅ 外資台指期未平倉載入成功：{len(f_oi_daily)} 日（最新：{f_oi_daily.iloc[-1]['f_oi_net']:+,.0f} 口）")

    if "f_oi_net" not in df.columns:
        print("⚠️ 未取得外資台指期未平倉資料，退回中性預設值 -15000 口。")
        df["f_oi_net"] = -15000.0
    df["f_oi_net"] = df["f_oi_net"].ffill(limit=2).fillna(-15000.0)

    # 7. 本地 TXO 選擇權特徵快取與差額補抓
    max_txo_cached_date = ""
    if os.path.exists(TXO_CACHE_PATH):
        try:
            txo_df = pd.read_parquet(TXO_CACHE_PATH)
            txo_cols = [c for c in ["date", "txo_pc_ratio", "txo_vix", "txo_vix_chg", "txo_pc_bias20"] if c in txo_df.columns]
            if "date" in txo_cols and len(txo_cols) > 1:
                txo_clean = txo_df[txo_cols].drop_duplicates("date").sort_values("date")
                df = df.merge(txo_clean, on="date", how="left")
                if "txo_pc_ratio" in df.columns:
                    df["pc_ratio"] = df["txo_pc_ratio"]
                    valid_pc_dates = txo_clean.dropna(subset=["txo_pc_ratio"])["date"]
                    if not valid_pc_dates.empty:
                        max_txo_cached_date = str(valid_pc_dates.max())
                print(f"🎯 已載入本地 TXO 選擇權特徵快取：{len(txo_clean)} 日（最新：{max_txo_cached_date}）")
        except Exception as e:
            print(f"⚠️ 讀取 {TXO_CACHE_PATH} 失敗：{e}")

    latest_taiex_date = str(df["date"].max())
    if (not max_txo_cached_date) or (max_txo_cached_date < latest_taiex_date):
        gap_start = max_txo_cached_date if max_txo_cached_date else (now_tw - timedelta(days=15)).strftime("%Y-%m-%d")
        opt_df = fetch_fm("TaiwanOptionDaily", data_id="TXO", start_date=gap_start, end_date=end_str)
        if not opt_df.empty and "call_put" in opt_df.columns and "open_interest" in opt_df.columns:
            if "trading_session" in opt_df.columns:
                opt_df = opt_df[opt_df["trading_session"].astype(str).str.lower() == "position"].copy()
            opt_df["cp_low"] = opt_df["call_put"].astype(str).str.lower().str.strip()
            opt_df["oi_num"] = opt_df["open_interest"].apply(sfloat)
            put_oi = opt_df[opt_df["cp_low"] == "put"].groupby("date")["oi_num"].sum()
            call_oi = opt_df[opt_df["cp_low"] == "call"].groupby("date")["oi_num"].sum()
            pc_recent = (put_oi / call_oi.replace(0, np.nan) * 100.0).to_dict()
            if "pc_ratio" not in df.columns:
                df["pc_ratio"] = df["date"].map(pc_recent)
            else:
                df["pc_ratio"] = df["date"].map(pc_recent).combine_first(df["pc_ratio"])

    if "pc_ratio" not in df.columns:
        df["pc_ratio"] = 100.0
    df["pc_ratio"] = df["pc_ratio"].ffill(limit=2).fillna(100.0)

    # 8. 大盤融資變化
    mg_df = fetch_fm("TaiwanStockTotalMarginPurchaseShortSale", start_date=start_str, end_date=end_str)
    if not mg_df.empty:
        m_only = mg_df[mg_df["name"] == "MarginPurchaseMoney"].copy()
        m_only["m_bal"] = m_only["TodayBalance"].apply(sfloat) / 1e8
        m_only = m_only[m_only["m_bal"] > 0].sort_values("date").drop_duplicates("date")
        m_only["m_chg_5d_pct"] = m_only["m_bal"].pct_change(5) * 100.0
        df = df.merge(m_only[["date", "m_bal", "m_chg_5d_pct"]], on="date", how="left")
    if "m_chg_5d_pct" not in df.columns:
        df["m_chg_5d_pct"] = 0.0
    df["m_chg_5d_pct"] = df["m_chg_5d_pct"].ffill(limit=2).fillna(0.0)

    # 八大維度正規化得分（0.0 / 0.5 / 1.0）
    df["1_taiex_trend"] = np.where((df["close"] > df["ma20"]) & (df["close"] > df["ma60"]) & (df["ma60_slope"] > 0), 1.0,
                          np.where((df["close"] > df["ma60"]) | (df["close"] > df["ma20"]), 0.5, 0.0))
    df["2_tpex_trend"] = np.where((df["tpex_close"] > df["tpex_ma20"]) & (df["tpex_close"] > df["tpex_ma60"]), 1.0,
                         np.where((df["tpex_close"] > df["tpex_ma20"]) | (df["tpex_close"] > df["tpex_ma60"]), 0.5, 0.0))
    us_sum = df["sox_above_ma20"] + df["ixic_above_ma20"]
    df["3_us_tech_sox_ixic"] = np.where(us_sum == 2, 1.0, np.where(us_sum == 1, 0.5, 0.0))
    df["4_market_breadth"] = np.where((df["pct_above_ma20"] >= 0.52) & (df["pct_red"] >= 0.50), 1.0,
                             np.where(df["pct_above_ma20"] >= 0.40, 0.5, 0.0))
    is_hollow_high = (df["close"] >= df["high_20"] * 0.995) & (df["vol_ratio_20"] < 0.85)
    is_heavy_dump = (df["ret_1d"] < -1.2) & (df["vol_ratio_20"] > 1.25)
    df["5_volume_price_health"] = np.where(is_hollow_high | is_heavy_dump, 0.0,
                                  np.where((df["ret_1d"] > 0) & (df["vol_ratio_20"] >= 0.95), 1.0, 0.5))
    df["6_spot_inst"] = np.where((df["f_net_5d"] > 150) & (df["t_net_5d"] > 30), 1.0,
                        np.where((df["f_net_5d"] > 0) | (df["t_net_5d"] > 50), 0.5, 0.0))
    df["7_futures_oi_basis"] = np.where((df["f_oi_net"] > -25000) & (df["basis_pct"] >= -0.20), 1.0,
                               np.where(df["f_oi_net"] > -38000, 0.5, 0.0))
    df["8_option_pc_margin"] = np.where((df["pc_ratio"] >= 105) & (df["m_chg_5d_pct"] <= 3.5), 1.0,
                               np.where((df["pc_ratio"] >= 90) & (df["m_chg_5d_pct"] <= 5.0), 0.5, 0.0))

    dim_cols = list(DIM_NAMES.keys())
    valid = df.dropna(subset=["ma60", "fwd_20d"]).copy().reset_index(drop=True)

    split_idx = int(len(valid) * 0.7)
    train_df = valid.iloc[:split_idx].copy()
    test_df = valid.iloc[split_idx:].copy()

    weights, ic_stats = calc_data_driven_weights(train_df, dim_cols, shrinkage=0.30)

    def apply_temp(sub_df):
        score = sum(sub_df[col] * weights[col] for col in dim_cols)
        return np.round(score).astype(int)

    df["temperature"] = apply_temp(df)
    df["target_exposure"] = df["temperature"].apply(calc_target_exposure)
    df["regime_label"] = df["temperature"].apply(classify_temp)

    valid["temperature"] = apply_temp(valid)
    valid["target_exposure"] = valid["temperature"].apply(calc_target_exposure)
    valid["regime_label"] = valid["temperature"].apply(classify_temp)
    test_df["temperature"] = apply_temp(test_df)
    test_df["regime_label"] = test_df["temperature"].apply(classify_temp)

    bucket_meta = [(lbl, f"{exp_pct:+}%") for _, _, lbl, exp_pct, _ in REGIME_TIERS]

    # 每日照常計算完整回測表供 JSON 輸出，僅在週一（或強制模式）寫入 Telegram 推播
    summary_rows = []
    history_lines = [
        f"📊 樣本：{valid['date'].iloc[0]} ~ {valid['date'].iloc[-1]}（共 {len(valid)} 日｜前70%定權重・後30%盲測）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>⚖️ 各維度回測權重（IC 平滑加權，總和 100 分）</b>"
    ]
    for col in sorted(dim_cols, key=lambda c: weights[c], reverse=True):
        st = ic_stats[col]
        history_lines.append(
            f"• {DIM_NAMES[col]}：<b>{weights[col]}分</b>（IC20 {st['ic_20d']:+.3f}｜多空差 {st['edge_20d_pct']:+.2f}%）"
        )

    history_lines.append("━━━━━━━━━━━━━━━━━━")
    for lbl, exp_rng in bucket_meta:
        sub = valid[valid["regime_label"] == lbl]
        sub_oos = test_df[test_df["regime_label"] == lbl]
        if sub.empty:
            history_lines.append(f"<b>{lbl}</b>（目標曝險 <b>{exp_rng}</b>）：樣本 0 日")
            continue
        cnt = int(len(sub))
        wr5 = round(float((sub["fwd_5d"] > 0).mean() * 100), 1)
        avg5 = round(float(sub["fwd_5d"].mean()), 2)
        wr20 = round(float((sub["fwd_20d"] > 0).mean() * 100), 1)
        avg20 = round(float(sub["fwd_20d"].mean()), 2)
        oos_wr20 = round(float((sub_oos["fwd_20d"] > 0).mean() * 100), 1) if not sub_oos.empty else None
        oos_avg20 = round(float(sub_oos["fwd_20d"].mean()), 2) if not sub_oos.empty else None
        avg_exp = int(round(float(sub["target_exposure"].mean())))

        summary_rows.append({
            "regime": lbl,
            "exposure_range": exp_rng,
            "target_exposure_pct": avg_exp,
            "days": cnt,
            "win_rate_5d": wr5,
            "avg_ret_5d": avg5,
            "win_rate_20d": wr20,
            "avg_ret_20d": avg20,
            "oos_days": int(len(sub_oos)),
            "oos_win_rate_20d": oos_wr20,
            "oos_avg_ret_20d": oos_avg20
        })
        oos_txt = f"｜盲測T+20 {oos_wr20}% ({oos_avg20:+.2f}%)" if oos_wr20 is not None else ""
        history_lines.extend([
            f"<b>{lbl}</b>（目標曝險 <b>{exp_rng}</b>）",
            f"   ├ {cnt} 日｜T+5 勝率 <b>{wr5}%</b>（{avg5:+.2f}%）",
            f"   └ T+20 勝率 <b>{wr20}%</b>（<b>{avg20:+.2f}%</b>）{oos_txt}"
        ])

    latest_row = df.iloc[-1]
    latest_temp = int(latest_row["temperature"])
    latest_exp = int(latest_row["target_exposure"])
    latest_cmd = get_action_cmd(latest_temp)

    txo_snapshot = {}
    for col in ["txo_vix", "txo_vix_chg", "txo_pc_bias20"]:
        if col in df.columns and pd.notna(latest_row.get(col)):
            txo_snapshot[col] = round(float(latest_row[col]), 2)

    breakdown_weighted = {
        col: round(float(latest_row[col]) * weights[col], 1) for col in dim_cols
    }

    latest_status = {
        "date": str(latest_row["date"]),
        "temperature": latest_temp,
        "max_temperature": 100,
        "label": str(latest_row["regime_label"]),
        "target_exposure_pct": latest_exp,
        "action_cmd": latest_cmd,
        "f_oi_net": int(round(float(latest_row["f_oi_net"]))),
        "pc_ratio": round(float(latest_row["pc_ratio"]), 2),
        "txo": txo_snapshot,
        "weights": weights,
        "ic_stats": ic_stats,
        "breakdown_pts": breakdown_weighted
    }

    txo_line = ""
    if txo_snapshot:
        vix_txt = f"VIX {txo_snapshot.get('txo_vix', 'n/a')} ({txo_snapshot.get('txo_vix_chg', 0):+.2f})" if "txo_vix" in txo_snapshot else ""
        pc_txt = f"P/C乖離20日 {txo_snapshot.get('txo_pc_bias20', 0):+.2f}" if "txo_pc_bias20" in txo_snapshot else ""
        txo_line = "｜".join(x for x in [vix_txt, pc_txt] if x)

    if show_full_history:
        report_lines = [
            f"🌡️ <b>【純 0–100 市場溫度計（週一完整回測版）】</b>（{end_str}）",
            *history_lines,
            "━━━━━━━━━━━━━━━━━━",
            f"📍 <b>最新交易日（{latest_status['date']}）市場溫度：{latest_temp} / 100</b>",
            f"🎯 目標總曝險：<b>{latest_exp:+}%</b>｜{latest_cmd}",
            f"📊 外資期貨淨OI：<b>{latest_status['f_oi_net']:+,} 口</b>｜選擇權 P/C：<b>{latest_status['pc_ratio']:.1f}%</b>"
        ]
    else:
        report_lines = [
            f"🌡️ <b>【市場溫度計晨報】</b>（{latest_status['date']} 基準）",
            f"📍 市場溫度：<b>{latest_temp} / 100</b>｜目標總曝險：<b>{latest_exp:+}%</b>",
            f"🎯 作戰指令：{latest_cmd}",
            f"📊 外資期貨淨OI：<b>{latest_status['f_oi_net']:+,} 口</b>｜選擇權 P/C：<b>{latest_status['pc_ratio']:.1f}%</b>"
        ]

    if txo_line:
        report_lines.append(f"📈 TXO 情緒輔助：{txo_line}")
    if latest_temp <= 10:
        report_lines.append("⚠️ <i>註：過度悲觀區（0~10分）常落入超跌反彈區，已自動切換為停止追空、留意右側止跌。</i>")

    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
                "scale": "0-100",
                "weights": weights,
                "ic_stats": ic_stats,
                "latest": latest_status,
                "backtest_table": summary_rows
            },
            f,
            ensure_ascii=False,
            indent=2,
            default=_json_default
        )

    send_tg("\n".join(report_lines))
    print("\n".join(report_lines))


if __name__ == "__main__":
    run_market_regime_backtest()
