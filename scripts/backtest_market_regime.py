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
    try:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=20)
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

    # 轉成總和剛好 100 的整數權重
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
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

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
        t2 = t2.sort_values("date").drop_duplicates("date")
        t2["tpex_ma20"] = t2["tpex_close"].rolling(20).mean()
        t2["tpex_ma60"] = t2["tpex_close"].rolling(60).mean()
        df = df.merge(t2[["date", "tpex_close", "tpex_ma20", "tpex_ma60"]], on="date", how="left")
    else:
        df["tpex_close"] = df["close"]
        df["tpex_ma20"] = df["ma20"]
        df["tpex_ma60"] = df["ma60"]

    # 3. 美股主流電子股位階（費半 ^SOX + 那指 ^IXIC）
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
            sdf = sdf.sort_values([id_col, "date"])
            if "bias_ma20" in sdf.columns:
                sdf["above_ma20"] = (sdf["bias_ma20"].apply(sfloat) > 0).astype(int)
            else:
                sdf["s_ma20"] = sdf.groupby(id_col)["close"].transform(lambda s: s.rolling(20).mean())
                sdf["above_ma20"] = (sdf["close"] > sdf["s_ma20"]).astype(int)

            if "open" in sdf.columns:
                sdf["is_red"] = (sdf["close"] > sdf["open"].apply(sfloat)).astype(int)
            elif "ret_1d" in sdf.columns:
                sdf["is_red"] = (sdf["ret_1d"].apply(sfloat) > 0).astype(int)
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
    df["pct_above_ma20"] = df["pct_above_ma20"].fillna(0.5)
    df["pct_red"] = df["pct_red"].fillna(0.5)

    # 5. 三大法人現貨買賣超
    inst_df = fetch_fm("TaiwanStockTotalInstitutionalInvestors", start_date=start_str, end_date=end_str)
    if not inst_df.empty:
        inst_df["diff_yi"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1e8
        f_df = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("f_net")
        t_df = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["diff_yi"].sum().rename("t_net")
        df = df.merge(f_df, on="date", how="left").merge(t_df, on="date", how="left")
    else:
        df["f_net"] = 0.0
        df["t_net"] = 0.0
    df["f_net_5d"] = df["f_net"].fillna(0).rolling(5).sum()
    df["t_net_5d"] = df["t_net"].fillna(0).rolling(5).sum()

    # 6. 台指期價差 + 外資台指期未平倉淨口數
    tx_df = fetch_fm("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    if not tx_df.empty:
        if "trading_session" in tx_df.columns:
            tx_df = tx_df[tx_df["trading_session"] == "position"]
        tx_df["vol_n"] = tx_df["volume"].apply(sfloat)
        tx_df = tx_df.sort_values("vol_n", ascending=False).drop_duplicates("date")
        tx_df["tx_close"] = tx_df["close"].apply(sfloat)
        df = df.merge(tx_df[["date", "tx_close"]], on="date", how="left")
        df["basis_pct"] = (df["tx_close"] - df["close"]) / df["close"] * 100
    else:
        df["basis_pct"] = 0.0
    df["basis_pct"] = df["basis_pct"].fillna(0.0)

    fut_inst = fetch_fm("TaiwanFuturesInstitutionalInvestors", data_id="TX", start_date=start_str, end_date=end_str)
    if not fut_inst.empty and "open_interest_balance" in fut_inst.columns:
        f_oi = fut_inst[fut_inst["institutional_investors"].astype(str).str.contains("外資")].copy()
        if not f_oi.empty:
            f_oi["f_oi_net"] = f_oi["open_interest_balance"].apply(sfloat)
            f_oi = f_oi.groupby("date")["f_oi_net"].sum().reset_index()
            df = df.merge(f_oi, on="date", how="left")
    if "f_oi_net" not in df.columns:
        df["f_oi_net"] = -15000.0
    df["f_oi_net"] = df["f_oi_net"].fillna(-15000.0)

    # 7. 選擇權 Put/Call Ratio + 大盤融資變化
    opt_df = fetch_fm("TaiwanOptionDaily", data_id="TXO", start_date=start_str, end_date=end_str)
    if not opt_df.empty and "call_put" in opt_df.columns and "open_interest" in opt_df.columns:
        if "trading_session" in opt_df.columns:
            opt_df = opt_df[opt_df["trading_session"] == "position"]
        opt_df["oi_num"] = opt_df["open_interest"].apply(sfloat)
        put_oi = opt_df[opt_df["call_put"] == "put"].groupby("date")["oi_num"].sum()
        call_oi = opt_df[opt_df["call_put"] == "call"].groupby("date")["oi_num"].sum()
        pc_df = (put_oi / call_oi.replace(0, np.nan) * 100).rename("pc_ratio").reset_index()
        df = df.merge(pc_df, on="date", how="left")
    if "pc_ratio" not in df.columns:
        df["pc_ratio"] = 100.0
    df["pc_ratio"] = df["pc_ratio"].fillna(100.0)

    # 8. 整合本地 TXO 選擇權特徵（VIX 與 P/C 20日乖離）
    if os.path.exists(TXO_CACHE_PATH):
        try:
            txo_df = pd.read_parquet(TXO_CACHE_PATH)
            txo_cols = [c for c in ["date", "txo_vix", "txo_vix_chg", "txo_pc_bias20"] if c in txo_df.columns]
            if "date" in txo_cols and len(txo_cols) > 1:
                df = df.merge(txo_df[txo_cols].drop_duplicates("date"), on="date", how="left")
                print(f"🎯 已載入 TXO 選擇權特徵：{len(txo_df)} 筆")
        except Exception as e:
            print(f"⚠️ 讀取 {TXO_CACHE_PATH} 失敗：{e}")

    mg_df = fetch_fm("TaiwanStockTotalMarginPurchaseShortSale", start_date=start_str, end_date=end_str)
    if not mg_df.empty:
        m_only = mg_df[mg_df["name"] == "MarginPurchaseMoney"].copy()
        m_only["m_bal"] = m_only["TodayBalance"].apply(sfloat) / 1e8
        m_only = m_only.sort_values("date").drop_duplicates("date")
        m_only["m_chg_5d_pct"] = m_only["m_bal"].pct_change(5) * 100
        df = df.merge(m_only[["date", "m_bal", "m_chg_5d_pct"]], on="date", how="left")
    if "m_chg_5d_pct" not in df.columns:
        df["m_chg_5d_pct"] = 0.0
    df["m_chg_5d_pct"] = df["m_chg_5d_pct"].fillna(0.0)

    # ==========================================================================
    # 八大維度正規化得分（0.0 / 0.5 / 1.0）
    # ==========================================================================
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

    # 切分樣本內（前 70%）決定權重、樣本外（後 30%）驗證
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

    # 彙整純 0-100 六段非線性區間（全樣本 + 樣本外勝率）
    bucket_meta = [(lbl, f"{exp_pct:+}%") for _, _, lbl, exp_pct, _ in REGIME_TIERS]

    summary_rows = []
    report_lines = [
        f"🌡️ <b>【純 0–100 市場溫度計（IC 自動權重｜6 段非線性曝險）】</b>（{end_str}）",
        f"📊 樣本：{valid['date'].iloc[0]} ~ {valid['date'].iloc[-1]}（共 {len(valid)} 日｜前70%定權重・後30%盲測）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>⚖️ 各維度回測權重（IC 平滑加權，總和 100 分）</b>"
    ]
    for col in sorted(dim_cols, key=lambda c: weights[c], reverse=True):
        st = ic_stats[col]
        report_lines.append(
            f"• {DIM_NAMES[col]}：<b>{weights[col]}分</b>（IC20 {st['ic_20d']:+.3f}｜多空差 {st['edge_20d_pct']:+.2f}%）"
        )

    report_lines.append("━━━━━━━━━━━━━━━━━━")
    for lbl, exp_rng in bucket_meta:
        sub = valid[valid["regime_label"] == lbl]
        sub_oos = test_df[test_df["regime_label"] == lbl]
        if sub.empty:
            report_lines.append(f"<b>{lbl}</b>（目標曝險 <b>{exp_rng}</b>）：樣本 0 日")
            continue
        cnt = len(sub)
        wr5 = round((sub["fwd_5d"] > 0).mean() * 100, 1)
        avg5 = round(sub["fwd_5d"].mean(), 2)
        wr20 = round((sub["fwd_20d"] > 0).mean() * 100, 1)
        avg20 = round(sub["fwd_20d"].mean(), 2)
        oos_wr20 = round((sub_oos["fwd_20d"] > 0).mean() * 100, 1) if not sub_oos.empty else None
        oos_avg20 = round(sub_oos["fwd_20d"].mean(), 2) if not sub_oos.empty else None
        avg_exp = int(round(sub["target_exposure"].mean()))

        summary_rows.append({
            "regime": lbl,
            "exposure_range": exp_rng,
            "target_exposure_pct": avg_exp,
            "days": cnt,
            "win_rate_5d": wr5,
            "avg_ret_5d": avg5,
            "win_rate_20d": wr20,
            "avg_ret_20d": avg20,
            "oos_days": len(sub_oos),
            "oos_win_rate_20d": oos_wr20,
            "oos_avg_ret_20d": oos_avg20
        })
        oos_txt = f"｜盲測T+20 {oos_wr20}% ({oos_avg20:+.2f}%)" if oos_wr20 is not None else ""
        report_lines.extend([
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
        "txo": txo_snapshot,
        "weights": weights,
        "ic_stats": ic_stats,
        "breakdown_pts": breakdown_weighted
    }

    report_lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        f"📍 <b>最新交易日（{latest_status['date']}）市場溫度：{latest_temp} / 100</b>",
        f"🎯 目標總曝險：<b>{latest_exp:+}%</b>｜{latest_cmd}"
    ])
    if txo_snapshot:
        vix_txt = f"VIX {txo_snapshot.get('txo_vix', 'n/a')} ({txo_snapshot.get('txo_vix_chg', 0):+.2f})" if "txo_vix" in txo_snapshot else ""
        pc_txt = f"P/C乖離20日 {txo_snapshot.get('txo_pc_bias20', 0):+.2f}" if "txo_pc_bias20" in txo_snapshot else ""
        txo_line = "｜".join(x for x in [vix_txt, pc_txt] if x)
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
            indent=2
        )

    send_tg("\n".join(report_lines))
    print("\n".join(report_lines))


if __name__ == "__main__":
    run_market_regime_backtest()
