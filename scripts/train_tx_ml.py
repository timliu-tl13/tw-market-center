import os
import json
import time
import warnings
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score

warnings.filterwarnings("ignore")

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

TXO_CACHE_PATH = "data/txo_features_5y.parquet"
OUT_JSON_PATH = "public/tx_ml_latest.json"
OUT_OOS_CSV = "data/tx_ml_oos_predictions.csv"

COST_PTS = 6.0              # 台指期來回交易成本（滑價+手續費+稅）假設 6 點
INITIAL_TRAIN_DAYS = 500    # 首次訓練最少需要的交易日數
RETRAIN_STEP_DAYS = 60      # 每隔約 1 季（60 交易日）滾動重訓一次
PROB_LONG_TH = 0.56         # 高信心做多門檻
PROB_SHORT_TH = 0.44        # 高信心放空門檻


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


def fetch_us_ret(symbol, years=6):
    """抓取美股指數歷史收盤與單日/5日報酬（用於隔日台指期預測）"""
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
                        rows.append({"us_date": datetime.utcfromtimestamp(t).strftime("%Y-%m-%d"), "close": float(c)})
                df_us = pd.DataFrame(rows).drop_duplicates("us_date").sort_values("us_date").reset_index(drop=True)
                df_us["ret_1d"] = df_us["close"].pct_change(1) * 100.0
                df_us["ret_5d"] = df_us["close"].pct_change(5) * 100.0
                df_us["bias_20"] = (df_us["close"] / df_us["close"].rolling(20).mean() - 1.0) * 100.0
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


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


def calc_pf(pts_series):
    gains = pts_series[pts_series > 0].sum()
    losses = abs(pts_series[pts_series < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return round(float(gains / losses), 2)


def build_dataset():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1900)).strftime("%Y-%m-%d")

    print("📥 下載台指期日夜盤、現貨指數、三大法人與外資未平倉...")
    tx_raw = fetch_fm("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    if tx_raw.empty:
        raise RuntimeError("無法取得 TaiwanFuturesDaily (TX) 資料")

    for col in ["open", "max", "min", "close", "volume"]:
        if col in tx_raw.columns:
            tx_raw[col] = tx_raw[col].apply(sfloat)
    tx_raw = tx_raw[tx_raw["close"] > 0].copy()

    if "trading_session" in tx_raw.columns:
        day_df = tx_raw[tx_raw["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = tx_raw[tx_raw["trading_session"] == "after_market"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
    else:
        day_df = tx_raw.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = pd.DataFrame()

    day_df = day_df.sort_values("date").reset_index(drop=True)
    night_map = night_df.set_index("date")[["open", "max", "min", "close"]].to_dict("index") if not night_df.empty else {}

    rows = []
    dates_list = day_df["date"].tolist()
    for idx, r in day_df.iterrows():
        d_str = str(r["date"])
        prev_d = str(dates_list[idx - 1]) if idx > 0 else ""
        nb = night_map.get(prev_d)
        n_open = nb["open"] if nb and nb["open"] > 0 else r["open"]
        n_close = nb["close"] if nb and nb["close"] > 0 else r["open"]
        sess_high = max(r["max"], nb["max"]) if nb and nb["max"] > 0 else r["max"]
        sess_low = min(r["min"], nb["min"]) if nb and nb["min"] > 0 else r["min"]
        rows.append({
            "date": d_str,
            "open": r["open"], "max": r["max"], "min": r["min"], "close": r["close"],
            "volume": r["volume"],
            "sess_high": sess_high, "sess_low": sess_low,
            "night_ret": (n_close - n_open) / n_open * 100.0 if n_open > 0 else 0.0,
            "day_ret": (r["close"] - r["open"]) / r["open"] * 100.0 if r["open"] > 0 else 0.0,
        })

    df = pd.DataFrame(rows)

    # 技術與波動率特徵
    prev_c = df["close"].shift(1)
    tr = pd.concat([
        df["sess_high"] - df["sess_low"],
        (df["sess_high"] - prev_c).abs(),
        (df["sess_low"] - prev_c).abs()
    ], axis=1).max(axis=1)
    df["atr_3"] = tr.rolling(3).mean()
    df["atr_20"] = tr.rolling(20).mean()
    df["vol_ratio_atr"] = df["atr_3"] / df["atr_20"].replace(0, np.nan)
    df["ret_1d"] = df["close"].pct_change(1) * 100.0
    df["ret_3d"] = df["close"].pct_change(3) * 100.0
    df["ret_5d"] = df["close"].pct_change(5) * 100.0
    df["ret_10d"] = df["close"].pct_change(10) * 100.0
    df["bias_ma5"] = (df["close"] / df["close"].rolling(5).mean() - 1.0) * 100.0
    df["bias_ma20"] = (df["close"] / df["close"].rolling(20).mean() - 1.0) * 100.0
    df["bias_ma60"] = (df["close"] / df["close"].rolling(60).mean() - 1.0) * 100.0
    df["vol_ratio_20"] = df["volume"] / df["volume"].rolling(20).mean().replace(0, np.nan)

    day_rng = (df["max"] - df["min"]).replace(0, np.nan)
    df["close_pos_in_range"] = (df["close"] - df["min"]) / day_rng
    df["upper_shadow_ratio"] = (df["max"] - df[["open", "close"]].max(axis=1)) / day_rng
    df["lower_shadow_ratio"] = (df[["open", "close"]].min(axis=1) - df["min"]) / day_rng
    df["day_minus_night"] = df["day_ret"] - df["night_ret"]

    # 現貨價差
    taiex = fetch_fm("TaiwanStockPrice", data_id="TAIEX", start_date=start_str, end_date=end_str)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        taiex = taiex.sort_values("date").drop_duplicates("date")
        df = df.merge(taiex[["date", "idx_c"]], on="date", how="left")
        df["basis_pct"] = (df["close"] - df["idx_c"]) / df["idx_c"] * 100.0
        df["basis_chg_1d"] = df["basis_pct"].diff(1)
    else:
        df["basis_pct"] = np.nan
        df["basis_chg_1d"] = np.nan

    # 現貨三大法人
    inst = fetch_fm("TaiwanStockTotalInstitutionalInvestors", start_date=start_str, end_date=end_str)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        tot_s = inst.groupby("date")["diff_yi"].sum().rename("inst_total_yi")
        f_s = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        t_s = inst[inst["name"] == "Investment_Trust"].groupby("date")["diff_yi"].sum().rename("trust_yi")
        df = df.merge(tot_s, on="date", how="left").merge(f_s, on="date", how="left").merge(t_s, on="date", how="left")
    else:
        df["inst_total_yi"] = np.nan
        df["foreign_yi"] = np.nan
        df["trust_yi"] = np.nan

    df["foreign_3d_yi"] = df["foreign_yi"].rolling(3).sum()
    df["foreign_5d_yi"] = df["foreign_yi"].rolling(5).sum()

    # 外資台指期未平倉
    fut_inst = fetch_fm("TaiwanFuturesInstitutionalInvestors", data_id="TX", start_date=start_str, end_date=end_str)
    if not fut_inst.empty and "open_interest_balance" in fut_inst.columns:
        f_oi = fut_inst[fut_inst["institutional_investors"].astype(str).str.contains("外資")].copy()
        if not f_oi.empty:
            f_oi["f_oi_net"] = f_oi["open_interest_balance"].apply(sfloat)
            f_oi = f_oi.groupby("date")["f_oi_net"].sum().reset_index()
            df = df.merge(f_oi, on="date", how="left")
    if "f_oi_net" not in df.columns:
        df["f_oi_net"] = np.nan
    df["f_oi_chg_1d"] = df["f_oi_net"].diff(1)
    df["f_oi_chg_5d"] = df["f_oi_net"].diff(5)

    # 本地 TXO 選擇權特徵
    if os.path.exists(TXO_CACHE_PATH):
        txo = pd.read_parquet(TXO_CACHE_PATH)
        txo_cols = [c for c in ["date", "txo_vix", "txo_vix_chg", "txo_pc_bias20"] if c in txo.columns]
        if "date" in txo_cols and len(txo_cols) > 1:
            df = df.merge(txo[txo_cols].drop_duplicates("date"), on="date", how="left")
            print(f"🎯 已合併 TXO 特徵：{txo_cols[1:]}")

    # 美股領先指標（對齊台灣日期 d 之前最新已收盤的美股）
    for sym, prefix in [("%5ESOX", "sox"), ("%5EIXIC", "ixic")]:
        us_df = fetch_us_ret(sym, years=6)
        r1_list, r5_list, b20_list = [], [], []
        for d in df["date"]:
            sub = us_df[us_df["us_date"] < d] if not us_df.empty else pd.DataFrame()
            if not sub.empty:
                last = sub.iloc[-1]
                r1_list.append(last["ret_1d"])
                r5_list.append(last["ret_5d"])
                b20_list.append(last["bias_20"])
            else:
                r1_list.append(np.nan)
                r5_list.append(np.nan)
                b20_list.append(np.nan)
        df[f"{prefix}_ret_1d"] = r1_list
        df[f"{prefix}_ret_5d"] = r5_list
        df[f"{prefix}_bias_20"] = b20_list

    # 日曆特徵
    dts = pd.to_datetime(df["date"])
    df["dow"] = dts.dt.weekday
    df["is_pre_settlement"] = [
        int(is_third_wednesday((d + timedelta(days=1)).to_pydatetime())) for d in dts
    ]

    # 目標變數：T+1 收盤相對 T 收盤（實盤可視為 T 盤後決定隔日方向，抱到 T+1 日盤收盤）
    df["fwd_pts"] = df["close"].shift(-1) - df["close"]
    df["target_up"] = (df["fwd_pts"] > 0).astype(float)
    df.loc[df["fwd_pts"].isna(), "target_up"] = np.nan

    return df


def run_tx_ml():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"🤖 啟動【台指期 TX・LightGBM 滾動盲測模型 v1.0】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    df = build_dataset()
    drop_cols = {"date", "open", "max", "min", "close", "volume", "sess_high", "sess_low", "idx_c", "fwd_pts", "target_up"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    # 過濾掉 MA60 未成熟的前 60 天
    hist = df.iloc[60:].copy().reset_index(drop=True)
    labeled = hist.dropna(subset=["target_up"]).copy().reset_index(drop=True)
    latest_row = hist.iloc[-1:]

    if len(labeled) < INITIAL_TRAIN_DAYS + RETRAIN_STEP_DAYS:
        print(f"❌ 有效訓練樣本不足：{len(labeled)} 筆")
        return

    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.03,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "n_estimators": 200,
        "random_state": 42,
        "verbose": -1,
    }

    # Walk-Forward 滾動盲測（保留 1 天 embargo gap 防止 shift(-1) 洩漏）
    oos_frames = []
    fi_accum = np.zeros(len(feature_cols))
    n_folds = 0

    for start_idx in range(INITIAL_TRAIN_DAYS, len(labeled), RETRAIN_STEP_DAYS):
        end_idx = min(start_idx + RETRAIN_STEP_DAYS, len(labeled))
        train_slice = labeled.iloc[: start_idx - 1]
        test_slice = labeled.iloc[start_idx:end_idx].copy()

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(train_slice[feature_cols], train_slice["target_up"].astype(int))
        test_slice["prob_up"] = model.predict_proba(test_slice[feature_cols])[:, 1]
        oos_frames.append(test_slice[["date", "close", "fwd_pts", "target_up", "prob_up"]])

        fi_accum += model.booster_.feature_importance(importance_type="gain")
        n_folds += 1

    oos = pd.concat(oos_frames, ignore_index=True)
    auc = roc_auc_score(oos["target_up"].astype(int), oos["prob_up"])
    acc_all = accuracy_score(oos["target_up"].astype(int), (oos["prob_up"] >= 0.5).astype(int))

    # 高信心訊號回測（扣來回 6 點）
    oos["signal"] = np.where(oos["prob_up"] >= PROB_LONG_TH, 1, np.where(oos["prob_up"] <= PROB_SHORT_TH, -1, 0))
    trades = oos[oos["signal"] != 0].copy()
    trades["net_pts"] = trades["signal"] * trades["fwd_pts"] - COST_PTS

    long_t = trades[trades["signal"] == 1]
    short_t = trades[trades["signal"] == -1]

    def summarize(sub):
        if sub.empty:
            return {"count": 0, "wr": 0.0, "pf": 0.0, "tot_pts": 0.0}
        return {
            "count": int(len(sub)),
            "wr": round(float((sub["net_pts"] > 0).mean() * 100.0), 1),
            "pf": calc_pf(sub["net_pts"]),
            "tot_pts": round(float(sub["net_pts"].sum()), 1),
        }

    s_all = summarize(trades)
    s_long = summarize(long_t)
    s_short = summarize(short_t)

    # 特徵重要度 Top 8
    fi_mean = fi_accum / max(1, n_folds)
    fi_df = pd.DataFrame({"feature": feature_cols, "gain": fi_mean}).sort_values("gain", ascending=False)
    top_feats = fi_df.head(8).to_dict("records")

    # 用全部已標註樣本訓練最新模型，預測最新交易日之後的方向
    final_model = lgb.LGBMClassifier(**lgb_params)
    final_model.fit(labeled[feature_cols], labeled["target_up"].astype(int))
    latest_prob = float(final_model.predict_proba(latest_row[feature_cols])[0, 1])
    latest_date = str(latest_row["date"].iloc[0])

    if latest_prob >= PROB_LONG_TH:
        latest_sig = "🟢 偏多訊號"
    elif latest_prob <= PROB_SHORT_TH:
        latest_sig = "🔴 偏空訊號"
    else:
        latest_sig = "⚪ 中性觀望"

    os.makedirs(os.path.dirname(OUT_OOS_CSV), exist_ok=True)
    oos.to_csv(OUT_OOS_CSV, index=False, encoding="utf-8-sig")

    result = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "model": "LightGBM_TX_v1.0",
        "features_count": len(feature_cols),
        "oos_range": f"{oos['date'].iloc[0]} ~ {oos['date'].iloc[-1]}",
        "oos_days": int(len(oos)),
        "auc": round(float(auc), 4),
        "accuracy_all_pct": round(float(acc_all * 100.0), 1),
        "thresholds": {"long": PROB_LONG_TH, "short": PROB_SHORT_TH, "cost_pts": COST_PTS},
        "trades_all": s_all,
        "trades_long": s_long,
        "trades_short": s_short,
        "top_features": [{"feature": r["feature"], "gain": round(float(r["gain"]), 1)} for r in top_feats],
        "latest": {
            "date": latest_date,
            "prob_up": round(latest_prob, 4),
            "signal": latest_sig
        }
    }

    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    lines = [
        f"🤖 <b>【台指期 TX・LightGBM 滾動盲測報告 v1.0】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📊 盲測區間：{result['oos_range']}（共 {len(oos)} 日｜{n_folds} 次滾動重訓｜{len(feature_cols)} 項特徵）",
        f"🎯 全樣本 AUC：<b>{auc:.3f}</b>｜全猜準確率：<b>{acc_all*100:.1f}%</b>",
        "━━━━━━━━━━━━━━━━━━",
        f"<b>📈 高信心交易模擬</b>（多≥{PROB_LONG_TH:.2f} / 空≤{PROB_SHORT_TH:.2f}｜已扣 {COST_PTS:.0f} 點成本）",
        f"• 合計：<b>{s_all['count']}筆</b>｜勝率 <b>{s_all['wr']}%</b>｜PF <b>{s_all['pf']}</b>｜累計 <b>{s_all['tot_pts']:+.0f} 點</b>",
        f"• 做多：{s_long['count']}筆｜勝率 {s_long['wr']}%｜PF {s_long['pf']}｜{s_long['tot_pts']:+.0f} 點",
        f"• 放空：{s_short['count']}筆｜勝率 {s_short['wr']}%｜PF {s_short['pf']}｜{s_short['tot_pts']:+.0f} 點",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🧠 AI 最看重特徵 Top 8 (Gain)：</b>",
        *[f"  {i+1}. {r['feature']}（{r['gain']:.1f}）" for i, r in enumerate(top_feats)],
        "━━━━━━━━━━━━━━━━━━",
        f"📍 <b>最新交易日（{latest_date}）AI 預測：</b>",
        f"  上漲機率 <b>{latest_prob*100:.1f}%</b>｜判定：<b>{latest_sig}</b>"
    ]
    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    run_tx_ml()
