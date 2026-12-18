import os
import json
import warnings
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

PARQUET_PATH = "data/tx_1m_5y.parquet"
OUT_JSON_PATH = "public/tx_intraday_ml_latest.json"
OUT_OOS_CSV = "data/tx_intraday_ml_oos.csv"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

HORIZON_MIN = 30          # 預測未來 30 分鐘漲跌
SAMPLE_EVERY_MIN = 15     # 每 15 分鐘取一個決策點（降低樣本自相關與訓練耗時）
COST_PTS = 6.0            # 來回交易成本（滑價+手續費+稅）保守估 6 點
PROB_LONG_TH = 0.56       # 高信心做多門檻
PROB_SHORT_TH = 0.44      # 高信心放空門檻
RETRAIN_STEP_DAYS = 60    # 每 60 個交易日滾動重訓一次

FEATURE_COLS = [
    "ret_5m",
    "ret_15m",
    "ret_30m",
    "ret_60m",
    "std_15m",
    "std_30m",
    "vol_ratio_15_60",
    "ema_diff_5_20",
    "dist_vwap_pct",
    "dist_day_open_pct",
    "pos_in_day_range",
    "vol_spike_5_30",
    "up_bar_ratio_15m",
    "signed_vol_ratio_15m",
    "minute_of_day",
]


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=20)
    except Exception as e:
        print(f"⚠️ Telegram 發送異常: {e}")


def calc_pf(pts_series):
    gains = pts_series[pts_series > 0].sum()
    losses = abs(pts_series[pts_series < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return round(float(gains / losses), 2)


def normalize_columns(df):
    """對齊實際 parquet 欄位：date + minute、篩選主力合約 contract_date、優先使用 high/low"""
    print(f"🔎 原始 parquet：{df.shape}｜欄位：{list(df.columns)}")
    col_map = {c: c.lower().strip() for c in df.columns}
    df = df.rename(columns=col_map)

    # 1. 合併 date + minute 成完整時間 dt
    if "date" in df.columns and "minute" in df.columns:
        dt = pd.to_datetime(df["date"].astype(str).str.slice(0, 10) + " " + df["minute"].astype(str), errors="coerce")
    elif "date" in df.columns and "time" in df.columns:
        dt = pd.to_datetime(df["date"].astype(str).str.slice(0, 10) + " " + df["time"].astype(str), errors="coerce")
    elif "datetime" in df.columns:
        dt = pd.to_datetime(df["datetime"], errors="coerce")
    else:
        raise ValueError(f"找不到時間欄位，實際欄位：{list(df.columns)}")

    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
    df["dt"] = dt

    # 2. 若同時存在 TX 與其他 futures_id，只留 TX
    if "futures_id" in df.columns:
        df = df[df["futures_id"].astype(str).str.strip() == "TX"].copy()

    # 3. 數值轉型（高低價優先用 high / low，若缺值才用 max / min 補）
    for c in ["open", "high", "low", "max", "min", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "high" in df.columns and "max" in df.columns:
        df["high"] = df["high"].fillna(df["max"])
    elif "high" not in df.columns and "max" in df.columns:
        df["high"] = df["max"]

    if "low" in df.columns and "min" in df.columns:
        df["low"] = df["low"].fillna(df["min"])
    elif "low" not in df.columns and "min" in df.columns:
        df["low"] = df["min"]

    df["volume"] = df["volume"].fillna(0.0) if "volume" in df.columns else 1.0
    df = df.dropna(subset=["dt", "open", "high", "low", "close"]).copy()
    df = df[df["close"] > 0].copy()

    # 4. 只保留「每日總成交量最大的主力合約」(contract_date)，避免遠近月混雜
    if "contract_date" in df.columns:
        df["_d"] = df["dt"].dt.strftime("%Y-%m-%d")
        vol_by_contract = df.groupby(["_d", "contract_date"], as_index=False)["volume"].sum()
        main_contract = vol_by_contract.sort_values("volume", ascending=False).drop_duplicates("_d")[["_d", "contract_date"]]
        df = df.merge(main_contract, on=["_d", "contract_date"], how="inner").drop(columns=["_d"])

    if (df["volume"] > 0).sum() == 0:
        print("⚠️ volume 欄位全為 0，改用 1.0 代理")
        df["volume"] = 1.0

    df = df.sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
    print(f"✅ 主力合約正規化後：{len(df):,} 筆｜時間範圍：{df['dt'].min()} ~ {df['dt'].max()}")
    return df[["dt", "open", "high", "low", "close", "volume"]]


def build_intraday_features(df):
    """僅使用台灣期貨日盤（08:45 ~ 13:45），所有特徵與目標嚴格在當日內計算"""
    t_min = df["dt"].dt.hour * 60 + df["dt"].dt.minute
    day_mask = (t_min >= 8 * 60 + 45) & (t_min <= 13 * 60 + 45)
    df = df[day_mask].copy().reset_index(drop=True)
    print(f"🌞 日盤(08:45~13:45)過濾後：{len(df):,} 筆")
    if df.empty:
        raise ValueError("日盤過濾後為 0 筆！請檢查 log 中的 dt 時間範圍是否為 UTC 或缺少時分秒。")

    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["minute_of_day"] = df["dt"].dt.hour * 60 + df["dt"].dt.minute - (8 * 60 + 45)

    g = df.groupby("date", group_keys=False)

    # 1 分 K 基礎報酬與方向
    df["ret_1m"] = g["close"].pct_change(1) * 100.0
    df["up_bar"] = (df["close"] > df["open"]).astype(float)
    df["signed_vol"] = np.where(df["close"] >= df["open"], df["volume"], -df["volume"])

    # 過去不同視窗的動能報酬（%）
    for w in (5, 15, 30, 60):
        df[f"ret_{w}m"] = g["close"].pct_change(w) * 100.0

    # 波動率與波動急升比
    df["std_15m"] = g["ret_1m"].transform(lambda s: s.rolling(15).std())
    df["std_30m"] = g["ret_1m"].transform(lambda s: s.rolling(30).std())
    df["std_60m"] = g["ret_1m"].transform(lambda s: s.rolling(60).std())
    df["vol_ratio_15_60"] = df["std_15m"] / df["std_60m"].replace(0, np.nan)

    # 均線乖離（短 vs 中）
    ema5 = g["close"].transform(lambda s: s.ewm(span=5, adjust=False).mean())
    ema20 = g["close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    df["ema_diff_5_20"] = (ema5 - ema20) / df["close"] * 100.0

    # 日內 VWAP 與當日開盤/高低區間位置
    typ_p = (df["high"] + df["low"] + df["close"]) / 3.0
    cum_pv = (typ_p * df["volume"]).groupby(df["date"]).cumsum()
    cum_v = df["volume"].groupby(df["date"]).cumsum().replace(0, np.nan)
    vwap = cum_pv / cum_v
    df["dist_vwap_pct"] = (df["close"] - vwap) / vwap * 100.0

    day_open = g["open"].transform("first")
    df["dist_day_open_pct"] = (df["close"] - day_open) / day_open * 100.0
    cum_hi = g["high"].cummax()
    cum_lo = g["low"].cummin()
    df["pos_in_day_range"] = (df["close"] - cum_lo) / (cum_hi - cum_lo).replace(0, np.nan)

    # 量能微結構
    vol_ma5 = g["volume"].transform(lambda s: s.rolling(5).mean())
    vol_ma30 = g["volume"].transform(lambda s: s.rolling(30).mean())
    df["vol_spike_5_30"] = vol_ma5 / vol_ma30.replace(0, np.nan)
    df["up_bar_ratio_15m"] = g["up_bar"].transform(lambda s: s.rolling(15).mean())
    sum_sv15 = g["signed_vol"].transform(lambda s: s.rolling(15).sum())
    sum_v15 = g["volume"].transform(lambda s: s.rolling(15).sum()).replace(0, np.nan)
    df["signed_vol_ratio_15m"] = sum_sv15 / sum_v15

    # 預測目標：同日未來 30 分鐘的漲跌點數與方向
    df["fwd_pts"] = g["close"].shift(-HORIZON_MIN) - df["close"]
    df["target_up"] = (df["fwd_pts"] > 0).astype(float)
    df.loc[df["fwd_pts"].isna(), "target_up"] = np.nan

    # 只取開盤滿 60 分鐘後、且收盤前至少留 30 分鐘的整點取樣點
    valid = df.dropna(subset=FEATURE_COLS + ["target_up"]).copy()
    print(f"🧹 移除 NaN 後：{len(valid):,} 筆")
    valid = valid[valid["minute_of_day"] % SAMPLE_EVERY_MIN == 0].reset_index(drop=True)
    print(f"⏱️ 每 {SAMPLE_EVERY_MIN} 分鐘取樣後：{len(valid):,} 筆")
    return valid


def make_lgb():
    return lgb.LGBMClassifier(
        objective="binary",
        metric="auc",
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=3.0,
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def make_logreg():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
    ])


def run_tx_intraday_ml():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"⏱️ 啟動【台指期 TX 日內 1分K 預測未來 {HORIZON_MIN} 分鐘 ML 盲測】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    if not os.path.exists(PARQUET_PATH):
        raise FileNotFoundError(f"找不到 {PARQUET_PATH}")

    raw_df = pd.read_parquet(PARQUET_PATH)
    df = normalize_columns(raw_df)
    data = build_intraday_features(df)

    dates = sorted(data["date"].unique())
    init_train_n = max(120, int(len(dates) * 0.55))
    print(f"📊 有效日盤天數：{len(dates)} 日｜取樣點總數：{len(data):,} 筆｜起步訓練天數：{init_train_n} 日")

    oos_frames = []
    fi_accum = np.zeros(len(FEATURE_COLS))
    n_folds = 0

    for i in range(init_train_n, len(dates), RETRAIN_STEP_DAYS):
        tr_dates = set(dates[: i - 1])  # 留 1 個交易日隔離
        te_dates = set(dates[i : min(i + RETRAIN_STEP_DAYS, len(dates))])
        tr = data[data["date"].isin(tr_dates)]
        te = data[data["date"].isin(te_dates)].copy()
        if tr.empty or te.empty:
            continue

        m_lgb = make_lgb()
        m_lgb.fit(tr[FEATURE_COLS], tr["target_up"].astype(int))
        te["prob_lgb"] = m_lgb.predict_proba(te[FEATURE_COLS])[:, 1]

        m_lr = make_logreg()
        m_lr.fit(tr[FEATURE_COLS], tr["target_up"].astype(int))
        te["prob_lr"] = m_lr.predict_proba(te[FEATURE_COLS])[:, 1]

        oos_frames.append(te[["dt", "date", "close", "fwd_pts", "target_up", "prob_lgb", "prob_lr"]])
        fi_accum += m_lgb.booster_.feature_importance(importance_type="gain")
        n_folds += 1

    oos = pd.concat(oos_frames, ignore_index=True)
    y_true = oos["target_up"].astype(int)

    results = {}
    for key, col in [("lgb", "prob_lgb"), ("lr", "prob_lr")]:
        auc = float(roc_auc_score(y_true, oos[col]))
        acc = float(accuracy_score(y_true, (oos[col] >= 0.5).astype(int)) * 100.0)
        oos["q"] = pd.qcut(oos[col].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
        q_pts = {q: round(float(oos.loc[oos["q"] == q, "fwd_pts"].mean()), 2) for q in ["Q1", "Q2", "Q3", "Q4"]}
        spread = round(q_pts["Q4"] - q_pts["Q1"], 2)

        sig = np.where(oos[col] >= PROB_LONG_TH, 1, np.where(oos[col] <= PROB_SHORT_TH, -1, 0))
        t_mask = sig != 0
        net_pts = sig[t_mask] * oos.loc[t_mask, "fwd_pts"].values - COST_PTS
        net_s = pd.Series(net_pts)
        trade_stats = {
            "count": int(t_mask.sum()),
            "wr_pct": round(float((net_s > 0).mean() * 100.0), 1) if len(net_s) > 0 else 0.0,
            "pf": calc_pf(net_s) if len(net_s) > 0 else 0.0,
            "avg_pts": round(float(net_s.mean()), 2) if len(net_s) > 0 else 0.0,
            "tot_pts": round(float(net_s.sum()), 1) if len(net_s) > 0 else 0.0,
        }
        results[key] = {
            "auc": round(auc, 3),
            "acc_pct": round(acc, 1),
            "q_avg_pts": q_pts,
            "q4_minus_q1_pts": spread,
            "trades": trade_stats,
        }

    fi_mean = fi_accum / max(1, n_folds)
    top_feats = pd.DataFrame({"feature": FEATURE_COLS, "gain": fi_mean}).sort_values("gain", ascending=False).head(6)

    os.makedirs(os.path.dirname(OUT_OOS_CSV), exist_ok=True)
    oos.to_csv(OUT_OOS_CSV, index=False, encoding="utf-8-sig")

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "model": f"TX_Intraday_{HORIZON_MIN}m_ML",
        "horizon_min": HORIZON_MIN,
        "sample_every_min": SAMPLE_EVERY_MIN,
        "cost_pts": COST_PTS,
        "oos_range": f"{oos['date'].iloc[0]} ~ {oos['date'].iloc[-1]}",
        "oos_samples": int(len(oos)),
        "base_up_rate_pct": round(float(y_true.mean() * 100.0), 1),
        "results": results,
        "top_features": [{"feature": r["feature"], "gain": round(float(r["gain"]), 1)} for _, r in top_feats.iterrows()],
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lgb_r, lr_r = results["lgb"], results["lr"]
    report = [
        f"⏱️ <b>【台指期 1分K・未來 {HORIZON_MIN} 分鐘方向 ML 盲測】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📊 盲測區間：{payload['oos_range']}（{len(oos):,} 個取樣點｜基準漲率 {payload['base_up_rate_pct']}%）",
        f"⚙️ 每 {SAMPLE_EVERY_MIN} 分鐘取樣｜高信心多≥{PROB_LONG_TH:.2f} / 空≤{PROB_SHORT_TH:.2f}｜已扣 {COST_PTS:.0f} 點成本",
        "━━━━━━━━━━━━━━━━━━",
        f"<b>🌲 LightGBM：</b>AUC <b>{lgb_r['auc']:.3f}</b>｜準確率 {lgb_r['acc_pct']}%｜Q4-Q1 <b>{lgb_r['q4_minus_q1_pts']:+.2f} 點</b>",
        f"   ├ 分層均點：Q1 {lgb_r['q_avg_pts']['Q1']:+.1f} / Q2 {lgb_r['q_avg_pts']['Q2']:+.1f} / Q3 {lgb_r['q_avg_pts']['Q3']:+.1f} / Q4 {lgb_r['q_avg_pts']['Q4']:+.1f}",
        f"   └ 高信心交易：{lgb_r['trades']['count']}筆｜勝率 <b>{lgb_r['trades']['wr_pct']}%</b>｜PF <b>{lgb_r['trades']['pf']}</b>｜均 {lgb_r['trades']['avg_pts']:+.2f} 點｜總 <b>{lgb_r['trades']['tot_pts']:+.0f} 點</b>",
        "━━━━━━━━━━━━━━━━━━",
        f"<b>📏 線性基準：</b>AUC <b>{lr_r['auc']:.3f}</b>｜準確率 {lr_r['acc_pct']}%｜Q4-Q1 <b>{lr_r['q4_minus_q1_pts']:+.2f} 點</b>",
        f"   ├ 分層均點：Q1 {lr_r['q_avg_pts']['Q1']:+.1f} / Q2 {lr_r['q_avg_pts']['Q2']:+.1f} / Q3 {lr_r['q_avg_pts']['Q3']:+.1f} / Q4 {lr_r['q_avg_pts']['Q4']:+.1f}",
        f"   └ 高信心交易：{lr_r['trades']['count']}筆｜勝率 <b>{lr_r['trades']['wr_pct']}%</b>｜PF <b>{lr_r['trades']['pf']}</b>｜均 {lr_r['trades']['avg_pts']:+.2f} 點｜總 <b>{lr_r['trades']['tot_pts']:+.0f} 點</b>",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🧠 LightGBM Top 6 特徵：</b>",
        *[f"  {i+1}. {r['feature']}（{r['gain']:.1f}）" for i, r in enumerate(payload["top_features"])],
    ]
    msg = "\n".join(report)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    run_tx_intraday_ml()
