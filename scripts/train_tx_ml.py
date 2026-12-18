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
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

TXO_CACHE_PATH = "data/txo_features_5y.parquet"
OUT_JSON_PATH = "public/tx_ml_v2_latest.json"
OUT_OOS_DIR = "data"

COST_PTS = 6.0              # 來回交易成本 6 點
INITIAL_TRAIN_DAYS = 500    # 首次訓練最少需要的交易日數
RETRAIN_STEP_DAYS = 60      # 每隔約 1 季滾動重訓一次

# 精簡 10 大核心特徵（涵蓋美股、趨勢、波動、K棒、價差、選擇權、籌碼）
CORE_FEATURES = [
    "ixic_ret_5d",          # 那指近5日報酬
    "sox_bias_20",          # 費半月線乖離
    "bias_ma60",            # 台指期季線乖離
    "vol_ratio_atr",        # ATR3 / ATR20 波動急升比
    "close_pos_in_range",   # 日盤收盤位置
    "basis_chg_1d",         # 正逆價差單日變化
    "txo_pc_bias20",        # TXO P/C 20日乖離
    "txo_vix_chg",          # TXO VIX 單日變化
    "foreign_5d_yi",        # 外資現貨近5日買賣超(億)
    "f_oi_chg_5d",          # 外資台指期未平倉5日變化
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


def fetch_us_ret(symbol, years=6):
    """抓取美股指數歷史收盤與報酬/乖離"""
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


def build_dataset():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1900)).strftime("%Y-%m-%d")

    print("📥 下載台指期日盤、現貨指數、外資現貨與期貨未平倉...")
    tx_raw = fetch_fm("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    if tx_raw.empty:
        raise RuntimeError("無法取得 TaiwanFuturesDaily (TX) 資料")

    for col in ["open", "max", "min", "close", "volume"]:
        if col in tx_raw.columns:
            tx_raw[col] = tx_raw[col].apply(sfloat)
    tx_raw = tx_raw[tx_raw["close"] > 0].copy()

    if "trading_session" in tx_raw.columns:
        day_df = tx_raw[tx_raw["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
    else:
        day_df = tx_raw.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")

    df = day_df.sort_values("date").reset_index(drop=True)[["date", "open", "max", "min", "close", "volume"]].copy()

    # 技術與波動率特徵
    prev_c = df["close"].shift(1)
    tr = pd.concat([
        df["max"] - df["min"],
        (df["max"] - prev_c).abs(),
        (df["min"] - prev_c).abs()
    ], axis=1).max(axis=1)
    df["atr_3"] = tr.rolling(3).mean()
    df["atr_20"] = tr.rolling(20).mean()
    df["vol_ratio_atr"] = df["atr_3"] / df["atr_20"].replace(0, np.nan)
    df["bias_ma60"] = (df["close"] / df["close"].rolling(60).mean() - 1.0) * 100.0
    day_rng = (df["max"] - df["min"]).replace(0, np.nan)
    df["close_pos_in_range"] = (df["close"] - df["min"]) / day_rng

    # 現貨價差
    taiex = fetch_fm("TaiwanStockPrice", data_id="TAIEX", start_date=start_str, end_date=end_str)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        taiex = taiex.sort_values("date").drop_duplicates("date")
        df = df.merge(taiex[["date", "idx_c"]], on="date", how="left")
        df["basis_pct"] = (df["close"] - df["idx_c"]) / df["idx_c"] * 100.0
        df["basis_chg_1d"] = df["basis_pct"].diff(1)
    else:
        df["basis_chg_1d"] = np.nan

    # 外資現貨買賣超
    inst = fetch_fm("TaiwanStockTotalInstitutionalInvestors", start_date=start_str, end_date=end_str)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        f_s = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        df = df.merge(f_s, on="date", how="left")
        df["foreign_5d_yi"] = df["foreign_yi"].rolling(5).sum()
    else:
        df["foreign_5d_yi"] = np.nan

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
    df["f_oi_chg_5d"] = df["f_oi_net"].diff(5)

    # 本地 TXO 選擇權特徵
    if os.path.exists(TXO_CACHE_PATH):
        txo = pd.read_parquet(TXO_CACHE_PATH)
        txo_cols = [c for c in ["date", "txo_vix_chg", "txo_pc_bias20"] if c in txo.columns]
        if "date" in txo_cols and len(txo_cols) > 1:
            df = df.merge(txo[txo_cols].drop_duplicates("date"), on="date", how="left")
    for c in ["txo_vix_chg", "txo_pc_bias20"]:
        if c not in df.columns:
            df[c] = np.nan

    # 美股領先指標（對齊台灣日期 d 之前最新已收盤的美股）
    sox_df = fetch_us_ret("%5ESOX", years=6)
    ixic_df = fetch_us_ret("%5EIXIC", years=6)
    ixic_r5, sox_b20 = [], []
    for d in df["date"]:
        i_sub = ixic_df[ixic_df["us_date"] < d] if not ixic_df.empty else pd.DataFrame()
        s_sub = sox_df[sox_df["us_date"] < d] if not sox_df.empty else pd.DataFrame()
        ixic_r5.append(i_sub.iloc[-1]["ret_5d"] if not i_sub.empty else np.nan)
        sox_b20.append(s_sub.iloc[-1]["bias_20"] if not s_sub.empty else np.nan)
    df["ixic_ret_5d"] = ixic_r5
    df["sox_bias_20"] = sox_b20

    # 雙週期目標：T+5 與 T+20
    for h in (5, 20):
        df[f"fwd_pts_{h}d"] = df["close"].shift(-h) - df["close"]
        df[f"fwd_ret_{h}d"] = (df["close"].shift(-h) / df["close"] - 1.0) * 100.0
        df[f"target_{h}d"] = (df[f"fwd_pts_{h}d"] > 0).astype(float)
        df.loc[df[f"fwd_pts_{h}d"].isna(), f"target_{h}d"] = np.nan

    return df


def make_lgb():
    return lgb.LGBMClassifier(
        objective="binary",
        metric="auc",
        learning_rate=0.025,
        num_leaves=4,
        max_depth=2,
        min_child_samples=60,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=3.0,
        reg_lambda=5.0,
        n_estimators=120,
        random_state=42,
        verbose=-1,
    )


def make_logreg():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.2, max_iter=1000, random_state=42)),
    ])


def evaluate_horizon(hist_df, latest_row, horizon):
    tgt_col = f"target_{horizon}d"
    ret_col = f"fwd_ret_{horizon}d"
    pts_col = f"fwd_pts_{horizon}d"

    labeled = hist_df.dropna(subset=[tgt_col]).copy().reset_index(drop=True)
    oos_rows = []
    fi_accum = np.zeros(len(CORE_FEATURES))
    n_folds = 0

    for start_idx in range(INITIAL_TRAIN_DAYS, len(labeled), RETRAIN_STEP_DAYS):
        train_end = start_idx - horizon
        if train_end < 200:
            continue
        end_idx = min(start_idx + RETRAIN_STEP_DAYS, len(labeled))
        tr = labeled.iloc[:train_end]
        te = labeled.iloc[start_idx:end_idx].copy()

        m_lgb = make_lgb()
        m_lgb.fit(tr[CORE_FEATURES], tr[tgt_col].astype(int))
        te["prob_lgb"] = m_lgb.predict_proba(te[CORE_FEATURES])[:, 1]

        m_lr = make_logreg()
        m_lr.fit(tr[CORE_FEATURES], tr[tgt_col].astype(int))
        te["prob_lr"] = m_lr.predict_proba(te[CORE_FEATURES])[:, 1]

        oos_rows.append(te[["date", "close", pts_col, ret_col, tgt_col, "prob_lgb", "prob_lr"]])
        fi_accum += m_lgb.booster_.feature_importance(importance_type="gain")
        n_folds += 1

    oos = pd.concat(oos_rows, ignore_index=True)
    y_true = oos[tgt_col].astype(int)

    res = {
        "horizon": horizon,
        "oos_range": f"{oos['date'].iloc[0]} ~ {oos['date'].iloc[-1]}",
        "oos_days": int(len(oos)),
        "folds": n_folds,
        "base_up_rate_pct": round(float(y_true.mean() * 100.0), 1),
        "models": {}
    }

    for key, col in [("lgb", "prob_lgb"), ("lr", "prob_lr")]:
        auc = float(roc_auc_score(y_true, oos[col]))
        acc = float(accuracy_score(y_true, (oos[col] >= 0.5).astype(int)) * 100.0)
        # 四分位分層檢驗（Q1 最看空 vs Q4 最看多）
        try:
            oos["q"] = pd.qcut(oos[col].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
            q_stats = {}
            for q_lbl in ["Q1", "Q2", "Q3", "Q4"]:
                sub = oos[oos["q"] == q_lbl]
                q_stats[q_lbl] = {
                    "n": int(len(sub)),
                    "wr_pct": round(float((sub[ret_col] > 0).mean() * 100.0), 1),
                    "avg_ret_pct": round(float(sub[ret_col].mean()), 2),
                }
            spread = round(q_stats["Q4"]["avg_ret_pct"] - q_stats["Q1"]["avg_ret_pct"], 2)
        except Exception:
            q_stats = {}
            spread = 0.0

        res["models"][key] = {
            "auc": round(auc, 3),
            "acc_pct": round(acc, 1),
            "q_stats": q_stats,
            "q4_minus_q1_pct": spread,
        }

    # 用全部已標註樣本訓練最新模型並預測未來 H 日機率
    final_lgb = make_lgb()
    final_lgb.fit(labeled[CORE_FEATURES], labeled[tgt_col].astype(int))
    final_lr = make_logreg()
    final_lr.fit(labeled[CORE_FEATURES], labeled[tgt_col].astype(int))

    prob_lgb_now = float(final_lgb.predict_proba(latest_row[CORE_FEATURES])[0, 1])
    prob_lr_now = float(final_lr.predict_proba(latest_row[CORE_FEATURES])[0, 1])

    fi_mean = fi_accum / max(1, n_folds)
    top_feats = pd.DataFrame({"feature": CORE_FEATURES, "gain": fi_mean}).sort_values("gain", ascending=False).head(5)

    res["top_features"] = [{"feature": r["feature"], "gain": round(float(r["gain"]), 1)} for _, r in top_feats.iterrows()]
    res["latest"] = {
        "prob_lgb": round(prob_lgb_now, 4),
        "prob_lr": round(prob_lr_now, 4),
    }

    os.makedirs(OUT_OOS_DIR, exist_ok=True)
    oos.to_csv(os.path.join(OUT_OOS_DIR, f"tx_ml_v2_oos_{horizon}d.csv"), index=False, encoding="utf-8-sig")
    return res


def run_tx_ml_v2():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"🤖 啟動【台指期 TX・ML v2.0（T+5/T+20｜10大特徵｜LGB vs 線性基準）】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    df = build_dataset()
    hist = df.iloc[60:].copy().reset_index(drop=True)
    latest_row = hist.iloc[-1:]
    latest_date = str(latest_row["date"].iloc[0])

    r5 = evaluate_horizon(hist, latest_row, 5)
    r20 = evaluate_horizon(hist, latest_row, 20)

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "model": "TX_ML_v2.0_DualHorizon",
        "features": CORE_FEATURES,
        "latest_date": latest_date,
        "results": {"T+5": r5, "T+20": r20},
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    def fmt_block(r):
        lgb_m = r["models"]["lgb"]
        lr_m = r["models"]["lr"]
        lines = [
            f"<b>⏳ {r['horizon']} 日波段盲測</b>（{r['oos_range']}｜{r['oos_days']} 日｜基準漲率 {r['base_up_rate_pct']}%）",
            f"• LightGBM：AUC <b>{lgb_m['auc']:.3f}</b>｜準確率 {lgb_m['acc_pct']}%｜Q4-Q1 差 <b>{lgb_m['q4_minus_q1_pct']:+.2f}%</b>",
            f"• 線性基準：AUC <b>{lr_m['auc']:.3f}</b>｜準確率 {lr_m['acc_pct']}%｜Q4-Q1 差 <b>{lr_m['q4_minus_q1_pct']:+.2f}%</b>",
        ]
        if lgb_m["q_stats"]:
            qs = lgb_m["q_stats"]
            lines.append(
                f"  LGB 分層：Q1 {qs['Q1']['avg_ret_pct']:+.2f}% / Q2 {qs['Q2']['avg_ret_pct']:+.2f}% / Q3 {qs['Q3']['avg_ret_pct']:+.2f}% / Q4 {qs['Q4']['avg_ret_pct']:+.2f}%"
            )
        lines.append(
            f"  Top特徵：{', '.join(x['feature'] for x in r['top_features'][:3])}"
        )
        lines.append(
            f"  最新預測：LGB <b>{r['latest']['prob_lgb']*100:.1f}%</b>｜線性 <b>{r['latest']['prob_lr']*100:.1f}%</b>"
        )
        return lines

    report = [
        f"🤖 <b>【台指期 TX・ML v2.0 雙週期盲測報告】</b>（{latest_date}）",
        f"🧬 特徵數：{len(CORE_FEATURES)} 項核心指標｜已套用 Embargo 防洩漏隔離",
        "━━━━━━━━━━━━━━━━━━",
        *fmt_block(r5),
        "━━━━━━━━━━━━━━━━━━",
        *fmt_block(r20),
    ]
    msg = "\n".join(report)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    run_tx_ml_v2()
