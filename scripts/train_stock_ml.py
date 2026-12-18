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

CACHE_PATH = "data/stock_5y_cache.parquet"
OUT_JSON_PATH = "public/stock_ml_latest.json"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

STOCK_COST_LONG = 0.50     # 個股波段來回成本保守估 0.50%（手續費+證交稅）
S1_COST_PCT = 0.25         # S1 隔日當沖放空來回成本 0.25%
S1_STOP_LOSS_PCT = -4.0    # S1 固定停損 -4.0%
RETRAIN_STEP_DAYS = 60     # 每 60 個交易日滾動重訓一次


def sfloat(v, default=0.0):
    try:
        val = float(v)
        return default if np.isnan(val) else val
    except Exception:
        return default


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=20)
    except Exception as e:
        print(f"⚠️ Telegram 發送異常: {e}")


def calc_pf(rets):
    gains = rets[rets > 0].sum()
    losses = abs(rets[rets < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return round(float(gains / losses), 2)


def load_and_prepare():
    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"找不到 {CACHE_PATH}")

    df = pd.read_parquet(CACHE_PATH)
    if df.empty:
        raise ValueError(f"{CACHE_PATH} 是空的")

    print(f"🔎 讀取 {CACHE_PATH}：{df.shape}｜欄位：{list(df.columns)}")
    id_col = "code" if "code" in df.columns else ("stock_id" if "stock_id" in df.columns else None)
    if not id_col or "date" not in df.columns:
        raise ValueError(f"缺少必要欄位，實際欄位：{list(df.columns)}")

    df["code"] = df[id_col].astype(str)
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    for col in ["open", "max", "min", "close"]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)
    df = df[df["close"] > 0].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)

    # 成交量（張）
    if "vol_lots" in df.columns:
        df["vol_lots"] = df["vol_lots"].apply(sfloat)
    elif "Trading_Volume" in df.columns:
        df["vol_lots"] = df["Trading_Volume"].apply(sfloat) / 1000.0
    else:
        df["vol_lots"] = 0.0

    g = df.groupby("code", group_keys=False)
    df["prev_close"] = g["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["ret_3d"] = (df["close"] / g["close"].shift(3) - 1.0) * 100.0
    df["ret_5d"] = (df["close"] / g["close"].shift(5) - 1.0) * 100.0
    df["ret_20d"] = (df["close"] / g["close"].shift(20) - 1.0) * 100.0

    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"].replace(0, np.nan) * 100.0
    df["atr10_pct"] = g["range_pct"].transform(lambda s: s.rolling(10).mean())
    ma20 = g["close"].transform(lambda s: s.rolling(20).mean())
    ma60 = g["close"].transform(lambda s: s.rolling(60).mean())
    df["bias_ma20"] = (df["close"] - ma20) / ma20.replace(0, np.nan) * 100.0
    df["bias_ma60"] = (df["close"] - ma60) / ma60.replace(0, np.nan) * 100.0

    vol_ma5 = g["vol_lots"].transform(lambda s: s.rolling(5).mean())
    vol_ma20 = g["vol_lots"].transform(lambda s: s.rolling(20).mean())
    prev_vol = g["vol_lots"].shift(1).replace(0, np.nan)
    df["vr1"] = df["vol_lots"] / prev_vol
    df["vr5"] = df["vol_lots"] / vol_ma5.replace(0, np.nan)
    df["vol_contraction_3d"] = g["vol_lots"].transform(lambda s: s.rolling(3).mean()) / vol_ma20.replace(0, np.nan)

    day_rng = (df["max"] - df["min"]).replace(0, np.nan)
    df["upper_shadow_pct"] = (df["max"] - df[["open", "close"]].max(axis=1)) / df["prev_close"].replace(0, np.nan) * 100.0
    df["upper_shadow_ratio"] = (df["max"] - df[["open", "close"]].max(axis=1)) / day_rng
    df["close_pos"] = (df["close"] - df["min"]) / day_rng

    # 法人籌碼特徵（若 cache 內有就加入）
    extra_feats = []
    for col in ["foreign_3d_lots", "trust_3d_lots", "foreign_lots", "trust_lots"]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)
            norm_col = f"{col}_ratio"
            df[norm_col] = df[col] / vol_ma20.replace(0, np.nan)
            extra_feats.append(norm_col)

    # 橫截面相對強度（當日個股表現 vs 當日全市場中位數）
    df["cs_ret_5d_rank"] = df.groupby("date")["ret_5d"].rank(pct=True)
    df["cs_bias20_rank"] = df.groupby("date")["bias_ma20"].rank(pct=True)

    # 波段目標：未來 5 日、20 日收盤報酬（%）
    for h in (5, 20):
        df[f"fwd_ret_{h}d"] = (g["close"].shift(-h) / df["close"] - 1.0) * 100.0
        med = df.groupby("date")[f"fwd_ret_{h}d"].transform("median")
        df[f"target_win_{h}d"] = (df[f"fwd_ret_{h}d"] > med).astype(float)
        df.loc[df[f"fwd_ret_{h}d"].isna(), f"target_win_{h}d"] = np.nan

    # 黑K 隔日放空訊號與損益標籤（相容 cache 欄位）
    if "isBlackKPrime" in df.columns:
        df["sig_s1"] = df["isBlackKPrime"].fillna(False).astype(bool)
    else:
        body_red = df["close"] < df["open"]
        prev_gain = g["ret_1d"].shift(1).fillna(0.0)
        df["sig_s1"] = body_red & (df["upper_shadow_pct"] >= 2.0) & (prev_gain >= 2.0) & (df["vr1"] <= 0.90)

    df["next_date"] = g["date"].shift(-1)
    df["next_open"] = g["open"].shift(-1)
    df["next_high"] = g["max"].shift(-1)
    df["next_close"] = g["close"].shift(-1)
    df["next_vr1"] = g["vr1"].shift(-1)

    base_feats = [
        "ret_1d", "ret_3d", "ret_5d", "ret_20d",
        "bias_ma20", "bias_ma60", "atr10_pct",
        "vr1", "vr5", "vol_contraction_3d",
        "upper_shadow_ratio", "close_pos",
        "cs_ret_5d_rank", "cs_bias20_rank",
    ]
    feature_cols = base_feats + extra_feats
    return df, feature_cols


def run_wave_ranking(df, feature_cols, horizon):
    """任務 1：橫截面波段多頭選股排序（Walk-Forward 按日期滾動盲測）"""
    tgt_col = f"target_win_{horizon}d"
    ret_col = f"fwd_ret_{horizon}d"

    sub = df.dropna(subset=feature_cols + [tgt_col, ret_col]).copy()
    dates = sorted(sub["date"].unique())
    init_n = max(250, int(len(dates) * 0.5))

    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 80,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "n_estimators": 180,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    oos_list = []
    fi_accum = np.zeros(len(feature_cols))
    n_folds = 0

    for i in range(init_n, len(dates), RETRAIN_STEP_DAYS):
        tr_end = i - horizon  # embargo gap
        if tr_end < 120:
            continue
        tr_dates = set(dates[:tr_end])
        te_dates = set(dates[i : min(i + RETRAIN_STEP_DAYS, len(dates))])

        tr = sub[sub["date"].isin(tr_dates)]
        te = sub[sub["date"].isin(te_dates)].copy()
        if tr.empty or te.empty:
            continue

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(tr[feature_cols], tr[tgt_col].astype(int))
        te["prob"] = model.predict_proba(te[feature_cols])[:, 1]
        oos_list.append(te[["date", "code", ret_col, tgt_col, "prob"]])
        fi_accum += model.booster_.feature_importance(importance_type="gain")
        n_folds += 1

    oos = pd.concat(oos_list, ignore_index=True)
    auc = float(roc_auc_score(oos[tgt_col].astype(int), oos["prob"]))

    # 每天按機率分 4 組，計算 Q1 ~ Q4 平均報酬（扣 0.50% 來回成本）
    oos["q"] = oos.groupby("date")["prob"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"]) if len(s) >= 8 else "Q2"
    )
    q_stats = {}
    for q_lbl in ["Q1", "Q2", "Q3", "Q4"]:
        qs = oos[oos["q"] == q_lbl][ret_col]
        q_stats[q_lbl] = round(float(qs.mean()), 2) if not qs.empty else 0.0
    spread = round(q_stats["Q4"] - q_stats["Q1"], 2)

    # Top 5 每日選股扣成本表現 vs 全樣本平均
    top5 = oos.sort_values(["date", "prob"], ascending=[True, False]).groupby("date").head(5)
    top5_net = top5[ret_col] - STOCK_COST_LONG
    univ_avg = oos[ret_col].mean()

    # 最新交易日 Top 5 推薦清單
    latest_date = df["date"].max()
    latest_rows = df[df["date"] == latest_date].dropna(subset=feature_cols).copy()
    top5_now = []
    if not latest_rows.empty:
        final_model = lgb.LGBMClassifier(**lgb_params)
        final_model.fit(sub[feature_cols], sub[tgt_col].astype(int))
        latest_rows["prob"] = final_model.predict_proba(latest_rows[feature_cols])[:, 1]
        for _, r in latest_rows.sort_values("prob", ascending=False).head(5).iterrows():
            top5_now.append({"code": r["code"], "prob": round(float(r["prob"]), 3)})

    fi_mean = fi_accum / max(1, n_folds)
    top_feats = pd.DataFrame({"feature": feature_cols, "gain": fi_mean}).sort_values("gain", ascending=False).head(5)

    return {
        "horizon": horizon,
        "oos_range": f"{oos['date'].min()} ~ {oos['date'].max()}",
        "oos_samples": int(len(oos)),
        "auc": round(auc, 3),
        "q_avg_ret": q_stats,
        "q4_minus_q1": spread,
        "univ_avg_ret": round(float(univ_avg), 2),
        "top5_wr_pct": round(float((top5_net > 0).mean() * 100.0), 1),
        "top5_avg_net_ret": round(float(top5_net.mean()), 2),
        "top_features": [r["feature"] for _, r in top_feats.iterrows()],
        "latest_date": latest_date,
        "latest_top5": top5_now,
    }


def run_black_k_ml(df, feature_cols):
    """任務 2：黑 K 隔日放空（S1）AI 品質過濾（只用 T 日已知特徵，對照 LGB vs 線性基準）"""
    sig = df[df["sig_s1"] & df["next_open"].notna() & (df["next_open"] > 0)].copy()
    sig["gap_pct"] = (sig["next_open"] - sig["close"]) / sig["close"] * 100.0
    trades = sig[(sig["gap_pct"] >= 0.5) & (sig["gap_pct"] <= 5.5) & (sig["next_vr1"] <= 0.85)].copy()
    trades = trades.dropna(subset=feature_cols).sort_values("date").reset_index(drop=True)

    worst_short = (trades["next_open"] - trades["next_high"]) / trades["next_open"] * 100.0
    close_short = (trades["next_open"] - trades["next_close"]) / trades["next_open"] * 100.0
    trades["hit_sl"] = worst_short <= S1_STOP_LOSS_PCT
    trades["raw_ret"] = np.where(trades["hit_sl"], S1_STOP_LOSS_PCT, close_short)
    trades["net_ret"] = trades["raw_ret"] - S1_COST_PCT
    trades["win"] = (trades["net_ret"] > 0).astype(int)

    n = len(trades)
    if n < 60:
        return {"error": f"有效黑K樣本僅 {n} 筆，不足以進行 Walk-Forward 盲測"}

    init_n = max(40, int(n * 0.45))
    step = max(15, int(n * 0.12))

    oos_list = []
    for i in range(init_n, n, step):
        tr = trades.iloc[:i]
        te = trades.iloc[i : min(i + step, n)].copy()
        if tr["win"].nunique() < 2 or te.empty:
            continue

        m_lgb = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.03,
            num_leaves=4,
            max_depth=2,
            min_child_samples=10,
            reg_alpha=2.0,
            reg_lambda=5.0,
            n_estimators=80,
            random_state=42,
            verbose=-1,
        )
        m_lgb.fit(tr[feature_cols], tr["win"])
        te["prob_lgb"] = m_lgb.predict_proba(te[feature_cols])[:, 1]

        m_lr = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.2, max_iter=1000, random_state=42)),
        ])
        m_lr.fit(tr[feature_cols], tr["win"])
        te["prob_lr"] = m_lr.predict_proba(te[feature_cols])[:, 1]

        oos_list.append(te[["date", "code", "net_ret", "win", "prob_lgb", "prob_lr"]])

    oos = pd.concat(oos_list, ignore_index=True)
    base_wr = float((oos["net_ret"] > 0).mean() * 100.0)
    base_pf = calc_pf(oos["net_ret"])
    base_avg = float(oos["net_ret"].mean())

    def eval_filter(col):
        auc = float(roc_auc_score(oos["win"], oos[col]))
        sub = oos[oos[col] >= 0.50]
        return {
            "auc": round(auc, 3),
            "kept_cnt": int(len(sub)),
            "wr_pct": round(float((sub["net_ret"] > 0).mean() * 100.0), 1) if not sub.empty else 0.0,
            "pf": calc_pf(sub["net_ret"]) if not sub.empty else 0.0,
            "avg_ret": round(float(sub["net_ret"].mean()), 2) if not sub.empty else 0.0,
        }

    return {
        "oos_range": f"{oos['date'].min()} ~ {oos['date'].max()}",
        "oos_trades": int(len(oos)),
        "baseline": {
            "wr_pct": round(base_wr, 1),
            "pf": base_pf,
            "avg_ret": round(base_avg, 2),
        },
        "lgb": eval_filter("prob_lgb"),
        "lr": eval_filter("prob_lr"),
    }


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"🚀 啟動【個股 ML 雙軌盲測：波段排序 + 黑K過濾】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    df, feature_cols = load_and_prepare()
    w5 = run_wave_ranking(df, feature_cols, 5)
    w20 = run_wave_ranking(df, feature_cols, 20)
    bk = run_black_k_ml(df, feature_cols)

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "features": feature_cols,
        "wave_5d": w5,
        "wave_20d": w20,
        "black_k": bk,
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    def fmt_wave(w):
        qs = w["q_avg_ret"]
        t5 = ", ".join(f"{x['code']}({x['prob']*100:.0f}%)" for x in w["latest_top5"])
        return [
            f"<b>📈 T+{w['horizon']} 波段多頭排序</b>（{w['oos_range']}｜{w['oos_samples']:,} 筆）",
            f"• AUC：<b>{w['auc']:.3f}</b>｜Q4-Q1 報酬差：<b>{w['q4_minus_q1']:+.2f}%</b>（全市場均 {w['univ_avg_ret']:+.2f}%）",
            f"• 分層：Q1 {qs['Q1']:+.2f}% / Q2 {qs['Q2']:+.2f}% / Q3 {qs['Q3']:+.2f}% / Q4 {qs['Q4']:+.2f}%",
            f"• 每日Top5扣成本(0.5%)：勝率 <b>{w['top5_wr_pct']}%</b>｜均報酬 <b>{w['top5_avg_net_ret']:+.2f}%</b>",
            f"• Top特徵：{', '.join(w['top_features'][:4])}",
            f"• 最新 Top5：{t5}",
        ]

    lines = [
        f"🧠 <b>【個股 LightGBM 雙軌盲測報告】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"🧬 特徵數：{len(feature_cols)} 項（已含橫截面排名）",
        "━━━━━━━━━━━━━━━━━━",
        *fmt_wave(w5),
        "━━━━━━━━━━━━━━━━━━",
        *fmt_wave(w20),
        "━━━━━━━━━━━━━━━━━━",
    ]

    if "error" in bk:
        lines.append(f"<b>🖤 黑K隔日放空（S1）AI 過濾：</b>{bk['error']}")
    else:
        b, gl, lr = bk["baseline"], bk["lgb"], bk["lr"]
        lines.extend([
            f"<b>🖤 黑K隔日放空（S1）AI 過濾</b>（{bk['oos_range']}｜盲測 {bk['oos_trades']} 筆）",
            f"• 基準(全做)：勝率 {b['wr_pct']}%｜PF <b>{b['pf']}</b>｜均 {b['avg_ret']:+.2f}%",
            f"• LGB(≥0.50)：AUC <b>{gl['auc']:.3f}</b>｜留 {gl['kept_cnt']} 筆｜勝率 {gl['wr_pct']}%｜PF <b>{gl['pf']}</b>｜均 {gl['avg_ret']:+.2f}%",
            f"• 線性(≥0.50)：AUC <b>{lr['auc']:.3f}</b>｜留 {lr['kept_cnt']} 筆｜勝率 {lr['wr_pct']}%｜PF <b>{lr['pf']}</b>｜均 {lr['avg_ret']:+.2f}%",
        ])

    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
