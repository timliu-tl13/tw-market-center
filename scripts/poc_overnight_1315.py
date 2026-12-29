import os, glob, json, html, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import requests
import lightgbm as lgb

warnings.filterwarnings("ignore")

STOCK_5M_MONTHLY = "data/stock_5m/monthly/*.parquet"
STOCK_5M_DAILY = "data/stock_5m/daily/*.parquet"
TX_1M_PATH = "data/tx_1m_5y.parquet"
OUT_JSON = "data/poc_overnight_1315.json"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

STOCK_COST_PCT = 0.48   # 隔日沖滿稅 0.30% + 折讓手續費 ~0.08% + 試撮滑價 ~0.10%
HEDGE_COST_PCT = 0.52   # 含尾盤空微台/隔早平微台雙邊滑價與手續費 (~0.04%)


def send_tg(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    chunks, cur, cur_len = [], [], 0
    for line in text.splitlines():
        if cur_len + len(line) + 1 > 3700 and cur:
            chunks.append("\n".join(cur)); cur, cur_len = [], 0
        cur.append(line); cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    for part in chunks:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
                json={"chat_id": TG_CHAT_ID, "text": part, "parse_mode": "HTML"}, timeout=15,
            )
            if r.status_code != 200:
                print(f"[WARN] TG HTTP {r.status_code}: {r.text}")
        except Exception as e:
            print(f"[WARN] TG 發送失敗: {e}")


def load_tmf_overnight():
    """計算台指期 13:25 收盤 ➔ 次交易日 09:00 開盤隔夜漲跌幅 (%)，供路徑 B 鎖 Beta 對照"""
    if not os.path.exists(TX_1M_PATH):
        return {}
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx[tx["date"] >= "2026-08-25"].sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    for c in ("open", "close"):
        tx[c] = pd.to_numeric(tx[c], errors="coerce")

    day_tx = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)]
    c1325 = day_tx[day_tx["hhmm"] <= 1325].groupby("date")["close"].last()
    o0900 = day_tx[day_tx["hhmm"] >= 900].groupby("date")["open"].first()
    dates = sorted(set(c1325.index) & set(o0900.index))
    out = {}
    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        p0, p1 = float(c1325.loc[d0]), float(o0900.loc[d1])
        if p0 > 0 and p1 > 0:
            out[d0] = (p1 - p0) / p0 * 100.0
    return out


def build_daily_panel():
    files = sorted(glob.glob(STOCK_5M_MONTHLY)) + sorted(glob.glob(STOCK_5M_DAILY))
    if not files:
        raise FileNotFoundError("找不到 data/stock_5m 歷史檔")

    daily_chunks = []
    for f in files:
        df = pd.read_parquet(f, columns=["code", "date", "time", "open", "high", "low", "close", "volume"])
        df["code"] = df["code"].astype(str).str.strip()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["t5"] = df["time"].astype(str).str.slice(0, 5)
        hm = df["t5"].str.split(":", expand=True)
        df["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        df = df[(df["close"] > 0) & (df["hhmm"] >= 900) & (df["hhmm"] <= 1335)].sort_values(["code", "date", "hhmm"])

        # 1. 全日開收 (供隔早 09:00 賣出與 13:30 最後一盤買進模擬)
        full = df.groupby(["code", "date"], sort=False).agg(
            open_0900=("open", "first"),
            close_1330=("close", "last"),
            vol_full=("volume", "sum"),
        )

        # 2. 嚴格截止於 13:15 的盤中特徵 (零未來函數)
        df15 = df[df["hhmm"] <= 1315].copy()
        df15["tp_vol"] = ((df15["high"] + df15["low"] + df15["close"]) / 3.0) * df15["volume"]
        df15["val"] = df15["close"] * df15["volume"]
        p15 = df15.groupby(["code", "date"], sort=False).agg(
            high_1315=("high", "max"),
            low_1315=("low", "min"),
            close_1315=("close", "last"),
            vol_1315=("volume", "sum"),
            tp_vol_1315=("tp_vol", "sum"),
            val_1315=("val", "sum"),
        )
        p1245 = df15[df15["hhmm"] <= 1245].groupby(["code", "date"], sort=False)["close"].last().rename("close_1245")
        v_late = df15[df15["hhmm"] >= 1230].groupby(["code", "date"], sort=False)["volume"].sum().rename("vol_late")

        merged = full.join(p15, how="inner").join(p1245, how="left").join(v_late, how="left").reset_index()
        daily_chunks.append(merged)

    panel = pd.concat(daily_chunks, ignore_index=True)
    panel = panel.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
    return panel


def engineer_features_and_labels(panel: pd.DataFrame):
    panel = panel.sort_values(["code", "date"]).reset_index(drop=True)
    g = panel.groupby("code", sort=False)

    panel["prev_close"] = g["close_1330"].shift(1)
    panel["prev_close_5"] = g["close_1330"].shift(5)
    panel["ma5_prev"] = g["close_1330"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    panel["vol15_ma5_prev"] = g["vol_1315"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    panel["next_open"] = g["open_0900"].shift(-1)
    panel["next_date"] = g["date"].shift(-1)

    # 確保 next_open 確實是下一個全市場交易日 (避免停牌跳多天)
    all_dates = sorted(panel["date"].unique())
    next_d_map = {all_dates[i]: all_dates[i + 1] for i in range(len(all_dates) - 1)}
    panel["exp_next_date"] = panel["date"].map(next_d_map)
    panel = panel[panel["next_date"] == panel["exp_next_date"]].copy()

    # 嚴格 13:15 可得特徵
    panel["vwap_1315"] = np.where(panel["vol_1315"] > 0, panel["tp_vol_1315"] / panel["vol_1315"], panel["close_1315"])
    panel["ret_1315"] = (panel["close_1315"] - panel["prev_close"]) / panel["prev_close"] * 100.0
    panel["gap_open"] = (panel["open_0900"] - panel["prev_close"]) / panel["prev_close"] * 100.0
    panel["intraday_ret"] = (panel["close_1315"] - panel["open_0900"]) / panel["open_0900"] * 100.0
    rng = (panel["high_1315"] - panel["low_1315"]).replace(0, np.nan)
    panel["close_pos_1315"] = ((panel["close_1315"] - panel["low_1315"]) / rng).fillna(0.5)
    panel["vwap_dist_1315"] = (panel["close_1315"] - panel["vwap_1315"]) / panel["vwap_1315"] * 100.0
    panel["late_mom_30m"] = ((panel["close_1315"] - panel["close_1245"]) / panel["close_1245"] * 100.0).fillna(0.0)
    panel["late_vol_share"] = (panel["vol_late"].fillna(0.0) / panel["vol_1315"].replace(0, np.nan)).fillna(0.0)
    panel["vol_ratio_5d"] = (panel["vol_1315"] / panel["vol15_ma5_prev"].replace(0, np.nan)).clip(0, 20).fillna(1.0)
    panel["prev_1d_ret"] = (panel["prev_close"] / g["close_1330"].shift(2) - 1.0) * 100.0
    panel["prev_5d_ret"] = (panel["prev_close"] / panel["prev_close_5"] - 1.0) * 100.0
    panel["bias_ma5"] = (panel["close_1315"] - panel["ma5_prev"]) / panel["ma5_prev"] * 100.0
    # 成交額換算 (自動判斷股數或張數)
    scale = 1e8 if panel["val_1315"].median() > 1e7 else 1e5
    panel["turn_1315_yi"] = panel["val_1315"] / scale
    panel["log_turn_1315"] = np.log1p(panel["turn_1315_yi"].clip(lower=0))

    # 原始隔夜報酬 (%)：13:30 最後一盤買進 ➔ 次日 09:00 開盤賣出
    panel["raw_on"] = (panel["next_open"] - panel["close_1330"]) / panel["close_1330"] * 100.0
    panel["ret_1330"] = (panel["close_1330"] - panel["prev_close"]) / panel["prev_close"] * 100.0

    # 0050 隔夜跳空作為大盤基準
    etf50 = panel[panel["code"] == "0050"].set_index("date")["raw_on"].to_dict()
    panel["bench_0050"] = panel["date"].map(etf50)

    # 過濾可實盤買進的普通股母體：4碼個股、非 ETF、13:15成交額>=0.5億、排除 13:15 已逼近漲停鎖死 (>=9.2%)、股價>=10元
    is_stock = panel["code"].str.match(r"^[1-9]\d{3}$")
    elig = panel[
        is_stock
        & (panel["prev_close"] >= 10.0)
        & (panel["turn_1315_yi"] >= 0.5)
        & (panel["ret_1315"] < 9.2)
        & (panel["ret_1330"] < 9.5)
        & panel["raw_on"].between(-11.0, 11.0)
        & panel["bench_0050"].notna()
    ].copy()

    # 橫截面中位數與相對特徵 (同日 13:15 可知，零未來函數)
    elig["rel_ret_1315"] = elig["ret_1315"] - elig.groupby("date")["ret_1315"].transform("median")
    elig["rel_vwap_dist"] = elig["vwap_dist_1315"] - elig.groupby("date")["vwap_dist_1315"].transform("median")
    elig["rel_late_mom"] = elig["late_mom_30m"] - elig.groupby("date")["late_mom_30m"].transform("median")

    # 隔夜超額報酬標籤
    elig["bench_med"] = elig.groupby("date")["raw_on"].transform("median")
    elig["alpha_0050"] = elig["raw_on"] - elig["bench_0050"]
    elig["alpha_med"] = elig["raw_on"] - elig["bench_med"]
    return elig


FEATS = [
    "ret_1315", "gap_open", "intraday_ret", "close_pos_1315", "vwap_dist_1315",
    "late_mom_30m", "late_vol_share", "vol_ratio_5d", "prev_1d_ret", "prev_5d_ret",
    "bias_ma5", "log_turn_1315", "rel_ret_1315", "rel_vwap_dist", "rel_late_mom",
]


def run_wf(elig: pd.DataFrame, target_col: str, tmf_map: dict, min_train_days: int = 30):
    dates = sorted(elig["date"].unique())
    preds = []
    model = None

    for idx in range(min_train_days, len(dates)):
        d_cur = dates[idx]
        # 嚴格 1 日隔離帶：訓練集只用到 dates[idx - 2]，因為 dates[idx - 1] 的標籤需要 d_cur 早盤才知道
        if model is None or (idx - min_train_days) % 5 == 0:
            tr_dates = set(dates[:idx - 1])
            tr = elig[elig["date"].isin(tr_dates)]
            model = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.04, num_leaves=15,
                min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=-1, n_jobs=2,
            )
            model.fit(tr[FEATS], tr[target_col].clip(-5.0, 5.0))

        te = elig[elig["date"] == d_cur].copy()
        te["pred"] = model.predict(te[FEATS])
        # 簡單無機器學習基準分數 (強勢收高 + 站上VWAP + 尾盤動能)
        te["rule_score"] = (
            te["close_pos_1315"].rank(pct=True)
            + te["vwap_dist_1315"].rank(pct=True)
            + te["late_mom_30m"].rank(pct=True)
            + te["vol_ratio_5d"].rank(pct=True) * 0.5
        )
        preds.append(te[["date", "code", "raw_on", "bench_0050", "bench_med", "alpha_0050", "alpha_med", "pred", "rule_score"]])

    res = pd.concat(preds, ignore_index=True)
    res["tmf_on"] = res["date"].map(tmf_map)
    return res


def summarize_picks(res: pd.DataFrame, score_col: str, top_k: int):
    picks = res.sort_values(["date", score_col], ascending=[True, False]).groupby("date", sort=True).head(top_k)
    daily = picks.groupby("date").agg(
        raw_on=("raw_on", "mean"),
        alpha_0050=("alpha_0050", "mean"),
        alpha_med=("alpha_med", "mean"),
        tmf_on=("tmf_on", "mean"),
    ).reset_index()

    # 路徑 A: 純現股扣 0.48%
    net_a = daily["raw_on"] - STOCK_COST_PCT
    # 路徑 B: 現股 - 微台扣 0.52%
    d_b = daily.dropna(subset=["tmf_on"])
    net_b = (d_b["raw_on"] - d_b["tmf_on"]) - HEDGE_COST_PCT

    def _stat(s):
        if len(s) == 0:
            return 0.0, 0.0, 0.0, 0.0
        gp, gl = float(s[s > 0].sum()), float(-s[s < 0].sum())
        pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
        wr = float((s > 0).mean() * 100.0)
        return round(float(s.mean()), 3), round(float(s.sum()), 2), round(pf, 2), round(wr, 1)

    ic = res.groupby("date").apply(lambda x: x[score_col].corr(x["alpha_0050"], method="spearman")).mean()
    return {
        "days": len(daily),
        "ic": round(float(ic), 4),
        "gross_alpha_0050": _stat(daily["alpha_0050"]),
        "gross_alpha_med": _stat(daily["alpha_med"]),
        "path_a": _stat(net_a),
        "path_b": _stat(net_b),
    }


def main():
    panel = build_daily_panel()
    elig = engineer_features_and_labels(panel)
    tmf_map = load_tmf_overnight()

    dates = sorted(elig["date"].unique())
    lines = [
        "🧪 <b>個股 13:15 尾盤隔日沖・超額報酬 PoC 驗證</b>",
        f"樣本：{dates[0]} ~ {dates[-1]} ({len(dates)}交易日｜{len(elig):,}筆可交易個股日)",
        f"規則：13:15截斷特徵 ➔ 13:30最後一盤買 ➔ 隔早09:00賣｜1日隔離帶 Walk-Forward",
        f"成本：路徑A純現股 {STOCK_COST_PCT:.2f}%｜路徑B現股空微台鎖Beta {HEDGE_COST_PCT:.2f}%",
        "━━━━━━━━━━━━━━",
    ]

    for lbl_name, target_col in (("模型① 預測扣0050超額報酬", "alpha_0050"), ("模型② 預測扣市場中位數超額", "alpha_med")):
        res = run_wf(elig, target_col, tmf_map, min_train_days=30)
        lines.append(f"<b>{html.escape(lbl_name)}</b> (OOS {res['date'].nunique()}日)")
        for k in (3, 5):
            st = summarize_picks(res, "pred", k)
            ga0 = st["gross_alpha_0050"]
            pa = st["path_a"]
            pb = st["path_b"]
            lines.append(
                f"• <b>Top-{k}</b> (RankIC {st['ic']:+.4f})\n"
                f"  扣0050毛Alpha: 日均 <b>{ga0[0]:+.3f}%</b>｜勝率 {ga0[3]}%｜累計 {ga0[1]:+.2f}%\n"
                f"  路徑A純現股(扣0.48%): 日均 {pa[0]:+.3f}%｜累計 <b>{pa[1]:+.2f}%</b>｜PF {pa[2]}｜勝率 {pa[3]}%\n"
                f"  路徑B鎖Beta(扣0.52%): 日均 {pb[0]:+.3f}%｜累計 <b>{pb[1]:+.2f}%</b>｜PF {pb[2]}｜勝率 {pb[3]}%"
            )
        if target_col == "alpha_0050":
            st_r = summarize_picks(res, "rule_score", 5)
            ga0, pa, pb = st_r["gross_alpha_0050"], st_r["path_a"], st_r["path_b"]
            lines.append(
                f"• <b>對照組：無ML單純強勢規則 Top-5</b> (RankIC {st_r['ic']:+.4f})\n"
                f"  扣0050毛Alpha: 日均 {ga0[0]:+.3f}%｜勝率 {ga0[3]}%\n"
                f"  路徑A淨累計 {pa[1]:+.2f}% (PF {pa[2]})｜路徑B淨累計 {pb[1]:+.2f}% (PF {pb[2]})"
            )
        lines.append("")

    report = "\n".join(lines)
    print(report)
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump({"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}, fp)
    send_tg(report)


if __name__ == "__main__":
    main()
