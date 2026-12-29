import os, sys, json, html, warnings
import numpy as np
import pandas as pd
import requests
import lightgbm as lgb

warnings.filterwarnings("ignore")

STOCK_5Y_PATH = "data/stock_5y_cache.parquet"
TX_1M_PATH = "data/tx_1m_5y.parquet"
SSF_LIST_PATH = "data/stock_5m/ssf_universe.json"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

FEATS = [
    "ret_1d", "gap_open", "intraday_ret", "close_pos", "vwap_dist",
    "vol_ratio_5d", "prev_1d_ret", "prev_5d_ret", "bias_ma5", "bias_ma20",
    "log_turn", "rel_ret_1d", "rel_vwap_dist", "rel_intraday_ret",
]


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


def load_tx_overnight_and_regime():
    """由 5 年台指期 1m 計算 13:30 ➔ 次日 09:00 隔夜報酬 (%) 與 MA20 多空狀態"""
    tx = pd.read_parquet(TX_1M_PATH, columns=["date", "time", "open", "close"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx.sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    tx["open"] = pd.to_numeric(tx["open"], errors="coerce")
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")

    day_tx = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)]
    c1330 = day_tx[day_tx["hhmm"] <= 1330].groupby("date")["close"].last()
    o0900 = day_tx[day_tx["hhmm"] >= 900].groupby("date")["open"].first()
    dates = sorted(set(c1330.index) & set(o0900.index))

    tx_on = {}
    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        p0, p1 = float(c1330.loc[d0]), float(o0900.loc[d1])
        if p0 > 0 and p1 > 0:
            tx_on[d0] = (p1 - p0) / p0 * 100.0

    c_ser = c1330.reindex(dates)
    ma20 = c_ser.rolling(20, min_periods=10).mean()
    bull_map = (c_ser > ma20).to_dict()
    return tx_on, bull_map


def prepare_5y_panel(tx_on: dict, bull_map: dict):
    df = pd.read_parquet(
        STOCK_5Y_PATH,
        columns=["code", "date", "open", "max", "min", "close", "Trading_Volume", "Trading_money"],
    )
    df["code"] = df["code"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "max", "min", "close", "Trading_Volume", "Trading_money"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "close"]).query("close > 0 and open > 0")
    df = df.sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)

    # 自動校準 VWAP 與成交額億元單位 (相容股數或張數)
    raw_vwap = df["Trading_money"] / df["Trading_Volume"].replace(0, np.nan)
    ratio = (raw_vwap / df["close"]).median()
    if pd.notna(ratio) and ratio > 100:
        vwap = raw_vwap / 1000.0
    elif pd.notna(ratio) and ratio < 0.01:
        vwap = raw_vwap * 1000.0
    else:
        vwap = raw_vwap
    df["vwap"] = vwap.where((vwap / df["close"]).between(0.85, 1.15), df["close"])
    df["turn_yi"] = (df["Trading_money"].fillna(0.0) / 1e8).clip(lower=0.0)

    g = df.groupby("code", sort=False)
    df["prev_close"] = g["close"].shift(1)
    df["prev_close_5"] = g["close"].shift(5)
    df["ma5_prev"] = g["close"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    df["ma20_prev"] = g["close"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
    df["vol_ma5_prev"] = g["Trading_Volume"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    df["next_open"] = g["open"].shift(-1)
    df["next_date"] = g["date"].shift(-1)

    all_dates = sorted(df["date"].unique())
    next_d_map = {all_dates[i]: all_dates[i + 1] for i in range(len(all_dates) - 1)}
    df = df[df["next_date"] == df["date"].map(next_d_map)].copy()

    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["gap_open"] = (df["open"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["intraday_ret"] = (df["close"] - df["open"]) / df["open"] * 100.0
    rng = (df["max"] - df["min"]).replace(0, np.nan)
    df["close_pos"] = ((df["close"] - df["min"]) / rng).fillna(0.5)
    df["vwap_dist"] = (df["close"] - df["vwap"]) / df["vwap"] * 100.0
    df["vol_ratio_5d"] = (df["Trading_Volume"] / df["vol_ma5_prev"].replace(0, np.nan)).clip(0, 20).fillna(1.0)
    df["prev_1d_ret"] = (df["prev_close"] / g["close"].shift(2) - 1.0) * 100.0
    df["prev_5d_ret"] = (df["prev_close"] / df["prev_close_5"] - 1.0) * 100.0
    df["bias_ma5"] = (df["close"] - df["ma5_prev"]) / df["ma5_prev"] * 100.0
    df["bias_ma20"] = (df["close"] - df["ma20_prev"]) / df["ma20_prev"] * 100.0
    df["log_turn"] = np.log1p(df["turn_yi"])

    df["raw_on"] = (df["next_open"] - df["close"]) / df["close"] * 100.0
    df["tx_on"] = df["date"].map(tx_on)
    df["is_bull"] = df["date"].map(bull_map).fillna(True)

    is_stk = df["code"].str.match(r"^[1-9]\d{3}$")
    clean = df[
        is_stk
        & (df["prev_close"] >= 10.0)
        & (df["turn_yi"] >= 1.0)
        & df["ret_1d"].between(-8.5, 8.5)
        & df["raw_on"].between(-11.0, 11.0)
        & df["tx_on"].notna()
    ].copy()

    # 橫截面相對特徵 (同日收盤可知，零前視)
    clean["rel_ret_1d"] = clean["ret_1d"] - clean.groupby("date")["ret_1d"].transform("median")
    clean["rel_vwap_dist"] = clean["vwap_dist"] - clean.groupby("date")["vwap_dist"].transform("median")
    clean["rel_intraday_ret"] = clean["intraday_ret"] - clean.groupby("date")["intraday_ret"].transform("median")
    clean["alpha_tx"] = clean["raw_on"] - clean["tx_on"]

    # 確保每日橫截面樣本充足
    clean = clean[clean.groupby("date")["code"].transform("count") >= 25].copy()
    return clean


def run_wf(clean: pd.DataFrame, win_days: int, retrain_step: int = 5):
    dates = sorted(clean["date"].unique())
    start_idx = next((i for i, d in enumerate(dates) if d >= "2022-01-01"), max(60, win_days + 5))
    start_idx = max(start_idx, win_days + 2)

    preds, imp_list = [], []
    model = None
    for idx in range(start_idx, len(dates)):
        d_cur = dates[idx]
        if model is None or (idx - start_idx) % retrain_step == 0:
            tr_dates = set(dates[max(0, idx - 1 - win_days):idx - 1])  # 嚴格 1 日隔離帶
            tr = clean[clean["date"].isin(tr_dates)]
            if len(tr) < 400:
                continue
            model = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.04, num_leaves=15,
                min_child_samples=60, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=-1, n_jobs=2,
            )
            model.fit(tr[FEATS], tr["alpha_tx"].clip(-5.0, 5.0))
            imp_list.append(model.booster_.feature_importance(importance_type="gain"))
        if model is None:
            continue
        te = clean[clean["date"] == d_cur].copy()
        te["pred"] = model.predict(te[FEATS])
        preds.append(te)

    res = pd.concat(preds, ignore_index=True)
    imp = pd.Series(np.mean(imp_list, axis=0), index=FEATS).sort_values(ascending=False)
    return res, imp


def calc_stat(s: pd.Series):
    s = pd.Series(s).dropna()
    if len(s) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    gp, gl = float(s[s > 0].sum()), float(-s[s < 0].sum())
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    mdd = float((pk - eq).max())
    return round(float(s.mean()), 3), round(float(s.sum()), 2), round(pf, 2), round(float((s > 0).mean() * 100.0), 1), round(mdd, 2)


def summarize_res(res: pd.DataFrame, top_k: int = 3, min_turn: float = 5.0):
    sub = res[res["turn_yi"] >= min_turn]
    picks = sub.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(top_k)
    d = picks.groupby("date").agg(
        raw_on=("raw_on", "mean"), alpha_tx=("alpha_tx", "mean"),
        tx_on=("tx_on", "mean"), is_bull=("is_bull", "first"),
    )
    ic = sub.groupby("date").apply(lambda x: x["pred"].corr(x["alpha_tx"], method="spearman")).mean()
    return d, round(float(ic), 4)


def main():
    tx_on, bull_map = load_tx_overnight_and_regime()
    clean = prepare_5y_panel(tx_on, bull_map)

    ssf_codes = set()
    if os.path.exists(SSF_LIST_PATH):
        ssf_codes = set(json.load(open(SSF_LIST_PATH, encoding="utf-8")).get("codes", []))
    ssf_hit = clean["code"].isin(ssf_codes).mean() * 100.0 if ssf_codes else 0.0

    dates = sorted(clean["date"].unique())
    lines = [
        "🏛️ <b>5年跨多空 (2022~2026) 日K隔夜均值回歸＋微台鎖Beta 大考</b>",
        f"資料：{dates[0]} ~ {dates[-1]} ({len(dates)}交易日｜{clean['code'].nunique()}檔｜{len(clean):,}筆｜SSF重疊度 {ssf_hit:.0f}%)",
        "規則：收盤純價量14特徵 ➔ 1日隔離帶滾動訓 ➔ 隔早09:00賣｜出單≥5億 Top-3",
        "━━━━━━━━━━━━━━",
    ]

    best_d, best_imp = None, None
    for win in (25, 60):
        res, imp = run_wf(clean, win_days=win, retrain_step=5)
        d, ic = summarize_res(res, top_k=3, min_turn=5.0)
        if win == 60:
            best_d, best_imp = d, imp

        ga = calc_stat(d["alpha_tx"])
        l15 = calc_stat(d["raw_on"] - 0.15)
        l25 = calc_stat(d["raw_on"] - 0.25)
        h19 = calc_stat(d["alpha_tx"] - 0.19)
        h25 = calc_stat(d["alpha_tx"] - 0.25)
        h30 = calc_stat(d["alpha_tx"] - 0.30)
        dyn25 = calc_stat(np.where(d["is_bull"], d["raw_on"] - 0.20, d["alpha_tx"] - 0.25))

        lines.append(
            f"<b>📌 滾動 {win} 日窗</b> (OOS <b>{len(d)}</b>日｜RankIC <b>{ic:+.4f}</b>)\n"
            f"• 扣TX毛Alpha: 日均 <b>{ga[0]:+.3f}%</b>｜勝率 {ga[3]}%｜5年累計 {ga[1]:+.1f}%\n"
            f"• SSF純多: 扣0.15% <b>{l15[1]:+.1f}%</b>(PF {l15[2]}/MDD {l15[4]}%)｜扣0.25% <b>{l25[1]:+.1f}%</b>(PF {l25[2]})\n"
            f"• SSF鎖Beta(空微台):\n"
            f"  ├ 基準0.19%: 累計 <b>{h19[1]:+.1f}%</b>｜PF <b>{h19[2]}</b>｜勝率 {h19[3]}%｜MDD {h19[4]}%\n"
            f"  ├ 加壓0.25%: 累計 <b>{h25[1]:+.1f}%</b>｜PF <b>{h25[2]}</b>｜勝率 {h25[3]}%｜MDD {h25[4]}%\n"
            f"  └ 極端0.30%: 累計 <b>{h30[1]:+.1f}%</b>｜PF <b>{h30[2]}</b>｜勝率 {h30[3]}%｜MDD {h30[4]}%\n"
            f"• 動態避險(TX>MA20純多/否則鎖｜加壓成本): 累計 <b>{dyn25[1]:+.1f}%</b>｜PF {dyn25[2]}｜MDD {dyn25[4]}%"
        )

        # 逐年成績單 (2022 空頭年考驗!)
        d_yr = d.copy()
        d_yr["yr"] = d_yr.index.str.slice(0, 4)
        yr_lines = []
        for yr, grp in d_yr.groupby("yr"):
            g_m = grp["alpha_tx"].mean()
            h_sum = (grp["alpha_tx"] - 0.25).sum()
            l_sum = (grp["raw_on"] - 0.25).sum()
            h_pf = calc_stat(grp["alpha_tx"] - 0.25)[2]
            yr_lines.append(f"  <code>{yr}</code>({len(grp):3d}日): 毛α{g_m:+.2f}%｜鎖Beta(-0.25%) <b>{h_sum:+.1f}%</b>(PF {h_pf})｜純多 {l_sum:+.1f}%")
        lines.append("📅 <b>逐年拆帳 (重點看 2022 空頭年)</b>:\n" + "\n".join(yr_lines) + "\n")

    if best_imp is not None:
        tot = max(float(best_imp.sum()), 1.0)
        top6 = [f"{k}({v/tot*100:.1f}%)" for k, v in best_imp.head(6).items()]
        lines.append("🧠 <b>5年特徵權重 Top-6 (滾動60日)</b>:\n  " + "｜".join(top6))

    report = "\n".join(lines)
    print(report)
    send_tg(report)


if __name__ == "__main__":
    main()
