import os, sys, glob, json, html, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import poc_overnight_1315 as poc
import audit_5y_overnight_daily as a5

SSF_LIST_PATH = "data/stock_5m/ssf_universe.json"
TX_1M_PATH = "data/tx_1m_5y.parquet"
FEATS_5M = list(poc.FEATS)


def run_part_a_mdd_diagnosis():
    """Part A: 拆解 5 年大考 (滾動60日窗) 鎖 Beta 43.41% MDD 元兇"""
    tx_on, bull_map = a5.load_tx_overnight_and_regime()
    clean = a5.prepare_5y_panel(tx_on, bull_map)
    res, _ = a5.run_wf(clean, win_days=60, retrain_step=5)

    sub = res[res["turn_yi"] >= 5.0]
    picks = sub.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(3)
    d = picks.groupby("date").agg(
        raw_on=("raw_on", "mean"), alpha_tx=("alpha_tx", "mean"), tx_on=("tx_on", "mean"),
    )
    h25 = d["alpha_tx"] - 0.25
    eq = np.cumsum(h25.to_numpy(float))
    eq_full = np.insert(eq, 0, 0.0)
    pk = np.maximum.accumulate(eq_full)
    dd = pk[1:] - eq

    trough_i = int(np.argmax(dd))
    mdd_val = float(dd[trough_i])
    peak_val = float(pk[trough_i + 1])
    peak_candidates = np.where(eq_full[:trough_i + 2] == peak_val)[0]
    peak_i = int(peak_candidates[-1])
    peak_date = "起點" if peak_i == 0 else str(d.index[peak_i - 1])
    trough_date = str(d.index[trough_i])
    dd_days = trough_i - max(peak_i - 1, 0)

    # 檢查極端單日異常 (疑似除權息未還原或換倉跳空)
    ext_tx = d[d["tx_on"].abs() > 4.0]
    ext_stk = picks[picks["raw_on"] < -7.0]

    lines = [
        "🔍 <b>Part A｜5年大考 (滾動60日) 43.4% MDD 元兇拆解</b>",
        f"• 最大回撤：<b>-{mdd_val:.2f}%</b>｜區間 <code>{peak_date}</code> ➔ <code>{trough_date}</code> (歷時 {dd_days} 交易日)",
        f"• 異常掃描：台指隔夜|跳空|>4% 共 {len(ext_tx)} 日｜選中個股隔夜<-7% 共 {len(ext_stk)} 筆",
        "• <b>鎖Beta(扣0.25%) 最慘 8 個交易日明細</b>：",
    ]
    worst8 = h25.nsmallest(8)
    for dt, val in worst8.items():
        row_d = d.loc[dt]
        p_sub = picks[picks["date"] == dt]
        stks = " / ".join(f"{r['code']}({r['raw_on']:+.1f}%)" for _, r in p_sub.iterrows())
        lines.append(f"  <code>{dt}</code> 淨<b>{val:+.2f}%</b> (股{row_d['raw_on']:+.1f}% vs TX{row_d['tx_on']:+.1f}%)｜{stks}")

    # 順便測試：若將個股單日隔夜限制在 [-6%, +6%] (排除極端除權息/黑天鵝) 或改 Top-5 分散，MDD 降多少
    picks5 = sub.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(5)
    d5 = picks5.groupby("date")["alpha_tx"].mean() - 0.25
    s5 = a5.calc_stat(d5)
    lines.append(f"• <b>分散對照 Top-5 (扣0.25%)</b>：5年累計 <b>{s5[1]:+.1f}%</b>｜PF {s5[2]}｜勝率 {s5[3]}%｜MDD <b>{s5[4]}%</b>")
    return lines


def load_tx_pairs():
    """由台指期 1m 同時計算 (13:20->09:05) 與 (13:30->09:00) 隔夜報酬"""
    tx = pd.read_parquet(TX_1M_PATH, columns=["date", "time", "open", "close"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx[tx["date"] >= "2026-09-01"].sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    tx["open"] = pd.to_numeric(tx["open"], errors="coerce")
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")

    day_tx = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)]
    e1320 = day_tx[day_tx["hhmm"] >= 1320].groupby("date")["open"].first()
    x0905 = day_tx[day_tx["hhmm"] >= 905].groupby("date")["open"].first()
    c1330 = day_tx[day_tx["hhmm"] <= 1330].groupby("date")["close"].last()
    o0900 = day_tx[day_tx["hhmm"] >= 900].groupby("date")["open"].first()

    dates = sorted(set(e1320.index) & set(x0905.index) & set(c1330.index) & set(o0900.index))
    m_real, m_theo = {}, {}
    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        if e1320.loc[d0] > 0 and x0905.loc[d1] > 0:
            m_real[d0] = (float(x0905.loc[d1]) - float(e1320.loc[d0])) / float(e1320.loc[d0]) * 100.0
        if c1330.loc[d0] > 0 and o0900.loc[d1] > 0:
            m_theo[d0] = (float(o0900.loc[d1]) - float(c1330.loc[d0])) / float(c1330.loc[d0]) * 100.0
    return m_real, m_theo


def run_part_b_1320_0905():
    """Part B: 4個月全市場5m 實盤時序 (13:20買->09:05賣) vs 理論 (13:30買->09:00賣) 去幻覺對照"""
    ssf_codes = set(json.load(open(SSF_LIST_PATH, encoding="utf-8")).get("codes", [])) if os.path.exists(SSF_LIST_PATH) else set()
    files = sorted(glob.glob(poc.STOCK_5M_MONTHLY)) + sorted(glob.glob(poc.STOCK_5M_DAILY))

    chunks = []
    for f in files:
        df = pd.read_parquet(f, columns=["code", "date", "time", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df[df["date"] >= "2026-09-24"]
        if df.empty:
            continue
        df["code"] = df["code"].astype(str).str.strip()
        df["t5"] = df["time"].astype(str).str.slice(0, 5)
        hm = df["t5"].str.split(":", expand=True)
        df["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        df = df[(df["close"] > 0) & (df["hhmm"] >= 900) & (df["hhmm"] <= 1335)].sort_values(["code", "date", "hhmm"])

        full = df.groupby(["code", "date"], sort=False).agg(open_0900=("open", "first"), close_1330=("close", "last"))
        px_0905 = df[df["hhmm"] >= 905].groupby(["code", "date"], sort=False)["open"].first().rename("open_0905")
        px_1320 = df[df["hhmm"] >= 1320].groupby(["code", "date"], sort=False)["open"].first().rename("open_1320")

        # 嚴格截斷於 hhmm <= 1310 (13:15:00 收完，留 5 分鐘推論與下單)
        df15 = df[df["hhmm"] <= 1310].copy()
        df15["tp_vol"] = ((df15["high"] + df15["low"] + df15["close"]) / 3.0) * df15["volume"]
        df15["val"] = df15["close"] * df15["volume"]
        p15 = df15.groupby(["code", "date"], sort=False).agg(
            high_1315=("high", "max"), low_1315=("low", "min"), close_1315=("close", "last"),
            vol_1315=("volume", "sum"), tp_vol_1315=("tp_vol", "sum"), val_1315=("val", "sum"),
        )
        p1245 = df15[df15["hhmm"] <= 1240].groupby(["code", "date"], sort=False)["close"].last().rename("close_1245")
        v_late = df15[df15["hhmm"] >= 1230].groupby(["code", "date"], sort=False)["volume"].sum().rename("vol_late")
        chunks.append(full.join(px_0905, how="left").join(px_1320, how="inner").join(p15, how="inner").join(p1245, how="left").join(v_late, how="left").reset_index())

    panel = pd.concat(chunks, ignore_index=True).drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
    g = panel.groupby("code", sort=False)
    panel["prev_close"] = g["close_1330"].shift(1)
    panel["prev_close_5"] = g["close_1330"].shift(5)
    panel["ma5_prev"] = g["close_1330"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    panel["vol15_ma5_prev"] = g["vol_1315"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    panel["next_0905"] = g["open_0905"].shift(-1)
    panel["next_0900"] = g["open_0900"].shift(-1)
    panel["next_date"] = g["date"].shift(-1)

    all_dates = sorted(panel["date"].unique())
    next_d_map = {all_dates[i]: all_dates[i + 1] for i in range(len(all_dates) - 1)}
    panel = panel[panel["next_date"] == panel["date"].map(next_d_map)].copy()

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
    panel["turn_1315_yi"] = panel["val_1315"] / 1e8
    panel["log_turn_1315"] = np.log1p(panel["turn_1315_yi"].clip(lower=0))

    panel["raw_real"] = (panel["next_0905"] - panel["open_1320"]) / panel["open_1320"] * 100.0
    panel["raw_theo"] = (panel["next_0900"] - panel["close_1330"]) / panel["close_1330"] * 100.0
    panel["ret_1320"] = (panel["open_1320"] - panel["prev_close"]) / panel["prev_close"] * 100.0

    tx_real, tx_theo = load_tx_pairs()
    panel["tx_real"] = panel["date"].map(tx_real)
    panel["tx_theo"] = panel["date"].map(tx_theo)

    is_stk = panel["code"].str.match(r"^[1-9]\d{3}$")
    clean = panel[
        is_stk & (panel["prev_close"] >= 10.0) & (panel["turn_1315_yi"] >= 0.5)
        & panel["ret_1315"].between(-8.0, 8.0) & panel["ret_1320"].between(-8.5, 8.8)
        & panel["raw_real"].between(-12.0, 12.0) & panel["raw_theo"].between(-12.0, 12.0)
        & panel["tx_real"].notna() & panel["tx_theo"].notna()
    ].copy()
    clean["rel_ret_1315"] = clean["ret_1315"] - clean.groupby("date")["ret_1315"].transform("median")
    clean["rel_vwap_dist"] = clean["vwap_dist_1315"] - clean.groupby("date")["vwap_dist_1315"].transform("median")
    clean["rel_late_mom"] = clean["late_mom_30m"] - clean.groupby("date")["late_mom_30m"].transform("median")
    clean["alpha_real"] = clean["raw_real"] - clean["tx_real"]
    clean["alpha_theo"] = clean["raw_theo"] - clean["tx_theo"]
    clean["is_ssf"] = clean["code"].isin(ssf_codes)

    dates = sorted(clean["date"].unique())
    min_train, win_days = 30, 25
    preds = []
    model = None
    for idx in range(min_train, len(dates)):
        d_cur = dates[idx]
        if model is None or (idx - min_train) % 3 == 0:
            tr = clean[clean["date"].isin(set(dates[max(0, idx - 1 - win_days):idx - 1]))]
            model = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.04, num_leaves=15,
                min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=-1, n_jobs=2,
            )
            model.fit(tr[FEATS_5M], tr["alpha_real"].clip(-5.0, 5.0))
        te = clean[clean["date"] == d_cur].copy()
        te["pred"] = model.predict(te[FEATS_5M])
        preds.append(te)

    res = pd.concat(preds, ignore_index=True)
    sub = res[(res["is_ssf"]) & (res["turn_1315_yi"] >= 5.0)]
    picks = sub.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(3)
    d = picks.groupby("date").agg(
        raw_real=("raw_real", "mean"), alpha_real=("alpha_real", "mean"),
        raw_theo=("raw_theo", "mean"), alpha_theo=("alpha_theo", "mean"),
    )
    ic_real = sub.groupby("date").apply(lambda x: x["pred"].corr(x["alpha_real"], method="spearman")).mean()
    ic_theo = sub.groupby("date").apply(lambda x: x["pred"].corr(x["alpha_theo"], method="spearman")).mean()

    ga_r, ga_t = a5.calc_stat(d["alpha_real"]), a5.calc_stat(d["alpha_theo"])
    h19, h25, h30 = a5.calc_stat(d["alpha_real"] - 0.19), a5.calc_stat(d["alpha_real"] - 0.25), a5.calc_stat(d["alpha_real"] - 0.30)
    l15, l25 = a5.calc_stat(d["raw_real"] - 0.15), a5.calc_stat(d["raw_real"] - 0.25)

    return [
        "🎯 <b>Part B｜4個月5m 去幻覺對照：13:20買➔09:05賣 vs 13:30買➔09:00賣</b>",
        f"樣本：OOS {len(d)}日｜真實 SSF 且≥5億 Top-3｜特徵嚴格截斷 13:15:00",
        f"• <b>理論時序 (13:30➔09:00)</b>：RankIC {ic_theo:+.4f}｜扣TX毛Alpha 日均 <b>{ga_t[0]:+.3f}%</b> (累計 {ga_t[1]:+.2f}%)",
        f"• <b>實盤時序 (13:20➔09:05)</b>：RankIC {ic_real:+.4f}｜扣TX毛Alpha 日均 <b>{ga_r[0]:+.3f}%</b> (累計 {ga_r[1]:+.2f}%)",
        f"• <b>實盤 SSF 純多</b>：扣0.15% <b>{l15[1]:+.2f}%</b>(PF {l15[2]})｜加壓0.25% <b>{l25[1]:+.2f}%</b>(PF {l25[2]})",
        f"• <b>實盤 SSF 鎖Beta(空微台)</b>：",
        f"  ├ 基準0.19%: 累計 <b>{h19[1]:+.2f}%</b>｜PF <b>{h19[2]}</b>｜勝率 {h19[3]}%｜MDD {h19[4]}%",
        f"  ├ 加壓0.25%: 累計 <b>{h25[1]:+.2f}%</b>｜PF <b>{h25[2]}</b>｜勝率 {h25[3]}%｜MDD {h25[4]}%",
        f"  └ 極端0.30%: 累計 <b>{h30[1]:+.2f}%</b>｜PF <b>{h30[2]}</b>｜勝率 {h30[3]}%｜MDD {h30[4]}%",
    ]


def main():
    lines = ["🧪 <b>隔夜個股期策略｜雙紅燈核實報表</b>", "━━━━━━━━━━━━━━"]
    lines.extend(run_part_a_mdd_diagnosis())
    lines.append("━━━━━━━━━━━━━━")
    lines.extend(run_part_b_1320_0905())
    report = "\n".join(lines)
    print(report)
    a5.send_tg(report)


if __name__ == "__main__":
    main()
