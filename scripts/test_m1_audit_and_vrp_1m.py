import math, os, re, warnings
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
STOCK_5Y_PATH = "data/stock_5y_cache.parquet"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def send_tg_safe(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    chunks, cur, cur_len = [], [], 0
    for line in text.splitlines():
        if cur_len + len(line) + 1 > 3600 and cur:
            chunks.append("\n".join(cur)); cur, cur_len = [], 0
        cur.append(line); cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    for part in chunks:
        r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": part, "parse_mode": "HTML"}, timeout=15)
        if r.status_code != 200:
            plain = re.sub(r"<[^>]+>", "", part)
            requests.post(url, json={"chat_id": TG_CHAT_ID, "text": plain}, timeout=15)

def calc_metrics(ret_pct: pd.Series, periods_per_year: float = 242.0):
    s = pd.Series(ret_pct).fillna(0.0)
    active = s[s != 0]
    if len(active) == 0:
        return {"cum": 0.0, "ann": 0.0, "pf": 0.0, "wr": 0.0, "mdd": 0.0, "sharpe": 0.0, "n": 0}
    gp, gl = float(active[active > 0].sum()), float(-active[active < 0].sum())
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    mdd = float((pk - eq).max())
    std = float(s.std())
    sharpe = (float(s.mean()) / std * np.sqrt(periods_per_year)) if std > 0 else 0.0
    return {
        "cum": round(float(s.sum()), 1),
        "ann": round(float(s.mean()) * periods_per_year, 1),
        "pf": round(pf, 2),
        "wr": round(float((active > 0).mean() * 100.0), 1),
        "mdd": round(mdd, 1),
        "sharpe": round(sharpe, 2),
        "n": int(len(active)),
    }

def load_tx_1m_and_daily():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx.sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    for c in ("open", "close"):
        tx[c] = pd.to_numeric(tx[c], errors="coerce")
    h_col = "high" if "high" in tx.columns else ("max" if "max" in tx.columns else None)
    l_col = "low" if "low" in tx.columns else ("min" if "min" in tx.columns else None)
    tx["high_p"] = pd.to_numeric(tx[h_col], errors="coerce") if h_col else tx[["open", "close"]].max(axis=1)
    tx["low_p"] = pd.to_numeric(tx[l_col], errors="coerce") if l_col else tx[["open", "close"]].min(axis=1)
    day = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].dropna(subset=["open", "close"]).query("open > 0 and close > 0").copy()

    base = day.groupby("date").agg(o0845=("open", "first"), tx_h=("high_p", "max"), tx_l=("low_p", "min"), c1345=("close", "last"))
    o0900 = day[day["hhmm"] >= 900].groupby("date")["open"].first().rename("o0900")
    w915 = day[day["hhmm"] <= 915].groupby("date").agg(c0915=("close", "last"), h0915=("high_p", "max"))
    aft915 = day[(day["hhmm"] > 915) & (day["hhmm"] <= 1325)].groupby("date").agg(aft915_h=("high_p", "max"), c1325=("close", "last"))
    c1330 = day[day["hhmm"] <= 1330].groupby("date")["close"].last().rename("c1330")
    settle = day[(day["hhmm"] >= 1300) & (day["hhmm"] <= 1330)].groupby("date")["close"].mean().rename("settle_1330")

    d = base.join([o0900, w915, aft915, c1330, settle]).dropna()
    d["tx_c"] = d["c1330"]
    d["tx_ret1"] = d["tx_c"].pct_change() * 100.0
    d["tx_ma20"] = d["tx_c"].rolling(20).mean()
    d["tx_ma60"] = d["tx_c"].rolling(60).mean()
    d["tx_dist20"] = (d["tx_c"] / d["tx_ma20"] - 1.0) * 100.0
    d["tx_rv20"] = d["tx_ret1"].rolling(20).std() * np.sqrt(242.0)
    d["tx_rv5"] = d["tx_ret1"].rolling(5).std() * np.sqrt(242.0)
    d["vol_mult15"] = (15.0 / d["tx_rv20"].replace(0, np.nan)).clip(0.5, 2.0).fillna(1.0)
    d["vol_mult20"] = (20.0 / d["tx_rv20"].replace(0, np.nan)).clip(0.5, 2.0).fillna(1.0)
    return day, d

def run_m1_audit(tx_d: pd.DataFrame):
    df = pd.read_parquet(STOCK_5Y_PATH)
    df["code"] = df["code"].astype(str).str.strip()
    df = df[df["code"].str.match(r"^[1-9]\d{3}$")].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    h_col = "max" if "max" in df.columns else ("high" if "high" in df.columns else "close")
    l_col = "min" if "min" in df.columns else ("low" if "low" in df.columns else "close")
    for c in ("open", "close", "Trading_money", h_col, l_col):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "close", "Trading_money"]).query("open > 0 and close > 0")
    df = df.sort_values(["code", "date"]).drop_duplicates(["code", "date"])

    g = df.groupby("code", group_keys=False)
    df["prev_c"] = g["close"].shift(1)
    df["next_o"] = g["open"].shift(-1)
    df["ret_1d"] = (df["close"] / df["prev_c"] - 1.0) * 100.0
    df["intra_ret"] = (df["close"] / df["open"] - 1.0) * 100.0
    rng = (df[h_col] - df[l_col]).replace(0, np.nan)
    df["close_pos"] = ((df["close"] - df[l_col]) / rng).fillna(0.5).clip(0.0, 1.0)
    df["upper_wick"] = ((df[h_col] - df[["open", "close"]].max(axis=1)) / df["close"] * 100.0).clip(0.0, 15.0)
    df["range_pct"] = ((df[h_col] - df[l_col]) / df["prev_c"] * 100.0).clip(0.0, 20.0)
    df["ret_3d"] = g["close"].pct_change(3) * 100.0
    df["ret_5d"] = g["close"].pct_change(5) * 100.0
    df["ret_20d"] = g["close"].pct_change(20) * 100.0
    df["dist_ma5"] = (df["close"] / g["close"].transform(lambda s: s.rolling(5).mean()) - 1.0) * 100.0
    df["dist_ma20"] = (df["close"] / g["close"].transform(lambda s: s.rolling(20).mean()) - 1.0) * 100.0
    df["dist_h20"] = (df["close"] / g["close"].transform(lambda s: s.rolling(20).max()) - 1.0) * 100.0
    df["turn_e8"] = df["Trading_money"] / 1e8
    df["turn_ma20"] = g["turn_e8"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    df["vol_r5"] = (df["turn_e8"] / g["turn_e8"].transform(lambda s: s.rolling(5).mean()).replace(0, np.nan)).clip(0, 15)
    df["vol_r20"] = (df["turn_e8"] / df["turn_ma20"].replace(0, np.nan)).clip(0, 15)
    df["log_turn"] = np.log1p(df["turn_e8"].clip(lower=0))
    df["cs_ret_rk"] = df.groupby("date")["ret_1d"].rank(pct=True)
    df["cs_turn_rk"] = df.groupby("date")["turn_e8"].rank(pct=True)
    df["cs_pos_rk"] = df.groupby("date")["close_pos"].rank(pct=True)

    df["on_gross"] = (df["next_o"] / df["close"] - 1.0) * 100.0
    df = df[df["on_gross"].between(-11.5, 11.5) & df["ret_1d"].between(-11.0, 11.0)].copy()
    df = df.join(tx_d[["tx_c", "tx_ma20", "tx_ret1", "tx_dist20", "tx_rv20"]], on="date")

    feat_cols = [
        "ret_1d", "intra_ret", "close_pos", "upper_wick", "range_pct",
        "ret_3d", "ret_5d", "ret_20d", "dist_ma5", "dist_ma20", "dist_h20",
        "vol_r5", "vol_r20", "log_turn", "cs_ret_rk", "cs_turn_rk", "cs_pos_rk",
        "tx_ret1", "tx_dist20", "tx_rv20",
    ]
    df = df.dropna(subset=feat_cols + ["on_gross", "turn_ma20", "tx_ma20"]).copy()
    all_dates = sorted(df["date"].unique())
    eval_dates = [d for d in all_dates if d >= "2022-01-01"]

    def wf_predict(sub_df: pd.DataFrame, label_thr: float):
        sub_df = sub_df.copy()
        sub_df["label"] = (sub_df["on_gross"] > label_thr).astype(int)
        preds = []
        for i in range(0, len(eval_dates), 60):
            d0, d1 = eval_dates[i], eval_dates[min(i + 60, len(eval_dates) - 1)]
            tr = sub_df[sub_df["date"] < d0]
            te = sub_df[(sub_df["date"] >= d0) & (sub_df["date"] <= d1) & (sub_df["tx_c"] > sub_df["tx_ma20"])].copy()
            if len(tr) < 300 or len(te) == 0:
                continue
            clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, min_samples_leaf=50, learning_rate=0.05, random_state=42)
            clf.fit(tr[feat_cols], tr["label"])
            te["prob"] = clf.predict_proba(te[feat_cols])[:, 1]
            preds.append(te[["date", "code", "prob", "on_gross", "ret_1d", "close_pos"]])
        return pd.concat(preds, ignore_index=True)

    # 1) 解剖原版 M1 (未剔除漲停)
    m1_raw = df[(df["turn_ma20"] >= 5.0) | (df["turn_e8"] >= 5.0)]
    pdf_raw = wf_predict(m1_raw, 0.25)
    top1_p = pdf_raw.groupby("date")["prob"].max().reindex(eval_dates)
    rp70_raw = top1_p.expanding(min_periods=30).quantile(0.70).shift(1).fillna(0.65)

    picked = []
    for dt, grp in pdf_raw.groupby("date"):
        c = grp[grp["prob"] >= float(rp70_raw.loc[dt])].nlargest(2, "prob")
        if len(c) > 0:
            c = c.assign(w=1.0 / len(c))
            picked.append(c)
    pk_df = pd.concat(picked, ignore_index=True)
    lu_mask = (pk_df["ret_1d"] >= 8.8) | ((pk_df["ret_1d"] >= 8.0) & (pk_df["close_pos"] >= 0.96))
    up_mask = (~lu_mask) & (pk_df["ret_1d"] >= 0.0)
    dn_mask = (~lu_mask) & (pk_df["ret_1d"] < 0.0)

    decomp_lines = []
    tot_picks = max(len(pk_df), 1)
    for bname, bmask in [("🚨疑似漲停鎖死(≥8.8%或收最高)", lu_mask), ("📈未鎖死收紅(0~8.5%)", up_mask), ("📉收黑急跌反彈(<0%)", dn_mask)]:
        b = pk_df[bmask]
        share = len(b) / tot_picks * 100.0
        mg = float(b["on_gross"].mean()) if len(b) else 0.0
        contrib35 = float(((b["on_gross"] - 0.35) * b["w"]).sum()) if len(b) else 0.0
        decomp_lines.append(f"• {bname}：佔選股 <b>{share:.1f}%</b> ({len(b)}筆)｜均毛利 {mg:+.2f}%｜扣0.35%貢獻 <b>{contrib35:+.1f}%</b>")

    # 2) 嚴格可買池重訓：全面剔除當日漲跌超過 ±8.5% 或收極端高低鎖死股
    is_locked = (df["ret_1d"].abs() >= 8.5) | ((df["ret_1d"] >= 7.8) & (df["close_pos"] >= 0.96)) | ((df["ret_1d"] <= -7.8) & (df["close_pos"] <= 0.04))
    clean_all = df[~is_locked].copy()

    def eval_pool(pdf: pd.DataFrame, costs: tuple):
        t1 = pdf.groupby("date")["prob"].max().reindex(eval_dates)
        rp70 = t1.expanding(min_periods=30).quantile(0.70).shift(1).fillna(0.60)
        rp85 = t1.expanding(min_periods=30).quantile(0.85).shift(1).fillna(0.65)
        rows = []
        for title, k, thr_s in [("高信心 Top-2 (P≥滾動P70)", 2, rp70), ("極精選 Top-1 (P≥滾動P85)", 1, rp85)]:
            s_a, s_b = pd.Series(0.0, index=eval_dates), pd.Series(0.0, index=eval_dates)
            for dt, grp in pdf.groupby("date"):
                c = grp[grp["prob"] >= float(thr_s.loc[dt])].nlargest(k, "prob")
                if len(c) == 0:
                    continue
                gm = float(c["on_gross"].mean())
                s_a.loc[dt] = gm - costs[0]
                s_b.loc[dt] = gm - costs[1]
            ma, mb = calc_metrics(s_a), calc_metrics(s_b)
            rows.append(
                f"• {title} ({ma['n']}日)\n"
                f"  └ 扣{costs[0]:.2f}%: <b>{ma['cum']:+.1f}%</b> (Sharpe {ma['sharpe']:.2f}/PF {ma['pf']:.2f}/MDD {ma['mdd']:.1f}%)"
                f"｜扣{costs[1]:.2f}%: <b>{mb['cum']:+.1f}%</b> (PF {mb['pf']:.2f})"
            )
        return rows

    m1_clean = clean_all[(clean_all["turn_ma20"] >= 5.0) | (clean_all["turn_e8"] >= 5.0)]
    clean_spot_rows = eval_pool(wf_predict(m1_clean, 0.25), (0.25, 0.35))

    m1_ssf = clean_all[clean_all["turn_ma20"] >= 10.0]
    clean_ssf_rows = eval_pool(wf_predict(m1_ssf, 0.10), (0.08, 0.12))

    return decomp_lines, clean_spot_rows, clean_ssf_rows

def bs_price(S, K, T, r, sigma, is_call=True):
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if is_call else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    ncdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    if is_call:
        return S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d2)
    return K * math.exp(-r * T) * ncdf(-d2) - S * ncdf(-d1)

def sim_hedge_1m(o_sub, h_sub, l_sub, S0, S1, trig_pct, exit_pct, max_trades=999):
    up_in, up_out = S0 * (1.0 + trig_pct / 100.0), S0 * (1.0 + exit_pct / 100.0)
    dn_in, dn_out = S0 * (1.0 - trig_pct / 100.0), S0 * (1.0 - exit_pct / 100.0)
    pos, entry_p, pnl, n_tr = 0, 0.0, 0.0, 0
    for k in range(len(o_sub)):
        bo, bh, bl = o_sub[k], h_sub[k], l_sub[k]
        if pos == 0 and n_tr < max_trades:
            if bo >= up_in:
                pos, entry_p, n_tr = 1, bo, n_tr + 1
            elif bo <= dn_in:
                pos, entry_p, n_tr = -1, bo, n_tr + 1
            elif bh >= up_in:
                pos, entry_p, n_tr = 1, up_in, n_tr + 1
            elif bl <= dn_in:
                pos, entry_p, n_tr = -1, dn_in, n_tr + 1
        elif pos == 1:
            if bo <= up_out:
                pnl += 0.6 * ((bo - entry_p) / S0 * 100.0 - 0.03); pos = 0
            elif bl <= up_out:
                pnl += 0.6 * ((up_out - entry_p) / S0 * 100.0 - 0.03); pos = 0
        elif pos == -1:
            if bo >= dn_out:
                pnl += 0.6 * ((entry_p - bo) / S0 * 100.0 - 0.03); pos = 0
            elif bh >= dn_out:
                pnl += 0.6 * ((entry_p - dn_out) / S0 * 100.0 - 0.03); pos = 0
    if pos == 1:
        pnl += 0.6 * ((S1 - entry_p) / S0 * 100.0 - 0.03)
    elif pos == -1:
        pnl += 0.6 * ((entry_p - S1) / S0 * 100.0 - 0.03)
    return pnl, n_tr

def run_vrp_1m_and_combo(day_1m: pd.DataFrame, tx_d: pd.DataFrame):
    m1 = day_1m[day_1m["date"] >= "2022-01-01"].sort_values(["date", "hhmm"]).reset_index(drop=True)
    ymd_arr = m1["date"].str.replace("-", "").astype(np.int64).to_numpy() * 10000 + m1["hhmm"].astype(np.int64).to_numpy()
    o_arr = m1["open"].to_numpy(float)
    h_arr = m1["high_p"].to_numpy(float)
    l_arr = m1["low_p"].to_numpy(float)

    d = tx_d[tx_d.index >= "2022-01-01"].dropna(subset=["tx_rv20", "tx_rv5", "tx_ma60"]).copy()
    d["dt"] = pd.to_datetime(d.index)
    d["iso_yw"] = d["dt"].dt.strftime("%G-%V")
    d["wed_dist"] = (d["dt"].dt.weekday - 2).abs()
    weds = d.sort_values(["iso_yw", "wed_dist", "dt"]).groupby("iso_yw").first().sort_values("dt")
    wed_dates = [dt.strftime("%Y-%m-%d") for dt in weds["dt"]]

    rec = {"naked": [], "b1": [], "b2": [], "b3": []}
    cnt = {"b1": 0, "b2": 0, "b3": 0}
    vrp_b2_daily = pd.Series(0.0, index=d.index)

    for i in range(len(wed_dates) - 1):
        d0, d1 = wed_dates[i], wed_dates[i + 1]
        S0 = float(d.loc[d0, "c1330"])
        S1 = float(d.loc[d1, "settle_1330"])
        n_days = max(len(d.loc[d0:d1]) - 1, 1)
        T = n_days / 242.0
        base_iv = max(float(d.loc[d0, "tx_rv20"]) * 1.18, float(d.loc[d0, "tx_rv5"]) * 1.10, 11.5) / 100.0
        Kc, Kp = S0 * 1.03, S0 * 0.97
        prem = (bs_price(S0, Kc, T, 0.015, base_iv, True) + bs_price(S0, Kp, T, 0.015, base_iv + 0.025, False)) / S0 * 100.0 - 0.04
        pay = (max(0.0, S1 - Kc) + max(0.0, Kp - S1)) / S0 * 100.0
        base_ret = prem - pay

        k0 = int(d0.replace("-", "")) * 10000 + 1331
        k1 = int(d1.replace("-", "")) * 10000 + 1325
        i0, i1 = np.searchsorted(ymd_arr, k0, side="left"), np.searchsorted(ymd_arr, k1, side="right")
        osub, hsub, lsub = o_arr[i0:i1], h_arr[i0:i1], l_arr[i0:i1]

        p1, c1 = sim_hedge_1m(osub, hsub, lsub, S0, S1, 2.2, 2.2, 999)
        p2, c2 = sim_hedge_1m(osub, hsub, lsub, S0, S1, 2.2, 1.6, 3)
        p3, c3 = sim_hedge_1m(osub, hsub, lsub, S0, S1, 2.2, 0.0, 2)

        rec["naked"].append(base_ret)
        rec["b1"].append(base_ret + p1); cnt["b1"] += c1
        rec["b2"].append(base_ret + p2); cnt["b2"] += c2
        rec["b3"].append(base_ret + p3); cnt["b3"] += c3
        vrp_b2_daily.loc[d1] = base_ret + p2

    # 台指雙引擎 (隔夜多 + BK3) 20% 波動微調與組合預覽
    d["on_gross"] = (d["o0900"].shift(-1) - d["c1330"]) / d["c1330"] * 100.0
    d["day_ret"] = (d["c1330"] - d["o0900"]) / d["o0900"] * 100.0
    d = d.dropna(subset=["on_gross"]).copy()

    m_on = (d["c1330"] > d["tx_ma60"]) | ((d["c1330"] > d["tx_ma20"]) & (d["day_ret"] > -1.5))
    on_leg = pd.Series(np.where(m_on, d["on_gross"] - 0.03, 0.0), index=d.index)

    m_bk3 = (d["c1330"].shift(1) < d["tx_ma20"].shift(1)) & (d["c0915"] < d["o0845"]) & (d["c0915"] < d["o0900"])
    stop_px = d["h0915"] * 1.0015
    stopped = d["aft915_h"] >= stop_px
    bk3_raw = np.where(stopped, (d["c0915"] - stop_px) / d["c0915"] * 100.0 - 0.04, (d["c0915"] - d["c1325"]) / d["c0915"] * 100.0 - 0.03)
    bk3_leg = pd.Series(np.where(m_bk3, bk3_raw, 0.0), index=d.index)

    dual_1x = on_leg + bk3_leg
    dual_v20 = on_leg * d["vol_mult20"] + bk3_leg * d["vol_mult20"].shift(1).fillna(1.0)
    combo_all = dual_v20 + 0.5 * vrp_b2_daily.reindex(d.index).fillna(0.0)

    vrp_metrics = {k: calc_metrics(pd.Series(v), periods_per_year=50.0) for k, v in rec.items()}
    dual_metrics = {
        "dual_1x": calc_metrics(dual_1x),
        "dual_v20": calc_metrics(dual_v20),
        "combo": calc_metrics(combo_all),
    }
    return vrp_metrics, cnt, dual_metrics

def main():
    day_1m, tx_d = load_tx_1m_and_daily()
    decomp, spot_rows, ssf_rows = run_m1_audit(tx_d)
    vrp_m, cnt, dual_m = run_vrp_1m_and_combo(day_1m, tx_d)

    def fv(m, extra=""):
        return f"累計 <b>{m['cum']:+.1f}%</b>｜Sharpe <b>{m['sharpe']:.2f}</b>｜PF {m['pf']:.2f}｜MDD <b>{m['mdd']:.1f}%</b>｜勝率 {m['wr']:.1f}%{extra}"

    lines = [
        "🔬 <b>M1 漲停板驗毒 ＋ 週選 1分K 雙巴壓測 ＋ 雙引擎 20% 波動合體 (2022~2026)</b>",
        "━━━━━━━━━━━━━━",
        "<b>📌 一、原版 M1 (Top-2, P≥滾動P70) 獲利來源解剖</b>",
        *decomp,
        "",
        "<b>📌 二、全面剔除漲跌停鎖死 (±8.5%內可買池) 重新訓練實證</b>",
        "<b>[A] M1-Clean 現股池 (≥5億｜扣現股稅費 0.25% vs 0.35%)</b>",
        *spot_rows,
        "<b>[B] M1-SSF 熱門個股期代理池 (20日均量≥10億｜扣期貨摩擦 0.08% vs 0.12%)</b>",
        *ssf_rows,
        "",
        "<b>📌 三、框架⑤ 週選雙賣3% ＋ 1分K逐根對沖雙巴＆跳空滑價壓測</b>",
        f"• 裸賣價外3%(無對沖)：{fv(vrp_m['naked'])}",
        f"• B1 1分K無緩衝(±2.2%秒進出)：{fv(vrp_m['b1'], f'｜對沖 {cnt[\"b1\"]}趟')}",
        f"• B2 1分K遲滯帶(破2.2%進/退1.6%平,限3趟)：{fv(vrp_m['b2'], f'｜對沖 {cnt[\"b2\"]}趟')}",
        f"• B3 1分K寬鎖險(破2.2%進/回0%平,限2趟)：{fv(vrp_m['b3'], f'｜對沖 {cnt[\"b3\"]}趟')}",
        "",
        "<b>📌 四、微台模擬盤候選配置 (20%目標波動微調 ＋ 組合預覽)</b>",
        f"• 台指雙引擎 (固定1.0x)：{fv(dual_m['dual_1x'])}",
        f"• 台指雙引擎 (<b>20%目標波動調倉</b>)：{fv(dual_m['dual_v20'])}",
        f"• 雙引擎(20%波動) ＋ 0.5x 週選B2防雙巴：{fv(dual_m['combo'])}",
    ]
    report = "\n".join(lines)
    print(report)
    send_tg_safe(report)

if __name__ == "__main__":
    main()
