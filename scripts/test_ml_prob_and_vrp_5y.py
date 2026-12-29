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
        return {"cum": 0.0, "pf": 0.0, "wr": 0.0, "mdd": 0.0, "sharpe": 0.0, "n": 0, "avg": 0.0}
    gp, gl = float(active[active > 0].sum()), float(-active[active < 0].sum())
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    mdd = float((pk - eq).max())
    std = float(s.std())
    sharpe = (float(s.mean()) / std * np.sqrt(periods_per_year)) if std > 0 else 0.0
    return {
        "cum": round(float(s.sum()), 1), "pf": round(pf, 2),
        "wr": round(float((active > 0).mean() * 100.0), 1),
        "mdd": round(mdd, 1), "sharpe": round(sharpe, 2),
        "n": int(len(active)), "avg": round(float(active.mean()), 3),
    }

def load_tx_daily():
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
    day = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].dropna(subset=["open", "close"])
    d = day.groupby("date").agg(tx_o=("open", "first"), tx_h=("high_p", "max"), tx_l=("low_p", "min"), tx_c=("close", "last"))
    c1330 = day[day["hhmm"] <= 1330].groupby("date")["close"].last()
    d["tx_c"] = c1330.reindex(d.index).fillna(d["tx_c"])
    d["tx_ret1"] = d["tx_c"].pct_change() * 100.0
    d["tx_ma20"] = d["tx_c"].rolling(20).mean()
    d["tx_dist20"] = (d["tx_c"] / d["tx_ma20"] - 1.0) * 100.0
    d["tx_rv20"] = d["tx_ret1"].rolling(20).std() * np.sqrt(242.0)
    d["tx_rv5"] = d["tx_ret1"].rolling(5).std() * np.sqrt(242.0)
    d["vol_mult"] = (15.0 / d["tx_rv20"].replace(0, np.nan)).clip(0.5, 2.0).fillna(1.0)
    return d

def run_ml_prob_gates(tx_d: pd.DataFrame):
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
    df = df.join(tx_d[["tx_c", "tx_ma20", "tx_ret1", "tx_dist20", "tx_rv20", "vol_mult"]], on="date")

    feat_cols = [
        "ret_1d", "intra_ret", "close_pos", "upper_wick", "range_pct",
        "ret_3d", "ret_5d", "ret_20d", "dist_ma5", "dist_ma20", "dist_h20",
        "vol_r5", "vol_r20", "log_turn", "cs_ret_rk", "cs_turn_rk", "cs_pos_rk",
        "tx_ret1", "tx_dist20", "tx_rv20",
    ]
    df = df.dropna(subset=feat_cols + ["on_gross", "turn_ma20", "tx_ma20"]).copy()
    df["label"] = (df["on_gross"] > 0.25).astype(int)

    all_dates = sorted(df["date"].unique())
    start_eval = max("2022-01-01", all_dates[min(120, len(all_dates) // 4)])
    eval_dates = [d for d in all_dates if d >= start_eval]

    results = {}
    for pool_key, mask_fn in [
        ("M1 流動池(≥5億)", lambda x: (x["turn_ma20"] >= 5.0) | (x["turn_e8"] >= 5.0)),
        ("M2 強勢未鎖(漲2~8.5%+收高)", lambda x: ((x["turn_ma20"] >= 3.0) | (x["turn_e8"] >= 3.0)) & x["ret_1d"].between(2.0, 8.5) & (x["close_pos"] >= 0.70)),
    ]:
        sub = df[mask_fn(df)].copy()
        preds = []
        for i in range(0, len(eval_dates), 60):
            d0 = eval_dates[i]
            d1 = eval_dates[min(i + 60, len(eval_dates) - 1)]
            tr = sub[sub["date"] < d0]
            if len(tr) < 300:
                tr = df[df["date"] < d0]
            te = sub[(sub["date"] >= d0) & (sub["date"] <= d1) & (sub["tx_c"] > sub["tx_ma20"])].copy()
            if len(tr) < 200 or len(te) == 0:
                continue
            clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, min_samples_leaf=50, learning_rate=0.05, random_state=42)
            clf.fit(tr[feat_cols], tr["label"])
            te["prob"] = clf.predict_proba(te[feat_cols])[:, 1]
            preds.append(te[["date", "code", "prob", "on_gross", "vol_mult"]])

        pdf = pd.concat(preds, ignore_index=True)
        day_top1_p = pdf.groupby("date")["prob"].max().reindex(eval_dates)
        roll_p70 = day_top1_p.expanding(min_periods=30).quantile(0.70).shift(1).fillna(0.65)
        roll_p85 = day_top1_p.expanding(min_periods=30).quantile(0.85).shift(1).fillna(0.70)

        configs = [
            ("基準 Top-3 (無門檻)", 3, 0.0, None, False),
            ("濃縮 Top-2 (P≥0.62)", 2, 0.62, None, False),
            ("高信心 Top-2 (P≥滾動P70)", 2, 0.0, roll_p70, False),
            ("極精選 Top-1 (P≥滾動P85)", 1, 0.0, roll_p85, False),
            ("高信心 Top-2 ＋ 15%波動調倉", 2, 0.0, roll_p70, True),
        ]
        pool_rows = []
        for cname, topk, abs_thr, dyn_series, use_vol in configs:
            s25, s35 = pd.Series(0.0, index=eval_dates), pd.Series(0.0, index=eval_dates)
            p_vals = []
            for dt, grp in pdf.groupby("date"):
                thr = float(dyn_series.loc[dt]) if dyn_series is not None else abs_thr
                cand = grp[grp["prob"] >= thr].nlargest(topk, "prob")
                if len(cand) == 0:
                    continue
                mult = float(cand["vol_mult"].iloc[0]) if use_vol else 1.0
                g_mean = float(cand["on_gross"].mean())
                s25.loc[dt] = (g_mean - 0.25) * mult
                s35.loc[dt] = (g_mean - 0.35) * mult
                p_vals.append(float(cand["prob"].mean()))
            m25, m35 = calc_metrics(s25), calc_metrics(s35)
            mp = float(np.mean(p_vals)) if p_vals else 0.0
            pool_rows.append(
                f"• {cname} ({m25['n']}日, 均P={mp:.2f})\n"
                f"  └ 扣0.25%: <b>{m25['cum']:+.1f}%</b> (PF {m25['pf']:.2f}/勝{m25['wr']}%/MDD {m25['mdd']:.1f}%)"
                f"｜扣0.35%: <b>{m35['cum']:+.1f}%</b> (PF {m35['pf']:.2f})"
            )
        results[pool_key] = pool_rows
    return results

def bs_price(S, K, T, r, sigma, is_call=True):
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if is_call else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    ncdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    if is_call:
        return S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d2)
    return K * math.exp(-r * T) * ncdf(-d2) - S * ncdf(-d1)

def run_vrp_weekly_sim(tx_d: pd.DataFrame):
    d = tx_d[tx_d.index >= "2022-01-01"].dropna(subset=["tx_rv20", "tx_rv5"]).copy()
    d["dt"] = pd.to_datetime(d.index)
    d["iso_yw"] = d["dt"].dt.strftime("%G-%V")
    d["wed_dist"] = (d["dt"].dt.weekday - 2).abs()
    weds = d.sort_values(["iso_yw", "wed_dist", "dt"]).groupby("iso_yw").first().sort_values("dt")
    wed_dates = [dt.strftime("%Y-%m-%d") for dt in weds["dt"]]

    r_naked, r_spread, r_hedged = [], [], []
    for i in range(len(wed_dates) - 1):
        d0, d1 = wed_dates[i], wed_dates[i + 1]
        S0, S1 = float(d.loc[d0, "tx_c"]), float(d.loc[d1, "tx_c"])
        path = d.loc[d0:d1].iloc[1:]
        if len(path) == 0:
            continue
        T = max(len(path), 1) / 242.0
        base_iv = max(float(d.loc[d0, "tx_rv20"]) * 1.18, float(d.loc[d0, "tx_rv5"]) * 1.10, 11.5) / 100.0
        iv_c, iv_p = base_iv, base_iv + 0.025
        Kc_s, Kp_s, Kc_l, Kp_l = S0 * 1.03, S0 * 0.97, S0 * 1.05, S0 * 0.95

        c_short = bs_price(S0, Kc_s, T, 0.015, iv_c, True)
        p_short = bs_price(S0, Kp_s, T, 0.015, iv_p, False)
        c_long = bs_price(S0, Kc_l, T, 0.015, iv_c + 0.01, True)
        p_long = bs_price(S0, Kp_l, T, 0.015, iv_p + 0.02, False)

        prem_naked = (c_short + p_short) / S0 * 100.0 - 0.04
        pay_naked = (max(0.0, S1 - Kc_s) + max(0.0, Kp_s - S1)) / S0 * 100.0
        r_naked.append(prem_naked - pay_naked)

        prem_sp = (c_short - c_long + p_short - p_long) / S0 * 100.0 - 0.07
        pay_sp = max(0.0, S1 - Kc_s) - max(0.0, S1 - Kc_l) + max(0.0, Kp_s - S1) - max(0.0, Kp_l - S1)
        r_spread.append(prem_sp - pay_sp / S0 * 100.0)

        up_trig, dn_trig = S0 * 1.022, S0 * 0.978
        hedge_pnl = 0.0
        for _, row in path.iterrows():
            if float(row["tx_h"]) >= up_trig:
                hedge_pnl = 0.6 * ((S1 - up_trig) / S0 * 100.0 - 0.03); break
            if float(row["tx_l"]) <= dn_trig:
                hedge_pnl = 0.6 * ((dn_trig - S1) / S0 * 100.0 - 0.03); break
        r_hedged.append(prem_naked - pay_naked + hedge_pnl)

    return {
        "naked": calc_metrics(pd.Series(r_naked), periods_per_year=50.0),
        "spread": calc_metrics(pd.Series(r_spread), periods_per_year=50.0),
        "hedged": calc_metrics(pd.Series(r_hedged), periods_per_year=50.0),
    }

def main():
    tx_d = load_tx_daily()
    ml_res = run_ml_prob_gates(tx_d)
    vrp_res = run_vrp_weekly_sim(tx_d)

    def fv(m):
        return (
            f"累計 <b>{m['cum']:+.1f}%</b>｜Sharpe <b>{m['sharpe']:.2f}</b>｜"
            f"PF {m['pf']:.2f}｜MDD <b>{m['mdd']:.1f}%</b>｜週勝率 {m['wr']:.1f}% ({m['n']}週)"
        )

    lines = [
        "🧠 <b>M1/M2 高信心門檻壓測 ＋ 框架⑤ 週選 VRP 結構模擬 (2022~2026)</b>",
        "━━━━━━━━━━━━━━",
    ]
    for pool_name, rows in ml_res.items():
        lines.append(f"<b>📌 {pool_name}｜TX&gt;MA20 滾動重訓</b>")
        lines.extend(rows)
        lines.append("")

    lines.extend([
        "<b>📌 框架⑤：台指週選 VRP 賣方結構壓測 (BS×歷史RV溢價校準｜1倍名目本金基準)</b>",
        f"• 裸賣價外3%雙邊(無保護)：{fv(vrp_res['naked'])}",
        f"• 結構A 價外3%/5%價差單鎖損：{fv(vrp_res['spread'])}",
        f"• 結構B 雙賣＋破±2.2%微台對沖：{fv(vrp_res['hedged'])}",
        "<i>註：框架⑤為基於5年真實台指路徑與BS模型校準之結構壓測，驗證無誤後可再匯入期交所TXO實際結算檔複驗。</i>",
    ])
    report = "\n".join(lines)
    print(report)
    send_tg_safe(report)

if __name__ == "__main__":
    main()
