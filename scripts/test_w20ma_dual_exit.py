import os, re, warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
STOCK_5Y_PATH = "data/stock_5y_cache.parquet"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def send_tg_safe(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID: return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text[:3800], "parse_mode": "HTML"}, timeout=15)
    if r.status_code != 200:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": re.sub(r"<[^>]+>", "", text)[:3800]}, timeout=15)

def build_weekly_data():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"])
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:45")].dropna(subset=["close"])
    tx_d = day.groupby("date")["close"].last().sort_index()
    tx_w = tx_d.resample("W-FRI").last().dropna().to_frame("tx_c")
    tx_w["tx_w20"] = tx_w["tx_c"].rolling(20).mean()
    tx_w["tx_abv"] = tx_w["tx_c"] >= tx_w["tx_w20"]
    tx_w["yw"] = tx_w.index.to_period("W-FRI")
    tx_map = tx_w.set_index("yw")[["tx_abv", "tx_c"]]

    st = pd.read_parquet(STOCK_5Y_PATH)
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].str.match(r"^[1-9]\d{3}$")].copy()
    st["date"] = pd.to_datetime(st["date"])
    for c in ("open", "close", "Trading_money"): st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna(subset=["open", "close", "Trading_money"]).query("open>0 and close>0").sort_values(["code", "date"])
    st["tma20"] = st.groupby("code")["Trading_money"].transform(lambda x: (x / 1e8).rolling(20, min_periods=10).mean())
    st["yw"] = st["date"].dt.to_period("W-FRI")

    w = st.groupby(["code", "yw"], as_index=False).agg(
        w_open=("open", "first"), w_close=("close", "last"), tma20=("tma20", "last")
    ).sort_values(["code", "yw"])
    g = w.groupby("code", group_keys=False)
    w["w20"] = g["w_close"].transform(lambda x: x.rolling(20).mean())
    w["prev_c"] = g["w_close"].shift(1)
    w["prev_w20"] = g["w20"].shift(1)
    w["next_open"] = g["w_open"].shift(-1)
    w["cross_up"] = (w["w_close"] > w["w20"]) & (w["prev_c"] <= w["prev_w20"])
    w["st_abv"] = w["w_close"] >= w["w20"]
    w = w.join(tx_map, on="yw").dropna(subset=["w20", "next_open", "tx_abv"])
    w = w[w["yw"] >= pd.Period("2022-01-01", freq="W-FRI")].copy()
    return w, tx_w[tx_w["yw"] >= pd.Period("2022-01-01", freq="W-FRI")]

def sim_portfolio(w, mode="single", slots=5, cost=0.45):
    weeks = sorted(w["yw"].unique())
    by_w = {k: g for k, g in w.groupby("yw")}
    pos = {}  # code -> {"ep": float, "hold": int}
    trades, eq_rets = [], []

    for yw in weeks:
        df = by_w[yw]
        idx_df = df.set_index("code")
        wk_pnl = 0.0
        to_close = []
        for code, info in pos.items():
            if code not in idx_df.index:
                continue
            row = idx_df.loc[code]
            info["hold"] += 1
            st_brk = not bool(row["st_abv"])
            tx_brk = not bool(row["tx_abv"])
            dd_pct = (float(row["w_close"]) / info["ep"] - 1.0) * 100.0
            exit_now = False
            if mode == "single" and st_brk:
                exit_now = True
            elif mode in ("dual", "dual_tx_in") and st_brk and tx_brk:
                exit_now = True
            elif mode == "dual_sl" and ((st_brk and tx_brk) or dd_pct <= -18.0):
                exit_now = True
            if exit_now:
                ex_px = float(row["next_open"])
                ret = (ex_px / info["ep"] - 1.0) * 100.0 - cost
                trades.append((ret, info["hold"]))
                wk_pnl += ret / slots
                to_close.append(code)
        for c in to_close:
            del pos[c]

        # 新進場補槽 (週收盤首度站上週20 & 均量>=3億，依均量排序補滿5槽)
        free = slots - len(pos)
        if free > 0:
            cand = df[df["cross_up"] & (df["tma20"] >= 3.0) & (~df["code"].isin(pos.keys()))]
            if mode == "dual_tx_in":
                cand = cand[cand["tx_abv"]]
            cand = cand.sort_values("tma20", ascending=False).head(free)
            for _, row in cand.iterrows():
                pos[row["code"]] = {"ep": float(row["next_open"]), "hold": 0}
        eq_rets.append(wk_pnl)

    # 期末以最後一週收盤價結算未平倉
    last_df = by_w[weeks[-1]].set_index("code")
    for code, info in pos.items():
        if code in last_df.index:
            ret = (float(last_df.loc[code, "w_close"]) / info["ep"] - 1.0) * 100.0 - cost
            trades.append((ret, info["hold"]))
            eq_rets[-1] += ret / slots

    tr_r = np.array([t[0] for t in trades], dtype=float)
    tr_h = np.array([t[1] for t in trades], dtype=float)
    eq = np.cumsum(eq_rets)
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    mdd = float((pk - eq).max()) if len(eq) else 0.0
    gp, gl = float(tr_r[tr_r > 0].sum()), float(-tr_r[tr_r < 0].sum())
    pf = gp / gl if gl > 0 else 9.99
    wr = float((tr_r > 0).mean() * 100.0) if len(tr_r) else 0.0
    worst = float(tr_r.min()) if len(tr_r) else 0.0
    return {
        "n": len(tr_r), "cum": round(float(eq[-1]), 1), "mdd": round(mdd, 1),
        "pf": round(pf, 2), "wr": round(wr, 1), "avg": round(float(tr_r.mean()), 2),
        "hold": round(float(tr_h.mean()), 1), "worst": round(worst, 1),
    }

def main():
    w, tx_w = build_weekly_data()
    tx_bh = (float(tx_w["tx_c"].iloc[-1]) / float(tx_w["tx_c"].iloc[0]) - 1.0) * 100.0
    lines = [
        "📈 <b>週20均線「大盤＋個股雙跌破出場」5年實證 (2022~2026｜5槽×20萬｜扣0.45%)</b>",
        "━━━━━━━━━━━━━━",
        f"• 基準對照：同期台指大盤買進持有 <b>{tx_bh:+.1f}%</b>",
        "",
    ]
    for label, m in [
        ("A. 傳統只看「個股破週20」出場", "single"),
        ("B. 原文「大盤＋個股雙跌破」出場", "dual"),
        ("C. 雙跌破 ＋ 防個股暴雷(-18%硬停損)", "dual_sl"),
        ("D. 大盤站上週20才買 ＋ 雙跌破出場", "dual_tx_in"),
    ]:
        r = sim_portfolio(w, mode=m)
        lines.append(
            f"• <b>{label}</b>\n"
            f"  └ 5槽累計 <b>{r['cum']:+.1f}%</b>｜MDD <b>{r['mdd']:.1f}%</b>｜PF <b>{r['pf']:.2f}</b>｜"
            f"勝 {r['wr']:.1f}% ({r['n']}筆, 均{r['avg']:+.1f}%, 均抱{r['hold']}週, 最慘單筆 {r['worst']:+.1f}%)"
        )
    rep = "\n".join(lines)
    print(rep)
    send_tg_safe(rep)

if __name__ == "__main__":
    main()
