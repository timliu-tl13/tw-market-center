import glob, os, re, warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def send_tg_safe(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID: return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text[:3800], "parse_mode": "HTML"}, timeout=15)
    if r.status_code != 200:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": re.sub(r"<[^>]+>", "", text)[:3800]}, timeout=15)

def pf_val(arr):
    a = np.asarray(arr, dtype=float); a = a[a != 0]
    if len(a) == 0: return 0.0
    gp, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
    return gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)

def mdd_val(arr):
    eq = np.cumsum(np.asarray(arr, dtype=float))
    if len(eq) == 0: return 0.0
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    return float((pk - eq).max())

def extract_morning_bars(pattern, ref_pc):
    rows = []
    for fp in sorted(glob.glob(pattern, recursive=True)):
        try: df = pd.read_parquet(fp)
        except Exception: continue
        if df.empty: continue
        cc = next((c for c in ("code", "stock_id", "symbol") if c in df.columns), None)
        if cc is None:
            fn = os.path.splitext(os.path.basename(fp))[0]
            if re.fullmatch(r"[1-9]\d{3}", fn):
                df["code"] = fn; cc = "code"
            else: continue
        dc = next((c for c in ("date", "dt", "Date") if c in df.columns), None)
        tc = next((c for c in ("time", "datetime", "ts", "timestamp", "Time") if c in df.columns), None)
        oc = next((c for c in ("open", "Open", "o") if c in df.columns), None)
        clc = next((c for c in ("close", "Close", "c") if c in df.columns), None)
        if not (oc and clc): continue
        df["code"] = df[cc].astype(str).str.strip()
        df = df[df["code"].str.match(r"^[1-9]\d{3}$")].copy()
        if dc and tc:
            df["date"] = pd.to_datetime(df[dc]).dt.strftime("%Y-%m-%d")
            df["t5"] = df[tc].astype(str).str[-8:].str.slice(0, 5)
        elif tc or dc:
            dts = pd.to_datetime(df[tc or dc])
            df["date"], df["t5"] = dts.dt.strftime("%Y-%m-%d"), dts.dt.strftime("%H:%M")
        elif isinstance(df.index, pd.DatetimeIndex):
            df["date"], df["t5"] = df.index.strftime("%Y-%m-%d"), df.index.strftime("%H:%M")
        else: continue
        sub = df[(df["date"] >= "2022-01-01") & (df["t5"] >= "09:00") & (df["t5"] <= "09:30")][["code", "date", "t5", oc, clc]].copy()
        if sub.empty: continue
        sub.rename(columns={oc: "o", clc: "c"}, inplace=True)
        sub["o"] = pd.to_numeric(sub["o"], errors="coerce")
        sub["c"] = pd.to_numeric(sub["c"], errors="coerce")
        rows.append(sub.dropna())
    if not rows: return pd.DataFrame()
    all_m = pd.concat(rows, ignore_index=True).sort_values(["date", "code", "t5"]).drop_duplicates(["date", "code", "t5"], keep="last")
    all_m = all_m.join(ref_pc, on=["code", "date"]).dropna(subset=["prev_c"])
    g = all_m.groupby(["date", "code"])
    agg = g.agg(o900=("o", "first"), c930=("c", "last"), prev_c=("prev_c", "first"), tma=("prev_tma20", "first")).reset_index()
    agg["ret_930"] = (agg["c930"] / agg["prev_c"] - 1.0) * 100.0
    agg["red_930"] = agg["c930"] < agg["o900"]
    tsmc = agg[agg["code"] == "2330"].set_index("date")["ret_930"].rename("tsmc_930")
    oth = agg[(agg["code"] != "2330") & (agg["tma"] >= 2.0)]
    b = oth.groupby("date").agg(n_st=("code", "count"), ew_930=("ret_930", "mean"),
                                up_r=("ret_930", lambda x: float((x > 0).mean())),
                                red_r=("red_930", lambda x: float(x.mean())))
    res = b.join(tsmc, how="inner").query("n_st >= 15")
    res["div_930"] = res["tsmc_930"] - res["ew_930"]
    return res

def build_div_pack():
    st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "close", "Trading_money"])
    st["code"] = st["code"].astype(str).str.strip()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    st["close"] = pd.to_numeric(st["close"], errors="coerce")
    st["Trading_money"] = pd.to_numeric(st["Trading_money"], errors="coerce")
    st = st.dropna().sort_values(["code", "date"]).drop_duplicates(["code", "date"])
    g = st.groupby("code", group_keys=False)
    st["prev_c"] = g["close"].shift(1)
    st["prev_tma20"] = (st["Trading_money"] / 1e8).groupby(st["code"]).transform(lambda x: x.rolling(20, min_periods=10).mean().shift(1))
    ref_pc = st[st["date"] >= "2022-01-01"].set_index(["code", "date"])[["prev_c", "prev_tma20"]]

    br = extract_morning_bars("data/kbar5m/**/*.parquet", ref_pc)
    src = "kbar5m"
    if len(br) < 200:
        br2 = extract_morning_bars("data/stock_5m/**/*.parquet", ref_pc)
        if len(br2) > len(br):
            br, src = br2, "stock_5m"

    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "open", "max", "min", "close", "volume"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close", "volume"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    day = tx[(tx["date"] >= "2022-01-01") & (tx["t5"] >= "08:45") & (tx["t5"] <= "13:30")].dropna(subset=["close"])
    day = day.sort_values(["date", "t5", "volume"]).drop_duplicates(["date", "t5"], keep="last")

    pack = []
    for dt, gd in day.groupby("date"):
        if dt not in br.index: continue
        pre = gd[gd["t5"] <= "09:30"]
        aft = gd[(gd["t5"] > "09:30") & (gd["t5"] <= "13:25")]
        if len(pre) < 15 or len(aft) < 30: continue
        row = br.loc[dt]
        pack.append({
            "date": dt, "is_wed": pd.Timestamp(dt).weekday() == 2,
            "tsmc": float(row["tsmc_930"]), "up_r": float(row["up_r"]),
            "red_r": float(row["red_r"]), "div": float(row["div_930"]),
            "px930": float(pre["close"].iloc[-1]), "lo915": float(pre[pre["t5"] <= "09:15"]["min"].min()),
            "t5": aft["t5"].to_numpy(), "hi": aft["max"].to_numpy(float), "cl": aft["close"].to_numpy(float),
        })
    return pack, src

def sim_div(pack, mode="bd1", div_thr=1.0, sl=0.65, cost=0.03):
    rets = []
    for p in pack:
        if mode == "bd4" and p["is_wed"]:
            rets.append(0.0); continue
        if mode in ("bd1", "bd4"):
            cond = (p["tsmc"] >= 0.20) and (p["up_r"] <= 0.38) and (p["div"] >= div_thr - 0.3)
        elif mode == "bd2":
            cond = (p["tsmc"] >= 0.20) and (p["div"] >= div_thr) and (p["red_r"] >= 0.60)
        elif mode == "bd3":
            cond = (p["tsmc"] >= 0.10) and (p["div"] >= div_thr - 0.2) and (p["red_r"] >= 0.55)
        else:
            cond = True
        if not cond:
            rets.append(0.0); continue

        if mode == "bd3":
            hits = np.where((p["t5"] <= "11:00") & (p["cl"] < p["lo915"]))[0]
            if len(hits) == 0 or int(hits[0]) + 1 >= len(p["cl"]):
                rets.append(0.0); continue
            i0 = int(hits[0]); ep = p["cl"][i0]; aft_hi = p["hi"][i0 + 1:]
        else:
            ep = p["px930"]; aft_hi = p["hi"]

        if aft_hi.max() >= ep * (1.0 + sl / 100.0):
            rets.append(-sl - cost)
        else:
            rets.append((ep - p["cl"][-1]) / ep * 100.0 - cost)
    return np.asarray(rets, dtype=float)

def main():
    pack, src = build_div_pack()
    n = len(pack); lev = 0.45
    pool = sim_div(pack, mode="all", cost=0.03) * lev
    rng = np.random.default_rng(42)
    lines = [
        f"⚖️ <b>方向3：09:30「拉積盤廣度背離空單」實證 (來源:{src} {n}日｜2口微台｜扣0.03%)</b>",
        "━━━━━━━━━━━━━━",
    ]
    best = None
    for lbl, m in [
        ("BD1 台積紅盤(≥+0.2%)×廣度偏弱(上漲≤38%)空", "bd1"),
        ("BD2 強拉積背離(台積-等權≥1%)×個股黑K≥60%空", "bd2"),
        ("BD3 拉積背離 ＋ 台指跌破09:15早盤低確認空", "bd3"),
        ("BD4 台積紅盤×廣度背離空 (週三休兵版)", "bd4"),
    ]:
        r = sim_div(pack, mode=m, div_thr=1.0, sl=0.65, cost=0.03) * lev
        sp = int(n * 0.6)
        is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
        th = [float(x.sum()) for x in np.array_split(r, 3)]
        g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
        act = r[r != 0]; k = len(act)
        if k < 12:
            lines.append(f"• <b>{lbl}</b> ➔ 樣本不足 ({k}日)")
            continue
        tk = max(1, int(np.ceil(k * 0.05)))
        nt_pf = pf_val(np.sort(act)[:-tk])
        hc_pf = pf_val(sim_div(pack, mode=m, div_thr=1.0, sl=0.65, cost=0.06) * lev)
        g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
        gpfs = [pf_val(sim_div(pack, mode=m, div_thr=dv, sl=sl, cost=0.03)) for dv in (0.8, 1.0, 1.2) for sl in (0.55, 0.65, 0.80)]
        g3 = all(x > 1.0 for x in gpfs) and (float(np.median(gpfs)) >= 1.15)
        pval = float((np.array([rng.choice(pool, size=k, replace=False).sum() for _ in range(5000)]) >= float(r.sum())).mean())
        g4 = pval <= 0.05
        nb = int(np.ceil(n / 10))
        mdds, sums = [], []
        for _ in range(5000):
            idx = np.concatenate([np.arange(s, s + 10) % n for s in rng.integers(0, n, size=nb)])[:n]
            mdds.append(mdd_val(r[idx])); sums.append(float(r[idx].sum()))
        mc95 = float(np.percentile(mdds, 95)); pos_r = float((np.array(sums) > 0).mean() * 100.0)
        g5 = (mc95 <= 8.0) and (pos_r >= 90.0)
        sc = sum([g1, g2, g3, g4, g5])
        sh = (float(r.mean()) / float(r.std()) * np.sqrt(242.0)) if float(r.std()) > 0 else 0.0
        lines.append(
            f"• <b>{lbl}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 淨值 <b>{float(r.sum()):+.1f}%</b> (PF {pf_val(r):.2f}, OOS PF {oos_pf:.2f})｜Sharpe {sh:.2f}｜"
            f"勝 {float((act>0).mean()*100):.1f}%｜p={pval:.4f}｜MC95 {mc95:.2f}% ({k}日)"
        )
        if best is None or (sc, sh) > (best[0], best[1]):
            best = (sc, sh, lbl, (g1, g2, g3, g4, g5), is_s, oos_s, nt_pf, float(np.median(gpfs)), pval, mc95, pos_r)
    if best:
        sc, _, bl, (g1, g2, g3, g4, g5), is_s, oos_s, nt_pf, mpf, pv, mc95, pos_r = best
        lines.extend([
            "", f"🏆 <b>優選【{bl}】({sc}/5 關)</b>",
            f"• G1:{'✅' if g1 else '❌'} IS {is_s:+.1f}%/OOS {oos_s:+.1f}%｜G2:{'✅' if g2 else '❌'} 去極端PF {nt_pf:.2f}｜G3:{'✅' if g3 else '❌'} 中位PF {mpf:.2f}",
            f"• G4:{'✅' if g4 else '❌'} p={pv:.4f}｜G5:{'✅' if g5 else '❌'} MC95 {mc95:.2f}% / 正路徑 {pos_r:.1f}%",
        ])
    rep = "\n".join(lines); print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
