import os, re, warnings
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

def build_night_sessions():
    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "open", "max", "min", "close", "volume"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close", "volume"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    tx = tx.dropna(subset=["open", "max", "min", "close"]).query("close > 0")
    tx["ts"] = pd.to_datetime(tx["date"] + " " + tx["t5"])
    tx = tx.sort_values(["ts", "volume"]).drop_duplicates("ts", keep="last")
    tx["hm"] = tx["ts"].dt.hour * 100 + tx["ts"].dt.minute

    # 日盤收盤統計 (T日13:45已確立，對T日15:00夜盤零偷看)
    day = tx[(tx["hm"] >= 845) & (tx["hm"] <= 1345)]
    dstat = day.groupby("date")["close"].last().sort_index().to_frame("tx_c")
    dstat["ma20"] = dstat["tx_c"].rolling(20).mean()
    dstat["is_bear"] = dstat["tx_c"] < dstat["ma20"]
    dstat["day_ret"] = dstat["tx_c"].pct_change() * 100.0
    if os.path.exists("data/txo_features_5y.parquet"):
        txo = pd.read_parquet("data/txo_features_5y.parquet")
        txo["date"] = pd.to_datetime(txo["date"]).dt.strftime("%Y-%m-%d")
        dstat = dstat.join(txo.drop_duplicates("date").set_index("date")[["txo_vix", "txo_vix_chg"]], how="left")
    else:
        dstat["txo_vix"], dstat["txo_vix_chg"] = 20.0, 0.0

    night = tx[(tx["hm"] >= 1500) | (tx["hm"] <= 500)].copy()
    gap_h = night["ts"].diff().dt.total_seconds().div(3600.0).fillna(99.0)
    night["sid"] = (gap_h > 4.0).cumsum()

    sessions = []
    for _, g in night.groupby("sid"):
        if g["hm"].iloc[0] < 1500: continue
        sd = g["date"].iloc[0]
        if sd < "2022-01-01" or sd not in dstat.index: continue
        eu = g[(g["hm"] >= 1500) & (g["hm"] < 2130)]
        us_all = g[(g["hm"] >= 2130) | (g["hm"] <= 445)]
        if len(eu) < 30 or len(us_all) < 30: continue
        us30 = g[(g["hm"] >= 2130) & (g["hm"] < 2200)]
        st = dstat.loc[sd]
        sessions.append({
            "date": sd, "is_bear": bool(st["is_bear"]),
            "vix_up": bool(pd.notna(st["txo_vix_chg"]) and float(st["txo_vix_chg"]) > 0),
            "day_red": bool(pd.notna(st["day_ret"]) and float(st["day_ret"]) < -0.5),
            "o15": float(eu["open"].iloc[0]), "eu_lo": float(eu["min"].min()),
            "us30_lo": float(us30["min"].min()) if not us30.empty else float(eu["min"].min()),
            "us_df": us_all[["hm", "max", "min", "close"]].reset_index(drop=True),
        })
    return sessions

def sim_night(sessions, mode="u1", sl=0.60, drop_thr=-0.50, cost=0.03):
    rets = []
    for s in sessions:
        df = s["us_df"]
        hm = df["hm"].to_numpy()
        cl = df["close"].to_numpy(float)
        hi = df["max"].to_numpy(float)
        if mode == "u3" and not (s["is_bear"] or s["vix_up"]):
            rets.append(0.0); continue
        if mode == "u2":
            trig_px = min(s["eu_lo"], s["us30_lo"])
            win = (hm >= 2200) & (hm <= 2330)
        elif mode == "u4":
            trig_px = min(s["eu_lo"], s["o15"] * (1.0 + drop_thr / 100.0))
            win = (hm >= 2130) & (hm <= 2330)
        else:
            trig_px = s["eu_lo"]
            win = (hm >= 2130) & (hm <= 2330)
        hits = np.where(win & (cl < trig_px))[0]
        if len(hits) == 0:
            rets.append(0.0); continue
        i0 = int(hits[0])
        ep = cl[i0]
        aft_hi = hi[i0 + 1:]
        if len(aft_hi) == 0:
            rets.append(0.0); continue
        sl_px = ep * (1.0 + sl / 100.0)
        if aft_hi.max() >= sl_px:
            rets.append(-sl - cost)
        else:
            rets.append((ep - cl[-1]) / ep * 100.0 - cost)
    return np.asarray(rets, dtype=float)

def audit_5g(sessions, mode, lev=0.45):
    base = sim_night(sessions, mode=mode, sl=0.60, drop_thr=-0.50, cost=0.03)
    r = base * lev
    n = len(r)
    sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
    act = r[r != 0]
    if len(act) < 20: return 0, r, (False,)*5, {"n": len(act)}
    tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(sim_night(sessions, mode=mode, sl=0.60, drop_thr=-0.50, cost=0.06) * lev)
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
    gpfs = [pf_val(sim_night(sessions, mode=mode, sl=s, drop_thr=d, cost=0.03))
            for s in (0.50, 0.60, 0.75) for d in (-0.35, -0.50, -0.65)]
    g3 = all(p > 1.0 for p in gpfs) and (float(np.median(gpfs)) >= 1.15)
    # G4: 全體夜盤 21:30 盲空池置換
    pool = np.array([(s["us_df"]["close"].iloc[0] - s["us_df"]["close"].iloc[-1]) / s["us_df"]["close"].iloc[0] * 100.0 - 0.03 for s in sessions]) * lev
    rng = np.random.default_rng(42)
    k = int((r != 0).sum())
    pval = float((np.array([rng.choice(pool, size=k, replace=False).sum() for _ in range(5000)]) >= float(r.sum())).mean())
    g4 = pval <= 0.05
    nb = int(np.ceil(n / 10))
    mdds, sums = [], []
    for _ in range(5000):
        idx = np.concatenate([np.arange(s, s + 10) % n for s in rng.integers(0, n, size=nb)])[:n]
        mdds.append(mdd_val(r[idx])); sums.append(float(r[idx].sum()))
    mc95, mc99 = float(np.percentile(mdds, 95)), float(np.percentile(mdds, 99))
    pos_r = float((np.array(sums) > 0).mean() * 100.0)
    p05 = float(np.percentile([pf_val(act * (1.0 + rng.normal(0, 0.08, size=len(act)))) for _ in range(300)], 5))
    g5 = (mc95 <= 8.0) and (mc99 <= 12.0) and (pos_r >= 90.0) and (p05 >= 1.05)
    inf = {"is": is_s, "oos": oos_s, "oos_pf": oos_pf, "th": th, "nt_pf": nt_pf, "hc_pf": hc_pf,
           "med_pf": float(np.median(gpfs)), "all_pos": all(p > 1 for p in gpfs), "p": pval,
           "mc95": mc95, "mc99": mc99, "pos": pos_r, "n": k, "pf": pf_val(r), "wr": float((act > 0).mean() * 100)}
    return sum([g1, g2, g3, g4, g5]), r, (g1, g2, g3, g4, g5), inf

def main():
    sessions = build_night_sessions()
    lines = [
        f"🌙 <b>A. 夜盤美股時段避險空單 5年實證 (100萬×2口微台｜扣0.03%｜{len(sessions)}夜)</b>",
        "━━━━━━━━━━━━━━",
    ]
    best = None
    for lbl, m in [
        ("U1 美盤(21:30~23:30)跌破歐盤低點空", "u1"),
        ("U2 美盤(22:00~23:30)破歐盤＋美盤30m雙低空", "u2"),
        ("U3 歐盤破底空 ＋ 空頭/VIX升溫避險濾網", "u3"),
        ("U4 歐盤破底 ＋ 距15:00跌逾-0.5%確認空", "u4"),
    ]:
        sc, r, flg, inf = audit_5g(sessions, m)
        sh = (float(r.mean()) / float(r.std()) * np.sqrt(242.0)) if float(r.std()) > 0 else 0.0
        lines.append(
            f"• <b>{lbl}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 5年淨值 <b>{float(r.sum()):+.1f}%</b> (PF {inf.get('pf',0):.2f}, OOS PF {inf.get('oos_pf',0):.2f})｜"
            f"Sharpe {sh:.2f}｜勝 {inf.get('wr',0):.1f}%｜p={inf.get('p',1):.4f}｜MC95 {inf.get('mc95',0):.2f}% ({inf.get('n',0)}夜)"
        )
        if best is None or (sc, sh) > (best[0], best[4]):
            best = (sc, lbl, flg, inf, sh)
    sc, blbl, (g1, g2, g3, g4, g5), inf, _ = best
    lines.extend([
        "", f"🏆 <b>優選【{blbl}】({sc}/5 關)</b>",
        f"• G1:{'✅' if g1 else '❌'} IS {inf['is']:+.1f}%/OOS {inf['oos']:+.1f}%｜G2:{'✅' if g2 else '❌'} 去極端PF {inf['nt_pf']:.2f}｜G3:{'✅' if g3 else '❌'} 中位PF {inf['med_pf']:.2f}",
        f"• G4:{'✅' if g4 else '❌'} p={inf['p']:.4f}｜G5:{'✅' if g5 else '❌'} MC95 {inf['mc95']:.2f}% / 正路徑 {inf['pos']:.1f}%",
    ])
    rep = "\n".join(lines)
    print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
