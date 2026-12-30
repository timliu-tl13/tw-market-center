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

def build_day_pack():
    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "open", "max", "min", "close", "volume"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close", "volume"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    tx = tx.dropna(subset=["open", "max", "min", "close"]).query("close > 0")
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:30")].sort_values(["date", "t5", "volume"]).drop_duplicates(["date", "t5"], keep="last")

    d = day.groupby("date").agg(o=("open", "first"), h=("max", "max"), l=("min", "min"), c=("close", "last")).sort_index()
    d["ret1"] = d["c"].pct_change() * 100.0
    d["prev_rv20"] = (d["ret1"].rolling(20).std() * np.sqrt(242.0)).shift(1)
    d["rng_pct"] = (d["h"] - d["l"]) / d["c"] * 100.0
    d["prev_nr5"] = (d["rng_pct"] <= d["rng_pct"].rolling(5).min() * 1.001).shift(1).fillna(False)
    d["prev_bull20"] = (d["c"] > d["c"].rolling(20).mean()).shift(1).fillna(False)

    pack = []
    for dt, g in day.groupby("date"):
        if dt < "2022-01-01" or dt not in d.index or pd.isna(d.loc[dt, "prev_rv20"]): continue
        orb = g[g["t5"] <= "09:15"]
        aft = g[(g["t5"] > "09:15") & (g["t5"] <= "13:25")]
        if len(orb) < 10 or len(aft) < 30: continue
        hi30, lo30, o845 = float(orb["max"].max()), float(orb["min"].min()), float(orb["open"].iloc[0])
        st = d.loc[dt]
        pack.append({
            "date": dt, "rv20": float(st["prev_rv20"]), "nr5": bool(st["prev_nr5"]),
            "bull20": bool(st["prev_bull20"]), "hi30": hi30, "lo30": lo30,
            "rng30": (hi30 - lo30) / o845 * 100.0,
            "t5": aft["t5"].to_numpy(), "hi": aft["max"].to_numpy(float),
            "lo": aft["min"].to_numpy(float), "cl": aft["close"].to_numpy(float),
        })
    return pack

def sim_lv(pack, mode="l1", rv_cap=16.5, sl_cap=0.50, cost=0.03):
    rets, sides = [], []
    for p in pack:
        ok = False
        if mode == "l1": ok = (p["rv20"] <= rv_cap)
        elif mode == "l2": ok = (p["rv20"] <= rv_cap + 1.5) and (p["rng30"] <= 0.45)
        elif mode == "l3": ok = p["nr5"] and (p["rv20"] <= rv_cap + 2.5)
        elif mode == "l4": ok = (p["rv20"] <= rv_cap)
        if not ok:
            rets.append(0.0); sides.append(0); continue

        win = p["t5"] <= "12:30"
        cl, hi, lo = p["cl"], p["hi"], p["lo"]
        hit_l = np.where(win & (cl > p["hi30"]))[0]
        hit_s = np.where(win & (cl < p["lo30"]))[0]
        if mode == "l4":
            if p["bull20"]: hit_s = np.array([], dtype=int)
            else: hit_l = np.array([], dtype=int)
        i_l = int(hit_l[0]) if len(hit_l) else 999999
        i_s = int(hit_s[0]) if len(hit_s) else 999999
        if i_l == 999999 and i_s == 999999:
            rets.append(0.0); sides.append(0); continue

        side = 1 if i_l < i_s else -1
        i0 = i_l if side == 1 else i_s
        ep = cl[i0]
        if i0 + 1 >= len(cl):
            rets.append(0.0); sides.append(0); continue
        if side == 1:
            sl_px = max(p["lo30"], ep * (1.0 - sl_cap / 100.0))
            if lo[i0 + 1:].min() <= sl_px:
                ret = (sl_px / ep - 1.0) * 100.0 - cost
            else:
                ret = (cl[-1] / ep - 1.0) * 100.0 - cost
        else:
            sl_px = min(p["hi30"], ep * (1.0 + sl_cap / 100.0))
            if hi[i0 + 1:].max() >= sl_px:
                ret = (ep - sl_px) / ep * 100.0 - cost
            else:
                ret = (ep - cl[-1]) / ep * 100.0 - cost
        rets.append(ret); sides.append(side)
    return np.asarray(rets, dtype=float), np.asarray(sides, dtype=int)

def audit_lv(pack, mode, lev=0.45):
    base, sides = sim_lv(pack, mode=mode, rv_cap=16.5, sl_cap=0.50, cost=0.03)
    r = base * lev
    n = len(r)
    sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
    act = r[r != 0]
    if len(act) < 20: return 0, r, sides, (False,)*5, {"n": len(act)}
    tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(sim_lv(pack, mode=mode, rv_cap=16.5, sl_cap=0.50, cost=0.06)[0] * lev)
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
    gpfs = [pf_val(sim_lv(pack, mode=mode, rv_cap=rv, sl_cap=sl, cost=0.03)[0])
            for rv in (15.0, 16.5, 18.0) for sl in (0.40, 0.50, 0.65)]
    g3 = all(p > 1.0 for p in gpfs) and (float(np.median(gpfs)) >= 1.15)
    # G4: 全市場 ORB30 盲抽置換
    pool = sim_lv(pack, mode="l1", rv_cap=99.0, sl_cap=0.50, cost=0.03)[0] * lev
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
    return sum([g1, g2, g3, g4, g5]), r, sides, (g1, g2, g3, g4, g5), inf

def main():
    pack = build_day_pack()
    lines = [
        f"💥 <b>B. 低波動台指期「壓縮突破順勢」5年實證 (100萬×2口微台｜扣0.03%)</b>",
        "━━━━━━━━━━━━━━",
    ]
    best = None
    for lbl, m in [
        ("L1 低波(RV20≤16.5%) ＋ ORB30 雙向突破", "l1"),
        ("L2 低波 ＋ 早盤30m極窄幅(≤0.45%) 突破", "l2"),
        ("L3 NR5 窄幅壓縮日 ＋ 次日 ORB30 突破", "l3"),
        ("L4 低波 ＋ 順月線趨勢單向 ORB30 突破", "l4"),
    ]:
        sc, r, sd, flg, inf = audit_lv(pack, m)
        sh = (float(r.mean()) / float(r.std()) * np.sqrt(242.0)) if float(r.std()) > 0 else 0.0
        lines.append(
            f"• <b>{lbl}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 5年淨值 <b>{float(r.sum()):+.1f}%</b> (PF {inf.get('pf',0):.2f}, OOS PF {inf.get('oos_pf',0):.2f})｜"
            f"Sharpe {sh:.2f}｜勝 {inf.get('wr',0):.1f}%｜p={inf.get('p',1):.4f}｜MC95 {inf.get('mc95',0):.2f}% ({inf.get('n',0)}日)"
        )
        if best is None or (sc, sh) > (best[0], best[5]):
            best = (sc, lbl, flg, inf, r, sh, sd)
    sc, blbl, (g1, g2, g3, g4, g5), inf, br, _, bsd = best
    rl, rs = br[bsd == 1], br[bsd == -1]
    lines.extend([
        "", f"🏆 <b>優選【{blbl}】({sc}/5 關)</b>",
        f"• 多空拆解：做多 {len(rl)}筆 (淨值 {rl.sum():+.1f}%, PF {pf_val(rl):.2f})｜放空 {len(rs)}筆 (淨值 {rs.sum():+.1f}%, PF {pf_val(rs):.2f})",
        f"• G1:{'✅' if g1 else '❌'} IS {inf['is']:+.1f}%/OOS {inf['oos']:+.1f}%｜G2:{'✅' if g2 else '❌'} 去極端PF {inf['nt_pf']:.2f}｜G3:{'✅' if g3 else '❌'} 中位PF {inf['med_pf']:.2f}",
        f"• G4:{'✅' if g4 else '❌'} p={inf['p']:.4f}｜G5:{'✅' if g5 else '❌'} MC95 {inf['mc95']:.2f}% / 正路徑 {inf['pos']:.1f}%",
    ])
    rep = "\n".join(lines)
    print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
