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

def load_cb_tdcc():
    st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "open", "close", "Trading_money"])
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].str.match(r"^[1-9]\d{3}$")].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "close", "Trading_money"): st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna().query("open>0 and close>0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])

    cb = pd.read_parquet("data/chip_cb_5y.parquet")
    cb["code"] = cb["code"].astype(str).str.strip()
    cb["date"] = pd.to_datetime(cb["date"]).dt.strftime("%Y-%m-%d")
    for c in ("cb_close", "cb_vol"): cb[c] = pd.to_numeric(cb[c], errors="coerce")
    cb_d = cb.groupby(["code", "date"]).agg(cb_close=("cb_close", "mean"), cb_vol=("cb_vol", "sum"))
    st = st.join(cb_d, on=["code", "date"])

    cbas = pd.read_parquet("data/chip_cbas_5y.parquet")
    cbas["code"] = cbas["code"].astype(str).str.strip()
    cbas["date"] = pd.to_datetime(cbas["date"]).dt.strftime("%Y-%m-%d")
    cbas["cbas_amt"] = pd.to_numeric(cbas["cbas_amt"], errors="coerce").fillna(0.0)
    st = st.join(cbas.groupby(["code", "date"])["cbas_amt"].sum(), on=["code", "date"])

    tdcc = pd.read_parquet("data/chip_tdcc_5y.parquet", columns=["code", "date", "tdcc_big400_pct"])
    tdcc["code"] = tdcc["code"].astype(str).str.strip()
    tdcc["date"] = pd.to_datetime(tdcc["date"]).dt.strftime("%Y-%m-%d")
    tdcc["tdcc_big400_pct"] = pd.to_numeric(tdcc["tdcc_big400_pct"], errors="coerce")
    st = st.join(tdcc.drop_duplicates(["code", "date"]).set_index(["code", "date"])["tdcc_big400_pct"], on=["code", "date"])

    g = st.groupby("code", group_keys=False)
    st["tdcc_f"] = g["tdcc_big400_pct"].ffill()
    st["tdcc_chg"] = st["tdcc_f"] - g["tdcc_f"].shift(5)
    st["prev_c"] = g["close"].shift(1)
    st["ma20"] = g["close"].transform(lambda x: x.rolling(20).mean())
    st["turn_e8"] = st["Trading_money"] / 1e8
    st["tma20"] = g["turn_e8"].transform(lambda x: x.rolling(20, min_periods=10).mean())
    st["cb_vol"] = st["cb_vol"].fillna(0.0)
    st["cb_vma20"] = g["cb_vol"].transform(lambda x: x.rolling(20, min_periods=5).mean().shift(1))
    st["cb_vr"] = st["cb_vol"] / st["cb_vma20"].replace(0, np.nan)
    st["cbas_amt"] = st["cbas_amt"].fillna(0.0)
    st["cbas_ma20"] = g["cbas_amt"].transform(lambda x: x.rolling(20, min_periods=5).mean().shift(1))
    st["cbas_vr"] = st["cbas_amt"] / st["cbas_ma20"].replace(0, np.nan)
    st["has_cb"] = st["cb_close"].notna()
    st = st[st["date"] >= "2022-01-01"].copy()
    return sorted(st["date"].unique()), st

def sim_mtm_swing(d_list, st_all, sig_df, hold_d=10, slots=5, w=0.10, cost=0.45):
    # 嚴格零偷看：T日收盤確立訊號 -> T+1日開盤進場，逐日盯市(MTM)計算真實 MDD
    px_by_d = {d: g.set_index("code")[["open", "close", "prev_c"]].to_dict("index")
               for d, g in st_all.groupby("date")}
    sig_by_d = {}
    if not sig_df.empty:
        for d, g in sig_df.sort_values(["date", "tma20"], ascending=[True, False]).groupby("date"):
            sig_by_d[d] = list(g["code"].to_numpy())

    pos, eq_rets, pending, n_tr = {}, [], [], 0
    for d in d_list:
        pm = px_by_d.get(d, {})
        day_r = 0.0
        # 1. 執行昨日訊號於今日開盤進場
        for c in pending:
            if len(pos) >= slots or c in pos or c not in pm: continue
            o_px, c_px = pm[c]["open"], pm[c]["close"]
            if o_px > 0 and c_px > 0:
                pos[c] = 1
                n_tr += 1
                day_r += ((c_px / o_px - 1.0) * 100.0 - cost * 0.5) * w
        # 2. 既有持股逐日盯市與到期平倉
        to_del = []
        for c in list(pos.keys()):
            if c in pending and pos[c] == 1: continue
            if c not in pm: continue
            pc, cc = pm[c]["prev_c"], pm[c]["close"]
            if pc > 0 and cc > 0:
                r1 = (cc / pc - 1.0) * 100.0
                pos[c] += 1
                if pos[c] >= hold_d:
                    day_r += (r1 - cost * 0.5) * w
                    to_del.append(c)
                else:
                    day_r += r1 * w
        for c in to_del: del pos[c]
        eq_rets.append(day_r)
        pending = sig_by_d.get(d, [])[:slots * 2]
    return pd.Series(eq_rets, index=d_list), n_tr

def audit_cb(d_list, st_all, fn_df, hold_d=10, cost=0.45):
    n = len(d_list)
    df_b = fn_df(2.0, 0.3)
    se, n_tr = sim_mtm_swing(d_list, st_all, df_b, hold_d=hold_d, cost=cost)
    r = se.to_numpy(float)
    sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
    act = r[r != 0]
    if n_tr < 25 or len(act) < 30: return 0, se, (False,)*5, {"n": n_tr}
    tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(sim_mtm_swing(d_list, st_all, df_b, hold_d=hold_d, cost=cost + 0.15)[0])
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
    gpfs = [pf_val(sim_mtm_swing(d_list, st_all, fn_df(vr, tc), hold_d=hold_d, cost=cost)[0])
            for vr in (1.5, 2.0, 2.5) for tc in (0.1, 0.3, 0.5)]
    g3 = all(p > 1.0 for p in gpfs) and (float(np.median(gpfs)) >= 1.15)
    # G4: 全體 CB 股隨機日進場置換
    pool_df = st_all[st_all["has_cb"] & (st_all["tma20"] >= 2.0)]
    pool = sim_mtm_swing(d_list, st_all, pool_df, hold_d=hold_d, cost=cost)[0].to_numpy(float)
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
           "mc95": mc95, "mc99": mc99, "pos": pos_r, "n": n_tr, "pf": pf_val(r), "mdd": mdd_val(r)}
    return sum([g1, g2, g3, g4, g5]), se, (g1, g2, g3, g4, g5), inf

def main():
    d_list, st = load_cb_tdcc()
    base_liq = st["has_cb"] & (st["tma20"] >= 2.0) & (st["close"] > st["ma20"])
    configs = [
        ("CB1 CB爆量(≥2x)＋站月線 (抱10日)", 10, lambda vr, tc: st[base_liq & (st["cb_vr"] >= vr) & (st["cb_vol"] >= 200)]),
        ("CB2 CB爆量＋集保400張大戶週增 (抱10日)", 10, lambda vr, tc: st[base_liq & (st["cb_vr"] >= vr) & (st["cb_vol"] >= 200) & (st["tdcc_chg"] >= tc)]),
        ("CB3 CBAS拆解突增＋大戶週增 (抱15日)", 15, lambda vr, tc: st[base_liq & (st["cbas_vr"] >= vr) & (st["cbas_amt"] > 0) & (st["tdcc_chg"] >= tc)]),
        ("CB4 甜蜜區(CB 102~130)爆量＋大戶週增 (抱15日)", 15, lambda vr, tc: st[base_liq & st["cb_close"].between(102, 130) & (st["cb_vr"] >= vr) & (st["tdcc_chg"] >= tc)]),
    ]
    lines = ["🏦 <b>方向2：可轉債(CB/CBAS) × 集保大戶 波段多單 5年MTM實證 (5槽×10萬｜扣0.45%)</b>", "━━━━━━━━━━━━━━"]
    best = None
    for name, hd, fn in configs:
        sc, se, flg, inf = audit_cb(d_list, st, fn, hold_d=hd)
        sh = (float(se.mean()) / float(se.std()) * np.sqrt(242.0)) if float(se.std()) > 0 else 0.0
        lines.append(
            f"• <b>{name}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 5年淨值 <b>{float(se.sum()):+.1f}%</b> (PF {inf.get('pf',0):.2f}, OOS PF {inf.get('oos_pf',0):.2f})｜"
            f"Sharpe {sh:.2f}｜實MDD {inf.get('mdd',0):.1f}%｜p={inf.get('p',1):.4f}｜MC95 {inf.get('mc95',0):.1f}% ({inf.get('n',0)}筆)"
        )
        if best is None or (sc, sh) > (best[0], best[4]):
            best = (sc, name, flg, inf, sh)
    sc, bname, (g1, g2, g3, g4, g5), inf, _ = best
    lines.extend([
        "", f"🏆 <b>優選【{bname}】({sc}/5 關)</b>",
        f"• G1:{'✅' if g1 else '❌'} IS {inf['is']:+.1f}%/OOS {inf['oos']:+.1f}%｜G2:{'✅' if g2 else '❌'} 去極端PF {inf['nt_pf']:.2f}｜G3:{'✅' if g3 else '❌'} 中位PF {inf['med_pf']:.2f}",
        f"• G4:{'✅' if g4 else '❌'} p={inf['p']:.4f}｜G5:{'✅' if g5 else '❌'} MC95 {inf['mc95']:.1f}% / 正路徑 {inf['pos']:.1f}%",
    ])
    rep = "\n".join(lines)
    print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
