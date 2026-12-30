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

def load_lu5m_sponsor():
    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "close"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:45")].dropna(subset=["close"])
    tx_d = day[day["t5"] <= "13:30"].groupby("date")["close"].last().to_frame("tx_c")
    tx_d["prev_bull20"] = (tx_d["tx_c"] > tx_d["tx_c"].rolling(20).mean()).shift(1).fillna(False)
    tx_d["prev_tx_c"] = tx_d["tx_c"].shift(1)
    day5 = day.join(tx_d[["prev_tx_c"]], on="date").dropna(subset=["prev_tx_c"])
    day5["tx_chg"] = (day5["close"] / day5["prev_tx_c"] - 1.0) * 100.0
    tx_5m_map = day5.groupby(["date", "t5"])["tx_chg"].last()

    # 總體融資與權證擁擠度 (嚴格 T-1)
    mg = pd.read_parquet("data/chip_margin_5y.parquet")
    mg["date"] = pd.to_datetime(mg["date"]).dt.strftime("%Y-%m-%d")
    mg["margin_bal"] = pd.to_numeric(mg["margin_bal"], errors="coerce")
    tx_d = tx_d.join(mg.groupby("date")["margin_bal"].sum().rename("mg_bal"), how="left")
    tx_d["mg_norm"] = tx_d["mg_bal"] / tx_d["tx_c"]
    tx_d["prev_mg_pct"] = tx_d["mg_norm"].rolling(240, min_periods=60).rank(pct=True).shift(1).fillna(0.5) * 100.0

    dh = pd.read_parquet("data/dealer_hedging_5y.parquet")
    dh["code"] = dh["code"].astype(str).str.strip()
    dh["date"] = pd.to_datetime(dh["date"]).dt.strftime("%Y-%m-%d")
    dh["dh_lots"] = pd.to_numeric(dh["dh_lots"], errors="coerce").fillna(0.0)
    dh_mkt = dh.groupby("date")["dh_lots"].sum().rename("mkt_dh")
    tx_d = tx_d.join(dh_mkt, how="left")
    tx_d["prev_mkt_dh_pct"] = tx_d["mkt_dh"].rolling(60, min_periods=20).rank(pct=True).shift(1).fillna(0.5) * 100.0

    cb = pd.read_parquet("data/chip_cb_5y.parquet", columns=["code", "date", "cb_vol"])
    cb["code"] = cb["code"].astype(str).str.strip()
    cb["date"] = pd.to_datetime(cb["date"]).dt.strftime("%Y-%m-%d")
    cb_flag = cb.groupby(["code", "date"])["cb_vol"].sum().rename("cb_vol")

    st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "open", "close", "Trading_money", "foreign_lots", "trust_lots"])
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].str.match(r"^[1-9]\d{3}$")].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "close", "Trading_money", "foreign_lots", "trust_lots"): st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna(subset=["open", "close", "Trading_money"]).query("open>0 and close>0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])
    st = st.join(dh.groupby(["code", "date"])["dh_lots"].sum(), on=["code", "date"])
    st = st.join(cb_flag, on=["code", "date"])
    st["dh_lots"] = st["dh_lots"].fillna(0.0)
    st["has_cb"] = st["cb_vol"].notna().astype(int)

    g = st.groupby("code", group_keys=False)
    st["prev_c"] = g["close"].shift(1)
    st["next_o"] = g["open"].shift(-1)
    st["ret1"] = (st["close"] / st["prev_c"] - 1.0) * 100.0
    st["turn_e8"] = st["Trading_money"] / 1e8
    st["prev_tma20"] = g["turn_e8"].transform(lambda x: x.rolling(20, min_periods=10).mean().shift(1))
    st["prev_lu"] = g["ret1"].shift(1).fillna(0.0) >= 8.5
    st["prev_ret5"] = g["close"].transform(lambda x: x.pct_change(4).shift(1) * 100.0).fillna(0.0)
    st["prev_abv_ma20"] = (g["close"].shift(1) > g["close"].transform(lambda x: x.rolling(20).mean().shift(1))).fillna(False)
    st["prev_inst_buy"] = (g["foreign_lots"].shift(1).fillna(0.0) + g["trust_lots"].shift(1).fillna(0.0)) > 0
    st["prev_dh"] = g["dh_lots"].shift(1).fillna(0.0)
    st["prev_cb"] = g["has_cb"].shift(1).fillna(0).astype(int)
    st = st.join(tx_d[["prev_bull20", "prev_mg_pct", "prev_mkt_dh_pct"]], on="date")
    st["prev_bull20"] = st["prev_bull20"].fillna(False).astype(bool)
    ref = st.set_index(["code", "date"])[["prev_c", "next_o", "prev_tma20", "prev_lu", "prev_ret5", "prev_abv_ma20",
                                          "prev_inst_buy", "prev_dh", "prev_cb", "prev_bull20", "prev_mg_pct", "prev_mkt_dh_pct"]]

    rows, seen = [], set()
    for fp in sorted(glob.glob("data/stock_5m/**/*.parquet", recursive=True)):
        try: m5 = pd.read_parquet(fp)
        except Exception: continue
        cc = next((c for c in ("code", "stock_id", "symbol") if c in m5.columns), None)
        dc = next((c for c in ("date", "dt") if c in m5.columns), None)
        tc = next((c for c in ("time", "datetime", "ts", "timestamp") if c in m5.columns), None)
        clc = next((c for c in ("close", "Close", "c") if c in m5.columns), None)
        hic = next((c for c in ("high", "High", "max", "h") if c in m5.columns), clc)
        loc = next((c for c in ("low", "Low", "min", "l") if c in m5.columns), clc)
        if not (cc and clc and (dc or tc)): continue
        m5["code"] = m5[cc].astype(str).str.strip()
        m5 = m5[m5["code"].str.match(r"^[1-9]\d{3}$")].copy()
        if dc and tc: m5["date"], m5["t_str"] = pd.to_datetime(m5[dc]).dt.strftime("%Y-%m-%d"), m5[tc].astype(str).str[-8:].str.slice(0, 5)
        else:
            dts = pd.to_datetime(m5[tc or dc])
            m5["date"], m5["t_str"] = dts.dt.strftime("%Y-%m-%d"), dts.dt.strftime("%H:%M")
        for cx in (clc, hic, loc): m5[cx] = pd.to_numeric(m5[cx], errors="coerce")
        m5 = m5.dropna(subset=[clc]).join(ref, on=["code", "date"]).dropna(subset=["prev_c", "next_o", "prev_tma20"])
        m5 = m5[m5["prev_tma20"] >= 2.5].sort_values(["date", "code", "t_str"])
        if m5.empty: continue
        seen.update(m5["date"].unique())
        m5["tx_chg"] = m5.set_index(["date", "t_str"]).index.map(tx_5m_map).fillna(0.0)
        m5["chg"] = (m5[clc] / m5["prev_c"] - 1.0) * 100.0
        m5["h_chg"] = (m5[hic] / m5["prev_c"] - 1.0) * 100.0
        m5["l_chg"] = (m5[loc] / m5["prev_c"] - 1.0) * 100.0
        m5["tg"] = (m5["next_o"] / m5[clc] - 1.0) * 100.0
        m5["run_h"] = m5.groupby(["date", "code"])["h_chg"].cummax()
        m5["dd_h"] = m5["run_h"] - m5["chg"]
        m5["_dip"] = ((m5["run_h"] >= 9.5) & (m5["l_chg"] <= 8.9)).astype(int)
        m5["had_dip"] = m5.groupby(["date", "code"])["_dip"].cummax() > 0
        sub = m5[(m5["t_str"] >= "09:15") & (m5["t_str"] <= "13:00") & m5["chg"].between(7.8, 9.6)]
        if not sub.empty:
            cols = ["date", "code", "t_str", "chg", "dd_h", "had_dip", "tg", "prev_tma20", "prev_lu", "prev_ret5",
                    "prev_abv_ma20", "prev_inst_buy", "prev_dh", "prev_cb", "prev_bull20", "prev_mg_pct", "prev_mkt_dh_pct", "tx_chg"]
            rows.append(sub[cols])
    return sorted(seen), pd.concat(rows, ignore_index=True).query("-15 <= tg <= 22").sort_values(["date", "code", "t_str"])

def sim_s(d_list, cdf, cost=0.35, slots=2, w=0.10):
    s_eq = pd.Series(0.0, index=d_list)
    if cdf.empty: return s_eq
    fh = cdf.sort_values(["date", "code", "t_str"]).groupby(["date", "code"], as_index=False).first()
    pk = fh.sort_values(["date", "t_str"]).groupby("date").head(slots)
    for dt, grp in pk.groupby("date"):
        s_eq.loc[dt] = float(((grp["tg"].to_numpy(float) - cost) * w).sum())
    return s_eq

def run_5g(d_list, ev_all, fn_df, cost=0.35):
    n = len(d_list)
    df_b = fn_df(8.0, 20.0)
    se = sim_s(d_list, df_b, cost=cost)
    r = se.to_numpy(float)
    sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
    act = r[r != 0]
    if len(act) < 10: return 0, se, (False,)*5, {"n": len(act)}
    tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(sim_s(d_list, df_b, cost=cost + 0.10))
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
    gpfs = [pf_val(sim_s(d_list, fn_df(c, r5), cost=cost)) for c in (7.8, 8.0, 8.2) for r5 in (17.0, 20.0, 23.0)]
    g3 = all(p > 1.0 for p in gpfs) and (float(np.median(gpfs)) >= 1.15)
    pool = sim_s(d_list, ev_all, cost=cost).to_numpy(float)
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
           "mc95": mc95, "mc99": mc99, "pos": pos_r, "p05": p05, "n": k}
    return sum([g1, g2, g3, g4, g5]), se, (g1, g2, g3, g4, g5), inf

def main():
    d_list, ev = load_lu5m_sponsor()
    def make_fn(extra_mask, tma_min=3.0):
        def _fn(clo, r5h):
            base = (~ev["prev_lu"]) & (ev["prev_ret5"] <= r5h) & ev["prev_abv_ma20"] & (ev["prev_tma20"] >= tma_min) & (ev["tx_chg"] >= -0.35)
            arm = ((ev["t_str"] <= "11:45") & ev["chg"].between(clo, 9.2) & (ev["dd_h"] <= 0.55)) | (ev["had_dip"] & (ev["t_str"] <= "12:45") & ev["chg"].between(max(8.7, clo + 0.5), 9.6))
            return ev[base & arm & extra_mask]
        return _fn

    m_s0 = ev["prev_bull20"]
    m_s1 = (ev["prev_dh"] <= 200.0) & (ev["prev_mkt_dh_pct"] <= 75.0)
    m_s2 = ev["prev_inst_buy"] & (ev["prev_dh"] <= 300.0)
    m_s3 = (ev["prev_inst_buy"] | (ev["prev_cb"] == 1)) & (ev["prev_mg_pct"] <= 80.0) & (ev["prev_mkt_dh_pct"] <= 80.0)

    lines = ["🧬 <b>LU-5m v5 Sponsor籌碼濾網 五關審計 (100萬×2槽10萬)</b>", "━━━━━━━━━━━━━━"]
    best = None
    for lbl, msk, tma, cst in [
        ("S0 對照基準(v3嚴格月線｜現股0.35%)", m_s0, 3.0, 0.35),
        ("S1 避開權證隔日沖擁擠(現股0.35%)", m_s1, 3.0, 0.35),
        ("S2 昨法人實買＋低權證擁擠(現股0.35%)", m_s2, 3.0, 0.35),
        ("S3 法人/CB鎖碼＋融資不背離(現股0.35%)", m_s3, 3.0, 0.35),
        ("S2-期 昨法人實買＋低權證(個股期0.10%)", m_s2, 5.0, 0.10),
        ("S3-期 法人/CB＋融資不背離(個股期0.10%)", m_s3, 5.0, 0.10),
    ]:
        sc, se, flg, inf = run_5g(d_list, ev, make_fn(msk, tma), cost=cst)
        sh = (float(se.mean()) / float(se.std()) * np.sqrt(242.0)) if float(se.std()) > 0 else 0.0
        lines.append(
            f"• <b>{lbl}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 淨值 <b>{float(se.sum()):+.1f}%</b> (IS {inf.get('is',0):+.1f}% / OOS <b>{inf.get('oos',0):+.1f}%</b>, PF {inf.get('oos_pf',0):.2f})｜"
            f"Sharpe {sh:.2f}｜p={inf.get('p',1):.4f}｜MC95 {inf.get('mc95',0):.2f}% ({inf.get('n',0)}日)"
        )
        if best is None or (sc, inf.get("oos_pf", 0), sh) > (best[0], best[3].get("oos_pf", 0), best[4]):
            best = (sc, lbl, flg, inf, sh)

    sc, blbl, (g1, g2, g3, g4, g5), inf, _ = best
    lines.extend([
        "",
        f"🏆 <b>優選【{blbl}】五關明細 ({sc}/5 關)</b>",
        f"• G1 分段：{'✅' if g1 else '❌'} IS {inf['is']:+.1f}% / OOS {inf['oos']:+.1f}% (PF {inf['oos_pf']:.2f}) / 3段 {[round(x,1) for x in inf['th']]}",
        f"• G2 去極端/重滑：{'✅' if g2 else '❌'} 去Top5% PF {inf['nt_pf']:.2f} / +0.10% PF {inf['hc_pf']:.2f}",
        f"• G3 2D高原：{'✅' if g3 else '❌'} 全正={inf['all_pos']} / 中位PF {inf['med_pf']:.2f}",
        f"• G4 盲抽置換：{'✅' if g4 else '❌'} <b>p = {inf['p']:.4f}</b>",
        f"• G5 環狀MC5000：{'✅' if g5 else '❌'} MC95 {inf['mc95']:.2f}% / MC99 {inf['mc99']:.2f}% / 正路徑 {inf['pos']:.1f}%",
    ])
    rep = "\n".join(lines)
    print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
