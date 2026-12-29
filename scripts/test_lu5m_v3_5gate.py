import glob, os, re, warnings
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

def load_events_v3():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")
    day = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].dropna(subset=["close"])
    tx_d = day[day["hhmm"] <= 1330].groupby("date")["close"].last().to_frame("tx_c")
    tx_d["tx_ma10"] = tx_d["tx_c"].rolling(10).mean()
    tx_d["tx_ma20"] = tx_d["tx_c"].rolling(20).mean()
    tx_d["prev_bull20"] = (tx_d["tx_c"] > tx_d["tx_ma20"]).shift(1).fillna(False)
    tx_d["prev_bull10"] = (tx_d["tx_c"] > tx_d["tx_ma10"]).shift(1).fillna(False)
    tx_d["prev_tx_c"] = tx_d["tx_c"].shift(1)
    day5 = day.join(tx_d[["prev_tx_c"]], on="date").dropna(subset=["prev_tx_c"])
    day5["tx_chg"] = (day5["close"] / day5["prev_tx_c"] - 1.0) * 100.0
    tx_5m_map = day5.groupby(["date", "t5"])["tx_chg"].last()

    st = pd.read_parquet(STOCK_5Y_PATH)
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].str.match(r"^[1-9]\d{3}$")].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "close", "Trading_money"): st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna(subset=["open", "close", "Trading_money"]).query("open>0 and close>0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])
    g = st.groupby("code", group_keys=False)
    st["prev_c"] = g["close"].shift(1)
    st["next_o"] = g["open"].shift(-1)
    st["ret1"] = (st["close"] / st["prev_c"] - 1.0) * 100.0
    st["turn_e8"] = st["Trading_money"] / 1e8
    st["prev_tma20"] = g["turn_e8"].transform(lambda x: x.rolling(20, min_periods=10).mean().shift(1))
    st["prev_lu"] = g["ret1"].shift(1).fillna(0.0) >= 8.5
    st["prev_ret5"] = g["close"].transform(lambda x: x.pct_change(4).shift(1) * 100.0).fillna(0.0)
    st["prev_abv_ma20"] = (g["close"].shift(1) > g["close"].transform(lambda x: x.rolling(20).mean().shift(1))).fillna(False)
    st = st.join(tx_d[["prev_bull20", "prev_bull10"]], on="date")
    st["prev_bull20"] = st["prev_bull20"].fillna(False).astype(bool)
    st["prev_bull10"] = st["prev_bull10"].fillna(False).astype(bool)
    ref = st.set_index(["code", "date"])[["prev_c", "next_o", "prev_tma20", "prev_lu", "prev_ret5", "prev_abv_ma20", "prev_bull20", "prev_bull10"]]

    rows_all, seen_dates = [], set()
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
        if dc and tc:
            m5["date"], m5["t_str"] = pd.to_datetime(m5[dc]).dt.strftime("%Y-%m-%d"), m5[tc].astype(str).str[-8:].str.slice(0, 5)
        else:
            dts = pd.to_datetime(m5[tc or dc])
            m5["date"], m5["t_str"] = dts.dt.strftime("%Y-%m-%d"), dts.dt.strftime("%H:%M")
        for cx in (clc, hic, loc): m5[cx] = pd.to_numeric(m5[cx], errors="coerce")
        m5 = m5.dropna(subset=[clc]).join(ref, on=["code", "date"]).dropna(subset=["prev_c", "next_o", "prev_tma20"])
        m5 = m5[m5["prev_tma20"] >= 2.0].sort_values(["date", "code", "t_str"])
        if m5.empty: continue
        seen_dates.update(m5["date"].unique())
        m5["tx_chg"] = m5.set_index(["date", "t_str"]).index.map(tx_5m_map).fillna(0.0)
        m5["chg"] = (m5[clc] / m5["prev_c"] - 1.0) * 100.0
        m5["h_chg"] = (m5[hic] / m5["prev_c"] - 1.0) * 100.0
        m5["l_chg"] = (m5[loc] / m5["prev_c"] - 1.0) * 100.0
        m5["tg"] = (m5["next_o"] / m5[clc] - 1.0) * 100.0
        m5["run_h"] = m5.groupby(["date", "code"])["h_chg"].cummax()
        m5["dd_h"] = m5["run_h"] - m5["chg"]
        m5["_s7"] = (m5["chg"] >= 7.0).astype(int)
        m5["strong_cnt"] = m5.groupby(["date", "code"])["_s7"].cumsum()
        m5["ev_lu"] = m5["run_h"] >= 9.5
        m5["_dip"] = (m5["ev_lu"] & (m5["l_chg"] <= 8.9)).astype(int)
        m5["had_dip"] = m5.groupby(["date", "code"])["_dip"].cummax() > 0

        sub = m5[(m5["t_str"] >= "09:15") & (m5["t_str"] <= "13:20") & (m5["chg"].between(7.8, 9.6))]
        if not sub.empty:
            cols = ["date", "code", "t_str", "chg", "dd_h", "strong_cnt", "had_dip", "tg",
                    "prev_tma20", "prev_lu", "prev_ret5", "prev_abv_ma20", "prev_bull20", "prev_bull10", "tx_chg"]
            rows_all.append(sub[cols])
    d_list = sorted(seen_dates)
    ev = pd.concat(rows_all, ignore_index=True).query("-15 <= tg <= 22").sort_values(["date", "code", "t_str"])
    return d_list, ev

def sim_series(d_list, cdf, cost=0.35, slots=2, w=0.10):
    s_eq = pd.Series(0.0, index=d_list)
    if cdf.empty: return s_eq
    fh = cdf.sort_values(["date", "code", "t_str"]).groupby(["date", "code"], as_index=False).first()
    pk = fh.sort_values(["date", "t_str"]).groupby("date").head(slots)
    for dt, grp in pk.groupby("date"):
        s_eq.loc[dt] = float(((grp["tg"].to_numpy(float) - cost) * w).sum())
    return s_eq

def audit_5gates(d_list, ev_all, best_df, base_filter_fn, cost=0.35, w=0.10):
    n = len(d_list)
    se = sim_series(d_list, best_df, cost=cost, w=w)
    r = se.to_numpy(float)
    sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    thirds = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in thirds) >= 2)

    act = r[r != 0]
    if len(act) < 10:
        return 0, se, (g1, False, False, False, False), {}
    tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(sim_series(d_list, best_df, cost=cost + 0.10, w=w))
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)

    gpfs = [pf_val(sim_series(d_list, base_filter_fn(clo, r5h), cost=cost, w=w)) for clo in (8.0, 8.3, 8.6) for r5h in (15.0, 18.0, 21.0)]
    g3 = all(p > 1.0 for p in gpfs) and (float(np.median(gpfs)) >= 1.15)

    pool_arr = sim_series(d_list, ev_all, cost=cost, w=w).to_numpy(float)
    rng = np.random.default_rng(42)
    k_act = int((r != 0).sum())
    p_val = float((np.array([rng.choice(pool_arr, size=k_act, replace=False).sum() for _ in range(5000)]) >= float(r.sum())).mean())
    g4 = p_val <= 0.05

    blk, nb = 10, int(np.ceil(n / 10))
    mdds, sums = [], []
    for _ in range(5000):
        st_i = rng.integers(0, n, size=nb)
        idx = np.concatenate([np.arange(s, s + blk) % n for s in st_i])[:n]
        mdds.append(mdd_val(r[idx])); sums.append(float(r[idx].sum()))
    mc95, mc99 = float(np.percentile(mdds, 95)), float(np.percentile(mdds, 99))
    pos_r = float((np.array(sums) > 0).mean() * 100.0)
    p05_n = float(np.percentile([pf_val(act * (1.0 + rng.normal(0, 0.08, size=len(act)))) for _ in range(300)], 5))
    g5 = (mc95 <= 8.0) and (mc99 <= 12.0) and (pos_r >= 90.0) and (p05_n >= 1.05)

    info = {"is": is_s, "oos": oos_s, "oos_pf": oos_pf, "th": thirds, "nt_pf": nt_pf, "hc_pf": hc_pf,
            "med_pf": float(np.median(gpfs)), "all_pos": all(p > 1 for p in gpfs), "p": p_val,
            "mc95": mc95, "mc99": mc99, "pos": pos_r, "p05": p05_n, "n": k_act}
    return sum([g1, g2, g3, g4, g5]), se, (g1, g2, g3, g4, g5), info

def main():
    d_list, ev = load_events_v3()
    n, sp = len(d_list), int(len(d_list) * 0.6)
    base_clean = (~ev["prev_lu"]) & (ev["prev_ret5"] <= 18.0) & ev["prev_abv_ma20"]
    strict_bull = ev["prev_bull20"] & (ev["tx_chg"] >= -0.25)
    intraday_strong = ev["tx_chg"] >= 0.15

    # 4 組針對 OOS 炸板修正的候選結構 (統一對齊憲法 2槽×10萬)
    cands = [
        ("A. 嚴格多頭早盤準鎖(昨>MA20 & ≤11:30)",
         ev[base_clean & strict_bull & (ev["prev_tma20"] >= 3.0) & (ev["t_str"] <= "11:30") & ev["chg"].between(8.0, 9.2)],
         lambda c, r5: ev[(~ev["prev_lu"]) & (ev["prev_ret5"] <= r5) & ev["prev_abv_ma20"] & strict_bull & (ev["prev_tma20"] >= 3.0) & (ev["t_str"] <= "11:30") & ev["chg"].between(c, 9.3)]),
        ("B. 嚴格多頭首鎖回封(昨>MA20 & ≤12:30)",
         ev[(~ev["prev_lu"]) & (ev["prev_ret5"] <= 18.0) & strict_bull & ev["had_dip"] & (ev["t_str"] <= "12:30") & ev["chg"].between(8.8, 9.6)],
         lambda c, r5: ev[(~ev["prev_lu"]) & (ev["prev_ret5"] <= r5) & strict_bull & ev["had_dip"] & (ev["t_str"] <= "12:30") & ev["chg"].between(c + 0.5, 9.6)]),
        ("C. 午尾盤抗炸板確認(11:00~13:20 久守≥3棒+回落≤0.6%)",
         ev[base_clean & (strict_bull | intraday_strong) & (ev["prev_tma20"] >= 3.0) & (ev["t_str"] >= "11:00") & (ev["strong_cnt"] >= 3) & (ev["dd_h"] <= 0.6) & ev["chg"].between(8.2, 9.4)],
         lambda c, r5: ev[(~ev["prev_lu"]) & (ev["prev_ret5"] <= r5) & ev["prev_abv_ma20"] & (strict_bull | intraday_strong) & (ev["prev_tma20"] >= 3.0) & (ev["t_str"] >= "11:00") & (ev["strong_cnt"] >= 3) & (ev["dd_h"] <= 0.7) & ev["chg"].between(c, 9.4)]),
        ("D. 嚴格雙軌(昨>MA20 且 [早盤準鎖∪午盤回封抗跌])",
         ev[base_clean & strict_bull & (ev["prev_tma20"] >= 3.0) & (((ev["t_str"] <= "11:30") & ev["chg"].between(8.0, 9.2) & (ev["dd_h"] <= 0.5)) | (ev["had_dip"] & (ev["t_str"] <= "12:45") & ev["chg"].between(8.8, 9.6)))],
         lambda c, r5: ev[(~ev["prev_lu"]) & (ev["prev_ret5"] <= r5) & ev["prev_abv_ma20"] & strict_bull & (ev["prev_tma20"] >= 3.0) & (((ev["t_str"] <= "11:30") & ev["chg"].between(c, 9.2) & (ev["dd_h"] <= 0.5)) | (ev["had_dip"] & (ev["t_str"] <= "12:45") & ev["chg"].between(8.8, 9.6)))]),
    ]

    lines = [f"🛡️ <b>LU-5m v3 堵後門＋抗炸板 OOS 修復審計 (100萬×2槽10萬｜扣現股0.35%)</b>", "━━━━━━━━━━━━━━"]
    best_pack = None
    for name, df_c, fn_c in cands:
        sc, se, flags, inf = audit_5gates(d_list, ev, df_c, fn_c, cost=0.35, w=0.10)
        std = float(se.std())
        sh = (float(se.mean()) / std * np.sqrt(242.0)) if std > 0 else 0.0
        lines.append(
            f"• <b>{name}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 總淨值 <b>{float(se.sum()):+.1f}%</b> (IS {inf.get('is',0):+.1f}% / OOS <b>{inf.get('oos',0):+.1f}%</b>, OOS-PF {inf.get('oos_pf',0):.2f})｜"
            f"Sharpe {sh:.2f}｜MDD {mdd_val(se):.1f}% ({inf.get('n',0)}日)"
        )
        if best_pack is None or (sc, inf.get("oos", -99), sh) > (best_pack[0], best_pack[4].get("oos", -99), best_pack[5]):
            best_pack = (sc, name, df_c, fn_c, inf, sh, flags)

    sc, bname, bdf, bfn, inf, _, (g1, g2, g3, g4, g5) = best_pack
    sc_ssf, se_ssf, _, inf_ssf = audit_5gates(d_list, ev, bdf, bfn, cost=0.10, w=0.10)
    lines.extend([
        "",
        f"🏆 <b>最佳現股版【{bname}】五關明細 ({sc}/5 關)</b>",
        f"• G1 分段存活：{'✅' if g1 else '❌'} IS {inf['is']:+.1f}% / OOS <b>{inf['oos']:+.1f}%</b> (PF {inf['oos_pf']:.2f}) / 3段 {[round(x,1) for x in inf['th']]}",
        f"• G2 去極端＆重滑價：{'✅' if g2 else '❌'} 去Top5% PF {inf['nt_pf']:.2f} / 扣0.45% PF {inf['hc_pf']:.2f}",
        f"• G3 2D高原：{'✅' if g3 else '❌'} 9組全正={inf['all_pos']} / 中位PF {inf['med_pf']:.2f}",
        f"• G4 盲抽置換：{'✅' if g4 else '❌'} <b>p = {inf['p']:.4f}</b>",
        f"• G5 環狀MC5000(2×10萬)：{'✅' if g5 else '❌'} MC95 MDD <b>{inf['mc95']:.2f}%</b> / MC99 {inf['mc99']:.2f}% / 正路徑 {inf['pos']:.1f}% / 雜訊P05-PF {inf['p05']:.2f}",
        f"💡 <i>同組訊號若走個股期(扣0.10%)：<b>{sc_ssf}/5 關</b>｜淨值 <b>{float(se_ssf.sum()):+.1f}%</b>｜OOS {inf_ssf.get('oos',0):+.1f}% (PF {inf_ssf.get('oos_pf',0):.2f})｜MC95 MDD {inf_ssf.get('mc95',0):.2f}%</i>",
    ])
    rep = "\n".join(lines)
    print(rep)
    send_tg_safe(rep)

if __name__ == "__main__":
    main()
