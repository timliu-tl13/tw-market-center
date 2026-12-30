import json, os, re, warnings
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

def load_real_ssf_data():
    with open("data/ssf_underlying_list.json", "r", encoding="utf-8") as f:
        ssf_set = set(json.load(f))
    st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "open", "max", "min", "close", "Trading_money"])
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].isin(ssf_set)].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "max", "min", "close", "Trading_money"):
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna().query("open>0 and close>0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])
    g = st.groupby("code", group_keys=False)
    st["prev_c"] = g["close"].shift(1)
    st["next_o"] = g["open"].shift(-1)
    st["ret1"] = (st["close"] / st["prev_c"] - 1.0) * 100.0
    st["on_g"] = (st["next_o"] / st["close"] - 1.0) * 100.0
    st["turn_e8"] = st["Trading_money"] / 1e8
    st["prev_tma20"] = g["turn_e8"].transform(lambda x: x.rolling(20, min_periods=10).mean().shift(1))
    st["ma60"] = g["close"].transform(lambda x: x.rolling(60).mean())
    st["prev_ret20"] = g["close"].transform(lambda x: x.pct_change(20).shift(1) * 100.0)
    rng = (st["max"] - st["min"]).replace(0, np.nan)
    st["lower_shad"] = ((np.minimum(st["open"], st["close"]) - st["min"]) / rng).fillna(0.0)
    st = st[(st["date"] >= "2022-01-01") & st["on_g"].between(-11.0, 11.0)].copy()
    return sorted(st["date"].unique()), st, len(ssf_set)

def sim_ssf(d_list, cdf, sort_col="ret1", asc=True, cost=0.10, slots=2, w=0.10):
    s_eq = pd.Series(0.0, index=d_list)
    if cdf.empty: return s_eq
    pk = cdf.sort_values(["date", sort_col], ascending=[True, asc]).groupby("date").head(slots)
    for dt, grp in pk.groupby("date"):
        s_eq.loc[dt] = float(((grp["on_g"].to_numpy(float) - cost) * w).sum())
    return s_eq

def audit_5g(d_list, st_all, tma_min, sort_col, asc, cost=0.10):
    n = len(d_list)
    def fn(d_lo, r20):
        return st_all[(st_all["prev_tma20"] >= tma_min) & (st_all["close"] > st_all["ma60"]) &
                      (st_all["prev_ret20"] >= r20) & st_all["ret1"].between(-8.5, d_lo) & (st_all["lower_shad"] >= 0.20)]

    df_b = fn(-4.0, 10.0)
    se = sim_ssf(d_list, df_b, sort_col, asc, cost=cost)
    r = se.to_numpy(float)
    sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
    act = r[r != 0]
    if len(act) < 20: return 0, se, (False,)*5, {"n": len(act)}, df_b
    tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(sim_ssf(d_list, df_b, sort_col, asc, cost=cost * 2.0))
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
    gpfs = [pf_val(sim_ssf(d_list, fn(dl, r20), sort_col, asc, cost=cost)) for dl in (-3.5, -4.0, -4.5) for r20 in (6.0, 10.0, 14.0)]
    g3 = all(p > 1.0 for p in gpfs) and (float(np.median(gpfs)) >= 1.15)

    pool_df = st_all[(st_all["prev_tma20"] >= tma_min) & st_all["ret1"].between(-8.5, -2.5)]
    pool = sim_ssf(d_list, pool_df, sort_col, asc, cost=cost).to_numpy(float)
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
    return sum([g1, g2, g3, g4, g5]), se, (g1, g2, g3, g4, g5), inf, df_b

def main():
    d_list, st, n_ssf = load_real_ssf_data()
    configs = [
        ("SSF-A 真實個股期(≥6億)｜跌最深優先", 6.0, "ret1", True),
        ("SSF-B 真實個股期(≥6億)｜成交額最大優先", 6.0, "prev_tma20", False),
        ("SSF-C 熱門核心個股期(≥15億)｜跌最深優先", 15.0, "ret1", True),
        ("SSF-D 真實個股期(≥3億全池)｜成交額最大優先", 3.0, "prev_tma20", False),
    ]
    lines = [
        f"🎯 <b>D2-A2「真實個股期貨池 ({n_ssf}檔)」實盤五關驗證 (100萬×2槽10萬)</b>",
        "━━━━━━━━━━━━━━",
    ]
    best = None
    for name, tma, scol, asc in configs:
        sc, se, flg, inf, dfb = audit_5g(d_list, st, tma, scol, asc, cost=0.10)
        sh = (float(se.mean()) / float(se.std()) * np.sqrt(242.0)) if float(se.std()) > 0 else 0.0
        lines.append(
            f"• <b>{name}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 5年淨值 <b>{float(se.sum()):+.1f}%</b> (IS {inf.get('is',0):+.1f}% / OOS <b>{inf.get('oos',0):+.1f}%</b>, PF {inf.get('oos_pf',0):.2f})｜"
            f"Sharpe {sh:.2f}｜p={inf.get('p',1):.4f}｜MC95 {inf.get('mc95',0):.2f}% ({inf.get('n',0)}日)"
        )
        if best is None or (sc, sh) > (best[0], best[4]):
            best = (sc, name, flg, inf, sh, se, dfb, scol, asc)

    sc, bname, (g1, g2, g3, g4, g5), inf, _, bse, bdf, bscol, basc = best
    # 逐年損益與 0.10% / 0.20% / 0.30% 滑價壓測
    yr_s = bse.groupby(bse.index.str.slice(0, 4)).sum()
    yr_txt = "｜".join([f"{y}: {v:+.1f}%" for y, v in yr_s.items()])
    s20 = sim_ssf(d_list, bdf, bscol, basc, cost=0.20)
    s30 = sim_ssf(d_list, bdf, bscol, basc, cost=0.30)

    lines.extend([
        "",
        f"🏆 <b>優選實盤池【{bname}】五關明細 ({sc}/5 關)</b>",
        f"• G1 分段：{'✅' if g1 else '❌'} IS {inf['is']:+.1f}% / OOS {inf['oos']:+.1f}% (PF {inf['oos_pf']:.2f}) / 3段 {[round(x,1) for x in inf['th']]}",
        f"• G2 去極端/雙滑：{'✅' if g2 else '❌'} 去Top5% PF {inf['nt_pf']:.2f} / 扣0.20% PF {inf['hc_pf']:.2f}",
        f"• G3 2D高原：{'✅' if g3 else '❌'} 全正={inf['all_pos']} / 中位PF {inf['med_pf']:.2f}",
        f"• G4 盲抽置換：{'✅' if g4 else '❌'} <b>p = {inf['p']:.4f}</b>",
        f"• G5 環狀MC5000：{'✅' if g5 else '❌'} MC95 {inf['mc95']:.2f}% / MC99 {inf['mc99']:.2f}% / 正路徑 {inf['pos']:.1f}%",
        f"• 📅 逐年實盤淨值：{yr_txt}",
        f"• 🧱 尾盤滑價耐受：扣0.20% ➔ <b>{float(s20.sum()):+.1f}%</b> (PF {pf_val(s20):.2f})｜扣0.30% ➔ <b>{float(s30.sum()):+.1f}%</b> (PF {pf_val(s30):.2f})",
    ])
    rep = "\n".join(lines)
    print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
