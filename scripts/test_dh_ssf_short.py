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

def load_dh_ssf():
    with open("data/ssf_underlying_list.json", "r", encoding="utf-8") as f:
        ssf_set = set(json.load(f))
    st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "open", "max", "min", "close", "Trading_Volume", "Trading_money"])
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].isin(ssf_set)].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "max", "min", "close", "Trading_Volume", "Trading_money"):
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna().query("open>0 and close>0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])

    dh = pd.read_parquet("data/dealer_hedging_5y.parquet")
    dh["code"] = dh["code"].astype(str).str.strip()
    dh["date"] = pd.to_datetime(dh["date"]).dt.strftime("%Y-%m-%d")
    dh["dh_lots"] = pd.to_numeric(dh["dh_lots"], errors="coerce").fillna(0.0)
    st = st.join(dh.groupby(["code", "date"])["dh_lots"].sum(), on=["code", "date"])
    st["dh_lots"] = st["dh_lots"].fillna(0.0)

    g = st.groupby("code", group_keys=False)
    st["prev_c"] = g["close"].shift(1)
    st["next_o"] = g["open"].shift(-1)
    st["next_h"] = g["max"].shift(-1)
    st["next_c"] = g["close"].shift(-1)
    st["ret1"] = (st["close"] / st["prev_c"] - 1.0) * 100.0
    st["gap_next"] = (st["next_o"] / st["close"] - 1.0) * 100.0
    st["turn_e8"] = st["Trading_money"] / 1e8
    st["prev_tma20"] = g["turn_e8"].transform(lambda x: x.rolling(20, min_periods=10).mean().shift(1))
    st["vol_lots"] = (st["Trading_Volume"] / 1000.0).replace(0, np.nan)
    st["dh_ratio"] = st["dh_lots"] / st["vol_lots"]
    # 嚴格 T 盤後確立 dh_lots -> T+1 開盤放空、T+1 收盤回補 (附 3.5% 硬停損)
    raw_sh = (st["next_o"] - st["next_c"]) / st["next_o"] * 100.0
    hit_sl = st["next_h"] >= st["next_o"] * 1.035
    st["sh_ret"] = np.where(hit_sl, -3.5, raw_sh)
    st = st[(st["date"] >= "2022-01-01") & st["sh_ret"].between(-11.0, 11.0)].copy()
    return sorted(st["date"].unique()), st

def sim_dh(d_list, cdf, cost=0.10, slots=2, w=0.10):
    s_eq = pd.Series(0.0, index=d_list)
    if cdf.empty: return s_eq
    pk = cdf.sort_values(["date", "dh_lots"], ascending=[True, False]).groupby("date").head(slots)
    for dt, grp in pk.groupby("date"):
        s_eq.loc[dt] = float(((grp["sh_ret"].to_numpy(float) - cost) * w).sum())
    return s_eq

def audit_dh(d_list, st_all, fn_df, cost=0.10):
    n = len(d_list)
    df_b = fn_df(300.0, 2.5)
    se = sim_dh(d_list, df_b, cost=cost)
    r = se.to_numpy(float)
    sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
    act = r[r != 0]
    if len(act) < 20: return 0, se, (False,)*5, {"n": len(act)}
    tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(sim_dh(d_list, df_b, cost=cost * 2.0))
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
    gpfs = [pf_val(sim_dh(d_list, fn_df(dl, r1), cost=cost)) for dl in (200.0, 300.0, 450.0) for r1 in (1.5, 2.5, 3.5)]
    g3 = all(p > 1.0 for p in gpfs) and (float(np.median(gpfs)) >= 1.15)
    pool_df = st_all[(st_all["prev_tma20"] >= 6.0) & st_all["ret1"].between(2.0, 8.8)]
    pool = sim_dh(d_list, pool_df, cost=cost).to_numpy(float)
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
    return sum([g1, g2, g3, g4, g5]), se, (g1, g2, g3, g4, g5), inf

def main():
    d_list, st = load_dh_ssf()
    def mk(tma_min, extra):
        def _fn(dh_min, r1_min):
            m = (st["prev_tma20"] >= tma_min) & (st["dh_lots"] >= dh_min) & st["ret1"].between(r1_min, 8.8)
            return st[m & extra]
        return _fn

    variants = [
        ("DH1 權證大買未漲停 ➔ 隔早開盤空 (≥6億)", 6.0, pd.Series(True, index=st.index)),
        ("DH2 權證佔比≥3%大買未漲停 ➔ 隔早空", 6.0, st["dh_ratio"] >= 0.03),
        ("DH3 熱門核心SSF(≥15億) 權證大買 ➔ 隔早空", 15.0, pd.Series(True, index=st.index)),
        ("DH4 權證大買 ＋ 隔日開高≥0.5%誘多 ➔ 開盤空", 6.0, st["gap_next"] >= 0.5),
    ]
    lines = ["🗡️ <b>方向1：權證隔日沖「反向收割空單」(真實SSF 250檔｜扣0.10%｜2槽10萬)</b>", "━━━━━━━━━━━━━━"]
    best = None
    for name, tma, msk in variants:
        sc, se, flg, inf = audit_dh(d_list, st, mk(tma, msk))
        sh = (float(se.mean()) / float(se.std()) * np.sqrt(242.0)) if float(se.std()) > 0 else 0.0
        lines.append(
            f"• <b>{name}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 5年淨值 <b>{float(se.sum()):+.1f}%</b> (PF {inf.get('pf',0):.2f}, OOS PF {inf.get('oos_pf',0):.2f})｜"
            f"Sharpe {sh:.2f}｜勝 {inf.get('wr',0):.1f}%｜p={inf.get('p',1):.4f}｜MC95 {inf.get('mc95',0):.2f}% ({inf.get('n',0)}日)"
        )
        if best is None or (sc, sh) > (best[0], best[4]):
            best = (sc, name, flg, inf, sh)
    sc, bname, (g1, g2, g3, g4, g5), inf, _ = best
    lines.extend([
        "", f"🏆 <b>優選【{bname}】({sc}/5 關)</b>",
        f"• G1:{'✅' if g1 else '❌'} IS {inf['is']:+.1f}%/OOS {inf['oos']:+.1f}%｜G2:{'✅' if g2 else '❌'} 去極端PF {inf['nt_pf']:.2f}｜G3:{'✅' if g3 else '❌'} 中位PF {inf['med_pf']:.2f}",
        f"• G4:{'✅' if g4 else '❌'} p={inf['p']:.4f}｜G5:{'✅' if g5 else '❌'} MC95 {inf['mc95']:.2f}% / 正路徑 {inf['pos']:.1f}%",
    ])
    rep = "\n".join(lines)
    print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
