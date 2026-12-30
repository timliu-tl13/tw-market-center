import os, re, sys, warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
sys.path.append("scripts")
from build_feature_bank import build_bank, scan_strategy_features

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

def load_d2a_base():
    st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "open", "max", "min", "close", "Trading_money", "foreign_lots", "trust_lots"])
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].str.match(r"^[1-9]\d{3}$")].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "max", "min", "close", "Trading_money", "foreign_lots", "trust_lots"):
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna(subset=["open", "max", "min", "close", "Trading_money"]).query("open>0 and close>0")
    st = st.sort_values(["code", "date"]).drop_duplicates(["code", "date"])
    g = st.groupby("code", group_keys=False)
    st["prev_c"] = g["close"].shift(1)
    st["next_o"] = g["open"].shift(-1)
    st["ret1"] = (st["close"] / st["prev_c"] - 1.0) * 100.0
    st["on_g"] = (st["next_o"] / st["close"] - 1.0) * 100.0
    st["turn_e8"] = st["Trading_money"] / 1e8
    st["prev_tma20"] = g["turn_e8"].transform(lambda x: x.rolling(20, min_periods=10).mean().shift(1))
    st["vr20"] = st["turn_e8"] / st["prev_tma20"].replace(0, np.nan)
    st["ma20"] = g["close"].transform(lambda x: x.rolling(20).mean())
    st["ma60"] = g["close"].transform(lambda x: x.rolling(60).mean())
    st["prev_ret20"] = g["close"].transform(lambda x: x.pct_change(20).shift(1) * 100.0)
    st["prev_inst_buy"] = (g["foreign_lots"].shift(1).fillna(0.0) + g["trust_lots"].shift(1).fillna(0.0)) > 0
    rng = (st["max"] - st["min"]).replace(0, np.nan)
    st["lower_shad"] = ((np.minimum(st["open"], st["close"]) - st["min"]) / rng).fillna(0.0)
    st = st[(st["date"] >= "2022-01-01") & st["on_g"].between(-11.0, 11.0) & (st["prev_tma20"] >= 6.0)].copy()
    return sorted(st["date"].unique()), st

def sim_d2a(d_list, cdf, cost=0.10, slots=2, w=0.10):
    s_eq = pd.Series(0.0, index=d_list)
    if cdf.empty: return s_eq
    pk = cdf.sort_values(["date", "ret1"], ascending=[True, True]).groupby("date").head(slots)
    for dt, grp in pk.groupby("date"):
        s_eq.loc[dt] = float(((grp["on_g"].to_numpy(float) - cost) * w).sum())
    return s_eq

def audit_d2a(d_list, st_all, fn_df, cost=0.10):
    n = len(d_list)
    df_b = fn_df(-4.0, 10.0)
    se = sim_d2a(d_list, df_b, cost=cost)
    r = se.to_numpy(float)
    sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
    act = r[r != 0]
    if len(act) < 20: return 0, se, (False,)*5, {"n": len(act)}
    tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(sim_d2a(d_list, df_b, cost=cost * 2.0))
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
    gpfs = [pf_val(sim_d2a(d_list, fn_df(d_lo, r20), cost=cost)) for d_lo in (-3.5, -4.0, -4.5) for r20 in (6.0, 10.0, 14.0)]
    g3 = all(p > 1.0 for p in gpfs) and (float(np.median(gpfs)) >= 1.15)
    # G4：從全體個股期急跌池盲抽同天數 K 日對決
    pool_df = st_all[st_all["ret1"].between(-8.5, -2.5)]
    pool = sim_d2a(d_list, pool_df, cost=cost).to_numpy(float)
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
    bank, _ = build_bank()
    d_list, st = load_d2a_base()

    def mk(extra):
        def _fn(d_lo, r20):
            m = (st["close"] > st["ma60"]) & (st["prev_ret20"] >= r20) & st["ret1"].between(-8.5, d_lo)
            return st[m & extra]
        return _fn

    variants = [
        ("D2-A1 強勢多頭急跌錯殺(原版)", pd.Series(True, index=st.index)),
        ("D2-A2 急跌錯殺 ＋ 下影承接(≥20%)", st["lower_shad"] >= 0.20),
        ("D2-A3 急跌錯殺 ＋ 昨法人買超", st["prev_inst_buy"]),
        ("D2-A4 急跌錯殺 ＋ 縮量不恐慌(vr20≤1.5)", st["vr20"] <= 1.5),
    ]
    lines = ["⚡ <b>D2-A 強勢股急跌錯殺反彈 (個股期0.10%｜5年｜100萬×2槽10萬)</b>", "━━━━━━━━━━━━━━"]
    best = None
    for name, msk in variants:
        sc, se, flg, inf = audit_d2a(d_list, st, mk(msk), cost=0.10)
        sh = (float(se.mean()) / float(se.std()) * np.sqrt(242.0)) if float(se.std()) > 0 else 0.0
        lines.append(
            f"• <b>{name}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 5年淨值 <b>{float(se.sum()):+.1f}%</b> (IS {inf.get('is',0):+.1f}% / OOS <b>{inf.get('oos',0):+.1f}%</b>, PF {inf.get('oos_pf',0):.2f})｜"
            f"Sharpe {sh:.2f}｜p={inf.get('p',1):.4f}｜MC95 {inf.get('mc95',0):.2f}% ({inf.get('n',0)}日)"
        )
        if best is None or (sc, sh) > (best[0], best[4]):
            best = (sc, name, flg, inf, sh, se)

    sc, bname, (g1, g2, g3, g4, g5), inf, _, bse = best
    lines.extend([
        "",
        f"🏆 <b>優選【{bname}】五關明細 ({sc}/5 關)</b>",
        f"• G1 分段：{'✅' if g1 else '❌'} IS {inf['is']:+.1f}% / OOS {inf['oos']:+.1f}% (PF {inf['oos_pf']:.2f}) / 3段 {[round(x,1) for x in inf['th']]}",
        f"• G2 去極端/雙倍滑：{'✅' if g2 else '❌'} 去Top5% PF {inf['nt_pf']:.2f} / 扣0.20% PF {inf['hc_pf']:.2f}",
        f"• G3 2D高原：{'✅' if g3 else '❌'} 全正={inf['all_pos']} / 中位PF {inf['med_pf']:.2f}",
        f"• G4 盲抽置換：{'✅' if g4 else '❌'} <b>p = {inf['p']:.4f}</b>",
        f"• G5 環狀MC5000：{'✅' if g5 else '❌'} MC95 {inf['mc95']:.2f}% / MC99 {inf['mc99']:.2f}% / 正路徑 {inf['pos']:.1f}%",
    ])
    # 順手用 Feature Bank 掃出最強總體濾網 (剔除絕對點位欄位)
    clean_bank = bank.drop(columns=[c for c in ("prev_txo_max_call_oi_strike", "prev_txo_max_put_oi_strike") if c in bank.columns])
    scan_df = scan_strategy_features(clean_bank, bse, min_n=40).head(4)
    lines.append("")
    lines.append("🧬 <b>Feature Bank 總體濾網 Top 4</b>")
    for _, r in scan_df.iterrows():
        lines.append(f"• <code>{r['feature']}</code>：{r['better_side']}勝｜低PF {r['lo_pf']:.2f} vs 高PF {r['hi_pf']:.2f}")

    rep = "\n".join(lines)
    print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
