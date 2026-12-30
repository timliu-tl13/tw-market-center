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

def load_jfe_pack():
    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "open", "max", "min", "close", "volume"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close", "volume"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    tx = tx.dropna(subset=["open", "close"]).query("close > 0")
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:45")].sort_values(["date", "t5", "volume"]).drop_duplicates(["date", "t5"], keep="last")

    vix_map = {}
    if os.path.exists("data/txo_features_5y.parquet"):
        tf = pd.read_parquet("data/txo_features_5y.parquet")
        tf["date"] = pd.to_datetime(tf["date"]).dt.strftime("%Y-%m-%d")
        vix_map = tf.drop_duplicates("date").set_index("date")["txo_vix"].to_dict()

    rows = []
    for dt, g in day.groupby("date"):
        p915 = g[g["t5"] <= "09:15"]
        p1300, p1315 = g[g["t5"] <= "13:00"], g[g["t5"] <= "13:15"]
        p1330, p1345 = g[g["t5"] <= "13:30"], g[g["t5"] <= "13:45"]
        if len(p915) < 10 or p1315.empty or p1345.empty or p1300.empty or p1330.empty:
            continue
        w_late1 = g[(g["t5"] > "13:15") & (g["t5"] <= "13:45")]
        w_late2 = g[(g["t5"] > "13:00") & (g["t5"] <= "13:30")]
        if w_late1.empty or w_late2.empty:
            continue
        rows.append({
            "date": dt, "o845": float(p915["open"].iloc[0]), "c915": float(p915["close"].iloc[-1]),
            "v30": float(p915["volume"].fillna(0).sum()),
            "c1300": float(p1300["close"].iloc[-1]), "c1315": float(p1315["close"].iloc[-1]),
            "c1330": float(p1330["close"].iloc[-1]), "c1345": float(p1345["close"].iloc[-1]),
            "hi_l1": float(w_late1["max"].max()), "lo_l1": float(w_late1["min"].min()),
            "hi_l2": float(w_late2["max"].max()), "lo_l2": float(w_late2["min"].min()),
            "vix": float(vix_map.get(dt, 18.0)),
        })
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df["prev_c"] = df["c1345"].shift(1)
    df["prev_vix"] = df["vix"].shift(1).fillna(18.0)
    df["v30_ma20"] = df["v30"].rolling(20, min_periods=10).mean().shift(1)
    df["vr30"] = (df["v30"] / df["v30_ma20"].replace(0, np.nan)).fillna(1.0)
    df["r_first_gap"] = (df["c915"] / df["prev_c"] - 1.0) * 100.0
    df["r_first_intra"] = (df["c915"] / df["o845"] - 1.0) * 100.0
    return df

def sim_jfe(df_sub, mode="j1", thr=0.15, vr_min=1.15, sl_pct=0.50, fee_pct=0.012, slip_pts_side=1.0):
    rets, pts_gross = [], []
    for _, r in df_sub.iterrows():
        sig_r = r["r_first_intra"] if mode == "j3" else r["r_first_gap"]
        if pd.isna(sig_r):
            rets.append(0.0); continue
        if mode == "j4" and not ((r["vr30"] >= vr_min) or (r["prev_vix"] >= 20.0)):
            rets.append(0.0); continue
        side = 1.0 if sig_r >= thr else (-1.0 if (sig_r <= -thr and mode != "j2") else 0.0)
        if side == 0.0:
            rets.append(0.0); continue

        ep = r["c1300"] if mode == "j3" else r["c1315"]
        xp = r["c1330"] if mode == "j3" else r["c1345"]
        hi = r["hi_l2"] if mode == "j3" else r["hi_l1"]
        lo = r["lo_l2"] if mode == "j3" else r["lo_l1"]
        if side > 0 and lo <= ep * (1.0 - sl_pct / 100.0):
            raw_pts = -ep * (sl_pct / 100.0)
        elif side < 0 and hi >= ep * (1.0 + sl_pct / 100.0):
            raw_pts = -ep * (sl_pct / 100.0)
        else:
            raw_pts = side * (xp - ep)

        pts_gross.append(raw_pts)
        cost_pct = fee_pct + (2.0 * slip_pts_side / ep * 100.0)
        rets.append((raw_pts / ep * 100.0) - cost_pct)
    return np.asarray(rets, dtype=float), np.asarray(pts_gross, dtype=float)

def audit_jfe(df5, mode, lev=0.45):
    base, g_pts = sim_jfe(df5, mode=mode, thr=0.15, vr_min=1.15, slip_pts_side=1.0)
    r = base * lev; n = len(r); sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
    act = r[r != 0]; k = len(act)
    if k < 25: return 0, r, (False,)*5, {"n": k}
    tk = max(1, int(np.ceil(k * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(sim_jfe(df5, mode=mode, thr=0.15, vr_min=1.15, slip_pts_side=2.0)[0] * lev)
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
    gpfs = [pf_val(sim_jfe(df5, mode=mode, thr=t, vr_min=v, slip_pts_side=1.0)[0])
            for t in (0.05, 0.15, 0.25) for v in (1.05, 1.15, 1.25)]
    g3 = all(p > 1.0 for p in gpfs) and (float(np.median(gpfs)) >= 1.15)

    # G4: 全交易日尾盤 13:15~13:45 隨機多空盲抽置換
    ep_col = "c1300" if mode == "j3" else "c1315"
    xp_col = "c1330" if mode == "j3" else "c1345"
    raw_l = ((df5[xp_col] - df5[ep_col]) / df5[ep_col] * 100.0).to_numpy(float)
    c_arr = (0.012 + 2.0 / df5[ep_col] * 100.0).to_numpy(float)
    rng = np.random.default_rng(42)
    if mode == "j2":
        pool = (raw_l - c_arr) * lev
        sims = [rng.choice(pool, size=k, replace=False).sum() for _ in range(5000)]
    else:
        idx_all = np.arange(n)
        sims = []
        for _ in range(5000):
            pick = rng.choice(idx_all, size=k, replace=False)
            sgn = rng.choice([-1.0, 1.0], size=k)
            sims.append(float(((sgn * raw_l[pick] - c_arr[pick]) * lev).sum()))
    pval = float((np.asarray(sims) >= float(r.sum())).mean())
    g4 = pval <= 0.05

    nb = int(np.ceil(n / 10))
    mdds, sums = [], []
    for _ in range(5000):
        idx = np.concatenate([np.arange(s, s + 10) % n for s in rng.integers(0, n, size=nb)])[:n]
        mdds.append(mdd_val(r[idx])); sums.append(float(r[idx].sum()))
    mc95 = float(np.percentile(mdds, 95)); pos_r = float((np.array(sums) > 0).mean() * 100.0)
    g5 = (mc95 <= 8.0) and (pos_r >= 90.0)
    inf = {"is": is_s, "oos": oos_s, "oos_pf": oos_pf, "nt_pf": nt_pf, "hc_pf": hc_pf,
           "med_pf": float(np.median(gpfs)), "p": pval, "mc95": mc95, "pos": pos_r,
           "n": k, "pf": pf_val(r), "wr": float((act > 0).mean() * 100),
           "avg_g_pts": float(g_pts.mean()) if len(g_pts) else 0.0}
    return sum([g1, g2, g3, g4, g5]), r, (g1, g2, g3, g4, g5), inf

def eval_holiday_placebo(df_all):
    d = df_all.dropna(subset=["prev_c"]).copy().reset_index(drop=True)
    d["dt"] = pd.to_datetime(d["date"])
    d["yr"] = d["dt"].dt.year
    d["cc_ret"] = (d["c1345"] / d["prev_c"] - 1.0) * 100.0
    d["gap_days"] = (d["dt"].shift(-1) - d["dt"]).dt.days.fillna(1)

    # 1. 西曆聖誕老人視窗 (每年最後5日 + 次年頭2日)
    santa_rets, santa_d1red = [], []
    yrs = sorted(d["yr"].unique())
    used_idx = set()
    for y in yrs:
        idx_y = d.index[d["yr"] == y].to_numpy()
        idx_n = d.index[d["yr"] == y + 1].to_numpy()
        if len(idx_y) >= 5 and len(idx_n) >= 2:
            win = np.concatenate([idx_y[-5:], idx_n[:2]])
            used_idx.update(win.tolist())
            w_sum = float(d.loc[win, "cc_ret"].sum()) - 0.03
            santa_rets.append((y, w_sum))
            if float(d.loc[win[0], "cc_ret"]) < 0:
                santa_d1red.append((y, float(d.loc[win[1:], "cc_ret"].sum()) - 0.03))

    # 2. 農曆春節封關視窗 (偵測 1~2 月連續休市 >= 6 日之封關日：前5日 + 開紅盤2日)
    lny_rets = []
    lny_anchors = d.index[(d["dt"].dt.month.isin([1, 2])) & (d["gap_days"] >= 6)].to_numpy()
    for a in lny_anchors:
        if a >= 4 and a + 2 < len(d):
            win = np.arange(a - 4, a + 3)
            used_idx.update(win.tolist())
            lny_rets.append((int(d.loc[a, "yr"]), float(d.loc[win, "cc_ret"].sum()) - 0.03))

    # VolPred 假日期對照組：從非節日區間隨機抽相同次數之「連續7交易日」比總和
    valid_starts = [i for i in range(len(d) - 7) if not any((i + k) in used_idx for k in range(7))]
    cc = d["cc_ret"].to_numpy(float)
    win7_pool = np.array([cc[i:i + 7].sum() - 0.03 for i in valid_starts])
    rng = np.random.default_rng(42)

    out = []
    for tag, arr in [("🎄 西曆聖誕跨年7日(末5+初2)", santa_rets), ("🧧 農曆春節封關7日(封關前5+開紅盤2)", lny_rets)]:
        if not arr: continue
        vals = np.array([x[1] for x in arr])
        k = len(vals)
        p_placebo = float((np.array([rng.choice(win7_pool, size=k, replace=False).mean() for _ in range(5000)]) >= vals.mean()).mean())
        detail = "｜".join([f"{y}:{v:+.1f}%" for y, v in arr])
        out.append(f"• <b>{tag}</b> ({k}次)\n  └ 均報酬 <b>{vals.mean():+.2f}%</b>｜勝率 {(vals>0).mean()*100:.0f}%｜假日期p=<b>{p_placebo:.4f}</b>\n  └ 歷年：{detail}")
    if santa_d1red:
        v2 = np.array([x[1] for x in santa_d1red])
        out.append(f"• <b>🎄 聖誕首日收黑後6日</b> ({len(v2)}次) ➔ 均報酬 <b>{v2.mean():+.2f}%</b>｜勝率 {(v2>0).mean()*100:.0f}%")
    return out

def main():
    df_all = load_jfe_pack()
    df5 = df_all[df_all["date"] >= "2022-01-01"].dropna(subset=["prev_c"]).reset_index(drop=True)
    lines = [
        f"⏱️ <b>Part 1：JFE「早盤30m預測尾盤30m」台指5年審計 ({len(df5)}日｜2口微台｜含稅+單邊1點滑價)</b>",
        "━━━━━━━━━━━━━━",
    ]
    best = None
    for lbl, m in [
        ("J1 原版雙向 (昨收→09:15 預測 13:15→13:45)", "j1"),
        ("J2 台大純多版 (昨收→09:15漲 ➔ 13:15做多)", "j2"),
        ("J3 現貨收盤前 (08:45→09:15 預測 13:00→13:30)", "j3"),
        ("J4 爆量/高波加強 (早盤量≥1.15x或VIX≥20雙向)", "j4"),
    ]:
        sc, r, flg, inf = audit_jfe(df5, m)
        sh = (float(r.mean()) / float(r.std()) * np.sqrt(242.0)) if float(r.std()) > 0 else 0.0
        lines.append(
            f"• <b>{lbl}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 5年淨值 <b>{float(r.sum()):+.1f}%</b> (PF {inf.get('pf',0):.2f}, OOS PF {inf.get('oos_pf',0):.2f})｜Sharpe {sh:.2f}\n"
            f"  └ 均毛利 <b>{inf.get('avg_g_pts',0):+.1f}點</b>｜單邊2點滑PF {inf.get('hc_pf',0):.2f}｜p={inf.get('p',1):.4f}｜MC95 {inf.get('mc95',0):.2f}% ({inf.get('n',0)}筆)"
        )
        if best is None or (sc, sh) > (best[0], best[1]):
            best = (sc, sh, lbl, flg, inf, r)

    sc, _, bl, (g1, g2, g3, g4, g5), inf, br = best
    yr_s = pd.Series(br, index=df5["date"]).groupby(df5["date"].str.slice(0, 4)).sum()
    yr_txt = "｜".join([f"{y}:{v:+.1f}%" for y, v in yr_s.items()])
    lines.extend([
        "", f"🏆 <b>JFE 優選【{bl}】({sc}/5 關)</b>",
        f"• G1:{'✅' if g1 else '❌'} IS {inf['is']:+.1f}%/OOS {inf['oos']:+.1f}%｜G2:{'✅' if g2 else '❌'} 去極端PF {inf['nt_pf']:.2f}/2點滑PF {inf['hc_pf']:.2f}｜G3:{'✅' if g3 else '❌'} 中位PF {inf['med_pf']:.2f}",
        f"• G4:{'✅' if g4 else '❌'} p={inf['p']:.4f}｜G5:{'✅' if g5 else '❌'} MC95 {inf['mc95']:.2f}% / 正路徑 {inf['pos']:.1f}%",
        f"• 📅 逐年：{yr_txt}",
        "", "🎅 <b>Part 2：聖誕跨年 vs 農曆封關「假日期對照檢定」(扣0.03%｜全樣本)</b>",
        "━━━━━━━━━━━━━━",
        *eval_holiday_placebo(df_all),
    ])
    rep = "\n".join(lines); print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
