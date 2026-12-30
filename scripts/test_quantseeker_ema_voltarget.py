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

def load_qs_bars():
    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "open", "max", "min", "close", "volume"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx = tx[tx["date"] >= "2021-06-01"].copy()
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close", "volume"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    tx = tx.dropna(subset=["open", "max", "min", "close"]).query("close > 0")
    tx["ts"] = pd.to_datetime(tx["date"] + " " + tx["t5"])
    tx = tx.sort_values(["ts", "volume"]).drop_duplicates("ts", keep="last")

    # 日線 (08:45~13:45)：訊號於當日 13:45 收盤才生效
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:45")]
    d = day.groupby("date").agg(dh=("max", "max"), dl=("min", "min"), dc=("close", "last")).sort_index()
    hl_sq = np.log(d["dh"] / d["dl"].replace(0, np.nan)) ** 2
    d["rv_pk20"] = np.sqrt(hl_sq.rolling(20, min_periods=10).mean() / (4.0 * np.log(2.0)) * 242.0) * 100.0
    d["ready_ts"] = pd.to_datetime(d.index + " 13:45:00")

    # 日夜連續 60m K 棒
    tx["b60"] = tx["ts"].dt.floor("60min")
    h = tx.groupby("b60").agg(
        o=("open", "first"), hi=("max", "max"), lo=("min", "min"), c=("close", "last"),
        ts_end=("ts", "max"), date=("date", "last"), cnt=("close", "count")
    ).query("cnt >= 10").sort_values("ts_end").reset_index(drop=True)
    return d, h

def build_pos_series(d_df, h_df, mode="qs1", scale=1.0, target_vol=9.0):
    d = d_df[["dc", "rv_pk20", "ready_ts"]].copy()
    e10 = d["dc"].ewm(span=max(5, int(round(10 * scale))), adjust=False).mean()
    e20 = d["dc"].ewm(span=max(8, int(round(20 * scale))), adjust=False).mean()
    e60 = d["dc"].ewm(span=max(20, int(round(60 * scale))), adjust=False).mean()
    d["v_d10"] = np.where(d["dc"] >= e10, 1, -1)
    d["v_d20"] = np.where(d["dc"] >= e20, 1, -1)
    d["v_d60"] = np.where(d["dc"] >= e60, 1, -1)

    m = pd.merge_asof(h_df, d.sort_values("ready_ts"), left_on="ts_end", right_on="ready_ts", direction="backward")
    he40 = m["c"].ewm(span=max(15, int(round(40 * scale))), adjust=False).mean()
    he120 = m["c"].ewm(span=max(40, int(round(120 * scale))), adjust=False).mean()
    vh1 = np.where(m["c"] >= he40, 1, -1)
    vh2 = np.where(m["c"] >= he120, 1, -1)

    vd10 = m["v_d10"].fillna(0).to_numpy(int)
    vd20 = m["v_d20"].fillna(0).to_numpy(int)
    vd60 = m["v_d60"].fillna(0).to_numpy(int)
    rv = m["rv_pk20"].fillna(18.0).clip(8.0, 45.0).to_numpy(float)
    cl = m["c"].to_numpy(float)

    n = len(m)
    pos = np.zeros(n, dtype=int)
    curr_k = 0
    for i in range(n):
        if vd20[i] == 0:
            pos[i] = 0; continue
        if mode == "qs1":
            curr_k = 2 * int(vd20[i])
        elif mode == "qs2":
            vt = int(vd10[i] + vd20[i] + vd60[i])
            curr_k = (2 if abs(vt) == 3 else 1) * (1 if vt > 0 else -1)
        elif mode == "qs3":
            vt = int(vd20[i] + vh1[i] + vh2[i])
            curr_k = (2 if abs(vt) == 3 else 1) * (1 if vt > 0 else -1)
        elif mode == "qs4":
            vt = int(vd20[i] + vh1[i] + vh2[i])
            v_ratio = vt / 3.0  # ±1.0 或 ±0.333
            unit_w = (cl[i] * 10.0) / 1_000_000.0
            raw_k = v_ratio * (target_vol / rv[i]) / max(unit_w, 0.05)
            tgt_k = int(np.clip(np.round(raw_k), -3, 3))
            if tgt_k == 0:
                tgt_k = 1 if vt > 0 else -1
            # 換倉緩衝：反手必換，同向須口數差距 >= 2 才調倉以節省摩擦
            if curr_k == 0 or (tgt_k * curr_k < 0) or abs(tgt_k - curr_k) >= 2:
                curr_k = tgt_k
        pos[i] = curr_k
    return m, pos

def eval_pnl(m, pos, d_list, one_way_pct=0.015):
    # i 收盤算訊號 -> i+1 開盤成交 -> 抱到 i+2 開盤結算損益
    o = m["o"].to_numpy(float)
    dt_exec = m["date"].to_numpy()[1:-1]
    p_act = pos[:-2].astype(float)
    p_prev = np.insert(p_act[:-1], 0, 0.0)
    turn_k = np.abs(p_act - p_prev)
    exec_o = o[1:-1]
    d_pts = o[2:] - exec_o

    gross_bar = p_act * d_pts * 0.001
    cost_bar = turn_k * exec_o * one_way_pct * 1e-5
    net_bar = gross_bar - cost_bar

    mask_22 = dt_exec >= "2022-01-01"
    df_b = pd.DataFrame({"date": dt_exec[mask_22], "net": net_bar[mask_22],
                         "gross": gross_bar[mask_22], "cost": cost_bar[mask_22], "turn": turn_k[mask_22]})
    g_day = df_b.groupby("date").sum()
    s_net = g_day["net"].reindex(d_list, fill_value=0.0)
    info_bar = {
        "gross": float(df_b["gross"].sum()), "cost": float(df_b["cost"].sum()),
        "turns_yr": float(df_b["turn"].sum() / 5.0),
        "avg_k": float(np.abs(p_act[mask_22]).mean()),
        "p_eval": p_act[mask_22], "dpts_eval": d_pts[mask_22],
    }
    return s_net, info_bar

def audit_qs(d_df, h_df, d_list, mode):
    m0, pos0 = build_pos_series(d_df, h_df, mode=mode, scale=1.0, target_vol=9.0)
    s_net, ib = eval_pnl(m0, pos0, d_list, one_way_pct=0.015)
    r = s_net.to_numpy(float); n = len(r); sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)

    act = r[r != 0]; tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    s_hc, _ = eval_pnl(m0, pos0, d_list, one_way_pct=0.030)
    hc_pf = pf_val(s_hc.to_numpy(float))
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)

    gpfs = []
    for sc in (0.75, 1.0, 1.25):
        for tv in (7.5, 9.0, 10.5):
            mp, pp = build_pos_series(d_df, h_df, mode=mode, scale=sc, target_vol=tv)
            sp_s, _ = eval_pnl(mp, pp, d_list, one_way_pct=0.015)
            gpfs.append(pf_val(sp_s.to_numpy(float)))
    g3 = all(x > 1.0 for x in gpfs) and (float(np.median(gpfs)) >= 1.15)

    # G4: 5日(100根60m)市場區塊隨機重排對決 (保留相同淨多空曝險與換倉成本，純檢驗擇時能力)
    p_ev, dp_ev = ib["p_eval"], ib["dpts_eval"]
    m_len = len(dp_ev); blk = 100; n_blk = int(np.ceil(m_len / blk))
    rng = np.random.default_rng(42)
    null_nets = []
    for _ in range(5000):
        starts = rng.integers(0, m_len, size=n_blk)
        idx = np.concatenate([np.arange(s, s + blk) % m_len for s in starts])[:m_len]
        null_nets.append(float((p_ev * dp_ev[idx]).sum() * 0.001) - ib["cost"])
    pval = float((np.asarray(null_nets) >= float(r.sum())).mean())
    g4 = pval <= 0.05

    nb = int(np.ceil(n / 10))
    mdds, sums = [], []
    for _ in range(5000):
        idx = np.concatenate([np.arange(s, s + 10) % n for s in rng.integers(0, n, size=nb)])[:n]
        mdds.append(mdd_val(r[idx])); sums.append(float(r[idx].sum()))
    mc95, mc99 = float(np.percentile(mdds, 95)), float(np.percentile(mdds, 99))
    pos_r = float((np.array(sums) > 0).mean() * 100.0)
    g5 = (mc95 <= 8.0) and (mc99 <= 12.0) and (pos_r >= 90.0)

    inf = {**ib, "is": is_s, "oos": oos_s, "oos_pf": oos_pf, "nt_pf": nt_pf, "hc_pf": hc_pf,
           "med_pf": float(np.median(gpfs)), "p": pval, "mc95": mc95, "mc99": mc99,
           "pos": pos_r, "pf": pf_val(r), "mdd": mdd_val(r)}
    return sum([g1, g2, g3, g4, g5]), s_net, (g1, g2, g3, g4, g5), inf

def main():
    d_df, h_df = load_qs_bars()
    d_list = sorted([dt for dt in d_df.index if dt >= "2022-01-01"])

    # 同曝險買進持有基準 (固定常駐 1.7 口微台做多)
    bh_pos = np.full(len(h_df), 2, dtype=int)
    s_bh, _ = eval_pnl(h_df, bh_pos, d_list, one_way_pct=0.015)
    bh_sh = float(s_bh.mean() / s_bh.std() * np.sqrt(242.0))

    lines = [
        "📚 <b>QuantSeeker 台指實證：多週期EMA等權投票 × 微台波動率目標 (2022~2026｜100萬基準)</b>",
        "━━━━━━━━━━━━━━",
        f"• 對照基準 B&H 長抱 2 口微台：5年淨值 <b>{float(s_bh.sum()):+.1f}%</b>｜Sharpe {bh_sh:.2f}｜實MDD <b>{mdd_val(s_bh):.1f}%</b>",
        "",
    ]
    best = None
    for lbl, m in [
        ("QS1 日線單一 EMA20 基準 (固定±2口)", "qs1"),
        ("QS2 日線三週期等權投票 (EMA10/20/60, ±1~2口)", "qs2"),
        ("QS3 日線+60分K 跨週期等權投票 (±1~2口)", "qs3"),
        ("QS4 跨週期投票 × Parkinson波動目標 (整數1~3口+緩衝)", "qs4"),
    ]:
        sc, s_net, flg, inf = audit_qs(d_df, h_df, d_list, m)
        sh = (float(s_net.mean()) / float(s_net.std()) * np.sqrt(242.0)) if float(s_net.std()) > 0 else 0.0
        lines.append(
            f"• <b>{lbl}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 5年淨利 <b>{float(s_net.sum()):+.1f}%</b> (毛利 {inf['gross']:+.1f}% / 成本 -{inf['cost']:.1f}%)｜PF {inf['pf']:.2f} (OOS {inf['oos_pf']:.2f})｜Sharpe <b>{sh:.2f}</b>\n"
            f"  └ 均持倉 {inf['avg_k']:.2f}口｜年換倉 {inf['turns_yr']:.0f}口次｜實MDD {inf['mdd']:.1f}%｜MC95 <b>{inf['mc95']:.1f}%</b>｜p={inf['p']:.4f}"
        )
        if best is None or (sc, sh) > (best[0], best[1]):
            best = (sc, sh, lbl, flg, inf, s_net)

    sc, _, bl, (g1, g2, g3, g4, g5), inf, bs = best
    yr_s = bs.groupby(bs.index.str.slice(0, 4)).sum()
    yr_txt = "｜".join([f"{y}:{v:+.1f}%" for y, v in yr_s.items()])
    lines.extend([
        "", f"🏆 <b>優選【{bl}】({sc}/5 關)</b>",
        f"• G1:{'✅' if g1 else '❌'} IS {inf['is']:+.1f}%/OOS {inf['oos']:+.1f}%｜G2:{'✅' if g2 else '❌'} 去極端PF {inf['nt_pf']:.2f}/雙倍成本PF {inf['hc_pf']:.2f}｜G3:{'✅' if g3 else '❌'} 中位PF {inf['med_pf']:.2f}",
        f"• G4:{'✅' if g4 else '❌'} 擇時p={inf['p']:.4f}｜G5:{'✅' if g5 else '❌'} MC95 {inf['mc95']:.1f}% / 正路徑 {inf['pos']:.1f}%",
        f"• 📅 逐年淨損益：{yr_txt}",
    ])
    rep = "\n".join(lines); print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
