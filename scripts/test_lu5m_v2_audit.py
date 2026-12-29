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
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text[:3800], "parse_mode": "HTML"}, timeout=15)
    if r.status_code != 200:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": re.sub(r"<[^>]+>", "", text)[:3800]}, timeout=15)

def pf_val(arr):
    a = np.asarray(arr, dtype=float)
    a = a[a != 0]
    if len(a) == 0: return 0.0
    gp, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
    return gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)

def mdd_val(arr):
    eq = np.cumsum(np.asarray(arr, dtype=float))
    if len(eq) == 0: return 0.0
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    return float((pk - eq).max())

def extract_5m_events():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")
    day = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].dropna(subset=["close"])
    tx_d = day[day["hhmm"] <= 1330].groupby("date")["close"].last().to_frame("tx_c")
    tx_d["tx_ma20"] = tx_d["tx_c"].rolling(20).mean()
    tx_d["prev_tx_bull"] = (tx_d["tx_c"] > tx_d["tx_ma20"]).shift(1).fillna(False)
    tx_d["prev_tx_c"] = tx_d["tx_c"].shift(1)
    day5 = day.join(tx_d[["prev_tx_c", "prev_tx_bull"]], on="date").dropna(subset=["prev_tx_c"])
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
    st = st.join(tx_d[["prev_tx_bull"]], on="date")
    ref = st.set_index(["code", "date"])[["prev_c", "next_o", "prev_tma20", "prev_lu", "prev_ret5", "prev_abv_ma20", "prev_tx_bull"]]

    ev_relock, ev_pre, seen_dates = [], [], set()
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

        m5["ev_lu"] = m5.groupby(["date", "code"])["h_chg"].cummax() >= 9.5
        m5["dip"] = m5["ev_lu"] & (m5["l_chg"] <= 8.9)
        m5["had_dip"] = m5.groupby(["date", "code"])["dip"].cummax()
        cb = m5[(m5["t_str"] >= "09:15") & (m5["t_str"] <= "13:15") & m5["had_dip"] & m5["chg"].between(8.5, 9.6)]
        if not cb.empty: ev_relock.append(cb[["date", "code", "t_str", "chg", "tg", "prev_tma20", "prev_lu", "prev_ret5", "prev_abv_ma20", "prev_tx_bull", "tx_chg"]])

        ca = m5[(m5["t_str"] >= "09:15") & (m5["t_str"] <= "11:30") & m5["chg"].between(7.8, 9.1)]
        if not ca.empty: ev_pre.append(ca.groupby(["date", "code"], as_index=False).first()[["date", "code", "t_str", "chg", "tg", "prev_tma20", "prev_lu", "prev_ret5", "prev_abv_ma20", "prev_tx_bull", "tx_chg"]])

    d_list = sorted(seen_dates)
    df_rel = pd.concat(ev_relock, ignore_index=True).query("-15 <= tg <= 22").sort_values(["date", "code", "t_str"]) if ev_relock else pd.DataFrame()
    df_pre = pd.concat(ev_pre, ignore_index=True).query("-15 <= tg <= 22").sort_values(["date", "code", "t_str"]).groupby(["date", "code"], as_index=False).first() if ev_pre else pd.DataFrame()
    return d_list, df_rel, df_pre

def build_daily_series(d_list, cand_df, cost_pct=0.35, max_slots=2, slot_weight=0.20):
    # slot_weight=0.20 代表 100萬本金每檔買 20萬 (最多2檔=40萬曝險)，亦同時回傳等權名目報酬
    s_eq = pd.Series(0.0, index=d_list)
    s_nom = pd.Series(0.0, index=d_list)
    if cand_df.empty:
        return s_nom, s_eq
    first_hit = cand_df.sort_values(["date", "code", "t_str"]).groupby(["date", "code"], as_index=False).first()
    picks = first_hit.sort_values(["date", "t_str"]).groupby("date").head(max_slots)
    for dt, grp in picks.groupby("date"):
        net_each = grp["tg"].to_numpy(float) - cost_pct
        s_nom.loc[dt] = float(net_each.mean())
        s_eq.loc[dt] = float((net_each * slot_weight).sum())
    return s_nom, s_eq

def fmt_dual(s_nom, s_eq):
    act = s_eq[s_eq != 0]
    n = len(act)
    if n == 0: return "0日"
    std = float(s_eq.std())
    sh = (float(s_eq.mean()) / std * np.sqrt(242.0)) if std > 0 else 0.0
    wr = float((act > 0).mean() * 100.0)
    return (
        f"實盤2×20萬淨值 <b>{float(s_eq.sum()):+.1f}%</b> (MDD <b>{mdd_val(s_eq):.1f}%</b>)｜"
        f"名目 {float(s_nom.sum()):+.1f}%｜Sharpe <b>{sh:.2f}</b>｜PF <b>{pf_val(s_eq):.2f}</b>｜勝 {wr:.1f}% ({n}日)"
    )

def main():
    d_list, df_rel, df_pre = extract_5m_events()
    n_days = len(d_list)

    # V0: 原版回封無濾網 (>=8.8%)
    c_v0 = df_rel[df_rel["chg"] >= 8.8]
    # V1: 首鎖回封 + 大盤保護 (昨未漲停 & 前5日<=20% & (昨大盤>MA20 或 盤中台指>-0.6%))
    mkt_ok_r = df_rel["prev_tx_bull"] | (df_rel["tx_chg"] > -0.60)
    c_v1 = df_rel[(df_rel["chg"] >= 8.8) & (~df_rel["prev_lu"]) & (df_rel["prev_ret5"] <= 20.0) & mkt_ok_r]
    # V2: 早中盤黃金窗回封 (09:15~12:30 避開尾盤虛封)
    c_v2 = c_v1[c_v1["t_str"] <= "12:30"]
    # V3: 早盤強勢首鎖準鎖衝刺 (09:15~11:30, 昨站上MA20, 均量>=3億, 非連板 + 大盤保護)
    mkt_ok_p = df_pre["prev_tx_bull"] | (df_pre["tx_chg"] > -0.50)
    c_v3 = df_pre[(~df_pre["prev_lu"]) & (df_pre["prev_ret5"] <= 18.0) & df_pre["prev_abv_ma20"] & (df_pre["prev_tma20"] >= 3.0) & mkt_ok_p]
    # V4: 雙軌聯集 (V2 回封優先 + V3 早盤準鎖補槽，同日同股不重複，最多 2 槽)
    c_v4 = pd.concat([c_v2, c_v3], ignore_index=True)

    variants = [
        ("V0 原版打開回封(無濾網)", c_v0),
        ("V1 首鎖回封＋大盤防崩濾網", c_v1),
        ("V2 黃金窗首鎖回封(≤12:30)", c_v2),
        ("V3 早盤強勢準鎖衝刺(≤11:30)", c_v3),
        ("V4 雙軌聯集(V2回封∪V3準鎖)", c_v4),
    ]
    v_lines = []
    best_name, best_cand, best_eq, best_sh = "", c_v2, None, -99.0
    for vname, vdf in variants:
        sn, se = build_daily_series(d_list, vdf, cost_pct=0.35)
        v_lines.append(f"• {vname}\n  └ {fmt_dual(sn, se)}")
        std = float(se.std())
        sh = (float(se.mean()) / std * np.sqrt(242.0)) if std > 0 else -99.0
        if vname != "V0 原版打開回封(無濾網)" and sh > best_sh:
            best_sh, best_name, best_cand, best_eq = sh, vname, vdf, se

    # 對最佳防炸板策略跑正規五關審計 (以 100萬本金 2×20萬槽位 r_eq 審計)
    r = best_eq.to_numpy(float)
    sp = int(n_days * 0.6)
    is_sum, oos_sum, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    thirds = [float(x.sum()) for x in np.array_split(r, 3)]
    g1_ok = (is_sum > 0) and (oos_sum > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in thirds) >= 2)

    act_r = r[r != 0]
    top_k = max(1, int(np.ceil(len(act_r) * 0.05)))
    no_top_pf = pf_val(np.sort(act_r)[:-top_k])
    _, se_high_cost = build_daily_series(d_list, best_cand, cost_pct=0.45)
    pf_hc = pf_val(se_high_cost)
    g2_ok = (no_top_pf >= 1.05) and (pf_hc >= 1.10)

    grid_pfs = []
    for chg_lo in (8.6, 8.8, 9.0):
        for r5_hi in (16.0, 20.0, 24.0):
            cg = df_rel[(df_rel["chg"] >= chg_lo) & (~df_rel["prev_lu"]) & (df_rel["prev_ret5"] <= r5_hi) & mkt_ok_r & (df_rel["t_str"] <= "12:30")]
            _, seg = build_daily_series(d_list, cg, cost_pct=0.35)
            grid_pfs.append(pf_val(seg))
    g3_ok = all(p > 1.0 for p in grid_pfs) and (float(np.median(grid_pfs)) >= 1.15)

    # G4: 從全體無濾網 5m 觸板/準鎖池每日隨機盲抽同天數 K 日對決
    _, pool_all_eq = build_daily_series(d_list, pd.concat([df_rel, df_pre], ignore_index=True), cost_pct=0.35)
    pool_arr = pool_all_eq.to_numpy(float)
    rng = np.random.default_rng(42)
    k_act = int((r != 0).sum())
    obs_sum = float(r.sum())
    perm_sums = np.array([rng.choice(pool_arr, size=k_act, replace=False).sum() for _ in range(5000)])
    p_val = float((perm_sums >= obs_sum).mean())
    g4_ok = p_val <= 0.05

    blk = 10
    n_blk = int(np.ceil(n_days / blk))
    mc_mdds, mc_sums = [], []
    for _ in range(5000):
        st_idx = rng.integers(0, n_days, size=n_blk)
        idx = np.concatenate([np.arange(s, s + blk) % n_days for s in st_idx])[:n_days]
        mc_mdds.append(mdd_val(r[idx]))
        mc_sums.append(float(r[idx].sum()))
    mc95, mc99 = float(np.percentile(mc_mdds, 95)), float(np.percentile(mc_mdds, 99))
    pos_rate = float((np.array(mc_sums) > 0).mean() * 100.0)
    noise_pfs = [pf_val(act_r * (1.0 + rng.normal(0, 0.08, size=len(act_r)))) for _ in range(300)]
    p05_n = float(np.percentile(noise_pfs, 5))
    g5_ok = (mc95 <= 8.0) and (mc99 <= 12.0) and (pos_rate >= 90.0) and (p05_n >= 1.05)

    _, se_ssf = build_daily_series(d_list, best_cand, cost_pct=0.10)
    score = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    msg = "\n".join([
        f"🔥 <b>5分K 鎖漲停／回封隔日沖 v2 防炸板壓測 ({d_list[0]}~{d_list[-1]}｜{n_days}日｜扣現股0.35%)</b>",
        "━━━━━━━━━━━━━━",
        *v_lines,
        f"  <i>(註：若優選版改走個股期摩擦0.10%，2×20萬實盤淨值為 <b>{float(se_ssf.sum()):+.1f}%</b> / PF {pf_val(se_ssf):.2f})</i>",
        "",
        f"🏆 <b>優選【{best_name}】五關審計 ({score}/5 關｜100萬本金×2槽20萬)</b>",
        f"• G1 分段存活：{'✅' if g1_ok else '❌'} IS {is_sum:+.1f}% / OOS {oos_sum:+.1f}% (PF {oos_pf:.2f}) / 3段 {[round(x,1) for x in thirds]}",
        f"• G2 去極端＆重滑價：{'✅' if g2_ok else '❌'} 去Top5% PF {no_top_pf:.2f} / 扣0.45%重成本 PF {pf_hc:.2f}",
        f"• G3 2D高原：{'✅' if g3_ok else '❌'} 9組全正={all(p>1 for p in grid_pfs)} / 中位PF {float(np.median(grid_pfs)):.2f}",
        f"• G4 盲抽置換(5000次)：{'✅' if g4_ok else '❌'} <b>p = {p_val:.4f}</b>",
        f"• G5 環狀MC5000(實盤倉位)：{'✅' if g5_ok else '❌'} MC95 MDD <b>{mc95:.2f}%</b> / MC99 {mc99:.2f}% / 正路徑 {pos_rate:.1f}% / 雜訊P05-PF {p05_n:.2f}",
    ])
    print(msg)
    send_tg_safe(msg)

if __name__ == "__main__":
    main()
