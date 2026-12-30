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

def fetch_spot_series(dates_idx):
    # 優先嘗試抓取加權指數 (^TWII) 真實日收盤以精確計算 Carry；失敗則退回本地 0050 比例錨定
    try:
        url = "https://query1.finance.yahoo.com/v8/finance/chart/%5ETWII?period1=1609459200&period2=1800000000&interval=1d"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        js = r.json()["chart"]["result"][0]
        ts = pd.to_datetime(js["timestamp"], unit="s", utc=True).tz_convert("Asia/Taipei").strftime("%Y-%m-%d")
        cl = pd.Series(js["indicators"]["quote"][0]["close"], index=ts, dtype=float)
        cl = cl[~cl.index.duplicated(keep="last")].dropna()
        if len(cl) >= 800:
            return cl.reindex(dates_idx).ffill(), "TWII現貨"
    except Exception:
        pass
    st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "close"])
    st["code"] = st["code"].astype(str).str.strip()
    e50 = st[st["code"] == "0050"].copy()
    e50["date"] = pd.to_datetime(e50["date"]).dt.strftime("%Y-%m-%d")
    e50["close"] = pd.to_numeric(e50["close"], errors="coerce")
    s50 = e50.drop_duplicates("date").set_index("date")["close"].reindex(dates_idx).ffill()
    return s50, "0050代理"

def load_daily_dataset():
    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "open", "max", "min", "close", "volume"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close", "volume"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    tx = tx.dropna(subset=["open", "max", "min", "close"]).query("close > 0")
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:45")].sort_values(["date", "t5", "volume"]).drop_duplicates(["date", "t5"], keep="last")

    d = day.groupby("date").agg(o=("open", "first"), h=("max", "max"), l=("min", "min"), c=("close", "last")).sort_index()
    c1330 = day[day["t5"] <= "13:30"].groupby("date")["close"].last()
    d["c1330"] = c1330.reindex(d.index).fillna(d["c"])

    # 60m 尾盤趨勢票 (13:45 收盤當下已知)
    day["ts"] = pd.to_datetime(day["date"] + " " + day["t5"])
    h60 = day.groupby(day["ts"].dt.floor("60min")).agg(date=("date", "last"), c=("close", "last")).reset_index(drop=True)
    h60["e40"] = h60["c"].ewm(span=40, adjust=False).mean()
    h60["e120"] = h60["c"].ewm(span=120, adjust=False).mean()
    h60["vote60"] = np.where(h60["c"] >= h60["e40"], 0.5, -0.5) + np.where(h60["c"] >= h60["e120"], 0.5, -0.5)
    d["vote60"] = h60.groupby("date")["vote60"].last().reindex(d.index).fillna(0.0)

    tf = pd.read_parquet("data/txo_features_5y.parquet")
    tf["date"] = pd.to_datetime(tf["date"]).dt.strftime("%Y-%m-%d")
    d["vix"] = tf.drop_duplicates("date").set_index("date")["txo_vix"].reindex(d.index).ffill().bfill()

    spot, spot_src = fetch_spot_series(d.index)
    if spot_src == "0050代理":
        ratio = (d["c1330"] / spot).rolling(240, min_periods=60).median().shift(1).bfill()
        spot = spot * ratio
    d["carry_pct"] = (spot - d["c1330"]) / d["c1330"] * 100.0
    hl_sq = np.log(d["h"] / d["l"].replace(0, np.nan)) ** 2
    d["rv_pk20"] = np.sqrt(hl_sq.rolling(20, min_periods=10).mean() / (4.0 * np.log(2.0)) * 242.0) * 100.0
    return d, spot_src

def eval_daily_pos(d, pos_k, eval_from="2022-01-01", one_way_pct=0.015):
    # pos_k[i] 為第 i 日收盤決策之微台口數 -> i+1 開盤建/調倉 -> 逐日盯市結算至 i+2 開盤
    o = d["o"].to_numpy(float)
    dt = d.index.to_numpy()[1:-1]
    p_act = np.asarray(pos_k[:-2], dtype=float)
    p_prev = np.insert(p_act[:-1], 0, 0.0)
    turn_k = np.abs(p_act - p_prev)
    exec_o = o[1:-1]
    d_pts = o[2:] - exec_o

    gross = p_act * d_pts * 0.001
    cost = turn_k * exec_o * one_way_pct * 1e-5
    net = gross - cost
    msk = dt >= eval_from
    return pd.Series(net[msk], index=dt[msk]), {
        "gross": float(gross[msk].sum()), "cost": float(cost[msk].sum()),
        "turns_yr": float(turn_k[msk].sum() / 5.0),
        "act_days": int((p_act[msk] != 0).sum()),
        "p_eval": p_act[msk], "dpts_eval": d_pts[msk],
    }

def gen_vix_drop_pos(d, drop_pct=25.0, hold_d=20, sl_pct=3.5):
    vix = d["vix"].to_numpy(float)
    v_max25 = pd.Series(vix).rolling(25, min_periods=15).max().to_numpy(float)
    v_med = pd.Series(vix).expanding(60).median().shift(1).bfill().to_numpy(float)
    o, lo = d["o"].to_numpy(float), d["l"].to_numpy(float)
    n = len(d); pos = np.zeros(n, dtype=int)
    rem, cooldown, ep = 0, 0, 0.0
    for i in range(25, n):
        if rem > 0:
            # 檢查當日是否觸及保護停損 (觸發則當日收盤發出平倉訊號，隔早開盤離場)
            if ep > 0 and lo[i] <= ep * (1.0 - sl_pct / 100.0):
                rem = 0
            else:
                rem -= 1
            pos[i] = 2 if rem > 0 else 0
            continue
        if cooldown > 0:
            cooldown -= 1
        dd_vix = (vix[i] / v_max25[i] - 1.0) * 100.0 if v_max25[i] > 0 else 0.0
        if cooldown == 0 and (v_max25[i] >= v_med[i] * 1.10) and (dd_vix <= -drop_pct):
            rem = hold_d
            cooldown = max(20, hold_d)
            ep = o[min(i + 1, n - 1)]
            pos[i] = 2
    return pos

def gen_carry_pos(d, mode="c2a", win_ma=240, z_thr=1.0):
    cp = d["carry_pct"]
    n = len(d); pos = np.zeros(n, dtype=int)
    if mode == "c2a":
        # Koijen 12M 滾動平均 Carry，僅於每月底評估是否高於歷史擴展中位數
        c_ma = cp.rolling(int(win_ma), min_periods=100).mean()
        c_med = c_ma.expanding(120).median().shift(1)
        ym = pd.Series(d.index.str.slice(0, 7), index=d.index)
        is_eom = (ym != ym.shift(-1)).to_numpy()
        curr = 0
        for i in range(n):
            if is_eom[i] and pd.notna(c_ma.iloc[i]) and pd.notna(c_med.iloc[i]):
                curr = 2 if c_ma.iloc[i] > c_med.iloc[i] else 0
            pos[i] = curr
    else:
        # 去季節性異常逆價差 Z-score (扣除過去同曆月擴展均值，消除 6~8 月除息扭曲)
        df_c = pd.DataFrame({"c": cp.to_numpy(float), "m": pd.to_datetime(d.index).month}, index=d.index)
        df_c["m_mean"] = df_c.groupby("m")["c"].transform(lambda x: x.expanding(10).mean().shift(1))
        adj = (df_c["c"] - df_c["m_mean"].fillna(df_c["c"].expanding(30).mean().shift(1)))
        z = (adj - adj.rolling(int(win_ma), min_periods=40).mean()) / (adj.rolling(int(win_ma), min_periods=40).std() + 1e-6)
        zv = z.to_numpy(float)
        curr = 0
        for i in range(n):
            if np.isnan(zv[i]): continue
            if zv[i] >= z_thr: curr = 2
            elif zv[i] <= 0.0: curr = 0
            pos[i] = curr
    return pos

def fit_predict_triclass(X_tr, y_tr, X_te, l2=1.5):
    mu = X_tr.mean(axis=0); sd = X_tr.std(axis=0) + 1e-6
    Z_tr = np.column_stack([np.ones(len(X_tr)), (X_tr - mu) / sd])
    Z_te = np.column_stack([np.ones(len(X_te)), (X_te - mu) / sd])
    n, dim = Z_tr.shape
    Y = np.eye(3)[y_tr]
    # 方向性真實樣本 (多/空) 賦予 1.5x 訓練權重
    sw = np.where(y_tr == 1, 1.0, 1.5)[:, None]
    W = np.zeros((dim, 3))
    reg_m = np.ones((dim, 3)); reg_m[0, :] = 0.0
    for _ in range(45):
        lg = Z_tr @ W; lg -= lg.max(axis=1, keepdims=True)
        P = np.exp(lg); P /= P.sum(axis=1, keepdims=True)
        W -= 0.25 * ((Z_tr.T @ ((P - Y) * sw)) / n + (l2 / n) * (W * reg_m))
    lg_t = Z_te @ W; lg_t -= lg_t.max(axis=1, keepdims=True)
    P_t = np.exp(lg_t); P_t /= P_t.sum(axis=1, keepdims=True)
    return P_t

def gen_wf_triclass_pos(d, use_vol_tgt=False, conf_thr=0.18, train_w=240, wrong_pen=1.8):
    c = d["c"].to_numpy(float)
    e20 = d["c"].ewm(span=20, adjust=False).mean().to_numpy(float)
    ret5 = d["c"].pct_change(5).fillna(0.0).to_numpy(float) * 100.0
    ret20 = d["c"].pct_change(20).fillna(0.0).to_numpy(float) * 100.0
    edist = (c / np.maximum(e20, 1.0) - 1.0) * 100.0
    rv = d["rv_pk20"].fillna(18.0).clip(8.0, 45.0).to_numpy(float)
    vix = d["vix"].fillna(20.0).to_numpy(float)
    vchg5 = pd.Series(vix).pct_change(5).fillna(0.0).to_numpy(float) * 100.0
    vt60 = d["vote60"].to_numpy(float)
    X = np.column_stack([ret5, ret20, edist, vt60, rv, vchg5])

    # 未來 5 日報酬三分類標籤 (嚴格配合 5 日 Purge Embargo 隔離帶)
    fwd5 = (pd.Series(c).shift(-5) / pd.Series(c) - 1.0).fillna(0.0).to_numpy(float) * 100.0
    thr5 = np.maximum(0.45, rv / np.sqrt(242.0 / 5.0) * 0.35)
    y_all = np.where(fwd5 > thr5, 2, np.where(fwd5 < -thr5, 0, 1))

    n = len(d); pos = np.zeros(n, dtype=int)
    step, embargo, start_i = 20, 6, 200
    probs = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
    for t0 in range(start_i, n, step):
        tr_end = t0 - embargo  # 確保最後一筆訓練標籤 fwd5 已在 t0 前完全實現
        tr_beg = max(25, tr_end - int(train_w))
        if tr_end - tr_beg < 100: continue
        te_end = min(n, t0 + step)
        probs[t0:te_end] = fit_predict_triclass(X[tr_beg:tr_end], y_all[tr_beg:tr_end], X[t0:te_end])

    curr_k = 0
    for i in range(start_i, n):
        pb, pc, pu = probs[i, 0], probs[i, 1], probs[i, 2]
        u_long = pu - wrong_pen * pb
        u_short = pb - wrong_pen * pu
        dir_s = 0
        if pc <= 0.46 and u_long >= conf_thr: dir_s = 1
        elif pc <= 0.46 and u_short >= conf_thr: dir_s = -1

        if dir_s == 0:
            curr_k = 0
        elif not use_vol_tgt:
            curr_k = 2 * dir_s
        else:
            unit_w = (c[i] * 10.0) / 1_000_000.0
            tgt_k = int(np.clip(np.round(dir_s * (9.0 / rv[i]) / max(unit_w, 0.05)), -3, 3))
            if tgt_k == 0: tgt_k = dir_s
            if curr_k == 0 or (tgt_k * curr_k < 0) or abs(tgt_k - curr_k) >= 2:
                curr_k = tgt_k
        pos[i] = curr_k
    return pos

def run_5gate(d, base_pos, grid_pos_list):
    s_net, ib = eval_daily_pos(d, base_pos, one_way_pct=0.015)
    r = s_net.to_numpy(float); n = len(r); sp = int(n * 0.6)
    is_s, oos_s, oos_pf = float(r[:sp].sum()), float(r[sp:].sum()), pf_val(r[sp:])
    th = [float(x.sum()) for x in np.array_split(r, 3)]
    g1 = (is_s > 0) and (oos_s > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in th) >= 2)
    act = r[r != 0]
    if len(act) < 15:
        return 0, s_net, (False,)*5, {**ib, "is": is_s, "oos": oos_s, "oos_pf": oos_pf, "p": 1.0, "mc95": 0.0, "pos": 0.0, "pf": 0.0, "mdd": 0.0, "nt_pf": 0.0, "hc_pf": 0.0, "med_pf": 0.0}
    tk = max(1, int(np.ceil(len(act) * 0.05)))
    nt_pf = pf_val(np.sort(act)[:-tk])
    hc_pf = pf_val(eval_daily_pos(d, base_pos, one_way_pct=0.030)[0].to_numpy(float))
    g2 = (nt_pf >= 1.05) and (hc_pf >= 1.10)
    gpfs = [pf_val(eval_daily_pos(d, gp, one_way_pct=0.015)[0].to_numpy(float)) for gp in grid_pos_list]
    g3 = all(x > 1.0 for x in gpfs) and (float(np.median(gpfs)) >= 1.15)

    # G4: 15日區塊市場報酬隨機重排對決 (固定相同持倉口數分佈與總換倉成本，純檢驗擇時顯著性)
    p_ev, dp_ev = ib["p_eval"], ib["dpts_eval"]
    m_len = len(dp_ev); blk = 15; n_blk = int(np.ceil(m_len / blk))
    rng = np.random.default_rng(42)
    nulls = []
    for _ in range(5000):
        idx = np.concatenate([np.arange(s, s + blk) % m_len for s in rng.integers(0, m_len, size=n_blk)])[:m_len]
        nulls.append(float((p_ev * dp_ev[idx]).sum() * 0.001) - ib["cost"])
    pval = float((np.asarray(nulls) >= float(r.sum())).mean())
    g4 = pval <= 0.05

    nb = int(np.ceil(n / 10))
    mdds, sums = [], []
    for _ in range(5000):
        idx = np.concatenate([np.arange(s, s + 10) % n for s in rng.integers(0, n, size=nb)])[:n]
        mdds.append(mdd_val(r[idx])); sums.append(float(r[idx].sum()))
    mc95 = float(np.percentile(mdds, 95)); pos_r = float((np.array(sums) > 0).mean() * 100.0)
    g5 = (mc95 <= 8.0) and (pos_r >= 90.0)
    oos25 = float(s_net[s_net.index >= "2025-01-01"].sum())
    inf = {**ib, "is": is_s, "oos": oos_s, "oos_pf": oos_pf, "oos25": oos25, "nt_pf": nt_pf, "hc_pf": hc_pf,
           "med_pf": float(np.median(gpfs)), "p": pval, "mc95": mc95, "pos": pos_r, "pf": pf_val(r), "mdd": mdd_val(r)}
    return sum([g1, g2, g3, g4, g5]), s_net, (g1, g2, g3, g4, g5), inf

def main():
    d, spot_src = load_daily_dataset()
    specs = [
        ("①-A VIX 5週回落≥25%去重疊多 (抱20日)", gen_vix_drop_pos(d, 25.0, 20),
         [gen_vix_drop_pos(d, dp, hd) for dp in (20.0, 25.0, 30.0) for hd in (15, 20, 30)]),
        ("①-B VIX 5週回落≥35%重度恐慌退潮多 (抱30日)", gen_vix_drop_pos(d, 35.0, 30),
         [gen_vix_drop_pos(d, dp, hd) for dp in (30.0, 35.0, 40.0) for hd in (20, 30, 40)]),
        (f"②-A Koijen 12M Carry 月度擇時多 ({spot_src})", gen_carry_pos(d, "c2a", 240, 1.0),
         [gen_carry_pos(d, "c2a", w, 1.0) for w in (180, 240, 300) for _ in range(3)]),
        (f"②-B 去季節異常逆價差 Z≥1.0 修復多 ({spot_src})", gen_carry_pos(d, "c2b", 60, 1.0),
         [gen_carry_pos(d, "c2b", w, z) for w in (40, 60, 90) for z in (0.8, 1.0, 1.2)]),
        ("③-A 滾動前推三分類(多/盤整空手/空) 高信心±2口", gen_wf_triclass_pos(d, False, 0.18, 240),
         [gen_wf_triclass_pos(d, False, cf, tw) for cf in (0.14, 0.18, 0.22) for tw in (200, 240, 280)]),
        ("③-B 滾動三分類高信心 × Parkinson波動目標(1~3口)", gen_wf_triclass_pos(d, True, 0.18, 240),
         [gen_wf_triclass_pos(d, True, cf, tw) for cf in (0.14, 0.18, 0.22) for tw in (200, 240, 280)]),
    ]
    lines = ["🧪 <b>Grok 12/30 三大構想 五關實證 (2022~2026｜100萬基準｜含2025+盲測)</b>", "━━━━━━━━━━━━━━"]
    best = None
    for lbl, bp, g_list in specs:
        sc, s_net, flg, inf = run_5gate(d, bp, g_list)
        sh = (float(s_net.mean()) / float(s_net.std()) * np.sqrt(242.0)) if float(s_net.std()) > 0 else 0.0
        lines.append(
            f"• <b>{lbl}</b> ➔ <b>{sc}/5 關</b>\n"
            f"  └ 5年淨利 <b>{float(s_net.sum()):+.1f}%</b> (成本 -{inf.get('cost',0):.1f}%｜25-26年 <b>{inf.get('oos25',0):+.1f}%</b>)｜PF {inf['pf']:.2f} (OOS {inf['oos_pf']:.2f})｜Sharpe {sh:.2f}\n"
            f"  └ 在場 {inf['act_days']}日｜年換倉 {inf.get('turns_yr',0):.0f}口次｜實MDD {inf['mdd']:.1f}%｜MC95 {inf['mc95']:.1f}%｜p={inf['p']:.4f}"
        )
        if best is None or (sc, sh) > (best[0], best[1]):
            best = (sc, sh, lbl, flg, inf, s_net)

    sc, _, bl, (g1, g2, g3, g4, g5), inf, bs = best
    yr_s = bs.groupby(bs.index.str.slice(0, 4)).sum()
    yr_txt = "｜".join([f"{y}:{v:+.1f}%" for y, v in yr_s.items()])
    lines.extend([
        "", f"🏆 <b>本批最高分【{bl}】({sc}/5 關)</b>",
        f"• G1:{'✅' if g1 else '❌'} IS {inf['is']:+.1f}%/OOS {inf['oos']:+.1f}%｜G2:{'✅' if g2 else '❌'} 去極端PF {inf['nt_pf']:.2f}/雙倍成本PF {inf['hc_pf']:.2f}｜G3:{'✅' if g3 else '❌'} 中位PF {inf['med_pf']:.2f}",
        f"• G4:{'✅' if g4 else '❌'} 擇時p={inf['p']:.4f}｜G5:{'✅' if g5 else '❌'} MC95 {inf['mc95']:.1f}% / 正路徑 {inf['pos']:.1f}%",
        f"• 📅 逐年淨損益：{yr_txt}",
    ])
    rep = "\n".join(lines); print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
