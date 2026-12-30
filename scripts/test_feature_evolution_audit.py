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
    return gp / gl if gl > 0 else 9.99

def mdd_val(arr):
    eq = np.cumsum(np.asarray(arr, dtype=float))
    if len(eq) == 0: return 0.0
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    return float((pk - eq).max())

def sharpe_val(arr):
    a = np.asarray(arr, dtype=float)
    sd = float(a.std())
    return (float(a.mean()) / sd * np.sqrt(242.0)) if sd > 1e-12 else 0.0

def build_features_and_curves():
    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "open", "max", "min", "close", "volume"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close", "volume"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    tx = tx.dropna(subset=["open", "max", "min", "close"]).query("close > 0")
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:45")].sort_values(["date", "t5", "volume"]).drop_duplicates(["date", "t5"], keep="last")

    d = day[day["t5"] <= "13:30"].groupby("date").agg(o=("open", "first"), h=("max", "max"), l=("min", "min"), c=("close", "last")).sort_index()
    d["ma20"] = d["c"].rolling(20).mean()
    d["ma60"] = d["c"].rolling(60).mean()
    d["prev_c"] = d["c"].shift(1)
    d["ret1"] = d["c"].pct_change() * 100.0
    d["prev_bear20"] = (d["c"] < d["ma20"]).shift(1).fillna(False)
    d["prev_bear60"] = ((d["c"] < d["ma60"]) & (d["ma20"] < d["ma60"])).shift(1).fillna(False)
    d["hh20"] = d["h"].rolling(20).max().shift(1)
    d["ll20"] = d["l"].rolling(20).min().shift(1)
    d["next_o"] = d["o"].shift(-1)

    # --- 嚴格 T-1 因果特徵組 (滾動 240 日分位數，零未來偷看) ---
    hl_sq = np.log(d["h"] / d["l"].replace(0, np.nan)) ** 2
    d["prev_pk_rv20"] = (np.sqrt(hl_sq.rolling(20, min_periods=10).mean() / (4.0 * np.log(2.0)) * 242.0) * 100.0).shift(1)
    d["prev_rv5_pct"] = (d["ret1"].rolling(5).std() * np.sqrt(242.0)).rolling(240, min_periods=60).rank(pct=True).shift(1)

    tf = pd.read_parquet("data/txo_features_5y.parquet")
    tf["date"] = pd.to_datetime(tf["date"]).dt.strftime("%Y-%m-%d")
    tf = tf.drop_duplicates("date").set_index("date")
    vix = pd.to_numeric(tf["txo_vix"], errors="coerce").reindex(d.index).ffill()
    vchg = pd.to_numeric(tf["txo_vix_chg"], errors="coerce").reindex(d.index).fillna(0.0)
    d["prev_vix_pct"] = vix.rolling(240, min_periods=60).rank(pct=True).shift(1)
    d["prev_vchg_pct"] = vchg.rolling(240, min_periods=60).rank(pct=True).shift(1)
    d["prev_vix_dd25"] = ((vix / vix.rolling(25, min_periods=15).max() - 1.0) * 100.0).shift(1)

    mg = pd.read_parquet("data/chip_margin_5y.parquet")
    mg["date"] = pd.to_datetime(mg["date"]).dt.strftime("%Y-%m-%d")
    mg_s = pd.to_numeric(mg["margin_bal"], errors="coerce").groupby(mg["date"]).sum().reindex(d.index).ffill()
    d["prev_mg_pct"] = (mg_s / d["c"]).rolling(240, min_periods=60).rank(pct=True).shift(1)

    # 農曆春節視窗 (事前日曆已知，偵測 1~2 月長假前5日+後2日)
    dt_s = pd.to_datetime(d.index)
    gap_d = pd.Series(dt_s).diff(-1).abs().dt.days.fillna(1).to_numpy()
    lny_f = np.zeros(len(d), dtype=bool)
    for idx_a in np.where((dt_s.month.isin([1, 2])) & (gap_d >= 6))[0]:
        lny_f[max(0, idx_a - 4):min(len(d), idx_a + 3)] = True
    d["is_lny"] = lny_f

    # 去季節期現價差 Carry Z (用本地 0050 比例錨定免外部連線風險，嚴格 T-1)
    st0 = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "close"])
    e50 = st0[st0["code"].astype(str).str.strip() == "0050"].copy()
    e50["date"] = pd.to_datetime(e50["date"]).dt.strftime("%Y-%m-%d")
    s50 = pd.to_numeric(e50["close"], errors="coerce").groupby(e50["date"]).last().reindex(d.index).ffill()
    spot_est = s50 * (d["c"] / s50).rolling(240, min_periods=60).median().shift(1).bfill()
    cp = (spot_est - d["c"]) / d["c"] * 100.0
    m_avg = cp.groupby(dt_s.month).transform(lambda x: x.expanding(10).mean().shift(1))
    adj_c = cp - m_avg.fillna(cp.expanding(30).mean().shift(1))
    d["prev_carry_z"] = ((adj_c - adj_c.rolling(60, min_periods=30).mean()) / (adj_c.rolling(60, min_periods=30).std() + 1e-6)).shift(1)

    d_list = [dt for dt in d.index if dt >= "2022-01-01"]
    pos, a2_r, a2_dir, h1_r, n1_r = 0, {}, {}, {}, {}
    for dt, row in d.iterrows():
        if pd.notna(row["prev_c"]) and row["prev_c"] > 0:
            rd = (row["c"] / row["prev_c"] - 1.0) * 100.0
            a2_r[dt] = pos * rd * 0.45
            a2_dir[dt] = pos
            h1_r[dt] = (-rd * 0.45) if row["prev_bear60"] else 0.0
        if pd.notna(row["hh20"]) and row["c"] > row["hh20"]: pos = 1
        elif pd.notna(row["ll20"]) and row["c"] < row["ll20"]: pos = -1
        if pd.notna(row["ma20"]) and pd.notna(row["next_o"]) and (row["c"] > row["ma20"]) and (row["c"] > row["o"]):
            n1_r[dt] = ((row["next_o"] / row["c"] - 1.0) * 100.0 - 0.03) * 0.35
        else: n1_r[dt] = 0.0

    bk3_r, i2b_r = {}, {}
    for dt, gd in day[day["date"].isin(d_list)].groupby("date"):
        p15 = gd[gd["t5"] <= "09:15"]
        aft = gd[(gd["t5"] > "09:15") & (gd["t5"] <= "13:25")]
        if pd.Timestamp(dt).weekday() == 2 or len(p15) < 10 or len(aft) < 30:
            bk3_r[dt] = 0.0; i2b_r[dt] = 0.0; continue
        o845 = float(p15["open"].iloc[0])
        g900 = p15[p15["t5"] >= "09:00"]
        o900 = float(g900["open"].iloc[0]) if not g900.empty else o845
        c915, h915 = float(p15["close"].iloc[-1]), float(p15["max"].max())
        pc = float(d.loc[dt, "prev_c"]) if pd.notna(d.loc[dt, "prev_c"]) else o845
        ahi, c_end = aft["max"].to_numpy(float), float(aft["close"].iloc[-1])
        if bool(d.loc[dt, "prev_bear20"]) and (c915 < min(o845, o900)):
            sl = h915 * 1.0015
            bk3_r[dt] = ((c915 - sl) / c915 * 100.0 - 0.03 if ahi.max() >= sl else (c915 - c_end) / c915 * 100.0 - 0.03) * 0.225
        else: bk3_r[dt] = 0.0
        if (o845 / pc - 1.0) * 100.0 >= 0.25 and (c915 < o845 * 0.999):
            sl = h915 * 1.001
            i2b_r[dt] = ((c915 - sl) / c915 * 100.0 - 0.03 if ahi.max() >= sl else (c915 - c_end) / c915 * 100.0 - 0.03) * 0.60
        else: i2b_r[dt] = 0.0

    ssf_set = set(json.load(open("data/ssf_underlying_list.json", encoding="utf-8")))
    st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "open", "max", "min", "close", "Trading_money"])
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].isin(ssf_set)].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "max", "min", "close", "Trading_money"): st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna().query("open>0 and close>0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])
    g = st.groupby("code", group_keys=False)
    st["ret1"] = (st["close"] / g["close"].shift(1) - 1.0) * 100.0
    st["on_g"] = (g["open"].shift(-1) / st["close"] - 1.0) * 100.0
    st["prev_tma20"] = (st["Trading_money"] / 1e8).groupby(st["code"]).transform(lambda x: x.rolling(20, min_periods=10).mean().shift(1))
    st["ma60"] = g["close"].transform(lambda x: x.rolling(60).mean())
    st["prev_ret20"] = g["close"].transform(lambda x: x.pct_change(20).shift(1) * 100.0)
    st["l_shad"] = ((np.minimum(st["open"], st["close"]) - st["min"]) / (st["max"] - st["min"]).replace(0, np.nan)).fillna(0.0)
    cand = st[(st["date"] >= "2022-01-01") & st["on_g"].between(-11, 11) & (st["prev_tma20"] >= 15.0) &
              (st["close"] > st["ma60"]) & (st["prev_ret20"] >= 10.0) & st["ret1"].between(-8.5, -4.0) & (st["l_shad"] >= 0.20)]
    d2_r = pd.Series(0.0, index=d_list)
    for dt, grp in cand.sort_values(["date", "ret1"]).groupby("date"):
        if dt in d2_r.index:
            d2_r.loc[dt] = float(((grp.head(2)["on_g"].to_numpy(float) - 0.10) * 0.10).sum())

    curves = pd.DataFrame({"A2": pd.Series(a2_r), "A2_DIR": pd.Series(a2_dir), "H1": pd.Series(h1_r),
                           "I2b": pd.Series(i2b_r), "BK3": pd.Series(bk3_r), "N1": pd.Series(n1_r), "D2A2": d2_r}).reindex(d_list).fillna(0.0)
    feats = d[["prev_pk_rv20", "prev_rv5_pct", "prev_vix_pct", "prev_vchg_pct", "prev_vix_dd25", "prev_mg_pct", "is_lny", "prev_carry_z"]].reindex(d_list)
    return curves, feats

def mc95_val(arr, n_sim=2000):
    r = np.asarray(arr, dtype=float); n = len(r)
    rng = np.random.default_rng(42); nb = int(np.ceil(n / 10))
    mdds = [mdd_val(r[np.concatenate([np.arange(s, s + 10) % n for s in rng.integers(0, n, size=nb)])[:n]]) for _ in range(n_sim)]
    return float(np.percentile(mdds, 95))

def eval_pair(base_s, mult_s):
    b = base_s.to_numpy(float)
    m = np.asarray(mult_s, dtype=float)
    e = b * m
    n = len(b); sp = int(n * 0.6)
    b_is, b_oos, b_all = sharpe_val(b[:sp]), sharpe_val(b[sp:]), sharpe_val(b)
    e_is, e_oos, e_all = sharpe_val(e[:sp]), sharpe_val(e[sp:]), sharpe_val(e)
    b_mc, e_mc = mc95_val(b), mc95_val(e)
    b_cal = (float(b.sum()) / 5.0) / b_mc if b_mc > 0 else 0.0
    e_cal = (float(e.sum()) / 5.0) / e_mc if e_mc > 0 else 0.0
    # 嚴格雙段認證：IS 與 OOS 夏普同步提升，且風險調整效率(年化/MC95)提升
    evolved = (e_is > b_is + 0.02) and (e_oos > b_oos + 0.02) and (e_cal > b_cal)
    return {
        "b_net": float(b.sum()), "e_net": float(e.sum()),
        "b_sh": b_all, "e_sh": e_all,
        "b_is": b_is, "e_is": e_is, "b_oos": b_oos, "e_oos": e_oos,
        "b_opf": pf_val(b[sp:]), "e_opf": pf_val(e[sp:]),
        "b_mc": b_mc, "e_mc": e_mc, "evolved": evolved,
    }

def main():
    c, f = build_features_and_curves()
    vix_p = f["prev_vix_pct"].fillna(0.5).to_numpy()
    vchg_p = f["prev_vchg_pct"].fillna(0.5).to_numpy()
    vdd = f["prev_vix_dd25"].fillna(0.0).to_numpy()
    rv5_p = f["prev_rv5_pct"].fillna(0.5).to_numpy()
    pk_rv = f["prev_pk_rv20"].fillna(18.0).clip(10.0, 40.0).to_numpy()
    mg_p = f["prev_mg_pct"].fillna(0.5).to_numpy()
    lny = f["is_lny"].fillna(False).to_numpy(bool)
    cz = f["prev_carry_z"].fillna(0.0).to_numpy()
    a2d = c["A2_DIR"].to_numpy()

    tests = [
        ("A2", "Parkinson RV20 波動目標(0.6x~1.4x)", np.clip(18.0 / pk_rv, 0.60, 1.40)),
        ("A2", "VIX5週回落≥15%(多1.25x/空0.5x)", np.where((vdd <= -15) & (a2d > 0), 1.25, np.where((vdd <= -15) & (a2d < 0), 0.50, 1.0))),
        ("H1", "VIX單日急噴Top20% 縮半倉防反彈", np.where(vchg_p >= 0.80, 0.50, 1.0)),
        ("H1", "農曆封關視窗 縮半倉避紅包行情", np.where(lny, 0.50, 1.0)),
        ("I2b", "TXO VIX (Top30% 1.25x / Bot20% 0.5x)", np.where(vix_p >= 0.70, 1.25, np.where(vix_p <= 0.20, 0.50, 1.0))),
        ("I2b", "融資水位 (Top30% 1.25x / Bot20% 0.5x)", np.where(mg_p >= 0.70, 1.25, np.where(mg_p <= 0.20, 0.50, 1.0))),
        ("BK3", "TXO VIX (Top30% 1.25x / Bot20% 0.5x)", np.where(vix_p >= 0.70, 1.25, np.where(vix_p <= 0.20, 0.50, 1.0))),
        ("BK3", "融資水位 (Top30% 1.25x / Bot20% 0.5x)", np.where(mg_p >= 0.70, 1.25, np.where(mg_p <= 0.20, 0.50, 1.0))),
        ("N1", "TXO VIX (Top30% 1.25x / Bot20% 0.5x)", np.where(vix_p >= 0.70, 1.25, np.where(vix_p <= 0.20, 0.50, 1.0))),
        ("N1", "去季節Carry Z (≥0.8 1.25x / ≤-0.8 0.5x)", np.where(cz >= 0.8, 1.25, np.where(cz <= -0.8, 0.50, 1.0))),
        ("D2A2", "大盤RV5 (Bot30% 1.25x / Top20% 0.5x)", np.where(rv5_p <= 0.30, 1.25, np.where(rv5_p >= 0.80, 0.50, 1.0))),
        ("D2A2", "融資水位 (Bot30% 1.25x / Top20% 0.5x)", np.where(mg_p <= 0.30, 1.25, np.where(mg_p >= 0.80, 0.50, 1.0))),
    ]

    lines = [
        "🧬 <b>Feature Bank 既有主力「定點動態縮放」雙段進化實測 (2022~2026｜嚴格T-1因果分位)</b>",
        "━━━━━━━━━━━━━━",
        "門檻：IS 與 OOS 夏普同步提升 ＋ (年化/MC95) 提升 ➔ 🌟 真進化候選",
        "",
    ]
    passed = []
    for sid, fname, mult in tests:
        res = eval_pair(c[sid], mult)
        tag = "🌟 <b>真進化</b>" if res["evolved"] else "➖ 未過雙段"
        if res["evolved"]: passed.append(f"{sid} × {fname}")
        lines.append(
            f"• <b>[{sid}] {fname}</b> ➔ {tag}\n"
            f"  └ Sharpe {res['b_sh']:.2f}→<b>{res['e_sh']:.2f}</b> (IS {res['b_is']:.2f}→{res['e_is']:.2f}｜OOS {res['b_oos']:.2f}→<b>{res['e_oos']:.2f}</b>)｜"
            f"淨值 {res['b_net']:+.1f}%→{res['e_net']:+.1f}%｜MC95 {res['b_mc']:.1f}%→<b>{res['e_mc']:.1f}%</b>"
        )

    lines.append("")
    lines.append(f"🏆 <b>雙段驗證通過清單 ({len(passed)}/12)</b>：" + ("、".join(passed) if passed else "無（原版已達最簡最優，無須疊加濾網）"))
    rep = "\n".join(lines); print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
