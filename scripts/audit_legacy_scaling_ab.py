import os, json, math, html, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
TXO_PATH = "data/txo_features_5y.parquet"
OUT_JSON = "data/legacy_scaling_ab.json"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
FINMIND_TOKEN = (os.environ.get("FINMIND_TOKEN", "").strip() or os.environ.get("FINMIND_API_TOKEN", "").strip())
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

ACCOUNT_EQUITY = 1_000_000.0
TMF_POINT_VALUE = 10.0
COST_PTS = 6.0
STRESS_2X_COST_PTS = 12.0
OOS_START = "2024-07-01"


def send_tg(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    chunks, cur, cur_len = [], [], 0
    for line in text.splitlines():
        if cur_len + len(line) + 1 > 3700 and cur:
            chunks.append("\n".join(cur)); cur, cur_len = [], 0
        cur.append(line); cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    for part in chunks:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
                json={"chat_id": TG_CHAT_ID, "text": part, "parse_mode": "HTML"}, timeout=15,
            )
            if r.status_code != 200:
                print(f"[WARN] TG HTTP {r.status_code}: {r.text}")
        except Exception as e:
            print(f"[WARN] TG 失敗: {e}")


def fetch_finmind(dataset, start_date, end_date, data_id=None):
    params = {"dataset": dataset, "start_date": start_date, "end_date": end_date}
    if data_id:
        params["data_id"] = data_id
    headers = {"Authorization": f"Bearer {FINMIND_TOKEN}"} if FINMIND_TOKEN else {}
    r = requests.get(FINMIND_URL, params=params, headers=headers, timeout=45)
    js = r.json()
    if int(js.get("status", r.status_code)) != 200 and FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN
        js = requests.get(FINMIND_URL, params=params, timeout=45).json()
    data = js.get("data", [])
    return pd.DataFrame(data) if data else pd.DataFrame()


def load_all():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["time_hm"] = tx["time"].astype(str).str.slice(0, 5)
    sort_cols = ["date", "time_hm", "contract_date"] if "contract_date" in tx.columns else ["date", "time_hm"]
    tx = tx.sort_values(sort_cols).drop_duplicates(["date", "time_hm"], keep="first").reset_index(drop=True)
    hm = tx["time_hm"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    for c in ("open", "max", "min", "close"):
        tx[c] = pd.to_numeric(tx[c], errors="coerce").fillna(0.0).astype(float)

    day_df = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].copy()
    d_agg = day_df.groupby("date", sort=True).agg(
        d_open=("open", "first"), d_high=("max", "max"), d_low=("min", "min"), d_close=("close", "last"),
    ).reset_index()
    d_agg["prev_close"] = d_agg["d_close"].shift(1)
    d_agg["ret_1d"] = (d_agg["d_close"] - d_agg["prev_close"]) / d_agg["prev_close"] * 100.0
    hl = (d_agg["d_high"] / d_agg["d_low"].replace(0, np.nan)).clip(lower=1.0001)
    d_agg["park1"] = np.sqrt((np.log(hl) ** 2) / (4.0 * math.log(2.0))) * d_agg["d_close"]
    d_agg["p5"] = d_agg["park1"].rolling(5, min_periods=3).mean().bfill()
    tr = np.maximum(d_agg["d_high"] - d_agg["d_low"], np.maximum((d_agg["d_high"] - d_agg["prev_close"]).abs(), (d_agg["d_low"] - d_agg["prev_close"]).abs()))
    d_agg["atr3"] = tr.rolling(3, min_periods=2).mean().bfill()
    d_agg["ma20"] = d_agg["d_close"].rolling(20, min_periods=10).mean()
    d_agg["ma60"] = d_agg["d_close"].rolling(60, min_periods=30).mean()
    d_agg["bias20"] = (d_agg["d_close"] - d_agg["ma20"]) / d_agg["ma20"] * 100.0

    d0, d1 = d_agg["date"].min(), d_agg["date"].max()
    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", d0, d1)
    if not inst.empty:
        inst["diff_yi"] = (pd.to_numeric(inst["buy"], errors="coerce").fillna(0.0) - pd.to_numeric(inst["sell"], errors="coerce").fillna(0.0)) / 1e8
        f_s = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        tot_names = ["Foreign_Investor", "Foreign_Dealer_Self", "Investment_Trust", "Dealer_self", "Dealer_Hedging"]
        t_s = inst[inst["name"].isin(tot_names)].groupby("date")["diff_yi"].sum().rename("inst_total_yi")
        d_agg = d_agg.merge(f_s, on="date", how="left").merge(t_s, on="date", how="left")
    d_agg["foreign_yi"] = d_agg["foreign_yi"].fillna(0.0)
    d_agg["inst_total_yi"] = d_agg["inst_total_yi"].fillna(0.0)
    d_agg["foreign_5d_yi"] = d_agg["foreign_yi"].rolling(5).sum().fillna(0.0)

    taiex = fetch_finmind("TaiwanStockPrice", d0, d1, data_id="TAIEX")
    if not taiex.empty:
        taiex["taiex_close"] = pd.to_numeric(taiex["close"], errors="coerce")
        d_agg = d_agg.merge(taiex[["date", "taiex_close"]].drop_duplicates("date"), on="date", how="left")
        d_agg["basis_pct"] = (d_agg["d_close"] - d_agg["taiex_close"]) / d_agg["taiex_close"] * 100.0
    else:
        d_agg["basis_pct"] = np.nan

    if os.path.exists(TXO_PATH):
        txo = pd.read_parquet(TXO_PATH)
        txo["date"] = pd.to_datetime(txo["date"]).dt.strftime("%Y-%m-%d")
        d_agg = d_agg.merge(txo[["date", "txo_pc_bias20"]].drop_duplicates("date"), on="date", how="left")
    else:
        d_agg["txo_pc_bias20"] = np.nan

    day_groups = {d: g.reset_index(drop=True) for d, g in day_df.groupby("date", sort=True)}
    night_ev = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] >= 1500].groupby("date", sort=True)}
    night_am = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] <= 500].groupby("date", sort=True)}
    return d_agg, day_groups, night_ev, night_am


def calc_lots(sl_pts, risk_pct, max_lots=15):
    return max(1, min(max_lots, int((ACCOUNT_EQUITY * risk_pct) // (sl_pts * TMF_POINT_VALUE)))) if sl_pts > 0 else 1


def sim_n1(d_agg, day_groups, night_ev, night_am, base_thr, scaled):
    dates = d_agg["date"].tolist()
    trades = []
    for i in range(len(d_agg) - 1):
        r = d_agg.iloc[i]
        if pd.isna(r["ma20"]) or pd.isna(r["ret_1d"]):
            continue
        thr = base_thr * (float(r["ma20"]) / 20000.0) if scaled else base_thr
        if not (float(r["foreign_yi"]) >= thr and float(r["bias20"]) > 0.0 and float(r["ret_1d"]) > 0.0):
            continue
        d, next_d = r["date"], dates[i + 1]
        if next_d not in day_groups:
            continue
        parts = ([night_ev[d]] if d in night_ev else [])
        nc = (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if nc in night_am:
            parts.append(night_am[nc])
        if not parts:
            continue
        ndf = pd.concat(parts, ignore_index=True)
        ent = ndf[ndf["hhmm"] >= 1515]
        if ent.empty:
            continue
        epx = float(ent["open"].iloc[0])
        sl_pts = round(float(np.clip(float(r["p5"]) * 0.60, 90.0, 500.0)), 0)
        sl_px = epx - sl_pts
        xpx = float(day_groups[next_d]["open"].iloc[0])
        for lo in ent["min"].to_numpy():
            if lo <= sl_px:
                xpx = sl_px; break
        trades.append({"date": d, "year": d[:4], "lots": calc_lots(sl_pts, 0.0075), "gross_pts": xpx - epx})
    return trades


def sim_s7(d_agg, day_groups, base_thr, scaled):
    dates = d_agg["date"].tolist()
    trades = []
    for i in range(len(d_agg) - 1):
        r = d_agg.iloc[i]
        if pd.isna(r["ma20"]) or pd.isna(r["basis_pct"]) or pd.isna(r["txo_pc_bias20"]):
            continue
        thr = -abs(base_thr) * (float(r["ma20"]) / 20000.0) if scaled else -abs(base_thr)
        if not (float(r["inst_total_yi"]) < thr and float(r["basis_pct"]) > 0.25 and float(r["txo_pc_bias20"]) < 0.0):
            continue
        next_d = dates[i + 1]
        if next_d not in day_groups:
            continue
        g = day_groups[next_d]
        atr3 = float(r["atr3"])
        sl_pts = round(float(np.clip(min(atr3 * 0.60, 500.0), 80.0, 500.0)), 0)
        be_t, tr_t, tr_b = round(atr3 * 0.45, 0), round(atr3 * 0.90, 0), round(atr3 * 0.45, 0)
        epx = float(g["open"].iloc[0])
        cur_sl, best_pnl, xpx = epx + sl_pts, 0.0, float(g["close"].iloc[-1])
        for hi, lo in zip(g["max"].to_numpy(), g["min"].to_numpy()):
            if hi >= cur_sl:
                xpx = cur_sl; break
            cb = epx - float(lo)
            if cb > best_pnl:
                best_pnl = cb
                if best_pnl >= be_t: cur_sl = min(cur_sl, epx)
                if best_pnl >= tr_t: cur_sl = min(cur_sl, epx - (best_pnl - tr_b))
        trades.append({"date": next_d, "year": next_d[:4], "lots": calc_lots(sl_pts, 0.0050), "gross_pts": epx - xpx})
    return trades


def sim_h1(d_agg, base_thr, scaled):
    trades, i, n = [], 0, len(d_agg)
    while i < n - 1:
        r = d_agg.iloc[i]
        if pd.isna(r["ma20"]) or pd.isna(r["ma60"]):
            i += 1; continue
        thr = -abs(base_thr) * (float(r["ma20"]) / 20000.0) if scaled else -abs(base_thr)
        if not (float(r["d_close"]) < float(r["ma60"]) and float(r["ma20"]) < float(r["ma60"]) and float(r["foreign_5d_yi"]) <= thr):
            i += 1; continue
        p5 = float(r["p5"])
        sl_pts = round(float(np.clip(p5 * 1.30, 90.0, 900.0)), 0)
        chand_w = round(float(np.clip(p5 * 2.00, 120.0, 1200.0)), 0)
        epx = float(d_agg.iloc[i + 1]["d_open"])
        cur_sl, best_lo, pending_ma20 = epx + sl_pts, epx, False
        xpx, exit_idx = epx, min(n - 1, i + 25)
        for k in range(i + 1, min(n, i + 26)):
            rk = d_agg.iloc[k]
            if pending_ma20:
                xpx, exit_idx = float(rk["d_open"]), k; break
            if float(rk["d_high"]) >= cur_sl:
                xpx, exit_idx = cur_sl, k; break
            if float(rk["d_low"]) < best_lo:
                best_lo = float(rk["d_low"])
                cur_sl = min(cur_sl, best_lo + chand_w)
            if pd.notna(rk["ma20"]) and float(rk["d_close"]) > float(rk["ma20"]):
                pending_ma20 = True
            if k == min(n - 1, i + 25):
                xpx, exit_idx = float(rk["d_close"]), k
        ed = d_agg.iloc[i + 1]["date"]
        trades.append({"date": ed, "year": ed[:4], "lots": calc_lots(sl_pts, 0.0050), "gross_pts": epx - xpx})
        i = exit_idx + 1
    return trades


def eval_trades(trades):
    if not trades:
        return {"n": 0, "net": 0, "pf": 0.0, "sh": 0.0, "mdd": 0.0, "oos_n": 0, "oos_pf": 0.0, "s2_pf": 0.0, "mc_win": 0.0, "pass": 0, "yr": ""}
    df = pd.DataFrame(trades)
    df["net"] = (df["gross_pts"] - COST_PTS) * df["lots"] * TMF_POINT_VALUE
    df["s2"] = (df["gross_pts"] - STRESS_2X_COST_PTS) * df["lots"] * TMF_POINT_VALUE

    def _m(x, col="net"):
        if len(x) == 0: return 0, 0.0, 0.0, 0.0, 0.0
        p = x[col].to_numpy(float)
        gp, gl = float(p[p > 0].sum()), float(-p[p < 0].sum())
        pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
        eq = ACCOUNT_EQUITY + np.cumsum(p)
        pk = np.maximum.accumulate(np.insert(eq, 0, ACCOUNT_EQUITY))[1:]
        mdd = float(((pk - eq) / pk).max() * 100.0)
        dy = x.groupby("date")[col].sum()
        yrs = max((pd.Timestamp(x["date"].max()) - pd.Timestamp(x["date"].min())).days / 365.25, 0.5)
        sh = float((dy.mean() / dy.std(ddof=1)) * math.sqrt(len(dy) / yrs)) if len(dy) > 2 and dy.std(ddof=1) > 0 else 0.0
        return len(x), round(float(p.sum()), 0), round(pf, 2), round(sh, 2), round(mdd, 2)

    n, net, pf, sh, mdd = _m(df)
    on, onet, opf, _, _ = _m(df[df["date"] >= OOS_START])
    _, s2net, s2pf, _, _ = _m(df, "s2")
    _, tnet, tpf, _, _ = _m(df.sort_values("net", ascending=False).iloc[3:] if len(df) > 5 else df.iloc[0:0])

    mc_win, mc_mdd = 0.0, 99.0
    if len(df) >= 10:
        rng, arr = np.random.default_rng(42), df["net"].to_numpy(float)
        mf, mm = np.empty(2000), np.empty(2000)
        for k in range(2000):
            s = rng.choice(arr, size=len(arr), replace=True)
            eq = ACCOUNT_EQUITY + np.cumsum(s)
            pk = np.maximum.accumulate(np.insert(eq, 0, ACCOUNT_EQUITY))[1:]
            mf[k], mm[k] = s.sum(), ((pk - eq) / pk).max() * 100.0
        mc_win, mc_mdd = round(float((mf > 0).mean() * 100.0), 1), round(float(np.percentile(mm, 95)), 2)

    g1 = n >= 30 and pf >= 1.25 and sh >= 0.60 and net > 0
    g2 = on >= 10 and opf >= 1.15 and onet > 0
    g3 = s2pf >= 1.10 and s2net > 0
    g4 = tpf >= 1.10 and tnet > 0
    g5 = mc_win >= 90.0 and mc_mdd < 15.0
    yr = "/".join(str(len(df[df["year"] == y])) for y in ("2022", "2023", "2024", "2025", "2026"))
    return {"n": n, "net": int(net), "pf": pf, "sh": sh, "mdd": mdd, "oos_n": on, "oos_pf": opf, "s2_pf": s2pf, "mc_win": mc_win, "pass": sum([g1, g2, g3, g4, g5]), "yr": yr}


def main():
    d_agg, day_groups, night_ev, night_am = load_all()
    lines = ["⚖️ <b>舊實盤策略規模標準化 A/B 審計 (固定 vs 指數縮放 MA20/20k)</b>", "各年筆數欄位順序：22/23/24/25/26｜OOS ≥ 2024-07-01", "━━━━━━━━━━━━━━"]

    sections = [
        ("🌙 N1 外資大買夜盤多 (原: 固定 ≥ 150億)", [
            ("原版 固定≥150億", sim_n1(d_agg, day_groups, night_ev, night_am, 150.0, False)),
            ("縮放 等效≥120億", sim_n1(d_agg, day_groups, night_ev, night_am, 120.0, True)),
            ("縮放 等效≥150億", sim_n1(d_agg, day_groups, night_ev, night_am, 150.0, True)),
            ("縮放 等效≥180億", sim_n1(d_agg, day_groups, night_ev, night_am, 180.0, True)),
            ("縮放 等效≥200億", sim_n1(d_agg, day_groups, night_ev, night_am, 200.0, True)),
        ]),
        ("⑦ S7 法人賣超正價差空 (原: 固定 < -100億)", [
            ("原版 固定<-100億", sim_s7(d_agg, day_groups, 100.0, False)),
            ("縮放 等效<-80億", sim_s7(d_agg, day_groups, 80.0, True)),
            ("縮放 等效<-100億", sim_s7(d_agg, day_groups, 100.0, True)),
            ("縮放 等效<-120億", sim_s7(d_agg, day_groups, 120.0, True)),
            ("縮放 等效<-150億", sim_s7(d_agg, day_groups, 150.0, True)),
        ]),
        ("🛡️ H1 空頭季線護盾 (原: 固定5日 ≤ -150億)", [
            ("原版 固定≤-150億", sim_h1(d_agg, 150.0, False)),
            ("縮放 等效≤-120億", sim_h1(d_agg, 120.0, True)),
            ("縮放 等效≤-150億", sim_h1(d_agg, 150.0, True)),
            ("縮放 等效≤-200億", sim_h1(d_agg, 200.0, True)),
            ("縮放 等效≤-250億", sim_h1(d_agg, 250.0, True)),
        ]),
    ]

    for title, items in sections:
        lines.append(f"<b>{html.escape(title)}</b>")
        for lbl, tr in items:
            m = eval_trades(tr)
            b = "🏆" if m["pass"] == 5 else ("🟡" if m["pass"] >= 4 else "▫️")
            lines.append(
                f"  {b} {html.escape(lbl)} [{m['pass']}/5]｜{m['n']}筆({m['yr']})｜"
                f"淨利 {m['net']:+,d} PF {m['pf']} Sh {m['sh']} MDD {m['mdd']}%｜OOS {m['oos_n']}筆 PF {m['oos_pf']}｜2xPF {m['s2_pf']}"
            )
        lines.append("")

    report = "\n".join(lines)
    print(report)
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump({"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}, fp)
    send_tg(report)


if __name__ == "__main__":
    main()
