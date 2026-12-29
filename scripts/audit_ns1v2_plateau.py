import os, json, math, html, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
BREADTH_RAW_PATH = "data/weight_breadth_raw_5y.parquet"
AUDIT_LOG_PATH = "data/audit_trade_log.csv"
OUT_JSON = "data/ns1v2_plateau_audit.json"

ACCOUNT_EQUITY = 1_000_000.0
TMF_POINT_VALUE = 10.0
RISK_PCT = 0.0050
MAX_LOTS = 12
COST_PTS = 6.0
STRESS_2X_COST_PTS = 12.0
OOS_START = "2024-07-01"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()


def send_tg(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    chunks, cur = [], []
    cur_len = 0
    for line in text.splitlines():
        if cur_len + len(line) + 1 > 3700 and cur:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    for part in chunks:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
                json={"chat_id": TG_CHAT_ID, "text": part, "parse_mode": "HTML"},
                timeout=15,
            )
            if r.status_code != 200:
                print(f"[WARN] TG HTTP {r.status_code}: {r.text}")
        except Exception as e:
            print(f"[WARN] TG 發送失敗: {e}")


def calc_lots(sl_pts: float) -> int:
    return max(1, min(MAX_LOTS, int((ACCOUNT_EQUITY * RISK_PCT) / (sl_pts * TMF_POINT_VALUE)))) if sl_pts > 0 else 1


def load_data():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["time_hm"] = tx["time"].astype(str).str.slice(0, 5)
    sort_cols = ["date", "time_hm", "contract_date"] if "contract_date" in tx.columns else ["date", "time_hm"]
    tx = tx.sort_values(sort_cols).drop_duplicates(subset=["date", "time_hm"], keep="first").reset_index(drop=True)
    hm = tx["time_hm"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    for col in ("open", "max", "min", "close", "volume"):
        tx[col] = pd.to_numeric(tx[col], errors="coerce").fillna(0.0).astype(float)

    day_df = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].copy()
    day_agg = day_df.groupby("date", sort=True).agg(
        d_open=("open", "first"), d_high=("max", "max"), d_low=("min", "min"), d_close=("close", "last"),
    ).reset_index()
    hl = (day_agg["d_high"] / day_agg["d_low"].replace(0, np.nan)).clip(lower=1.0001)
    day_agg["park1"] = np.sqrt((np.log(hl) ** 2) / (4.0 * math.log(2.0))) * day_agg["d_close"]
    day_agg["p5_post"] = day_agg["park1"].rolling(5, min_periods=3).mean().bfill()
    day_agg["ma20"] = day_agg["d_close"].rolling(20, min_periods=10).mean()
    day_agg["bias_ma20"] = (day_agg["d_close"] - day_agg["ma20"]) / day_agg["ma20"] * 100.0

    br = pd.read_parquet(BREADTH_RAW_PATH)
    br["date"] = pd.to_datetime(br["date"]).dt.strftime("%Y-%m-%d")
    br["inst_yi"] = br.get("foreign_yi_stock", 0.0).fillna(0.0) + br.get("trust_yi_stock", 0.0).fillna(0.0)
    day_agg = day_agg.merge(br.groupby("date", as_index=False)["inst_yi"].sum(), on="date", how="left")
    day_agg["inst_yi"] = day_agg["inst_yi"].fillna(0.0)

    # 滾動 60 日分位數 (夜盤 21:15 進場時，當日 16:30 法人數據已公布，無前視偏誤)
    for q, tag in ((0.15, "q15"), (0.20, "q20"), (0.25, "q25"), (0.30, "q30")):
        day_agg[tag] = day_agg["inst_yi"].rolling(60, min_periods=20).quantile(q)

    day_open_map = {d: float(g["open"].iloc[0]) for d, g in day_df.groupby("date", sort=True)}
    night_ev = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] >= 1500].groupby("date", sort=True)}
    night_am = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] <= 500].groupby("date", sort=True)}
    return day_agg, day_open_map, night_ev, night_am


def sim_night_short(ndf, entry_idx, next_open, sl_pts, exit_mode):
    hhmm, o, h, l, c = ndf["hhmm"].to_numpy(), ndf["open"].to_numpy(), ndf["max"].to_numpy(), ndf["min"].to_numpy(), ndf["close"].to_numpy()
    epx = float(o[entry_idx])
    cur_sl, best_pnl = epx + sl_pts, 0.0
    cut = int(exit_mode) if exit_mode != "0845" else None
    xpx = float(next_open) if exit_mode == "0845" else float(c[-1])
    for j in range(entry_idx, len(ndf)):
        if cut is not None and 0 <= hhmm[j] <= 500 and hhmm[j] >= cut:
            xpx = float(o[j]); break
        if h[j] >= cur_sl:
            xpx = cur_sl; break
        cur_best = epx - float(l[j])
        if cur_best > best_pnl:
            best_pnl = cur_best
            if best_pnl >= 1.20 * sl_pts: cur_sl = min(cur_sl, epx - 10.0)
            if best_pnl >= 2.00 * sl_pts: cur_sl = min(cur_sl, epx - (best_pnl - 1.10 * sl_pts))
    return epx - xpx


def build_events(day_agg, day_open_map, night_ev, night_am, brk_buf=0.06, body_min=0.05):
    dates = day_agg["date"].tolist()
    rows = []
    for idx in range(len(day_agg) - 1):
        r = day_agg.iloc[idx]
        d, next_d = r["date"], dates[idx + 1]
        if next_d not in day_open_map or pd.isna(r["bias_ma20"]):
            continue
        parts = ([night_ev[d]] if d in night_ev else [])
        nc = (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if nc in night_am:
            parts.append(night_am[nc])
        if not parts:
            continue
        ndf = pd.concat(parts, ignore_index=True)
        p5 = float(r["p5_post"])
        if len(ndf) < 60 or not np.isfinite(p5) or p5 < 50:
            continue

        hhmm = ndf["hhmm"].to_numpy()
        o, h, l, c, v = ndf["open"].to_numpy(), ndf["max"].to_numpy(), ndf["min"].to_numpy(), ndf["close"].to_numpy(), ndf["volume"].to_numpy()
        vwap = np.cumsum(((h + l + c) / 3.0) * np.maximum(v, 1.0)) / np.cumsum(np.maximum(v, 1.0))
        pre_us = (hhmm >= 1500) & (hhmm <= 2114)
        if not np.any(pre_us):
            continue
        pre_lo = float(np.min(l[pre_us]))
        next_open = day_open_map[next_d]

        for i in range(15, len(ndf) - 1):
            t = hhmm[i]
            if not (2115 <= t <= 2345) or (t % 100) % 15 != 14:
                continue
            bo, bc = float(o[max(0, i - 14)]), float(c[i])
            if bc < (pre_lo - brk_buf * p5) and bc < vwap[i] and (bo - bc) >= body_min * p5:
                sl = float(np.clip(0.40 * p5, 70.0, 550.0))
                rows.append({
                    "date": d, "year": d[:4], "inst_yi": float(r["inst_yi"]), "bias_ma20": float(r["bias_ma20"]),
                    "q15": r["q15"], "q20": r["q20"], "q25": r["q25"], "q30": r["q30"],
                    "lots": calc_lots(sl),
                    "pts_0455": sim_night_short(ndf, i + 1, next_open, sl, "0455"),
                    "pts_0845": sim_night_short(ndf, i + 1, next_open, sl, "0845"),
                })
                break
    return pd.DataFrame(rows)


def eval_df(sub: pd.DataFrame, em: str = "0845", mc_runs: int = 1000):
    if len(sub) == 0:
        return {"n": 0, "net": 0, "pf": 0.0, "wr": 0.0, "sh": 0.0, "mdd": 0.0, "oos_n": 0, "oos_pf": 0.0, "s2_pf": 0.0, "mc_win": 0.0, "mc_mdd": 0.0, "pass": 0}
    d = sub.copy()
    d["net"] = (d[f"pts_{em}"] - COST_PTS) * d["lots"] * TMF_POINT_VALUE
    d["s2"] = (d[f"pts_{em}"] - STRESS_2X_COST_PTS) * d["lots"] * TMF_POINT_VALUE

    def _m(x, col="net"):
        if len(x) == 0: return 0, 0.0, 0.0, 0.0, 0.0, 0.0
        p = x[col].to_numpy(float)
        gp, gl = float(p[p > 0].sum()), float(-p[p < 0].sum())
        pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
        wr = float((p > 0).mean() * 100.0)
        eq = ACCOUNT_EQUITY + np.cumsum(p)
        pk = np.maximum.accumulate(np.insert(eq, 0, ACCOUNT_EQUITY))[1:]
        mdd = float(((pk - eq) / pk).max() * 100.0)
        dy = x.groupby("date")[col].sum()
        yrs = max((pd.Timestamp(x["date"].max()) - pd.Timestamp(x["date"].min())).days / 365.25, 0.5)
        sh = float((dy.mean() / dy.std(ddof=1)) * math.sqrt(len(dy) / yrs)) if len(dy) > 2 and dy.std(ddof=1) > 0 else 0.0
        return len(x), round(float(p.sum()), 0), round(pf, 2), round(wr, 1), round(sh, 2), round(mdd, 2)

    n, net, pf, wr, sh, mdd = _m(d)
    on, onet, opf, _, _, _ = _m(d[d["date"] >= OOS_START])
    _, s2net, s2pf, _, _, _ = _m(d, "s2")
    _, tnet, tpf, _, _, _ = _m(d.sort_values("net", ascending=False).iloc[3:] if len(d) > 5 else d.iloc[0:0])

    mc_win, mc_mdd = 0.0, 99.0
    if len(d) >= 15 and mc_runs > 0:
        rng, arr = np.random.default_rng(42), d["net"].to_numpy(float)
        mf, mm = np.empty(mc_runs), np.empty(mc_runs)
        for k in range(mc_runs):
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
    return {"n": n, "net": int(net), "pf": pf, "wr": wr, "sh": sh, "mdd": mdd, "oos_n": on, "oos_net": int(onet), "oos_pf": opf, "s2_pf": s2pf, "mc_win": mc_win, "mc_mdd": mc_mdd, "pass": sum([g1, g2, g3, g4, g5])}


def yearly_str(sub: pd.DataFrame, em: str):
    if len(sub) == 0: return "無"
    d = sub.copy()
    d["net"] = (d[f"pts_{em}"] - COST_PTS) * d["lots"] * TMF_POINT_VALUE
    parts = []
    for y in ("2022", "2023", "2024", "2025", "2026"):
        sy = d[d["year"] == y]
        if len(sy) == 0:
            parts.append(f"{y}:0筆")
        else:
            wr = int(round((sy["net"] > 0).mean() * 100))
            parts.append(f"{y}:{len(sy)}筆/{int(sy['net'].sum()):+,d}({wr}%)")
    return "｜".join(parts)


def main():
    day_agg, day_open_map, night_ev, night_am = load_data()
    ev = build_events(day_agg, day_open_map, night_ev, night_am, 0.06, 0.05)

    lines = ["🏔 <b>NS1v2 參數高原 × 擴充樣本 × 逐年拆解健檢</b>"]

    # 1. 固定賣超門檻 × 防超跌乖離 高原矩陣 (@08:45 與 @04:55)
    for em, label in (("0845", "隔早 08:45 出場"), ("0455", "夜盤 04:55 出場")):
        tbl = [f"賣超\\乖離 |  -1.5%       |  -2.0%       |  -2.5%       |  -3.0%"]
        tbl.append("-" * 68)
        for thr in (-50, -60, -70, -80, -90, -100):
            cells = []
            for b_fl in (-1.5, -2.0, -2.5, -3.0):
                m = eval_df(ev[(ev["inst_yi"] <= thr) & (ev["bias_ma20"] > b_fl)], em, mc_runs=1000)
                tag = "★" if m["pass"] == 5 else ("+" if m["pass"] >= 4 else " ")
                cells.append(f"{m['n']:3d}筆/{m['pf']:.2f}[{m['pass']}]{tag}")
            tbl.append(f"{thr:4d}億   | " + " | ".join(cells))
        lines.append(f"\n📊 <b>高原矩陣 ({label})</b> [筆數/PF/過關數]:\n<pre>" + html.escape("\n".join(tbl)) + "</pre>")

    # 2. 消除市值通膨：滾動 60 日分位數賣超 (擴充樣本並平衡各年份)
    lines.append("📈 <b>消除市值通膨：滾動60日賣超分位數 (bias > -2.0%, MC2000)</b>")
    q_variants = {}
    for qcol, qname in (("q15", "Q15(最差15%)"), ("q20", "Q20(最差20%)"), ("q25", "Q25(最差25%)"), ("q30", "Q30(最差30%)")):
        sub = ev[ev[qcol].notna() & (ev["inst_yi"] <= ev[qcol]) & (ev["inst_yi"] < -20.0) & (ev["bias_ma20"] > -2.0)]
        q_variants[qcol] = sub
        m8 = eval_df(sub, "0845", mc_runs=2000)
        m4 = eval_df(sub, "0455", mc_runs=2000)
        b8 = "🏆" if m8["pass"] == 5 else ("🟡" if m8["pass"] >= 4 else "▫️")
        lines.append(
            f"{b8} <b>{html.escape(qname)}</b>｜{m8['n']}筆\n"
            f"  @08:45 [{m8['pass']}/5]: 淨利 {m8['net']:+,d} PF {m8['pf']} Sh {m8['sh']} MDD {m8['mdd']}%｜OOS {m8['oos_n']}筆 PF {m8['oos_pf']}｜2xPF {m8['s2_pf']}｜MC {m8['mc_win']}%\n"
            f"  @04:55 [{m4['pass']}/5]: 淨利 {m4['net']:+,d} PF {m4['pf']} Sh {m4['sh']} MDD {m4['mdd']}%｜MC {m4['mc_win']}%"
        )

    # 3. K棒突破與實體門檻敏感度 (固定 -80億 & bias > -2.0%, @08:45)
    ktbl = ["突破\\實體 | body 0.03P5  | body 0.05P5  | body 0.07P5", "-" * 52]
    for brk in (0.04, 0.06, 0.08):
        row_c = []
        for bdy in (0.03, 0.05, 0.07):
            ev_k = build_events(day_agg, day_open_map, night_ev, night_am, brk, bdy)
            mk = eval_df(ev_k[(ev_k["inst_yi"] <= -80.0) & (ev_k["bias_ma20"] > -2.0)], "0845", mc_runs=1000)
            row_c.append(f"{mk['n']:2d}筆/{mk['pf']:.2f}[{mk['pass']}]")
        ktbl.append(f"brk {brk:.2f} | " + " | ".join(row_c))
    lines.append("\n🎛 <b>K棒敏感度 (-80億, bias>-2%, @08:45)</b>:\n<pre>" + html.escape("\n".join(ktbl)) + "</pre>")

    # 4. 逐年獨立成績單 (2022~2026)
    base_sub = ev[(ev["inst_yi"] <= -80.0) & (ev["bias_ma20"] > -2.0)]
    exp60_sub = ev[(ev["inst_yi"] <= -60.0) & (ev["bias_ma20"] > -2.0)]
    lines.append("📅 <b>2022～2026 逐年拆解</b>")
    lines.append("• <b>原版(-80億 @08:45, 65筆)</b>:\n  " + yearly_str(base_sub, "0845"))
    lines.append("• <b>原版(-80億 @04:55, 65筆)</b>:\n  " + yearly_str(base_sub, "0455"))
    lines.append(f"• <b>放寬(-60億 @08:45, {len(exp60_sub)}筆)</b>:\n  " + yearly_str(exp60_sub, "0845"))
    lines.append(f"• <b>滾動Q20(@08:45, {len(q_variants['q20'])}筆)</b>:\n  " + yearly_str(q_variants["q20"], "0845"))

    # 5. 與現有策略同日撞單檢查
    if os.path.exists(AUDIT_LOG_PATH):
        alog = pd.read_csv(AUDIT_LOG_PATH)
        alog["date"] = pd.to_datetime(alog["date"]).dt.strftime("%Y-%m-%d")
        ns_dates = set(base_sub["date"])
        ov = alog[alog["date"].isin(ns_dates)].groupby("strat_id")["date"].nunique().to_dict()
        lines.append("\n🔗 <b>與現有實盤策略同日重疊天數 (共65夜)</b>: " + (html.escape(str(ov)) if ov else "0 天重疊"))

    report = "\n".join(lines)
    print(report)
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump({"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}, fp)
    send_tg(report)


if __name__ == "__main__":
    main()
