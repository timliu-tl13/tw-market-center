import os, json, math, html, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
BREADTH_RAW_PATH = "data/weight_breadth_raw_5y.parquet"
OUT_JSON = "data/ns1v2_scaled_audit.json"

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
    chunks, cur, cur_len = [], [], 0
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
    br["raw_turn"] = pd.to_numeric(br["close"], errors="coerce").fillna(0.0) * pd.to_numeric(br["Trading_Volume"], errors="coerce").fillna(0.0)
    bd = br.groupby("date", as_index=False).agg(inst_yi=("inst_yi", "sum"), raw_turn=("raw_turn", "sum"))
    scale_div = 1e8 if bd["raw_turn"].median() > 1e9 else 1e5
    bd["turn_yi"] = bd["raw_turn"] / scale_div
    day_agg = day_agg.merge(bd[["date", "inst_yi", "turn_yi"]], on="date", how="left")
    day_agg["inst_yi"] = day_agg["inst_yi"].fillna(0.0)
    day_agg["turn_ma20_yi"] = day_agg["turn_yi"].replace(0, np.nan).rolling(20, min_periods=5).mean().bfill()

    day_agg["flow_turn_pct"] = day_agg["inst_yi"] / day_agg["turn_ma20_yi"] * 100.0
    day_agg["flow_idx20k_yi"] = day_agg["inst_yi"] / (day_agg["ma20"] / 20000.0)
    day_agg["abs_flow_ma120"] = day_agg["inst_yi"].abs().rolling(120, min_periods=25).mean().bfill()
    day_agg["flow_abs120_mult"] = day_agg["inst_yi"] / day_agg["abs_flow_ma120"].replace(0, np.nan)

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


def build_events(day_agg, day_open_map, night_ev, night_am):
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
            if bc < (pre_lo - 0.06 * p5) and bc < vwap[i] and (bo - bc) >= 0.05 * p5:
                sl = float(np.clip(0.40 * p5, 70.0, 550.0))
                rows.append({
                    "date": d, "year": d[:4], "inst_yi": float(r["inst_yi"]), "bias_ma20": float(r["bias_ma20"]),
                    "flow_turn_pct": float(r["flow_turn_pct"]),
                    "flow_idx20k_yi": float(r["flow_idx20k_yi"]),
                    "flow_abs120_mult": float(r["flow_abs120_mult"]),
                    "lots": calc_lots(sl),
                    "pts_0455": sim_night_short(ndf, i + 1, next_open, sl, "0455"),
                    "pts_0845": sim_night_short(ndf, i + 1, next_open, sl, "0845"),
                })
                break
    return pd.DataFrame(rows)


def eval_df(sub: pd.DataFrame, em: str = "0455", mc_runs: int = 2000):
    if len(sub) == 0:
        return {"n": 0, "net": 0, "pf": 0.0, "sh": 0.0, "mdd": 0.0, "oos_n": 0, "oos_pf": 0.0, "s2_pf": 0.0, "mc_win": 0.0, "pass": 0}
    d = sub.copy()
    d["net"] = (d[f"pts_{em}"] - COST_PTS) * d["lots"] * TMF_POINT_VALUE
    d["s2"] = (d[f"pts_{em}"] - STRESS_2X_COST_PTS) * d["lots"] * TMF_POINT_VALUE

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

    n, net, pf, sh, mdd = _m(d)
    on, onet, opf, _, _ = _m(d[d["date"] >= OOS_START])
    _, s2net, s2pf, _, _ = _m(d, "s2")
    _, tnet, tpf, _, _ = _m(d.sort_values("net", ascending=False).iloc[3:] if len(d) > 5 else d.iloc[0:0])

    mc_win, mc_mdd = 0.0, 99.0
    if len(d) >= 15:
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
    return {"n": n, "net": int(net), "pf": pf, "sh": sh, "mdd": mdd, "oos_n": on, "oos_pf": opf, "s2_pf": s2pf, "mc_win": mc_win, "pass": sum([g1, g2, g3, g4, g5])}


def yearly_str(sub: pd.DataFrame, em: str):
    d = sub.copy()
    d["net"] = (d[f"pts_{em}"] - COST_PTS) * d["lots"] * TMF_POINT_VALUE
    return "｜".join(
        f"{y}:{len(d[d['year']==y])}筆/{int(d[d['year']==y]['net'].sum()):+,d}" if len(d[d["year"] == y]) else f"{y}:0筆"
        for y in ("2022", "2023", "2024", "2025", "2026")
    )


def main():
    day_agg, day_open_map, night_ev, night_am = load_data()
    ev = build_events(day_agg, day_open_map, night_ev, night_am)
    ev_b = ev[ev["bias_ma20"] > -2.5].copy()

    t22 = day_agg[day_agg["date"].str.startswith("2022")]["turn_ma20_yi"].median()
    t26 = day_agg[day_agg["date"].str.startswith("2026")]["turn_ma20_yi"].median()
    lines = [
        "⚖️ <b>NS1v2 市場規模標準化對決 (bias > -2.5%, MC2000)</b>",
        f"17檔權值20日均成交額中位數：2022年 <b>{t22:.0f}億</b> ➔ 2026年 <b>{t26:.0f}億</b> ({t26/max(t22,1):.1f}倍)",
        "━━━━━━━━━━━━━━",
    ]

    groups = [
        ("① 權值成交額佔比 (inst_yi / 權值20日均成交額)", "flow_turn_pct", [(-2.5, "≤-2.5%"), (-3.0, "≤-3.0%"), (-3.5, "≤-3.5%"), (-4.0, "≤-4.0%"), (-4.5, "≤-4.5%"), (-5.0, "≤-5.0%")]),
        ("② 指數點位縮放 (錨定台指20,000點等效億數)", "flow_idx20k_yi", [(-50, "等效≤-50億"), (-60, "等效≤-60億"), (-70, "等效≤-70億"), (-80, "等效≤-80億"), (-90, "等效≤-90億")]),
        ("③ 半年資金吞吐倍數 (inst_yi / 120日均|inst_yi|)", "flow_abs120_mult", [(-1.0, "≤-1.0x"), (-1.2, "≤-1.2x"), (-1.4, "≤-1.4x"), (-1.6, "≤-1.6x"), (-1.8, "≤-1.8x")]),
    ]

    best_picks = []
    for title, col, thrs in groups:
        lines.append(f"<b>{html.escape(title)}</b>")
        for val, label in thrs:
            sub = ev_b[ev_b[col] <= val]
            m4 = eval_df(sub, "0455")
            m8 = eval_df(sub, "0845")
            b4 = "🏆" if m4["pass"] == 5 else ("🟡" if m4["pass"] >= 4 else "▫️")
            b8 = "🏆" if m8["pass"] == 5 else ("🟡" if m8["pass"] >= 4 else "▫️")
            lines.append(
                f"  {html.escape(label)} ({m4['n']}筆)｜"
                f"@04:55 {b4}[{m4['pass']}/5] PF {m4['pf']} Sh {m4['sh']} 淨利 {m4['net']:+,d} (MC {m4['mc_win']}%)｜"
                f"@08:45 {b8}[{m8['pass']}/5] PF {m8['pf']} 淨利 {m8['net']:+,d}"
            )
            best_picks.append((m4["pass"], m4["sh"], m4["pf"], f"{title[:8]} {label} @04:55", sub, "0455"))
            best_picks.append((m8["pass"], m8["sh"], m8["pf"], f"{title[:8]} {label} @08:45", sub, "0845"))
        lines.append("")

    lines.append("📅 <b>各方法最佳代表 vs 固定-70億 逐年筆數與損益均衡度</b>")
    fix70 = ev_b[ev_b["inst_yi"] <= -70.0]
    lines.append(f"• <b>固定≤-70億 @04:55 ({len(fix70)}筆)</b>:\n  " + yearly_str(fix70, "0455"))
    seen = set()
    for _, _, _, tag, sub_df, em in sorted(best_picks, key=lambda x: (x[0], x[1], x[2]), reverse=True):
        grp_key = tag[:6] + em
        if grp_key in seen or len(seen) >= 4:
            continue
        seen.add(grp_key)
        lines.append(f"• <b>{html.escape(tag)} ({len(sub_df)}筆)</b>:\n  " + yearly_str(sub_df, em))

    report = "\n".join(lines)
    print(report)
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump({"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}, fp)
    send_tg(report)


if __name__ == "__main__":
    main()
