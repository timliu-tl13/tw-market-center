import os, json, math, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
TXO_PATH = "data/txo_features_5y.parquet"
BREADTH_RAW_PATH = "data/weight_breadth_raw_5y.parquet"
OUT_JSON = "data/ns_regime_exit_diagnose.json"

ACCOUNT_EQUITY = 1_000_000.0
TMF_POINT_VALUE = 10.0
RISK_PCT = 0.0050
MAX_LOTS = 12
COST_PTS = 6.0
STRESS_2X_COST_PTS = 12.0
OOS_START = "2024-07-01"
EXIT_MODES = ("0130", "0300", "0455", "0845")

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()


def send_tg(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=15,
        )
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
    for n in (5, 10, 20):
        day_agg[f"ma{n}"] = day_agg["d_close"].rolling(n, min_periods=max(3, n // 2)).mean()

    vix_info = "無檔案"
    if os.path.exists(TXO_PATH):
        txo = pd.read_parquet(TXO_PATH)
        txo["date"] = pd.to_datetime(txo["date"]).dt.strftime("%Y-%m-%d")
        v_ok = txo[txo["txo_vix"].notna()]
        vix_info = f"txo_vix 非空 {len(v_ok)}/{len(txo)} ({v_ok['date'].min()}~{v_ok['date'].max()})" if len(v_ok) else "txo_vix 全空"
        day_agg = day_agg.merge(txo[["date", "txo_vix", "txo_vix_chg"]].drop_duplicates("date"), on="date", how="left")
    else:
        day_agg["txo_vix"], day_agg["txo_vix_chg"] = np.nan, np.nan

    if os.path.exists(BREADTH_RAW_PATH):
        br = pd.read_parquet(BREADTH_RAW_PATH)
        br["date"] = pd.to_datetime(br["date"]).dt.strftime("%Y-%m-%d")
        br["inst_yi"] = br.get("foreign_yi_stock", 0.0).fillna(0.0) + br.get("trust_yi_stock", 0.0).fillna(0.0)
        day_agg = day_agg.merge(br.groupby("date", as_index=False)["inst_yi"].sum(), on="date", how="left")
    day_agg["inst_yi"] = day_agg["inst_yi"].fillna(0.0)

    day_open_map = {d: float(g["open"].iloc[0]) for d, g in day_df.groupby("date", sort=True)}
    night_ev = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] >= 1500].groupby("date", sort=True)}
    night_am = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] <= 500].groupby("date", sort=True)}
    return day_agg, day_open_map, night_ev, night_am, vix_info


def sim_short_exit(ndf, entry_idx, next_open, sl_pts, exit_mode, be_r=0.85, tr_trig_r=1.80, tr_back_r=1.00):
    hhmm, o, h, l, c = ndf["hhmm"].to_numpy(), ndf["open"].to_numpy(), ndf["max"].to_numpy(), ndf["min"].to_numpy(), ndf["close"].to_numpy()
    epx = float(o[entry_idx])
    cur_sl, best_pnl = epx + sl_pts, 0.0
    cut = int(exit_mode) if exit_mode != "0845" else None
    xpx = float(next_open) if exit_mode == "0845" else float(c[-1])
    for j in range(entry_idx, len(ndf)):
        if cut is not None and 0 <= hhmm[j] <= 500 and hhmm[j] >= cut:
            xpx = float(o[j])
            break
        if h[j] >= cur_sl:
            xpx = cur_sl
            break
        cur_best = epx - float(l[j])
        if cur_best > best_pnl:
            best_pnl = cur_best
            if best_pnl >= be_r * sl_pts:
                cur_sl = min(cur_sl, epx - 10.0)
            if best_pnl >= tr_trig_r * sl_pts:
                cur_sl = min(cur_sl, epx - (best_pnl - tr_back_r * sl_pts))
    return epx - xpx


def collect_candidates(day_agg, day_open_map, night_ev, night_am):
    dates = day_agg["date"].tolist()
    cands = {"NS1": [], "NS2": []}
    for idx in range(len(day_agg) - 1):
        r = day_agg.iloc[idx]
        d, next_d = r["date"], dates[idx + 1]
        if next_d not in day_open_map:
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
        n_open, pre_hi, pre_lo = float(o[pre_us][0]), float(np.max(h[pre_us])), float(np.min(l[pre_us]))
        meta = {
            "date": d, "inst_yi": float(r["inst_yi"]), "day_bear": bool(r["d_close"] < r["d_open"]),
            "below_ma5": bool(pd.notna(r["ma5"]) and r["d_close"] < r["ma5"]),
            "below_ma10": bool(pd.notna(r["ma10"]) and r["d_close"] < r["ma10"]),
            "below_ma20": bool(pd.notna(r["ma20"]) and r["d_close"] < r["ma20"]),
        }
        next_open = day_open_map[next_d]

        # NS1 候選：美股開盤 21:15~23:45 黑 K 破歐盤箱底且在 VWAP 下
        for i in range(15, len(ndf) - 1):
            t = hhmm[i]
            if not (2115 <= t <= 2345) or (t % 100) % 15 != 14: continue
            bo, bc = float(o[max(0, i - 14)]), float(c[i])
            if bc < (pre_lo - 0.06 * p5) and bc < vwap[i] and (bo - bc) >= 0.05 * p5:
                sl = float(np.clip(0.40 * p5, 70.0, 550.0))
                rec = {**meta, "sl_pts": sl, "lots": calc_lots(sl)}
                for em in EXIT_MODES:
                    rec[f"pts_{em}"] = sim_short_exit(ndf, i + 1, next_open, sl, em, be_r=0.85)
                cands["NS1"].append(rec)
                break

        # NS2 候選：歐盤拉高誘多，美股 21:30~00:30 黑 K 灌破夜盤開盤價
        if pre_hi >= n_open + 0.10 * p5:
            for i in range(15, len(ndf) - 1):
                t = hhmm[i]
                if not ((2130 <= t <= 2359) or (0 <= t <= 30)) or (t % 100) % 15 != 14: continue
                bo, bc = float(o[max(0, i - 14)]), float(c[i])
                if bc < (n_open - 0.08 * p5) and (bo - bc) >= 0.05 * p5:
                    sl = float(np.clip(0.38 * p5, 70.0, 500.0))
                    rec = {**meta, "sl_pts": sl, "lots": calc_lots(sl)}
                    for em in EXIT_MODES:
                        rec[f"pts_{em}"] = sim_short_exit(ndf, i + 1, next_open, sl, em, be_r=0.85)
                    cands["NS2"].append(rec)
                    break
    return cands


def eval_subset(df: pd.DataFrame, em: str, run_mc: bool = False):
    if len(df) == 0:
        return {"n": 0, "net": 0, "pf": 0.0, "wr": 0.0, "sharpe": 0.0, "oos_n": 0, "oos_net": 0, "oos_pf": 0.0, "s2_pf": 0.0, "pass": 0}
    sub = df.copy()
    sub["net"] = (sub[f"pts_{em}"] - COST_PTS) * sub["lots"] * TMF_POINT_VALUE
    sub["s2"] = (sub[f"pts_{em}"] - STRESS_2X_COST_PTS) * sub["lots"] * TMF_POINT_VALUE

    def _m(d, col="net"):
        if len(d) == 0: return 0, 0.0, 0.0, 0.0, 0.0
        p = d[col].to_numpy(float)
        gp, gl = float(p[p > 0].sum()), float(-p[p < 0].sum())
        pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
        wr = float((p > 0).mean() * 100.0)
        dy = d.groupby("date")[col].sum()
        yrs = max((pd.Timestamp(d["date"].max()) - pd.Timestamp(d["date"].min())).days / 365.25, 0.5)
        sh = float((dy.mean() / dy.std(ddof=1)) * math.sqrt(len(dy) / yrs)) if len(dy) > 2 and dy.std(ddof=1) > 0 else 0.0
        return len(d), round(float(p.sum()), 0), round(pf, 2), round(wr, 1), round(sh, 2)

    n, net, pf, wr, sh = _m(sub)
    on, onet, opf, _, _ = _m(sub[sub["date"] >= OOS_START])
    _, s2net, s2pf, _, _ = _m(sub, "s2")
    _, tnet, tpf, _, _ = _m(sub.sort_values("net", ascending=False).iloc[3:] if len(sub) > 5 else sub.iloc[0:0])

    mc_win, mc_mdd = 0.0, 99.0
    if run_mc and len(sub) >= 15:
        rng, arr = np.random.default_rng(42), sub["net"].to_numpy(float)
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
    g5 = run_mc and mc_win >= 90.0 and mc_mdd < 15.0
    return {
        "n": n, "net": int(net), "pf": pf, "wr": wr, "sharpe": sh,
        "oos_n": on, "oos_net": int(onet), "oos_pf": opf, "s2_pf": s2pf,
        "mc_win": mc_win, "mc_mdd": mc_mdd, "pass": sum([g1, g2, g3, g4, g5]),
    }


def main():
    day_agg, day_open_map, night_ev, night_am, vix_info = load_data()
    cands = collect_candidates(day_agg, day_open_map, night_ev, night_am)

    regimes = {
        "All(無濾網)": lambda d: d,
        "R1_破MA5": lambda d: d[d["below_ma5"]],
        "R2_破MA10": lambda d: d[d["below_ma10"]],
        "R3_破MA20": lambda d: d[d["below_ma20"]],
        "R4_法人<=-80億": lambda d: d[d["inst_yi"] <= -80.0],
        "R5_破MA10或賣80億": lambda d: d[d["below_ma10"] | (d["inst_yi"] <= -80.0)],
        "R6_破MA20且賣50億": lambda d: d[d["below_ma20"] & (d["inst_yi"] <= -50.0)],
    }

    lines = ["🔬 <b>NS1/NS2 政權濾網 × 出場時點診斷</b>", f"📌 VIX 檢查: {vix_info}", "━━━━━━━━━━━━━━"]
    all_rows = []
    for sk in ("NS1", "NS2"):
        df = pd.DataFrame(cands[sk])
        lines.append(f"<b>【{sk} 出場時點拆解 (All 無濾網, BE=0.85R)】</b>")
        for em in EXIT_MODES:
            m = eval_subset(df, em)
            lines.append(f"  ⏱ {em[:2]}:{em[2:]} | {m['n']:3d}筆 淨利 {m['net']:+7,d} PF {m['pf']:.2f} | OOS {m['oos_net']:+7,d} (PF {m['oos_pf']:.2f})")

        lines.append(f"<b>【{sk} 政權濾網矩陣 (挑最佳出場點)】</b>")
        for rname, rfn in regimes.items():
            sub = rfn(df)
            best_em, best_m = max(((em, eval_subset(sub, em)) for em in EXIT_MODES), key=lambda x: (x[1]["pf"], x[1]["net"]))
            m_full = eval_subset(sub, best_em, run_mc=True)
            all_rows.append({"strat": sk, "regime": rname, "exit": best_em, **m_full})
            badge = "🏆" if m_full["pass"] == 5 else ("🟡" if m_full["pass"] >= 3 else "▫️")
            lines.append(
                f"  {badge} {rname} @{best_em[:2]}:{best_em[2:]} [{m_full['pass']}/5] | "
                f"{m_full['n']}筆 淨利 {m_full['net']:+,d} PF {m_full['pf']} Sh {m_full['sharpe']} | "
                f"OOS {m_full['oos_n']}筆 {m_full['oos_net']:+,d} (PF {m_full['oos_pf']}) | 2xPF {m_full['s2_pf']}"
            )
        lines.append("━━━━━━━━━━━━━━")

    top = sorted(all_rows, key=lambda x: (x["pass"], x["sharpe"], x["pf"]), reverse=True)[:3]
    lines.append("🏅 <b>Top 3 候選組合 (含 MC2000)</b>")
    for t in top:
        lines.append(f"• {t['strat']} {t['regime']} @{t['exit'][:2]}:{t['exit'][2:]} [{t['pass']}/5] | MC勝率 {t['mc_win']}% P95_MDD {t['mc_mdd']}%")

    report = "\n".join(lines)
    print(report)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"vix_info": vix_info, "rows": all_rows}, f, ensure_ascii=False, indent=2)
    send_tg(report)


if __name__ == "__main__":
    main()
