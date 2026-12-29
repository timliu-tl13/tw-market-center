import os, json, math, html, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
BREADTH_RAW_PATH = "data/weight_breadth_raw_5y.parquet"
OUT_JSON = "data/mr34_ns1v2_audit.json"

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
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": text, "parse_mode": "HTML"},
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
    day_agg["p20_post"] = day_agg["park1"].rolling(20, min_periods=10).mean().bfill()
    day_agg["p5_pre"] = day_agg["p5_post"].shift(1).bfill()
    day_agg["p20_pre"] = day_agg["p20_post"].shift(1).bfill()
    day_agg["ma20"] = day_agg["d_close"].rolling(20, min_periods=10).mean()
    day_agg["bias_ma20"] = (day_agg["d_close"] - day_agg["ma20"]) / day_agg["ma20"] * 100.0
    day_agg["prev_close"] = day_agg["d_close"].shift(1)
    day_agg["prev_ma20"] = day_agg["ma20"].shift(1)

    if os.path.exists(BREADTH_RAW_PATH):
        br = pd.read_parquet(BREADTH_RAW_PATH)
        br["date"] = pd.to_datetime(br["date"]).dt.strftime("%Y-%m-%d")
        br["inst_yi"] = br.get("foreign_yi_stock", 0.0).fillna(0.0) + br.get("trust_yi_stock", 0.0).fillna(0.0)
        day_agg = day_agg.merge(br.groupby("date", as_index=False)["inst_yi"].sum(), on="date", how="left")
    day_agg["inst_yi"] = day_agg["inst_yi"].fillna(0.0)
    day_agg["prev_inst_yi"] = day_agg["inst_yi"].shift(1).fillna(0.0)

    day_groups = {d: g.reset_index(drop=True) for d, g in day_df.groupby("date", sort=True)}
    night_ev = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] >= 1500].groupby("date", sort=True)}
    night_am = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] <= 500].groupby("date", sort=True)}
    return day_agg, day_groups, night_ev, night_am


def run_mr3(day_agg, day_groups):
    trades = []
    for _, r in day_agg.iterrows():
        d = r["date"]
        if d not in day_groups or pd.isna(r["prev_ma20"]) or pd.isna(r["prev_close"]):
            continue
        p5, p20 = float(r["p5_pre"]), float(r["p20_pre"])
        if p5 < 50 or p20 < 50 or (p5 / p20) >= 1.35:
            continue
        if not (float(r["prev_close"]) > float(r["prev_ma20"]) and float(r["prev_inst_yi"]) > -80.0):
            continue
        g = day_groups[d]
        if len(g) < 60:
            continue
        hhmm = g["hhmm"].to_numpy()
        o, h, l, c, v = g["open"].to_numpy(), g["max"].to_numpy(), g["min"].to_numpy(), g["close"].to_numpy(), g["volume"].to_numpy()
        vwap = np.cumsum(((h + l + c) / 3.0) * np.maximum(v, 1.0)) / np.cumsum(np.maximum(v, 1.0))

        entry_idx, bar_lo = None, 0.0
        for i in range(5, len(g) - 1):
            t = hhmm[i]
            if t < 909 or t > 1130 or (t % 100) % 5 != 4:
                continue
            b0 = max(0, i - 4)
            bo, bh, bl, bc = float(o[b0]), float(np.max(h[b0:i+1])), float(np.min(l[b0:i+1])), float(c[i])
            if bl <= vwap[i] - 0.30 * p5 and bc > bo and (bc - bl) >= 0.40 * max(bh - bl, 1.0):
                entry_idx, bar_lo = i + 1, bl
                break
        if entry_idx is None:
            continue

        epx = float(o[entry_idx])
        sl_pts = float(np.clip((epx - bar_lo) + 0.15 * p5, 65.0, 420.0))
        cur_sl, best_pnl, xpx = epx - sl_pts, 0.0, float(c[-1])
        for j in range(entry_idx, len(g)):
            if hhmm[j] >= 1325:
                xpx = float(o[j]); break
            if l[j] <= cur_sl:
                xpx = cur_sl; break
            cur_best = float(h[j]) - epx
            if cur_best > best_pnl:
                best_pnl = cur_best
                if best_pnl >= 1.00 * sl_pts: cur_sl = max(cur_sl, epx + 10.0)
                if best_pnl >= 1.80 * sl_pts: cur_sl = max(cur_sl, epx + (best_pnl - 1.00 * sl_pts))
        trades.append({"date": d, "lots": calc_lots(sl_pts), "gross_pts": xpx - epx})
    return trades


def run_mr4(day_agg, day_groups):
    trades = []
    for _, r in day_agg.iterrows():
        d = r["date"]
        if d not in day_groups or pd.isna(r["prev_close"]):
            continue
        p5, p20 = float(r["p5_pre"]), float(r["p20_pre"])
        if p5 < 50 or p20 < 50 or (p5 / p20) >= 1.25:
            continue
        g = day_groups[d]
        if len(g) < 60:
            continue
        hhmm, o, h, l, c = g["hhmm"].to_numpy(), g["open"].to_numpy(), g["max"].to_numpy(), g["min"].to_numpy(), g["close"].to_numpy()
        prev_c, day_open = float(r["prev_close"]), float(o[0])
        gap_pct = (day_open - prev_c) / prev_c * 100.0
        if not (0.30 <= abs(gap_pct) <= 1.00):
            continue
        p_inst = float(r["prev_inst_yi"])
        if gap_pct > 0 and p_inst <= 20.0:
            direction = -1
        elif gap_pct < 0 and p_inst >= -20.0:
            direction = 1
        else:
            continue

        entry_idx = None
        for i in range(5, len(g) - 1):
            t = hhmm[i]
            if t < 854 or t > 919 or (t % 100) % 5 != 4:
                continue
            bo, bc = float(o[max(0, i - 4)]), float(c[i])
            if (direction == -1 and bc < bo and bc < day_open) or (direction == 1 and bc > bo and bc > day_open):
                entry_idx = i + 1
                break
        if entry_idx is None:
            continue

        epx = float(o[entry_idx])
        tp_px = prev_c + 0.25 * (day_open - prev_c)
        if direction * (tp_px - epx) < 20.0:
            continue
        ext_dist = (float(np.max(h[:entry_idx])) - epx) if direction == -1 else (epx - float(np.min(l[:entry_idx])))
        sl_pts = float(np.clip(max(ext_dist, 0.20 * p5) + 0.10 * p5, 65.0, 380.0))
        sl_px, xpx = epx - direction * sl_pts, float(c[-1])
        for j in range(entry_idx, len(g)):
            if hhmm[j] >= 1130:
                xpx = float(o[j]); break
            if direction == 1:
                if l[j] <= sl_px: xpx = sl_px; break
                if h[j] >= tp_px: xpx = tp_px; break
            else:
                if h[j] >= sl_px: xpx = sl_px; break
                if l[j] <= tp_px: xpx = tp_px; break
        trades.append({"date": d, "lots": calc_lots(sl_pts), "gross_pts": direction * (xpx - epx)})
    return trades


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


def run_ns1v2(day_agg, day_groups, night_ev, night_am):
    dates = day_agg["date"].tolist()
    t_0455, t_0845 = [], []
    for idx in range(len(day_agg) - 1):
        r = day_agg.iloc[idx]
        d, next_d = r["date"], dates[idx + 1]
        if next_d not in day_groups or pd.isna(r["bias_ma20"]):
            continue
        # R4 法人重賣 (<= -80億) 且防超跌 (bias_ma20 > -2.0%)
        if not (float(r["inst_yi"]) <= -80.0 and float(r["bias_ma20"]) > -2.0):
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
        next_open = float(day_groups[next_d]["open"].iloc[0])

        for i in range(15, len(ndf) - 1):
            t = hhmm[i]
            if not (2115 <= t <= 2345) or (t % 100) % 15 != 14:
                continue
            bo, bc = float(o[max(0, i - 14)]), float(c[i])
            if bc < (pre_lo - 0.06 * p5) and bc < vwap[i] and (bo - bc) >= 0.05 * p5:
                sl = float(np.clip(0.40 * p5, 70.0, 550.0))
                lots = calc_lots(sl)
                t_0455.append({"date": d, "lots": lots, "gross_pts": sim_night_short(ndf, i + 1, next_open, sl, "0455")})
                t_0845.append({"date": d, "lots": lots, "gross_pts": sim_night_short(ndf, i + 1, next_open, sl, "0845")})
                break
    return t_0455, t_0845


def evaluate_trades(name: str, trades: list):
    if not trades:
        return {"name": name, "n": 0, "pass_count": 0, "gates": {}, "daily_pnl": pd.Series(dtype=float)}
    df = pd.DataFrame(trades)
    df["net_ntd"] = (df["gross_pts"] - COST_PTS) * df["lots"] * TMF_POINT_VALUE
    df["stress_ntd"] = (df["gross_pts"] - STRESS_2X_COST_PTS) * df["lots"] * TMF_POINT_VALUE

    def _stats(sub: pd.DataFrame, col: str = "net_ntd"):
        if len(sub) == 0:
            return {"n": 0, "net_ntd": 0.0, "pf": 0.0, "wr": 0.0, "sharpe": 0.0, "mdd_pct": 0.0}
        pnl = sub[col].to_numpy(float)
        gp, gl = float(pnl[pnl > 0].sum()), float(-pnl[pnl < 0].sum())
        pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
        wr = float((pnl > 0).mean() * 100.0)
        eq = ACCOUNT_EQUITY + np.cumsum(pnl)
        peak = np.maximum.accumulate(np.insert(eq, 0, ACCOUNT_EQUITY))[1:]
        mdd_pct = float(((peak - eq) / peak).max() * 100.0)
        daily = sub.groupby("date")[col].sum()
        years = max((pd.Timestamp(sub["date"].max()) - pd.Timestamp(sub["date"].min())).days / 365.25, 0.5)
        sharpe = float((daily.mean() / daily.std(ddof=1)) * math.sqrt(len(daily) / years)) if len(daily) > 2 and daily.std(ddof=1) > 0 else 0.0
        return {"n": int(len(sub)), "net_ntd": round(float(pnl.sum()), 0), "pf": round(pf, 2), "wr": round(wr, 1), "sharpe": round(sharpe, 2), "mdd_pct": round(mdd_pct, 2)}

    full, is_s, oos_s = _stats(df), _stats(df[df["date"] < OOS_START]), _stats(df[df["date"] >= OOS_START])
    stress_s = _stats(df, "stress_ntd")
    trim_s = _stats(df.sort_values("net_ntd", ascending=False).iloc[3:] if len(df) > 5 else df.iloc[0:0])

    rng, arr, n = np.random.default_rng(42), df["net_ntd"].to_numpy(float), len(df)
    mc_finals, mc_mdds = np.empty(2000), np.empty(2000)
    for k in range(2000):
        samp = rng.choice(arr, size=n, replace=True)
        eq = ACCOUNT_EQUITY + np.cumsum(samp)
        pk = np.maximum.accumulate(np.insert(eq, 0, ACCOUNT_EQUITY))[1:]
        mc_finals[k], mc_mdds[k] = samp.sum(), ((pk - eq) / pk).max() * 100.0
    mc_win, mc_mdd = round(float((mc_finals > 0).mean() * 100.0), 1), round(float(np.percentile(mc_mdds, 95)), 2)

    gates = {
        "G1_Full": full["n"] >= 30 and full["pf"] >= 1.25 and full["sharpe"] >= 0.60 and full["net_ntd"] > 0,
        "G2_OOS": oos_s["n"] >= 10 and oos_s["pf"] >= 1.15 and oos_s["net_ntd"] > 0,
        "G3_2xCost": stress_s["pf"] >= 1.10 and stress_s["net_ntd"] > 0,
        "G4_NoTop3": trim_s["pf"] >= 1.10 and trim_s["net_ntd"] > 0,
        "G5_MC": mc_win >= 90.0 and mc_mdd < 15.0,
    }
    return {
        "name": name, "date_range": f"{df['date'].min()} ~ {df['date'].max()}",
        "full": full, "is": is_s, "oos": oos_s, "stress2x": stress_s, "trim3": trim_s,
        "mc_win_prob": mc_win, "mc_p95_mdd": mc_mdd,
        "gates": gates, "pass_count": sum(1 for v in gates.values() if v),
        "daily_pnl": df.groupby("date")["net_ntd"].sum(),
    }


def main():
    day_agg, day_groups, night_ev, night_am = load_data()
    ns_0455, ns_0845 = run_ns1v2(day_agg, day_groups, night_ev, night_am)
    res = {
        "MR3": evaluate_trades("MR3 順大勢急殺拉回多", run_mr3(day_agg, day_groups)),
        "MR4": evaluate_trades("MR4 無籌碼跳空回補", run_mr4(day_agg, day_groups)),
        "NS1v2_0455": evaluate_trades("NS1v2 防超跌夜空@04:55", ns_0455),
        "NS1v2_0845": evaluate_trades("NS1v2 防超跌夜空@08:45", ns_0845),
    }
    pnl_df = pd.DataFrame({k: v["daily_pnl"] for k, v in res.items()}).fillna(0.0)
    corr = pnl_df.corr().round(2) if not pnl_df.empty else pd.DataFrame()

    lines = ["🧪 <b>第二輪 5 關卡審計：MR3 ＋ MR4 ＋ NS1v2</b>", f"完整 5 年｜OOS ≥ {OOS_START}｜風險 0.50%｜成本 6/12點", "━━━━━━━━━━━━━━"]
    out_save = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "strategies": {}, "corr": corr.to_dict() if not corr.empty else {}}
    for k in ("MR3", "MR4", "NS1v2_0455", "NS1v2_0845"):
        r = res[k]
        out_save["strategies"][k] = {kk: vv for kk, vv in r.items() if kk != "daily_pnl"}
        safe_name = html.escape(r["name"])
        if r.get("n", 1) == 0:
            lines.append(f"❌ <b>{safe_name}</b>：無觸發交易")
            continue
        f, o, s2 = r["full"], r["oos"], r["stress2x"]
        g_str = "".join("✅" if v else "❌" for v in r["gates"].values())
        badge = "🏆" if r["pass_count"] == 5 else ("🟡" if r["pass_count"] >= 3 else "🔴")
        lines.append(
            f"{badge} <b>{safe_name}</b> [{r['pass_count']}/5] {g_str}\n"
            f"   全期({r['date_range']}): {f['n']}筆｜淨利 {f['net_ntd']:+,.0f}｜PF {f['pf']}｜勝率 {f['wr']}%｜Sh {f['sharpe']}｜MDD {f['mdd_pct']}%\n"
            f"   OOS: {o['n']}筆 淨利 {o['net_ntd']:+,.0f} (PF {o['pf']})｜2x滑價淨利 {s2['net_ntd']:+,.0f} (PF {s2['pf']})\n"
            f"   MC2000: 正報酬 {r['mc_win_prob']}%｜P95 MDD {r['mc_p95_mdd']}%"
        )
    if not corr.empty:
        lines.append("━━━━━━━━━━━━━━\n🔗 <b>策略日損益相關係數</b>:\n<pre>" + html.escape(corr.to_string()) + "</pre>")

    report = "\n".join(lines)
    print(report)
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out_save, fp, ensure_ascii=False, indent=2)
    send_tg(report)


if __name__ == "__main__":
    main()
