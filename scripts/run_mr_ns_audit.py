import os, json, math, warnings
from datetime import datetime
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
TXO_PATH = "data/txo_features_5y.parquet"
BREADTH_RAW_PATH = "data/weight_breadth_raw_5y.parquet"
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"
OUT_JSON = "data/mr_ns_4strat_audit.json"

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
        requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=15,
        )
    except Exception as e:
        print(f"[WARN] TG 發送失敗: {e}")


def load_data():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["time_hm"] = tx["time"].astype(str).str.slice(0, 5)
    sort_cols = ["date", "time_hm", "contract_date"] if "contract_date" in tx.columns else ["date", "time_hm"]
    tx = tx.sort_values(sort_cols).drop_duplicates(subset=["date", "time_hm"], keep="first").reset_index(drop=True)

    hm_split = tx["time_hm"].str.split(":", expand=True)
    tx["hhmm"] = hm_split[0].astype(int) * 100 + hm_split[1].astype(int)
    for col in ("open", "max", "min", "close", "volume"):
        tx[col] = pd.to_numeric(tx[col], errors="coerce").fillna(0.0).astype(float)

    day_df = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].copy()
    day_agg = day_df.groupby("date", sort=True).agg(
        d_open=("open", "first"), d_high=("max", "max"), d_low=("min", "min"),
        d_close=("close", "last"), d_vol=("volume", "sum"),
    ).reset_index()

    hl_ratio = (day_agg["d_high"] / day_agg["d_low"].replace(0, np.nan)).clip(lower=1.0001)
    day_agg["park1"] = np.sqrt((np.log(hl_ratio) ** 2) / (4.0 * math.log(2.0))) * day_agg["d_close"]
    day_agg["p5_post"] = day_agg["park1"].rolling(5, min_periods=3).mean().bfill()
    day_agg["p5_pre"] = day_agg["p5_post"].shift(1).bfill()
    day_agg["ma5"] = day_agg["d_close"].rolling(5, min_periods=3).mean()
    day_agg["ma20"] = day_agg["d_close"].rolling(20, min_periods=10).mean()
    day_agg["bias_ma20"] = (day_agg["d_close"] - day_agg["ma20"]) / day_agg["ma20"] * 100.0
    day_agg["prev_bias_ma20"] = day_agg["bias_ma20"].shift(1)
    day_agg["weekday"] = pd.to_datetime(day_agg["date"]).dt.weekday

    if os.path.exists(TXO_PATH):
        txo = pd.read_parquet(TXO_PATH)
        txo["date"] = pd.to_datetime(txo["date"]).dt.strftime("%Y-%m-%d")
        day_agg = day_agg.merge(txo[["date", "txo_vix", "txo_vix_chg", "txo_pc_ratio"]].drop_duplicates("date"), on="date", how="left")
    else:
        day_agg["txo_vix"], day_agg["txo_vix_chg"] = np.nan, np.nan
    day_agg["prev_vix_chg"] = day_agg["txo_vix_chg"].shift(1)

    if os.path.exists(BREADTH_RAW_PATH):
        br = pd.read_parquet(BREADTH_RAW_PATH)
        br["date"] = pd.to_datetime(br["date"]).dt.strftime("%Y-%m-%d")
        br["inst_yi"] = (br["foreign_yi_stock"].fillna(0.0) if "foreign_yi_stock" in br.columns else 0.0) + (br["trust_yi_stock"].fillna(0.0) if "trust_yi_stock" in br.columns else 0.0)
        day_agg = day_agg.merge(br.groupby("date", as_index=False)["inst_yi"].sum(), on="date", how="left")
    else:
        day_agg["inst_yi"] = 0.0
    day_agg["inst_yi"] = day_agg["inst_yi"].fillna(0.0)
    day_agg["prev_inst_yi"] = day_agg["inst_yi"].shift(1).fillna(0.0)

    intra_map = {}
    if os.path.exists(INTRADAY_FEAT_PATH):
        idf = pd.read_parquet(INTRADAY_FEAT_PATH)
        idf["date"] = pd.to_datetime(idf["date"]).dt.strftime("%Y-%m-%d")
        for _, r in idf.iterrows():
            intra_map[r["date"]] = r.to_dict()

    day_groups = {d: g.reset_index(drop=True) for d, g in day_df.groupby("date", sort=True)}
    night_ev = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] >= 1500].groupby("date", sort=True)}
    night_am = {d: g.reset_index(drop=True) for d, g in tx[tx["hhmm"] <= 500].groupby("date", sort=True)}
    return tx, day_agg, day_groups, night_ev, night_am, intra_map


def calc_lots(sl_pts: float) -> int:
    if sl_pts <= 0:
        return 1
    return max(1, min(MAX_LOTS, int((ACCOUNT_EQUITY * RISK_PCT) / (sl_pts * TMF_POINT_VALUE))))


def run_mr1(day_agg, day_groups, intra_map):
    trades = []
    for _, row in day_agg.iterrows():
        d = row["date"]
        if d not in intra_map or d not in day_groups or int(row["weekday"]) == 2:
            continue
        if abs(float(row["prev_inst_yi"])) >= 120.0:
            continue
        p5 = float(row["p5_pre"])
        if not np.isfinite(p5) or p5 < 50:
            continue
        feat = intra_map[d]
        tsmc_ret, tech_bk = float(feat.get("s15_tsmc_ret", np.nan)), float(feat.get("s15_tech_bk", np.nan))
        if np.isnan(tsmc_ret) or np.isnan(tech_bk):
            continue
        g = day_groups[d]
        if len(g) < 60:
            continue
        hhmm = g["hhmm"].to_numpy()
        o, h, l, c, v = g["open"].to_numpy(), g["max"].to_numpy(), g["min"].to_numpy(), g["close"].to_numpy(), g["volume"].to_numpy()
        tp = (h + l + c) / 3.0
        vwap = np.cumsum(tp * np.maximum(v, 1.0)) / np.cumsum(np.maximum(v, 1.0))
        orb_mask = (hhmm >= 845) & (hhmm <= 914)
        if not np.any(orb_mask):
            continue
        orb_hi, orb_lo = float(np.max(h[orb_mask])), float(np.min(l[orb_mask]))

        entry_idx, direction, sl_pts = None, 0, 0.0
        for i in range(len(g)):
            t = hhmm[i]
            if t < 919 or t > 1130 or (t % 100) % 5 != 4:
                continue
            b0 = max(0, i - 4)
            bo, bh, bl, bc = o[b0], float(np.max(h[b0:i+1])), float(np.min(l[b0:i+1])), c[i]
            if bh > orb_hi and (bh - vwap[i]) >= 0.25 * p5 and bc < orb_hi and bc < bo and (tsmc_ret <= 0.0 or tech_bk >= 0.50):
                direction, entry_idx = -1, i + 1
                sl_pts = float(np.clip((bh - bc) + 0.12 * p5, 60.0, 400.0))
                break
            if bl < orb_lo and (vwap[i] - bl) >= 0.25 * p5 and bc > orb_lo and bc > bo and (tsmc_ret >= 0.0 or tech_bk <= 0.35):
                direction, entry_idx = 1, i + 1
                sl_pts = float(np.clip((bc - bl) + 0.12 * p5, 60.0, 400.0))
                break

        if entry_idx is None or entry_idx >= len(g) - 1:
            continue
        entry_px, sl_px, exit_px, exit_reason = float(o[entry_idx]), float(o[entry_idx]) - direction * sl_pts, float(c[-1]), "13:15平倉"
        for j in range(entry_idx, len(g)):
            if hhmm[j] >= 1315:
                exit_px, exit_reason = float(o[j]), "13:15平倉"
                break
            if direction == 1:
                if l[j] <= sl_px: exit_px, exit_reason = sl_px, "停損"; break
                if h[j] >= vwap[j]: exit_px, exit_reason = float(vwap[j]), "回歸VWAP停利"; break
            else:
                if h[j] >= sl_px: exit_px, exit_reason = sl_px, "停損"; break
                if l[j] <= vwap[j]: exit_px, exit_reason = float(vwap[j]), "回歸VWAP停利"; break
        trades.append({"date": d, "dir": direction, "entry_px": entry_px, "exit_px": exit_px, "sl_pts": sl_pts, "lots": calc_lots(sl_pts), "gross_pts": direction * (exit_px - entry_px), "reason": exit_reason})
    return trades


def run_mr2(tx, day_agg):
    reg_map = {
        r["date"]: (
            float(r["prev_vix_chg"]) if pd.notna(r["prev_vix_chg"]) else np.nan,
            float(r["prev_bias_ma20"]) if pd.notna(r["prev_bias_ma20"]) else np.nan,
            float(r["p5_pre"]) if pd.notna(r["p5_pre"]) else np.nan,
        ) for _, r in day_agg.iterrows()
    }
    df = tx[["date", "time_hm", "hhmm", "open", "max", "min", "close"]].copy()
    df["bar15"] = pd.to_datetime(df["date"] + " " + df["time_hm"]).dt.floor("15min")
    df["idx_1m"] = np.arange(len(df))
    b15 = df.groupby("bar15", sort=True).agg(
        date=("date", "first"), hhmm=("hhmm", "first"), o=("open", "first"),
        h=("max", "max"), l=("min", "min"), c=("close", "last"), end_idx=("idx_1m", "last"),
    ).reset_index()
    b15["ema20"] = b15["c"].ewm(span=20, adjust=False).mean().shift(1)
    pc = b15["c"].shift(1)
    b15["atr20"] = np.maximum(b15["h"] - b15["l"], np.maximum((b15["h"] - pc).abs(), (b15["l"] - pc).abs())).rolling(20, min_periods=10).mean().shift(1)

    o1, h1, l1, c1 = df["open"].to_numpy(), df["max"].to_numpy(), df["min"].to_numpy(), df["close"].to_numpy()
    trades, busy_until = [], -1
    for i in range(25, len(b15) - 1):
        end_i = int(b15.at[i, "end_idx"])
        if end_i <= busy_until or int(b15.at[i, "hhmm"]) in (845, 1500, 1330, 445):
            continue
        d = b15.at[i, "date"]
        if d not in reg_map:
            continue
        vix_chg, bias20, p5 = reg_map[d]
        if np.isnan(vix_chg) or np.isnan(bias20) or np.isnan(p5) or p5 < 50 or not (vix_chg < 0.0 and abs(bias20) < 1.5):
            continue
        ema, atr = float(b15.at[i, "ema20"]), float(b15.at[i, "atr20"])
        if np.isnan(ema) or np.isnan(atr) or atr <= 0:
            continue
        bo, bh, bl, bc = float(b15.at[i, "o"]), float(b15.at[i, "h"]), float(b15.at[i, "l"]), float(b15.at[i, "c"])
        rng = bh - bl
        if rng <= 0:
            continue
        direction = 0
        if bh >= ema + 2.0 * atr and bh < ema + 3.2 * atr and ((bh - max(bo, bc)) / rng) >= 0.40 and bc < bh:
            direction = -1
        elif bl <= ema - 2.0 * atr and bl > ema - 3.2 * atr and ((min(bo, bc) - bl) / rng) >= 0.40 and bc > bl:
            direction = 1
        if direction == 0 or end_i + 1 >= len(o1) - 1:
            continue

        entry_1m = end_i + 1
        entry_px = float(o1[entry_1m])
        sl_pts = float(np.clip(0.32 * p5, 65.0, 450.0))
        sl_px = entry_px - direction * sl_pts
        tp_px = min(ema, entry_px - 1.4 * sl_pts) if direction == -1 else max(ema, entry_px + 1.4 * sl_pts)
        if direction * (tp_px - entry_px) < 0.3 * sl_pts:
            tp_px = entry_px + direction * (1.2 * sl_pts)

        max_end = min(len(o1) - 1, entry_1m + 120)
        exit_px, exit_j, exit_reason = float(c1[max_end]), max_end, "2h時間出場"
        for j in range(entry_1m, max_end + 1):
            if direction == 1:
                if l1[j] <= sl_px: exit_px, exit_j, exit_reason = sl_px, j, "停損"; break
                if h1[j] >= tp_px: exit_px, exit_j, exit_reason = tp_px, j, "中軌/目標停利"; break
            else:
                if h1[j] >= sl_px: exit_px, exit_j, exit_reason = sl_px, j, "停損"; break
                if l1[j] <= tp_px: exit_px, exit_j, exit_reason = tp_px, j, "中軌/目標停利"; break
        busy_until = exit_j + 15
        trades.append({"date": d, "dir": direction, "entry_px": entry_px, "exit_px": exit_px, "sl_pts": sl_pts, "lots": calc_lots(sl_pts), "gross_pts": direction * (exit_px - entry_px), "reason": exit_reason})
    return trades


def build_night_df(d, night_ev, night_am):
    parts = ([night_ev[d]] if d in night_ev else [])
    next_cal = (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if next_cal in night_am:
        parts.append(night_am[next_cal])
    if not parts:
        return None
    ndf = pd.concat(parts, ignore_index=True)
    return ndf if len(ndf) >= 60 else None


def simulate_night_short_exit(ndf, entry_idx, next_day_open, sl_pts, be_r, tr_trig_r, tr_back_r):
    o, h, l = ndf["open"].to_numpy(), ndf["max"].to_numpy(), ndf["min"].to_numpy()
    entry_px = float(o[entry_idx])
    cur_sl, best_pnl, exit_px, reason = entry_px + sl_pts, 0.0, float(next_day_open), "隔早08:45開盤平倉"
    for j in range(entry_idx, len(ndf)):
        if h[j] >= cur_sl:
            exit_px = cur_sl
            reason = "移動停利/保本" if cur_sl <= entry_px else "初段停損"
            break
        cur_best = entry_px - float(l[j])
        if cur_best > best_pnl:
            best_pnl = cur_best
            if best_pnl >= be_r * sl_pts: cur_sl = min(cur_sl, entry_px - 10.0)
            if best_pnl >= tr_trig_r * sl_pts: cur_sl = min(cur_sl, entry_px - (best_pnl - tr_back_r * sl_pts))
    return entry_px, exit_px, reason


def run_ns1_ns2(day_agg, day_groups, night_ev, night_am):
    day_dates = day_agg["date"].tolist()
    ns1_trades, ns2_trades = [], []
    for idx in range(len(day_agg) - 1):
        row = day_agg.iloc[idx]
        d, next_d = row["date"], day_dates[idx + 1]
        if next_d not in day_groups:
            continue
        ndf = build_night_df(d, night_ev, night_am)
        if ndf is None:
            continue
        p5 = float(row["p5_post"])
        if not np.isfinite(p5) or p5 < 50:
            continue
        next_day_open = float(day_groups[next_d]["open"].iloc[0])
        inst_yi = float(row["inst_yi"])
        vix_chg = float(row["txo_vix_chg"]) if pd.notna(row["txo_vix_chg"]) else 0.0
        below_ma5 = pd.notna(row["ma5"]) and float(row["d_close"]) < float(row["ma5"])
        day_bear = float(row["d_close"]) < float(row["d_open"])

        hhmm = ndf["hhmm"].to_numpy()
        o, h, l, c, v = ndf["open"].to_numpy(), ndf["max"].to_numpy(), ndf["min"].to_numpy(), ndf["close"].to_numpy(), ndf["volume"].to_numpy()
        vwap = np.cumsum(((h + l + c) / 3.0) * np.maximum(v, 1.0)) / np.cumsum(np.maximum(v, 1.0))
        pre_us = (hhmm >= 1500) & (hhmm <= 2114)
        if not np.any(pre_us):
            continue
        night_open, pre_us_hi, pre_us_lo = float(o[pre_us][0]), float(np.max(h[pre_us])), float(np.min(l[pre_us]))

        if inst_yi <= -50.0 and (vix_chg > 0.0 or below_ma5):
            for i in range(15, len(ndf) - 1):
                t = hhmm[i]
                if not (2115 <= t <= 2345) or (t % 100) % 15 != 14: continue
                bo, bc = float(o[max(0, i - 14)]), float(c[i])
                if bc < (pre_us_lo - 0.06 * p5) and bc < vwap[i] and (bo - bc) >= 0.05 * p5:
                    sl_pts = float(np.clip(0.40 * p5, 70.0, 550.0))
                    epx, xpx, rsn = simulate_night_short_exit(ndf, i + 1, next_day_open, sl_pts, 1.20, 2.00, 1.10)
                    ns1_trades.append({"date": d, "dir": -1, "entry_px": epx, "exit_px": xpx, "sl_pts": sl_pts, "lots": calc_lots(sl_pts), "gross_pts": epx - xpx, "reason": rsn})
                    break

        if (inst_yi < -20.0 or day_bear) and (pre_us_hi >= night_open + 0.10 * p5):
            for i in range(15, len(ndf) - 1):
                t = hhmm[i]
                if not ((2130 <= t <= 2359) or (0 <= t <= 30)) or (t % 100) % 15 != 14: continue
                bo, bc = float(o[max(0, i - 14)]), float(c[i])
                if bc < (night_open - 0.08 * p5) and (bo - bc) >= 0.05 * p5:
                    sl_pts = float(np.clip(0.38 * p5, 70.0, 500.0))
                    epx, xpx, rsn = simulate_night_short_exit(ndf, i + 1, next_day_open, sl_pts, 1.15, 1.90, 1.05)
                    ns2_trades.append({"date": d, "dir": -1, "entry_px": epx, "exit_px": xpx, "sl_pts": sl_pts, "lots": calc_lots(sl_pts), "gross_pts": epx - xpx, "reason": rsn})
                    break
    return ns1_trades, ns2_trades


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

    rng = np.random.default_rng(42)
    arr, n = df["net_ntd"].to_numpy(float), len(df)
    mc_finals, mc_mdds = np.empty(2000), np.empty(2000)
    for k in range(2000):
        samp = rng.choice(arr, size=n, replace=True)
        eq = ACCOUNT_EQUITY + np.cumsum(samp)
        pk = np.maximum.accumulate(np.insert(eq, 0, ACCOUNT_EQUITY))[1:]
        mc_finals[k], mc_mdds[k] = samp.sum(), ((pk - eq) / pk).max() * 100.0
    mc_win_prob, mc_p95_mdd = float((mc_finals > 0).mean() * 100.0), float(np.percentile(mc_mdds, 95))

    gates = {
        "G1_Full": full["n"] >= 30 and full["pf"] >= 1.25 and full["sharpe"] >= 0.60 and full["net_ntd"] > 0,
        "G2_OOS": oos_s["n"] >= 10 and oos_s["pf"] >= 1.15 and oos_s["net_ntd"] > 0,
        "G3_2xCost": stress_s["pf"] >= 1.10 and stress_s["net_ntd"] > 0,
        "G4_NoTop3": trim_s["pf"] >= 1.10 and trim_s["net_ntd"] > 0,
        "G5_MC": mc_win_prob >= 90.0 and mc_p95_mdd < 15.0,
    }
    return {
        "name": name, "date_range": f"{df['date'].min()} ~ {df['date'].max()}",
        "full": full, "is": is_s, "oos": oos_s, "stress2x": stress_s, "trim3": trim_s,
        "mc_win_prob": round(mc_win_prob, 1), "mc_p95_mdd": round(mc_p95_mdd, 2),
        "gates": gates, "pass_count": sum(1 for v in gates.values() if v),
        "daily_pnl": df.groupby("date")["net_ntd"].sum(),
    }


def main():
    print("🚀 載入 5 年期貨/選擇權/權值廣度資料...")
    tx, day_agg, day_groups, night_ev, night_am, intra_map = load_data()
    ns1_t, ns2_t = run_ns1_ns2(day_agg, day_groups, night_ev, night_am)
    res = {
        "MR1": evaluate_trades("MR1 早盤期現背離回歸", run_mr1(day_agg, day_groups, intra_map)),
        "MR2": evaluate_trades("MR2 降波夾擊通道反轉", run_mr2(tx, day_agg)),
        "NS1": evaluate_trades("NS1 法人偏空破歐盤底空", ns1_t),
        "NS2": evaluate_trades("NS2 下午誘多美股翻黑空", ns2_t),
    }
    pnl_df = pd.DataFrame({k: v["daily_pnl"] for k, v in res.items()}).fillna(0.0)
    corr = pnl_df.corr().round(2) if not pnl_df.empty else pd.DataFrame()

    lines = ["🧪 <b>4 支互補新策略 5 關卡＋MC 審計報告</b>", f"樣本切分 OOS ≥ {OOS_START}｜單筆風險 0.50%｜成本 6/12點", "━━━━━━━━━━━━━━"]
    out_save = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "strategies": {}, "corr": corr.to_dict() if not corr.empty else {}}
    for k in ("MR1", "MR2", "NS1", "NS2"):
        r = res[k]
        out_save["strategies"][k] = {kk: vv for kk, vv in r.items() if kk != "daily_pnl"}
        if r["pass_count"] == 0 and r.get("n", 1) == 0:
            lines.append(f"❌ <b>{r['name']}</b>：無觸發交易")
            continue
        f, o, s2 = r["full"], r["oos"], r["stress2x"]
        g_str = "".join("✅" if v else "❌" for v in r["gates"].values())
        badge = "🏆" if r["pass_count"] == 5 else ("🟡" if r["pass_count"] >= 3 else "🔴")
        lines.append(
            f"{badge} <b>{r['name']}</b> [{r['pass_count']}/5] {g_str}\n"
            f"   全期({r['date_range']}): {f['n']}筆｜淨利 {f['net_ntd']:+,.0f}｜PF {f['pf']}｜勝率 {f['wr']}%｜Sharpe {f['sharpe']}｜MDD {f['mdd_pct']}%\n"
            f"   OOS: {o['n']}筆 淨利 {o['net_ntd']:+,.0f} (PF {o['pf']})｜2x滑價淨利 {s2['net_ntd']:+,.0f} (PF {s2['pf']})\n"
            f"   MC2000: 正報酬機率 {r['mc_win_prob']}%｜P95 MDD {r['mc_p95_mdd']}%"
        )
    if not corr.empty:
        lines.append("━━━━━━━━━━━━━━\n🔗 <b>策略日損益相關係數</b>:\n" + corr.to_string())
    report = "\n".join(lines)
    print("\n" + report)
    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(out_save, fp, ensure_ascii=False, indent=2)
    send_tg(report)


if __name__ == "__main__":
    main()
