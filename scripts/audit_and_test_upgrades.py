import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    load_history,
    save_history,
    fetch_finmind,
    get_stock_universe,
    build_stock_dataset,
    build_futures_dataset,
    apply_derived_features,
    safe_eval_condition,
    calc_risk_metrics,
    send_telegram_text,
    FINMIND_TOKEN,
    TX_1M_CACHE_PATH
)
from build_and_backtest_intraday_breadth import (
    _clean_tx_1m_frame,
    simulate_tx_1m_intraday_trade
)
from quant_upgrades import calc_parkinson_range_pts

DEALER_HEDGE_CACHE_PATH = "data/dealer_hedging_5y.parquet"
REV_5Y_PATH = "data/monthly_revenue_5y.parquet"
MC_PERMUTATIONS = 5000

MEGA_CAP_SET = {"2330", "2317", "2454", "2308", "2382", "2412", "1301", "1303", "2002"}


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    if gl > 1e-9:
        return round(gw / gl, 2)
    return 9.99 if gw > 0 else 0.0


# ==============================================================================
# 第一部分：校正重測今晚 2 支新日內策略（對齊真正隔日 T+1 09:16~13:30 1分K）並修正金庫
# ==============================================================================
def audit_and_fix_tonight_intraday_candidates(fut_df, rng):
    lines = ["<b>一、今晚2支新候補策略「拔除同日1m時光機」T+1 真實重測</b>"]
    if not os.path.exists(TX_1M_CACHE_PATH) or fut_df.empty:
        lines.append("⚠️ 缺少台指 1m 快取，略過重測。")
        return lines

    history = load_history()
    exps = history.get("experiments", [])
    targets = [
        x for x in exps
        if any(k in str(x.get("name", "")) for k in ("龍頭跨期傳導電子共振多", "權值失衡脆弱破位日內空"))
    ]
    if not targets:
        lines.append("ℹ️ 金庫中未找到該兩筆新紀錄。")
        return lines

    tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
    tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
    tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])
    tx_day_groups = {str(d): grp for d, grp in tx_day.groupby("date", sort=False)}

    df = fut_df.sort_values("date").reset_index(drop=True).copy()
    # 關鍵校正：第 T 列收盤/盤後訊號，必須對應下一個交易日 next_trade_date (T+1) 的 09:16~13:30 1分K
    df["next_trade_date"] = df["date"].shift(-1)

    vault_modified = False
    for item in targets:
        name = str(item.get("name", ""))
        expr = str(item.get("pandas_expr", "")).strip()
        derived = item.get("derived_features", [])
        is_long = (str(item.get("direction", "")) == "做多")
        dir_code = "long" if is_long else "short"

        # 預先計算全樣本無條件 T+1 09:16->13:30 1m 逐棒損益池（供基準與 5,000 次隨機置換檢定）
        pool_r = {}
        pool_pts = {}
        for _, r in df.iterrows():
            nxt_d = str(r["next_trade_date"] or "")
            tx_g = tx_day_groups.get(nxt_d)
            if tx_g is None:
                continue
            sl = float(np.clip(float(r["atr3_pts"]) * 0.60, 80.0, 500.0))
            sim = simulate_tx_1m_intraday_trade(tx_g, "09:16", dir_code, sl_pts=sl, tp_pts=None, exit_time_str="13:30", cost_pts=6.0)
            if sim:
                pool_pts[str(r["date"])] = float(sim["net_pts"])
                pool_r[str(r["date"])] = float(sim["net_pts"]) / sl

        try:
            w_df, _ = apply_derived_features(df, derived, group_col=None)
            w_df = w_df[w_df["date"].isin(pool_r.keys())].copy()
            w_df["_r"] = w_df["date"].map(pool_r)
            w_df["_pts"] = w_df["date"].map(pool_pts)
            mask = safe_eval_condition(w_df, expr)
            sub = w_df[mask].copy()
        except Exception as e:
            lines.append(f"• <b>{name}</b>：公式解析失敗 ({e})")
            continue

        n_tr = len(sub)
        if n_tr < 10:
            lines.append(f"• <b>{name}</b>：校正 T+1 後僅 {n_tr} 筆，樣本不足。")
            continue

        r_arr = sub["_r"].to_numpy(dtype=float)
        pts_arr = sub["_pts"].to_numpy(dtype=float)
        wr = round(float((pts_arr > 0).mean() * 100.0), 1)
        avg_p = round(float(pts_arr.mean()), 1)
        pf_v = _calc_pf(pts_arr)
        r_pf = _calc_pf(r_arr)

        cum_p = np.insert(np.cumsum(pts_arr), 0, 0.0)
        mdd_p = int(round(float(np.max(np.maximum.accumulate(cum_p) - cum_p)), 0))

        uncond_a = w_df["_r"].to_numpy(dtype=float)
        rand_tots = np.array([float(rng.choice(uncond_a, size=n_tr, replace=False).sum()) for _ in range(MC_PERMUTATIONS)])
        p_val = round(float((np.sum(rand_tots >= float(r_arr.sum())) + 1) / (MC_PERMUTATIONS + 1)), 4)

        real_pass = (pf_v >= 1.25) and (avg_p >= 15.0) and (p_val <= 0.05)
        verdict = "🔥 T+1真Alpha保留候補" if real_pass else "❌ 拔除時光機後未達標(已移出候補)"

        lines.append(
            f"• <b>{name}</b>（原虛胖 PF {item.get('profit_factor')} ➔ <b>真實T+1 PF {pf_v}</b>）｜{verdict}\n"
            f"  ├ 條件：<code>{expr}</code>\n"
            f"  └ 3年1m真實T+1：{n_tr}筆｜勝率 <b>{wr}%</b>｜均 <b>{avg_p:+.1f}點</b>｜R-PF <b>{r_pf}</b>｜MDD -{mdd_p}點｜MC隨機 p={p_val:.4f}"
        )

        # 同步修正金庫紀錄，避免前端候補池顯示時光機虛胖數據
        full_dates = sorted(w_df["date"].unique().tolist())
        _, _, _, sh_real, pay_real = calc_risk_metrics(sub.set_index("date")["_pts"], full_dates, hold_days=1)
        item.update({
            "trades": n_tr, "win_rate": wr, "payoff_ratio": pay_real,
            "avg_pts": avg_p, "avg_ret": avg_p, "total_pts": int(round(float(pts_arr.sum()), 0)),
            "max_dd": mdd_p, "profit_factor": pf_v, "sharpe": sh_real,
            "passed": bool(real_pass),
            "tier": "candidate" if real_pass else "rejected",
            "tier_label": f"🔍 校正T+1候補 (PF {pf_v} / p={p_val:.3f})" if real_pass else f"❌ 校正T+1淘汰 (原同日1m漏shift，真實PF {pf_v})",
            "delta_note": f"已修正同日1m對齊漏洞為真實隔日T+1(09:16-13:30)：勝率 {wr}%｜PF {pf_v}｜夏普 {sh_real}｜MC p={p_val:.4f}"
        })
        vault_modified = True

    if vault_modified:
        history["updated_at"] = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")
        save_history(history)

    return lines


# ==============================================================================
# 第二部分：台指期波段雙策略（多／空各 1）— 期現貨價差突變 ＋ 均線/吊燈波段出場
# ==============================================================================
def _precompute_tx_wave_outcomes(df, is_long, sl_mult, trail_mult, ma_col, max_hold, cost_pts):
    """
    對每一個可能訊號日 i (T日盤後確認 -> T+1 08:45 day_open 進場) 預先模擬完整單筆波段軌跡（零同日順序偷看）：
    - 首日(i+1)以 08:45 日盤進場，僅檢核首日 day_max / day_min；第 2 日起檢核全天候(夜盤+日盤) open / max / min；
    - 每日存活後才依收盤更新隔日生效之吊燈移動停利線 (best_fav - trail_mult * park5) 及均線破線出場訊號 (隔早開盤出)。
    """
    n = len(df)
    dates = df["date"].astype(str).to_numpy()
    op_full = df["open"].to_numpy(dtype=float)
    hi_full = df["max"].to_numpy(dtype=float)
    lo_full = df["min"].to_numpy(dtype=float)
    cl_full = df["close"].to_numpy(dtype=float)
    op_day = df["day_open"].to_numpy(dtype=float)
    hi_day = df["day_max"].to_numpy(dtype=float)
    lo_day = df["day_min"].to_numpy(dtype=float)
    park5 = df["park5_pts"].to_numpy(dtype=float)
    ma_arr = df[ma_col].to_numpy(dtype=float)

    outcomes = [None] * n
    for i in range(n - 2):
        entry_idx = i + 1
        entry_p = op_day[entry_idx]
        if entry_p <= 0 or not np.isfinite(park5[i]):
            continue

        init_sl = float(np.clip(park5[i] * sl_mult, 100.0, 750.0))
        cur_sl = init_sl  # 正數代表允許虧損距離；負數代表已鎖定獲利點數
        best_fav = 0.0
        exit_next_open = False
        raw_pnl = None
        exit_idx = entry_idx

        last_j = min(i + max_hold, n - 1)
        for j in range(entry_idx, last_j + 1):
            b_op = op_day[j] if j == entry_idx else op_full[j]
            b_hi = hi_day[j] if j == entry_idx else hi_full[j]
            b_lo = lo_day[j] if j == entry_idx else lo_full[j]
            b_cl = cl_full[j]

            # 1. 若前一日收盤已跌破/站回波段均線，於今日開盤立即平倉（零收盤偷看）
            if exit_next_open and j > entry_idx:
                raw_pnl = (b_op - entry_p) if is_long else (entry_p - b_op)
                exit_idx = j
                break

            # 2. 檢核隔夜開盤跳空貫穿保護線
            if j > entry_idx:
                op_pnl = (b_op - entry_p) if is_long else (entry_p - b_op)
                if op_pnl <= -cur_sl:
                    raw_pnl = op_pnl
                    exit_idx = j
                    break

            # 3. 檢核當日盤中極值觸及停損/吊燈保護線
            worst_pnl = (b_lo - entry_p) if is_long else (entry_p - b_hi)
            if worst_pnl <= -cur_sl:
                raw_pnl = -cur_sl
                exit_idx = j
                break

            # 4. 存活過當日，於收盤更新隔日保護線與均線破位狀態
            fav_pnl = (b_hi - entry_p) if is_long else (entry_p - b_lo)
            if fav_pnl > best_fav:
                best_fav = fav_pnl

            if best_fav >= init_sl * 0.85:
                cur_sl = min(cur_sl, -15.0)
            if best_fav >= init_sl * 1.20:
                locked = best_fav - float(np.clip(park5[j] * trail_mult, 90.0, 650.0))
                cur_sl = min(cur_sl, -locked)

            days_held = j - entry_idx + 1
            if days_held >= 2 and np.isfinite(ma_arr[j]):
                if (is_long and b_cl < ma_arr[j]) or ((not is_long) and b_cl > ma_arr[j]):
                    exit_next_open = True

            if j == last_j:
                raw_pnl = (b_cl - entry_p) if is_long else (entry_p - b_cl)
                exit_idx = j

        if raw_pnl is not None:
            net_6 = float(raw_pnl - cost_pts)
            net_12 = float(raw_pnl - cost_pts * 2.0)
            outcomes[i] = {
                "sig_idx": i,
                "entry_idx": entry_idx,
                "exit_idx": exit_idx,
                "date": dates[entry_idx],
                "hold_d": exit_idx - entry_idx + 1,
                "net_pts": net_6,
                "r6": net_6 / init_sl,
                "r12": net_12 / init_sl,
            }
    return outcomes


def test_tx_wave_strategies(fut_df, rng):
    lines = [
        "━━━━━━━━━━━━━━━━━━",
        "<b>二、台指期波段雙策略（5年不疊倉・期現價差突變＋均線/吊燈波段出場）</b>"
    ]
    if fut_df.empty:
        lines.append("⚠️ 台指 5 年日 K 資料為空。")
        return lines

    df = fut_df.sort_values("date").reset_index(drop=True).copy()
    hi_a, lo_a, cl_a = df["max"].to_numpy(float), df["min"].to_numpy(float), df["close"].to_numpy(float)
    p5_list = [
        calc_parkinson_range_pts(hi_a[max(0, i - 4):i + 1], lo_a[max(0, i - 4):i + 1], cl_a[max(0, i - 4):i + 1], window=5)
        if i >= 4 else np.nan
        for i in range(len(df))
    ]
    df["park5_pts"] = pd.Series(p5_list, index=df.index).fillna(df["atr3_pts"])

    # 剝離除息季靜態逆價差：計算期現貨價差相對 5 日均值之突變衝擊 (Basis Impulse)
    df["basis_ma5"] = df["basis_pct"].rolling(5, min_periods=3).mean()
    df["basis_imp5"] = df["basis_pct"] - df["basis_ma5"]
    df["above_ma60"] = (df["close"] > df["ma60"]).astype(int)
    if "cdf_basis_diff5" not in df.columns:
        df["cdf_basis_diff5"] = 0.0
    else:
        df["cdf_basis_diff5"] = df["cdf_basis_diff5"].fillna(0.0)
    if "core_bk_ratio" not in df.columns:
        df["core_bk_ratio"] = 0.5

    long_outcomes = _precompute_tx_wave_outcomes(df, is_long=True, sl_mult=1.10, trail_mult=1.40, ma_col="ma10", max_hold=20, cost_pts=6.0)
    short_outcomes = _precompute_tx_wave_outcomes(df, is_long=False, sl_mult=0.95, trail_mult=1.20, ma_col="ma5", max_hold=12, cost_pts=6.0)

    specs = [
        (
            "台指波段多1A｜期現價差突變(≥+0.12%)＋外資買＋季線上 (破MA10出)",
            "(above_ma60 == 1) & (basis_imp5 >= 0.12) & (foreign_yi > 0) & (bias_ma20 >= -2.0) & (bias_ma20 <= 3.5)",
            long_outcomes
        ),
        (
            "台指波段多1B｜台指/台積期價差走強＋外資3日買＋TXO支撐 (破MA10出)",
            "(above_ma60 == 1) & ((basis_imp5 >= 0.08) | (cdf_basis_diff5 >= 0.10)) & (foreign_3d_yi > 50) & (txo_pc_bias20 > -3.0) & (bias_ma20 <= 4.0)",
            long_outcomes
        ),
        (
            "台指波段空2A｜高檔異常逆價差突變(≤-0.15%)＋法人賣 (站回MA5出)",
            "(basis_imp5 <= -0.15) & (inst_total_yi < -60) & (bias_ma20 >= -1.5) & (bias_ma20 <= 4.0) & (next_day_gap_pct > -0.45)",
            short_outcomes
        ),
        (
            "台指波段空2B｜逆價差突變＋TXO轉空＋權值破位≥60% (站回MA5出)",
            "(basis_imp5 <= -0.10) & (txo_pc_bias20 < -3.0) & (core_bk_ratio >= 0.60) & (bias_ma20 >= -2.0) & (bias_ma20 <= 3.5) & (next_day_gap_pct > -0.45)",
            short_outcomes
        ),
    ]

    for title, expr, out_pool in specs:
        mask = safe_eval_condition(df, expr).to_numpy(dtype=bool)
        # 嚴格實盤不疊倉：前一筆波段平倉後 (i >= next_free) 才允許接下一筆波段
        trades = []
        next_free = 0
        for i in range(len(mask)):
            if mask[i] and i >= next_free and out_pool[i] is not None:
                tr = out_pool[i]
                trades.append(tr)
                next_free = tr["exit_idx"] + 1

        n_tr = len(trades)
        if n_tr < 12:
            lines.append(f"• {title}：不疊倉樣本不足 ({n_tr}筆)")
            continue

        r6_a = np.array([t["r6"] for t in trades], dtype=float)
        r12_a = np.array([t["r12"] for t in trades], dtype=float)
        pts_a = np.array([t["net_pts"] for t in trades], dtype=float)
        avg_hd = np.mean([t["hold_d"] for t in trades])

        wr = round(float((r6_a > 0).mean() * 100.0), 1)
        wins = pts_a[pts_a > 0]
        losses = np.abs(pts_a[pts_a < 0])
        payoff = round(float(wins.mean() / losses.mean()), 2) if (len(wins) > 0 and len(losses) > 0) else 0.0
        pf_base = _calc_pf(r6_a)
        pf_2x = _calc_pf(r12_a)

        k_cut = max(2, int(np.ceil(n_tr * 0.05)))
        pf_ex_top = _calc_pf(np.sort(r6_a)[:-k_cut])

        sp = max(4, int(n_tr * 0.60))
        pf_oos = _calc_pf(r6_a[sp:])

        valid_pool_r = np.array([x["r6"] for x in out_pool if x is not None], dtype=float)
        rand_sums = np.array([float(rng.choice(valid_pool_r, size=n_tr, replace=False).sum()) for _ in range(MC_PERMUTATIONS)])
        p_val = round(float((np.sum(rand_sums >= float(r6_a.sum())) + 1) / (MC_PERMUTATIONS + 1)), 4)

        is_strong = (pf_base >= 1.30) and (pf_oos >= 1.15) and (pf_ex_top >= 1.05) and (p_val <= 0.05)
        badge = "🏆 具五關潛力" if is_strong else ("🔍 待微調" if (pf_base >= 1.20 and pf_ex_top >= 1.0) else "❌ 淘汰")

        lines.append(
            f"• <b>{title}</b>｜<b>{badge}</b>\n"
            f"  ├ {n_tr}筆(均抱{avg_hd:.1f}日)｜勝率 {wr}%｜賺賠 <b>{payoff}:1</b>｜均 <b>{pts_a.mean():+.1f}點</b>｜總 <b>{r6_a.sum():+.1f}R</b>\n"
            f"  └ R-PF <b>{pf_base}</b>｜OOS-PF {pf_oos}｜去Top{k_cut}PF <b>{pf_ex_top}</b>｜2x滑價PF {pf_2x}｜MC隨機 p={p_val:.4f}"
        )
    return lines


# ==============================================================================
# 第三部分：個股波段雙策略（多／空各 1）— 權證避險流 (Dealer_Hedging) 5 年實測
# ==============================================================================
def _load_or_build_dealer_hedging_5y(codes, start_5y, today_str):
    cached = pd.DataFrame()
    if os.path.exists(DEALER_HEDGE_CACHE_PATH):
        try:
            cached = pd.read_parquet(DEALER_HEDGE_CACHE_PATH)
        except Exception:
            cached = pd.DataFrame()

    have_codes = set(cached["code"].astype(str).unique().tolist()) if not cached.empty else set()
    max_d = str(cached["date"].max()) if not cached.empty else ""
    need_full = [c for c in codes if c not in have_codes]

    new_parts = []
    if FINMIND_TOKEN:
        def _fetch_one(cid, s_date):
            df_i = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", data_id=cid, start_date=s_date, end_date=today_str)
            if df_i.empty or "name" not in df_i.columns:
                return None
            dh = df_i[df_i["name"].astype(str).str.strip().str.lower() == "dealer_hedging"].copy()
            if dh.empty:
                return None
            dh["dh_lots"] = (dh["buy"].apply(sfloat) - dh["sell"].apply(sfloat)) / 1000.0
            out = dh.groupby("date", as_index=False)["dh_lots"].sum()
            out["code"] = str(cid)
            return out[["code", "date", "dh_lots"]]

        tasks = [(c, start_5y) for c in need_full]
        if max_d and max_d < today_str:
            inc_start = (datetime.strptime(max_d, "%Y-%m-%d") - timedelta(days=3)).strftime("%Y-%m-%d")
            tasks.extend([(c, inc_start) for c in codes if c in have_codes])

        if tasks:
            print(f"📥 同步 {len(tasks)} 筆個股『自營商避險(權證對沖流)』歷史資料...")
            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(_fetch_one, c, sd) for c, sd in tasks]
                for fut in as_completed(futs):
                    res = fut.result()
                    if res is not None and not res.empty:
                        new_parts.append(res)

    if new_parts:
        add_df = pd.concat(new_parts, ignore_index=True)
        merged = pd.concat([cached, add_df], ignore_index=True) if not cached.empty else add_df
        merged = merged.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
        os.makedirs(os.path.dirname(DEALER_HEDGE_CACHE_PATH), exist_ok=True)
        merged.to_parquet(DEALER_HEDGE_CACHE_PATH, index=False, compression="snappy")
        return merged
    return cached


def _attach_zero_lookahead_revenue_yoy(sdf):
    """將本地 5 年單月營收 YoY 對齊至『次月 11 日 ~ 隔月 10 日』生效視窗，零公告偷看"""
    sdf["rev_yoy"] = np.nan
    if not os.path.exists(REV_5Y_PATH):
        return sdf
    try:
        rdf = pd.read_parquet(REV_5Y_PATH)
        c_col = next((c for c in ("stock_id", "code", "c") if c in rdf.columns), None)
        if not c_col:
            return sdf
        rdf["code"] = rdf[c_col].astype(str).str.strip()
        rdf = rdf[rdf["code"].isin(sdf["code"].unique())].copy()
        if rdf.empty:
            return sdf

        if {"revenue_year", "revenue_month"}.issubset(set(rdf.columns)):
            rdf["ry"] = pd.to_numeric(rdf["revenue_year"], errors="coerce")
            rdf["rm"] = pd.to_numeric(rdf["revenue_month"], errors="coerce")
        elif "ym" in rdf.columns:
            ym_s = rdf["ym"].astype(str).str.replace("/", "-")
            rdf["ry"] = pd.to_numeric(ym_s.str.slice(0, 4), errors="coerce")
            rdf["rm"] = pd.to_numeric(ym_s.str.slice(-2), errors="coerce")
        elif "date" in rdf.columns:
            dt = pd.to_datetime(rdf["date"], errors="coerce") - pd.DateOffset(months=1)
            rdf["ry"], rdf["rm"] = dt.dt.year, dt.dt.month
        else:
            return sdf

        rdf = rdf.dropna(subset=["ry", "rm"]).sort_values(["code", "ry", "rm"]).drop_duplicates(["code", "ry", "rm"], keep="last")
        yoy_col = next((c for c in ("yoy", "revenue_yoy", "YoY", "yoy_pct") if c in rdf.columns), None)
        if yoy_col:
            rdf["yoy_v"] = pd.to_numeric(rdf[yoy_col], errors="coerce")
        elif "revenue" in rdf.columns:
            rdf["rev_n"] = pd.to_numeric(rdf["revenue"], errors="coerce")
            prev = rdf[["code", "ry", "rm", "rev_n"]].copy()
            prev["ry"] = prev["ry"] + 1
            rdf = rdf.merge(prev.rename(columns={"rev_n": "rev_prev"}), on=["code", "ry", "rm"], how="left")
            rdf["yoy_v"] = (rdf["rev_n"] - rdf["rev_prev"]) / rdf["rev_prev"].replace(0, np.nan) * 100.0
        else:
            return sdf

        # 將個股每日交易日換算為該日已完整公告之營收所屬年月 (11日以前看前兩個月，11日起看上個月)
        dt_s = pd.to_datetime(sdf["date"])
        lag_m = np.where(dt_s.dt.day >= 11, 1, 2)
        yr_m = dt_s.dt.year * 12 + (dt_s.dt.month - 1) - lag_m
        sdf["_ry"] = (yr_m // 12).astype(int)
        sdf["_rm"] = (yr_m % 12 + 1).astype(int)

        rev_lookup = rdf[["code", "ry", "rm", "yoy_v"]].dropna().copy()
        rev_lookup["_ry"] = rev_lookup["ry"].astype(int)
        rev_lookup["_rm"] = rev_lookup["rm"].astype(int)
        sdf = sdf.merge(rev_lookup[["code", "_ry", "_rm", "yoy_v"]], on=["code", "_ry", "_rm"], how="left")
        sdf["rev_yoy"] = sdf["yoy_v"]
        sdf = sdf.drop(columns=["_ry", "_rm", "yoy_v"])
    except Exception as e:
        print(f"⚠️ 合併營收 YoY 略過：{e}")
    return sdf


def _simulate_stock_wave_portfolio(sdf, mask_col, rank_col, is_long, max_hold, cost_pct):
    """
    個股波段組合模擬（最多同時持倉 5 檔、同股不疊倉、每日新進上限 2 檔、T+1 開盤進、破 MA10 隔早開盤出 + ATR 吊燈停損）
    """
    code_groups = {}
    for code, g in sdf.groupby("code", sort=False):
        g_s = g.sort_values("date").reset_index(drop=True)
        code_groups[code] = {
            "date_to_idx": {d: idx for idx, d in enumerate(g_s["date"].astype(str))},
            "dates": g_s["date"].astype(str).to_numpy(),
            "op": g_s["open"].to_numpy(float),
            "hi": g_s["max"].to_numpy(float),
            "lo": g_s["min"].to_numpy(float),
            "cl": g_s["close"].to_numpy(float),
            "ma10": g_s["ma10"].to_numpy(float),
            "atr10": g_s["atr10_pct"].to_numpy(float),
        }

    cand_df = sdf[sdf[mask_col]].sort_values(["date", rank_col], ascending=[True, (not is_long)])
    by_sig_date = {d: grp for d, grp in cand_df.groupby("date", sort=False)}
    all_dates = sorted(sdf["date"].astype(str).unique().tolist())

    active_until = {}  # code -> exit_date_str
    trades = []

    for d_sig in all_dates:
        # 釋放已到期平倉之持倉槽位
        active_until = {c: ex_d for c, ex_d in active_until.items() if ex_d > d_sig}
        if len(active_until) >= 5 or d_sig not in by_sig_date:
            continue

        added_today = 0
        for _, row in by_sig_date[d_sig].iterrows():
            if len(active_until) >= 5 or added_today >= 2:
                break
            c = str(row["code"])
            if c in active_until or c not in code_groups:
                continue

            cg = code_groups[c]
            i = cg["date_to_idx"].get(d_sig)
            if i is None or i >= len(cg["op"]) - 2:
                continue

            en_idx = i + 1
            en_p = cg["op"][en_idx]
            if en_p <= 0:
                continue

            atr_ref = float(cg["atr10"][i]) if np.isfinite(cg["atr10"][i]) else 3.5
            init_sl_pct = float(np.clip(atr_ref * (1.8 if is_long else 1.6), 4.5, 7.5))
            cur_sl = -init_sl_pct  # 負值代表停損%，正值代表已鎖利%
            best_fav = 0.0
            exit_next_op = False
            raw_ret = None
            ex_idx = en_idx

            last_j = min(i + max_hold, len(cg["op"]) - 1)
            for j in range(en_idx, last_j + 1):
                b_op, b_hi, b_lo, b_cl = cg["op"][j], cg["hi"][j], cg["lo"][j], cg["cl"][j]

                if exit_next_op and j > en_idx:
                    raw_ret = ((b_op - en_p) / en_p * 100.0) if is_long else ((en_p - b_op) / en_p * 100.0)
                    ex_idx = j
                    break

                if j > en_idx:
                    op_r = ((b_op - en_p) / en_p * 100.0) if is_long else ((en_p - b_op) / en_p * 100.0)
                    if op_r <= cur_sl:
                        raw_ret = op_r
                        ex_idx = j
                        break

                worst_r = ((b_lo - en_p) / en_p * 100.0) if is_long else ((en_p - b_hi) / en_p * 100.0)
                if worst_r <= cur_sl:
                    raw_ret = cur_sl
                    ex_idx = j
                    break

                fav_r = ((b_hi - en_p) / en_p * 100.0) if is_long else ((en_p - b_lo) / en_p * 100.0)
                if fav_r > best_fav:
                    best_fav = fav_r

                if best_fav >= (7.0 if is_long else 5.5):
                    cur_sl = max(cur_sl, 0.5)
                if best_fav >= (11.0 if is_long else 8.5):
                    cur_sl = max(cur_sl, best_fav - init_sl_pct)

                if (j - en_idx + 1) >= 2 and np.isfinite(cg["ma10"][j]):
                    if (is_long and b_cl < cg["ma10"][j]) or ((not is_long) and b_cl > cg["ma10"][j]):
                        exit_next_op = True

                if j == last_j:
                    raw_ret = ((b_cl - en_p) / en_p * 100.0) if is_long else ((en_p - b_cl) / en_p * 100.0)
                    ex_idx = j

            if raw_ret is not None:
                ex_date = str(cg["dates"][ex_idx])
                active_until[c] = ex_date
                added_today += 1
                trades.append({
                    "code": c,
                    "entry_date": str(cg["dates"][en_idx]),
                    "exit_date": ex_date,
                    "hold_d": ex_idx - en_idx + 1,
                    "net_ret": float(raw_ret - cost_pct),
                    "stress_ret": float(raw_ret - cost_pct * 2.0),
                })

    return pd.DataFrame(trades), all_dates


def test_stock_warrant_wave_strategies(start_5y, today_str):
    lines = [
        "━━━━━━━━━━━━━━━━━━",
        "<b>三、個股波段雙策略（5年自營商避險＝權證大戶對沖流＋破MA10波段出場）</b>"
    ]
    universe = get_stock_universe()
    sdf = build_stock_dataset(universe, start_5y, today_str)
    if sdf.empty:
        lines.append("⚠️ 無法建立個股 5 年日 K 資料。")
        return lines

    dh_df = _load_or_build_dealer_hedging_5y(sorted(sdf["code"].unique().tolist()), start_5y, today_str)
    if dh_df.empty:
        lines.append("⚠️ 無法取得自營商避險(權證流)歷史資料。")
        return lines

    sdf = sdf.merge(dh_df, on=["code", "date"], how="left")
    sdf["dh_lots"] = sdf["dh_lots"].fillna(0.0)
    sdf = _attach_zero_lookahead_revenue_yoy(sdf)
    sdf = sdf.sort_values(["code", "date"]).reset_index(drop=True)

    # 排除超大型權值股（權證大戶鎖單與資訊領先效應主要集中於中大型/中小型電子與題材股）
    sdf["is_mega"] = sdf["code"].isin(MEGA_CAP_SET).astype(int)
    sdf["dh_prev1"] = sdf.groupby("code")["dh_lots"].shift(1).fillna(0.0)
    sdf["dh_2d_pos"] = ((sdf["dh_lots"] > 0) & (sdf["dh_prev1"] > 0)).astype(int)
    sdf["dh_2d_neg"] = ((sdf["dh_lots"] < 0) & (sdf["dh_prev1"] < 0)).astype(int)
    sdf["dh_3d_lots"] = sdf.groupby("code")["dh_lots"].transform(lambda s: s.rolling(3, min_periods=2).sum())
    sdf["dh_3d_pct_vol"] = sdf["dh_3d_lots"] / sdf["vol_ma20"].replace(0, np.nan) * 100.0
    sdf["dh_z60"] = sdf.groupby("code")["dh_lots"].transform(
        lambda s: (s - s.rolling(60, min_periods=20).mean()) / s.rolling(60, min_periods=20).std().replace(0, np.nan)
    ).fillna(0.0)
    has_rev = int(sdf["rev_yoy"].notna().sum()) > 500

    specs = [
        (
            "個股波段多3A｜權證避險連2日買(3日占均量≥3.5%)＋大盤季線上 (破MA10出)",
            "(is_mega == 0) & (taiex_above_ma60 == 1) & (dh_2d_pos == 1) & (dh_3d_pct_vol >= 3.5) & (bias_ma20 >= -1.0) & (bias_ma20 <= 8.5) & (next_gap_pct <= 3.5)",
            "dh_3d_pct_vol", True, 18, 0.25
        ),
        (
            "個股波段多3B｜權證異常爆買(Z≥1.8)＋投信不賣" + ("＋營收YoY≥10%" if has_rev else "＋外資同買") + " (破MA10出)",
            (
                "(is_mega == 0) & (taiex_above_ma60 == 1) & (dh_z60 >= 1.8) & (dh_3d_pct_vol >= 3.0) & (trust_3d_lots >= 0) & (rev_yoy >= 10.0) & (bias_ma20 >= 0.0) & (bias_ma20 <= 9.0) & (next_gap_pct <= 3.5)"
                if has_rev else
                "(is_mega == 0) & (taiex_above_ma60 == 1) & (dh_z60 >= 1.8) & (dh_3d_pct_vol >= 3.0) & (trust_3d_lots >= 0) & (foreign_lots > 0) & (bias_ma20 >= 0.0) & (bias_ma20 <= 9.0) & (next_gap_pct <= 3.5)"
            ),
            "dh_z60", True, 18, 0.25
        ),
        (
            "個股波段空4A｜權證避險連2日倒貨(≤-3.5%)＋外資投信棄守 (站回MA10出)",
            "(is_mega == 0) & (dh_2d_neg == 1) & (dh_3d_pct_vol <= -3.5) & (foreign_3d_lots < 0) & (trust_3d_lots <= 0) & (bias_ma5 < 0.0) & (bias_ma20 >= -5.0) & (bias_ma20 <= 8.0) & (next_gap_pct > -2.5)",
            "dh_3d_pct_vol", False, 12, 0.30
        ),
        (
            "個股波段空4B｜權證避險大賣＋大盤非強多" + ("＋營收失速(YoY<5%)" if has_rev else "＋月線下破位") + " (站回MA10出)",
            (
                "(is_mega == 0) & (dh_3d_pct_vol <= -3.0) & (foreign_3d_lots < 0) & (rev_yoy < 5.0) & (taiex_bias20 <= 1.5) & (bias_ma5 < 0.0) & (bias_ma20 >= -6.0) & (next_gap_pct > -2.5)"
                if has_rev else
                "(is_mega == 0) & (dh_3d_pct_vol <= -3.0) & (foreign_3d_lots < 0) & (taiex_bias20 <= 1.5) & (bias_ma20 < 0.0) & (bias_ma20 >= -6.0) & (next_gap_pct > -2.5)"
            ),
            "dh_3d_pct_vol", False, 12, 0.30
        ),
    ]

    for title, expr, r_col, is_l, max_h, cost_p in specs:
        sdf["_m"] = sdf.eval(expr, engine="python").fillna(False).astype(bool)
        tdf, all_d = _simulate_stock_wave_portfolio(sdf, "_m", r_col, is_long=is_l, max_hold=max_h, cost_pct=cost_p)
        n_tr = len(tdf)
        if n_tr < 15:
            lines.append(f"• {title}：不疊倉樣本不足 ({n_tr}筆)")
            continue

        ret_a = tdf["net_ret"].to_numpy(float)
        str_a = tdf["stress_ret"].to_numpy(float)
        wr = round(float((ret_a > 0).mean() * 100.0), 1)
        wins, losses = ret_a[ret_a > 0], np.abs(ret_a[ret_a < 0])
        pay = round(float(wins.mean() / losses.mean()), 2) if (len(wins) > 0 and len(losses) > 0) else 0.0
        pf_b = _calc_pf(ret_a)
        pf_2x = _calc_pf(str_a)
        k_cut = max(2, int(np.ceil(n_tr * 0.05)))
        pf_ex = _calc_pf(np.sort(ret_a)[:-k_cut])
        pf_oos = _calc_pf(ret_a[int(n_tr * 0.60):])

        # 單檔佔組合 20% 倉位計算組合淨值曲線與真實 MDD
        tdf["eq_impact"] = tdf["net_ret"] * 0.20
        daily_eq = tdf.groupby("exit_date")["eq_impact"].sum().reindex(all_d, fill_value=0.0)
        cum_eq = np.insert(np.cumsum(daily_eq.to_numpy(float)), 0, 0.0)
        eq_mdd = round(float(np.max(np.maximum.accumulate(cum_eq) - cum_eq)), 1)

        ok = (pf_b >= 1.25) and (pf_oos >= 1.15) and (pf_ex >= 1.05) and (ret_a.mean() >= 0.40)
        badge = "🏆 具五關潛力" if ok else ("🔍 待微調" if (pf_b >= 1.15 and pf_ex >= 1.0) else "❌ 淘汰")

        lines.append(
            f"• <b>{title}</b>｜<b>{badge}</b>\n"
            f"  ├ {n_tr}筆(均抱{tdf['hold_d'].mean():.1f}日)｜勝率 {wr}%｜賺賠 <b>{pay}:1</b>｜單筆均 <b>{ret_a.mean():+.2f}%</b>｜組合淨值 <b>{daily_eq.sum():+.1f}%</b> (MDD -{eq_mdd}%)\n"
            f"  └ PF <b>{pf_b}</b>｜OOS-PF {pf_oos}｜去Top{k_cut}PF <b>{pf_ex}</b>｜2x成本PF {pf_2x}"
        )

    return lines


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261222)

    fut_df, _ = build_futures_dataset(start_5y, today_str)

    s1 = audit_and_fix_tonight_intraday_candidates(fut_df, rng)
    s2 = test_tx_wave_strategies(fut_df, rng)
    s3 = test_stock_warrant_wave_strategies(start_5y, today_str)

    msg = "\n".join([
        f"🌊 <b>【新候補T+1校正 ＋ 四大波段策略(期現價差/權證避險流) 5年實測】</b>（{today_str}）",
        "━━━━━━━━━━━━━━━━━━",
        *s1,
        *s2,
        *s3
    ])
    print(msg)
    send_telegram_text(msg, label="四大波段與權證避險流5年實測報告")


if __name__ == "__main__":
    main()
