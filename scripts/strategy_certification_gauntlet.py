import os
import sys
import json
from bisect import bisect_left, bisect_right
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    get_stock_universe,
    calc_risk_metrics,
    send_telegram_text
)

ACCOUNT_EQUITY = 1_000_000      # 帳戶淨值 100 萬台幣
RISK_PER_TRADE_PCT = 0.015      # 基準單筆風險 1.5% = 15,000 元
TMF_POINT_VALUE = 10            # 微台指每點 10 元
STOCK_ALLOC_NTD = 200_000       # 個股每檔配置 20 萬（最多 5 檔 = 100 萬）
N_SIMULATIONS = 5000            # 蒙地卡羅平行宇宙模擬次數
CERT_REPORT_PATH = "public/strategy_certification_report.json"
PARQUET_1M_PATH = "data/tx_1m_5y.parquet"
TXO_CACHE_PATH = "data/txo_features_5y.parquet"

# 台灣歷史黑天鵝極端崩盤與高波動事件區間
CRISIS_WINDOWS = [
    ("2022升息空頭年", "2022-01-01", "2022-10-31"),
    ("2024/08千點熔斷股災", "2024-07-15", "2024-08-15"),
    ("2025/04關稅風暴急殺", "2025-03-25", "2025-04-30")
]


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


def load_5y_tx_full_session(start_str, end_str):
    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    for col in ["open", "max", "min", "close", "volume"]:
        if col in tx_raw.columns:
            tx_raw[col] = tx_raw[col].apply(sfloat)
    tx_raw = tx_raw[tx_raw["close"] > 0].copy()

    if "trading_session" in tx_raw.columns:
        day_df = tx_raw[tx_raw["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = tx_raw[tx_raw["trading_session"] == "after_market"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
    else:
        day_df = tx_raw.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = pd.DataFrame()

    day_df = day_df.sort_values("date").reset_index(drop=True)
    night_map = night_df.set_index("date")[["open", "max", "min", "close"]].to_dict("index") if not night_df.empty else {}

    full_rows = []
    dates_list = day_df["date"].tolist()
    for idx, row in day_df.iterrows():
        d_str = str(row["date"])
        prev_d_str = str(dates_list[idx - 1]) if idx > 0 else ""
        n_bar = night_map.get(prev_d_str)
        sess_open = n_bar["open"] if n_bar and n_bar["open"] > 0 else row["open"]
        sess_high = max(row["max"], n_bar["max"]) if n_bar and n_bar["max"] > 0 else row["max"]
        sess_low = min(row["min"], n_bar["min"]) if n_bar and n_bar["min"] > 0 else row["min"]
        full_rows.append({
            "date": d_str,
            "open": sess_open,
            "max": sess_high,
            "min": sess_low,
            "close": row["close"],
            "day_open": row["open"],
            "day_max": row["max"],
            "day_min": row["min"],
            "night_open": n_bar["open"] if n_bar else row["open"],
            "night_max": n_bar["max"] if n_bar else row["max"],
            "night_min": n_bar["min"] if n_bar else row["min"]
        })

    tx = pd.DataFrame(full_rows)
    prev_c = tx["close"].shift(1)
    tr = pd.concat([
        tx["max"] - tx["min"],
        (tx["max"] - prev_c).abs(),
        (tx["min"] - prev_c).abs()
    ], axis=1).max(axis=1)
    tx["atr_3"] = tr.rolling(3).mean().fillna(250.0)
    tx["atr_20"] = tr.rolling(20).mean().fillna(220.0)
    tx["vol_panic"] = tx["atr_3"] / tx["atr_20"].replace(0, np.nan)
    tx["ret_3d"] = (tx["close"] - tx["close"].shift(3)) / tx["close"].shift(3) * 100.0
    tx["no_new_low"] = tx["day_min"] > tx["day_min"].shift(1)
    tx["vix_right_side_buy"] = (tx["vol_panic"].shift(1) >= 1.50) & (tx["ret_3d"].shift(1) <= -2.5) & tx["no_new_low"]

    taiex = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=start_str, end_date=end_str)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        taiex = taiex.sort_values("date").drop_duplicates("date")
        tx = tx.merge(taiex[["date", "idx_c"]], on="date", how="left")
        tx["basis_pct"] = (tx["close"] - tx["idx_c"]) / tx["idx_c"] * 100.0
    else:
        tx["basis_pct"] = 0.0

    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_str, end_date=end_str)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        tot_s = inst.groupby("date")["diff_yi"].sum().rename("inst_total_yi")
        f_s = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        tx = tx.merge(tot_s, on="date", how="left").merge(f_s, on="date", how="left")
    else:
        tx["inst_total_yi"] = 0.0
        tx["foreign_yi"] = 0.0

    tx["inst_total_yi"] = tx["inst_total_yi"].fillna(0.0)
    tx["foreign_yi"] = tx["foreign_yi"].fillna(0.0)
    tx["foreign_3d_yi"] = tx["foreign_yi"].rolling(3).sum()
    tx["ma5"] = tx["close"].rolling(5).mean()
    tx["ma20"] = tx["close"].rolling(20).mean()
    tx["bias_ma5"] = (tx["close"] - tx["ma5"]) / tx["ma5"] * 100.0
    tx["bias_ma20"] = (tx["close"] - tx["ma20"]) / tx["ma20"] * 100.0
    tx["regime_bull"] = (tx["bias_ma20"] > 0) & (tx["foreign_3d_yi"] > -150.0)

    if os.path.exists(TXO_CACHE_PATH):
        try:
            txo_df = pd.read_parquet(TXO_CACHE_PATH)
            txo_cols = [
                c for c in [
                    "date", "txo_vix", "txo_vix_chg",
                    "txo_pc_ratio", "txo_pc_bias20",
                    "txo_max_call_oi_strike", "txo_max_put_oi_strike"
                ]
                if c in txo_df.columns
            ]
            tx = tx.merge(txo_df[txo_cols], on="date", how="left")
            if "txo_max_call_oi_strike" in tx.columns:
                tx["dist_call_oi_pct"] = ((tx["txo_max_call_oi_strike"] - tx["close"]) / tx["close"] * 100.0).round(2)
            if "txo_max_put_oi_strike" in tx.columns:
                tx["dist_put_oi_pct"] = ((tx["close"] - tx["txo_max_put_oi_strike"]) / tx["close"] * 100.0).round(2)
            print(f"🎯 五關認證已載入 TXO 選擇權特徵：{len(txo_df)} 個交易日")
        except Exception as e:
            print(f"⚠️ 讀取 TXO 選擇權特徵失敗：{e}")

    return tx


def load_tx_15m_locked_contract_data(tx_dates):
    """載入 data/tx_1m_5y.parquet，保留所有 contract_date 並聚合成 15 分 K。"""
    if not os.path.exists(PARQUET_1M_PATH):
        print(f"⚠️ 找不到 {PARQUET_1M_PATH}，台指期將暫用兩段式 OHLC 模擬。")
        return {}, {}

    df = pd.read_parquet(PARQUET_1M_PATH)
    if df.empty:
        return {}, {}

    col_map = {}
    if "max" in df.columns and "high" not in df.columns:
        col_map["max"] = "high"
    if "min" in df.columns and "low" not in df.columns:
        col_map["min"] = "low"
    if col_map:
        df = df.rename(columns=col_map)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].apply(sfloat) if col in df.columns else 0.0

    if "contract_date" not in df.columns:
        df["contract_date"] = "ALL"
    else:
        df["contract_date"] = df["contract_date"].astype(str).str.strip()

    df = df[df["close"] > 0].copy()
    if "minute" in df.columns:
        dt_series = pd.to_datetime(
            df["date"].astype(str).str.slice(0, 10) + " " + df["minute"].astype(str).str.strip(),
            errors="coerce"
        )
    else:
        dt_series = pd.to_datetime(df["date"], errors="coerce")

    df["dt"] = dt_series
    df = df.dropna(subset=["dt"]).copy()
    df["trade_date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["dt"].dt.hour * 100 + df["dt"].dt.minute

    reg_cnt = int(((df["hhmm"] >= 845) & (df["hhmm"] <= 1345)).sum())
    utc_cnt = int(((df["hhmm"] >= 45) & (df["hhmm"] <= 545)).sum())
    if reg_cnt == 0 and utc_cnt > 0:
        df["dt"] = df["dt"] + pd.Timedelta(hours=8)
        df["trade_date"] = df["dt"].dt.strftime("%Y-%m-%d")
        df["hhmm"] = df["dt"].dt.hour * 100 + df["dt"].dt.minute

    df = df.sort_values(["contract_date", "dt"]).drop_duplicates(["contract_date", "dt"], keep="last").reset_index(drop=True)

    sorted_dates = sorted(str(d) for d in tx_dates)
    n_dates = len(sorted_dates)

    def _map_sess(td, hhmm):
        if hhmm >= 1500:
            idx = bisect_right(sorted_dates, td)
            return sorted_dates[idx] if idx < n_dates else None
        elif hhmm <= 500:
            idx = bisect_left(sorted_dates, td)
            return sorted_dates[idx] if idx < n_dates else None
        else:
            return td

    df["sess_date"] = [_map_sess(td, hm) for td, hm in zip(df["trade_date"], df["hhmm"])]
    df = df.dropna(subset=["sess_date"]).copy()

    vol_by_sc = df.groupby(["sess_date", "contract_date"])["volume"].sum().reset_index()
    main_df = (
        vol_by_sc.sort_values(["sess_date", "volume"], ascending=[True, False])
        .drop_duplicates("sess_date")
    )
    main_contract_map = dict(zip(main_df["sess_date"], main_df["contract_date"]))

    df["dt_15m"] = df["dt"].dt.floor("15min")
    df_15m = (
        df.groupby(["sess_date", "contract_date", "dt_15m"], sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last")
        )
        .reset_index()
    )

    bars_15m_map = {}
    for (sd, cd), grp in df_15m.groupby(["sess_date", "contract_date"], sort=False):
        bars_15m_map[(sd, cd)] = (
            grp["open"].to_numpy(dtype=float),
            grp["high"].to_numpy(dtype=float),
            grp["low"].to_numpy(dtype=float),
            grp["close"].to_numpy(dtype=float),
        )

    print(
        f"✅ 已載入【鎖同合約 15 分 K】映射：{len(main_contract_map)} 個交易日｜"
        f"{len(bars_15m_map)} 組(日期,合約)（區間 {df['trade_date'].min()} ~ {df['trade_date'].max()}）"
    )
    return main_contract_map, bars_15m_map


def _simulate_locked_futures_trade(
    tx, i, direction, hold_d, init_sl, be_t, tr_t, tr_b, atr3,
    main_contract_map, bars_15m_map, cost_pts=6.0, cat_sl_pts=None
):
    """單筆期貨模擬：鎖同合約 + 15分K收盤停損/移動停利 + 可選盤中災難硬停損（cat_sl_pts）"""
    first_d_str = str(tx.iloc[i + 1]["date"])
    locked_c = main_contract_map.get(first_d_str) if main_contract_map else None
    first_bars = bars_15m_map.get((first_d_str, locked_c)) if (bars_15m_map and locked_c) else None

    if first_bars is not None and len(first_bars[0]) > 0:
        entry_p = float(first_bars[0][0])
        cur_sl = init_sl
        best_p = 0.0
        exit_raw = None
        last_close = entry_p
        mode = "15m"

        for step in range(1, hold_d + 1):
            d_str = str(tx.iloc[i + step]["date"])
            bars = bars_15m_map.get((d_str, locked_c))
            if bars is None or len(bars[3]) == 0:
                mode = "expired"
                break

            o_arr, h_arr, l_arr, c_arr = bars
            last_close = float(c_arr[-1])
            for k in range(len(c_arr)):
                s_o = float(o_arr[k])
                s_hi = float(h_arr[k])
                s_lo = float(l_arr[k])
                s_cl = float(c_arr[k])

                # 雙軌風控：盤中極端災難硬停損（防閃崩黑天鵝）
                if cat_sl_pts is not None:
                    open_pnl = (s_o - entry_p) * direction
                    if open_pnl <= -cat_sl_pts:
                        exit_raw = open_pnl
                        break
                    worst_pnl = (s_lo - entry_p) if direction == 1 else (entry_p - s_hi)
                    if worst_pnl <= -cat_sl_pts:
                        exit_raw = -cat_sl_pts
                        break

                # 平常風控：15 分 K 收盤價確認停損 / 保本 / 移動停利
                cl_pnl = (s_cl - entry_p) * direction
                if cl_pnl <= -cur_sl:
                    exit_raw = cl_pnl
                    break
                if cl_pnl > best_p:
                    best_p = cl_pnl
                if be_t is not None and best_p >= be_t:
                    cur_sl = min(cur_sl, -20.0)
                if tr_t is not None and tr_b is not None and best_p >= tr_t:
                    eff_back = tr_b
                    if direction == -1 and best_p >= atr3 * 1.5:
                        eff_back = min(eff_back, atr3 * 0.35)
                    cur_sl = min(cur_sl, -(best_p - eff_back))
            if exit_raw is not None:
                break

        if exit_raw is None:
            exit_raw = (last_close - entry_p) * direction
    else:
        mode = "ohlc"
        entry_p = float(tx.iloc[i + 1]["open"])
        cur_sl = init_sl
        best_p = 0.0
        exit_raw = None
        for step in range(1, hold_d + 1):
            day_r = tx.iloc[i + step]
            for s_o, s_hi, s_lo in [
                (day_r["night_open"], day_r["night_max"], day_r["night_min"]),
                (day_r["day_open"], day_r["day_max"], day_r["day_min"])
            ]:
                open_pnl = (s_o - entry_p) * direction
                if open_pnl <= -cur_sl:
                    exit_raw = open_pnl
                    break
                worst_pnl = (s_lo - entry_p) if direction == 1 else (entry_p - s_hi)
                best_pnl = (s_hi - entry_p) if direction == 1 else (entry_p - s_lo)
                if worst_pnl <= -cur_sl:
                    exit_raw = -cur_sl
                    break
                best_p = max(best_p, best_pnl)
                if be_t is not None and best_p >= be_t:
                    cur_sl = min(cur_sl, -20.0)
                if tr_t is not None and tr_b is not None and best_p >= tr_t:
                    eff_back = tr_b
                    if direction == -1 and best_p >= atr3 * 1.5:
                        eff_back = min(eff_back, atr3 * 0.35)
                    cur_sl = min(cur_sl, -(best_p - eff_back))
            if exit_raw is not None:
                break
        if exit_raw is None:
            exit_raw = (float(tx.iloc[i + hold_d]["close"]) - entry_p) * direction

    net_pts = exit_raw - cost_pts
    risk_budget_ntd = ACCOUNT_EQUITY * RISK_PER_TRADE_PCT
    lots = max(1, int(risk_budget_ntd // (init_sl * TMF_POINT_VALUE)))
    pnl_ntd = net_pts * TMF_POINT_VALUE * lots
    return {
        "date": first_d_str,
        "contract": locked_c or "OHLC",
        "pnl_ntd": pnl_ntd,
        "pts": round(net_pts, 1),
        "mode": mode
    }


def extract_futures_trades(
    tx, main_contract_map=None, bars_15m_map=None,
    param_mult=1.0, cost_pts=6.0, cat_sl_pts=None,
    s7_cfg=None, s7_txo_filter=None, s8_txo_filter=None
):
    """提取台指期交易（已排除淘汰的 S6，僅保留 S7/S8/S9，支援 TXO 選擇權濾網）。"""
    trades = {"S7": [], "S8": [], "S9": []}
    used_15m_cnt, fallback_ohlc_cnt, expired_early_cnt = 0, 0, 0

    s7_inst = s7_cfg["inst_th"] if s7_cfg else -100.0
    s7_basis = s7_cfg["basis_th"] if s7_cfg else 0.15
    s7_sl_mult = s7_cfg["sl_mult"] if s7_cfg else 0.6
    s7_sl_cap = s7_cfg["sl_cap"] if s7_cfg else 500.0
    s7_hold = s7_cfg["hold_d"] if s7_cfg else 1
    s7_be_mult = s7_cfg.get("be_mult", 0.45) if s7_cfg else 0.45
    s7_tr_mult = s7_cfg.get("tr_mult", 0.90) if s7_cfg else 0.90
    s7_back_mult = s7_cfg.get("back_mult", 0.45) if s7_cfg else 0.45
    s7_cat_sl = s7_cfg.get("cat_sl_pts", cat_sl_pts) if s7_cfg else cat_sl_pts

    for i in range(25, len(tx) - 4):
        r = tx.iloc[i]
        atr3 = float(r["atr_3"])
        dt_next = datetime.strptime(str(tx.iloc[i + 1]["date"]), "%Y-%m-%d")
        triggered = []

        # S7: 法人賣超＋正價差空（可選 TXO 選擇權濾網）
        inst_th = s7_inst / param_mult if param_mult > 0 else s7_inst
        basis_th = s7_basis * param_mult
        if r["inst_total_yi"] < inst_th and r["basis_pct"] > basis_th:
            s7_ok = True
            if s7_txo_filter == "near_call_oi":
                s7_ok = pd.notna(r.get("dist_call_oi_pct")) and float(r["dist_call_oi_pct"]) <= 1.5
            elif s7_txo_filter == "pc_bias_neg":
                s7_ok = pd.notna(r.get("txo_pc_bias20")) and float(r["txo_pc_bias20"]) < 0
            elif s7_txo_filter == "vix_up":
                s7_ok = pd.notna(r.get("txo_vix_chg")) and float(r["txo_vix_chg"]) > 0
            if s7_ok:
                sl = float(np.clip(min(atr3 * s7_sl_mult * param_mult, s7_sl_cap), 80.0, s7_sl_cap))
                be_t = atr3 * s7_be_mult * param_mult if s7_be_mult is not None else None
                tr_t = atr3 * s7_tr_mult * param_mult if s7_tr_mult is not None else None
                tr_b = atr3 * s7_back_mult * param_mult if s7_back_mult is not None else None
                triggered.append(("S7", -1, s7_hold, sl, be_t, tr_t, tr_b, s7_cat_sl))

        # S8: 月結算日偏多順勢（可選 TXO 選擇權濾網）
        if is_third_wednesday(dt_next) and r["bias_ma20"] > 0 and r["foreign_yi"] > 0:
            s8_ok = True
            if s8_txo_filter == "pc_high":
                s8_ok = pd.notna(r.get("txo_pc_ratio")) and float(r["txo_pc_ratio"]) >= 100.0
            elif s8_txo_filter == "vix_down":
                s8_ok = pd.notna(r.get("txo_vix_chg")) and float(r["txo_vix_chg"]) < 0
            if s8_ok:
                sl = float(np.clip(min(atr3 * 0.6 * param_mult, 500.0), 80.0, 500.0))
                triggered.append(("S8", 1, 1, sl, None, atr3 * 0.90 * param_mult, atr3 * 0.45 * param_mult, cat_sl_pts))

        # S9: VIX 恐慌次日不再破前低抄底多
        if bool(r["vix_right_side_buy"]):
            sl = float(np.clip(min(atr3 * 0.8 * param_mult, 600.0), 80.0, 600.0))
            triggered.append(("S9", 1, 3, sl, None, atr3 * 1.40 * param_mult, atr3 * 0.70 * param_mult, cat_sl_pts))

        for sid, direction, hold_d, init_sl, be_t, tr_t, tr_b, eff_cat in triggered:
            res = _simulate_locked_futures_trade(
                tx, i, direction, hold_d, init_sl, be_t, tr_t, tr_b, atr3,
                main_contract_map, bars_15m_map, cost_pts=cost_pts, cat_sl_pts=eff_cat
            )
            if res["mode"] == "15m":
                used_15m_cnt += 1
            elif res["mode"] == "expired":
                expired_early_cnt += 1
            else:
                fallback_ohlc_cnt += 1
            trades[sid].append({
                "date": res["date"],
                "contract": res["contract"],
                "pnl_ntd": res["pnl_ntd"],
                "pts": res["pts"]
            })

    if (
        param_mult == 1.0 and cost_pts == 6.0 and s7_cfg is None
        and cat_sl_pts is None and s7_txo_filter is None and s8_txo_filter is None
    ):
        print(
            f"🔎 [診斷] 鎖同合約15分K收盤撮合(不含S6)：15分K {used_15m_cnt} 筆｜"
            f"合約到期提前平倉 {expired_early_cnt} 筆｜OHLC備援 {fallback_ohlc_cnt} 筆"
        )
    return trades


def preload_stock_data(universe, tx_regime_map, start_str, end_str):
    """預載近 5 年代表性流動性核心股池（前 45 檔）並預先計算技術籌碼特徵"""
    stock_dfs = []
    for code in universe[:45]:
        p_df = fetch_finmind("TaiwanStockPrice", data_id=code, start_date=start_str, end_date=end_str)
        if p_df.empty or len(p_df) < 80:
            continue
        inst_df = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", data_id=code, start_date=start_str, end_date=end_str)
        if not inst_df.empty:
            inst_df["net_lots"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1000.0
            f_d = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["net_lots"].sum()
            t_d = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["net_lots"].sum()
            p_df["foreign_lots"] = p_df["date"].map(f_d).fillna(0.0)
            p_df["trust_lots"] = p_df["date"].map(t_d).fillna(0.0)
        else:
            p_df["foreign_lots"] = 0.0
            p_df["trust_lots"] = 0.0

        p_df = p_df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        for col in ["open", "max", "min", "close", "Trading_Volume"]:
            p_df[col] = p_df[col].apply(sfloat)
        p_df = p_df[p_df["close"] > 0].copy()
        if len(p_df) < 80:
            continue

        p_df["vol_lots"] = p_df["Trading_Volume"] / 1000.0
        p_df["prev_close"] = p_df["close"].shift(1)
        p_df["ret_1d"] = (p_df["close"] - p_df["prev_close"]) / p_df["prev_close"] * 100.0
        p_df["range_pct"] = (p_df["max"] - p_df["min"]) / p_df["prev_close"] * 100.0
        p_df["upper_shadow_pct"] = (p_df["max"] - p_df[["open", "close"]].max(axis=1)) / p_df["prev_close"] * 100.0
        p_df["ma20"] = p_df["close"].rolling(20).mean()
        p_df["ma60"] = p_df["close"].rolling(60).mean()
        p_df["bias_ma20"] = (p_df["close"] - p_df["ma20"]) / p_df["ma20"] * 100.0
        p_df["bias_ma60"] = (p_df["close"] - p_df["ma60"]) / p_df["ma60"] * 100.0
        p_df["vol_ma5"] = p_df["vol_lots"].rolling(5).mean()
        p_df["vol_ma20"] = p_df["vol_lots"].rolling(20).mean()
        p_df["vr1"] = p_df["vol_lots"] / p_df["vol_lots"].shift(1).replace(0, np.nan)
        p_df["vr5"] = p_df["vol_lots"] / p_df["vol_ma5"].replace(0, np.nan)
        p_df["trust_3d_lots"] = p_df["trust_lots"].rolling(3).sum()
        p_df["foreign_3d_lots"] = p_df["foreign_lots"].rolling(3).sum()
        p_df["prev_limit_up"] = (p_df["ret_1d"] >= 9.5).astype(int).shift(1).fillna(0)
        p_df["upper_shadow_ratio"] = np.where(p_df["range_pct"] > 0, p_df["upper_shadow_pct"] / p_df["range_pct"], 0.0)
        p_df["vol_contraction_3d"] = p_df["vol_lots"].rolling(3).mean() / p_df["vol_ma20"].replace(0, np.nan)
        p_df["atr3_pct"] = p_df["range_pct"].rolling(3).mean().fillna(3.0)
        p_df["atr10_pct"] = p_df["range_pct"].rolling(10).mean().fillna(3.0)
        p_df["is_bull"] = p_df["date"].map(tx_regime_map).fillna(True)
        stock_dfs.append(p_df)
    return stock_dfs


def extract_stock_trades(stock_dfs, param_mult=1.0, cost_pct=0.25):
    """支援參數擾動與交易成本加倍之個股回測器"""
    trades = {"S1": [], "S2": [], "S3": [], "S4": [], "S5": []}

    for p_df in stock_dfs:
        for i in range(60, len(p_df) - 6):
            r = p_df.iloc[i]
            d_str = str(r["date"])
            dt_obj = datetime.strptime(d_str, "%Y-%m-%d")
            dyn_sl = -float(np.clip(r["atr3_pct"] * 1.5 * param_mult, 3.5, 6.5))
            nxt = p_df.iloc[i + 1]
            gap_pct = (nxt["open"] - r["close"]) / r["close"] * 100.0

            # S1: 隔日打黑K短空
            if r["ret_1d"] >= (1.5 * param_mult) and r["vr1"] >= (1.5 * param_mult) and r["foreign_lots"] < -200:
                if 0.5 <= gap_pct <= 5.5 and nxt["vr1"] <= 0.85:
                    sl_s1 = -4.0 * param_mult
                    worst_s1 = (nxt["open"] - nxt["max"]) / nxt["open"] * 100.0
                    raw_s1 = sl_s1 if worst_s1 <= sl_s1 else (nxt["open"] - nxt["close"]) / nxt["open"] * 100.0
                    net_s1 = raw_s1 - cost_pct
                    trades["S1"].append({"date": str(nxt["date"]), "pnl_ntd": STOCK_ALLOC_NTD * net_s1 / 100.0, "ret": net_s1})

            if not bool(r["is_bull"]):
                continue

            long_hits = []
            if r["bias_ma20"] > 0 and r["bias_ma60"] > 0 and r["ret_1d"] > (2.0 * param_mult) and r["vr5"] >= (1.5 * param_mult):
                long_hits.append("S2")

            cond_v3_a = (r["vol_contraction_3d"] <= 0.85) and (r["vr1"] >= (1.6 * param_mult)) and (1.5 <= r["ret_1d"] <= 7.5)
            cond_v3_b = (r["prev_limit_up"] == 1) and (r["upper_shadow_ratio"] <= 0.25) and (0 < r["ret_1d"] <= 6.5)
            if r["trust_3d_lots"] > (50 * param_mult) and (0 <= r["bias_ma20"] <= 15.0) and r["atr10_pct"] <= 6.0 and (cond_v3_a or cond_v3_b):
                long_hits.append("S3")

            if dt_obj.month in [3, 4, 5, 6]:
                if r["foreign_3d_lots"] > (100 * param_mult) and r["trust_3d_lots"] > 50 and r["vol_contraction_3d"] <= 0.90 and r["bias_ma20"] > 0 and r["bias_ma60"] > 0:
                    long_hits.append("S4")

            if 1 <= dt_obj.day <= 8:
                if r["foreign_3d_lots"] > (100 * param_mult) and r["trust_3d_lots"] > 30 and r["vol_contraction_3d"] <= 0.85 and r["bias_ma60"] > 0:
                    long_hits.append("S5")

            if long_hits:
                entry_p = float(nxt["open"])
                cur_sl = dyn_sl
                best_p = 0.0
                exit_raw = None
                for step in range(1, 6):
                    dr = p_df.iloc[i + step]
                    w_ret = (dr["min"] - entry_p) / entry_p * 100.0
                    b_ret = (dr["max"] - entry_p) / entry_p * 100.0
                    if w_ret <= cur_sl:
                        exit_raw = cur_sl
                        break
                    best_p = max(best_p, b_ret)
                    if best_p >= (5.0 * param_mult):
                        cur_sl = max(cur_sl, 0.5)
                    if best_p >= (10.0 * param_mult):
                        cur_sl = max(cur_sl, best_p - 4.5)
                if exit_raw is None:
                    exit_raw = (float(p_df.iloc[i + 5]["close"]) - entry_p) / entry_p * 100.0
                net_ret = exit_raw - cost_pct
                pnl_ntd = STOCK_ALLOC_NTD * net_ret / 100.0
                for sid in long_hits:
                    trades[sid].append({"date": str(nxt["date"]), "pnl_ntd": pnl_ntd, "ret": net_ret})

    return trades


# ==============================================================================
# 五關機構級極端壓力認證引擎 (Institutional 5-Gate Stress Gauntlet)
# ==============================================================================

def gate1_monte_carlo(pnl_arr, max_mdd_limit=180_000.0):
    arr = np.asarray(pnl_arr, dtype=float)
    n = len(arr)
    rng = np.random.default_rng(42)
    idx_mat = rng.integers(0, n, size=(N_SIMULATIONS, n))
    noise = rng.normal(loc=-150.0, scale=500.0, size=(N_SIMULATIONS, n))
    sim_pnls = arr[idx_mat] + noise

    cum = np.cumsum(sim_pnls, axis=1)
    cum_z = np.concatenate([np.zeros((N_SIMULATIONS, 1)), cum], axis=1)
    peaks = np.maximum.accumulate(cum_z, axis=1)
    max_dds = np.max(peaks[:, 1:] - cum, axis=1)
    totals = cum[:, -1]

    p95_mdd = float(np.percentile(max_dds, 95))
    p99_mdd = float(np.percentile(max_dds, 99))
    p05_tot = float(np.percentile(totals, 5))
    ruin_pct = float(np.mean(max_dds >= max_mdd_limit) * 100.0)
    passed = bool((p95_mdd <= max_mdd_limit) and (ruin_pct < 5.0) and (p05_tot > 0))
    return passed, {
        "p95_mdd": int(round(p95_mdd)),
        "p99_mdd": int(round(p99_mdd)),
        "p05_total": int(round(p05_tot)),
        "ruin_pct": round(ruin_pct, 2)
    }


def gate2_crisis_stress(records, max_crisis_loss=150_000.0):
    crisis_details = {}
    worst_loss = 0.0
    for c_name, c_start, c_end in CRISIS_WINDOWS:
        sub = [r["pnl_ntd"] for r in records if c_start <= r["date"] <= c_end]
        net_c = sum(sub)
        crisis_details[c_name] = int(round(net_c))
        if net_c < worst_loss:
            worst_loss = net_c
    passed = bool(abs(worst_loss) <= max_crisis_loss)
    return passed, {"worst_crisis_pnl": int(round(worst_loss)), "windows": crisis_details}


def gate3_parameter_plateau(neighbor_pnls_list):
    if not neighbor_pnls_list:
        return True, {"positive_ratio": 100.0}
    pos_cnt = sum(1 for tot in neighbor_pnls_list if tot > 0)
    ratio = round(pos_cnt / len(neighbor_pnls_list) * 100.0, 1)
    return bool(ratio >= 75.0), {"positive_ratio": ratio}


def gate4_execution_degradation(degraded_pnl_arr):
    arr = np.sort(np.asarray(degraded_pnl_arr, dtype=float))
    if len(arr) < 10:
        return False, {"net_after_trim": 0, "pf_after_trim": 0.0}
    cut_n = max(1, int(len(arr) * 0.05))
    trimmed = arr[:-cut_n]
    net_sum = float(np.sum(trimmed))
    gross_win = float(np.sum(trimmed[trimmed > 0]))
    gross_loss = abs(float(np.sum(trimmed[trimmed < 0])))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else 9.99
    passed = bool((net_sum > 0) and (pf >= 1.15))
    return passed, {"net_after_trim": int(round(net_sum)), "pf_after_trim": pf}


def gate5_walk_forward_recent(records, cutoff_date):
    recent = [r["pnl_ntd"] for r in records if r["date"] >= cutoff_date]
    if len(recent) < 3:
        return True, {"recent_trades": len(recent), "recent_pnl": int(round(sum(recent))), "recent_wr": 0.0}
    net_rec = float(np.sum(recent))
    wr_rec = round(sum(1 for x in recent if x > 0) / len(recent) * 100.0, 1)
    passed = bool((net_rec > 0) and (wr_rec >= 45.0))
    return passed, {
        "recent_trades": len(recent),
        "recent_pnl": int(round(net_rec)),
        "recent_wr": wr_rec
    }


def eval_5gates(recs, deg_pnls, neigh_totals, recent_cutoff, mdd_limit=180_000.0, crisis_limit=150_000.0):
    pnls = [x["pnl_ntd"] for x in recs]
    g1_ok, g1_d = gate1_monte_carlo(pnls, max_mdd_limit=mdd_limit)
    g2_ok, g2_d = gate2_crisis_stress(recs, max_crisis_loss=crisis_limit)
    g3_ok, g3_d = gate3_parameter_plateau(neigh_totals)
    g4_ok, g4_d = gate4_execution_degradation(deg_pnls)
    g5_ok, g5_d = gate5_walk_forward_recent(recs, recent_cutoff)
    gates = [g1_ok, g2_ok, g3_ok, g4_ok, g5_ok]
    pass_cnt = sum(1 for g in gates if g)
    icons = "".join("✅" if g else "❌" for g in gates)
    if pass_cnt == 5:
        tier = "🏆 AAA級（滿倉 1.5% 風險）"
    elif pass_cnt == 4:
        tier = "✅ AA級（建議降倉 1.0% 風險）"
    else:
        tier = "⚠️ B級（建議降倉 0.5% 或留觀察）"
    return pass_cnt, icons, tier, gates, {
        "mc": g1_d, "crisis": g2_d, "plateau": g3_d, "degrade": g4_d, "recent_12m": g5_d
    }


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    recent_12m_cutoff = (now_tw - timedelta(days=365)).strftime("%Y-%m-%d")
    neighbor_mults = [0.75, 0.85, 1.15, 1.25]

    print(f"🛡️ 啟動【8 策略組合五關認證 ＋ S7/S8 雙軌停損 ＋ S7 參數優化 ＋ TXO 選擇權濾網對照】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    tx = load_5y_tx_full_session(start_str, end_str)
    main_c_map, bars_15m_map = load_tx_15m_locked_contract_data(tx["date"].tolist())
    tx_regime_map = dict(zip(tx["date"], tx["regime_bull"]))
    universe = get_stock_universe()
    stock_dfs = preload_stock_data(universe, tx_regime_map, start_str, end_str)

    # 1. 基準組（已移除 S6）
    base_fut = extract_futures_trades(tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map, param_mult=1.0, cost_pts=6.0)
    base_stk = extract_stock_trades(stock_dfs, param_mult=1.0, cost_pct=0.25)
    base_all = {**base_stk, **base_fut}

    deg_fut = extract_futures_trades(tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map, param_mult=1.0, cost_pts=14.0)
    deg_stk = extract_stock_trades(stock_dfs, param_mult=1.0, cost_pct=0.55)
    deg_all = {**deg_stk, **deg_fut}

    neighbor_runs = []
    for m in neighbor_mults:
        nf = extract_futures_trades(tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map, param_mult=m, cost_pts=6.0)
        ns = extract_stock_trades(stock_dfs, param_mult=m, cost_pct=0.25)
        neighbor_runs.append({**ns, **nf})

    # 已除役 ⑥ 外資誘多波段空，保留 8 策略
    catalog = [
        ("S1", "① 隔日打黑K v5.0"),
        ("S2", "② Wave_Long v1.0"),
        ("S3", "③ Wave_Long v3.0"),
        ("S4", "④ 除權息土洋雙買"),
        ("S5", "⑤ 營收前法人潛伏"),
        ("S7", "⑦ 法人賣超正價差空"),
        ("S8", "⑧ 月結算日偏多順勢"),
        ("S9", "⑨ VIX恐慌止跌抄底多")
    ]

    report_lines = [
        "🛡️ <b>【8 策略組合五關認證（已除役 ⑥）】</b>",
        "（期貨：鎖同合約＋15分K收盤停損｜核心：①AAA＋⑧AA）",
        "━━━━━━━━━━━━━━━━━━"
    ]

    cert_json = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "strategies": {},
        "portfolio": {},
        "dual_stop_test": {},
        "s7_optimization_top5": [],
        "txo_filter_comparison": {"S7": {}, "S8": {}}
    }
    combined_base_records = []
    combined_deg_pnls = []

    for sid, sname in catalog:
        recs = base_all.get(sid, [])
        if len(recs) < 5:
            report_lines.append(f"• <b>{sname}</b>：樣本不足（{len(recs)}筆）")
            continue

        combined_base_records.extend(recs)
        deg_pnls = [x["pnl_ntd"] for x in deg_all.get(sid, [])]
        combined_deg_pnls.extend(deg_pnls)
        neigh_totals = [sum(x["pnl_ntd"] for x in run.get(sid, [])) for run in neighbor_runs]

        pass_cnt, icons, tier, gates, details = eval_5gates(
            recs, deg_pnls, neigh_totals, recent_12m_cutoff, mdd_limit=180_000.0, crisis_limit=150_000.0
        )

        cert_json["strategies"][sid] = {
            "name": sname, "pass_count": pass_cnt, "tier": tier,
            "gates": {"mc": gates[0], "crisis": gates[1], "plateau": gates[2], "degrade": gates[3], "recent_12m": gates[4]},
            "details": details
        }

        report_lines.append(
            f"• <b>{sname}</b>（{len(recs)}筆）[{icons}] <b>{tier}</b>\n"
            f"   ├ ①MC 95%MDD：<b>-{details['mc']['p95_mdd']:,}元</b>｜②黑天鵝最差：<b>{details['crisis']['worst_crisis_pnl']:+,}元</b>\n"
            f"   └ ③高原正報酬：<b>{details['plateau']['positive_ratio']}%</b>｜④劣化PF：<b>{details['degrade']['pf_after_trim']}</b>｜⑤近1年：<b>{details['recent_12m']['recent_pnl']:+,}元</b>"
        )

    # 8 策略投資組合整體五關壓力認證
    combined_base_records.sort(key=lambda x: x["date"])
    port_neigh_totals = [
        sum(x["pnl_ntd"] for sid_list in run.values() for x in sid_list)
        for run in neighbor_runs
    ]
    p_cnt, p_icons, _, p_gates, p_details = eval_5gates(
        combined_base_records, combined_deg_pnls, port_neigh_totals,
        recent_12m_cutoff, mdd_limit=220_000.0, crisis_limit=180_000.0
    )
    cert_json["portfolio"] = {
        "strategy_count": 8,
        "pass_count": p_cnt,
        "gates": {"mc": p_gates[0], "crisis": p_gates[1], "plateau": p_gates[2], "degrade": p_gates[3], "recent_12m": p_gates[4]},
        "details": p_details
    }

    report_lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        f"🏦 <b>【8 策略投資組合・五關總認證】</b> [{p_icons}]（通過 {p_cnt}/5 關）",
        f"• ① MC 95% MDD：<b>-{p_details['mc']['p95_mdd']:,} 元</b>（99%：-{p_details['mc']['p99_mdd']:,} 元）",
        f"• ② 三大股災最差：<b>{p_details['crisis']['worst_crisis_pnl']:+,} 元</b>｜③ 高原：<b>{p_details['plateau']['positive_ratio']}%</b>",
        f"• ④ 劣化PF：<b>{p_details['degrade']['pf_after_trim']}</b>（淨利 {p_details['degrade']['net_after_trim']:+,} 元）",
        f"• ⑤ 近12個月：<b>{p_details['recent_12m']['recent_pnl']:+,} 元</b>（勝率 {p_details['recent_12m']['recent_wr']}%）"
    ])

    # 2. ⑦、⑧ 雙軌停損對照：15m收盤停損 vs 15m收盤 ＋ 災難硬停損（650 / 800）
    report_lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        "🛡️ <b>【⑦ / ⑧ 雙軌停損對照（15分K收盤 ＋ 災難硬停損）】</b>"
    ])
    for cat_sl in [None, 650.0, 800.0]:
        label_sl = "無災難硬停" if cat_sl is None else f"災難硬停{int(cat_sl)}點"
        bf = extract_futures_trades(tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map, param_mult=1.0, cost_pts=6.0, cat_sl_pts=cat_sl)
        df = extract_futures_trades(tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map, param_mult=1.0, cost_pts=14.0, cat_sl_pts=cat_sl)
        n_runs = [extract_futures_trades(tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map, param_mult=m, cost_pts=6.0, cat_sl_pts=cat_sl) for m in neighbor_mults]
        cert_json["dual_stop_test"][label_sl] = {}
        for sid in ["S7", "S8"]:
            recs = bf[sid]
            deg_p = [x["pnl_ntd"] for x in df[sid]]
            nt = [sum(x["pnl_ntd"] for x in nr[sid]) for nr in n_runs]
            pc, ic, _, _, dt = eval_5gates(recs, deg_p, nt, recent_12m_cutoff)
            min_pt = min((x["pts"] for x in recs), default=0.0)
            cert_json["dual_stop_test"][label_sl][sid] = {
                "pass_count": pc, "icons": ic, "worst_pts": min_pt,
                "p95_mdd": dt["mc"]["p95_mdd"], "pf_deg": dt["degrade"]["pf_after_trim"],
                "recent_pnl": dt["recent_12m"]["recent_pnl"]
            }
            report_lines.append(
                f"• <b>{sid} ({label_sl})</b> [{ic}] {pc}/5｜MDD <b>-{dt['mc']['p95_mdd']:,}</b>｜"
                f"劣化PF <b>{dt['degrade']['pf_after_trim']}</b>｜最差單筆 <b>{min_pt:+.0f}點</b>"
            )

    # 3. ⑦ 法人賣超正價差空 參數／出場優化網格
    s7_grid = [
        {"name": "基準(-100/0.15/SL0.6/無災難)", "inst_th": -100.0, "basis_th": 0.15, "sl_mult": 0.6, "sl_cap": 500.0, "hold_d": 1, "be_mult": 0.45, "tr_mult": 0.90, "back_mult": 0.45, "cat_sl_pts": None},
        {"name": "嚴賣超(-150/0.15/SL0.6/災650)", "inst_th": -150.0, "basis_th": 0.15, "sl_mult": 0.6, "sl_cap": 500.0, "hold_d": 1, "be_mult": 0.45, "tr_mult": 0.90, "back_mult": 0.45, "cat_sl_pts": 650.0},
        {"name": "嚴賣超(-200/0.15/SL0.6/災650)", "inst_th": -200.0, "basis_th": 0.15, "sl_mult": 0.6, "sl_cap": 500.0, "hold_d": 1, "be_mult": 0.45, "tr_mult": 0.90, "back_mult": 0.45, "cat_sl_pts": 650.0},
        {"name": "高價差(-100/0.25/SL0.6/災650)", "inst_th": -100.0, "basis_th": 0.25, "sl_mult": 0.6, "sl_cap": 500.0, "hold_d": 1, "be_mult": 0.45, "tr_mult": 0.90, "back_mult": 0.45, "cat_sl_pts": 650.0},
        {"name": "嚴賣高價(-150/0.20/SL0.6/災650)", "inst_th": -150.0, "basis_th": 0.20, "sl_mult": 0.6, "sl_cap": 500.0, "hold_d": 1, "be_mult": 0.45, "tr_mult": 0.90, "back_mult": 0.45, "cat_sl_pts": 650.0},
        {"name": "寬追蹤(-150/0.15/SL0.8/無保本)", "inst_th": -150.0, "basis_th": 0.15, "sl_mult": 0.8, "sl_cap": 600.0, "hold_d": 1, "be_mult": None, "tr_mult": 1.20, "back_mult": 0.60, "cat_sl_pts": 800.0},
        {"name": "極嚴高勝(-200/0.20/SL0.8/無保本)", "inst_th": -200.0, "basis_th": 0.20, "sl_mult": 0.8, "sl_cap": 600.0, "hold_d": 1, "be_mult": None, "tr_mult": 1.20, "back_mult": 0.60, "cat_sl_pts": 800.0},
        {"name": "抱2日(-150/0.20/SL0.8/災800)", "inst_th": -150.0, "basis_th": 0.20, "sl_mult": 0.8, "sl_cap": 600.0, "hold_d": 2, "be_mult": 0.60, "tr_mult": 1.20, "back_mult": 0.55, "cat_sl_pts": 800.0},
        {"name": "純收盤(-150/0.20/SL1.0/純抱1日)", "inst_th": -150.0, "basis_th": 0.20, "sl_mult": 1.0, "sl_cap": 600.0, "hold_d": 1, "be_mult": None, "tr_mult": None, "back_mult": None, "cat_sl_pts": 800.0},
    ]

    s7_results = []
    for cfg in s7_grid:
        bf = extract_futures_trades(tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map, param_mult=1.0, cost_pts=6.0, s7_cfg=cfg)["S7"]
        if len(bf) < 10:
            continue
        df = extract_futures_trades(tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map, param_mult=1.0, cost_pts=14.0, s7_cfg=cfg)["S7"]
        nt = [
            sum(x["pnl_ntd"] for x in extract_futures_trades(tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map, param_mult=m, cost_pts=6.0, s7_cfg=cfg)["S7"])
            for m in neighbor_mults
        ]
        pc, ic, _, _, dt = eval_5gates(bf, [x["pnl_ntd"] for x in df], nt, recent_12m_cutoff)
        wr = round(sum(1 for x in bf if x["pts"] > 0) / len(bf) * 100.0, 1)
        s7_results.append({
            "name": cfg["name"], "trades": len(bf), "wr": wr,
            "pass_count": pc, "icons": ic,
            "p95_mdd": dt["mc"]["p95_mdd"], "pf_deg": dt["degrade"]["pf_after_trim"],
            "plateau": dt["plateau"]["positive_ratio"], "recent_pnl": dt["recent_12m"]["recent_pnl"],
            "total_pnl": int(round(sum(x["pnl_ntd"] for x in bf)))
        })

    s7_results.sort(key=lambda x: (x["pass_count"], x["pf_deg"], -x["p95_mdd"]), reverse=True)
    cert_json["s7_optimization_top5"] = s7_results[:5]

    report_lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        "🔬 <b>【⑦ 法人賣超正價差空・參數出場優化 Top 5】</b>"
    ])
    for idx, res in enumerate(s7_results[:5], 1):
        report_lines.append(
            f"{idx}. <b>{res['name']}</b>（{res['trades']}筆｜勝率{res['wr']}%）[{res['icons']}] <b>{res['pass_count']}/5</b>\n"
            f"   └ MDD <b>-{res['p95_mdd']:,}</b>｜劣化PF <b>{res['pf_deg']}</b>｜高原 {res['plateau']}%｜近1年 <b>{res['recent_pnl']:+,}</b>"
        )

    # 4. TXO 選擇權濾網五關對照組（S7 高價差0.25% 與 S8 月結算偏多）
    report_lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        "🎯 <b>【S7(0.25%高價差) / S8 加上 TXO 選擇權濾網五關對照】</b>"
    ])
    s7_opt_base = {
        "inst_th": -100.0, "basis_th": 0.25, "sl_mult": 0.6, "sl_cap": 500.0,
        "hold_d": 1, "be_mult": 0.45, "tr_mult": 0.90, "back_mult": 0.45, "cat_sl_pts": None
    }

    for f_label, f_key in [
        ("無濾網(基準)", None),
        ("離Call最大OI<=1.5%", "near_call_oi"),
        ("P/C乖離20日<0", "pc_bias_neg"),
        ("TXO VIX上升", "vix_up")
    ]:
        bf = extract_futures_trades(
            tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map,
            param_mult=1.0, cost_pts=6.0, s7_cfg=s7_opt_base, s7_txo_filter=f_key
        )["S7"]
        if len(bf) < 5:
            report_lines.append(f"• <b>S7 [{f_label}]</b>：樣本不足（{len(bf)}筆）")
            continue
        df_s7 = extract_futures_trades(
            tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map,
            param_mult=1.0, cost_pts=14.0, s7_cfg=s7_opt_base, s7_txo_filter=f_key
        )["S7"]
        nt_s7 = [
            sum(
                x["pnl_ntd"] for x in extract_futures_trades(
                    tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map,
                    param_mult=m, cost_pts=6.0, s7_cfg=s7_opt_base, s7_txo_filter=f_key
                )["S7"]
            )
            for m in neighbor_mults
        ]
        pc, ic, _, _, dt = eval_5gates(bf, [x["pnl_ntd"] for x in df_s7], nt_s7, recent_12m_cutoff)
        wr = round(sum(1 for x in bf if x["pts"] > 0) / len(bf) * 100.0, 1)
        cert_json["txo_filter_comparison"]["S7"][f_label] = {
            "trades": len(bf), "wr": wr, "pass_count": pc, "icons": ic,
            "p95_mdd": dt["mc"]["p95_mdd"], "pf_deg": dt["degrade"]["pf_after_trim"],
            "recent_pnl": dt["recent_12m"]["recent_pnl"]
        }
        report_lines.append(
            f"• <b>S7 [{f_label}]</b>（{len(bf)}筆｜勝率{wr}%）[{ic}] {pc}/5｜MDD <b>-{dt['mc']['p95_mdd']:,}</b>｜劣化PF <b>{dt['degrade']['pf_after_trim']}</b>｜近1年 <b>{dt['recent_12m']['recent_pnl']:+,}</b>"
        )

    for f_label, f_key in [
        ("無濾網(基準)", None),
        ("P/C Ratio>=100%", "pc_high"),
        ("TXO VIX下降", "vix_down")
    ]:
        bf = extract_futures_trades(
            tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map,
            param_mult=1.0, cost_pts=6.0, s8_txo_filter=f_key
        )["S8"]
        if len(bf) < 5:
            report_lines.append(f"• <b>S8 [{f_label}]</b>：樣本不足（{len(bf)}筆）")
            continue
        df_s8 = extract_futures_trades(
            tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map,
            param_mult=1.0, cost_pts=14.0, s8_txo_filter=f_key
        )["S8"]
        nt_s8 = [
            sum(
                x["pnl_ntd"] for x in extract_futures_trades(
                    tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map,
                    param_mult=m, cost_pts=6.0, s8_txo_filter=f_key
                )["S8"]
            )
            for m in neighbor_mults
        ]
        pc, ic, _, _, dt = eval_5gates(bf, [x["pnl_ntd"] for x in df_s8], nt_s8, recent_12m_cutoff)
        wr = round(sum(1 for x in bf if x["pts"] > 0) / len(bf) * 100.0, 1)
        cert_json["txo_filter_comparison"]["S8"][f_label] = {
            "trades": len(bf), "wr": wr, "pass_count": pc, "icons": ic,
            "p95_mdd": dt["mc"]["p95_mdd"], "pf_deg": dt["degrade"]["pf_after_trim"],
            "recent_pnl": dt["recent_12m"]["recent_pnl"]
        }
        report_lines.append(
            f"• <b>S8 [{f_label}]</b>（{len(bf)}筆｜勝率{wr}%）[{ic}] {pc}/5｜MDD <b>-{dt['mc']['p95_mdd']:,}</b>｜劣化PF <b>{dt['degrade']['pf_after_trim']}</b>｜近1年 <b>{dt['recent_12m']['recent_pnl']:+,}</b>"
        )

    # 5. 驗證 S7(0.25%高價差) + P/C乖離20日<0 在 1.0% 風險下是否達 5/5 AAA 級
    s7_aa_cfg = {
        "inst_th": -100.0, "basis_th": 0.25, "sl_mult": 0.6, "sl_cap": 500.0,
        "hold_d": 1, "be_mult": 0.45, "tr_mult": 0.90, "back_mult": 0.45, "cat_sl_pts": None
    }
    bf_1pct = extract_futures_trades(
        tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map,
        param_mult=1.0, cost_pts=6.0, s7_cfg=s7_aa_cfg, s7_txo_filter="pc_bias_neg"
    )["S7"]
    df_1pct = extract_futures_trades(
        tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map,
        param_mult=1.0, cost_pts=14.0, s7_cfg=s7_aa_cfg, s7_txo_filter="pc_bias_neg"
    )["S7"]
    scale_1pct = 0.010 / RISK_PER_TRADE_PCT
    bf_scaled = [{**x, "pnl_ntd": x["pnl_ntd"] * scale_1pct} for x in bf_1pct]
    df_scaled = [x["pnl_ntd"] * scale_1pct for x in df_1pct]
    nt_scaled = [
        sum(
            x["pnl_ntd"] * scale_1pct for x in extract_futures_trades(
                tx, main_contract_map=main_c_map, bars_15m_map=bars_15m_map,
                param_mult=m, cost_pts=6.0, s7_cfg=s7_aa_cfg, s7_txo_filter="pc_bias_neg"
            )["S7"]
        )
        for m in neighbor_mults
    ]
    pc_1, ic_1, _, _, dt_1 = eval_5gates(bf_scaled, df_scaled, nt_scaled, recent_12m_cutoff)
    wr_1 = round(sum(1 for x in bf_scaled if x["pts"] > 0) / len(bf_scaled) * 100.0, 1) if bf_scaled else 0.0
    cert_json["txo_filter_comparison"]["S7"]["0.25%+P/C乖離<0 @1.0%風險"] = {
        "trades": len(bf_scaled), "wr": wr_1, "pass_count": pc_1, "icons": ic_1,
        "p95_mdd": dt_1["mc"]["p95_mdd"], "pf_deg": dt_1["degrade"]["pf_after_trim"],
        "recent_pnl": dt_1["recent_12m"]["recent_pnl"]
    }
    report_lines.append(
        f"• <b>S7 [0.25%+P/C乖離<0 @1.0%風險]</b>（{len(bf_scaled)}筆｜勝率{wr_1}%）[{ic_1}] <b>{pc_1}/5</b>｜"
        f"MDD <b>-{dt_1['mc']['p95_mdd']:,}</b>｜劣化PF <b>{dt_1['degrade']['pf_after_trim']}</b>｜"
        f"近1年 <b>{dt_1['recent_12m']['recent_pnl']:+,}</b>"
    )

    os.makedirs(os.path.dirname(CERT_REPORT_PATH), exist_ok=True)
    with open(CERT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(cert_json, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))

    msg = "\n".join(report_lines)
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(msg, label="8策略五關認證與TXO濾網對照報告")


if __name__ == "__main__":
    main()
