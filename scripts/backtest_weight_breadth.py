import os
import sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    build_futures_dataset,
    calc_futures_trade_pnl,
    calc_risk_metrics,
    evaluate_strategy_tier,
    send_telegram_text
)

TSMC_CODE = "2330"
TECH_EX_TSMC = ["2317", "2454", "2308", "2382", "3711", "2303", "2357", "3034", "3231", "2345"]
FIN_CORE = ["2881", "2882", "2891", "2886", "2884", "2892"]
ALL_BASKET_CODES = [TSMC_CODE] + TECH_EX_TSMC + FIN_CORE

BREADTH_RAW_CACHE = "data/weight_breadth_raw_5y.parquet"
BREADTH_FEAT_CACHE = "data/weight_breadth_5y.parquet"


def build_weight_breadth_features(start_date, end_date):
    """建立 17 大電金權值股廣度、法人金額流與台積電個股期 (CDF) 基差領先特徵表（支援增量快取）"""
    raw_cache = pd.DataFrame()
    if os.path.exists(BREADTH_RAW_CACHE):
        try:
            raw_cache = pd.read_parquet(BREADTH_RAW_CACHE)
            print(f"📂 載入電金權值快取：{len(raw_cache):,} 筆")
        except Exception:
            raw_cache = pd.DataFrame()

    cached_codes = set(raw_cache["code"].unique()) if (not raw_cache.empty and "code" in raw_cache.columns) else set()
    max_cached_date = str(raw_cache["date"].max()) if (not raw_cache.empty and "date" in raw_cache.columns) else ""

    new_rows = []
    for code in ALL_BASKET_CODES:
        fetch_start = start_date
        if code in cached_codes and max_cached_date:
            dt_m = datetime.strptime(max_cached_date, "%Y-%m-%d") - timedelta(days=5)
            fetch_start = dt_m.strftime("%Y-%m-%d")
            if fetch_start >= end_date:
                continue

        p_df = fetch_finmind("TaiwanStockPrice", data_id=code, start_date=fetch_start, end_date=end_date)
        if p_df.empty:
            continue
        p_df = p_df.sort_values("date").drop_duplicates("date", keep="last").copy()
        for col in ["open", "max", "min", "close", "Trading_Volume"]:
            p_df[col] = p_df[col].apply(sfloat)
        p_df = p_df[p_df["close"] > 0].copy()
        p_df["code"] = code

        inst_df = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", data_id=code, start_date=fetch_start, end_date=end_date)
        if not inst_df.empty:
            inst_df["net_shares"] = inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)
            f_shares = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["net_shares"].sum()
            t_shares = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["net_shares"].sum()
            p_df["f_shares"] = p_df["date"].map(f_shares).fillna(0.0)
            p_df["t_shares"] = p_df["date"].map(t_shares).fillna(0.0)
        else:
            p_df["f_shares"] = 0.0
            p_df["t_shares"] = 0.0

        p_df["foreign_yi_stock"] = p_df["f_shares"] * p_df["close"] / 1e8
        p_df["trust_yi_stock"] = p_df["t_shares"] * p_df["close"] / 1e8
        keep = ["code", "date", "open", "max", "min", "close", "Trading_Volume", "foreign_yi_stock", "trust_yi_stock"]
        new_rows.append(p_df[keep])

    merged = raw_cache.copy()
    if new_rows:
        add_df = pd.concat(new_rows, ignore_index=True)
        merged = pd.concat([merged, add_df], ignore_index=True) if not merged.empty else add_df
        merged = merged.drop_duplicates(subset=["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
        os.makedirs(os.path.dirname(BREADTH_RAW_CACHE), exist_ok=True)
        merged.to_parquet(BREADTH_RAW_CACHE, index=False, compression="snappy")

    if merged.empty:
        return pd.DataFrame()

    parts = []
    for code, grp in merged.groupby("code"):
        g = grp.sort_values("date").copy()
        g["prev_c"] = g["close"].shift(1)
        g["ret_1d"] = (g["close"] - g["prev_c"]) / g["prev_c"] * 100.0
        g["is_up"] = (g["ret_1d"] > 0).astype(float)
        g["is_black_k"] = (g["close"] < g["open"]).astype(float)
        vol_ma5 = g["Trading_Volume"].rolling(5).mean().replace(0, np.nan)
        g["vr5"] = g["Trading_Volume"] / vol_ma5
        parts.append(g)
    panel = pd.concat(parts, ignore_index=True)

    tsmc_df = panel[panel["code"] == TSMC_CODE].set_index("date")
    tech_df = panel[panel["code"].isin(TECH_EX_TSMC)]
    fin_df = panel[panel["code"].isin(FIN_CORE)]

    feat = pd.DataFrame(index=sorted(panel["date"].unique()))
    feat.index.name = "date"

    feat["tsmc_close"] = tsmc_df["close"]
    feat["tsmc_ret"] = tsmc_df["ret_1d"]
    feat["tsmc_bk"] = tsmc_df["is_black_k"]
    feat["tsmc_foreign_yi"] = tsmc_df["foreign_yi_stock"]

    feat["tech_ret_mean"] = tech_df.groupby("date")["ret_1d"].mean()
    feat["tech_up_ratio"] = tech_df.groupby("date")["is_up"].mean()
    feat["tech_bk_ratio"] = tech_df.groupby("date")["is_black_k"].mean()
    feat["tech_foreign_yi"] = tech_df.groupby("date")["foreign_yi_stock"].sum()

    feat["fin_ret_mean"] = fin_df.groupby("date")["ret_1d"].mean()
    feat["fin_up_ratio"] = fin_df.groupby("date")["is_up"].mean()
    feat["fin_bk_ratio"] = fin_df.groupby("date")["is_black_k"].mean()
    feat["fin_foreign_yi"] = fin_df.groupby("date")["foreign_yi_stock"].sum()
    feat["fin_vr5_mean"] = fin_df.groupby("date")["vr5"].mean()

    feat["core_bk_ratio"] = panel.groupby("date")["is_black_k"].mean()
    feat["core_up_ratio"] = panel.groupby("date")["is_up"].mean()

    feat["tsmc_tech_div"] = (feat["tsmc_ret"] - feat["tech_ret_mean"]).round(3)
    feat["fin_tech_div"] = (feat["fin_ret_mean"] - feat["tech_ret_mean"]).round(3)
    feat["elec_fin_foreign_yi"] = (feat["tech_foreign_yi"] + feat["fin_foreign_yi"]).round(2)

    print("📥 正在抓取台積電個股期貨 (CDF) 計算期現貨基差領先指標...")
    cdf_raw = fetch_finmind("TaiwanFuturesDaily", data_id="CDF", start_date=start_date, end_date=end_date)
    if not cdf_raw.empty and "close" in cdf_raw.columns:
        if "contract_date" in cdf_raw.columns:
            c_ser = cdf_raw["contract_date"].astype(str).str.strip()
            cdf_raw = cdf_raw[~c_ser.str.contains("/") & (c_ser.str.len() <= 6)].copy()
        for col in ["close", "volume"]:
            if col in cdf_raw.columns:
                cdf_raw[col] = cdf_raw[col].apply(sfloat)
        cdf_raw = cdf_raw[cdf_raw["close"] > 0].copy()
        if "trading_session" in cdf_raw.columns:
            cdf_day = cdf_raw[cdf_raw["trading_session"] == "position"].copy()
            if cdf_day.empty:
                cdf_day = cdf_raw.copy()
        else:
            cdf_day = cdf_raw.copy()
        cdf_day = cdf_day.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date", keep="first")
        feat["cdf_close"] = feat.index.map(cdf_day.set_index("date")["close"])
        raw_basis = (feat["cdf_close"] - feat["tsmc_close"]) / feat["tsmc_close"] * 100.0
        clean_basis = raw_basis.clip(lower=-1.5, upper=1.5)
        feat["cdf_basis_pct"] = clean_basis.round(3)
        feat["cdf_basis_diff5"] = (clean_basis - clean_basis.rolling(5).mean()).round(3)
    else:
        feat["cdf_basis_pct"] = np.nan
        feat["cdf_basis_diff5"] = np.nan

    feat = feat.reset_index()
    os.makedirs(os.path.dirname(BREADTH_FEAT_CACHE), exist_ok=True)
    feat.to_parquet(BREADTH_FEAT_CACHE, index=False, compression="snappy")
    print(f"✅ 電金權值廣度與個股期特徵建置完成：{len(feat):,} 個交易日 -> {BREADTH_FEAT_CACHE}")
    return feat


def run_breadth_backtest(update_only=False):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    b_df = build_weight_breadth_features(start_5y, today_str)
    if update_only:
        return
    tx_df, _ = build_futures_dataset(start_5y, today_str)
    if tx_df.empty or b_df.empty:
        print("⚠️ 資料集建立失敗，無法執行回測。")
        return

    if "tsmc_tech_div" not in tx_df.columns:
        df = tx_df.merge(b_df, on="date", how="inner").sort_values("date").reset_index(drop=True)
    else:
        df = tx_df.sort_values("date").reset_index(drop=True)

    all_dates = sorted(df["date"].unique().tolist())
    has_cdf = ("cdf_basis_diff5" in df.columns) and (df["cdf_basis_diff5"].notna().sum() > 100)

    hypotheses = [
        {
            "id": "H2b",
            "name": "金強電弱・防追大開低誘多空",
            "theory": "防禦類股輪動耗竭 ＋ 隔早08:45不追開低 (next_day_gap > -0.35%)",
            "direction": "short",
            "hold_days": 1,
            "expr": "(bias_ma20 > 0.3) & (bias_ma20 < 2.5) & (fin_tech_div >= 0.7) & (tech_foreign_yi < -15.0) & (next_day_gap_pct > -0.35)"
        },
        {
            "id": "H3b",
            "name": "電金雙殺・防追開低波段空",
            "theory": "跨類股流動性撤離 ＋ 隔早反彈不追低 ＋ 逐日保本移動停利",
            "direction": "short",
            "hold_days": 3,
            "expr": "(tech_foreign_yi < -35.0) & (fin_foreign_yi < -8.0) & (core_bk_ratio >= 0.60) & (next_day_gap_pct > -0.35)"
        },
        {
            "id": "H4b",
            "name": "台積期逆價差突擴・防追大開低空",
            "theory": "衍生品槓桿知情訂單流 ＋ 拒追隔夜跳空宣洩",
            "direction": "short",
            "hold_days": 1,
            "expr": "(cdf_basis_diff5 < -0.08) & (core_bk_ratio >= 0.50) & (foreign_yi < -20.0) & (bias_ma20 < 2.5) & (next_day_gap_pct > -0.35)",
            "require_cdf": True
        },
        {
            "id": "H4c",
            "name": "台積期逆價差突擴・開高誘多空",
            "theory": "台積期先轉逆價差、隔早08:45反開高誘多狙擊",
            "direction": "short",
            "hold_days": 1,
            "expr": "(cdf_basis_diff5 < -0.05) & (foreign_yi < -20.0) & (bias_ma20 < 2.5) & (next_day_gap_pct >= 0.15)",
            "require_cdf": True
        },
        {
            "id": "H5b",
            "name": "權值恐慌超賣・外資買超止穩短多",
            "theory": "急跌流動性超賣與龍頭法人護盤背離",
            "direction": "long",
            "hold_days": 1,
            "expr": "(bias_ma5 < -0.8) & (core_up_ratio <= 0.35) & (tsmc_foreign_yi > 0.0)"
        }
    ]

    tg_lines = [
        f"🧭 <b>【電金權值廣度背離・防追大開低進化版回測】</b>（{today_str}）",
        "⏱️ 隔日 08:45 日盤開盤進場｜拒追大開低＋強多禁空＋逐日保本移動停利",
        "━━━━━━━━━━━━━━━━━━"
    ]

    for h in hypotheses:
        if h.get("require_cdf") and not has_cdf:
            print(f"⏭️ {h['id']} 略過（FinMind 未回傳足夠 CDF 個股期資料）")
            continue

        is_long = h["direction"] == "long"
        is_swing = h["hold_days"] >= 3
        pts_col = f"fwd_{h['hold_days']}d_dayopen_pts"

        mask = df.eval(h["expr"], engine="python").fillna(False).astype(bool)
        sub = df[mask].dropna(subset=[pts_col]).sort_values("date").copy()

        print(f"\n========================================\n🧪 [{h['id']}] {h['name']}（{'做多' if is_long else '放空'}・隔日08:45進抱{h['hold_days']}日）")
        print(f"條件：{h['expr']}")
        if len(sub) < 15:
            print(f"  ⚠️ 觸發樣本過少（{len(sub)} 次），跳過統計。")
            tg_lines.append(f"• <b>[{h['id']}] {h['name']}</b>：僅觸發 {len(sub)} 次（樣本不足）")
            continue

        sl_cap = 600.0 if is_swing else 500.0
        sl_mult = 0.8 if is_swing else 0.6
        dyn_sl = (sub["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)
        sub["net_pts"] = calc_futures_trade_pnl(
            sub, h["hold_days"], is_long=is_long, dyn_sl_series=dyn_sl,
            use_intraday=False, use_day_open=True, use_trailing=True
        )
        sub["year"] = sub["date"].astype(str).str.slice(0, 4)

        daily_pts = sub.set_index("date")["net_pts"]
        mdd, _, pf, sharpe, payoff = calc_risk_metrics(daily_pts, all_dates, hold_days=h["hold_days"])
        wr = round(float((sub["net_pts"] > 0).mean() * 100), 1)
        avg_pts = round(float(sub["net_pts"].mean()), 1)
        tot_pts = int(round(float(sub["net_pts"].sum()), 0))
        mdd_pts = int(round(mdd, 0))

        _, _, _, _, tier_label = evaluate_strategy_tier(
            is_futures=True, win_rate=wr, payoff_ratio=payoff,
            profit_factor=pf, sharpe=sharpe, avg_val=avg_pts,
            total_val=tot_pts, max_dd=mdd_pts
        )

        print(f"📊 5年總計：{len(sub)} 次｜勝率 {wr}%｜賺賠比 {payoff}:1｜均 {avg_pts:+.1f} 點｜合計 {tot_pts:+} 點｜PF {pf}｜夏普 {sharpe}｜MDD -{mdd_pts} 點")
        print(f"🏷️ 評級：{tier_label}")

        yr_notes = []
        for yr, grp in sub.groupby("year"):
            y_wr = float((grp["net_pts"] > 0).mean() * 100)
            y_tot = int(round(float(grp["net_pts"].sum()), 0))
            y_avg = float(grp["net_pts"].mean())
            print(f"  {yr}：{len(grp):>3} 筆｜勝率 {y_wr:>5.1f}%｜均 {y_avg:>+6.1f}點｜合計 {y_tot:>+6}點")
            if yr in ("2024", "2025", "2026"):
                yr_notes.append(f"{yr}:{y_tot:+}點")

        dir_tag = "做多" if is_long else "放空"
        tg_lines.append(
            f"<b>[{h['id']}] {h['name']}</b>（{dir_tag}・隔日08:45進抱{h['hold_days']}日）\n"
            f"├ 理論：{h['theory']}\n"
            f"├ 5年：<b>{len(sub)}次</b>｜勝率 <b>{wr}%</b>｜賺賠比 <b>{payoff}:1</b>｜均 <b>{avg_pts:+.1f}點</b>\n"
            f"├ 風控：PF <b>{pf}</b>｜夏普 <b>{sharpe}</b>｜MDD <b>-{mdd_pts}點</b>（{' / '.join(yr_notes)}）\n"
            f"└ 判定：{tier_label}"
        )
        tg_lines.append("──────────────────")

    send_telegram_text("\n".join(tg_lines), label="電金權值防追大開低進化回測")


if __name__ == "__main__":
    only_upd = ("--update-only" in sys.argv)
    run_breadth_backtest(update_only=only_upd)
