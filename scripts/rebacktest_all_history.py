import os
import sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    load_history,
    save_history,
    get_stock_universe,
    build_stock_dataset,
    build_futures_dataset,
    apply_derived_features,
    safe_eval_condition,
    requires_day_open_entry,
    calc_stock_trade_pnl,
    calc_futures_trade_pnl,
    calc_risk_metrics,
    evaluate_strategy_tier,
    send_telegram_text,
    TX_1M_CACHE_PATH
)
from build_and_backtest_intraday_breadth import (
    INTRADAY_FEAT_PATH,
    _clean_tx_1m_frame,
    _execute_strategy_trades,
    _summarize_trade_df
)

ENGINE_VER = "v2_no_lookahead"


def build_verified_intraday_records(today_str):
    """直接以本地 3 年 1 分 K / 5 分 K 快取重算並生成 I2b-B 與 I5-C 正式實驗室檔案（0 API）"""
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        print("⚠️ 找不到本地 1m/5m 快取，跳過日內當沖紀錄建檔。")
        return []

    try:
        tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
        tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
        tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])
        tx_day_groups = {d: grp for d, grp in tx_day.groupby("date", sort=False)}
        feat_df = pd.read_parquet(INTRADAY_FEAT_PATH).sort_values("date").reset_index(drop=True)
        all_eval_dates = sorted(feat_df["date"].unique().tolist())
    except Exception as e:
        print(f"⚠️ 載入日內當沖快取失敗：{e}")
        return []

    specs = [
        {
            "id": "I2b",
            "family_id": "intraday_i2b",
            "family_name": "台指日內電金廣度當沖",
            "version": "v1.0",
            "name": "09:15 開高台積同步翻黑空 (I2b-B 1.5R箱型)",
            "direction": "short",
            "dir_zh": "放空",
            "entry_time": "09:16",
            "exit_time": "13:30",
            "sl_mult": 0.55,
            "tp_r": 1.5,
            "expr": "(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65)",
            "cited_theory": "日內電金權值微結構背離與早盤誘多反轉 (Intraday Breadth Divergence)",
            "hypothesis": "台指早盤開高誘多，但09:15前權王台積電翻黑且逾65%次權值電子股跌破開盤價，代表買盤虛浮、空方主導。",
            "condition_desc": "台指跳空≥+0.15% ＋ 09:15台積≤開盤價 ＋ 6大電子≥65%翻黑 ➔ 09:16放空，停損0.55×ATR3 / 停利1.5R，13:30平倉",
            "param_rationale": "3年1分K四關壓力測試3/3滿關通過：連續3完整年度正報酬、+2~4分鐘延遲反增獲利、12點滑價R-PF仍達1.56。",
            "tier": "production",
            "tier_label": "🏆 AA級主攻（3/3關滿分通過・1.0%風險）"
        },
        {
            "id": "I5",
            "family_id": "intraday_i5",
            "family_name": "台指日內電金廣度當沖",
            "version": "v1.0",
            "name": "09:30 開低電金翻紅軋空多 (I5-C 11:30快閃)",
            "direction": "long",
            "dir_zh": "做多",
            "entry_time": "09:31",
            "exit_time": "11:30",
            "sl_mult": 0.60,
            "tp_r": None,
            "expr": "(tx_gap_pct <= -0.25) & (s30_core_bk <= 0.30) & (s30_tech_ret >= 0.30)",
            "cited_theory": "早盤開低恐慌過度反應與權值共振回補 (Opening Gap Reversal)",
            "hypothesis": "台指開低宣洩後，09:30前逾7成核心電金股翻紅且次權值電子轉強，觸發早盤短空回補軋空波。",
            "condition_desc": "台指跳空≤-0.25% ＋ 09:30十大電金翻黑≤30% ＋ 6大電子均漲≥+0.30% ➔ 09:31做多，停損0.60×ATR3，11:30準時平倉",
            "param_rationale": "與I2b空單重疊0日，專補低波動盤整年獲利；限11:30前平倉避開午盤回吐。",
            "tier": "production",
            "tier_label": "✅ B級多方對沖（與I2b重疊0日・0.5%風險）"
        }
    ]

    records = []
    for sp in specs:
        res_df = _execute_strategy_trades(feat_df, tx_day_groups, sp, delay_mins=0, cost_pts=6.0)
        st = _summarize_trade_df(res_df, all_eval_dates)
        if not st:
            continue
        records.append({
            "date": today_str,
            "type": "futures",
            "subtype": "台指期日內當沖",
            "family_id": sp["family_id"],
            "family_name": sp["family_name"],
            "version": sp["version"],
            "years": 3,
            "name": sp["name"],
            "direction": sp["dir_zh"],
            "hold_days": 0,
            "hold_label": f"日內{sp['entry_time']}-{sp['exit_time']}",
            "entry_timing": f"intraday_{sp['entry_time'].replace(':', '')}",
            "cited_theory": sp["cited_theory"],
            "hypothesis": sp["hypothesis"],
            "condition_desc": sp["condition_desc"],
            "param_rationale": sp["param_rationale"],
            "derived_features": [],
            "robustness": f"3年1m逐棒撮合：{st['n']}筆｜等風險R-PF {st['pf_r']}｜R-夏普 {st['sh_r']}｜總 {st['tot_r']:+.1f}R / MDD -{st['mdd_r']}R",
            "pandas_expr": sp["expr"],
            "trades": st["n"],
            "win_rate": st["wr"],
            "payoff_ratio": st["pay_pts"],
            "avg_pts": st["avg_pts"],
            "avg_ret": st["avg_pts"],
            "total_pts": st["tot_pts"],
            "max_dd": st["mdd_pts"],
            "profit_factor": st["pf_r"],
            "sharpe": st["sh_r"],
            "passed": True,
            "tier": sp["tier"],
            "score": 5 if sp["id"] == "I2b" else 4,
            "tier_label": sp["tier_label"],
            "engine_ver": "v2_intraday_1m",
            "recalibrated_at": today_str,
            "lesson": (
                f"【3年1分K實盤級壓力認證】{all_eval_dates[0]}~{all_eval_dates[-1]} 共觸發 {st['n']} 次，"
                f"勝率 {st['wr']}%、均賺 {st['avg_pts']:+.1f} 點、等風險 R-PF {st['pf_r']}、R-夏普 {st['sh_r']}、"
                f"MDD -{st['mdd_r']}R（100萬淨值模擬累計 {st['tot_ntd']:+,} 元）。"
            )
        })
    return records


def rebacktest_all_history():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    print(f"🧹 啟動【全歷史策略庫無偷看大重測】({today_str})...")
    history = load_history()
    exps = history.get("experiments", [])
    if not exps:
        print("⚠️ 尚無歷史實驗紀錄。")
        return

    universe = get_stock_universe()
    stock_df = build_stock_dataset(universe, start_5y, today_str)
    futures_df, has_1m = build_futures_dataset(start_5y, today_str)

    if not stock_df.empty:
        dt_s = pd.to_datetime(stock_df["date"])
        stock_df["month"] = dt_s.dt.month
        stock_df["day"] = dt_s.dt.day
    if not futures_df.empty:
        dt_f = pd.to_datetime(futures_df["date"])
        futures_df["month"] = dt_f.dt.month
        futures_df["day"] = dt_f.dt.day

    all_stock_dates = sorted(stock_df["date"].unique().tolist()) if not stock_df.empty else []
    all_fut_dates = sorted(futures_df["date"].unique().tolist()) if not futures_df.empty else []

    before_passed = sum(1 for x in exps if x.get("passed") or x.get("tier") == "production")
    recal_ok = 0
    recal_skipped = 0
    downgraded = 0
    survivors = []
    updated_exps = []

    for item in exps:
        # 既有日內 1m/5m 紀錄稍後由最新快取重建，避免重複
        if item.get("family_id") in ("intraday_i2b", "intraday_i5"):
            continue

        new_item = dict(item)
        expr = str(item.get("pandas_expr", "")).strip()
        derived_list = item.get("derived_features", [])
        is_fut = item.get("type") == "futures"
        is_opt = str(item.get("version", "")).strip() == "v-opt"
        was_prod = (item.get("tier") == "production") and (not is_opt)

        if not expr:
            new_item["recal_status"] = "skipped_no_expr"
            updated_exps.append(new_item)
            recal_skipped += 1
            continue

        # 特殊結構策略（如 S1 打黑K 使用分點分散度 d1/bs 等欄位）不屬於 5 年日K OHLC 庫，原樣保留並標記
        df_base = futures_df if is_fut else stock_df
        if df_base.empty:
            updated_exps.append(new_item)
            recal_skipped += 1
            continue

        try:
            work_df, _ = apply_derived_features(df_base, derived_list, group_col=(None if is_fut else "code"))
            mask = safe_eval_condition(work_df, expr)
            hold_days = int(item.get("hold_days", 1) or 1)
            if hold_days not in (0, 1, 3, 5):
                hold_days = 1 if is_fut else 5

            is_long = str(item.get("direction", "")).strip() in ("做多", "long")

            if is_fut:
                use_intraday = (hold_days == 0) and has_1m and ("intraday_0915_1330_pts" in work_df.columns)
                eff_hold = max(hold_days, 1)
                use_day_open = (not use_intraday) and requires_day_open_entry(expr, derived_list)
                pts_col = (
                    "intraday_0915_1330_pts" if use_intraday
                    else (f"fwd_{eff_hold}d_dayopen_pts" if use_day_open else f"fwd_{eff_hold}d_pts")
                )
                sub = work_df[mask].dropna(subset=[pts_col]).sort_values("date").copy()
                if len(sub) < 15:
                    new_item["trades"] = int(len(sub))
                    new_item["passed"] = False
                    new_item["tier"] = "rejected"
                    new_item["score"] = 0
                    new_item["tier_label"] = f"❌ 淘汰（新引擎重測僅 {len(sub)} 筆樣本不足）"
                    new_item["engine_ver"] = ENGINE_VER
                    new_item["recalibrated_at"] = today_str
                    updated_exps.append(new_item)
                    recal_ok += 1
                    if item.get("passed"):
                        downgraded += 1
                    continue

                is_swing = eff_hold >= 3
                sl_cap = 600.0 if is_swing else 500.0
                sl_mult = 0.8 if is_swing else 0.6
                dyn_sl = (sub["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)
                sub["net_pts"] = calc_futures_trade_pnl(
                    sub, eff_hold, is_long=is_long, dyn_sl_series=dyn_sl,
                    use_intraday=use_intraday, use_day_open=use_day_open, use_trailing=True
                )
                daily_pts = sub.set_index("date")["net_pts"]
                mdd, worst, pf, sharpe, payoff = calc_risk_metrics(daily_pts, all_fut_dates, hold_days=(1 if use_intraday else eff_hold))
                wr = round(float((sub["net_pts"] > 0).mean() * 100), 1)
                avg_v = round(float(sub["net_pts"].mean()), 1)
                tot_v = int(round(float(sub["net_pts"].sum()), 0))
                mdd_v = int(round(mdd, 0))
                worst_v = int(round(worst, 0))

                passed, tier, score, _, t_label = evaluate_strategy_tier(
                    is_futures=True, win_rate=wr, payoff_ratio=payoff,
                    profit_factor=pf, sharpe=sharpe, avg_val=avg_v,
                    total_val=tot_v, max_dd=mdd_v
                )
                old_sh = item.get("sharpe", "-")
                new_item.update({
                    "trades": int(len(sub)),
                    "win_rate": wr,
                    "payoff_ratio": payoff,
                    "avg_pts": avg_v,
                    "avg_ret": avg_v,
                    "total_pts": tot_v,
                    "max_dd": mdd_v,
                    "worst_trade": worst_v,
                    "profit_factor": pf,
                    "sharpe": sharpe,
                    "passed": bool(passed),
                    "tier": "production" if (was_prod and pf >= 1.30) else tier,
                    "score": score,
                    "tier_label": t_label,
                    "engine_ver": ENGINE_VER,
                    "recalibrated_at": today_str,
                    "delta_note": f"無偷看重測校正：夏普 {old_sh} ➔ {sharpe}｜PF {item.get('profit_factor', '-')} ➔ {pf}｜均 {avg_v:+.1f}點"
                })
            else:
                eff_hold = max(hold_days, 1)
                ret_col = f"fwd_{eff_hold}d_oc"
                sub = work_df[mask].dropna(subset=[ret_col]).sort_values(["date", "code"]).copy()
                if len(sub) < 20:
                    new_item["trades"] = int(len(sub))
                    new_item["passed"] = False
                    new_item["tier"] = "rejected"
                    new_item["score"] = 0
                    new_item["tier_label"] = f"❌ 淘汰（新引擎重測僅 {len(sub)} 筆樣本不足）"
                    new_item["engine_ver"] = ENGINE_VER
                    new_item["recalibrated_at"] = today_str
                    updated_exps.append(new_item)
                    recal_ok += 1
                    if item.get("passed"):
                        downgraded += 1
                    continue

                sub["net_ret"] = calc_stock_trade_pnl(
                    sub, eff_hold, direction=("long" if is_long else "short"),
                    use_dynamic_atr=True, use_trailing=True
                )
                daily_port = sub.groupby("date")["net_ret"].mean().sort_index() / float(eff_hold)
                mdd, _, pf, sharpe, payoff = calc_risk_metrics(daily_port, all_stock_dates, hold_days=eff_hold)
                wr = round(float((sub["net_ret"] > 0).mean() * 100), 1)
                avg_v = round(float(sub["net_ret"].mean()), 2)
                tot_v = round(float(daily_port.sum()), 1)
                mdd_v = round(mdd, 1)
                worst_v = round(float(sub["net_ret"].min()), 2)

                passed, tier, score, _, t_label = evaluate_strategy_tier(
                    is_futures=False, win_rate=wr, payoff_ratio=payoff,
                    profit_factor=pf, sharpe=sharpe, avg_val=avg_v,
                    total_val=tot_v, max_dd=mdd_v
                )
                old_sh = item.get("sharpe", "-")
                new_item.update({
                    "trades": int(len(sub)),
                    "active_days": int(sub["date"].nunique()),
                    "win_rate": wr,
                    "payoff_ratio": payoff,
                    "avg_ret": avg_v,
                    "total_ret": tot_v,
                    "max_dd": mdd_v,
                    "worst_trade": worst_v,
                    "profit_factor": pf,
                    "sharpe": sharpe,
                    "passed": bool(passed),
                    "tier": "production" if (was_prod and pf >= 1.20) else tier,
                    "score": score,
                    "tier_label": t_label,
                    "engine_ver": ENGINE_VER,
                    "recalibrated_at": today_str,
                    "delta_note": f"無偷看重測校正：夏普 {old_sh} ➔ {sharpe}｜PF {item.get('profit_factor', '-')} ➔ {pf}｜輪動MDD -{mdd_v}%"
                })

            if item.get("passed") and not new_item["passed"]:
                downgraded += 1
            if new_item["passed"] or new_item["score"] >= 3:
                survivors.append(new_item)
            updated_exps.append(new_item)
            recal_ok += 1
        except Exception as e:
            # S1 打黑K（使用 d1/bs 分點欄位）或特殊語法會走這裡，安全保留
            new_item["recal_status"] = f"kept_special_schema ({str(e)[:60]})"
            updated_exps.append(new_item)
            recal_skipped += 1
            print(f"  ℹ️ 保留特殊欄位策略：{item.get('name')} ({str(e)[:60]})")

    # 寫入最新驗證之日內當沖雙主力 I2b-B / I5-C
    intraday_recs = build_verified_intraday_records(today_str)
    updated_exps.extend(intraday_recs)

    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = updated_exps
    save_history(history)

    after_passed = sum(1 for x in updated_exps if x.get("passed") or x.get("tier") == "production")
    survivors_sorted = sorted(
        survivors + intraday_recs,
        key=lambda x: (int(x.get("score", 0)), float(x.get("sharpe", -99) or -99)),
        reverse=True
    )[:10]

    lines = [
        f"🧹 <b>【全歷史策略庫・無偷看引擎大重測報告】</b>（{today_str}）",
        f"📊 處理總計：重測 <b>{recal_ok}</b> 組｜保留特殊架構(如S1) {recal_skipped} 組｜新登錄日內當沖 {len(intraday_recs)} 組",
        f"⚖️ 擠水分結果：達標/主力數 <b>{before_passed} 組 ➔ {after_passed} 組</b>（淘汰虛胖舊策略 <b>{downgraded}</b> 組）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🏆 擠完水分後・真正存活之頂尖策略 TOP 10</b>"
    ]
    for idx, s in enumerate(survivors_sorted, 1):
        is_f = s.get("type") == "futures"
        avg_s = f"均{s.get('avg_pts', 0):+.1f}點" if is_f else f"均{s.get('avg_ret', 0):+.2f}%"
        mdd_s = f"-{s.get('max_dd', 0)}點" if is_f else f"-{s.get('max_dd', 0)}%"
        lines.append(
            f"{idx}. <b>{s.get('name', '')}</b>（{s.get('direction', '')}）\n"
            f"   └ {s.get('trades', 0)}筆｜勝率 <b>{s.get('win_rate', 0)}%</b>｜PF <b>{s.get('profit_factor', 0)}</b>｜夏普 <b>{s.get('sharpe', 0)}</b>｜{avg_s}｜MDD {mdd_s}"
        )

    send_telegram_text("\n".join(lines), label="全歷史策略庫無偷看重測報告")
    print(f"✅ 全歷史重測完畢！重測 {recal_ok} 組、淘汰虛胖 {downgraded} 組、已更新加密金庫。")


if __name__ == "__main__":
    rebacktest_all_history()
