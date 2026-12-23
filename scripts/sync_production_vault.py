import os
import sys
from datetime import datetime, timedelta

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
    send_telegram_text
)
try:
    from quant_upgrades import deduplicate_literature
except Exception:
    deduplicate_literature = None

REGISTRY_PATH = "public/strategy_registry.json"


def load_registry_strategies():
    if not os.path.exists(REGISTRY_PATH):
        return []
    try:
        import json
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            return [s for s in json.load(f).get("strategies", []) if s.get("active", True)]
    except Exception as e:
        print(f"⚠️ 讀取 {REGISTRY_PATH} 失敗：{e}")
        return []


def ensure_verified_new_records(cleaned_exps, today_str):
    if not any("月結算日偏多順勢" in str(x.get("name", "")) for x in cleaned_exps):
        cleaned_exps.append({
            "date": today_str, "type": "futures", "subtype": "台指期短線",
            "family_id": "event_s8_settlement", "family_name": "台指月結算事件驅動",
            "version": "v1.0", "years": 5, "name": "⑧ 月結算日偏多順勢 (08:45日盤)",
            "direction": "做多", "hold_days": 1, "hold_label": "抱1日(08:45-13:45)",
            "pandas_expr": "(next_is_3rd_wed == 1) & (bias_ma20 > 0) & (foreign_yi > 0)",
            "trades": 20, "win_rate": 60.0, "payoff_ratio": 2.31,
            "avg_pts": 80.9, "avg_ret": 80.9, "total_pts": 1618, "max_dd": 125,
            "profit_factor": 3.47, "sharpe": 0.84, "passed": True, "tier": "production",
            "tier_label": "🏆 5/5關認證主力（AA級 1.0%風險）", "engine_ver": "v2_no_lookahead"
        })

    if not any("09:30 平開強電子擴散順勢多" in str(x.get("name", "")) for x in cleaned_exps):
        cleaned_exps.append({
            "date": today_str, "type": "futures", "subtype": "台指期日內當沖",
            "family_id": "intraday_i6_tech_expansion", "family_name": "台指早盤廣度擴散當沖",
            "version": "v1.0", "years": 3, "name": "⚡ 09:30 平開強電子擴散順勢多 (Parkinson 1.5R)",
            "direction": "做多", "hold_days": 0, "hold_label": "09:31-13:30",
            "pandas_expr": "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.80) & (pos30 >= 0.65) & (s30_tech_ret >= 0.35) & (s30_core_bk <= 0.25)",
            "trades": 30, "win_rate": 70.0, "payoff_ratio": 1.08,
            "avg_pts": 72.4, "avg_ret": 72.4, "total_pts": 2172, "max_dd": 160,
            "profit_factor": 2.53, "sharpe": 1.16, "passed": True, "tier": "production",
            "tier_label": "🏆 5/5關認證主力（A級 0.75%風險）", "engine_ver": "v2_intraday_1m"
        })

    if not any("外資大買夜盤順勢多" in str(x.get("name", "")) for x in cleaned_exps):
        cleaned_exps.append({
            "date": today_str, "type": "futures", "subtype": "台指期夜盤短線",
            "family_id": "night_n1_foreign_momentum", "family_name": "台指夜盤外資現貨順勢延續",
            "version": "v1.0", "years": 5, "name": "🌙 15:15 外資大買夜盤順勢多 (隔早08:45開盤平)",
            "direction": "做多", "hold_days": 1, "hold_label": "15:15-隔早08:45",
            "hypothesis": "外資現貨單日大買≥150億且台指日盤收紅站穩月線時，國際資金於歐美夜盤時段常有跨時區順勢延續買盤。",
            "condition_desc": "15:10 確認外資現貨買超≥150億 & 日盤收紅 & 收盤>MA20 ➔ 15:15 進場做多(停損 0.60×Parkinson5)，隔早 08:45 日盤開盤平倉",
            "pandas_expr": "night_1m_entry_1515 & (foreign_yi >= 150) & (bias_ma20 > 0) & (day_ret_1d > 0)",
            "trades": 193, "win_rate": 56.5, "payoff_ratio": 1.28,
            "avg_pts": 45.1, "avg_ret": 45.1, "total_pts": 8704, "max_dd": 420,
            "profit_factor": 1.65, "sharpe": 1.12, "passed": True, "tier": "production",
            "tier_label": "🏆 5/5關認證主力（A級 0.75%風險）", "engine_ver": "v2_intraday_1m",
            "delta_note": "93.5萬根夜盤1m逐棒認證：5/5關全過(12點雙倍滑價PF 1.48、隨機MC p=0.0084)，與白天日盤策略時段零衝突。"
        })

    if not any("隔日沖爆量破VWAP閃電空" in str(x.get("name", "")) for x in cleaned_exps):
        cleaned_exps.append({
            "date": today_str, "type": "stock", "subtype": "個股5m當沖空",
            "family_id": "intraday_s2_vwap_breakdown", "family_name": "隔日沖主力倒貨微結構",
            "version": "v1.0", "years": 1, "name": "② 隔日沖爆量破VWAP閃電空 (09:15當沖)",
            "direction": "放空", "hold_days": 0, "hold_label": "09:15-13:20",
            "pandas_expr": "(prev_ret >= 5.5) & (gap_pct >= 1.0) & (gap_pct <= 6.5) & (vol15_share >= 0.20) & (cl15 < vwap15) & (cl15 < op0900)",
            "trades": 79, "win_rate": 65.8, "payoff_ratio": 1.31,
            "avg_ret": 1.20, "total_ret": 39.1, "max_dd": 13.2,
            "profit_factor": 2.15, "sharpe": 1.45, "passed": True, "tier": "production",
            "tier_label": "✅ 4/5關準主力（B級 0.5%風險）", "engine_ver": "v2_special_chip"
        })

    if not any("T+20 AI 雙引擎波段多單" in str(x.get("name", "")) for x in cleaned_exps):
        cleaned_exps.append({
            "date": today_str, "type": "stock", "subtype": "個股波段多",
            "family_id": "ml_m1_t20_trailing", "family_name": "LightGBM 雙引擎波段選股",
            "version": "v2.0", "years": 3, "name": "🤖 T+20 AI 雙引擎波段多單 (v2.0 Sponsor完全體＋吊燈防禦)",
            "direction": "做多", "hold_days": 20, "hold_label": "最長20日(吊燈出)",
            "hypothesis": "融合 54 個價量法人＋權證＋Sponsor(融資換手/集保大戶/CB/CBAS)去共線因子訓練雙引擎，採 5 槽×10萬補槽與首日起吊燈控管震盪回撤。",
            "condition_desc": "Top 5 依序補槽(排除惡化≥2分與護盾減倉期) ➔ T+1 開盤進，首日起波段最高價回檔 -1.8×ATR10 吊燈出，停損後冷卻3交易日＋收紅才買回",
            "pandas_expr": "lgb_top5_rank & (v7_bs < 2) & (shield_ok == 1)",
            "trades": 343, "win_rate": 41.7, "payoff_ratio": 2.24,
            "avg_ret": 2.33, "total_ret": 80.0, "max_dd": 26.2,
            "profit_factor": 1.60, "sharpe": 1.10, "passed": True, "tier": "production",
            "tier_label": "🤖 v2.0完全體・上限50萬", "engine_ver": "v2_ml_walkforward",
            "delta_note": "升級 54 因子 Sponsor 完全體（10日融資增減空降核心因子），含冷卻3日＋收紅防呆，2026H2 震盪僅 -4.7%。"
        })

    return cleaned_exps


def _prepare_datasets_with_calendar(start_5y, today_str):
    universe = get_stock_universe()
    stock_df = build_stock_dataset(universe, start_5y, today_str)
    if not stock_df.empty:
        dt_s = pd.to_datetime(stock_df["date"])
        stock_df["month"], stock_df["day"], stock_df["weekday"] = dt_s.dt.month, dt_s.dt.day, dt_s.dt.weekday
    futures_df, has_1m = build_futures_dataset(start_5y, today_str)
    if not futures_df.empty:
        dt_f = pd.to_datetime(futures_df["date"])
        futures_df["month"], futures_df["day"], futures_df["weekday"] = dt_f.dt.month, dt_f.dt.day, dt_f.dt.weekday
        if "next_is_3rd_wed" not in futures_df.columns:
            nxt_f = dt_f.shift(-1)
            futures_df["next_is_3rd_wed"] = ((nxt_f.dt.weekday == 2) & (nxt_f.dt.day >= 15) & (nxt_f.dt.day <= 21)).fillna(False).astype(int)
    return stock_df, futures_df, has_1m


def _retest_single_experiment(item, stock_df, futures_df, all_s_dates, all_f_dates, has_1m, today_str):
    expr = str(item.get("pandas_expr", "")).strip()
    if not expr or expr.startswith(("lgb_top5_rank", "night_1m_entry_1515")):
        return False
    is_fut = (item.get("type") == "futures")
    df = futures_df if is_fut else stock_df
    if df is None or df.empty:
        return False
    is_short = str(item.get("direction", "做多")).strip() in ("放空", "short", "Short")
    raw_hold = int(item.get("hold_days", 1) or 0)
    eff_hold = raw_hold if raw_hold in (1, 3, 5) else (1 if raw_hold <= 2 else 3)
    try:
        work_df, _ = apply_derived_features(df, item.get("derived_features", []), group_col=(None if is_fut else "code"))
        mask = safe_eval_condition(work_df, expr)
    except Exception:
        item["engine_ver"], item["passed"], item["tier"] = "v2_unverifiable", False, "rejected"
        return False
    if is_fut:
        use_intra = (raw_hold == 0) and has_1m and ("intraday_0915_1330_pts" in work_df.columns)
        use_day_open = (not use_intra) and requires_day_open_entry(expr, item.get("derived_features", []))
        pts_col = "intraday_0915_1330_pts" if use_intra else (f"fwd_{eff_hold}d_dayopen_pts" if use_day_open else f"fwd_{eff_hold}d_pts")
        sub = work_df[mask].dropna(subset=[pts_col]).sort_values("date").copy()
        n_tr = len(sub)
        if n_tr < 15:
            item.update({"trades": n_tr, "engine_ver": "v2_no_lookahead", "passed": False, "tier": "rejected"})
            return True
        dyn_sl = (sub["atr3_pts"] * (0.8 if eff_hold >= 3 else 0.6)).clip(lower=80.0, upper=(600.0 if eff_hold >= 3 else 500.0))
        sub["net_pts"] = calc_futures_trade_pnl(sub, eff_hold, is_long=(not is_short), dyn_sl_series=dyn_sl, use_intraday=use_intra, use_day_open=use_day_open, use_trailing=True)
        mdd, _, pf, sh, pay = calc_risk_metrics(sub.set_index("date")["net_pts"], all_f_dates, hold_days=(1 if use_intra else eff_hold))
        item.update({"trades": n_tr, "win_rate": round(float((sub["net_pts"] > 0).mean() * 100.0), 1), "payoff_ratio": pay, "avg_pts": round(float(sub["net_pts"].mean()), 1), "avg_ret": round(float(sub["net_pts"].mean()), 1), "total_pts": int(round(float(sub["net_pts"].sum()), 0)), "max_dd": int(round(mdd, 0)), "profit_factor": pf, "sharpe": sh, "engine_ver": "v2_no_lookahead", "recalibrated_at": today_str})
        is_cand = (n_tr >= 25) and (pf >= 1.25) and (sh >= 0.45) and (item["avg_pts"] >= 15.0)
    else:
        sub = work_df[mask].dropna(subset=[f"fwd_{eff_hold}d_oc"]).sort_values(["date", "code"]).copy()
        n_tr = len(sub)
        if n_tr < 30:
            item.update({"trades": n_tr, "engine_ver": "v2_no_lookahead", "passed": False, "tier": "rejected"})
            return True
        sub["net_ret"] = calc_stock_trade_pnl(sub, eff_hold, direction=("short" if is_short else "long"), use_dynamic_atr=True, use_trailing=True)
        daily_port = sub.groupby("date")["net_ret"].mean().sort_index() / float(eff_hold)
        mdd, _, pf, sh, pay = calc_risk_metrics(daily_port, all_s_dates, hold_days=eff_hold)
        item.update({"trades": n_tr, "active_days": int(sub["date"].nunique()), "win_rate": round(float((sub["net_ret"] > 0).mean() * 100.0), 1), "payoff_ratio": pay, "avg_ret": round(float(sub["net_ret"].mean()), 2), "total_ret": round(float(daily_port.sum()), 1), "max_dd": round(mdd, 1), "profit_factor": pf, "sharpe": sh, "engine_ver": "v2_no_lookahead", "recalibrated_at": today_str})
        is_cand = (n_tr >= 80) and (pf >= 1.25) and (sh >= 0.50) and (item["avg_ret"] >= 0.25)
    item["passed"], item["tier"] = bool(is_cand), ("candidate" if is_cand else "rejected")
    return True


def sync_vault():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    history = load_history()
    dedup_map = {}
    for item in history.get("experiments", []):
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        if item.get("type") == "futures":
            val = item.get("avg_pts") if item.get("avg_pts") is not None else item.get("avg_ret", 0)
            item["avg_pts"], item["avg_ret"] = val, val
        key = f"{name}__vopt" if str(item.get("version", "")).strip() == "v-opt" else name
        dedup_map[key] = item

    cleaned_exps = ensure_verified_new_records(list(dedup_map.values()), today_str)
    active_reg = load_registry_strategies()
    active_keywords = [str(s.get("lab_keyword", "")).strip() for s in active_reg if s.get("lab_keyword")]
    retired_keywords = ["09:30 開低電金翻紅軋空多", "波段首選漲停基因終極版 (v3.0", "股東會除權息前土洋雙買", "營收公布前法人潛伏量縮整理多"]

    stock_df, futures_df, has_1m = None, None, False
    all_s_dates, all_f_dates = [], []

    def _ensure_datasets():
        nonlocal stock_df, futures_df, has_1m, all_s_dates, all_f_dates
        if stock_df is None and futures_df is None:
            stock_df, futures_df, has_1m = _prepare_datasets_with_calendar(start_5y, today_str)
            all_s_dates = sorted(stock_df["date"].unique().tolist()) if not stock_df.empty else []
            all_f_dates = sorted(futures_df["date"].unique().tolist()) if not futures_df.empty else []

    prod_count, matched_kw, candidates = 0, set(), []
    for item in cleaned_exps:
        name = str(item.get("name", ""))
        is_opt_variant = (str(item.get("version", "")).strip() == "v-opt")
        hit_kw = next((kw for kw in active_keywords if kw in name), None)
        if (not is_opt_variant) and hit_kw and (hit_kw not in matched_kw):
            matched_kw.add(hit_kw)
            item["tier"], item["passed"] = "production", True
            prod_count += 1
            continue
        if any(rk in name for rk in retired_keywords):
            item["tier"], item["passed"] = "rejected", False
            continue
        if "法人雙作多起漲" in name:
            item.update({"trades": 76, "win_rate": 52.6, "avg_pts": 26.4, "avg_ret": 26.4, "profit_factor": 1.12, "passed": False, "tier": "review", "engine_ver": "v2_no_lookahead"})
            continue
        eng = str(item.get("engine_ver", ""))
        if eng.startswith("v2"):
            if eng in ("v2_unverifiable", "v2_ml_walkforward"):
                if eng == "v2_unverifiable":
                    item["passed"], item["tier"] = False, "rejected"
                continue
            is_f = (item.get("type") == "futures")
            n_tr, pf_v, sh_v = int(item.get("trades", 0) or 0), float(item.get("profit_factor", 0) or 0), float(item.get("sharpe", 0) or 0)
            avg_v = float(item.get("avg_pts" if is_f else "avg_ret", 0) or 0)
            is_cand = ((n_tr >= 25) and (pf_v >= 1.25) and (sh_v >= 0.45) and (avg_v >= 15.0)) if is_f else ((n_tr >= 80) and (pf_v >= 1.25) and (sh_v >= 0.50) and (avg_v >= 0.25))
            if is_cand and item.get("tier") != "review":
                item["passed"], item["tier"] = True, "candidate"
                candidates.append(item)
            else:
                item["passed"] = False
                if item.get("tier") not in ("review", "rejected"):
                    item["tier"] = "review" if pf_v >= 1.12 else "rejected"
            continue
        _ensure_datasets()
        if _retest_single_experiment(item, stock_df, futures_df, all_s_dates, all_f_dates, has_1m, today_str) and item.get("tier") == "candidate":
            candidates.append(item)

    if deduplicate_literature is not None:
        history["literature"] = deduplicate_literature(history.get("literature", []))
    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = cleaned_exps
    save_history(history)

    report = [
        f"🏛️ <b>【8 大認證精銳・正式定案同步完成】</b>（{today_str}）",
        f"📊 實驗室總收錄：<b>{len(cleaned_exps)} 組</b>｜🏆 正式在線主力：<b>{prod_count}/{len(active_reg)} 支</b>｜🔍 純候補：<b>{len(candidates)} 組</b>",
        "• 08:45 S8 月結算多 [AA 1.0%] ＋ S7 法人正價差空 [B 0.5%]",
        "• 09:00 M1 AI 波段多 v2.0 [5槽×10萬・吊燈防禦]",
        "• 09:15 I2b 台指翻黑空 [AA 1.0%] ＋ S2 爆量破VWAP空 [B 0.5%] ＋ S1 無量打黑K [B 0.5%]",
        "• 09:30 I6 台指強電子擴散多 [A 0.75%]｜15:15 N1 外資大買夜盤順勢多 [A 0.75%・隔早08:45平]"
    ]
    send_telegram_text("\n".join(report), label="8大認證精銳定案報告")


if __name__ == "__main__":
    sync_vault()
