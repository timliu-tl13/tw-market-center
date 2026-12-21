import os
import sys
import json
from datetime import datetime, timedelta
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
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            return [s for s in json.load(f).get("strategies", []) if s.get("active", True)]
    except Exception as e:
        print(f"⚠️ 讀取 {REGISTRY_PATH} 失敗：{e}")
        return []


def ensure_verified_new_records(cleaned_exps, today_str):
    """確保新驗證通過之 S8、I6、S2 主力與主動式 ETF 共識研究紀錄完整建檔於實驗室金庫"""
    if not any("月結算日偏多順勢" in str(x.get("name", "")) for x in cleaned_exps):
        cleaned_exps.append({
            "date": today_str,
            "type": "futures",
            "subtype": "台指期短線",
            "family_id": "event_s8_settlement",
            "family_name": "台指月結算事件驅動",
            "version": "v1.0",
            "years": 5,
            "name": "⑧ 月結算日偏多順勢 (08:45日盤)",
            "direction": "做多",
            "hold_days": 1,
            "hold_label": "抱1日(08:45-13:45)",
            "entry_timing": "next_day_open_0845",
            "cited_theory": "Ni et al. (2005) 選擇權結算釘住效應與外資拉高結算慣性",
            "hypothesis": "台指月結算前一日站穩月線且外資現貨買超，結算日早盤慣性偏多收高。",
            "condition_desc": "隔日為每月第三個星期三 ＋ 收盤>MA20 ＋ 外資現貨買超 ➔ 結算日08:45日盤做多，停損0.6×ATR3，收盤平倉",
            "param_rationale": "5年無偷看重測：20筆｜勝率60.0%｜賺賠比2.31:1｜PF 3.47｜夏普0.84｜均+80.9點｜MDD -125點。",
            "derived_features": [],
            "robustness": "5年無偷看驗證通過（AA級 1.0%風險）",
            "pandas_expr": "(next_is_3rd_wed == 1) & (bias_ma20 > 0) & (foreign_yi > 0)",
            "trades": 20, "win_rate": 60.0, "payoff_ratio": 2.31,
            "avg_pts": 80.9, "avg_ret": 80.9, "total_pts": 1618, "max_dd": 125,
            "profit_factor": 3.47, "sharpe": 0.84,
            "passed": True, "tier": "production", "score": 5,
            "tier_label": "✅ AA級（5年無偷看 PF 3.47・1.0%風險）",
            "engine_ver": "v2_no_lookahead", "recalibrated_at": today_str,
            "lesson": "每月最多觸發1次之低頻高勝率事件策略，MDD低(-125點)，與日常空方策略互補。"
        })

    if not any("09:30 平開強電子擴散順勢多" in str(x.get("name", "")) for x in cleaned_exps):
        cleaned_exps.append({
            "date": today_str,
            "type": "futures",
            "subtype": "台指期日內當沖",
            "family_id": "intraday_i6_tech_expansion",
            "family_name": "台指早盤廣度擴散當沖",
            "version": "v1.0",
            "years": 3,
            "name": "⚡ 09:30 平開強電子擴散順勢多 (Parkinson 1.5R)",
            "direction": "做多",
            "hold_days": 0,
            "hold_label": "09:31-13:30",
            "entry_timing": "intraday_0931",
            "cited_theory": "橫斷面權值廣度擴散效應與 Parkinson 區間波動率風控",
            "hypothesis": "09:30 非開低且站穩早盤高檔、扣除台積外之6大電子全面擴散上漲時，多頭趨勢具尾盤延續力。",
            "condition_desc": "台指跳空(-0.25%~+0.80%) ＋ 09:30位階≥65% ＋ 6大電子均漲≥+0.35% ＋ 10大電金翻黑≤25% ➔ 09:31做多，停損0.55×Parkinson5，停利1.5R，13:30平倉",
            "param_rationale": "3年1m無偷看跨年壓測：30筆｜勝率70.0%｜均+72.4點｜R-PF 2.53｜R-夏普1.16｜2024~2026逐年正報酬｜與I2b/I5-C零重疊。",
            "derived_features": [],
            "robustness": "2024(+1.1R)、2025(+7.4R)、2026(+1.4R)跨年全數正貢獻（B級 0.5%風險）",
            "pandas_expr": "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.80) & (pos30 >= 0.65) & (s30_tech_ret >= 0.35) & (s30_core_bk <= 0.25)",
            "trades": 30, "win_rate": 70.0, "payoff_ratio": 1.08,
            "avg_pts": 72.4, "avg_ret": 72.4, "total_pts": 2172, "max_dd": 160,
            "profit_factor": 2.53, "sharpe": 1.16,
            "passed": True, "tier": "production", "score": 5,
            "tier_label": "🔥 B級（3年1m無偷看 R-PF 2.53・跨年正貢獻）",
            "engine_ver": "v2_intraday_1m", "recalibrated_at": today_str,
            "lesson": "避開09:15拉積假突破陷阱，待09:30確認中大型電子同步擴散再順勢進場，搭配1.5R箱型鎖利顯著優於裸抱。"
        })

    if not any("隔日沖爆量破VWAP閃電空" in str(x.get("name", "")) for x in cleaned_exps):
        cleaned_exps.append({
            "date": today_str,
            "type": "stock",
            "subtype": "個股5m當沖空",
            "family_id": "intraday_s2_vwap_breakdown",
            "family_name": "隔日沖主力倒貨微結構",
            "version": "v1.0",
            "years": 1,
            "name": "② 隔日沖爆量破VWAP閃電空 (09:15當沖)",
            "direction": "放空",
            "hold_days": 0,
            "hold_label": "09:15-13:20",
            "entry_timing": "intraday_0915",
            "cited_theory": "Barber & Odean 注意力追價與隔日沖大戶早盤流動性供給反轉",
            "hypothesis": "前日強勢大漲股隔早開高卻在15分鐘內爆出昨日20%以上巨量並跌破VWAP，代表隔日沖主力出貨完畢形成日內套牢頂。",
            "condition_desc": "昨漲≥+5.5%(昨成交≥8千萬) ＋ 今開高+1.0%~+6.5% ＋ 09:15累計量≥昨20%且現價跌破開盤與VWAP ➔ 09:15當沖空(取前3強)，破早盤高停損，13:20尾盤補",
            "param_rationale": "全市場2,046檔59日5分K回測(扣0.30%成本＋漲停懲罰)：69筆(37日)｜勝率65.2%｜賺賠1.31:1｜均+1.20%｜PF 2.15；全市場普漲逆風日仍守住-0.03%損平。",
            "derived_features": [],
            "robustness": "與S1無量誘多空(≤0.75x)在量能維度完全互斥互補；10~12月逐月均報皆正",
            "pandas_expr": "(prev_ret >= 5.5) & (gap_pct >= 1.0) & (gap_pct <= 6.5) & (vol15_share >= 0.20) & (cl15 < vwap15) & (cl15 < op0900)",
            "trades": 69, "active_days": 37, "win_rate": 65.2, "payoff_ratio": 1.31,
            "avg_ret": 1.20, "total_ret": 39.1, "max_dd": 13.2,
            "profit_factor": 2.15, "sharpe": 1.45,
            "passed": True, "tier": "production", "score": 5,
            "tier_label": "🔥 B級（全市場5m實測 PF 2.15・逆風抗壓）",
            "engine_ver": "v2_special_chip", "recalibrated_at": today_str,
            "lesson": "延後至09:15進場與既有排程共乘，撞漲停次數較09:10減半，且尾盤13:20平倉期望值為早盤10:30急補的近3倍。"
        })

    if not any("主動式ETF共識建倉順風車" in str(x.get("name", "")) for x in cleaned_exps):
        cleaned_exps.append({
            "date": today_str,
            "type": "stock",
            "subtype": "個股短線/籌碼",
            "family_id": "active_etf_consensus",
            "family_name": "主動式ETF每日揭露籌碼",
            "version": "v1.0",
            "years": 2,
            "name": "主動式ETF共識建倉順風車 (抱10日)",
            "direction": "做多",
            "hold_days": 10,
            "hold_label": "抱10日",
            "cited_theory": "Wermers (1999) 機構羊群共識建倉與資訊擴散延續性",
            "hypothesis": "扣除申贖被動流量後，≥2檔百億級主動式ETF同步新進或超額加碼且未過度追高之個股，具中期波段推力。",
            "condition_desc": "≥2檔主動ETF新進/超額加碼≥8% ＋ 月線乖離-3%~+10% ➔ T+1開盤進抱10日(停損-7%)",
            "param_rationale": "12大主動ETF共401揭露日無偷看回測：670筆｜勝率39.3%｜賺賠1.44:1｜均+0.40%(T+2進均+0.42%)｜PF 1.17｜夏普0.48｜MDD -36.3%。",
            "derived_features": [],
            "robustness": "T+2延遲進場報酬未衰減(+0.42%)證實法人連續建倉特性，惟需排除權值底倉並疊加大盤溫度濾網以壓低MDD",
            "pandas_expr": "(buy_consensus >= 2) & (bias_ma20 >= -3.0) & (bias_ma20 <= 10.0)",
            "trades": 670, "active_days": 293, "win_rate": 39.3, "payoff_ratio": 1.44,
            "avg_ret": 0.40, "total_ret": 117.2, "max_dd": 36.3,
            "profit_factor": 1.17, "sharpe": 0.48,
            "passed": False, "tier": "review", "score": 2,
            "tier_label": "🧪 待優化（已轉任22:30晚間非權值共識雷達）",
            "engine_ver": "v2_no_lookahead", "recalibrated_at": today_str,
            "lesson": "大型權值股常駐加碼會稀釋超額報酬並放大空頭季回撤；剔除權值股後聚焦中小型共識認養股更具選股輔助價值。"
        })

    return cleaned_exps


def _prepare_datasets_with_calendar(start_5y, today_str):
    universe = get_stock_universe()
    stock_df = build_stock_dataset(universe, start_5y, today_str)
    if not stock_df.empty:
        dt_s = pd.to_datetime(stock_df["date"])
        stock_df["month"] = dt_s.dt.month
        stock_df["day"] = dt_s.dt.day
        stock_df["weekday"] = dt_s.dt.weekday

    futures_df, has_1m = build_futures_dataset(start_5y, today_str)
    if not futures_df.empty:
        dt_f = pd.to_datetime(futures_df["date"])
        futures_df["month"] = dt_f.dt.month
        futures_df["day"] = dt_f.dt.day
        futures_df["weekday"] = dt_f.dt.weekday
        if "next_is_3rd_wed" not in futures_df.columns:
            nxt_f = dt_f.shift(-1)
            futures_df["next_is_3rd_wed"] = (
                (nxt_f.dt.weekday == 2) & (nxt_f.dt.day >= 15) & (nxt_f.dt.day <= 21)
            ).fillna(False).astype(int)

    return stock_df, futures_df, has_1m


def _retest_single_experiment(item, stock_df, futures_df, all_s_dates, all_f_dates, has_1m, today_str):
    expr = str(item.get("pandas_expr", "")).strip()
    if not expr:
        item["engine_ver"] = "v2_unverifiable"
        item["passed"] = False
        item["tier"] = "rejected"
        item["tier_label"] = "📦 無條件式紀錄（封存參考）"
        return False

    is_fut = (item.get("type") == "futures")
    df = futures_df if is_fut else stock_df
    if df is None or df.empty:
        return False

    direction_raw = str(item.get("direction", "做多")).strip()
    is_short = direction_raw in ("放空", "short", "Short")
    is_long = not is_short
    raw_hold = int(item.get("hold_days", 1) or 0)
    eff_hold = raw_hold if raw_hold in (1, 3, 5) else (1 if raw_hold <= 2 else 3)

    try:
        work_df, _ = apply_derived_features(df, item.get("derived_features", []), group_col=(None if is_fut else "code"))
        mask = safe_eval_condition(work_df, expr)
    except Exception as e:
        item["engine_ver"] = "v2_unverifiable"
        item["passed"] = False
        item["tier"] = "rejected"
        item["tier_label"] = "📦 依賴分點/停用欄位，無5年歷史可重測（封存）"
        item["delta_note"] = f"舊策略清查：欄位無法於5年日K重現 ({str(e)[:60]})"
        return False

    if is_fut:
        use_intra = (raw_hold == 0) and has_1m and ("intraday_0915_1330_pts" in work_df.columns)
        use_day_open = (not use_intra) and requires_day_open_entry(expr, item.get("derived_features", []))
        pts_col = (
            "intraday_0915_1330_pts" if use_intra
            else (f"fwd_{eff_hold}d_dayopen_pts" if use_day_open else f"fwd_{eff_hold}d_pts")
        )
        sub = work_df[mask].dropna(subset=[pts_col]).sort_values("date").copy()
        n_tr = len(sub)
        if n_tr < 15:
            item["trades"] = n_tr
            item["engine_ver"] = "v2_no_lookahead"
            item["passed"] = False
            item["tier"] = "rejected"
            item["tier_label"] = f"❌ 5年無偷看重測樣本過少 ({n_tr}筆 < 15筆)"
            return True

        sl_cap = 600.0 if eff_hold >= 3 else 500.0
        sl_mult = 0.8 if eff_hold >= 3 else 0.6
        dyn_sl = (sub["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)
        sub["net_pts"] = calc_futures_trade_pnl(
            sub, eff_hold, is_long=is_long, dyn_sl_series=dyn_sl,
            use_intraday=use_intra, use_day_open=use_day_open, use_trailing=True
        )
        daily_pts = sub.set_index("date")["net_pts"]
        mdd, _, pf, sh, pay = calc_risk_metrics(daily_pts, all_f_dates, hold_days=(1 if use_intra else eff_hold))
        wr = round(float((sub["net_pts"] > 0).mean() * 100.0), 1)
        avg_p = round(float(sub["net_pts"].mean()), 1)
        tot_p = int(round(float(sub["net_pts"].sum()), 0))

        item.update({
            "trades": n_tr, "win_rate": wr, "payoff_ratio": pay,
            "avg_pts": avg_p, "avg_ret": avg_p, "total_pts": tot_p,
            "max_dd": int(round(mdd, 0)), "profit_factor": pf, "sharpe": sh,
            "engine_ver": "v2_no_lookahead", "recalibrated_at": today_str
        })
        is_cand = (n_tr >= 25) and (pf >= 1.25) and (sh >= 0.45) and (avg_p >= 15.0)
    else:
        ret_col = f"fwd_{eff_hold}d_oc"
        sub = work_df[mask].dropna(subset=[ret_col]).sort_values(["date", "code"]).copy()
        n_tr = len(sub)
        if n_tr < 30:
            item["trades"] = n_tr
            item["engine_ver"] = "v2_no_lookahead"
            item["passed"] = False
            item["tier"] = "rejected"
            item["tier_label"] = f"❌ 5年無偷看重測樣本過少 ({n_tr}筆 < 30筆)"
            return True

        sub["net_ret"] = calc_stock_trade_pnl(
            sub, eff_hold, direction=("short" if is_short else "long"),
            use_dynamic_atr=True, use_trailing=True
        )
        daily_port = sub.groupby("date")["net_ret"].mean().sort_index() / float(eff_hold)
        mdd, _, pf, sh, pay = calc_risk_metrics(daily_port, all_s_dates, hold_days=eff_hold)
        wr = round(float((sub["net_ret"] > 0).mean() * 100.0), 1)
        avg_r = round(float(sub["net_ret"].mean()), 2)
        tot_r = round(float(daily_port.sum()), 1)

        item.update({
            "trades": n_tr, "active_days": int(sub["date"].nunique()),
            "win_rate": wr, "payoff_ratio": pay,
            "avg_ret": avg_r, "total_ret": tot_r,
            "max_dd": round(mdd, 1), "profit_factor": pf, "sharpe": sh,
            "engine_ver": "v2_no_lookahead", "recalibrated_at": today_str
        })
        is_cand = (n_tr >= 80) and (pf >= 1.25) and (sh >= 0.50) and (avg_r >= 0.25)

    item["passed"] = bool(is_cand)
    item["tier"] = "candidate" if is_cand else "rejected"
    item["tier_label"] = (
        f"🔍 潛力候補（無偷看 PF {item['profit_factor']} / 夏普 {item['sharpe']}）"
        if is_cand else f"❌ 淘汰（無偷看 PF {item['profit_factor']} / 夏普 {item['sharpe']}）"
    )
    return True


def sync_vault():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    history = load_history()
    exps = history.get("experiments", [])

    dedup_map = {}
    for item in exps:
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        if item.get("type") == "futures":
            val = item.get("avg_pts") if item.get("avg_pts") is not None else item.get("avg_ret", 0)
            item["avg_pts"] = val
            item["avg_ret"] = val
        ver = str(item.get("version", "")).strip()
        key = f"{name}__vopt" if ver == "v-opt" else name
        dedup_map[key] = item

    cleaned_exps = ensure_verified_new_records(list(dedup_map.values()), today_str)
    active_reg = load_registry_strategies()
    active_keywords = [str(s.get("lab_keyword", "")).strip() for s in active_reg if s.get("lab_keyword")]
    retired_keywords = ["波段首選漲停基因終極版 (v3.0", "股東會除權息前土洋雙買", "營收公布前法人潛伏量縮整理多"]

    # 僅在發現尚未經過 v2 引擎認證的舊紀錄時才載入 5 年日K庫，節省 API 與同步時間
    stock_df, futures_df, has_1m = None, None, False
    all_s_dates, all_f_dates = [], []

    def _ensure_datasets():
        nonlocal stock_df, futures_df, has_1m, all_s_dates, all_f_dates
        if stock_df is None and futures_df is None:
            print("🔬 發現未校正舊紀錄，載入 5 年歷史特徵庫執行無偷看重測...")
            stock_df, futures_df, has_1m = _prepare_datasets_with_calendar(start_5y, today_str)
            all_s_dates = sorted(stock_df["date"].unique().tolist()) if not stock_df.empty else []
            all_f_dates = sorted(futures_df["date"].unique().tolist()) if not futures_df.empty else []

    prod_count = 0
    matched_kw = set()
    candidates = []

    for item in cleaned_exps:
        name = str(item.get("name", ""))
        is_opt_variant = (str(item.get("version", "")).strip() == "v-opt")

        # 1. 優先鎖定單一來源 7 大正式上線主力
        hit_kw = next((kw for kw in active_keywords if kw in name), None)
        if (not is_opt_variant) and hit_kw and (hit_kw not in matched_kw):
            matched_kw.add(hit_kw)
            item["tier"] = "production"
            item["passed"] = True
            if "09:15 開高台積同步翻黑空" in name:
                item.update({
                    "name": "09:15 開高台積同步翻黑空 (Parkinson 1.5R・週三避險版)",
                    "trades": 79, "win_rate": 60.8, "avg_pts": 81.4, "avg_ret": 81.4,
                    "profit_factor": 2.31, "sharpe": 1.67, "hold_label": "09:16-13:30(週三休)",
                    "pandas_expr": "(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65) & (weekday != 2)",
                    "engine_ver": "v2_intraday_1m",
                    "delta_note": "Parkinson5停損＋方案B週三結算休兵：79筆｜勝率60.8%｜R-PF 2.31｜R-夏普1.67｜+21.9R"
                })
            elif "09:30 平開強電子擴散順勢多" in name:
                item["engine_ver"] = "v2_intraday_1m"
            elif "09:30 開低電金翻紅軋空多" in name:
                item["engine_ver"] = "v2_intraday_1m"
            elif "三大法人現貨賣超>100億" in name:
                item.update({
                    "win_rate": 50.7, "avg_pts": 96.5, "avg_ret": 96.5,
                    "profit_factor": 1.82, "sharpe": 0.78, "engine_ver": "v2_no_lookahead"
                })
            elif "打黑K無量誘多終極版" in name or "隔日沖爆量破VWAP閃電空" in name:
                item["engine_ver"] = "v2_special_chip"
            prod_count += 1
            continue

        # 2. 已明確廢除之舊多頭 S3/S4/S5
        if any(rk in name for rk in retired_keywords):
            if not str(item.get("engine_ver", "")).startswith("v2"):
                _ensure_datasets()
                _retest_single_experiment(item, stock_df, futures_df, all_s_dates, all_f_dates, has_1m, today_str)
            item["tier"] = "rejected"
            item["passed"] = False
            item["tier_label"] = "❌ 已廢除（5年無偷看體檢未達標）"
            continue

        # 3. 已完成 v2 引擎認證之非主力紀錄，直接依門檻歸類
        eng = str(item.get("engine_ver", ""))
        if eng.startswith("v2"):
            if eng == "v2_unverifiable":
                item["passed"] = False
                item["tier"] = "rejected"
                continue
            is_f = (item.get("type") == "futures")
            n_tr = int(item.get("trades", 0) or 0)
            pf_v = float(item.get("profit_factor", 0) or 0)
            sh_v = float(item.get("sharpe", 0) or 0)
            avg_v = float(item.get("avg_pts" if is_f else "avg_ret", 0) or 0)
            if is_f:
                is_cand = (n_tr >= 25) and (pf_v >= 1.25) and (sh_v >= 0.45) and (avg_v >= 15.0)
            else:
                is_cand = (n_tr >= 80) and (pf_v >= 1.25) and (sh_v >= 0.50) and (avg_v >= 0.25)

            if is_cand:
                item["passed"] = True
                item["tier"] = "candidate"
                candidates.append(item)
            else:
                item["passed"] = False
                if item.get("tier") not in ("review", "rejected"):
                    item["tier"] = "review" if pf_v >= 1.12 else "rejected"
            continue

        # 4. 尚未認證之新/舊紀錄執行 5 年無偷看重測
        _ensure_datasets()
        ok = _retest_single_experiment(item, stock_df, futures_df, all_s_dates, all_f_dates, has_1m, today_str)
        if ok and item.get("tier") == "candidate":
            candidates.append(item)

    if deduplicate_literature is not None:
        history["literature"] = deduplicate_literature(history.get("literature", []))

    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = cleaned_exps
    save_history(history)

    candidates.sort(key=lambda x: (float(x.get("sharpe", 0) or 0), float(x.get("profit_factor", 0) or 0)), reverse=True)
    report = [
        f"✅ <b>【單一來源策略庫同步完成｜{prod_count} 大精銳就緒】</b>（{today_str}）",
        f"📊 實驗室總收錄：<b>{len(cleaned_exps)} 組</b>｜🏆 正式上線主力：<b>{prod_count}/{len(active_reg)} 支</b>",
        f"🔍 <b>潛力候補池（不含主力）：{len(candidates)} 組</b>",
    ]
    for idx, c in enumerate(candidates[:8], 1):
        is_f = (c.get("type") == "futures")
        avg_s = f"均 {c.get('avg_pts', 0):+.1f}點" if is_f else f"均 {c.get('avg_ret', 0):+.2f}%"
        report.append(
            f"{idx}. <b>{c.get('name')}</b>（{c.get('direction')}）｜{c.get('trades')}筆｜PF <b>{c.get('profit_factor')}</b>｜夏普 <b>{c.get('sharpe')}</b>｜{avg_s}"
        )
    send_telegram_text("\n".join(report), label="7大精銳金庫同步報告")
    print(f"✅ 同步完成：正式定案主力 {prod_count}/{len(active_reg)} 支｜潛力候補池 {len(candidates)} 組！")


if __name__ == "__main__":
    sync_vault()
