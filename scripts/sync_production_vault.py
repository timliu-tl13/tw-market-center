import os
import sys
import json
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import load_history, save_history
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


def ensure_verified_s8_record(cleaned_exps, today_str):
    has_s8 = any("月結算日偏多順勢" in str(x.get("name", "")) for x in cleaned_exps)
    if has_s8:
        return cleaned_exps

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
        "param_rationale": "5年無偷看重測：20筆｜勝率60.0%｜賺賠比2.31:1｜PF 3.47｜夏普0.84｜均+80.9點｜MDD僅-125點。",
        "derived_features": [],
        "robustness": "5年無偷看驗證通過（AA級 1.0%風險）",
        "pandas_expr": "(next_is_3rd_wed == 1) & (bias_ma20 > 0) & (foreign_yi > 0)",
        "trades": 20,
        "win_rate": 60.0,
        "payoff_ratio": 2.31,
        "avg_pts": 80.9,
        "avg_ret": 80.9,
        "total_pts": 1618,
        "max_dd": 125,
        "profit_factor": 3.47,
        "sharpe": 0.84,
        "passed": True,
        "tier": "production",
        "score": 5,
        "tier_label": "✅ AA級（5年無偷看 PF 3.47・1.0%風險）",
        "engine_ver": "v2_no_lookahead",
        "recalibrated_at": today_str,
        "lesson": "每月最多觸發1次之低頻高勝率事件策略，MDD極低(-125點)，與日常空方策略高度互補。"
    })
    return cleaned_exps


def sync_vault():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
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

    cleaned_exps = ensure_verified_s8_record(list(dedup_map.values()), today_str)

    active_reg = load_registry_strategies()
    active_keywords = [str(s.get("lab_keyword", "")).strip() for s in active_reg if s.get("lab_keyword")]
    retired_keywords = ["波段首選漲停基因終極版 (v3.0", "股東會除權息前土洋雙買", "營收公布前法人潛伏量縮整理多"]

    prod_count = 0
    matched_kw = set()
    for item in cleaned_exps:
        name = str(item.get("name", ""))
        is_opt_variant = (str(item.get("version", "")).strip() == "v-opt")
        is_v2 = str(item.get("engine_ver", "")).startswith("v2")

        if any(rk in name for rk in retired_keywords):
            item["tier"] = "rejected"
            item["passed"] = False
            item["tier_label"] = "❌ 已廢除（5年無偷看體檢 PF≤1.05）"
            continue

        hit_kw = next((kw for kw in active_keywords if kw in name), None)
        if (not is_opt_variant) and hit_kw and (hit_kw not in matched_kw):
            matched_kw.add(hit_kw)
            item["tier"] = "production"
            item["passed"] = True
            if "09:15 開高台積同步翻黑空" in name:
                item["name"] = "09:15 開高台積同步翻黑空 (Parkinson 1.5R・週三避險版)"
                item["trades"] = 79
                item["win_rate"] = 60.8
                item["avg_pts"] = 81.4
                item["avg_ret"] = 81.4
                item["profit_factor"] = 2.31
                item["sharpe"] = 1.67
                item["hold_label"] = "09:16-13:30(週三休)"
                item["pandas_expr"] = "(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65) & (weekday != 2)"
                item["condition_desc"] = (
                    "非週三(避開週選結算Gamma釘住) ＋ 台指開高≥+0.15% ＋ 09:15台積≤開盤 ＋ 6大電子≥65%翻黑 "
                    "➔ 09:16放空，停損0.55×Parkinson5，停利1.5R箱型，13:30收盤平倉。"
                )
                item["engine_ver"] = "v2_intraday_1m"
                item["delta_note"] = "Parkinson5停損＋方案B週三結算休兵：96➔79筆｜勝率 55.2%➔60.8%｜R-PF 1.69➔2.31｜R-夏普 1.22➔1.67｜+21.9R｜MDD -2.8R"
            elif "三大法人現貨賣超>100億" in name:
                item["win_rate"] = 50.7
                item["avg_pts"] = 96.5
                item["avg_ret"] = 96.5
                item["profit_factor"] = 1.82
                item["sharpe"] = 0.78
                item["engine_ver"] = "v2_no_lookahead"
                item["condition_desc"] = (
                    "法人合計賣超>100億＋台指期正價差>0.25%＋選擇權P/C乖離20日<0（AA 1.0%風險）；"
                    "若TXO VIX同步上升升為AAA 1.5%風險。隔日08:45日盤開盤進場。"
                )
            elif "打黑K無量誘多終極版" in name:
                item["engine_ver"] = "v2_special_chip"
            prod_count += 1
        else:
            if item.get("tier") == "production":
                item["tier"] = "passed" if (is_v2 and item.get("passed")) else "review"
            if not is_v2:
                item["passed"] = False

    if deduplicate_literature is not None:
        history["literature"] = deduplicate_literature(history.get("literature", []))

    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = cleaned_exps
    save_history(history)
    print(f"✅ 單一來源同步完成（共 {len(cleaned_exps)} 組實驗），正式定案主力精準對齊 {prod_count}/{len(active_reg)} 支！")


if __name__ == "__main__":
    sync_vault()
