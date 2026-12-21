import re
import math
import numpy as np
import pandas as pd


def calc_hurst_exponent(close_series, lags=(2, 4, 8, 12, 16)):
    """
    計算對數價格之廣義赫斯特指數 H（嚴格僅使用歷史序列，不偷看未來）：
      - H > 0.55：趨勢延續性強（適合裸抱讓利潤奔跑）
      - 0.45 <= H <= 0.55：隨機漫步中性盤
      - H < 0.45：均值回歸震盪盤（適合箱型 1.5R 停利落袋）
    """
    arr = np.asarray(close_series, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    max_lag = max(lags)
    if len(arr) < max_lag + 10:
        return 0.50

    log_p = np.log(arr)
    valid_lags = []
    taus = []
    for lag in lags:
        diff = log_p[lag:] - log_p[:-lag]
        if len(diff) < 5:
            continue
        rms = float(np.sqrt(np.mean(diff ** 2)))
        if rms > 1e-12:
            valid_lags.append(lag)
            taus.append(rms)

    if len(valid_lags) < 3:
        return 0.50

    slope, _ = np.polyfit(np.log(valid_lags), np.log(taus), 1)
    return round(float(np.clip(slope, 0.05, 0.95)), 3)


def calc_parkinson_range_pts(high_series, low_series, close_series, window=5):
    """
    計算帕金森波動率 (Parkinson Volatility) 並換算為等價日盤預期振幅點數：
      sigma_P = sqrt( (1 / (4 * N * ln(2))) * sum( (ln(H/L))^2 ) )
      布朗運動下預期日振幅 E[H - L] ≈ sqrt(8 / pi) * sigma_P * Close ≈ 1.5958 * sigma_P * Close
    統計效率約為收盤標準差的 5 倍，且對極端跳空雜訊比單純 ATR3 更平滑。
    """
    h = np.asarray(high_series, dtype=float)
    l = np.asarray(low_series, dtype=float)
    c = np.asarray(close_series, dtype=float)
    if len(h) < window or len(l) < window or len(c) < window:
        return None

    h_w = h[-window:]
    l_w = l[-window:]
    valid = (h_w > 0) & (l_w > 0) & (h_w >= l_w)
    if valid.sum() < max(2, window // 2):
        return None

    log_hl_sq = (np.log(h_w[valid] / l_w[valid])) ** 2
    sigma_p = math.sqrt(float(np.mean(log_hl_sq)) / (4.0 * math.log(2.0)))
    ref_close = float(c[-1])
    if ref_close <= 0:
        return None
    expected_range_pts = sigma_p * ref_close * math.sqrt(8.0 / math.pi)
    return round(float(expected_range_pts), 1)


def evaluate_bounded_risk_gate(
    sl_pts,
    equity_ntd=1_000_000,
    risk_pct=0.010,
    point_value=10,
    max_lots=15,
    max_overrun_ratio=1.30
):
    """
    有界風控審查閘門（只輸出 TAKE / SMALLER / SKIP，絕不放寬停損或凹單加碼）：
      - 預算足夠打 ≥1 口：依預算精算口數並回傳 TAKE
      - 單口風險介於 1.0x ~ max_overrun_ratio (預設1.30x)：回傳 SMALLER（警示輕倉 1 口）
      - 單口風險 > max_overrun_ratio（如高波動期 I5-C 單口超預算 70%）：強制 SKIP 否決進場
    """
    budget_ntd = int(round(equity_ntd * risk_pct))
    sl_val = max(float(sl_pts), 1.0)
    one_lot_risk = int(round(sl_val * point_value))

    if one_lot_risk <= budget_ntd:
        lots = max(1, min(max_lots, int(budget_ntd // one_lot_risk)))
        actual_risk = lots * one_lot_risk
        return {
            "decision": "TAKE",
            "lots": lots,
            "budget_ntd": budget_ntd,
            "actual_risk_ntd": actual_risk,
            "overrun_ratio": round(actual_risk / max(budget_ntd, 1), 2),
            "reason": f"✅ TAKE（風險 {actual_risk:,}元 ≤ 預算 {budget_ntd:,}元）"
        }

    overrun = round(one_lot_risk / max(budget_ntd, 1), 2)
    if overrun <= max_overrun_ratio:
        return {
            "decision": "SMALLER",
            "lots": 1,
            "budget_ntd": budget_ntd,
            "actual_risk_ntd": one_lot_risk,
            "overrun_ratio": overrun,
            "reason": f"⚠️ SMALLER（1口微台風險 {one_lot_risk:,}元，小幅超出預算 {overrun:.2f}x）"
        }

    return {
        "decision": "SKIP",
        "lots": 0,
        "budget_ntd": budget_ntd,
        "actual_risk_ntd": one_lot_risk,
        "overrun_ratio": overrun,
        "reason": f"🛑 SKIP 否決（高波動下 1 口風險 {one_lot_risk:,}元 達預算 {overrun:.2f}x > {max_overrun_ratio:.2f}x 上限）"
    }


def deduplicate_literature(lit_list):
    """對經典理論導讀清單依標準化標題去重複，保留最新且內容最完整版本"""
    if not isinstance(lit_list, list):
        return []
    seen = {}
    order = []
    for item in lit_list:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        norm_key = re.sub(r"[\s\(\)（）\-_:：·・,，\.。]", "", title).lower()
        # 若標題前 14 字高度重合也視為重複篇目
        short_key = norm_key[:14] if len(norm_key) >= 14 else norm_key
        if short_key not in seen:
            seen[short_key] = item
            order.append(short_key)
        else:
            # 保留筆記字數較長者
            old_len = len(str(seen[short_key].get("tw_application", ""))) + len(str(seen[short_key].get("core_insight", "")))
            new_len = len(str(item.get("tw_application", ""))) + len(str(item.get("core_insight", "")))
            if new_len > old_len:
                seen[short_key] = item
    return [seen[k] for k in order]


def build_antipattern_memory(history_dict, max_items=12):
    """
    從已淘汰策略自動提煉「失敗因子墓誌銘 (Dead-End Registry)」供每晚 23:00 AI 實驗室避坑：
    回傳精簡文字區塊，明確列出已證偽的方向、常見失敗表達式特徵與平均表現。
    """
    exps = history_dict.get("experiments", []) if isinstance(history_dict, dict) else []
    rejected = [
        x for x in exps
        if (x.get("tier") == "rejected" or (not x.get("passed") and float(x.get("profit_factor", 1.0) or 1.0) < 1.15))
        and str(x.get("engine_ver", "")).startswith("v2")
    ]
    if not rejected:
        return "（尚無 v2 無偷看淘汰紀錄）"

    # 依嚴重度排序（樣本夠多但 PF/夏普最差者優先列入禁區）
    rejected_sorted = sorted(
        rejected,
        key=lambda x: (float(x.get("profit_factor", 1.0) or 1.0), float(x.get("sharpe", 0.0) or 0.0))
    )[:max_items]

    lines = ["【已證偽失敗因子墓誌銘（嚴禁重複提出相同邏輯或僅微調數字）】："]
    for idx, r in enumerate(rejected_sorted, 1):
        typ = "台指期" if r.get("type") == "futures" else "個股"
        lines.append(
            f"{idx}. [{typ}/{r.get('direction', '')}] {r.get('name', '')} "
            f"➔ 失敗數據：{r.get('trades', 0)}筆 / 勝率{r.get('win_rate', 0)}% / PF {r.get('profit_factor', '-')} / 夏普 {r.get('sharpe', '-')}"
            f"｜條件：`{str(r.get('pandas_expr', ''))[:95]}`"
        )
    return "\n".join(lines)
