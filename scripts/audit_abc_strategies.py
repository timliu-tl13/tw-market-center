import os
import json
import re
import warnings
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 直接沿用 daily_alpha_lab.py 的資料組裝與安全沙盒
from daily_alpha_lab import (
    INTERNAL_HISTORY_PATH,
    build_stock_dataset,
    build_futures_dataset,
    get_stock_universe,
    apply_derived_features,
    safe_eval_condition,
    calc_risk_metrics,
)

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

OUT_JSON_PATH = "public/audit_abc_report.json"

TARGETS = {
    "A": {"keyword": "資本約束流動性斷層波段空", "type": "futures", "hold_days": 5, "dir": "short"},
    "B": {"keyword": "限價簿斷層開高誘多短空", "type": "futures", "hold_days": 1, "dir": "short"},
    "C": {"keyword": "漲停基因投信鎖碼噴發策", "type": "stock", "hold_days": 5, "dir": "long"},
}

FUT_COSTS_PTS = [4.0, 10.0, 20.0]   # 基準 / 常態滑價 / 高振幅極端滑價
STOCK_COST_PCT = 0.50               # 個股來回成本 0.50%
MAX_SLOTS_C = 5                     # 個股 C 最多同時持有 5 檔（單檔 20%）


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=20)
    except Exception as e:
        print(f"⚠️ Telegram 發送異常: {e}")


def load_target_strategy(history_exps, keyword):
    for exp in reversed(history_exps):
        if keyword in str(exp.get("name", "")) and exp.get("pandas_expr"):
            return exp
    return None


def calc_pf_pct(series_pct):
    s = pd.Series(series_pct).dropna()
    if s.empty:
        return 0.0, 0.0, 0.0
    wins = s[s > 0].sum()
    losses = abs(s[s < 0].sum())
    pf = round(float(wins / losses), 2) if losses > 0 else (9.99 if wins > 0 else 0.0)
    wr = round(float((s > 0).mean() * 100.0), 1)
    avg = round(float(s.mean()), 2)
    return wr, pf, avg


def replace_abs_thresholds_with_rolling_q(df, expr, is_futures=True):
    """關卡 3：將常見寫死金額門檻替換成近 60 日滾動百分位數"""
    d = df.copy()
    new_expr = expr

    if is_futures:
        if "foreign_3d_yi" in d.columns:
            d["f3d_q25"] = d["foreign_3d_yi"].rolling(60).quantile(0.25)
            new_expr = re.sub(r"foreign_3d_yi\s*<\s*-?\d+(?:\.\d+)?", "foreign_3d_yi < f3d_q25", new_expr)
        if "foreign_yi" in d.columns:
            d["f1d_q25"] = d["foreign_yi"].rolling(60).quantile(0.25)
            new_expr = re.sub(r"foreign_yi\s*<\s*-?\d+(?:\.\d+)?", "foreign_yi < f1d_q25", new_expr)
    else:
        if "trust_lots" in d.columns:
            d["t_q70"] = d.groupby("code")["trust_lots"].transform(lambda s: s.rolling(60).quantile(0.70))
            new_expr = re.sub(r"trust_lots\s*>\s*\d+(?:\.\d+)?", "trust_lots > t_q70", new_expr)
        if "trust_3d_lots" in d.columns:
            d["t3_q70"] = d.groupby("code")["trust_3d_lots"].transform(lambda s: s.rolling(60).quantile(0.70))
            new_expr = re.sub(r"trust_3d_lots\s*>\s*\d+(?:\.\d+)?", "trust_3d_lots > t3_q70", new_expr)

    return d, new_expr


def audit_futures_one(key, cfg, exp, futures_df):
    expr = exp["pandas_expr"]
    derived = exp.get("derived_features", [])
    work_df, _ = apply_derived_features(futures_df, derived, group_col=None)
    mask = safe_eval_condition(work_df, expr)

    hold_days = int(exp.get("hold_days", cfg["hold_days"]))
    pts_col = f"fwd_{hold_days}d_pts"
    trades = work_df[mask].dropna(subset=[pts_col, "next_open"]).sort_values("date").copy()
    if trades.empty:
        return {"key": key, "name": exp["name"], "error": "無有效樣本"}, set()

    is_short = cfg["dir"] == "short"
    sl_cap = 600.0 if hold_days >= 3 else 500.0
    sl_mult = 0.8 if hold_days >= 3 else 0.6
    dyn_sl_pts = (trades["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)

    # 關卡 2：三檔成本壓力測試（換算百分比報酬）
    cost_results = {}
    for cost in FUT_COSTS_PTS:
        raw_pts = (-trades[pts_col] if is_short else trades[pts_col]) - cost
        net_pts = np.maximum(raw_pts, -dyn_sl_pts - cost)
        net_pct = (net_pts / trades["next_open"]) * 100.0
        wr, pf, avg_pct = calc_pf_pct(net_pct)
        cost_results[f"cost_{int(cost)}pt"] = {
            "trades": int(len(trades)),
            "wr": wr,
            "pf": pf,
            "avg_pct": avg_pct,
            "avg_pts": round(float(net_pts.mean()), 1),
        }

    # 關卡 1：以 10 點常態成本 + 百分比報酬逐年拆解
    raw_pts_10 = (-trades[pts_col] if is_short else trades[pts_col]) - 10.0
    net_pts_10 = np.maximum(raw_pts_10, -dyn_sl_pts - 10.0)
    trades["net_pct_10"] = (net_pts_10 / trades["next_open"]) * 100.0
    trades["year"] = trades["date"].astype(str).str.slice(0, 4)

    yearly = {}
    pf_gt_12_years = 0
    for yr, grp in trades.groupby("year"):
        wr, pf, avg_pct = calc_pf_pct(grp["net_pct_10"])
        yearly[yr] = {"trades": int(len(grp)), "wr": wr, "pf": pf, "avg_pct": avg_pct}
        if yr in ("2022", "2023", "2024", "2025") and pf > 1.2:
            pf_gt_12_years += 1

    pre_2026 = trades[trades["year"] != "2026"]["net_pct_10"]
    pre_wr, pre_pf, pre_avg = calc_pf_pct(pre_2026)

    # 關卡 3：去絕對金額門檻測試
    q_df, q_expr = replace_abs_thresholds_with_rolling_q(work_df, expr, is_futures=True)
    q_test = {"changed": q_expr != expr, "new_expr": q_expr}
    if q_expr != expr:
        qm = safe_eval_condition(q_df, q_expr)
        qt = q_df[qm].dropna(subset=[pts_col, "next_open"]).copy()
        if not qt.empty:
            q_sl = (qt["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)
            q_raw = (-qt[pts_col] if is_short else qt[pts_col]) - 10.0
            q_net_pct = (np.maximum(q_raw, -q_sl - 10.0) / qt["next_open"]) * 100.0
            qwr, qpf, qavg = calc_pf_pct(q_net_pct)
            q_test.update({"trades": int(len(qt)), "wr": qwr, "pf": qpf, "avg_pct": qavg})

    pass_1 = (pf_gt_12_years >= 3) and (pre_avg > 0)
    pass_2 = cost_results["cost_10pt"]["pf"] >= 1.30
    base_pf = cost_results["cost_10pt"]["pf"]
    pass_3 = (not q_test["changed"]) or (q_test.get("pf", 0) >= base_pf * 0.75)

    return {
        "key": key,
        "name": exp["name"],
        "expr": expr,
        "cost_stress": cost_results,
        "yearly_10pt_pct": yearly,
        "pre_2026_10pt": {"trades": int(len(pre_2026)), "wr": pre_wr, "pf": pre_pf, "avg_pct": pre_avg},
        "rolling_q_test": q_test,
        "checks": {
            "pass_yearly_no_2026": bool(pass_1),
            "pass_cost_10pt_pf130": bool(pass_2),
            "pass_rolling_q": bool(pass_3),
        },
    }, set(trades["date"].astype(str).tolist())


def audit_stock_c(exp, stock_df):
    expr = exp["pandas_expr"]
    derived = exp.get("derived_features", [])
    work_df, _ = apply_derived_features(stock_df, derived, group_col="code")
    mask = safe_eval_condition(work_df, expr)

    hold_days = int(exp.get("hold_days", 5))
    ret_col = f"fwd_{hold_days}d_oc"
    trades = work_df[mask].dropna(subset=[ret_col]).sort_values(["date", "code"]).copy()
    if trades.empty:
        return {"key": "C", "name": exp["name"], "error": "無有效樣本"}

    # 無截斷、足額扣除 0.50% 來回成本
    trades["net_ret_pct"] = trades[ret_col] - STOCK_COST_PCT
    trades["year"] = trades["date"].astype(str).str.slice(0, 4)

    # 關卡 2：真實分倉模擬（最多 5 檔，每檔占總淨值 20%，無重疊複利）
    all_dates = sorted(stock_df["date"].astype(str).unique().tolist())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    by_date = {d: g for d, g in trades.groupby("date")}

    active = []  # (exit_idx, alloc_weight, net_ret_pct)
    eq = [1.0]
    taken_trades = []
    for i, d in enumerate(all_dates):
        # 結算到期部位
        still_open = []
        daily_pnl_frac = 0.0
        for exit_i, w, r_pct in active:
            if i >= exit_i:
                daily_pnl_frac += w * (r_pct / 100.0)
            else:
                still_open.append((exit_i, w, r_pct))
        active = still_open
        eq.append(eq[-1] * (1.0 + daily_pnl_frac))

        # 補新部位（上限 MAX_SLOTS_C）
        slots = MAX_SLOTS_C - len(active)
        if slots > 0 and d in by_date:
            cand = by_date[d].head(slots)
            for _, row in cand.iterrows():
                exit_i = min(i + hold_days, len(all_dates) - 1)
                active.append((exit_i, 1.0 / MAX_SLOTS_C, float(row["net_ret_pct"])))
                taken_trades.append(row)

    eq_arr = np.array(eq[1:])
    peak = np.maximum.accumulate(eq_arr)
    real_mdd_pct = round(float(((eq_arr / peak - 1.0) * 100.0).min()), 1)
    tot_ret_pct = round(float((eq_arr[-1] - 1.0) * 100.0), 1)
    years = max(len(all_dates) / 252.0, 1.0)
    cagr_pct = round(float((eq_arr[-1] ** (1.0 / years) - 1.0) * 100.0), 1) if eq_arr[-1] > 0 else -99.9

    # 關卡 1：逐年拆解（原始訊號扣 0.50% 成本）
    yearly = {}
    pf_gt_12_years = 0
    for yr, grp in trades.groupby("year"):
        wr, pf, avg_pct = calc_pf_pct(grp["net_ret_pct"])
        yearly[yr] = {"trades": int(len(grp)), "wr": wr, "pf": pf, "avg_pct": avg_pct}
        if yr in ("2022", "2023", "2024", "2025") and pf > 1.2:
            pf_gt_12_years += 1
    pre_2026 = trades[trades["year"] != "2026"]["net_ret_pct"]
    pre_wr, pre_pf, pre_avg = calc_pf_pct(pre_2026)

    # 關卡 3：去絕對張數門檻測試
    q_df, q_expr = replace_abs_thresholds_with_rolling_q(work_df, expr, is_futures=False)
    q_test = {"changed": q_expr != expr, "new_expr": q_expr}
    if q_expr != expr:
        qm = safe_eval_condition(q_df, q_expr)
        qt = q_df[qm].dropna(subset=[ret_col]).copy()
        if not qt.empty:
            qwr, qpf, qavg = calc_pf_pct(qt[ret_col] - STOCK_COST_PCT)
            q_test.update({"trades": int(len(qt)), "wr": qwr, "pf": qpf, "avg_pct": qavg})

    base_wr, base_pf, base_avg = calc_pf_pct(trades["net_ret_pct"])
    return {
        "key": "C",
        "name": exp["name"],
        "expr": expr,
        "raw_050_cost": {"trades": int(len(trades)), "wr": base_wr, "pf": base_pf, "avg_pct": base_avg},
        "portfolio_5slot": {"taken_trades": len(taken_trades), "tot_ret_pct": tot_ret_pct, "cagr_pct": cagr_pct, "real_mdd_pct": real_mdd_pct},
        "yearly_050_pct": yearly,
        "pre_2026_050": {"trades": int(len(pre_2026)), "wr": pre_wr, "pf": pre_pf, "avg_pct": pre_avg},
        "rolling_q_test": q_test,
        "checks": {
            "pass_yearly_no_2026": bool((pf_gt_12_years >= 3) and (pre_avg > 0)),
            "pass_5slot_cagr_mdd": bool((cagr_pct > 0) and (real_mdd_pct >= -35.0)),
            "pass_rolling_q": bool((not q_test["changed"]) or (q_test.get("pf", 0) >= base_pf * 0.75)),
        },
    }


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    if not os.path.exists(INTERNAL_HISTORY_PATH):
        raise FileNotFoundError(f"找不到 {INTERNAL_HISTORY_PATH}")
    with open(INTERNAL_HISTORY_PATH, "r", encoding="utf-8") as f:
        history_exps = json.load(f).get("experiments", [])

    futures_df, _ = build_futures_dataset(start_5y, today_str)
    stock_df = build_stock_dataset(get_stock_universe(), start_5y, today_str)

    report = {"updated_at": now_tw.strftime("%Y-%m-%d %H:%M"), "strategies": {}}
    lines = [f"🔬 <b>【A / B / C 四關照妖鏡稽核報告】</b>（{today_str}）", "━━━━━━━━━━━━━━━━━━"]

    dates_a, dates_b = set(), set()
    for key in ["A", "B"]:
        exp = load_target_strategy(history_exps, TARGETS[key]["keyword"])
        if not exp:
            lines.append(f"⚠️ 找不到策略 {key}（{TARGETS[key]['keyword']}）")
            continue
        res, sig_dates = audit_futures_one(key, TARGETS[key], exp, futures_df)
        report["strategies"][key] = res
        if key == "A":
            dates_a = sig_dates
        else:
            dates_b = sig_dates

        if "error" not in res:
            c4, c10, c20 = res["cost_stress"]["cost_4pt"], res["cost_stress"]["cost_10pt"], res["cost_stress"]["cost_20pt"]
            pre = res["pre_2026_10pt"]
            ch = res["checks"]
            yr_str = " / ".join(f"{y[2:]}:{v['pf']}" for y, v in sorted(res["yearly_10pt_pct"].items()))
            lines.extend([
                f"<b>【{key}】{res['name']}</b>",
                f"• 成本壓力(PF/均%): 4pt={c4['pf']}/{c4['avg_pct']:+.2f}%｜10pt={c10['pf']}/{c10['avg_pct']:+.2f}%｜20pt={c20['pf']}/{c20['avg_pct']:+.2f}%",
                f"• 逐年PF(10pt): {yr_str}",
                f"• 扣2026年: {pre['trades']}次｜PF {pre['pf']}｜均 {pre['avg_pct']:+.2f}%",
                f"• 過關: 跨年{'✅' if ch['pass_yearly_no_2026'] else '❌'}｜10pt成本{'✅' if ch['pass_cost_10pt_pf130'] else '❌'}｜去絕對值{'✅' if ch['pass_rolling_q'] else '❌'}",
                "━━━━━━━━━━━━━━━━━━",
            ])

    # 關卡 4：A & B 同日訊號重疊率
    if dates_a and dates_b:
        inter = len(dates_a & dates_b)
        overlap_a = round(inter / len(dates_a) * 100.0, 1)
        overlap_b = round(inter / len(dates_b) * 100.0, 1)
        report["ab_overlap"] = {"shared_days": inter, "pct_of_a": overlap_a, "pct_of_b": overlap_b}
        lines.append(f"🔗 <b>A 與 B 同日重疊</b>：共同 {inter} 天（占 A {overlap_a}% / 占 B {overlap_b}%）")
        lines.append("━━━━━━━━━━━━━━━━━━")

    exp_c = load_target_strategy(history_exps, TARGETS["C"]["keyword"])
    if exp_c and not stock_df.empty:
        res_c = audit_stock_c(exp_c, stock_df)
        report["strategies"]["C"] = res_c
        if "error" not in res_c:
            p5 = res_c["portfolio_5slot"]
            pre = res_c["pre_2026_050"]
            ch = res_c["checks"]
            yr_str = " / ".join(f"{y[2:]}:{v['pf']}" for y, v in sorted(res_c["yearly_050_pct"].items()))
            lines.extend([
                f"<b>【C】{res_c['name']}</b>",
                f"• 5檔分倉(扣0.50%): 實拿{p5['taken_trades']}筆｜CAGR <b>{p5['cagr_pct']:+.1f}%</b>｜真實MDD <b>{p5['real_mdd_pct']:.1f}%</b>",
                f"• 逐年PF(0.50%): {yr_str}",
                f"• 扣2026年: {pre['trades']}筆｜PF {pre['pf']}｜均 {pre['avg_pct']:+.2f}%",
                f"• 過關: 跨年{'✅' if ch['pass_yearly_no_2026'] else '❌'}｜分倉MDD{'✅' if ch['pass_5slot_cagr_mdd'] else '❌'}｜去絕對值{'✅' if ch['pass_rolling_q'] else '❌'}",
            ])

    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
