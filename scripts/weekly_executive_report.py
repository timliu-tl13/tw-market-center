import os
import sys
import json
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    load_history,
    load_researcher_profile,
    call_gemini_json,
    send_telegram_text
)
from run_live_strategies import (
    decrypt_ledger_vault,
    LEDGER_PATH,
    REGIME_PATH
)

PICK_TRACK_PATH = "data/pick_track_history.json"


def _load_live_ledger_safe():
    if os.path.exists(LEDGER_PATH):
        try:
            with open(LEDGER_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return decrypt_ledger_vault() or {"open_positions": [], "closed_trades": [], "pending_signals": []}


def _load_regime_latest():
    if not os.path.exists(REGIME_PATH):
        return {}
    try:
        with open(REGIME_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("latest", {}) or {}
    except Exception:
        return {}


def _load_pick_tracker_week(cutoff_str):
    if not os.path.exists(PICK_TRACK_PATH):
        return {"long_t3": [], "short_t1": []}
    try:
        with open(PICK_TRACK_PATH, "r", encoding="utf-8") as f:
            recs = json.load(f).get("records", [])
        w_recs = [r for r in recs if str(r.get("date", "")) >= cutoff_str]
        return {
            "long_t3": [float(r["t3_ret"]) for r in w_recs if r.get("side") == "long" and r.get("t3_ret") is not None],
            "short_t1": [float(r["t1_ret"]) for r in w_recs if r.get("side") == "short" and r.get("t1_ret") is not None],
        }
    except Exception:
        return {"long_t3": [], "short_t1": []}


def generate_executive_weekly_report():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    cutoff_str = (now_tw - timedelta(days=7)).strftime("%Y-%m-%d")

    history = load_history()
    exps = history.get("experiments", [])
    ledger = _load_live_ledger_safe()
    regime = _load_regime_latest()
    pick_w = _load_pick_tracker_week(cutoff_str)

    # 1. 本週實盤戰績
    closed_all = ledger.get("closed_trades", [])
    week_closed = [t for t in closed_all if str(t.get("exit_date", "")) >= cutoff_str]
    open_pos = ledger.get("open_positions", [])

    fut_closed = [t for t in week_closed if t.get("asset") == "futures"]
    stk_closed = [t for t in week_closed if t.get("asset") == "stock"]
    fut_pts_sum = round(sum(float(t.get("net_pnl", 0) or 0) for t in fut_closed), 1)
    fut_ntd_sum = sum(int(t.get("net_ntd", 0) or 0) for t in fut_closed)
    fut_wr = round(sum(1 for t in fut_closed if float(t.get("net_pnl", 0) or 0) > 0) / len(fut_closed) * 100, 1) if fut_closed else None
    stk_ret_avg = round(sum(float(t.get("net_pnl", 0) or 0) for t in stk_closed) / len(stk_closed), 2) if stk_closed else None
    stk_wr = round(sum(1 for t in stk_closed if float(t.get("net_pnl", 0) or 0) > 0) / len(stk_closed) * 100, 1) if stk_closed else None

    # 2. 本週研發進度（嚴格區分無偷看新引擎 v2 驗證策略 vs 舊版未校正策略）
    week_exps = [x for x in exps if str(x.get("date", "")) >= cutoff_str and x.get("version") != "v-opt"]
    week_opts = [x for x in exps if str(x.get("date", "")) >= cutoff_str and x.get("version") == "v-opt"]

    clean_week_exps = [x for x in week_exps if str(x.get("engine_ver", "")).startswith("v2")]
    legacy_cnt = len(week_exps) - len(clean_week_exps)
    eval_pool = clean_week_exps if clean_week_exps else week_exps

    passed_list = [x for x in eval_pool if x.get("passed") or x.get("tier") == "production"]
    review_list = [x for x in eval_pool if (not x.get("passed")) and x.get("tier") == "review"]
    rejected_list = [x for x in eval_pool if x.get("tier") == "rejected"]

    # 依等風險品質排序，只挑真正前 3 名精銳（避免長清單流水帳）
    top_3 = sorted(
        passed_list + review_list,
        key=lambda x: (int(x.get("score", 0)), float(x.get("sharpe", -99) or -99)),
        reverse=True
    )[:3]

    # 3. 失敗因子歸因統計（避雷針）
    rej_fut_short = sum(1 for x in rejected_list if x.get("type") == "futures" and x.get("direction") == "放空")
    rej_fut_long = sum(1 for x in rejected_list if x.get("type") == "futures" and x.get("direction") == "做多")
    rej_stk = sum(1 for x in rejected_list if x.get("type") == "stock")

    # 4. 規則式診斷 + 呼叫 1 次 Gemini 產出精煉「本週總結與下週調整行動」
    temp_val = regime.get("temperature")
    exp_val = regime.get("target_exposure_pct")
    cmd_txt = regime.get("action_cmd", "資料待更新")

    short_t1 = pick_w["short_t1"]
    long_t3 = pick_w["long_t3"]
    s1_wr_txt = f"{round(sum(1 for v in short_t1 if v > 0)/len(short_t1)*100, 1)}% ({len(short_t1)}筆)" if short_t1 else "本週無結算"
    l3_wr_txt = f"{round(sum(1 for v in long_t3 if v > 0)/len(long_t3)*100, 1)}% ({len(long_t3)}筆)" if long_t3 else "本週無結算"

    context_blob = (
        f"統計週期：{cutoff_str} ~ {today_str}\n"
        f"市場溫度計：{temp_val}/100（目標曝險 {exp_val}%｜{cmd_txt}）\n"
        f"實盤期貨結算：{len(fut_closed)}筆，勝率 {fut_wr}%，累計 {fut_pts_sum:+.1f}點 ({fut_ntd_sum:+,}元)\n"
        f"實盤個股結算：{len(stk_closed)}筆，勝率 {stk_wr}%，均報 {stk_ret_avg}%\n"
        f"持有中波段：{len(open_pos)}筆\n"
        f"籌碼雷達樣本外：打黑K T+1 勝率 {s1_wr_txt}｜波段首選 T+3 勝率 {l3_wr_txt}\n"
        f"本週新引擎測試：{len(eval_pool)}組（達標 {len(passed_list)} / 待評估 {len(review_list)} / 淘汰 {len(rejected_list)}；未校正舊紀錄 {legacy_cnt}組）\n"
        f"淘汰分佈：台指空 {rej_fut_short}組、台指多 {rej_fut_long}組、個股 {rej_stk}組\n"
        f"本週精選前3：{[{'name': x.get('name'), 'dir': x.get('direction'), 'pf': x.get('profit_factor'), 'sharpe': x.get('sharpe'), 'wr': x.get('win_rate')} for x in top_3]}"
    )

    action_items = []
    week_summary_line = ""
    try:
        profile = load_researcher_profile()
        prompt = f"""
{profile}

你是量化交易團隊的研究總監。請根據以下本週真實實盤與研發數據，撰寫一份**完全不講空話、直指問題與行動**的週報總結。
嚴禁流水帳重複貼出所有清單，請聚焦在「這週真正完成了什麼、哪裡有破口、下週該做哪 3 項具體調整」。

【本週戰情數據】：
{context_blob}

請嚴格輸出 JSON 物件：
{{
  "week_recap": "用 2 句話（80字內）精準總結本週實盤與系統最關鍵的變化",
  "next_actions": [
    "下週具體調整 1（含明確指標、標的或風控動作，45字內）",
    "下週具體調整 2（45字內）",
    "下週具體調整 3（45字內）"
  ]
}}
"""
        ai_res = call_gemini_json(prompt)
        week_summary_line = str(ai_res.get("week_recap", "")).strip()
        raw_acts = ai_res.get("next_actions", [])
        if isinstance(raw_acts, list):
            action_items = [str(a).strip() for a in raw_acts if str(a).strip()][:3]
    except Exception as e:
        print(f"⚠️ 週報 AI 總監診斷略過，改用規則引擎保底：{e}")

    if not week_summary_line:
        week_summary_line = (
            f"本週實盤期貨結算 {len(fut_closed)} 筆（{fut_pts_sum:+.1f} 點 / {fut_ntd_sum:+,} 元），"
            f"研發庫於無偷看引擎下共檢核 {len(eval_pool)} 組策略，篩出 {len(passed_list)} 組達標候選。"
        )
    if not action_items:
        action_items = [
            f"依目前溫度計 {temp_val}/100（目標曝險 {exp_val}%）嚴控多單總水位，期貨當沖聚焦 I2b-B 主攻。",
            "高波動環境下檢查微台單口停損是否超出 0.5%～1.0% 預算，必要時對 B 級策略減頻或觀望。",
            "下週研發重點避開已大量淘汰的類型，聚焦 1 分 K 日內微結構與低迴轉長波段個股因子。"
        ]

    lines = [
        f"🧭 <b>【量化實戰覆盤・每週高管週報】</b>",
        f"📅 區間：<code>{cutoff_str}</code> ～ <code>{today_str}</code>",
        "━━━━━━━━━━━━━━━━━━",
        "<b>一、本週實盤與體制總覽</b>",
        f"• 市場溫度：<b>{temp_val if temp_val is not None else '-'} / 100</b>（曝險 <b>{f'{exp_val:+}%' if exp_val is not None else '-'}</b>）",
        f"• 台指實盤：<b>{len(fut_closed)} 筆</b>" + (f"｜勝率 <b>{fut_wr}%</b>｜<b>{fut_pts_sum:+.1f} 點 ({fut_ntd_sum:+,}元)</b>" if fut_closed else "（本週無平倉）"),
        f"• 個股實盤：<b>{len(stk_closed)} 筆</b>" + (f"｜勝率 <b>{stk_wr}%</b>｜均報 <b>{stk_ret_avg:+.2f}%</b>" if stk_closed else "（本週無平倉）") + f"｜持有中 {len(open_pos)} 筆",
        f"• 雷達驗收：打黑K(T+1) <b>{s1_wr_txt}</b>｜波段首選(T+3) <b>{l3_wr_txt}</b>",
        "━━━━━━━━━━━━━━━━━━",
        "<b>二、本週研發實質進展（嚴格無偷看口徑）</b>",
        f"• 有效實驗：<b>{len(eval_pool)}</b> 組（✅ 達標 <b>{len(passed_list)}</b>｜🔍 待評估 {len(review_list)}｜❌ 淘汰 {len(rejected_list)}）",
        f"• 失敗避雷針：台指空淘汰 {rej_fut_short}｜台指多淘汰 {rej_fut_long}｜個股淘汰 {rej_stk}",
    ]
    if legacy_cnt > 0:
        lines.append(f"• ⚠️ 註：已自動過濾 {legacy_cnt} 組舊引擎未重測紀錄，避免虛胖夏普混入排行。")

    if top_3:
        lines.append("• <b>本週精選 TOP 3：</b>")
        for idx, s in enumerate(top_3, 1):
            is_f = s.get("type") == "futures"
            avg_t = f"均{s.get('avg_pts', 0):+.1f}點" if is_f else f"均{s.get('avg_ret', 0):+.2f}%"
            lines.append(
                f"  {idx}. <b>{s.get('name', '')}</b>（{s.get('direction', '')}）"
                f"｜PF <b>{s.get('profit_factor', '-')}</b>｜夏普 <b>{s.get('sharpe', '-')}</b>｜{avg_t}"
            )

    lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        "<b>三、本週覆盤結論與下週調整行動</b>",
        f"📌 <b>總結：</b>{week_summary_line}",
        *[f"👉 {i}. {act}" for i, act in enumerate(action_items, 1)]
    ])

    send_telegram_text("\n".join(lines), label="每週高管實戰週報")
    print("✅ 每週高管實戰週報發送完成！")


if __name__ == "__main__":
    generate_executive_weekly_report()
