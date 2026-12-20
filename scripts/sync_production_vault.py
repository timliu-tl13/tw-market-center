import os
import sys
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import load_history, save_history

# 精準鎖定最新實盤核心主力（已納入 09:15 I2b-B 與 09:30 I5-C，移除除役之 S6/S2/S9）
EXACT_PRODUCTION = [
    "09:15 開高台積同步翻黑空",
    "09:30 開低電金翻紅軋空多",
    "三大法人現貨賣超>100億",
    "打黑K無量誘多終極版",
    "股東會除權息前土洋雙買",
    "營收公布前法人潛伏量縮整理多",
    "波段首選漲停基因終極版 (v3.0"
]


def sync_vault():
    now_tw = datetime.utcnow() + timedelta(hours=8)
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

    cleaned_exps = list(dedup_map.values())

    prod_count = 0
    for item in cleaned_exps:
        name = str(item.get("name", ""))
        is_opt_variant = (str(item.get("version", "")).strip() == "v-opt")

        if (not is_opt_variant) and any(kw in name for kw in EXACT_PRODUCTION):
            item["tier"] = "production"
            item["passed"] = True
            if "三大法人現貨賣超>100億" in name:
                item["condition_desc"] = (
                    "法人合計賣超>100億＋台指期正價差>0.25%＋選擇權P/C乖離20日<0（常態1.0%風險）；"
                    "若TXO VIX同步上升升為高確信1.5%滿倉風險。隔日08:45日盤開盤進場。"
                )
                item["pandas_expr"] = "(inst_total_yi < -100) & (basis_pct > 0.25) & (txo_pc_bias20 < 0)"
                item["tier_label"] = "✅ AA級（1.0%風險；VIX上升升為AAA 1.5%）"
            prod_count += 1
        else:
            if item.get("tier") == "production":
                item["tier"] = "passed" if item.get("passed") else "review"

    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = cleaned_exps
    save_history(history)
    print(f"✅ 去重複完成（共 {len(cleaned_exps)} 組），已精準鎖定 {prod_count} 支正式定案主力！")


if __name__ == "__main__":
    sync_vault()
