import os
import sys
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import load_history, save_history

# 精準鎖定 7 支最終定案核心主力（每支只匹配最新 1 筆）
EXACT_7_PRODUCTION = [
    "打黑K無量誘多終極版",
    "波段多頭基礎動能版 (v1.0",
    "波段首選漲停基因終極版 (v3.0",
    "股東會除權息前土洋雙買",
    "營收公布前法人潛伏量縮整理多",
    "外資流出震盪拉回放空",
    "三大法人現貨賣超>100億"
]


def sync_vault():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    history = load_history()
    exps = history.get("experiments", [])

    # 1. 依策略名稱去重複（保留最新一筆）
    dedup_map = {}
    for item in exps:
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        # 補齊台指期 avg_pts / avg_ret 雙欄位相容性，消除網頁 undefined點
        if item.get("type") == "futures":
            val = item.get("avg_pts") if item.get("avg_pts") is not None else item.get("avg_ret", 0)
            item["avg_pts"] = val
            item["avg_ret"] = val
        dedup_map[name] = item

    cleaned_exps = list(dedup_map.values())

    # 2. 重設所有策略的 production 狀態，僅精準標記這 7 支主力
    prod_count = 0
    for item in cleaned_exps:
        name = str(item.get("name", ""))
        if any(kw in name for kw in EXACT_7_PRODUCTION):
            item["tier"] = "production"
            item["passed"] = True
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
