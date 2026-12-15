import os
import sys
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import load_history, save_history

# 正式定案之主力策略關鍵字清單（精準匹配並自動設為 production）
PRODUCTION_KEYWORDS = [
    "打黑K無量誘多終極版",
    "波段多頭基礎動能版 (v1.0",
    "波段首選漲停基因終極版 (v3.0",
    "股東會除權息前土洋雙買",
    "營收公布前法人潛伏量縮整理多",
    "外資流出震盪拉回放空",
    "VWAP 誘多空",
    "三大法人現貨賣超>100億"
]


def sync_vault():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    history = load_history()
    exps = history.get("experiments", [])

    prod_count = 0
    for item in exps:
        name = str(item.get("name", ""))
        if any(kw in name for kw in PRODUCTION_KEYWORDS):
            item["tier"] = "production"
            item["passed"] = True
            prod_count += 1

    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = exps
    save_history(history)
    print(f"✅ 已將 {prod_count} 支正式定案主力同步寫入 AES-256 加密金庫（共 {len(exps)} 組實驗）！")


if __name__ == "__main__":
    sync_vault()
