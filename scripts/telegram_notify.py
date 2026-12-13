import os
import sys
import json
import hashlib
from datetime import datetime, timedelta
import requests

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
DATA_PATH = "public/market_dashboard_data.json"
HISTORY_PATH = "public/black_k_history.json"
NOTIFY_STATE_PATH = "public/tg_notify_state.json"

HEAVY_EXCLUDE = {
    "2330", "2317", "2454", "2412", "2308", "2382", "3045", "4904",
    "6505", "1301", "1303", "2002", "1216", "2633", "2912", "9904"
}


def is_excluded(code):
    c = str(code).strip()
    return c.startswith("28") or c.startswith("58") or c.startswith("60") or (c in HEAVY_EXCLUDE)


def load_notify_state():
    if os.path.exists(NOTIFY_STATE_PATH):
        try:
            with open(NOTIFY_STATE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_notify_state(state):
    os.makedirs(os.path.dirname(NOTIFY_STATE_PATH), exist_ok=True)
    with open(NOTIFY_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def make_list_signature(chip_date, prime_list, sniper_list):
    """計算基準日、打黑K名單與事件狙擊名單指紋，確保同日同內容不重複推播"""
    items = [(str(s.get("c", "")), int(s.get("bs", 0)), round(float(s.get("p", 0)), 2)) for s in prime_list]
    snipers = [str(s.get("c", "")) for s in sniper_list]
    raw = json.dumps({"date": chip_date, "items": items, "snipers": snipers}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def send_telegram(text):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("⚠️ 尚未設定 TG_BOT_TOKEN 或 TG_CHAT_ID，跳過發送。")
        return False
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TG_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    resp = requests.post(url, json=payload, timeout=15)
    if resp.status_code == 200:
        print("✅ Telegram 訊息發送成功！")
        return True
    else:
        print(f"❌ Telegram 發送失敗: {resp.text}")
        return False


def get_finmind_today_market_and_ohlc():
    """向 FinMind 取得最新交易日全市場開收盤價、全市場黑K基準比例、加權與櫃買漲跌幅"""
    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_str = (now_tw - timedelta(days=10)).strftime("%Y-%m-%d")
    end_str = now_tw.strftime("%Y-%m-%d")

    params_cal = {"dataset": "TaiwanStockPrice", "data_id": "2330", "start_date": start_str, "end_date": end_str}
    if FINMIND_TOKEN:
        params_cal["token"] = FINMIND_TOKEN

    latest_date = ""
    try:
        r_cal = requests.get(FINMIND_URL, params=params_cal, timeout=20).json()
        if r_cal.get("msg") == "success" and r_cal.get("data"):
            latest_date = sorted(list(set(x["date"] for x in r_cal["data"])))[-1]
    except Exception:
        pass

    if not latest_date:
        return "", {}, {}

    params_all = {"dataset": "TaiwanStockPrice", "start_date": latest_date, "end_date": latest_date}
    if FINMIND_TOKEN:
        params_all["token"] = FINMIND_TOKEN

    prices = {}
    mkt_tot = 0
    mkt_bk = 0
    try:
        r_all = requests.get(FINMIND_URL, params=params_all, timeout=30).json()
        if r_all.get("msg") == "success" and r_all.get("data"):
            for row in r_all["data"]:
                c = str(row.get("stock_id", "")).strip()
                op = float(row.get("open", 0) or 0)
                cp = float(row.get("close", 0) or 0)
                sp = float(row.get("spread", 0) or 0)
                prev_c = cp - sp
                chg_pct = round(sp / prev_c * 100, 2) if prev_c > 0 else 0.0
                if cp > 0:
                    prices[c] = {"o": op, "c": cp, "chg": chg_pct}
                    if len(c) == 4 and not c.startswith("00") and op > 0:
                        mkt_tot += 1
                        if cp < op:
                            mkt_bk += 1
    except Exception:
        pass

    mkt_bk_rate = round(mkt_bk / mkt_tot * 100, 1) if mkt_tot > 0 else 50.0

    taiex_chg = None
    try:
        p_tx = {"dataset": "TaiwanStockPrice", "data_id": "TAIEX", "start_date": latest_date, "end_date": latest_date}
        if FINMIND_TOKEN:
            p_tx["token"] = FINMIND_TOKEN
        r_tx = requests.get(FINMIND_URL, params=p_tx, timeout=15).json()
        if r_tx.get("msg") == "success" and r_tx.get("data"):
            row = r_tx["data"][-1]
            cp = float(row.get("close", 0) or 0)
            sp = float(row.get("spread", 0) or 0)
            prev_c = cp - sp
            if prev_c > 0:
                taiex_chg = round(sp / prev_c * 100, 2)
    except Exception:
        pass

    tpex_chg = None
    try:
        p_otc = {"dataset": "TaiwanStockPrice", "data_id": "TPEx", "start_date": latest_date, "end_date": latest_date}
        if FINMIND_TOKEN:
            p_otc["token"] = FINMIND_TOKEN
        r_otc = requests.get(FINMIND_URL, params=p_otc, timeout=15).json()
        if r_otc.get("msg") == "success" and r_otc.get("data"):
            row = r_otc["data"][-1]
            cp = float(row.get("close", 0) or 0)
            sp = float(row.get("spread", 0) or 0)
            prev_c = cp - sp
            if prev_c > 0:
                tpex_chg = round(sp / prev_c * 100, 2)
    except Exception:
        pass

    if tpex_chg is None:
        try:
            r_api = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_index", timeout=15).json()
            if isinstance(r_api, list) and len(r_api) > 0:
                last_rec = r_api[-1]
                cp = float(str(last_rec.get("Close") or last_rec.get("Index") or 0).replace(",", ""))
                sp = float(str(last_rec.get("Change") or 0).replace(",", ""))
                prev_c = cp - sp
                if prev_c > 0:
                    tpex_chg = round(sp / prev_c * 100, 2)
        except Exception:
            pass

    if (taiex_chg is None or tpex_chg is None) and os.path.exists(DATA_PATH):
        try:
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                ms = json.load(f).get("market_summary", {})
            if taiex_chg is None and ms.get("twse_chg") is not None:
                taiex_chg = float(ms["twse_chg"])
            if tpex_chg is None and ms.get("tpex_chg") is not None:
                tpex_chg = float(ms["tpex_chg"])
        except Exception:
            pass

    idx_info = {
        "taiex_chg": taiex_chg if taiex_chg is not None else 0.0,
        "tpex_chg": tpex_chg if tpex_chg is not None else 0.0,
        "mkt_bk_rate": mkt_bk_rate
    }
    return latest_date, prices, idx_info


def format_sniper_block(sniper_list):
    """格式化雙事件狙擊雷達警報區塊（僅當日有觸發標的時才附加顯示）"""
    if not sniper_list:
        return []
    block = [
        "──────────────────",
        f"🎯 <b>【事件狙擊雷達警報】</b>（今日觸發 {len(sniper_list)} 檔）"
    ]
    for idx, item in enumerate(sniper_list[:10], 1):
        h_tag = item.get("hold_tag", "3日波段空")
        strat_name = item.get("strategy", "高檔爆量長影主力倒貨空")
        mc_val = item.get("margin_chg", 0)
        mc_str = f"｜資增 <b>+{mc_val:,}張</b>" if mc_val else ""
        block.append(
            f"{idx}. 🚨 <b>{item['c']} {item['n']}</b>｜收 {item['p']} ({item['chg']:+.2f}%)【{h_tag}】\n"
            f"   ├ 策略：{strat_name}\n"
            f"   └ 月乖離 <b>+{item['bias_ma20']:.1f}%</b>｜量比 <b>{item['vr5']:.2f}x</b>｜外資 <b>{item['foreign_lots']:,}張</b>{mc_str}"
        )
    return block


def run_night_picks():
    """晚間推播明日打黑K首選名單（含防重複鎖＋事件狙擊雷達警報）"""
    if not os.path.exists(DATA_PATH):
        print("⚠️ 找不到 market_dashboard_data.json，無法產生推播名單。")
        return
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    chip_date = str(data.get("v7_trade_date", data.get("trade_date", ""))).strip()
    v7 = data.get("v7_stocks", [])
    sniper_list = [x for x in data.get("event_sniper_picks", []) if not is_excluded(x.get("c", ""))]

    candidates = []
    for s in v7:
        if is_excluded(s.get("c", "")):
            continue
        bs = int(s.get("bs", 0))
        chg = float(s.get("chg", 0))
        dt1 = float(s.get("dt1", 0))
        d1 = float(s.get("d1", 0))
        vol_ratio = float(s.get("vr1") if s.get("vr1") is not None else s.get("vr5", 1.0))

        is_concentrated = d1 <= -15.0
        is_surge_weak = (not is_concentrated) and chg >= -2.0 and bs in (1, 2) and vol_ratio >= 1.5
        is_early_crack = (not is_concentrated) and chg >= -2.0 and bs == 1 and (chg >= 1.0 or dt1 >= 18.0)
        is_prime = (not is_concentrated) and chg >= -2.0 and (1 <= bs <= 4) and (
            is_surge_weak or bs in (2, 3) or is_early_crack
        )

        if is_prime:
            if is_surge_weak:
                priority = 100.0 + vol_ratio * 10.0
            elif bs in (2, 3):
                priority = 60.0 + (4 - bs) * 5.0 + (10.0 if chg >= 1.0 else 0.0)
            else:
                priority = 40.0 + chg
            s_copy = dict(s)
            s_copy["_priority"] = priority
            s_copy["_is_surge_weak"] = is_surge_weak
            s_copy["_vol_ratio"] = vol_ratio
            candidates.append(s_copy)

    prime_list = sorted(
        candidates,
        key=lambda x: (-x.get("_priority", 0), x.get("sc", 0))
    )[:30]

    history = {}
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = {}

    history[chip_date] = [{"c": s["c"], "n": s["n"], "bs": s["bs"], "prev_c": s["p"]} for s in prime_list]
    for old_k in sorted(history.keys())[:-30]:
        history.pop(old_k, None)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    state = load_notify_state()
    curr_sig = make_list_signature(chip_date, prime_list, sniper_list)

    if (
        event_name != "workflow_dispatch"
        and state.get("last_night_chip_date") == chip_date
        and state.get("last_night_signature") == curr_sig
    ):
        print(f"⏭️ 籌碼基準日 {chip_date} 已推播過相同名單（指紋 {curr_sig}），本次自動跳過不重複發送。")
        return

    sniper_lines = format_sniper_block(sniper_list)

    if not prime_list:
        msg_lines = [
            "🌙 <b>【台股戰情室｜明日打黑K首選】</b>",
            f"📅 籌碼基準日：<code>{chip_date}</code>\n",
            "🟢 今日全市場籌碼面正面，無符合高檔惡化打黑K條件之標的（明日不建議硬打黑K）。",
            *sniper_lines
        ]
        if send_telegram("\n".join(msg_lines)):
            state["last_night_chip_date"] = chip_date
            state["last_night_signature"] = curr_sig
            state["last_night_sent_at"] = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")
            save_notify_state(state)
        return

    cnt_surge = sum(1 for s in prime_list if s.get("_is_surge_weak"))
    lines = [
        "🌙 <b>【台股戰情室｜明日打黑K首選】</b>",
        f"📅 籌碼基準日：<code>{chip_date}</code>（共 {len(prime_list)} 檔｜爆量首選：{cnt_surge} 檔）",
        "⏳ 隔日 09:15 預估量 ≤ 0.75x 才空",
        "──────────────────"
    ]
    for idx, s in enumerate(prime_list, 1):
        tags = []
        if s.get("_is_surge_weak"):
            tags.append(f"爆量{s['_vol_ratio']:.2f}x")
        if s.get("sd"):
            tags.append("發散")
        if s.get("sdt"):
            tags.append("當沖熱")
        if s.get("sm"):
            tags.append("融資增")
        if s.get("smf"):
            tags.append("主力倒")
        if s.get("sit"):
            tags.append("投信賣")
        tag_str = "/".join(tags)
        star = "🔥" if s.get("_is_surge_weak") else "▼"
        lines.append(
            f"{idx}. {star}<b>{s['c']} {s['n']}</b>｜收 {s['p']} ({s['chg']:+.2f}%)\n"
            f"   └ 惡化 <b>{s['bs']}分</b>｜分散 {s.get('d1', 0):.1f}% [{tag_str}]"
        )

    lines.extend(sniper_lines)
    lines.append("──────────────────")
    lines.append("💡 明日下午 16:15 將自動統計本批標的收黑K成功率")
    if send_telegram("\n".join(lines)):
        state["last_night_chip_date"] = chip_date
        state["last_night_signature"] = curr_sig
        state["last_night_sent_at"] = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")
        save_notify_state(state)


def run_afternoon_verify():
    """下午 16:15：核對篩選出的打黑K首選今日收盤價、漲跌幅，並依大盤多空動態評估勝率與 Alpha"""
    if not os.path.exists(HISTORY_PATH):
        print("⚠️ 尚無歷史推播紀錄可驗證。")
        return
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        history = json.load(f)
    if not history:
        return

    latest_date, prices, idx_info = get_finmind_today_market_and_ohlc()
    if len(prices) < 500:
        print("⚠️ FinMind 今日盤後報價尚未完整，稍後再驗證。")
        return

    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    state = load_notify_state()
    if event_name != "workflow_dispatch" and state.get("last_verify_date") == latest_date:
        print(f"⏭️ {latest_date} 盤後驗收已推播過，自動跳過不重複發送。")
        return

    past_dates = [d for d in sorted(history.keys()) if d < latest_date]
    target_pick_date = past_dates[-1] if past_dates else sorted(history.keys())[-1]
    picks = history[target_pick_date]
    if not picks:
        print(f"ℹ️ {target_pick_date} 無推播標的，今日無需盤後驗收。")
        return

    black_k_cnt = 0
    total_cnt = 0
    detail_lines = []

    for item in picks:
        c = item["c"]
        n = item["n"]
        bs = item["bs"]
        p_info = prices.get(c)
        if not p_info or p_info["o"] <= 0 or p_info["c"] <= 0:
            continue
        total_cnt += 1
        op, cp, chg_pct = p_info["o"], p_info["c"], p_info["chg"]
        is_black_k = cp < op
        if is_black_k:
            black_k_cnt += 1
            icon = "🖤 黑K"
        else:
            icon = "❤️ 紅/平"
        detail_lines.append(
            f"{icon} <b>{c} {n}</b> ({bs}分)\n"
            f"   └ 收盤 <b>{cp:.2f}</b>｜漲跌幅 <b>{chg_pct:+.2f}%</b>（開 {op:.2f}）"
        )

    if total_cnt == 0:
        return

    win_rate = round(black_k_cnt / total_cnt * 100, 1)
    taiex_chg = idx_info["taiex_chg"]
    tpex_chg = idx_info["tpex_chg"]
    mkt_bk_rate = idx_info["mkt_bk_rate"]
    alpha = round(win_rate - mkt_bk_rate, 1)

    avg_idx_chg = (taiex_chg + tpex_chg) / 2.0
    if avg_idx_chg > 0.8:
        regime = "大盤長紅逆風盤"
        target_bar = 40.0
    elif avg_idx_chg < -0.8:
        regime = "大盤長黑順風盤"
        target_bar = 80.0
    else:
        regime = "大盤震盪盤整盤"
        target_bar = 55.0

    if win_rate >= target_bar and alpha > 0:
        verdict = f"🔥 達標（{regime}門檻 {target_bar:.0f}%）｜超額勝率 <b>{alpha:+.1f}%</b>，選股顯著優於大盤！"
    elif win_rate >= target_bar or alpha >= 5.0:
        verdict = f"✅ 合格（{regime}門檻 {target_bar:.0f}%）｜超額勝率 <b>{alpha:+.1f}%</b>，維持現行標準！"
    else:
        verdict = f"⚠️ 未達標（{regime}門檻 {target_bar:.0f}%）｜超額勝率 <b>{alpha:+.1f}%</b>，可觀察參數是否微調！"

    msg = "\n".join([
        "📊 <b>【盤後驗收｜打黑K首選成功率統計】</b>",
        f"📅 驗證交易日：<code>{latest_date}</code>（名單基準：{target_pick_date}）",
        f"📈 大盤表現：加權 <b>{taiex_chg:+.2f}%</b> ｜ 櫃買 <b>{tpex_chg:+.2f}%</b>",
        "──────────────────",
        *detail_lines,
        "──────────────────",
        f"🎯 <b>總結：黑K數 / 標的數 ＝ {black_k_cnt} / {total_cnt} 檔</b>",
        f"🏆 <b>當日黑K成功率：{win_rate}%</b>（全市場黑K基準 {mkt_bk_rate}%）",
        verdict
    ])
    if send_telegram(msg):
        state["last_verify_date"] = latest_date
        save_notify_state(state)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "night"
    if mode == "verify":
        run_afternoon_verify()
    else:
        run_night_picks()
