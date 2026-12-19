import os
import sys
import json
import hashlib
from datetime import datetime, timedelta
import requests
import time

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
    return len(c) != 4 or c.startswith(("28", "58", "60", "00")) or (c in HEAVY_EXCLUDE)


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
    items = [(str(s.get("c", "")), int(s.get("bs", 0)), round(float(s.get("p", 0)), 2)) for s in prime_list]
    snipers = [str(s.get("c", "")) for s in sniper_list]
    raw = json.dumps({"date": chip_date, "items": items, "snipers": snipers}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def has_single_stock_chip_data(s):
    return (
        abs(float(s.get("d1", 0) or 0)) > 0.001
        or abs(float(s.get("mf1", 0) or 0)) > 0.001
        or abs(float(s.get("mf5", 0) or 0)) > 0.001
    )


def check_chip_data_completeness(v7_stocks):
    """檢驗全市場分點分散度與主力數據是否已完整更新，避免殘缺數據產出失真名單"""
    valid_universe = [s for s in v7_stocks if not is_excluded(s.get("c", ""))]
    if not valid_universe:
        return False, 0.0
    complete_cnt = sum(1 for s in valid_universe if has_single_stock_chip_data(s))
    ratio = round(complete_cnt / len(valid_universe) * 100.0, 1)
    return ratio >= 50.0, ratio


def select_black_k_prime_candidates(v7_stocks):
    """統一晚間選股、早盤09:15點名與實盤S1之打黑K首選篩選與優先權排序"""
    candidates = []
    for s in v7_stocks:
        c = str(s.get("c", "")).strip()
        if is_excluded(c) or s.get("news_risk"):
            continue
        if not has_single_stock_chip_data(s):
            continue

        bs = int(s.get("bs", 0) or 0)
        chg = float(s.get("chg", 0) or 0)
        dt1 = float(s.get("dt1", 0) or 0)
        d1 = float(s.get("d1", 0) or 0)
        vol_ratio = float(s.get("vr1") if s.get("vr1") is not None else (s.get("vr5", 1.0) or 1.0))

        is_concentrated = d1 <= -15.0
        is_surge_weak = (not is_concentrated) and chg >= -2.0 and bs in (1, 2) and vol_ratio >= 1.5
        is_early_crack = (not is_concentrated) and chg >= -2.0 and bs == 1 and (chg >= 1.0 or dt1 >= 18.0)
        is_prime = bool(s.get("isBlackKPrime")) or (
            (not is_concentrated) and chg >= -2.0 and (1 <= bs <= 3) and (
                is_surge_weak or bs in (2, 3) or is_early_crack
            )
        )

        if is_prime:
            if s.get("bk_priority") is not None:
                priority = float(s["bk_priority"])
            elif is_surge_weak:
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

    candidates.sort(key=lambda x: (-x.get("_priority", 0), float(x.get("sc", 0) or 0)))
    return candidates


def send_telegram(text):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("⚠️ 尚未設定 TG_BOT_TOKEN 或 TG_CHAT_ID，跳過發送。")
        return False
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    safe_html = (
        text.replace("<b>", "__B_OPEN__").replace("</b>", "__B_CLOSE__")
        .replace("<code>", "__C_OPEN__").replace("</code>", "__C_CLOSE__")
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace("__B_OPEN__", "<b>").replace("__B_CLOSE__", "</b>")
        .replace("__C_OPEN__", "<code>").replace("__C_CLOSE__", "</code>")
    )
    for chunk in [safe_html[i:i + 3800] for i in range(0, len(safe_html), 3800)]:
        payload = {
            "chat_id": TG_CHAT_ID,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True
        }
        sent = False
        for attempt in range(3):
            try:
                resp = requests.post(url, json=payload, timeout=20)
                if resp.status_code == 200:
                    sent = True
                    break
                if resp.status_code == 400 and "parse entities" in resp.text:
                    plain_text = (
                        chunk.replace("<b>", "").replace("</b>", "")
                        .replace("<code>", "").replace("</code>", "")
                        .replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
                    )
                    r2 = requests.post(
                        url,
                        json={"chat_id": TG_CHAT_ID, "text": plain_text, "disable_web_page_preview": True},
                        timeout=20
                    )
                    if r2.status_code == 200:
                        sent = True
                        break
                print(f"⚠️ Telegram 回應異常 (第 {attempt + 1} 次): {resp.status_code} {resp.text[:150]}")
            except Exception as e:
                print(f"⚠️ Telegram 連線瞬斷 (第 {attempt + 1} 次重試): {e}")
            time.sleep(3 * (attempt + 1))
        if not sent:
            print("❌ Telegram 連續 3 次發送失敗，略過通知以確保數據正常存檔。")
            return False
    print("✅ Telegram 訊息發送成功！")
    return True


def fetch_yahoo_intraday_quote(code, expected_tw_date=None):
    """取得台股即時盤中報價（支援 .TW 上市與 .TWO 上櫃，並校驗是否為當日開盤報價以防假日誤推）"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0"}
    for suffix in [".TW", ".TWO"]:
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{code}{suffix}?interval=5m&range=1d"
            r = requests.get(url, headers=headers, timeout=8)
            if r.status_code != 200:
                continue
            res = r.json().get("chart", {}).get("result", [])
            if not res:
                continue
            meta = res[0].get("meta", {})
            reg_time = meta.get("regularMarketTime")
            if expected_tw_date and reg_time:
                q_date = (datetime.utcfromtimestamp(int(reg_time)) + timedelta(hours=8)).strftime("%Y-%m-%d")
                if q_date != expected_tw_date:
                    return None

            prev_close = float(meta.get("previousClose") or meta.get("chartPreviousClose") or 0)
            reg_price = float(meta.get("regularMarketPrice") or 0)
            reg_vol = float(meta.get("regularMarketVolume") or 0) / 1000.0
            if prev_close > 0 and reg_price > 0:
                return {
                    "prev_close": prev_close,
                    "price": reg_price,
                    "vol_lots": reg_vol,
                    "chg_pct": round((reg_price - prev_close) / prev_close * 100.0, 2)
                }
        except Exception:
            continue
    return None


def run_intraday_black_k_alert():
    """早盤 09:15 盤中打黑K (v5.0) 預估量縮即時點名推播"""
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    state = load_notify_state()
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")

    if event_name != "workflow_dispatch" and (now_tw.hour > 9 or (now_tw.hour == 9 and now_tw.minute > 45)):
        print(f"⏭️ 目前時間 {now_tw.strftime('%H:%M')} 已超過 09:45 早盤最佳時段，自動略過不發過期點名。")
        return

    if event_name != "workflow_dispatch" and state.get("last_intraday_date") == today_str:
        print(f"⏭️ {today_str} 早盤 09:15 點名已推播過，自動跳過。")
        return

    if not os.path.exists(DATA_PATH):
        print("⚠️ 找不到 market_dashboard_data.json")
        return
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    v7 = data.get("v7_stocks", [])
    is_complete, comp_ratio = check_chip_data_completeness(v7)
    if not is_complete:
        print(f"⚠️ 昨日分點籌碼資料完整度僅 {comp_ratio}%（未達50%門檻），早盤暫停打黑K點名以確保勝率。")
        return

    quotes_map = data.get("all_quotes", {})
    watch_list = select_black_k_prime_candidates(v7)[:25]

    if not watch_list:
        print("ℹ️ 無昨日打黑K候選名單。")
        return

    mins_elapsed = max(15, min(270, (now_tw.hour - 9) * 60 + now_tw.minute))
    pace_factor = 4.2 if mins_elapsed <= 20 else (270.0 / mins_elapsed)

    hits = []
    live_quote_cnt = 0
    for s in watch_list:
        code = str(s["c"])
        name = str(s["n"])
        prev_vol = float(s.get("v") or quotes_map.get(code, {}).get("v") or 0)
        if prev_vol <= 0:
            continue
        q = fetch_yahoo_intraday_quote(code, expected_tw_date=today_str)
        if not q:
            continue
        live_quote_cnt += 1
        est_vol = q["vol_lots"] * pace_factor
        est_vr = round(est_vol / prev_vol, 2)
        chg_pct = q["chg_pct"]

        if 1.0 <= chg_pct <= 4.5 and est_vr <= 0.75:
            hits.append({
                "c": code, "n": name, "p": q["price"],
                "chg": chg_pct, "est_vr": est_vr, "bs": s.get("bs", 1)
            })

    if live_quote_cnt == 0:
        print(f"⏭️ {today_str} 台股休市或尚未取得當日即時報價，自動略過早盤點名。")
        return

    lines = [
        f"⚡ <b>【09:15 盤中打黑K v5.0 即時點名】</b>（{today_str}）",
        "🎯 條件：開高 <b>+1.0%~+4.5%</b> ＋ 預估量縮 <b>≤ 0.75x</b>（已過濾漲停防雷）",
        "──────────────────"
    ]
    if not hits:
        lines.append("ℹ️ 早盤目前無同時符合「無量誘多開高」條件之標的（嚴守紀律不硬空）。")
    else:
        for idx, h in enumerate(hits, 1):
            lines.append(
                f"{idx}. 🔥 <b>{h['c']} {h['n']}</b>（惡化 {h['bs']}分）\n"
                f"   └ 現價 <b>{h['p']:.2f}</b> (<b>{h['chg']:+.2f}%</b>)｜預估量比 <b>{h['est_vr']:.2f}x</b>"
            )

    if send_telegram("\n".join(lines)):
        state["last_intraday_date"] = today_str
        save_notify_state(state)


def get_finmind_today_market_and_ohlc():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_str = (now_tw - timedelta(days=10)).strftime("%Y-%m-%d")
    end_str = now_tw.strftime("%Y-%m-%d")

    params_cal = {"dataset": "TaiwanStockPrice", "data_id": "2330", "start_date": start_str, "end_date": end_str}
    if FINMIND_TOKEN:
        params_cal["token"] = FINMIND_TOKEN

    latest_date = ""
    try:
        r_cal = requests.get(FINMIND_URL, params_cal, timeout=20).json()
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
    tpex_chg = None
    if os.path.exists(DATA_PATH):
        try:
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                d_json = json.load(f)
            if str(d_json.get("trade_date", "")) == latest_date:
                ms = d_json.get("market_summary", {})
                if ms.get("twse_chg") is not None:
                    taiex_chg = float(ms["twse_chg"])
                if ms.get("tpex_chg") is not None:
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
    if not os.path.exists(DATA_PATH):
        print("⚠️ 找不到 market_dashboard_data.json，無法產生推播名單。")
        return
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    chip_date = str(data.get("v7_trade_date", data.get("trade_date", ""))).strip()
    v7 = data.get("v7_stocks", [])
    sniper_list = [x for x in data.get("event_sniper_picks", []) if not is_excluded(x.get("c", ""))]

    is_complete, comp_ratio = check_chip_data_completeness(v7)
    if not is_complete:
        warn_lines = [
            "🌙 <b>【晚間選股總表｜明日打黑K首選】</b>",
            f"📅 籌碼基準日：<code>{chip_date}</code>\n",
            f"⚠️ <b>資料尚未更新完全（分點有效覆蓋率僅 {comp_ratio}%）</b>",
            "🛡️ 為確保實盤勝率，系統已自動暫停產出打黑K名單，請待資料補齊後再行評估，切勿使用殘缺數據進場。",
            *format_sniper_block(sniper_list)
        ]
        send_telegram("\n".join(warn_lines))
        return

    prime_list = select_black_k_prime_candidates(v7)[:30]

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
        print(f"⏭️ 籌碼基準日 {chip_date} 已推播過相同名單，本次自動跳過。")
        return

    sniper_lines = format_sniper_block(sniper_list)

    if not prime_list:
        msg_lines = [
            "🌙 <b>【晚間選股總表｜明日打黑K首選】</b>",
            f"📅 籌碼基準日：<code>{chip_date}</code>（分點覆蓋率 {comp_ratio}%）\n",
            "🟢 今日全市場籌碼面正面（已排除漲停防雷標的），無符合高檔惡化打黑K條件之標的。",
            *sniper_lines
        ]
        if send_telegram("\n".join(msg_lines)):
            state["last_night_chip_date"] = chip_date
            state["last_night_signature"] = curr_sig
            save_notify_state(state)
        return

    surge_items = [s for s in prime_list if s.get("_is_surge_weak")]
    non_surge_items = [s for s in prime_list if not s.get("_is_surge_weak")]
    if len(surge_items) >= 10:
        display_list = surge_items
    else:
        need = 10 - len(surge_items)
        display_list = surge_items + non_surge_items[:need]

    hidden_cnt = len(prime_list) - len(display_list)
    hidden_note = f"｜另有 {hidden_cnt} 檔已收錄驗收" if hidden_cnt > 0 else ""

    lines = [
        "🌙 <b>【晚間選股總表｜明日打黑K首選】</b>",
        f"📅 籌碼基準日：<code>{chip_date}</code>（總候選 {len(prime_list)} 檔｜🔥爆量 {len(surge_items)} 檔）",
        f"📋 精選顯示：<b>{len(display_list)}</b> 檔{hidden_note}",
        f"✅ 分點覆蓋率：{comp_ratio}%｜明早 09:15 預估量 ≤ 0.75x 才空",
        "──────────────────"
    ]
    for idx, s in enumerate(display_list, 1):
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
    lines.append(f"💡 明日盤後將以「全部 {len(prime_list)} 檔」推薦名單計算真實黑K勝率")
    if send_telegram("\n".join(lines)):
        state["last_night_chip_date"] = chip_date
        state["last_night_signature"] = curr_sig
        save_notify_state(state)


def run_afternoon_verify():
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
        print(f"⏭️ {latest_date} 盤後驗收已推播過，自動跳過。")
        return

    past_dates = [d for d in sorted(history.keys()) if d < latest_date]
    if not past_dates:
        print("⚠️ 尚無前一交易日之推薦名單可驗收（避免拿當日名單自我驗收），略過。")
        return

    target_pick_date = past_dates[-1]
    picks = history[target_pick_date]
    if not picks:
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
        if cp < op:
            black_k_cnt += 1
            icon = "🖤"
        else:
            icon = "❤️"
        detail_lines.append(
            f"{icon} <b>{c} {n}</b>({bs}分) 收{cp:.2f} ({chg_pct:+.2f}%)"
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
        "📊 <b>【盤後驗收｜全部推薦打黑K勝率】</b>",
        f"📅 驗證日：<code>{latest_date}</code>（基準：{target_pick_date}｜全體 {total_cnt} 檔）",
        f"📈 大盤：加權 <b>{taiex_chg:+.2f}%</b> ｜ 櫃買 <b>{tpex_chg:+.2f}%</b>",
        "──────────────────",
        f"🎯 <b>黑K數 / 總數 ＝ {black_k_cnt} / {total_cnt} 檔</b>",
        f"🏆 <b>當日黑K勝率：{win_rate}%</b>（全市場基準 {mkt_bk_rate}%）",
        verdict,
        "──────────────────",
        *detail_lines
    ])
    if send_telegram(msg):
        state["last_verify_date"] = latest_date
        save_notify_state(state)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "night"
    if mode == "intraday":
        run_intraday_black_k_alert()
    elif mode == "verify":
        run_afternoon_verify()
    else:
        run_night_picks()
