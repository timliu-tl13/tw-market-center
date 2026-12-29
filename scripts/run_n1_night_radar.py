import os
import sys
import time
import json
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from quant_upgrades import calc_parkinson_range_pts
except Exception:
    calc_parkinson_range_pts = None

REGISTRY_PATH = "public/strategy_registry.json"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
FINMIND_TOKEN = (os.environ.get("FINMIND_TOKEN", "").strip() or os.environ.get("FINMIND_API_TOKEN", "").strip())
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
IS_MANUAL_RUN = os.environ.get("GITHUB_EVENT_NAME", "").strip() == "workflow_dispatch"
SIGNAL_QUEUE_PATH = os.environ.get("SIGNAL_QUEUE_PATH", "").strip()

ACCOUNT_EQUITY = 1_000_000
TMF_POINT_VALUE = 10
MAX_TMF_LOTS = 15


def sfloat(v, default=0.0):
    if v is None:
        return default
    s = str(v).replace(",", "").replace("+", "").replace("%", "").strip()
    if s in ("", "-", "--", "nan", "None"):
        return default
    try:
        val = float(s)
        return default if np.isnan(val) else val
    except Exception:
        return default


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        requests.post(
            url,
            json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=20,
        )
    except Exception as e:
        print(f"⚠️ Telegram 發送異常: {e}")


def load_n1_risk_pct():
    if os.path.exists(REGISTRY_PATH):
        try:
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                for s in json.load(f).get("strategies", []):
                    if s.get("id") == "N1":
                        if not s.get("active", True):
                            return None
                        return float(s.get("risk_pct", 0.0075))
        except Exception:
            pass
    return 0.0075


def fetch_finmind_df(dataset, data_id=None, start_date=None, end_date=None):
    params = {"dataset": dataset}
    if data_id:
        params["data_id"] = data_id
    if start_date:
        params["start_date"] = start_date
    if end_date:
        params["end_date"] = end_date
    headers = {"Authorization": f"Bearer {FINMIND_TOKEN}"} if FINMIND_TOKEN else {}
    try:
        r = requests.get(FINMIND_URL, params=params, headers=headers, timeout=20)
        js = r.json()
        if int(js.get("status", r.status_code)) != 200 and FINMIND_TOKEN:
            params["token"] = FINMIND_TOKEN
            js = requests.get(FINMIND_URL, params=params, timeout=20).json()
        data = js.get("data", [])
        return pd.DataFrame(data) if data else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def get_today_foreign_spot_yi(today_str):
    """優先讀 FinMind，若 15:10 尚未入庫則直連證交所官方 BFI82U JSON"""
    ymd = today_str.replace("-", "")
    for attempt in range(3):
        inst = fetch_finmind_df("TaiwanStockTotalInstitutionalInvestors", start_date=today_str, end_date=today_str)
        if not inst.empty and "name" in inst.columns:
            sub = inst[(inst["date"].astype(str) == today_str) & (inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"]))]
            if not sub.empty:
                val = float((sub["buy"].apply(sfloat) - sub["sell"].apply(sfloat)).sum() / 1e8)
                return round(val, 2), "FinMind"

        try:
            twse_url = f"https://www.twse.com.tw/rwd/zh/fund/BFI82U?type=day&dayDate={ymd}&response=json"
            r = requests.get(twse_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if r.status_code == 200:
                js = r.json()
                if js.get("stat") == "OK" and str(js.get("date", "")) == ymd:
                    f_sum = 0.0
                    found = False
                    for row in js.get("data", []):
                        if len(row) >= 4 and "外資" in str(row[0]):
                            f_sum += sfloat(row[3])
                            found = True
                    if found:
                        return round(f_sum / 1e8, 2), "TWSE官方BFI82U"
        except Exception:
            pass

        if attempt < 2:
            time.sleep(25)
    return None, ""


def get_tx_day_session_history(start_str, today_str):
    """取得近 45 日台指日盤 (08:45~13:45) OHLC；若當日 FinMind 未入庫則由期交所 MIS 補齊"""
    raw = fetch_finmind_df("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=today_str)
    day_df = pd.DataFrame()
    if not raw.empty:
        if "contract_date" in raw.columns:
            cs = raw["contract_date"].astype(str).str.strip()
            raw = raw[~cs.str.contains("/") & (cs.str.len() <= 6)].copy()
        for col in ("open", "max", "min", "close", "volume"):
            if col in raw.columns:
                raw[col] = raw[col].apply(sfloat)
        raw = raw[raw["close"] > 0]
        if "trading_session" in raw.columns:
            raw = raw[raw["trading_session"] == "position"]
        day_df = (
            raw.sort_values(["date", "volume"], ascending=[True, False])
            .drop_duplicates("date")
            .sort_values("date")[["date", "open", "max", "min", "close"]]
            .reset_index(drop=True)
        )

    ymd = today_str.replace("-", "")
    if day_df.empty or str(day_df["date"].max()) < today_str:
        try:
            mis_url = "https://mis.taifex.com.tw/futures/api/getQuoteList"
            payload = {
                "MarketType": "0", "SymbolType": "F", "KindID": "1", "CID": "TXF",
                "ExpireMonth": "", "RowSize": "全部", "PageNo": "", "SortColumn": "", "AscDesc": "A"
            }
            r = requests.post(mis_url, json=payload, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if r.status_code == 200:
                q_list = r.json().get("RtData", {}).get("QuoteList", [])
                best_q, best_vol = None, -1.0
                for q in q_list:
                    sid = str(q.get("SymbolID", "")).strip()
                    exp_m = str(q.get("ExpireMonth", "")).strip()
                    cdate = str(q.get("CDate", "")).strip()
                    vol = sfloat(q.get("CTotalVolume"))
                    cl = sfloat(q.get("CLastPrice"))
                    if cdate == ymd and sid.startswith("TXF") and ("/" not in sid) and len(exp_m) == 6 and exp_m.isdigit() and cl > 0:
                        if vol > best_vol:
                            best_vol = vol
                            best_q = q
                if best_q is not None:
                    new_row = pd.DataFrame([{
                        "date": today_str,
                        "open": sfloat(best_q.get("COpenPrice")),
                        "max": sfloat(best_q.get("CHighPrice")),
                        "min": sfloat(best_q.get("CLowPrice")),
                        "close": sfloat(best_q.get("CLastPrice")),
                    }])
                    day_df = pd.concat([day_df, new_row], ignore_index=True).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        except Exception as e:
            print(f"⚠️ 期交所 MIS 日盤備援查詢警告：{e}")
    return day_df


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=75)).strftime("%Y-%m-%d")

    risk_pct = load_n1_risk_pct()
    if risk_pct is None:
        print("ℹ️ N1 策略目前已停用，結束掃描。")
        return

    f_yi, f_src = get_today_foreign_spot_yi(today_str)
    day_df = get_tx_day_session_history(start_str, today_str)

    if f_yi is None or day_df.empty or str(day_df["date"].max()) != today_str or len(day_df) < 21:
        msg_skip = f"ℹ️ [N1 夜盤雷達] {today_str} 非交易日或 15:10 盤後資料尚未齊全（外資={f_yi}, TX最新日={day_df['date'].max() if not day_df.empty else '無'}）。"
        print(msg_skip)
        if IS_MANUAL_RUN and not day_df.empty:
            # 手動測試時以最新一個已完成交易日做演練回報
            latest_d = str(day_df["date"].max())
            f_prev, _ = get_today_foreign_spot_yi(latest_d)
            if f_prev is not None:
                today_str, f_yi, f_src = latest_d, f_prev, "手動演練(最新交易日)"
            else:
                return
        else:
            return

    day_df["ma20"] = day_df["close"].rolling(20).mean()
    day_df["bias20"] = (day_df["close"] - day_df["ma20"]) / day_df["ma20"] * 100.0
    day_df["ret_1d"] = day_df["close"].pct_change() * 100.0

    hi_a = day_df["max"].to_numpy(float)
    lo_a = day_df["min"].to_numpy(float)
    cl_a = day_df["close"].to_numpy(float)
    park5 = None
    if calc_parkinson_range_pts is not None and len(day_df) >= 5:
        park5 = calc_parkinson_range_pts(hi_a[-5:], lo_a[-5:], cl_a[-5:], window=5)
    if not park5 or park5 <= 0:
        park5 = float((day_df["max"] - day_df["min"]).tail(3).mean())

    last = day_df.iloc[-1]
    tx_cl = float(last["close"])
    bias20 = float(last["bias20"])
    ret_1d = float(last["ret_1d"])
    sl_pts = round(float(np.clip(park5 * 0.60, 90.0, 500.0)), 0)
    tmf_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * risk_pct) // (sl_pts * TMF_POINT_VALUE))))

    ma20_val = float(last["ma20"]) if pd.notna(last.get("ma20")) and float(last["ma20"]) > 0 else 20000.0
    n1_thr_yi = round(150.0 * (ma20_val / 20000.0), 1)
    is_hit = (f_yi >= n1_thr_yi) and (bias20 > 0.0) and (ret_1d > 0.0)

    if is_hit:
        lines = [
            f"🌙 <b>【15:15 N1 台指夜盤順勢多・進場指令】</b>（{today_str}）",
            f"🏆 5/5關認證主力｜A級風險預算 <b>{risk_pct*100:.2f}%</b>",
            "━━━━━━━━━━━━━━━━━━",
            f"• 外資現貨買超：<b>{f_yi:+.1f} 億</b> (動態門檻 ≥ +{n1_thr_yi:.1f}億｜MA20={ma20_val:,.0f}｜{f_src})",
            f"• 台指日盤收盤：<b>{tx_cl:,.0f}</b>（日漲跌 <b>{ret_1d:+.2f}%</b>｜月乖離 <b>{bias20:+.2f}%</b>）",
            f"• Parkinson5 波動：<b>{park5:.0f} 點</b>",
            "━━━━━━━━━━━━━━━━━━",
            f"🎯 <b>執行規格</b>：<b>15:15</b> 夜盤市價/限價做多 <b>{tmf_lots} 口微台 (TMF)</b>",
            f"🛡️ <b>夜盤硬停損</b>：進場價下方 <b>-{sl_pts:.0f} 點</b>（預掛智慧觸價停損）",
            "⏰ <b>標準平倉點</b>：若夜盤未觸損，於<b>下一交易日早盤 08:45 開盤平倉</b>",
        ]
        msg = "\n".join(lines)
        print(msg)
        send_tg(msg)
        if SIGNAL_QUEUE_PATH and not str(f_src).startswith("手動演練"):
            try:
                sig_id = f"LIVE_N1_{today_str}"
                seen = ""
                if os.path.exists(SIGNAL_QUEUE_PATH):
                    with open(SIGNAL_QUEUE_PATH, encoding="utf-8") as rf:
                        seen = rf.read()
                if sig_id not in seen:
                    payload = {
                        "signal_id": sig_id,
                        "strategy_key": "N1",
                        "strategy_name": "N1 台指夜盤順勢多",
                        "action": "Buy",
                        "lots": int(tmf_lots),
                        "reason": f"外資現貨 {f_yi:+.1f}億｜日漲跌 {ret_1d:+.2f}%｜月乖離 {bias20:+.2f}%",
                        "sl_price": f"進場價-{sl_pts:.0f}點",
                        "tp_price": "下一交易日早盤 08:45 開盤平倉",
                    }
                    with open(SIGNAL_QUEUE_PATH, "a", encoding="utf-8") as qf:
                        qf.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    print(f"✅ 已寫入訊號佇列: {sig_id}")
            except Exception as e:
                print(f"⚠️ 寫入訊號佇列失敗: {e}")
    else:
        status_line = (
            f"🌙 <b>[15:10 N1 夜盤雷達]</b>（{today_str}）今日<b>未觸發</b>觀望\n"
            f"└ 外資現貨 <b>{f_yi:+.1f}億</b>(需≥+150)｜日漲跌 <b>{ret_1d:+.2f}%</b>(需&gt;0)｜月乖離 <b>{bias20:+.2f}%</b>(需&gt;0)｜預備 {tmf_lots}口(SL {sl_pts:.0f}點)"
        )
        print(status_line)
        if IS_MANUAL_RUN or os.environ.get("N1_NOTIFY_FLAT", "1").strip() != "0":
            send_tg(status_line)


if __name__ == "__main__":
    main()
