import os
import re
import sys
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
from requests.adapters import HTTPAdapter
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    import daily_alpha_lab as dal
except Exception:
    dal = None

STOCK_CACHE_PATH = "data/stock_5y_cache.parquet"
DASHBOARD_DATA_PATH = "public/market_dashboard_data.json"
MARGIN_CACHE_PATH = "data/chip_margin_5y.parquet"
TDCC_CACHE_PATH = "data/chip_tdcc_5y.parquet"
CB_CACHE_PATH = "data/chip_cb_5y.parquet"
CBAS_CACHE_PATH = "data/chip_cbas_5y.parquet"
OUT_RADAR_JSON = "public/cb_sponsor_radar.json"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()


def resolve_finmind_token():
    for k in ("FINMIND_TOKEN", "FINMIND_API_TOKEN", "FINMIND_KEY"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    if dal is not None:
        for attr in ("FINMIND_TOKEN", "FINMIND_API_TOKEN", "TOKEN"):
            v = str(getattr(dal, attr, "") or "").strip()
            if v:
                return v
    return ""


FINMIND_TOKEN = resolve_finmind_token()

_SESSION = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=24, pool_maxsize=24, max_retries=2)
_SESSION.mount("https://", _ADAPTER)
_SESSION.mount("http://", _ADAPTER)


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    safe_html = (
        msg.replace("<b>", "__B_OPEN__").replace("</b>", "__B_CLOSE__")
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
            "disable_web_page_preview": True,
        }
        for attempt in range(3):
            try:
                resp = _SESSION.post(url, json=payload, timeout=20)
                if resp.status_code == 200:
                    break
                if resp.status_code == 400 and "parse entities" in resp.text:
                    plain_text = (
                        chunk.replace("<b>", "").replace("</b>", "")
                        .replace("<code>", "").replace("</code>", "")
                        .replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
                    )
                    r2 = _SESSION.post(
                        url,
                        json={"chat_id": TG_CHAT_ID, "text": plain_text, "disable_web_page_preview": True},
                        timeout=20,
                    )
                    if r2.status_code == 200:
                        break
            except Exception as e:
                print(f"⚠️ Telegram 推播異常 (第 {attempt + 1} 次): {e}")
            time.sleep(2 * (attempt + 1))


def finmind_query(dataset, data_id=None, start_date=None, end_date=None, timeout=20):
    params = {"dataset": dataset}
    if data_id:
        params["data_id"] = str(data_id)
    if start_date:
        params["start_date"] = str(start_date)
    if end_date:
        params["end_date"] = str(end_date)
    headers = {"Authorization": f"Bearer {FINMIND_TOKEN}"} if FINMIND_TOKEN else {}
    try:
        r = _SESSION.get(FINMIND_URL, params=params, headers=headers, timeout=timeout)
        js = r.json()
        st = int(js.get("status", r.status_code))
        if st != 200 and FINMIND_TOKEN:
            params["token"] = FINMIND_TOKEN
            r = _SESSION.get(FINMIND_URL, params=params, timeout=timeout)
            js = r.json()
            st = int(js.get("status", r.status_code))
        data = js.get("data", [])
        return st, (pd.DataFrame(data) if data else pd.DataFrame())
    except Exception:
        return 500, pd.DataFrame()


def parse_tdcc_df(raw_df, code):
    if raw_df.empty or "HoldingSharesLevel" not in raw_df.columns:
        return pd.DataFrame()
    d = raw_df.copy()
    d["date"] = d["date"].astype(str).str.slice(0, 10)
    d["pct"] = pd.to_numeric(d.get("percent", 0), errors="coerce").fillna(0.0)
    d["ppl"] = pd.to_numeric(d.get("people", 0), errors="coerce").fillna(0.0)
    lvl_str = d["HoldingSharesLevel"].astype(str).str.replace(",", "").str.strip()
    is_total = lvl_str.str.lower().str.contains("total|合計")

    def _is_big400(s):
        s_low = s.lower()
        if "total" in s_low or "合計" in s_low:
            return False
        nums = [int(x) for x in re.findall(r"\d+", s_low)]
        if not nums:
            return False
        if "more" in s_low or "以上" in s_low or "超過" in s_low:
            return any(n >= 400000 for n in nums)
        return nums[0] >= 400000

    big_grp = d[lvl_str.apply(_is_big400)].groupby("date", as_index=False)["pct"].sum().rename(columns={"pct": "tdcc_big400_pct"})
    if is_total.any():
        tot_grp = d[is_total].groupby("date", as_index=False)["ppl"].sum().rename(columns={"ppl": "tdcc_holders"})
    else:
        tot_grp = d.groupby("date", as_index=False)["ppl"].sum().rename(columns={"ppl": "tdcc_holders"})
    res = big_grp.merge(tot_grp, on="date", how="outer").sort_values("date").reset_index(drop=True)
    res["code"] = str(code)
    return res


def sync_m1_universe_sponsor_caches(start_5y, today_str):
    if not os.path.exists(STOCK_CACHE_PATH):
        print(f"⚠️ 找不到 {STOCK_CACHE_PATH}，略過 M1 籌碼快取同步。")
        return pd.DataFrame()

    full_cols = pd.read_parquet(STOCK_CACHE_PATH).columns
    id_c = "code" if "code" in full_cols else "stock_id"
    base_df = pd.read_parquet(STOCK_CACHE_PATH, columns=[id_c])
    codes = sorted(base_df[id_c].astype(str).str.strip().unique().tolist())
    codes_set = set(codes)
    os.makedirs("data", exist_ok=True)

    # 1. 融資融券增量同步
    old_m = pd.read_parquet(MARGIN_CACHE_PATH) if os.path.exists(MARGIN_CACHE_PATH) else pd.DataFrame()
    m_start = start_5y
    if not old_m.empty and old_m["code"].nunique() >= len(codes) // 2:
        last_d = str(old_m["date"].max())
        m_start = (pd.to_datetime(last_d) - timedelta(days=5)).strftime("%Y-%m-%d")

    print(f"🔄 [Sponsor快取 1/4] 同步融資融券 ({m_start} ~ {today_str})...")

    def _m_job(c):
        st, d = finmind_query("TaiwanStockMarginPurchaseShortSale", c, m_start, today_str)
        if st != 200 or d.empty or "MarginPurchaseTodayBalance" not in d.columns:
            return pd.DataFrame()
        sc = "ShortSaleTodayBalance" if "ShortSaleTodayBalance" in d.columns else None
        return pd.DataFrame({
            "code": str(c),
            "date": d["date"].astype(str).str.slice(0, 10),
            "margin_bal": pd.to_numeric(d["MarginPurchaseTodayBalance"], errors="coerce").fillna(0.0),
            "short_bal": pd.to_numeric(d[sc], errors="coerce").fillna(0.0) if sc else 0.0,
        })

    m_frames = [old_m] if not old_m.empty else []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for f in as_completed([ex.submit(_m_job, c) for c in codes]):
            r = f.result()
            if not r.empty:
                m_frames.append(r)
    if m_frames:
        mdf = pd.concat(m_frames, ignore_index=True).drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
        mdf.to_parquet(MARGIN_CACHE_PATH, index=False)

    # 2. 集保大戶週頻增量同步
    old_t = pd.read_parquet(TDCC_CACHE_PATH) if os.path.exists(TDCC_CACHE_PATH) else pd.DataFrame()
    need_tdcc = True
    t_start = start_5y
    if not old_t.empty and old_t["code"].nunique() >= len(codes) // 2:
        last_td = str(old_t["date"].max())
        if (pd.to_datetime(today_str) - pd.to_datetime(last_td)).days < 4:
            need_tdcc = False
            print(f"⚡ [Sponsor快取 2/4] 集保大戶已是最新週期 ({last_td})，免重複抓取。")
        else:
            t_start = (pd.to_datetime(last_td) - timedelta(days=10)).strftime("%Y-%m-%d")

    if need_tdcc:
        print(f"🔄 [Sponsor快取 2/4] 同步集保大戶股權分散表 ({t_start} ~ {today_str})...")
        t_frames = [old_t] if not old_t.empty else []
        with ThreadPoolExecutor(max_workers=12) as ex:
            for f in as_completed([ex.submit(lambda c: parse_tdcc_df(finmind_query("TaiwanStockHoldingSharesPer", c, t_start, today_str)[1], c), c) for c in codes]):
                r = f.result()
                if not r.empty:
                    t_frames.append(r)
        if t_frames:
            tdf = pd.concat(t_frames, ignore_index=True).drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
            tdf.to_parquet(TDCC_CACHE_PATH, index=False)

    # 3 & 4. 可轉債 CB 與 CBAS 增量同步
    _, info_df = finmind_query("TaiwanStockConvertibleBondInfo")
    if info_df.empty or "cb_id" not in info_df.columns:
        print("⚠️ 無法取得 TaiwanStockConvertibleBondInfo。")
        return pd.DataFrame()

    info_df["cb_id"] = info_df["cb_id"].astype(str).str.strip()
    info_df["under_code"] = info_df["cb_id"].str.slice(0, 4)
    due_s = info_df["DueDateOfConversion"].astype(str).str.slice(0, 10) if "DueDateOfConversion" in info_df.columns else pd.Series("", index=info_df.index)
    alive_5y = info_df[(due_s == "") | (due_s == "None") | (due_s == "nan") | (due_s >= start_5y)].copy()
    m1_cbs = sorted(alive_5y[alive_5y["under_code"].isin(codes_set)]["cb_id"].unique().tolist())

    if m1_cbs:
        old_cb = pd.read_parquet(CB_CACHE_PATH) if os.path.exists(CB_CACHE_PATH) else pd.DataFrame()
        cb_start = (pd.to_datetime(str(old_cb["date"].max())) - timedelta(days=5)).strftime("%Y-%m-%d") if not old_cb.empty else start_5y
        print(f"🔄 [Sponsor快取 3/4] 同步 M1 母體可轉債日線 ({cb_start} ~ {today_str})...")

        def _cb_m1_job(cb_code):
            st, d = finmind_query("TaiwanStockConvertibleBondDaily", cb_code, cb_start, today_str)
            if st != 200 or d.empty:
                return pd.DataFrame()
            cl_c = "close" if "close" in d.columns else ("Close" if "Close" in d.columns else None)
            vl_c = next((c for c in ("unit", "Trading_Volume", "volume") if c in d.columns), None)
            if not cl_c:
                return pd.DataFrame()
            sub = pd.DataFrame({
                "cb_id": str(cb_code), "code": str(cb_code)[:4],
                "date": d["date"].astype(str).str.slice(0, 10),
                "cb_close": pd.to_numeric(d[cl_c], errors="coerce").fillna(0.0),
                "cb_vol": pd.to_numeric(d[vl_c], errors="coerce").fillna(0.0) if vl_c else 0.0,
            })
            sub = sub[sub["cb_close"] > 0]
            if sub.empty:
                return pd.DataFrame()
            return sub.groupby(["cb_id", "code", "date"], as_index=False).agg(cb_close=("cb_close", "last"), cb_vol=("cb_vol", "sum"))

        cb_list = []
        with ThreadPoolExecutor(max_workers=12) as ex:
            for f in as_completed([ex.submit(_cb_m1_job, c) for c in m1_cbs]):
                r = f.result()
                if not r.empty:
                    cb_list.append(r)
        if cb_list:
            new_cb = pd.concat(cb_list, ignore_index=True).sort_values(["code", "date", "cb_vol"], ascending=[True, True, False])
            agg_new = new_cb.groupby(["code", "date"], as_index=False).agg(cb_close=("cb_close", "first"), cb_vol=("cb_vol", "sum"))
            full_cb = pd.concat([old_cb, agg_new], ignore_index=True) if not old_cb.empty else agg_new
            full_cb = full_cb.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
            full_cb.to_parquet(CB_CACHE_PATH, index=False)

        old_as = pd.read_parquet(CBAS_CACHE_PATH) if os.path.exists(CBAS_CACHE_PATH) else pd.DataFrame()
        as_start = (pd.to_datetime(str(old_as["date"].max())) - timedelta(days=5)).strftime("%Y-%m-%d") if not old_as.empty else start_5y
        print(f"🔄 [Sponsor快取 4/4] 同步 M1 母體 CBAS 拆解流 ({as_start} ~ {today_str})...")

        def _as_m1_job(qid):
            st, d = finmind_query("TaiwanAssetSwapOptionDaily", qid, as_start, today_str)
            if st != 200 or d.empty:
                return pd.DataFrame()
            amt_c = next((c for c in ("notional_amount", "trading_value", "amount", "unit") if c in d.columns), None)
            cnt_c = next((c for c in ("number_of_transactions", "no_of_transactions", "count") if c in d.columns), None)
            return pd.DataFrame({
                "code": str(qid)[:4],
                "date": d["date"].astype(str).str.slice(0, 10),
                "cbas_amt": pd.to_numeric(d[amt_c], errors="coerce").fillna(0.0) if amt_c else 1.0,
                "cbas_cnt": pd.to_numeric(d[cnt_c], errors="coerce").fillna(0.0) if cnt_c else 1.0,
            })

        as_list = []
        with ThreadPoolExecutor(max_workers=12) as ex:
            for f in as_completed([ex.submit(_as_m1_job, c) for c in m1_cbs]):
                r = f.result()
                if not r.empty:
                    as_list.append(r)
        if as_list:
            agg_as = pd.concat(as_list, ignore_index=True).groupby(["code", "date"], as_index=False).agg(cbas_amt=("cbas_amt", "sum"), cbas_cnt=("cbas_cnt", "sum"))
            full_as = pd.concat([old_as, agg_as], ignore_index=True) if not old_as.empty else agg_as
            full_as = full_as.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
            full_as.to_parquet(CBAS_CACHE_PATH, index=False)

    return info_df


def load_dashboard_name_and_v7():
    name_map, v7_bs_map = {}, {}
    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                dash = json.load(f)
            for c, inf in dash.get("all_quotes", {}).items():
                name_map[str(c).strip()] = str(inf.get("n", "")).strip()
            for s in dash.get("v7_stocks", []):
                c = str(s.get("c", "")).strip()
                if s.get("n"):
                    name_map[c] = str(s["n"]).strip()
                v7_bs_map[c] = int(s.get("bs", 0) or 0)
        except Exception:
            pass
    return name_map, v7_bs_map


def _group_cb_records_by_stock(records, exclude_codes=None):
    """將同一檔現貨母股的多檔異動可轉債自動合併為單一母股卡片（例如 35266 + 35267 合併為 3526 凡甲 雙債共振）"""
    exclude_codes = exclude_codes or set()
    grouped = {}
    order = []
    for r in records:
        uc = str(r["code"]).strip()
        if uc in exclude_codes:
            continue
        if uc not in grouped:
            grouped[uc] = {"lead": r, "cbs": [r]}
            order.append(uc)
        else:
            grouped[uc]["cbs"].append(r)
            if r["score"] > grouped[uc]["lead"]["score"]:
                grouped[uc]["lead"] = r
    return [grouped[uc] for uc in order]


def _describe_single_cb_trigger(cb_rec):
    parts = [f"債<code>{cb_rec['cb_id']}</code>收<b>{cb_rec['cb_close']}</b>"]
    if cb_rec["cb_vol_r20"] >= 1.8:
        parts.append(f"爆量<b>{cb_rec['cb_vol_r20']}x</b>({cb_rec['cb_vol']}張)")
    else:
        parts.append(f"量{cb_rec['cb_vol']}張")
    if cb_rec["cbas_z60"] >= 1.5:
        parts.append(f"CBAS看漲拆解<b>{cb_rec['cbas_z60']:+.1f}σ</b>")
    if cb_rec.get("conv_premium_pct") is not None:
        parts.append(f"溢價{cb_rec['conv_premium_pct']:+.1f}%")
    return "・".join(parts)


def _diagnose_tier_b_caution(lead_rec):
    """自動診斷為何該股落入 B 級觀察區，直接點出風險避免研究員盲目接刀"""
    warns = []
    bias = float(lead_rec.get("bias_ma20_pct", 0.0))
    tdcc = float(lead_rec.get("tdcc_big400_chg2w", 0.0))
    m10 = float(lead_rec.get("margin_chg_10d_pct", 0.0))
    vbs = int(lead_rec.get("v7_bs", 0) or 0)

    if bias < -4.0:
        warns.append(f"⚠️現貨破月線弱勢({bias:+.1f}%・勿急接刀)")
    elif bias > 9.0:
        warns.append(f"⚠️短線乖離偏高({bias:+.1f}%・勿追高)")
    if tdcc < -0.20:
        warns.append(f"⚠️400張大戶減碼({tdcc:+.2f}%)")
    if m10 >= 10.0:
        warns.append(f"⚠️10日散戶融資大增({m10:+.1f}%)")
    if vbs >= 2:
        warns.append(f"⚠️短線分點惡化({vbs}分)")
    if not warns:
        warns.append("現貨大戶尚未明顯加碼(先放觀察)")
    return " / ".join(warns)


def format_cb_cbas_telegram_message(latest_d, total_scanned_cbs, tier_a, tier_b):
    """標題下第一行直接寫多方研究結論、合併同公司多檔可轉債，並標明 B 級風險原因"""
    a_groups = _group_cb_records_by_stock(tier_a)
    a_codes = {g["lead"]["code"] for g in a_groups}
    b_groups = _group_cb_records_by_stock(tier_b, exclude_codes=a_codes)

    header = f"💎 <b>【晚間波段挖寶｜CB/CBAS 可轉債大戶鎖倉雷達】</b>（{latest_d}）"

    if a_groups:
        top_a_labels = []
        for g in a_groups[:3]:
            ld = g["lead"]
            cb_cnt_tag = f"/{len(g['cbs'])}債齊點火" if len(g["cbs"]) >= 2 else ""
            top_a_labels.append(f"{ld['code']} {ld['stock_name']}(現{ld['stock_close']}{cb_cnt_tag})")
        more_a = f" 等{len(a_groups)}檔" if len(a_groups) > 3 else ""
        conclusion = (
            f"👉 <b>結論：🔥 優先納入基本面做多研究 {len(a_groups)} 檔 ➔ {'、'.join(top_a_labels)}{more_a}</b>"
            f"（債市點火＋現貨大戶吸籌共振；下方 B 級僅供觀察勿直接接刀）"
        )
    elif b_groups:
        conclusion = (
            f"👉 <b>結論：⚪ 今日無「債＋股大戶共振」之 A 級首選</b>"
            f"（下方 B 級 {len(b_groups)} 檔僅可轉債單邊異動、現貨籌碼未跟上，先觀察勿盲買）"
        )
    else:
        conclusion = "👉 <b>結論：⚪ 今日全市場可轉債無顯著甜蜜區爆量或 CBAS 鎖倉異動</b>"

    lines = [header, conclusion, "━━━━━━━━━━━━━━━━━━"]

    if a_groups:
        lines.append(f"🔥 <b>【A級｜優先研究做多】（共 {len(a_groups)} 檔母股｜債市鎖碼＋現貨大戶吸籌／資減）</b>")
        for idx, g in enumerate(a_groups[:5], 1):
            ld = g["lead"]
            cbs = g["cbs"]
            ma20_ref = round(ld["stock_close"] / max(0.2, (1.0 + ld["bias_ma20_pct"] / 100.0)), 2)
            multi_badge = f" 🔥<b>{len(cbs)}檔可轉債同步點火</b>" if len(cbs) >= 2 else ""
            cb_desc = " ； ".join([_describe_single_cb_trigger(c) for c in cbs[:3]])
            lines.append(
                f"{idx}. 🔥 <code>{ld['code']}</code> <b>{ld['stock_name']}</b>{multi_badge}｜現貨 <b>{ld['stock_close']}</b> ({ld['stock_ret_pct']:+.1f}%)｜🛡️月線支撐參考 <b>{ma20_ref}</b>\n"
                f"   ├ 債市訊號：{cb_desc}\n"
                f"   └ 現貨驗證：400張大戶2週 <b>{ld['tdcc_big400_chg2w']:+.2f}%</b> ｜ 10日融資 <b>{ld['margin_chg_10d_pct']:+.1f}%</b> ｜ 月乖離 {ld['bias_ma20_pct']:+.1f}%"
            )
    else:
        lines.append("🔥 <b>【A級｜優先研究做多】</b>今日無同時滿足「債市點火＋現貨大戶未減碼」之標的。")

    if b_groups:
        lines.append("──────────────────")
        lines.append(f"⚡ <b>【B級｜僅供觀察勿盲買】（共 {len(b_groups)} 檔母股｜單純債市異動，留意下方現貨風險）</b>")
        for idx, g in enumerate(b_groups[:4], 1):
            ld = g["lead"]
            cbs = g["cbs"]
            cb_desc = " ； ".join([_describe_single_cb_trigger(c) for c in cbs[:2]])
            caution_txt = _diagnose_tier_b_caution(ld)
            lines.append(
                f"{idx}. ⚡ <code>{ld['code']}</code> <b>{ld['stock_name']}</b>｜現貨 <b>{ld['stock_close']}</b> ({ld['stock_ret_pct']:+.1f}%・月乖離 {ld['bias_ma20_pct']:+.1f}%)\n"
                f"   ├ 債市異動：{cb_desc}\n"
                f"   └ 暫列B級原因：{caution_txt}"
            )

    lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        f"🔎 掃描母體：全市場 <b>{total_scanned_cbs} 檔</b>現役可轉債（註：本榜為<b>多方波段研究</b>線索，非當沖放空訊號）",
    ])
    return "\n".join(lines)


def run_full_market_cb_cbas_radar(info_df, today_str):
    if info_df.empty:
        return

    due_s = info_df["DueDateOfConversion"].astype(str).str.slice(0, 10) if "DueDateOfConversion" in info_df.columns else pd.Series("", index=info_df.index)
    active_info = info_df[
        (info_df["cb_id"].str.len() >= 5)
        & (info_df["under_code"].str.isdigit())
        & (~info_df["under_code"].str.startswith("00"))
        & ((due_s == "") | (due_s == "None") | (due_s == "nan") | (due_s >= today_str))
    ].copy()

    cb_name_map, conv_p_map = {}, {}
    conv_col = next((c for c in ("ConversionPrice", "ConvertPrice", "conversion_price") if c in active_info.columns), None)
    for _, r in active_info.iterrows():
        cid = str(r["cb_id"]).strip()
        cb_name_map[cid] = str(r.get("cb_name", cid)).strip()
        if conv_col and pd.notna(r.get(conv_col)):
            try:
                cp = float(r[conv_col])
                if cp > 0:
                    conv_p_map[cid] = cp
            except Exception:
                pass

    try:
        r_tp = _SESSION.get("https://www.tpex.org.tw/openapi/v1/bond_cb_daily_result", timeout=10)
        if r_tp.status_code == 200:
            for it in r_tp.json():
                cid = str(it.get("BondCode") or "").strip()
                if not cid:
                    continue
                if it.get("BondName"):
                    cb_name_map[cid] = str(it["BondName"]).strip()
                for ck in ("ConversionPrice", "ConvertPrice"):
                    if it.get(ck):
                        try:
                            cp = float(str(it[ck]).replace(",", ""))
                            if cp > 0:
                                conv_p_map[cid] = cp
                        except Exception:
                            pass
    except Exception:
        pass

    active_cbs = sorted(active_info["cb_id"].unique().tolist())
    radar_start = (pd.to_datetime(today_str) - timedelta(days=115)).strftime("%Y-%m-%d")
    print(f"📡 [全市場私房雷達] 掃描全市場 {len(active_cbs)} 檔現役可轉債 CB 與 CBAS 近季價量...")

    def _cb_scan(cid):
        st, d = finmind_query("TaiwanStockConvertibleBondDaily", cid, radar_start, today_str)
        if st != 200 or d.empty:
            return pd.DataFrame()
        cl_c = "close" if "close" in d.columns else ("Close" if "Close" in d.columns else None)
        vl_c = next((c for c in ("unit", "Trading_Volume", "volume") if c in d.columns), None)
        if not cl_c:
            return pd.DataFrame()
        sub = pd.DataFrame({
            "cb_id": str(cid),
            "date": d["date"].astype(str).str.slice(0, 10),
            "cb_close": pd.to_numeric(d[cl_c], errors="coerce").fillna(0.0),
            "cb_vol": pd.to_numeric(d[vl_c], errors="coerce").fillna(0.0) if vl_c else 0.0,
        })
        sub = sub[sub["cb_close"] > 0]
        if sub.empty:
            return pd.DataFrame()
        return sub.groupby(["cb_id", "date"], as_index=False).agg(cb_close=("cb_close", "last"), cb_vol=("cb_vol", "sum"))

    cb_rows = []
    with ThreadPoolExecutor(max_workers=14) as ex:
        for f in as_completed([ex.submit(_cb_scan, c) for c in active_cbs]):
            r = f.result()
            if not r.empty:
                cb_rows.append(r)

    if not cb_rows:
        print("⚠️ 全市場 CB 日線掃描結果為空。")
        return

    all_cb_df = pd.concat(cb_rows, ignore_index=True)
    cal_dates = sorted(all_cb_df["date"].unique().tolist())
    latest_d = cal_dates[-1]
    manual_run = (os.environ.get("GITHUB_EVENT_NAME", "") == "workflow_dispatch") or ("--force" in sys.argv)
    if (not manual_run) and os.path.exists(OUT_RADAR_JSON):
        try:
            with open(OUT_RADAR_JSON, "r", encoding="utf-8") as f:
                if str(json.load(f).get("signal_date", "")).strip() >= latest_d:
                    print(f"⏭️ 可轉債最新交易日 ({latest_d}) 雷達已推播過，自動靜音跳過。")
                    return
        except Exception:
            pass
    prev_20_dates = set(cal_dates[-21:-1]) if len(cal_dates) >= 6 else set(cal_dates[:-1])

    today_cbs = all_cb_df[(all_cb_df["date"] == latest_d) & (all_cb_df["cb_close"] >= 98.0) & (all_cb_df["cb_close"] <= 138.0)].copy()
    cand_cb_ids = sorted(today_cbs["cb_id"].unique().tolist())

    def _cbas_scan(cid):
        st, d = finmind_query("TaiwanAssetSwapOptionDaily", cid, radar_start, today_str)
        if st != 200 or d.empty:
            return cid, 0.0, 0.0
        amt_c = next((c for c in ("notional_amount", "trading_value", "amount", "unit") if c in d.columns), None)
        if not amt_c:
            return cid, 0.0, 0.0
        s = d.groupby(d["date"].astype(str).str.slice(0, 10))[amt_c].apply(lambda x: pd.to_numeric(x, errors="coerce").fillna(0.0).sum())
        s_cal = s.reindex(cal_dates[-65:], fill_value=0.0)
        s5 = s_cal.rolling(5, min_periods=1).sum()
        cur_5d = float(s5.iloc[-1])
        if cur_5d <= 0 or len(s5) < 15:
            return cid, 0.0, 0.0
        hist_std = float(s5.std(ddof=1))
        z60 = (cur_5d - float(s5.mean())) / hist_std if hist_std > 1e-9 else 0.0
        return cid, cur_5d, round(z60, 2)

    cbas_map = {}
    with ThreadPoolExecutor(max_workers=14) as ex:
        for f in as_completed([ex.submit(_cbas_scan, c) for c in cand_cb_ids]):
            cid, amt5, z60 = f.result()
            cbas_map[cid] = (amt5, z60)

    shortlist = []
    by_cb = {cid: grp.sort_values("date") for cid, grp in all_cb_df[all_cb_df["cb_id"].isin(cand_cb_ids)].groupby("cb_id")}
    for cid, grp in by_cb.items():
        last_r = grp.iloc[-1]
        cb_cl = float(last_r["cb_close"])
        cb_vl = float(last_r["cb_vol"])
        prev_cl = float(grp.iloc[-2]["cb_close"]) if len(grp) >= 2 else cb_cl
        cb_ret = (cb_cl - prev_cl) / prev_cl * 100.0 if prev_cl > 0 else 0.0
        prev20_sum = float(grp[grp["date"].isin(prev_20_dates)]["cb_vol"].sum())
        vm20 = max(prev20_sum / max(1, len(prev_20_dates)), 5.0)
        vol_r20 = round(cb_vl / vm20, 2)
        amt5, cbas_z = cbas_map.get(cid, (0.0, 0.0))

        is_cb_hit = (100.5 <= cb_cl <= 129.0) and (cb_vl >= 18.0) and (vol_r20 >= 2.0)
        is_cbas_hit = (99.0 <= cb_cl <= 135.0) and (amt5 > 0) and (cbas_z >= 1.6)
        if is_cb_hit or is_cbas_hit:
            shortlist.append({
                "cb_id": cid,
                "cb_name": cb_name_map.get(cid, cid),
                "code": cid[:4],
                "cb_close": round(cb_cl, 2),
                "cb_ret_pct": round(cb_ret, 2),
                "cb_vol": int(round(cb_vl)),
                "cb_vol_r20": vol_r20,
                "cbas_z60": cbas_z,
                "conv_price": conv_p_map.get(cid),
            })

    name_map, v7_bs_map = load_dashboard_name_and_v7()
    under_codes = sorted({x["code"] for x in shortlist})
    stk_start = (pd.to_datetime(today_str) - timedelta(days=65)).strftime("%Y-%m-%d")

    def _under_chip_job(uc):
        info = {"stock_close": 0.0, "stock_ret": 0.0, "bias20": 0.0, "tdcc_chg2w": 0.0, "holder_chg2w": 0.0, "m_chg10d": 0.0}
        _, sp = finmind_query("TaiwanStockPrice", uc, stk_start, today_str)
        if not sp.empty and "close" in sp.columns:
            sp = sp.sort_values("date").drop_duplicates("date", keep="last")
            cl_s = pd.to_numeric(sp["close"], errors="coerce").dropna()
            if len(cl_s) >= 5:
                cur_c = float(cl_s.iloc[-1])
                prv_c = float(cl_s.iloc[-2]) if len(cl_s) >= 2 else cur_c
                ma20 = float(cl_s.tail(20).mean())
                info["stock_close"] = round(cur_c, 2)
                info["stock_ret"] = round((cur_c - prv_c) / prv_c * 100.0, 2) if prv_c > 0 else 0.0
                info["bias20"] = round((cur_c - ma20) / ma20 * 100.0, 2) if ma20 > 0 else 0.0

        _, td_raw = finmind_query("TaiwanStockHoldingSharesPer", uc, stk_start, today_str)
        td = parse_tdcc_df(td_raw, uc)
        if len(td) >= 3:
            info["tdcc_chg2w"] = round(float(td["tdcc_big400_pct"].iloc[-1] - td["tdcc_big400_pct"].iloc[-3]), 2)
            h_prev = float(td["tdcc_holders"].iloc[-3])
            if h_prev > 0:
                info["holder_chg2w"] = round((float(td["tdcc_holders"].iloc[-1]) - h_prev) / h_prev * 100.0, 2)

        _, mg = finmind_query("TaiwanStockMarginPurchaseShortSale", uc, stk_start, today_str)
        if not mg.empty and "MarginPurchaseTodayBalance" in mg.columns:
            mg = mg.sort_values("date").drop_duplicates("date", keep="last")
            mb = pd.to_numeric(mg["MarginPurchaseTodayBalance"], errors="coerce").fillna(0.0)
            if len(mb) >= 11 and float(mb.iloc[-11]) >= 200:
                info["m_chg10d"] = round((float(mb.iloc[-1]) - float(mb.iloc[-11])) / float(mb.iloc[-11]) * 100.0, 1)
        return uc, info

    under_map = {}
    if under_codes:
        with ThreadPoolExecutor(max_workers=12) as ex:
            for f in as_completed([ex.submit(_under_chip_job, u) for u in under_codes]):
                uc, inf = f.result()
                under_map[uc] = inf

    tier_a, tier_b = [], []
    for item in shortlist:
        uc = item["code"]
        uinf = under_map.get(uc, {})
        if uinf.get("stock_close", 0) <= 0:
            continue
        v7_bs = v7_bs_map.get(uc, 0)
        bias20 = uinf["bias20"]
        if v7_bs >= 3 or bias20 > 11.0:
            continue

        cp = item.get("conv_price")
        prem_pct = None
        if cp and cp > 0:
            parity = (uinf["stock_close"] / cp) * 100.0
            prem_pct = round((item["cb_close"] - parity) / parity * 100.0, 1) if parity > 0 else None

        sname = name_map.get(uc) or re.sub(r"[一二三四五六七八九十\d]+.*$", "", item["cb_name"]).strip() or uc

        # 防呆升級：A 級共振嚴格要求 400 張大戶近 2 週未明顯減碼 (>= -0.2%)，避免資減但大戶同步出貨股混入
        no_big_holder_dump = uinf["tdcc_chg2w"] >= -0.20
        has_chip_tailwind = no_big_holder_dump and ((uinf["tdcc_chg2w"] >= 0.50) or (uinf["m_chg10d"] <= -4.0))

        score = (
            min(item["cb_vol_r20"], 8.0) * 1.2
            + max(0.0, item["cbas_z60"]) * 2.0
            + (uinf["tdcc_chg2w"] * 2.5 if uinf["tdcc_chg2w"] >= 0 else uinf["tdcc_chg2w"] * 1.2)
            + (1.5 if uinf["m_chg10d"] <= -4.0 else 0.0)
        )

        rec = {
            **item,
            "stock_name": sname,
            "stock_close": uinf["stock_close"],
            "stock_ret_pct": uinf["stock_ret"],
            "bias_ma20_pct": bias20,
            "conv_premium_pct": prem_pct,
            "tdcc_big400_chg2w": uinf["tdcc_chg2w"],
            "tdcc_holder_chg2w_pct": uinf["holder_chg2w"],
            "margin_chg_10d_pct": uinf["m_chg10d"],
            "v7_bs": v7_bs,
            "score": round(score, 2),
        }
        if has_chip_tailwind and v7_bs < 2 and (-4.0 <= bias20 <= 9.0):
            rec["tier"] = "A_RESONANCE"
            tier_a.append(rec)
        else:
            rec["tier"] = "B_WATCH"
            tier_b.append(rec)

    tier_a.sort(key=lambda x: -x["score"])
    tier_b.sort(key=lambda x: -x["score"])

    now_tw = datetime.utcnow() + timedelta(hours=8)
    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "signal_date": latest_d,
        "scanned_active_cbs": len(active_cbs),
        "tier_a_resonance": tier_a[:10],
        "tier_b_watch": tier_b[:10],
    }
    os.makedirs(os.path.dirname(OUT_RADAR_JSON), exist_ok=True)
    with open(OUT_RADAR_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    msg = format_cb_cbas_telegram_message(latest_d, len(active_cbs), tier_a, tier_b)
    print(msg)
    send_tg(msg)


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    manual_run = (os.environ.get("GITHUB_EVENT_NAME", "") == "workflow_dispatch") or ("--force" in sys.argv)

    if not FINMIND_TOKEN:
        print("⚠️ 警告：未偵測到 FINMIND_TOKEN，Sponsor 專屬資料表可能受限！")

    # 休市日秒級早退鎖：先探測 2330 最新收盤交易日，若未推進則免重掃 400+ 檔可轉債與重複推播
    if (not manual_run) and os.path.exists(OUT_RADAR_JSON):
        try:
            with open(OUT_RADAR_JSON, "r", encoding="utf-8") as f:
                prev_cb_d = str(json.load(f).get("signal_date", "")).strip()
            probe_start = (now_tw - timedelta(days=14)).strftime("%Y-%m-%d")
            st_p, df_p = finmind_query("TaiwanStockPrice", "2330", probe_start, today_str)
            if st_p == 200 and (not df_p.empty) and "date" in df_p.columns:
                latest_mkt_d = str(df_p["date"].astype(str).str.slice(0, 10).max())
                if prev_cb_d and latest_mkt_d and (latest_mkt_d <= prev_cb_d):
                    print(f"⏭️ 台股今日休市或最新交易日 ({latest_mkt_d}) CB/CBAS 雷達已推播過，自動靜音跳過。")
                    return
        except Exception as e:
            print(f"⚠️ CB 休市探測略過：{e}")

    info_df = sync_m1_universe_sponsor_caches(start_5y, today_str)
    run_full_market_cb_cbas_radar(info_df, today_str)


if __name__ == "__main__":
    main()
