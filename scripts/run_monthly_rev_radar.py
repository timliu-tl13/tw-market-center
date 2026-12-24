import os
import re
import sys
import json
import time
import base64
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
from requests.adapters import HTTPAdapter
import urllib3
import numpy as np
import pandas as pd
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    import daily_alpha_lab as dal
except Exception:
    dal = None

CORE_STOCK_CACHE_PATH = "data/stock_5y_cache.parquet"
FULL_STOCK_CACHE_PATH = "data/full_market_stock_5y.parquet"
REV_CACHE_PATH = "data/monthly_revenue_5y.parquet"
FULL_REV_CACHE_PATH = "data/full_market_rev_5y.parquet"

DASHBOARD_DATA_PATH = "public/market_dashboard_data.json"
REGIME_PATH = "public/market_regime_backtest.json"
SECTOR_MAP_PATH = "scripts/sector_mapping.json"
LEGACY_PLAIN_RADAR_JSON = "public/monthly_rev_radar.json"
ENCRYPTED_RADAR_VAULT_PATH = "public/monthly_rev_radar_vault.json"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TWSE_OPENAPI_REV_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap05_L"
TPEX_OPENAPI_REV_URL = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"
MOPS_STATIC_HOSTS = ("https://mopsov.twse.com.tw", "https://mops.twse.com.tw")

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
ALPHA_LAB_PASSWORD = (
    os.environ.get("ALPHA_LAB_PASSWORD", "").strip()
    or (str(getattr(dal, "ALPHA_LAB_PASSWORD", "") or "").strip() if dal is not None else "")
)

MIN_PRICE = 12.0
MIN_TURNOVER_NTD = 15_000_000      # 多方最低流動性：20日均成交值 >= 1,500 萬
LARGE_CAP_TURNOVER = 100_000_000   # 中大型長尾 vs 中小型爆發分界：20日均成交值 >= 1 億
PAIR_SHORT_TURNOVER = 25_000_000   # LS2 同族群掉單放空門檻：20日均成交值 >= 2,500 萬
WARMUP_TRADING_DAYS = 480          # 股價歷史新高至少 ~2 年日線暖機
WARMUP_REV_MONTHS = 24             # 月營收歷史新高至少 24 個月暖機
FINALE_COVERAGE_COUNT = 1400       # 當月已揭露家數達標時自動附掛月度收官同族群總表

# 排除跨產業聯盟／事件題材／大雜燴概念標籤參與「同業搶單 vs 掉單」配對
THEMATIC_SECTOR_KEYWORDS = (
    "概念", "受惠", "防疫", "疫情", "寒冬", "集團", "聯盟", "MIH",
    "中國車市", "北美房屋", "農金", "電動車", "資產", "高殖利",
    "奧運", "世足", "選舉", "解封", "通膨", "升息", "降息", "災後", "重建", "碳權",
)

# 未收錄於 107 細產業時，僅允許業務同質性高之官方分類參與同業配對
HOMOGENEOUS_OFFICIAL_PAIR_CATS = {
    "資訊服務業", "電器電纜", "造紙工業", "水泥工業", "玻璃陶瓷",
    "橡膠工業", "塑膠工業", "油電燃氣", "金融保險業", "鋼鐵工業",
    "建材營造", "觀光餐旅", "紡織纖維", "食品工業",
}

COMMON_STOCK_NAME_ALIASES = {
    "世界先進": "5347",
    "日月光": "3711",
    "京元電": "2449",
    "東鋼": "2006",
    "鮮活": "1256",
    "盛瑜": "2029",
    "基世德": "6641",
    "91APP": "6741",
    "上緯": "3708",
    "同致": "3552",
    "胡連": "6279",
    "世芯": "3661",
    "創意": "3443",
    "力旺": "3529",
    "M31": "6643",
    "晶心科": "6533",
    "愛普": "6531",
    "矽力": "6415",
    "矽力杰": "6415",
    "譜瑞": "4966",
    "祥碩": "5269",
    "信驊": "5274",
    "智原": "3035",
    "巨有": "8227",
    "神盾": "6462",
    "安國": "8054",
    "藥華": "6446",
    "保瑞": "6472",
    "美時": "1795",
    "大江": "8436",
    "葡萄王": "1707",
    "生展": "8279",
    "富邦媒": "8454",
    "網家": "8044",
    "慧洋": "2637",
    "亞德客": "1590",
    "永冠": "1589",
    "鈺齊": "9802",
    "佐登": "4190",
    "麗豐": "4137",
    "乙盛": "5243",
    "英利": "2239",
    "廣華": "1338",
    "美食": "2723",
    "KY-美食": "2723",
    "中租": "5871",
    "臻鼎": "4958",
    "譜瑞-KY": "4966",
    "貿聯": "3665",
    "康控": "4943",
    "GIS": "6456",
    "業成": "6456",
    "TPK": "3673",
    "宸鴻": "3673",
    "譜瑞KY": "4966",
}


def is_manual_dispatch():
    return (
        os.environ.get("GITHUB_EVENT_NAME", "") == "workflow_dispatch"
        or ("--force" in sys.argv)
    )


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


def _json_default(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def decrypt_rev_radar_vault():
    if not os.path.exists(ENCRYPTED_RADAR_VAULT_PATH) or not ALPHA_LAB_PASSWORD:
        return None
    try:
        with open(ENCRYPTED_RADAR_VAULT_PATH, "r", encoding="utf-8") as f:
            v = json.load(f)
        salt = base64.b64decode(v["salt"])
        iv = base64.b64decode(v["iv"])
        ct = base64.b64decode(v["ct"])
        kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=int(v.get("iter", 150000)))
        plain = AESGCM(kdf.derive(ALPHA_LAB_PASSWORD.encode("utf-8"))).decrypt(iv, ct, None)
        return json.loads(plain.decode("utf-8"))
    except Exception as e:
        print(f"⚠️ 解密 {ENCRYPTED_RADAR_VAULT_PATH} 警告：{e}")
        return None


def save_rev_radar_output(payload):
    """
    若已設定 ALPHA_LAB_PASSWORD，以 AES-256-GCM (PBKDF2-SHA256 150,000 次) 加密寫入 public/monthly_rev_radar_vault.json，
    並自動移除舊版明文 public/monthly_rev_radar.json，確保網頁公開目錄零策略外洩。
    """
    os.makedirs(os.path.dirname(ENCRYPTED_RADAR_VAULT_PATH) or ".", exist_ok=True)
    if ALPHA_LAB_PASSWORD:
        raw_bytes = json.dumps(payload, ensure_ascii=False, default=_json_default).encode("utf-8")
        salt, iv = os.urandom(16), os.urandom(12)
        kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=150000)
        ct_bytes = AESGCM(kdf.derive(ALPHA_LAB_PASSWORD.encode("utf-8"))).encrypt(iv, raw_bytes, None)
        vault_obj = {
            "v": 1,
            "alg": "AES-256-GCM",
            "kdf": "PBKDF2-SHA256",
            "iter": 150000,
            "salt": base64.b64encode(salt).decode("ascii"),
            "iv": base64.b64encode(iv).decode("ascii"),
            "ct": base64.b64encode(ct_bytes).decode("ascii"),
            "updated_at": payload.get("updated_at", ""),
        }
        with open(ENCRYPTED_RADAR_VAULT_PATH, "w", encoding="utf-8") as f:
            json.dump(vault_obj, f, ensure_ascii=False, separators=(",", ":"))
        if os.path.exists(LEGACY_PLAIN_RADAR_JSON):
            try:
                os.remove(LEGACY_PLAIN_RADAR_JSON)
                print(f"🔒 已升級為 AES-256-GCM 加密金庫並移除舊版明文檔：{LEGACY_PLAIN_RADAR_JSON}")
            except Exception:
                pass
    else:
        print("⚠️ 未偵測到 ALPHA_LAB_PASSWORD，暫以明文 JSON 寫入（建議於 Workflow 設定 secrets.ALPHA_LAB_PASSWORD）。")
        with open(LEGACY_PLAIN_RADAR_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)


def load_radar_state():
    """優先從 AES-256-GCM 加密金庫讀取已讀狀態，無縫銜接舊版明文 JSON 之已讀紀錄"""
    default_st = {"seen_by_ym": {}, "finale_sent_ym": []}
    dec = decrypt_rev_radar_vault()
    if isinstance(dec, dict) and isinstance(dec.get("state"), dict):
        st = dec["state"]
        st.setdefault("seen_by_ym", {})
        st.setdefault("finale_sent_ym", [])
        return st

    if os.path.exists(LEGACY_PLAIN_RADAR_JSON):
        try:
            with open(LEGACY_PLAIN_RADAR_JSON, "r", encoding="utf-8") as f:
                js = json.load(f)
            st = js.get("state")
            if isinstance(st, dict):
                st.setdefault("seen_by_ym", {})
                st.setdefault("finale_sent_ym", [])
                return st
        except Exception:
            pass
    return default_st


def sfloat(val, default=0.0):
    if val is None:
        return default
    s = str(val).replace(",", "").replace("+", "").replace("%", "").replace("&nbsp;", "").strip()
    if s in ("", "-", "--", "---", "N/A", "nan", "None", "null", "不適用"):
        return default
    try:
        v = float(s)
        return default if np.isnan(v) else v
    except Exception:
        return default


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("⚠️ 未設定 TG_BOT_TOKEN 或 TG_CHAT_ID，略過 Telegram 發送。")
        return False
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    safe_html = (
        msg.replace("<b>", "__B_OPEN__").replace("</b>", "__B_CLOSE__")
        .replace("<code>", "__C_OPEN__").replace("</code>", "__C_CLOSE__")
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace("__B_OPEN__", "<b>").replace("__B_CLOSE__", "</b>")
        .replace("__C_OPEN__", "<code>").replace("__C_CLOSE__", "</code>")
    )
    ok_all = True
    for chunk in [safe_html[i:i + 3800] for i in range(0, len(safe_html), 3800)]:
        payload = {
            "chat_id": TG_CHAT_ID,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        sent = False
        for attempt in range(3):
            try:
                resp = _SESSION.post(url, json=payload, timeout=20)
                if resp.status_code == 200:
                    sent = True
                    break
                if resp.status_code == 400 and "parse entities" in resp.text:
                    plain = (
                        chunk.replace("<b>", "").replace("</b>", "")
                        .replace("<code>", "").replace("</code>", "")
                        .replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
                    )
                    r2 = _SESSION.post(
                        url,
                        json={"chat_id": TG_CHAT_ID, "text": plain, "disable_web_page_preview": True},
                        timeout=20,
                    )
                    if r2.status_code == 200:
                        sent = True
                        break
            except Exception as e:
                print(f"⚠️ Telegram 發送異常 (第 {attempt + 1} 次): {e}")
            time.sleep(2 * (attempt + 1))
        if not sent:
            ok_all = False
    return ok_all


def finmind_get(dataset, data_id=None, start_date=None, end_date=None, timeout=22):
    params = {"dataset": dataset}
    if data_id:
        params["data_id"] = str(data_id)
    if start_date:
        params["start_date"] = str(start_date)
    if end_date:
        params["end_date"] = str(end_date)
    headers = {"Authorization": f"Bearer {FINMIND_TOKEN}"} if FINMIND_TOKEN else {}
    for attempt in range(3):
        try:
            r = _SESSION.get(FINMIND_URL, params=params, headers=headers, timeout=timeout)
            js = r.json()
            st = int(js.get("status", r.status_code))
            if st != 200 and FINMIND_TOKEN and "token" not in params:
                params["token"] = FINMIND_TOKEN
                r = _SESSION.get(FINMIND_URL, params=params, timeout=timeout)
                js = r.json()
                st = int(js.get("status", r.status_code))
            if st == 200:
                data = js.get("data", [])
                return 200, (pd.DataFrame(data) if data else pd.DataFrame())
            if "limit" in str(js.get("msg", "")).lower() or st == 429:
                time.sleep(4 * (attempt + 1))
                continue
            return st, pd.DataFrame()
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return 500, pd.DataFrame()


def ym_idx_to_str(ym_idx):
    y = (int(ym_idx) - 1) // 12
    m = int(ym_idx) - y * 12
    return f"{y:04d}-{m:02d}"


def ym_idx_to_year_month(ym_idx):
    y = (int(ym_idx) - 1) // 12
    m = int(ym_idx) - y * 12
    return y, m


def parse_roc_or_ad_ym(raw_ym):
    s = re.sub(r"[^0-9]", "", str(raw_ym or "").strip())
    if len(s) == 5:
        y, m = int(s[:3]) + 1911, int(s[3:])
    elif len(s) == 4:
        y, m = int(s[:2]) + 1911, int(s[2:])
    elif len(s) == 6:
        y, m = int(s[:4]), int(s[4:])
    else:
        return None
    if 2015 <= y <= 2035 and 1 <= m <= 12:
        return y * 12 + m
    return None


def _is_thematic_sector(group_label, sec_name):
    combined_lbl = f"{group_label or ''}_{sec_name or ''}"
    return any(kw in combined_lbl for kw in THEMATIC_SECTOR_KEYWORDS)


def _clean_stock_base_name(raw_name):
    s = str(raw_name or "").strip().upper()
    s = re.sub(r"\d{4}", "", s)
    s = s.replace("*", "").replace(" ", "").replace("　", "")
    for pref in ("KY-", "F-"):
        if s.startswith(pref):
            s = s[len(pref):]
    for suf in ("-KY", "KY", "投控", "控股", "電子", "科技", "工業", "國際", "企業", "實業", "光電", "生技", "精密", "果汁"):
        if len(s) >= len(suf) + 2 and s.endswith(suf):
            s = s[:-len(suf)]
    return s


def _build_name_resolver(name_map):
    exact_map = {}
    base_buckets = {}
    for code, nm in name_map.items():
        if len(code) != 4 or (not code.isdigit()) or code.startswith(("00", "91")):
            continue
        nu = str(nm).strip().upper().replace("*", "")
        if nu:
            exact_map[nu] = code
        bn = _clean_stock_base_name(nm)
        if bn:
            lst = base_buckets.setdefault(bn, [])
            if code not in lst:
                lst.append(code)

    def _resolve(c_raw, n_raw):
        cs = str(c_raw or "").strip()
        ns = str(n_raw or "").strip()
        if len(cs) == 4 and cs.isdigit():
            return cs
        m4 = re.search(r"(?<!\d)(\d{4})(?!\d)", ns)
        if m4:
            return m4.group(1)
        nu = ns.upper().replace("*", "").strip()
        if not nu or nu in ("91", "APP"):
            return ""
        if nu in exact_map:
            return exact_map[nu]
        if ns in COMMON_STOCK_NAME_ALIASES:
            return COMMON_STOCK_NAME_ALIASES[ns]
        if nu in COMMON_STOCK_NAME_ALIASES:
            return COMMON_STOCK_NAME_ALIASES[nu]
        for cand in (f"{nu}-KY", nu.replace("KY-", "") + "-KY", nu.replace("-KY", "")):
            if cand in exact_map:
                return exact_map[cand]
        bn = _clean_stock_base_name(ns)
        if bn and len(base_buckets.get(bn, [])) == 1:
            return base_buckets[bn][0]
        return ""

    return _resolve


def load_dashboard_and_sector_context():
    name_map, v7_bs_map, code_to_subsecs = {}, {}, {}
    official_cat_map = {}

    _, info_df = finmind_get("TaiwanStockInfo")
    umbrella_cats = {"電子工業", "其他", "其他業", "綜合", ""}
    if not info_df.empty and {"stock_id", "industry_category"}.issubset(set(info_df.columns)):
        for _, r in info_df.iterrows():
            c = str(r.get("stock_id", "")).strip()
            if len(c) != 4 or (not c.isdigit()) or c.startswith(("00", "91")):
                continue
            nm = str(r.get("stock_name", "")).strip()
            cat = str(r.get("industry_category", "")).strip()
            if nm:
                name_map[c] = nm
            if cat and ((c not in official_cat_map) or (official_cat_map[c] in umbrella_cats and cat not in umbrella_cats)):
                official_cat_map[c] = cat

    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                dash = json.load(f)
            for c, inf in (dash.get("all_quotes") or {}).items():
                cs = str(c).strip()
                nm = str(inf.get("n", "")).strip()
                if len(cs) == 4 and cs.isdigit() and nm:
                    name_map[cs] = nm
            raw_ss = dash.get("stock_sectors") or {}
            for c, secs in raw_ss.items():
                cs = str(c).strip()
                if isinstance(secs, list) and secs:
                    clean_s = [str(x).strip() for x in secs if str(x).strip() and not _is_thematic_sector("", str(x))]
                    if clean_s:
                        code_to_subsecs[cs] = clean_s
            for it in (dash.get("v7_stocks") or []):
                cs = str(it.get("c", "")).strip()
                if it.get("n") and len(cs) == 4 and cs.isdigit():
                    name_map[cs] = str(it["n"]).strip()
                v7_bs_map[cs] = int(it.get("bs", 0) or 0)
                if cs and cs not in code_to_subsecs:
                    sc = it.get("secs") if isinstance(it.get("secs"), list) else ([it["sec"]] if it.get("sec") else [])
                    clean_s = [str(x).strip() for x in sc if str(x).strip() and not _is_thematic_sector("", str(x))]
                    if clean_s:
                        code_to_subsecs[cs] = clean_s
        except Exception:
            pass

    resolve_member = _build_name_resolver(name_map)
    resolved_subsec_members = 0
    if os.path.exists(SECTOR_MAP_PATH):
        try:
            with open(SECTOR_MAP_PATH, "r", encoding="utf-8") as f:
                s_list = json.load(f)
            for sec in s_list:
                g_lbl = str(sec.get("g", "")).strip()
                sn = str(sec.get("name", "")).strip()
                if not sn or _is_thematic_sector(g_lbl, sn):
                    continue
                members = sec.get("members") or []
                idx_m = 0
                while idx_m < len(members):
                    m = members[idx_m]
                    n_cur = str(m.get("n", "")).strip()
                    if n_cur == "91" and (idx_m + 1 < len(members)) and str(members[idx_m + 1].get("n", "")).strip().upper() == "APP":
                        mc = "6741"
                        idx_m += 2
                    else:
                        mc = resolve_member(m.get("c"), n_cur)
                        idx_m += 1
                    if len(mc) == 4 and mc.isdigit() and not mc.startswith(("00", "91")):
                        lst = code_to_subsecs.setdefault(mc, [])
                        if sn not in lst:
                            lst.append(sn)
                            resolved_subsec_members += 1
        except Exception as e:
            print(f"⚠️ 解析 {SECTOR_MAP_PATH} 警告：{e}")

    sec_sizes = {}
    for secs in code_to_subsecs.values():
        for sn in secs:
            sec_sizes[sn] = sec_sizes.get(sn, 0) + 1

    pair_sector_map = {}
    subsec_stock_cnt = 0
    for c, secs in code_to_subsecs.items():
        valid_s = [sn for sn in secs if sec_sizes.get(sn, 0) >= 2]
        if valid_s:
            valid_s.sort(key=lambda sn: sec_sizes.get(sn, 999))
            pair_sector_map[c] = f"細:{valid_s[0]}"
            subsec_stock_cnt += 1

    off_pair_cnt = 0
    for c, cat in official_cat_map.items():
        if (c not in pair_sector_map) and (cat in HOMOGENEOUS_OFFICIAL_PAIR_CATS):
            pair_sector_map[c] = f"官:{cat}"
            off_pair_cnt += 1

    print(f"🧭 同業配對族群索引就緒：107純細產業覆蓋 {subsec_stock_cnt} 檔（解析 {resolved_subsec_members} 筆成員）＋ 同質官方產業 {off_pair_cnt} 檔")

    mkt_temp = None
    if os.path.exists(REGIME_PATH):
        try:
            with open(REGIME_PATH, "r", encoding="utf-8") as f:
                reg = json.load(f).get("latest") or {}
            if "temperature" in reg:
                mkt_temp = int(round(float(reg["temperature"])))
        except Exception:
            pass

    return name_map, v7_bs_map, pair_sector_map, mkt_temp


def _normalize_raw_price_chunk(d):
    if d.empty or "stock_id" not in d.columns:
        return pd.DataFrame()
    c_s = d["stock_id"].astype(str).str.strip()
    mask = (c_s.str.len() == 4) & c_s.str.isdigit() & (~c_s.str.startswith(("00", "91")))
    sub = d[mask]
    if sub.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "code": c_s[mask].values,
        "date": sub["date"].astype(str).str.slice(0, 10).values,
        "open": pd.to_numeric(sub["open"], errors="coerce").astype("float32").values,
        "high": pd.to_numeric(sub["max"], errors="coerce").astype("float32").values,
        "low": pd.to_numeric(sub["min"], errors="coerce").astype("float32").values,
        "close": pd.to_numeric(sub["close"], errors="coerce").astype("float32").values,
        "vol_lots": (pd.to_numeric(sub["Trading_Volume"], errors="coerce").fillna(0.0) / 1000.0).astype("float32").values,
    })


def load_and_update_full_market_prices(start_5y, today_str):
    existing = pd.DataFrame()
    for p_cand in (FULL_STOCK_CACHE_PATH, CORE_STOCK_CACHE_PATH):
        if os.path.exists(p_cand):
            try:
                tmp = pd.read_parquet(p_cand)
                id_c = "code" if "code" in tmp.columns else "stock_id"
                if tmp[id_c].nunique() >= 1000:
                    existing = tmp
                    break
            except Exception:
                pass

    _, cal_df = finmind_get("TaiwanStockPrice", data_id="2330", start_date=start_5y, end_date=today_str)
    if not cal_df.empty and "date" in cal_df.columns:
        all_trade_dates = sorted(cal_df["date"].astype(str).str.slice(0, 10).unique().tolist())
    elif not existing.empty:
        all_trade_dates = sorted(existing["date"].astype(str).str.slice(0, 10).unique().tolist())
    else:
        raise RuntimeError("無法取得台股交易日曆")

    cached_dates = set()
    norm_existing = pd.DataFrame()
    if not existing.empty:
        id_c = "code" if "code" in existing.columns else "stock_id"
        hi_c = "high" if "high" in existing.columns else "max"
        lo_c = "low" if "low" in existing.columns else "min"
        norm_existing = pd.DataFrame({
            "code": existing[id_c].astype(str).str.strip(),
            "date": existing["date"].astype(str).str.slice(0, 10),
            "open": pd.to_numeric(existing["open"], errors="coerce").astype("float32"),
            "high": pd.to_numeric(existing[hi_c], errors="coerce").astype("float32"),
            "low": pd.to_numeric(existing[lo_c], errors="coerce").astype("float32"),
            "close": pd.to_numeric(existing["close"], errors="coerce").astype("float32"),
            "vol_lots": (
                pd.to_numeric(existing["vol_lots"], errors="coerce").fillna(0.0).astype("float32")
                if "vol_lots" in existing.columns
                else (pd.to_numeric(existing["Trading_Volume"], errors="coerce").fillna(0.0) / 1000.0).astype("float32")
            ),
        })
        day_cnts = norm_existing.groupby("date")["code"].count()
        cached_dates = set(day_cnts[day_cnts >= 1000].index.tolist())

    missing_dates = [d for d in all_trade_dates if d not in cached_dates]
    if missing_dates:
        day_frames = [norm_existing] if not norm_existing.empty else []
        chunk_sz = 1
        if len(missing_dates) >= 8:
            p_chunk = missing_dates[:4]
            st_p, df_p = finmind_get("TaiwanStockPrice", start_date=p_chunk[0], end_date=p_chunk[-1])
            np_df = _normalize_raw_price_chunk(df_p) if st_p == 200 else pd.DataFrame()
            if not np_df.empty and all(np_df.groupby("date")["code"].count().get(d, 0) >= 1200 for d in p_chunk):
                chunk_sz = 4
                day_frames.append(np_df)
                missing_dates = missing_dates[4:]

        chunks = [missing_dates[k:k + chunk_sz] for k in range(0, len(missing_dates), chunk_sz)]
        print(f"📥 同步全市場日線快取（補抓 {len(chunks)} 批次）...")

        def _fetch_chunk(c_dates):
            st, d = finmind_get("TaiwanStockPrice", start_date=c_dates[0], end_date=c_dates[-1])
            return _normalize_raw_price_chunk(d) if st == 200 else pd.DataFrame()

        with ThreadPoolExecutor(max_workers=18) as ex:
            for f in as_completed([ex.submit(_fetch_chunk, ch) for ch in chunks]):
                r = f.result()
                if not r.empty:
                    day_frames.append(r)

        df = pd.concat(day_frames, ignore_index=True)
        got_cnts = df.groupby("date")["code"].count()
        retry_single = [d for d in all_trade_dates if got_cnts.get(d, 0) < 1000]
        if 0 < len(retry_single) <= 120:
            with ThreadPoolExecutor(max_workers=14) as ex:
                for f in as_completed([ex.submit(_fetch_chunk, [d]) for d in retry_single]):
                    r = f.result()
                    if not r.empty:
                        df = pd.concat([df, r], ignore_index=True)

        df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)].copy()
        df = df.sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
        try:
            os.makedirs("data", exist_ok=True)
            df.to_parquet(FULL_STOCK_CACHE_PATH, index=False, compression="snappy")
        except Exception:
            pass
    else:
        df = norm_existing[(norm_existing["open"] > 0) & (norm_existing["close"] > 0)].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)

    g = df.groupby("code", group_keys=False)
    df["bar_idx"] = g.cumcount()
    prev_c = g["close"].shift(1)
    d_ret_abs = ((df["close"] - prev_c) / prev_c.replace(0, np.nan)).abs()
    emg_cnt = ((df["bar_idx"] >= 10) & (d_ret_abs > 0.115)).groupby(df["code"]).transform("sum")
    df = df[emg_cnt <= 6].copy().reset_index(drop=True)

    g = df.groupby("code", group_keys=False)
    df["bar_idx"] = g.cumcount()
    prev_raw_c = g["close"].shift(1)
    ov_ratio = df["open"] / prev_raw_c
    corp_jump = np.where((df["bar_idx"] >= 10) & (prev_raw_c > 0) & ((ov_ratio > 1.115) | (ov_ratio < 0.885)), ov_ratio, 1.0)
    df["_corp_jump"] = corp_jump.astype("float64")
    cum_factor = df.groupby("code")["_corp_jump"].cumprod()

    df["adj_high"] = (df["high"].astype("float64") / cum_factor).astype("float32")
    df["adj_close"] = (df["close"].astype("float64") / cum_factor).astype("float32")

    g = df.groupby("code", group_keys=False)
    df["prev_close_raw"] = g["close"].shift(1)
    df["ret_1d_pct"] = ((df["close"] - df["prev_close_raw"]) / df["prev_close_raw"].replace(0, np.nan) * 100.0).fillna(0.0)
    df["range_pct"] = ((df["high"] - df["low"]) / df["prev_close_raw"].replace(0, np.nan) * 100.0).clip(lower=0.0, upper=22.0)
    df["atr10_pct"] = g["range_pct"].rolling(10, min_periods=5).mean().reset_index(level=0, drop=True).fillna(4.5)

    df["turnover_ntd"] = df["close"].astype("float64") * df["vol_lots"].astype("float64") * 1000.0
    df["avg_turn20"] = g["turnover_ntd"].rolling(20, min_periods=10).mean().reset_index(level=0, drop=True).fillna(0.0)
    ma20_adj = g["adj_close"].rolling(20, min_periods=15).mean().reset_index(level=0, drop=True)
    df["bias_ma20_pct"] = ((df["adj_close"] - ma20_adj) / ma20_adj.replace(0, np.nan) * 100.0).fillna(0.0)

    df["prev_ath_high"] = g["adj_high"].cummax().groupby(df["code"]).shift(1)
    df["close_ath_hit"] = (df["bar_idx"] >= WARMUP_TRADING_DAYS) & (df["adj_close"] > df["prev_ath_high"])
    df["recent5_ath_hit"] = g["close_ath_hit"].rolling(5, min_periods=1).max().reset_index(level=0, drop=True) > 0
    df["full_ath_high"] = g["adj_high"].cummax()
    df["near_ath_hold"] = df["recent5_ath_hit"] & (df["adj_close"] >= df["full_ath_high"] * 0.97) & (df["bias_ma20_pct"] > 0.0)

    latest_trade_date = str(df["date"].max())
    latest_rows = df[df["date"] == latest_trade_date].copy()

    stock_snap = {}
    for _, r in latest_rows.iterrows():
        c = str(r["code"])
        cl = float(r["close"])
        b20 = float(r["bias_ma20_pct"])
        atr10 = float(r["atr10_pct"])
        turn20 = float(r["avg_turn20"])
        ma20_raw = cl / max(0.2, (1.0 + b20 / 100.0))
        sl_w = float(np.clip(1.8 * atr10, 8.0, 14.0))
        long_sl = round(cl * (1.0 - sl_w / 100.0), 2)
        short_sl = round(min(cl * 1.045, max(ma20_raw * 1.01, cl * 1.03)), 2)

        stock_snap[c] = {
            "close": round(cl, 2),
            "ret_1d_pct": round(float(r["ret_1d_pct"]), 2),
            "avg_turn20": turn20,
            "avg_turn20_yi": round(turn20 / 1e8, 2),
            "bias_ma20_pct": round(b20, 1),
            "ma20_raw": round(ma20_raw, 2),
            "atr10_pct": round(atr10, 1),
            "sl_width_pct": round(sl_w, 1),
            "long_sl_price": long_sl,
            "short_sl_price": short_sl,
            "bar_idx": int(r["bar_idx"]),
            "is_close_ath_today": bool(r["close_ath_hit"]),
            "is_pr_price_ath": bool(r["close_ath_hit"] or r["near_ath_hold"]),
            "is_large_cap": bool(turn20 >= LARGE_CAP_TURNOVER),
        }
    return latest_trade_date, stock_snap


def load_historical_5y_revenue(codes_list, start_5y, today_str):
    rdf = pd.DataFrame()
    for p_cand in (FULL_REV_CACHE_PATH, REV_CACHE_PATH):
        if os.path.exists(p_cand):
            try:
                tmp = pd.read_parquet(p_cand)
                ic = next((c for c in ("code", "stock_id", "data_id") if c in tmp.columns), None)
                if ic and tmp[ic].nunique() >= 1000:
                    rdf = tmp
                    break
            except Exception:
                pass

    if rdf.empty:
        start_rev = (pd.to_datetime(start_5y) - timedelta(days=65)).strftime("%Y-%m-01")
        months_seq = pd.date_range(start_rev, today_str, freq="MS")
        print(f"📥 初始化全市場 5 年月營收歷史快取 ({len(months_seq)} 個月份)...")
        test_m = months_seq[-3].strftime("%Y-%m-01")
        test_e = (months_seq[-3] + pd.Timedelta(days=27)).strftime("%Y-%m-%d")
        st_t, df_t = finmind_get("TaiwanStockMonthRevenue", start_date=test_m, end_date=test_e)

        frames = []
        if st_t == 200 and len(df_t) >= 500:
            def _m_rev(m_dt):
                ms = m_dt.strftime("%Y-%m-01")
                me = (m_dt + pd.Timedelta(days=27)).strftime("%Y-%m-%d")
                _, d = finmind_get("TaiwanStockMonthRevenue", start_date=ms, end_date=me)
                return d

            with ThreadPoolExecutor(max_workers=14) as ex:
                for f in as_completed([ex.submit(_m_rev, m) for m in months_seq]):
                    r = f.result()
                    if not r.empty:
                        frames.append(r)
        else:
            def _c_rev(c):
                _, d = finmind_get("TaiwanStockMonthRevenue", data_id=c, start_date=start_rev, end_date=today_str)
                return d

            with ThreadPoolExecutor(max_workers=18) as ex:
                for f in as_completed([ex.submit(_c_rev, c) for c in codes_list]):
                    r = f.result()
                    if not r.empty:
                        frames.append(r)

        if frames:
            rdf = pd.concat(frames, ignore_index=True)

    if rdf.empty:
        return pd.DataFrame(columns=["code", "ym_idx", "rev", "mom_pct", "yoy_pct", "note"])

    id_c = next((c for c in ("code", "stock_id", "data_id") if c in rdf.columns), None)
    rev_c = next((c for c in ("revenue", "month_revenue", "rev") if c in rdf.columns), None)
    out = pd.DataFrame()
    out["code"] = rdf[id_c].astype(str).str.strip()
    out["rev"] = pd.to_numeric(rdf[rev_c], errors="coerce")

    if ("revenue_year" in rdf.columns) and ("revenue_month" in rdf.columns):
        ry = pd.to_numeric(rdf["revenue_year"], errors="coerce").fillna(0).astype(int)
        rm = pd.to_numeric(rdf["revenue_month"], errors="coerce").fillna(0).astype(int)
        out["ym_idx"] = ry * 12 + rm
    elif "ym_idx" in rdf.columns:
        out["ym_idx"] = pd.to_numeric(rdf["ym_idx"], errors="coerce").fillna(0).astype(int)
    else:
        dt_s = pd.to_datetime(rdf["date"].astype(str).str.slice(0, 10), errors="coerce")
        out["ym_idx"] = dt_s.dt.year.fillna(0).astype(int) * 12 + dt_s.dt.month.fillna(0).astype(int) - 1

    out["mom_pct"] = pd.to_numeric(rdf["mom_pct"], errors="coerce") if "mom_pct" in rdf.columns else np.nan
    out["yoy_pct"] = pd.to_numeric(rdf["yoy_pct"], errors="coerce") if "yoy_pct" in rdf.columns else np.nan
    out["note"] = rdf["note"].fillna("").astype(str) if "note" in rdf.columns else ""

    out = out[
        (out["code"].str.len() == 4)
        & out["code"].str.isdigit()
        & (~out["code"].str.startswith(("00", "91")))
        & (out["rev"] > 0)
        & (out["ym_idx"] >= 2015 * 12 + 1)
    ].copy()
    return out.sort_values(["code", "ym_idx"]).drop_duplicates(["code", "ym_idx"], keep="last").reset_index(drop=True)


def parse_mops_t21sc03_html(html_text, ym_idx):
    rows = []
    for tr_html in re.findall(r"<tr[^>]*>(.*?)</tr>", html_text, flags=re.I | re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr_html, flags=re.I | re.S)
        if len(tds) < 7:
            continue
        c0 = re.sub(r"<[^>]+>", "", tds[0]).replace("&nbsp;", "").strip()
        if len(c0) != 4 or (not c0.isdigit()) or c0.startswith(("00", "91")):
            continue
        clean_cells = [re.sub(r"<[^>]+>", "", x).replace("&nbsp;", " ").strip() for x in tds]
        rev_k = sfloat(clean_cells[2], 0.0)
        if rev_k <= 0:
            continue
        ly_k = sfloat(clean_cells[4], 0.0)
        mom_v = sfloat(clean_cells[5], np.nan)
        yoy_v = sfloat(clean_cells[6], np.nan)
        note_raw = clean_cells[10] if len(clean_cells) >= 11 else ""
        if note_raw in ("-", "--", "無", "無。", "N/A"):
            note_raw = ""
        rows.append({
            "code": c0,
            "ym_idx": int(ym_idx),
            "rev_openapi": rev_k,
            "last_yr_openapi": ly_k,
            "mom_pct": mom_v,
            "yoy_pct": yoy_v,
            "note": note_raw,
        })
    return rows


def fetch_mops_live_html_for_ym(ym_idx):
    ad_y, ad_m = ym_idx_to_year_month(ym_idx)
    roc_y = ad_y - 1911
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/125.0.0.0"}
    all_rows = []
    for mkt in ("sii", "otc"):
        for ky in (0, 1):
            fetched = False
            for host in MOPS_STATIC_HOSTS:
                url = f"{host}/nas/t21/{mkt}/t21sc03_{roc_y}_{ad_m}_{ky}.html"
                try:
                    r = _SESSION.get(url, headers=headers, timeout=12, verify=False)
                    if r.status_code == 200 and len(r.content) > 1500:
                        txt = r.content.decode("cp950", errors="ignore")
                        parsed = parse_mops_t21sc03_html(txt, ym_idx)
                        if parsed:
                            all_rows.extend(parsed)
                            fetched = True
                            break
                except Exception:
                    continue
            if fetched:
                continue
    return pd.DataFrame(all_rows)


def fetch_live_twse_tpex_openapi_revenue():
    rows = []
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/125.0.0.0"}
    for src_name, url in [("TWSE", TWSE_OPENAPI_REV_URL), ("TPEX", TPEX_OPENAPI_REV_URL)]:
        try:
            r = _SESSION.get(url, headers=headers, timeout=18)
            if r.status_code != 200:
                continue
            arr = r.json()
            if not isinstance(arr, list):
                continue
            for it in arr:
                code = str(it.get("公司代號") or "").strip()
                if len(code) != 4 or (not code.isdigit()) or code.startswith(("00", "91")):
                    continue
                ym_idx = parse_roc_or_ad_ym(it.get("資料年月"))
                rev_raw = sfloat(it.get("營業收入-當月營收"), 0.0)
                if not ym_idx or rev_raw <= 0:
                    continue
                last_yr_raw = sfloat(it.get("營業收入-去年當月營收"), 0.0)
                mom_v = sfloat(it.get("營業收入-上月比較增減(%)"), np.nan)
                yoy_v = sfloat(it.get("營業收入-去年同月增減(%)"), np.nan)
                note_raw = str(it.get("備註") or "").strip()
                if note_raw in ("-", "--", "無", "無。", "N/A", "nan", "None"):
                    note_raw = ""
                rows.append({
                    "code": code,
                    "ym_idx": ym_idx,
                    "rev_openapi": rev_raw,
                    "last_yr_openapi": last_yr_raw,
                    "mom_pct": mom_v,
                    "yoy_pct": yoy_v,
                    "note": note_raw,
                })
        except Exception as e:
            print(f"⚠️ {src_name} OpenAPI 月營收查詢略過：{e}")
    return pd.DataFrame(rows)


def merge_latest_monthly_revenue(hist_rev_df, now_tw):
    m_cur_start = (now_tw.replace(day=1) - timedelta(days=35)).strftime("%Y-%m-01")
    m_cur_end = (now_tw + timedelta(days=5)).strftime("%Y-%m-%d")
    st_fm, fm_recent = finmind_get("TaiwanStockMonthRevenue", start_date=m_cur_start, end_date=m_cur_end)

    fm_norm = pd.DataFrame()
    if st_fm == 200 and not fm_recent.empty:
        ic = next((c for c in ("code", "stock_id", "data_id") if c in fm_recent.columns), None)
        rc = next((c for c in ("revenue", "month_revenue", "rev") if c in fm_recent.columns), None)
        if ic and rc and ("revenue_year" in fm_recent.columns) and ("revenue_month" in fm_recent.columns):
            fm_norm = pd.DataFrame({
                "code": fm_recent[ic].astype(str).str.strip(),
                "ym_idx": pd.to_numeric(fm_recent["revenue_year"], errors="coerce").fillna(0).astype(int) * 12
                          + pd.to_numeric(fm_recent["revenue_month"], errors="coerce").fillna(0).astype(int),
                "rev": pd.to_numeric(fm_recent[rc], errors="coerce"),
                "mom_pct": np.nan,
                "yoy_pct": np.nan,
                "note": "",
            })
            fm_norm = fm_norm[
                (fm_norm["code"].str.len() == 4)
                & fm_norm["code"].str.isdigit()
                & (~fm_norm["code"].str.startswith(("00", "91")))
                & (fm_norm["rev"] > 0)
            ]

    combined = pd.concat([hist_rev_df, fm_norm], ignore_index=True) if not fm_norm.empty else hist_rev_df.copy()
    combined = combined.sort_values(["code", "ym_idx"]).drop_duplicates(["code", "ym_idx"], keep="last").reset_index(drop=True)

    expected_prev_ym = (now_tw.year * 12 + now_tw.month) - 1
    mops_df = fetch_mops_live_html_for_ym(expected_prev_ym) if now_tw.day <= 16 else pd.DataFrame()
    oa_df = fetch_live_twse_tpex_openapi_revenue()

    live_frames = [x for x in (mops_df, oa_df) if not x.empty]
    if live_frames:
        live_k_df = pd.concat(live_frames, ignore_index=True).drop_duplicates(["code", "ym_idx"], keep="last")
        scale_mult = 1000.0
        if not combined.empty:
            ref_lookup = combined.set_index(["code", "ym_idx"])["rev"].to_dict()
            ratios = []
            for _, r in live_k_df.head(300).iterrows():
                ly_oa = float(r.get("last_yr_openapi") or 0.0)
                ly_fm = ref_lookup.get((str(r["code"]), int(r["ym_idx"]) - 12))
                if ly_oa > 0 and ly_fm and ly_fm > 0:
                    ratios.append(float(ly_fm) / ly_oa)
            if len(ratios) >= 10:
                med_r = float(np.median(ratios))
                if 500.0 <= med_r <= 2000.0:
                    scale_mult = 1000.0
                elif 0.5 <= med_r <= 2.0:
                    scale_mult = 1.0

        oa_norm = pd.DataFrame({
            "code": live_k_df["code"].astype(str),
            "ym_idx": live_k_df["ym_idx"].astype(int),
            "rev": live_k_df["rev_openapi"].astype(float) * scale_mult,
            "mom_pct": live_k_df["mom_pct"].astype(float),
            "yoy_pct": live_k_df["yoy_pct"].astype(float),
            "note": live_k_df["note"].astype(str),
        })
        combined = pd.concat([combined, oa_norm], ignore_index=True)
        combined = combined.sort_values(["code", "ym_idx"]).drop_duplicates(["code", "ym_idx"], keep="last").reset_index(drop=True)

    if combined.empty:
        return combined

    try:
        os.makedirs("data", exist_ok=True)
        combined.to_parquet(FULL_REV_CACHE_PATH, index=False, compression="snappy")
    except Exception:
        pass

    g = combined.groupby("code", group_keys=False)
    combined["rev_obs_cnt"] = g.cumcount()
    combined["prev_max_rev"] = g["rev"].cummax().groupby(combined["code"]).shift(1)

    rev_lag1 = g["rev"].shift(1)
    ym_lag1 = g["ym_idx"].shift(1)
    calc_mom = np.where((ym_lag1 == combined["ym_idx"] - 1) & (rev_lag1 > 0), (combined["rev"] - rev_lag1) / rev_lag1 * 100.0, np.nan)
    combined["mom_pct"] = np.where(combined["mom_pct"].notna(), combined["mom_pct"], calc_mom)

    rev_lag12 = g["rev"].shift(12)
    ym_lag12 = g["ym_idx"].shift(12)
    calc_yoy = np.where((ym_lag12 == combined["ym_idx"] - 12) & (rev_lag12 > 0), (combined["rev"] - rev_lag12) / rev_lag12 * 100.0, np.nan)
    combined["yoy_pct"] = np.where(combined["yoy_pct"].notna(), combined["yoy_pct"], calc_yoy)

    combined["is_rev_ath"] = (
        (combined["rev_obs_cnt"] >= WARMUP_REV_MONTHS)
        & (combined["rev"] > combined["prev_max_rev"])
        & (combined["yoy_pct"].fillna(1.0) > 0.0)
    )
    return combined


def evaluate_target_month_signals(full_rev_df, target_ym_idx, new_codes_set, stock_snap, name_map, v7_bs_map, sector_map):
    sub_m = full_rev_df[full_rev_df["ym_idx"] == target_ym_idx].copy()
    if sub_m.empty:
        return [], [], [], []

    full_sector_sizes = {}
    for c_k, sec_v in sector_map.items():
        if sec_v and c_k in stock_snap:
            full_sector_sizes[sec_v] = full_sector_sizes.get(sec_v, 0) + 1

    pr_list, r2b_list, r2a_list = [], [], []
    all_month_enriched = []

    for _, r in sub_m.iterrows():
        c = str(r["code"])
        sq = stock_snap.get(c)
        if not sq:
            continue
        cl = sq["close"]
        turn20 = sq["avg_turn20"]
        if cl < MIN_PRICE or turn20 < MIN_TURNOVER_NTD:
            continue

        nm = name_map.get(c, c)
        sec = sector_map.get(c, "")
        vbs = int(v7_bs_map.get(c, 0) or 0)
        b20 = sq["bias_ma20_pct"]
        yoy = round(float(r["yoy_pct"]), 1) if pd.notna(r["yoy_pct"]) else 0.0
        mom = round(float(r["mom_pct"]), 1) if pd.notna(r["mom_pct"]) else 0.0
        is_ath = bool(r["is_rev_ath"])
        is_new = (c in new_codes_set)
        note_clean = re.sub(r"\s+", " ", str(r.get("note") or "")).strip()
        if len(note_clean) > 48:
            note_clean = note_clean[:47] + "…"

        horizon_tag = "中大型長尾(抱20~60日)" if sq["is_large_cap"] else "中小型爆發(抱20日)"
        rec = {
            "code": c,
            "name": nm,
            "sector": sec,
            "is_new_today": is_new,
            "rev_yi": round(float(r["rev"]) / 1e8, 2),
            "yoy_pct": yoy,
            "mom_pct": mom,
            "is_rev_ath": is_ath,
            "note": note_clean,
            "close": cl,
            "ret_1d_pct": sq["ret_1d_pct"],
            "bias_ma20_pct": b20,
            "ma20_raw": sq["ma20_raw"],
            "avg_turn20": turn20,
            "avg_turn20_yi": sq["avg_turn20_yi"],
            "long_sl_price": sq["long_sl_price"],
            "sl_width_pct": sq["sl_width_pct"],
            "short_sl_price": sq["short_sl_price"],
            "is_close_ath_today": sq["is_close_ath_today"],
            "is_pr_price_ath": sq["is_pr_price_ath"],
            "is_large_cap": sq["is_large_cap"],
            "horizon_tag": horizon_tag,
            "v7_bs": vbs,
        }
        all_month_enriched.append(rec)

        if not is_ath:
            continue

        if sq["is_pr_price_ath"] and vbs < 2:
            rec["tier"] = "PR_DUAL_ATH"
            rec["score"] = round(yoy * 0.6 + min(sq["avg_turn20_yi"], 50.0) * 0.4 + (15.0 if sq["is_close_ath_today"] else 5.0), 2)
            pr_list.append(rec)
        elif (b20 >= 12.0) and (vbs < 3):
            rec["tier"] = "R2B_MOMENTUM_ATH"
            rec["score"] = round(yoy * 0.6 + b20 * 0.8 + min(sq["avg_turn20_yi"], 50.0) * 0.3, 2)
            r2b_list.append(rec)
        elif (0.0 <= b20 < 12.0) and (yoy >= 15.0) and (vbs < 2):
            rec["tier"] = "R2A_STEADY_ATH"
            rec["score"] = round(yoy * 0.7 + b20 * 0.5, 2)
            r2a_list.append(rec)

    pr_list.sort(key=lambda x: (-int(x["is_new_today"]), -x["score"]))
    r2b_list.sort(key=lambda x: (-int(x["is_new_today"]), -x["score"]))
    r2a_list.sort(key=lambda x: (-int(x["is_new_today"]), -x["score"]))

    by_sec = {}
    for rec in all_month_enriched:
        if rec["sector"] and full_sector_sizes.get(rec["sector"], 0) >= 2:
            by_sec.setdefault(rec["sector"], []).append(rec)

    sector_pairs = []
    for sec_name, items in by_sec.items():
        if len(items) < 2:
            continue
        winners = [x for x in items if x["is_rev_ath"] and x["bias_ma20_pct"] >= 0.0 and x["avg_turn20"] >= PAIR_SHORT_TURNOVER]
        losers = [
            x for x in items
            if (not x["is_rev_ath"])
            and (x["yoy_pct"] < 0.0)
            and (x["bias_ma20_pct"] < 0.0)
            and (x["avg_turn20"] >= PAIR_SHORT_TURNOVER)
        ]
        if not winners or not losers:
            continue
        winners.sort(key=lambda x: (-int(x["is_new_today"]), -x["yoy_pct"], -x["avg_turn20_yi"]))
        losers.sort(key=lambda x: (-int(x["is_new_today"]), x["yoy_pct"], x["bias_ma20_pct"]))
        has_new = any(x["is_new_today"] for x in winners) or any(x["is_new_today"] for x in losers)
        max_w_yoy = max(x["yoy_pct"] for x in winners)
        min_l_yoy = min(x["yoy_pct"] for x in losers)
        spread_yoy = round(max_w_yoy - min_l_yoy, 1)
        is_subsec = sec_name.startswith("細:")
        sector_pairs.append({
            "sector": sec_name,
            "has_new_today": has_new,
            "is_107_subsector": is_subsec,
            "yoy_gap_pct": spread_yoy,
            "winners": winners[:3],
            "losers": losers[:3],
        })

    sector_pairs.sort(key=lambda x: (-int(x["has_new_today"]), -int(x["is_107_subsector"]), -x["yoy_gap_pct"]))
    return pr_list, r2b_list, r2a_list, sector_pairs


def format_rev_radar_telegram(
    ym_str, mode_label, total_announced, new_cnt_today,
    pr_show, r2b_show, r2a_cnt, pairs_show, mkt_temp, show_new_badge=False
):
    header = f"🏆 <b>【20:15 月營收創高雙王牌 ＆ 同族群搶單/掉單雷達】</b>（<code>{ym_str}</code>月營收｜{mode_label}）"

    top_buys = (pr_show + r2b_show)[:4]
    if mkt_temp is not None and mkt_temp < 45 and top_buys:
        buy_tags = [f"{x['code']} {x['name']}(收{x['close']}/損{x['long_sl_price']})" for x in top_buys[:3]]
        c_long = (
            f"👉 <b>多方結論：🟠 溫度{mkt_temp}偏弱・僅輕倉精選 {len(pr_show)+len(r2b_show)} 檔雙王牌 ➔ "
            f"{'、'.join(buy_tags)}</b>（建議搭配下方同族群掉單股短空減震）"
        )
    elif top_buys:
        buy_tags = [
            f"{x['code']} {x['name']}({'雙創高' if x['tier']=='PR_DUAL_ATH' else '強動能'}/收{x['close']}/損{x['long_sl_price']})"
            for x in top_buys[:3]
        ]
        more_b = f" 等{len(pr_show)+len(r2b_show)}檔" if (len(pr_show) + len(r2b_show)) > 3 else ""
        c_long = f"👉 <b>多方結論：🚀 明早 09:00 可優先評估買進 ➔ {'、'.join(buy_tags)}{more_b}</b>"
    else:
        c_long = f"👉 <b>多方結論：⚪ 本批新開營收無「雙創高/強動能」買點</b>（另穩健創高 {r2a_cnt} 檔收錄觀察）"

    if pairs_show:
        drop_tags = [f"{p['losers'][0]['code']} {p['losers'][0]['name']}({p['sector'].replace('細:','').replace('官:','')}年減{p['losers'][0]['yoy_pct']:+.0f}%)" for p in pairs_show[:2]]
        if mkt_temp is not None and mkt_temp < 45:
            c_pair = (
                f"👉 <b>配對/汰弱結論：⚔️ 偵測 {len(pairs_show)} 組純同業掉單破線 ➔ {'、'.join(drop_tags)}</b>"
                f"（盤弱可挑股期短空 5~20日對沖，或優先砍除手中掉單股）"
            )
        else:
            c_pair = (
                f"👉 <b>配對/汰弱結論：🛡️ 偵測 {len(pairs_show)} 組純同業掉單破線 ➔ {'、'.join(drop_tags)}</b>"
                f"（多頭期免硬綁空單，請優先檢視手中持股避開掉單股；短空限5日內）"
            )
    else:
        c_pair = "👉 <b>配對/汰弱結論：🟢 本批無同細產業「一邊創高、一邊年減破月線」之掉單警訊</b>"

    lines = [header, c_long, c_pair]

    if pr_show:
        lines.extend([
            "━━━━━━━━━━━━━━━━━━",
            f"👑 <b>【王牌一｜PR 營收×股價雙創高】</b>（共 {len(pr_show)} 檔｜實證20日超額+4.2% / 60日+7.6%）",
        ])
        for idx, x in enumerate(pr_show[:6], 1):
            ath_tag = "破歷史新高" if x["is_close_ath_today"] else "近5日創高強勢"
            note_s = f"｜💬{x['note']}" if x["note"] else ""
            lines.append(
                f"{idx}. 👑 <code>{x['code']}</code> <b>{x['name']}</b>｜收 <b>{x['close']}</b> ({x['ret_1d_pct']:+.1f}%・{ath_tag})｜"
                f"🛡️初損 <b>{x['long_sl_price']}</b> (-{x['sl_width_pct']}%)\n"
                f"   └ 營收新高 <b>{x['rev_yi']}億</b> (YoY <b>{x['yoy_pct']:+.1f}%</b> / MoM {x['mom_pct']:+.1f}%)｜"
                f"⏱️<b>{x['horizon_tag']}</b>｜均量{x['avg_turn20_yi']}億{note_s}"
            )

    if r2b_show:
        lines.extend([
            "━━━━━━━━━━━━━━━━━━",
            f"🔥 <b>【王牌二｜R2b 強勢先漲×營收創高】</b>（共 {len(r2b_show)} 檔｜月乖離≥+12%業績驗證・實證60日超額+9.4%）",
        ])
        for idx, x in enumerate(r2b_show[:5], 1):
            vbs_warn = f"｜⚠️分點惡化{x['v7_bs']}分" if x["v7_bs"] >= 2 else ""
            note_s = f"｜💬{x['note']}" if x["note"] else ""
            lines.append(
                f"{idx}. 🔥 <code>{x['code']}</code> <b>{x['name']}</b>｜收 <b>{x['close']}</b> (月乖離 <b>{x['bias_ma20_pct']:+.1f}%</b>)｜"
                f"🛡️初損 <b>{x['long_sl_price']}</b> (-{x['sl_width_pct']}%)\n"
                f"   └ 營收新高 <b>{x['rev_yi']}億</b> (YoY <b>{x['yoy_pct']:+.1f}%</b> / MoM {x['mom_pct']:+.1f}%)｜"
                f"⏱️<b>{x['horizon_tag']}</b>｜均量{x['avg_turn20_yi']}億{vbs_warn}{note_s}"
            )

    if pairs_show:
        lines.extend([
            "━━━━━━━━━━━━━━━━━━",
            f"⚔️ <b>【純同業搶單贏家 vs. LS2 掉單破線警訊】</b>（共 {len(pairs_show)} 組｜已過濾概念股與大雜燴分類）",
        ])
        for idx, p in enumerate(pairs_show[:6], 1):
            w0 = p["winners"][0]
            w_new_b = "🆕" if (show_new_badge and w0["is_new_today"]) else ""
            l_strs = []
            for ls in p["losers"][:2]:
                l_new_b = "🆕" if (show_new_badge and ls["is_new_today"]) else ""
                fut_hint = "・高量可查股期" if ls["is_large_cap"] else ""
                l_strs.append(
                    f"{l_new_b}<code>{ls['code']}</code> <b>{ls['name']}</b>(YoY <b>{ls['yoy_pct']:+.1f}%</b>｜收{ls['close']}破月線{ls['bias_ma20_pct']:+.1f}%｜🛡️空損 <b>{ls['short_sl_price']}</b>{fut_hint})"
                )
            lines.append(
                f"{idx}. 🧭 <b>【{p['sector']}】</b>同業YoY剪刀差 <b>{p['yoy_gap_pct']:.0f}%</b>：\n"
                f"   ├ 📈 搶單創高：{w_new_b}<code>{w0['code']}</code> <b>{w0['name']}</b>（營收新高 YoY <b>{w0['yoy_pct']:+.1f}%</b>｜月乖離 {w0['bias_ma20_pct']:+.1f}%）\n"
                f"   └ 📉 掉單破線：{' ； '.join(l_strs)}"
            )

    temp_s = f"市場溫度 {mkt_temp}/100｜" if mkt_temp is not None else ""
    vault_note = "已AES-256加密同步至「單月營收」金庫" if ALPHA_LAB_PASSWORD else "已同步至戰情室「單月營收」專區"
    lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        f"📊 {temp_s}<code>{ym_str}</code>月營收累計已揭露 <b>{total_announced:,}</b> 檔（今日新偵測 <b>{new_cnt_today}</b> 檔｜完整榜單{vault_note}）",
    ])
    return "\n".join(lines)


def main():
    t0 = time.time()
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1865)).strftime("%Y-%m-%d")
    manual_run = is_manual_dispatch()

    print(f"📡 啟動【月營收創高雙王牌 ＆ 107純細產業搶單/掉單雷達 v2.1 (AES-256金庫版)】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    name_map, v7_bs_map, sector_map, mkt_temp = load_dashboard_and_sector_context()
    latest_trade_date, stock_snap = load_and_update_full_market_prices(start_5y, today_str)
    hist_rev = load_historical_5y_revenue(sorted(stock_snap.keys()), start_5y, today_str)
    full_rev = merge_latest_monthly_revenue(hist_rev, now_tw)

    if full_rev.empty:
        print("⚠️ 尚無月營收資料，安全結束。")
        return

    expected_prev_ym = (now_tw.year * 12 + now_tw.month) - 1
    ym_counts = full_rev.groupby("ym_idx")["code"].nunique().to_dict()
    curr_ym = now_tw.year * 12 + now_tw.month
    if ym_counts.get(curr_ym, 0) >= 1:
        target_ym_idx = curr_ym
    elif ym_counts.get(expected_prev_ym, 0) >= 1:
        target_ym_idx = expected_prev_ym
    else:
        target_ym_idx = int(full_rev["ym_idx"].max())

    ym_str = ym_idx_to_str(target_ym_idx)
    announced_codes = sorted(full_rev[full_rev["ym_idx"] == target_ym_idx]["code"].unique().tolist())
    total_announced = len(announced_codes)

    state = load_radar_state()
    seen_map = state.get("seen_by_ym", {})
    is_first_bootstrap = (ym_str not in seen_map) and (len(seen_map) == 0)
    prev_seen_set = set(seen_map.get(ym_str, []))
    new_codes_set = set(announced_codes) - prev_seen_set

    effective_new_for_filter = set(announced_codes) if (is_first_bootstrap or (manual_run and not new_codes_set)) else new_codes_set

    pr_all, r2b_all, r2a_all, pairs_all = evaluate_target_month_signals(
        full_rev, target_ym_idx, effective_new_for_filter, stock_snap, name_map, v7_bs_map, sector_map
    )

    seen_map[ym_str] = announced_codes
    for old_k in sorted(seen_map.keys())[:-3]:
        seen_map.pop(old_k, None)
    finale_list = list(state.get("finale_sent_ym", []))

    should_send_finale = (total_announced >= FINALE_COVERAGE_COUNT) and (ym_str not in finale_list) and (not is_first_bootstrap)
    if is_first_bootstrap or should_send_finale:
        if ym_str not in finale_list:
            finale_list.append(ym_str)
    finale_list = finale_list[-6:]

    pr_new = [x for x in pr_all if x["is_new_today"]]
    r2b_new = [x for x in r2b_all if x["is_new_today"]]
    r2a_new = [x for x in r2a_all if x["is_new_today"]]
    pairs_new = [p for p in pairs_all if p["has_new_today"]]

    send_alert = False
    mode_label = ""
    show_new_b = False
    pr_show, r2b_show, pairs_show, r2a_cnt = [], [], [], 0

    if is_first_bootstrap:
        send_alert = True
        mode_label = f"當月全市場快照・已揭露 {total_announced:,} 檔"
        pr_show, r2b_show, pairs_show, r2a_cnt = pr_all, r2b_all, pairs_all, len(r2a_all)
    elif should_send_finale:
        send_alert = True
        show_new_b = True
        mode_label = f"📊月度收官總表・今日新開 {len(new_codes_set)} 檔"
        pr_show = pr_new if pr_new else pr_all[:4]
        r2b_show = r2b_new if r2b_new else r2b_all[:4]
        pairs_show = pairs_all
        r2a_cnt = len(r2a_new)
    elif new_codes_set and (pr_new or r2b_new or pairs_new):
        send_alert = True
        show_new_b = True
        mode_label = f"今日新開 {len(new_codes_set)} 檔"
        pr_show, r2b_show, pairs_show, r2a_cnt = pr_new, r2b_new, pairs_new, len(r2a_new)
    elif manual_run:
        send_alert = True
        mode_label = f"手動驗收快照・已揭露 {total_announced:,} 檔"
        pr_show, r2b_show, pairs_show, r2a_cnt = pr_all, r2b_all, pairs_all, len(r2a_all)

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "target_ym": ym_str,
        "latest_trade_date": latest_trade_date,
        "market_temperature": mkt_temp,
        "announced_count": total_announced,
        "newly_announced_today_count": 0 if is_first_bootstrap else len(new_codes_set),
        "tier_pr_dual_ath": pr_all[:25],
        "tier_r2b_momentum_ath": r2b_all[:25],
        "tier_r2a_steady_ath": r2a_all[:25],
        "sector_divergences_ls2": pairs_all[:20],
        "state": {
            "seen_by_ym": seen_map,
            "finale_sent_ym": finale_list,
        },
    }
    save_rev_radar_output(payload)

    if send_alert:
        msg = format_rev_radar_telegram(
            ym_str=ym_str,
            mode_label=mode_label,
            total_announced=total_announced,
            new_cnt_today=len(announced_codes) if is_first_bootstrap else len(new_codes_set),
            pr_show=pr_show,
            r2b_show=r2b_show,
            r2a_cnt=r2a_cnt,
            pairs_show=pairs_show,
            mkt_temp=mkt_temp,
            show_new_badge=show_new_b,
        )
        print(msg)
        send_tg(msg)
    else:
        print(f"⏭️ {ym_str} 今日新開營收 {len(new_codes_set)} 檔，無新觸發雙王牌或純同業掉單警訊，安靜待命不打擾（耗時 {time.time()-t0:.1f}s）。")


if __name__ == "__main__":
    main()
