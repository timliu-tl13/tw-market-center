import os
import sys
import re
import json
import time
from glob import glob
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    calc_risk_metrics,
    send_telegram_text,
    FINMIND_TOKEN,
    FINMIND_URL,
    STOCK_CACHE_PATH,
    DASHBOARD_DATA_PATH
)

ACTIVE_ETF_DIR = "data/active_etf"
ACTIVE_DAILY_DIR = os.path.join(ACTIVE_ETF_DIR, "daily")
ACTIVE_HIST_PATH = os.path.join(ACTIVE_ETF_DIR, "active_etf_holdings_hist.parquet")

# 2026年底規模破百億之 12 大純台股主動式 ETF（排除海外股與債券型 D 系列）
TOP_TW_ACTIVE_ETFS = {
    "00981A": "主動統一台股增長",
    "00406A": "主動中信台灣收益",
    "00403A": "主動統一升級50",
    "00991A": "主動復華未來50",
    "00992A": "主動群益科技創新",
    "00982A": "主動群益台灣強棒",
    "00400A": "主動國泰動能高息",
    "00985A": "主動野村台灣50",
    "00405A": "主動富邦台灣龍耀",
    "00407A": "主動凱基台灣",
    "00980A": "主動野村臺灣優選",
    "00415A": "主動群益核心50",
}


class _SimpleTableParser(HTMLParser):
    """純標準庫 HTML 表格解析器（免安裝 lxml / bs4）"""
    def __init__(self):
        super().__init__()
        self.rows = []
        self._in_tr = False
        self._in_cell = False
        self._curr_row = []
        self._curr_text = []
        self._curr_hrefs = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t == "tr":
            self._in_tr = True
            self._curr_row = []
        elif t in ("td", "th") and self._in_tr:
            self._in_cell = True
            self._curr_text = []
            self._curr_hrefs = []
        elif t == "a" and self._in_cell:
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self._curr_hrefs.append(str(v))

    def handle_data(self, data):
        if self._in_cell:
            self._curr_text.append(data)

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            txt = " ".join("".join(self._curr_text).split())
            href_blob = " ".join(self._curr_hrefs)
            self._curr_row.append((txt, href_blob))
            self._in_cell = False
        elif t == "tr" and self._in_tr:
            if self._curr_row:
                self.rows.append(self._curr_row)
            self._in_tr = False


def _is_valid_tw_stock(code):
    c = str(code or "").strip()
    return len(c) == 4 and c.isdigit() and (not c.startswith("00"))


def _normalize_finmind_holding_df(raw_df, etf_code):
    """動態識別 FinMind TaiwanStockActiveETFHolding 欄位並標準化為 [date, etf_id, code, shares, weight_pct]"""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    cols = list(raw_df.columns)
    date_col = next((c for c in cols if c.lower() in ("date", "trading_date", "data_date")), None)
    if not date_col:
        return pd.DataFrame()

    # 找出 4 碼成分股代號欄位（排除值等於 etf_code 本身的欄位）
    best_code_col = None
    best_ratio = 0.0
    for c in cols:
        if c == date_col:
            continue
        sample = raw_df[c].dropna().astype(str).str.strip().head(200)
        if sample.empty:
            continue
        if (sample.str.upper() == etf_code.upper()).mean() > 0.5:
            continue
        r4 = sample.str.match(r"^\d{4}$").mean()
        if r4 > best_ratio and r4 >= 0.35:
            best_ratio = r4
            best_code_col = c

    if not best_code_col:
        return pd.DataFrame()

    rem_cols = [c for c in cols if c not in (date_col, best_code_col)]
    weight_col = next(
        (c for c in rem_cols if any(k in c.lower() for k in ("weight", "ratio", "pct", "percent")) and not any(b in c.lower() for b in ("chg", "change", "diff"))),
        None
    )
    shares_col = next(
        (c for c in rem_cols if any(k in c.lower() for k in ("share", "lot", "unit", "vol", "qty")) and not any(b in c.lower() for b in ("chg", "change", "diff", "pct", "ratio", "weight"))),
        None
    )

    out = pd.DataFrame({
        "date": raw_df[date_col].astype(str).str.slice(0, 10),
        "etf_id": etf_code,
        "code": raw_df[best_code_col].astype(str).str.strip(),
        "shares": raw_df[shares_col].apply(sfloat) if shares_col else 0.0,
        "weight_pct": raw_df[weight_col].apply(sfloat) if weight_col else 0.0,
    })
    out = out[out["code"].apply(_is_valid_tw_stock)].copy()
    out = out[(out["shares"] > 0) | (out["weight_pct"] > 0)].drop_duplicates(["date", "etf_id", "code"], keep="last")
    return out


def fetch_finmind_active_etf_history(start_date="2025-05-01", end_date=None):
    """第一順位：嘗試從 FinMind TaiwanStockActiveETFHolding 取得 2025-05 以來完整每日持股歷史"""
    if not FINMIND_TOKEN:
        return pd.DataFrame(), "未設定 FINMIND_TOKEN"
    if not end_date:
        end_date = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d")

    frames = []
    logged_schema = False
    last_msg = ""

    for idx, etf_code in enumerate(TOP_TW_ACTIVE_ETFS.keys()):
        params = {
            "dataset": "TaiwanStockActiveETFHolding",
            "data_id": etf_code,
            "start_date": start_date,
            "end_date": end_date,
            "token": FINMIND_TOKEN
        }
        try:
            r = requests.get(FINMIND_URL, params=params, timeout=25).json()
            msg = str(r.get("msg", ""))
            last_msg = msg
            if msg != "success":
                if idx == 0 and any(k in msg.lower() for k in ("permission", "sponsor", "vip", "level", "auth", "token", "upgrade")):
                    return pd.DataFrame(), f"FinMind 權限限制 ({msg})"
                continue
            data_rows = r.get("data") or []
            if not data_rows:
                continue
            raw_df = pd.DataFrame(data_rows)
            if not logged_schema:
                print(f"📂 FinMind TaiwanStockActiveETFHolding 欄位識別：{list(raw_df.columns)}")
                logged_schema = True
            norm_df = _normalize_finmind_holding_df(raw_df, etf_code)
            if not norm_df.empty:
                frames.append(norm_df)
                print(f"  ✅ [FinMind] {etf_code}：{norm_df['date'].nunique()} 交易日 / {len(norm_df):,} 筆持股")
        except Exception as e:
            last_msg = str(e)

    if not frames:
        return pd.DataFrame(), (last_msg or "無回傳資料")
    return pd.concat(frames, ignore_index=True), "FinMind 歷史明細"


def _extract_holdings_from_json_obj(obj, results_dict):
    """遞迴掃描網頁內嵌 __NEXT_DATA__ JSON 中之成分股清單"""
    if isinstance(obj, dict):
        code_val = None
        for ck in ("stockId", "stock_id", "commKey", "symbol", "code", "securityCode", "id"):
            v = str(obj.get(ck, "")).strip()
            if _is_valid_tw_stock(v):
                code_val = v
                break
        if code_val:
            w_val = 0.0
            s_val = 0.0
            for wk in ("weight", "weights", "ratio", "holdingRatio", "pct", "netAssetRatio", "proportion"):
                if wk in obj and obj[wk] is not None:
                    w_val = sfloat(obj[wk])
                    break
            for sk in ("shares", "holdingShares", "volume", "lots", "unit", "qty", "stockShares"):
                if sk in obj and obj[sk] is not None:
                    s_val = sfloat(obj[sk])
                    break
            if w_val > 0 or s_val > 0:
                prev = results_dict.get(code_val, {"shares": 0.0, "weight_pct": 0.0})
                results_dict[code_val] = {
                    "shares": max(prev["shares"], s_val),
                    "weight_pct": max(prev["weight_pct"], w_val)
                }
        for val in obj.values():
            if isinstance(val, (dict, list)):
                _extract_holdings_from_json_obj(val, results_dict)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _extract_holdings_from_json_obj(item, results_dict)


def _scrape_single_etf_web_fallback(etf_code, today_str):
    """第二順位：公開網頁雙備援爬蟲（Pocket __NEXT_DATA__ ➔ MoneyDJ Basic0007B 表格）"""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0",
        "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8"
    }

    # 備援 2A：Pocket Next.js 結構化 JSON
    try:
        url_p = f"https://www.pocket.tw/etf/tw/{etf_code}/fundholding"
        r = requests.get(url_p, headers=headers, timeout=12)
        if r.status_code == 200:
            m_date = re.search(r"(202[5-9])[-/](\d{2})[-/](\d{2})", r.text)
            snap_d = f"{m_date.group(1)}-{m_date.group(2)}-{m_date.group(3)}" if m_date else today_str
            m_next = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.S)
            if m_next:
                j_obj = json.loads(m_next.group(1))
                found = {}
                _extract_holdings_from_json_obj(j_obj, found)
                if len(found) >= 10:
                    rows = [
                        {"date": snap_d, "etf_id": etf_code, "code": k, "shares": v["shares"], "weight_pct": v["weight_pct"]}
                        for k, v in found.items()
                    ]
                    return pd.DataFrame(rows), "Pocket結構化網頁"
    except Exception:
        pass

    # 備援 2B：MoneyDJ Basic0007B.xdjhtm 完整持股表（支援單欄與左右雙欄並排表格）
    for sfx in ("TW", "TWO"):
        try:
            url_m = f"https://www.moneydj.com/ETF/X/Basic/Basic0007B.xdjhtm?etfid={etf_code}.{sfx}"
            r = requests.get(url_m, headers=headers, timeout=12)
            if r.status_code != 200 or len(r.text) < 500:
                continue
            m_date = re.search(r"資料日期[：:\s]*(202[5-9])[/\-](\d{1,2})[/\-](\d{1,2})", r.text)
            snap_d = f"{m_date.group(1)}-{int(m_date.group(2)):02d}-{int(m_date.group(3)):02d}" if m_date else today_str

            parser = _SimpleTableParser()
            parser.feed(r.text)
            found = {}
            for row in parser.rows:
                for idx, (txt, href) in enumerate(row):
                    m_code = re.search(r"etfid=(\d{4})\.", href) or re.search(r"\((\d{4})\)", txt) or re.match(r"^(\d{4})\s+\S+", txt)
                    if not m_code:
                        continue
                    c_code = m_code.group(1)
                    if not _is_valid_tw_stock(c_code):
                        continue
                    nums = []
                    for nxt_txt, _ in row[idx + 1: idx + 4]:
                        clean_n = nxt_txt.replace(",", "").replace("%", "").strip()
                        if re.match(r"^-?\d+(?:\.\d+)?$", clean_n):
                            nums.append(float(clean_n))
                    w_val, s_val = 0.0, 0.0
                    for nv in nums:
                        if 0 < nv <= 45.0 and w_val == 0.0:
                            w_val = nv
                        elif nv >= 100 and s_val == 0.0:
                            s_val = nv
                    if w_val > 0 or s_val > 0:
                        found[c_code] = {"shares": s_val, "weight_pct": w_val}

            if len(found) >= 10:
                rows = [
                    {"date": snap_d, "etf_id": etf_code, "code": k, "shares": v["shares"], "weight_pct": v["weight_pct"]}
                    for k, v in found.items()
                ]
                return pd.DataFrame(rows), "MoneyDJ成分股表"
        except Exception:
            continue

    return pd.DataFrame(), ""


def fetch_web_active_etf_snapshot(today_str):
    frames = []
    sources = set()
    for code in TOP_TW_ACTIVE_ETFS:
        df_sub, src = _scrape_single_etf_web_fallback(code, today_str)
        if not df_sub.empty:
            frames.append(df_sub)
            sources.add(src)
            print(f"  ✅ [{src}] {code}：抓獲 {len(df_sub)} 檔成分股（基準日 {df_sub['date'].iloc[0]}）")
        time.sleep(0.3)
    if not frames:
        return pd.DataFrame(), "網頁備援無回應"
    return pd.concat(frames, ignore_index=True), "+".join(sorted(sources))


def compute_active_consensus_signals(hist_df):
    """
    剝離散戶申贖被動流量，提取『主動經理人真新進／真加碼』共識訊號（零未來函數）：
    - 新進建倉 (is_new_init)：該 ETF 上市滿 5 個揭露日後，前 1 與前 3 揭露日持股為 0，今日權重 ≥ 0.25%
    - 主動大加碼 (is_active_add)：近 3 揭露日股數增幅扣除該 ETF 全成分股同日中位數增幅後 ≥ +8.0%，且權重 ≥ 0.35%
    """
    if hist_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = hist_df.copy()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df["code"] = df["code"].astype(str).str.strip()
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0.0)
    df["weight_pct"] = pd.to_numeric(df["weight_pct"], errors="coerce").fillna(0.0)
    df = df.drop_duplicates(["date", "etf_id", "code"], keep="last").sort_values(["etf_id", "date", "code"])

    signal_parts = []
    for etf_id, g_etf in df.groupby("etf_id", sort=False):
        etf_dates = sorted(g_etf["date"].unique().tolist())
        if len(etf_dates) < 4:
            continue
        date_to_idx = {d: i for i, d in enumerate(etf_dates)}

        # 建立 (date_idx, code) 查詢表，嚴格對齊該 ETF 自身揭露日曆
        p_shares = g_etf.pivot(index="date", columns="code", values="shares").reindex(etf_dates).fillna(0.0)
        p_weight = g_etf.pivot(index="date", columns="code", values="weight_pct").reindex(etf_dates).fillna(0.0)

        s_prev1 = p_shares.shift(1)
        s_prev3 = p_shares.shift(3)
        w_prev3 = p_weight.shift(3)

        # 計算已持有股之 3 日股數增減率，並取各日橫斷面中位數代表 ETF 單位申贖被動增減率
        held_mask = (s_prev3 > 0) & (p_shares > 0)
        raw_chg3 = np.where(held_mask, (p_shares - s_prev3) / s_prev3.replace(0, np.nan) * 100.0, np.nan)
        chg3_df = pd.DataFrame(raw_chg3, index=etf_dates, columns=p_shares.columns)
        med_inflow_3d = chg3_df.median(axis=1).fillna(0.0)
        excess_chg3_df = chg3_df.sub(med_inflow_3d, axis=0)
        w_diff3_df = p_weight - w_prev3

        # 排除該 ETF 前 4 個揭露日（避免把初始建檔誤判為全市場新進建倉）
        valid_dates = etf_dates[4:] if len(etf_dates) > 4 else []
        for d in valid_dates:
            curr_w = p_weight.loc[d]
            curr_s = p_shares.loc[d]
            active_codes = curr_w[(curr_w > 0) | (curr_s > 0)].index.tolist()
            for c in active_codes:
                w_now = float(curr_w[c])
                s_now = float(curr_s[c])
                sp1 = float(s_prev1.loc[d, c])
                sp3 = float(s_prev3.loc[d, c])
                ex_c3 = float(excess_chg3_df.loc[d, c]) if pd.notna(excess_chg3_df.loc[d, c]) else 0.0
                wd3 = float(w_diff3_df.loc[d, c]) if pd.notna(w_diff3_df.loc[d, c]) else 0.0

                is_new = int((sp1 == 0.0) and (sp3 == 0.0) and (w_now >= 0.25 or s_now >= 50_000))
                is_add = int((sp3 > 0.0) and ((ex_c3 >= 8.0 and w_now >= 0.35) or (wd3 >= 0.35 and sp1 <= s_now)))
                is_cut = int((sp3 > 0.0) and (ex_c3 <= -12.0) and (w_prev3.loc[d, c] >= 0.35))

                if is_new or is_add or is_cut:
                    signal_parts.append({
                        "date": d, "etf_id": etf_id, "code": c,
                        "weight_pct": round(w_now, 2),
                        "excess_chg3_pct": round(ex_c3, 1),
                        "is_new": is_new, "is_add": is_add, "is_cut": is_cut
                    })

    if not signal_parts:
        return pd.DataFrame(), df

    sig_df = pd.DataFrame(signal_parts)
    agg = sig_df.groupby(["date", "code"], as_index=False).agg(
        new_cnt=("is_new", "sum"),
        add_cnt=("is_add", "sum"),
        cut_cnt=("is_cut", "sum"),
        avg_weight=("weight_pct", "mean"),
        etf_list=("etf_id", lambda s: ",".join(sorted(set(s))))
    )
    agg["buy_consensus"] = agg["new_cnt"] + agg["add_cnt"]
    return agg, df


def _load_or_fetch_prices_for_codes(codes, start_date, end_date):
    """優先複用本地 stock_5y_cache.parquet，僅針對缺漏之共識標的補抓日K"""
    cached = pd.DataFrame()
    if os.path.exists(STOCK_CACHE_PATH):
        try:
            raw_c = pd.read_parquet(STOCK_CACHE_PATH)
            raw_c["code"] = raw_c["code"].astype(str).str.strip()
            cached = raw_c[(raw_c["code"].isin(codes)) & (raw_c["date"] >= "2025-01-01")][["code", "date", "open", "max", "min", "close"]].copy()
        except Exception:
            cached = pd.DataFrame()

    have_codes = set(cached["code"].unique().tolist()) if not cached.empty else set()
    missing = [c for c in codes if c not in have_codes]

    fetched = []
    if missing and FINMIND_TOKEN:
        print(f"📥 補抓 {len(missing)} 檔主動ETF共識股日K以供無偷看回測...")
        def _grab(cid):
            p = fetch_finmind("TaiwanStockPrice", data_id=cid, start_date="2025-02-01", end_date=end_date)
            if p.empty:
                return None
            p["code"] = cid
            return p[["code", "date", "open", "max", "min", "close"]]

        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_grab, c) for c in missing[:180]]
            for fut in as_completed(futs):
                r = fut.result()
                if r is not None and not r.empty:
                    fetched.append(r)

    parts = [x for x in [cached, *fetched] if not x.empty]
    if not parts:
        return pd.DataFrame()

    pdf = pd.concat(parts, ignore_index=True).drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
    for col in ["open", "max", "min", "close"]:
        pdf[col] = pdf[col].apply(sfloat)
    pdf = pdf[pdf["close"] > 0].copy()

    pdf["ma20"] = pdf.groupby("code")["close"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    pdf["bias_ma20"] = (pdf["close"] - pdf["ma20"]) / pdf["ma20"] * 100.0

    # 建立 T+1 與 T+2 開盤進場、抱 5 日與 10 日之報酬與盤中最低點停損檢核（零偷看）
    for lag in (1, 2):
        en_col = f"en_op_t{lag}"
        pdf[en_col] = pdf.groupby("code")["open"].shift(-lag)
        for hd in (5, 10):
            ex_cl = pdf.groupby("code")["close"].shift(-(lag + hd - 1))
            min_lo = pd.concat([pdf.groupby("code")["min"].shift(-(lag + k)) for k in range(hd)], axis=1).min(axis=1)
            pdf[f"ret_t{lag}_h{hd}"] = (ex_cl - pdf[en_col]) / pdf[en_col] * 100.0
            pdf[f"min_t{lag}_h{hd}"] = (min_lo - pdf[en_col]) / pdf[en_col] * 100.0

    return pdf


def backtest_active_etf_consensus(agg_sig, end_date):
    """對主動式 ETF 共識建倉訊號執行無未來函數回測（扣 0.25% 成本假設、-7.0% 硬停損）"""
    cand_codes = sorted(agg_sig[agg_sig["buy_consensus"] >= 2]["code"].unique().tolist())
    if len(cand_codes) < 5:
        return ["ℹ️ 歷史共識樣本累積未滿 5 檔，待每日排程持續累積後自動啟動回測。"]

    pdf = _load_or_fetch_prices_for_codes(cand_codes, "2025-05-01", end_date)
    if pdf.empty:
        return ["⚠️ 無法取得共識股歷史日K，略過回測。"]

    all_dates = sorted(pdf[pdf["date"] >= agg_sig["date"].min()]["date"].unique().tolist())
    merged = agg_sig.merge(pdf, on=["code", "date"], how="inner").sort_values(["date", "buy_consensus", "avg_weight"], ascending=[True, False, False])

    specs = [
        ("共識多A｜≥2檔主動ETF新進/大加碼 (T+1開盤進・抱5日)", "(buy_consensus >= 2)", 1, 5),
        ("共識多B｜≥2檔共識＋不追高(月乖離-3~+10%) (T+1進・抱10日)", "(buy_consensus >= 2) & (bias_ma20 >= -3.0) & (bias_ma20 <= 10.0)", 1, 10),
        ("延遲緩衝C｜同B但改 T+2 開盤進・抱10日 (驗證公告時差)", "(buy_consensus >= 2) & (bias_ma20 >= -3.0) & (bias_ma20 <= 10.0)", 2, 10),
        ("強共識D｜≥3檔同步加碼 或 ≥2檔從0新進 (T+1進・抱10日)", "((buy_consensus >= 3) | (new_cnt >= 2)) & (bias_ma20 >= -3.0) & (bias_ma20 <= 12.0)", 1, 10),
    ]

    lines = [
        "━━━━━━━━━━━━━━━━━━",
        f"<b>二、第8支新策略：主動式ETF共識順風車無偷看回測</b>（{agg_sig['date'].min()}~{agg_sig['date'].max()}｜扣0.25%成本｜停損-7%）"
    ]
    for title, expr, lag, hd in specs:
        r_col = f"ret_t{lag}_h{hd}"
        m_col = f"min_t{lag}_h{hd}"
        sub = merged[merged.eval(expr, engine="python").fillna(False)].dropna(subset=[r_col, m_col]).copy()
        # 每日按共識檔數與權重取前 3 檔
        sub = sub.groupby("date").head(3).copy()
        if len(sub) < 12:
            lines.append(f"• {title}：樣本偏少 ({len(sub)}筆)")
            continue

        raw_r = np.where(sub[m_col].to_numpy(dtype=float) <= -7.0, -7.0, sub[r_col].to_numpy(dtype=float))
        sub["net_ret"] = raw_r - 0.25
        daily_port = sub.groupby("date")["net_ret"].mean().sort_index() / float(hd)
        mdd, _, pf, sh, pay = calc_risk_metrics(daily_port, all_dates, hold_days=hd)
        wr = round(float((sub["net_ret"] > 0).mean() * 100.0), 1)
        avg_r = round(float(sub["net_ret"].mean()), 2)
        tag = "🔥 達標" if (pf >= 1.25 and sh >= 0.50 and avg_r >= 0.35) else ("🔍 觀察" if pf >= 1.12 else "❌ 淘汰")
        lines.append(
            f"• <b>{title}</b>｜{tag}\n"
            f"  └ {len(sub)}筆({sub['date'].nunique()}日)｜勝率 <b>{wr}%</b>｜賺賠 {pay}:1｜均 <b>{avg_r:+.2f}%</b>｜PF <b>{pf}</b>｜夏普 <b>{sh}</b>｜MDD -{mdd:.1f}%"
        )
    return lines


def build_latest_active_etf_radar(agg_sig, full_df):
    """輸出最新一日 12 大主動式 ETF 共識建倉／重倉排行榜（自動結合 V7 籌碼健康度）"""
    v7_map = {}
    name_map = {}
    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                dash = json.load(f)
            for k, v in dash.get("all_quotes", {}).items():
                name_map[str(k)] = str(v.get("n", ""))
            for s in dash.get("v7_stocks", []):
                c = str(s.get("c", ""))
                name_map[c] = str(s.get("n", name_map.get(c, "")))
                v7_map[c] = s
        except Exception:
            pass

    latest_d = str(full_df["date"].max())
    lines = ["━━━━━━━━━━━━━━━━━━"]

    if not agg_sig.empty and latest_d in agg_sig["date"].values:
        today_sig = agg_sig[(agg_sig["date"] == latest_d) & (agg_sig["buy_consensus"] >= 2)].sort_values(
            ["buy_consensus", "new_cnt", "avg_weight"], ascending=[False, False, False]
        )
        lines.append(f"🏦 <b>【最新一日 ({latest_d}) 主動式ETF共識新進／大加碼雷達】</b>")
        if today_sig.empty:
            lines.append("ℹ️ 最新揭露日無 ≥2 檔主動式 ETF 同步新進或超額大加碼之個股。")
        else:
            shown = 0
            for _, r in today_sig.iterrows():
                c = str(r["code"])
                v7 = v7_map.get(c, {})
                if int(v7.get("bs", 0) or 0) >= 2:
                    continue
                nm = name_map.get(c, "")
                d1_txt = f"｜分點 {float(v7['d1']):+.1f}%" if "d1" in v7 else ""
                lines.append(
                    f"• 🔥 <b>{c} {nm}</b>：<b>{int(r['buy_consensus'])}檔共識</b> (新進{int(r['new_cnt'])}/加碼{int(r['add_cnt'])})｜均權重 {r['avg_weight']:.2f}%{d1_txt}\n"
                    f"  └ 認養ETF：{r['etf_list']}"
                )
                shown += 1
                if shown >= 8:
                    break
    else:
        snap = full_df[full_df["date"] == latest_d]
        crowd = snap.groupby("code", as_index=False).agg(
            etf_cnt=("etf_id", "nunique"),
            avg_w=("weight_pct", "mean"),
            etfs=("etf_id", lambda s: ",".join(sorted(set(s))))
        ).sort_values(["etf_cnt", "avg_w"], ascending=[False, False]).head(8)
        lines.append(f"🏦 <b>【最新快照 ({latest_d}) 12大主動式ETF重倉共識 TOP 8】</b>（首日建檔完成，明日起自動比對加減碼）")
        for _, r in crowd.iterrows():
            c = str(r["code"])
            nm = name_map.get(c, "")
            lines.append(f"• <b>{c} {nm}</b>：<b>{int(r['etf_cnt'])}/12 檔共同持有</b>｜平均權重 <b>{r['avg_w']:.2f}%</b>")

    return lines


def run_active_etf_pipeline(run_backtest=True):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    os.makedirs(ACTIVE_DAILY_DIR, exist_ok=True)

    # 1. 優先嘗試 FinMind 歷史明細；若權限受限則自動切換公開網頁爬蟲並結合本地已存日檔
    hist_df, src_label = fetch_finmind_active_etf_history(start_date="2025-05-05", end_date=today_str)

    if not hist_df.empty:
        hist_df.to_parquet(ACTIVE_HIST_PATH, index=False, compression="snappy")
        latest_d = str(hist_df["date"].max())
        hist_df[hist_df["date"] == latest_d].to_parquet(
            os.path.join(ACTIVE_DAILY_DIR, f"{latest_d}.parquet"), index=False, compression="snappy"
        )
    else:
        print(f"ℹ️ FinMind 主動ETF明細未啟用 ({src_label})，自動切換公開網頁雙備援爬蟲...")
        snap_df, web_src = fetch_web_active_etf_snapshot(today_str)
        src_label = f"網頁備援 ({web_src})"
        if not snap_df.empty:
            snap_d = str(snap_df["date"].max())
            snap_df.to_parquet(os.path.join(ACTIVE_DAILY_DIR, f"{snap_d}.parquet"), index=False, compression="snappy")
        daily_files = sorted(glob(os.path.join(ACTIVE_DAILY_DIR, "*.parquet")))
        hist_df = pd.concat([pd.read_parquet(fp) for fp in daily_files], ignore_index=True) if daily_files else pd.DataFrame()

    if hist_df.empty:
        msg = f"⚠️ <b>【主動式ETF持股追蹤】</b>（{today_str}）未能取得持股明細（{src_label}）。"
        print(msg)
        send_telegram_text(msg, label="主動式ETF追蹤警告")
        return

    n_etfs = int(hist_df["etf_id"].nunique())
    n_days = int(hist_df["date"].nunique())
    agg_sig, full_df = compute_active_consensus_signals(hist_df)

    header = [
        f"🏦 <b>【12大台股主動式ETF・每日持股追蹤與共識回測】</b>（{today_str}）",
        f"📊 資料源：<b>{src_label}</b>｜涵蓋 <b>{n_etfs}/12 檔</b>百億級主動ETF｜累計 <b>{n_days} 個揭露日</b>（{full_df['date'].min()}~{full_df['date'].max()}）",
    ]

    bt_lines = backtest_active_etf_consensus(agg_sig, today_str) if (run_backtest and n_days >= 15 and not agg_sig.empty) else []
    radar_lines = build_latest_active_etf_radar(agg_sig, full_df)

    msg = "\n".join(header + bt_lines + radar_lines)
    print(msg)
    send_telegram_text(msg, label="主動式ETF共識回測與雷達")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "daily"
    run_active_etf_pipeline(run_backtest=(mode != "daily_only"))
