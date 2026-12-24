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
    from daily_alpha_lab import send_telegram_text
except Exception:
    dal = None
    send_telegram_text = lambda msg, label="": print(msg)

CORE_STOCK_CACHE_PATH = "data/stock_5y_cache.parquet"
FULL_STOCK_CACHE_PATH = "data/full_market_stock_5y.parquet"
REV_CACHE_PATH = "data/monthly_revenue_5y.parquet"
FULL_REV_CACHE_PATH = "data/full_market_rev_5y.parquet"
DASHBOARD_DATA_PATH = "public/market_dashboard_data.json"
SECTOR_MAP_PATH = "scripts/sector_mapping.json"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

HORIZONS = [3, 5, 10, 20, 60]
HORIZON_LABELS = {3: "3日", 5: "5日(1週)", 10: "10日(2週)", 20: "20日(1月)", 60: "60日(3月)"}
LONG_COST_PCT = 0.35       # 現貨做多來回手續費+證交稅 ≈ 0.35%
SHORT_COST_PCT = 0.45      # 現貨融券/股期放空來回摩擦估計 ≈ 0.45%
PAIR_TOTAL_COST_PCT = 0.80 # 多空雙腿合計摩擦（100%多 + 100%空 口徑扣 0.80%）

MIN_PRICE = 12.0
MIN_TURNOVER_ALL = 15_000_000    # 全市場可交易門檻：前日20日均成交值 >= 1,500 萬（排除無量殭屍股）
LARGE_CAP_TURNOVER = 100_000_000 # 中大型熱門股分界：20日均成交值 >= 1 億
PAIR_MIN_TURNOVER = 25_000_000   # 配對放空流動性門檻：前日20日均成交值 >= 2,500 萬
WARMUP_TRADING_DAYS = 480        # 至少 ~2 年日線暖機（涵蓋 2022 前波高點）
WARMUP_REV_MONTHS = 24           # 至少 24 個月營收歷史暖機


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
_ADAPTER = HTTPAdapter(pool_connections=28, pool_maxsize=28, max_retries=2)
_SESSION.mount("https://", _ADAPTER)
_SESSION.mount("http://", _ADAPTER)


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
            msg = str(js.get("msg", "")).lower()
            if "limit" in msg or st == 429:
                time.sleep(5 * (attempt + 1))
                continue
            return st, pd.DataFrame()
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return 500, pd.DataFrame()


def send_chunked_telegram(sections):
    buf, cur_len, part = [], 0, 1
    for sec in sections:
        if not sec:
            continue
        txt_sec = "\n".join(sec)
        if cur_len + len(txt_sec) > 3500 and buf:
            out = "\n".join(buf)
            print(out)
            send_telegram_text(out, label=f"全市場1700檔創高與同族群配對實測({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"全市場1700檔創高與同族群配對實測({part})")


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


def load_or_build_full_market_5y_prices(start_5y, today_str):
    """
    載入或建構全市場 ~1,750+ 檔上市櫃普通股 5 年日線庫 (data/full_market_stock_5y.parquet)：
    自動探測多日批次或單日橫斷面抓取，並自動過濾無漲跌幅限制之興櫃股與校正減資/分割斷層。
    """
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
    elif os.path.exists(CORE_STOCK_CACHE_PATH):
        c_tmp = pd.read_parquet(CORE_STOCK_CACHE_PATH, columns=["date"])
        all_trade_dates = sorted(c_tmp["date"].astype(str).str.slice(0, 10).unique().tolist())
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
            if not np_df.empty:
                p_cnts = np_df.groupby("date")["code"].count()
                if all(p_cnts.get(d, 0) >= 1200 for d in p_chunk):
                    chunk_sz = 4
                    day_frames.append(np_df)
                    missing_dates = missing_dates[4:]

        chunks = [missing_dates[k:k + chunk_sz] for k in range(0, len(missing_dates), chunk_sz)]
        print(f"📥 正在建立全市場 1,700+ 檔普通股 5 年日K（批次寬度={chunk_sz}日，共 {len(chunks)} 次請求）...")

        def _fetch_chunk(c_dates):
            st, d = finmind_get("TaiwanStockPrice", start_date=c_dates[0], end_date=c_dates[-1])
            return _normalize_raw_price_chunk(d) if st == 200 else pd.DataFrame()

        with ThreadPoolExecutor(max_workers=18) as ex:
            for f in as_completed([ex.submit(_fetch_chunk, ch) for ch in chunks]):
                r = f.result()
                if not r.empty:
                    day_frames.append(r)

        if not day_frames:
            raise RuntimeError("全市場日K抓取失敗（請確認 FINMIND_TOKEN 額度）")

        df = pd.concat(day_frames, ignore_index=True)
        got_cnts = df.groupby("date")["code"].count()
        retry_single = [d for d in all_trade_dates if got_cnts.get(d, 0) < 1000]
        if 0 < len(retry_single) <= 150:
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
            print(f"💾 已儲存全市場 5 年日線快取：{FULL_STOCK_CACHE_PATH}（{df['code'].nunique()} 檔 / {len(df):,} 筆）")
        except Exception:
            pass
    else:
        df = norm_existing[(norm_existing["open"] > 0) & (norm_existing["close"] > 0)].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)

    # 剔除無 ±10% 漲跌幅限制之興櫃股
    g = df.groupby("code", group_keys=False)
    df["bar_idx"] = g.cumcount()
    prev_c = g["close"].shift(1)
    d_ret_abs = ((df["close"] - prev_c) / prev_c.replace(0, np.nan)).abs()
    emg_cnt = ((df["bar_idx"] >= 10) & (d_ret_abs > 0.115)).groupby(df["code"]).transform("sum")
    df = df[emg_cnt <= 6].copy().reset_index(drop=True)

    # 校正減資換發新股 / 股票面額分割造成之超過 ±11.5% 隔夜斷層
    g = df.groupby("code", group_keys=False)
    df["bar_idx"] = g.cumcount()
    prev_raw_c = g["close"].shift(1)
    ov_ratio = df["open"] / prev_raw_c
    corp_jump = np.where((df["bar_idx"] >= 10) & (prev_raw_c > 0) & ((ov_ratio > 1.115) | (ov_ratio < 0.885)), ov_ratio, 1.0)
    df["_corp_jump"] = corp_jump.astype("float64")
    cum_factor = df.groupby("code")["_corp_jump"].cumprod()

    df["adj_open"] = (df["open"].astype("float64") / cum_factor).astype("float32")
    df["adj_high"] = (df["high"].astype("float64") / cum_factor).astype("float32")
    df["adj_low"] = (df["low"].astype("float64") / cum_factor).astype("float32")
    df["adj_close"] = (df["close"].astype("float64") / cum_factor).astype("float32")

    df["turnover_ntd"] = df["close"].astype("float64") * df["vol_lots"].astype("float64") * 1000.0
    df["avg_turn20"] = df.groupby("code")["turnover_ntd"].rolling(20, min_periods=10).mean().reset_index(level=0, drop=True).fillna(0.0)
    ma20 = df.groupby("code")["adj_close"].rolling(20, min_periods=15).mean().reset_index(level=0, drop=True)
    df["bias_ma20_pct"] = ((df["adj_close"] - ma20) / ma20.replace(0, np.nan) * 100.0).astype("float32")

    return df[[
        "code", "date", "close", "avg_turn20", "bias_ma20_pct", "bar_idx",
        "adj_open", "adj_high", "adj_low", "adj_close"
    ]].reset_index(drop=True)


def load_or_build_full_market_revenue(codes_list, start_5y, today_str):
    """載入或建構全市場月營收 5 年資料庫，嚴格將生效日設為法定截止隔日 M+1 月 11 日（零偷看）"""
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
        print(f"📥 正在抓取全市場月營收歷史 ({len(months_seq)} 個月份)...")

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
            if os.path.exists(REV_CACHE_PATH):
                try:
                    frames.append(pd.read_parquet(REV_CACHE_PATH))
                except Exception:
                    pass
            already_c = set(frames[0][next(c for c in ("code", "stock_id") if c in frames[0].columns)].astype(str)) if frames else set()
            todo_c = [c for c in codes_list if c not in already_c]

            def _c_rev(c):
                _, d = finmind_get("TaiwanStockMonthRevenue", data_id=c, start_date=start_rev, end_date=today_str)
                return d

            with ThreadPoolExecutor(max_workers=18) as ex:
                for f in as_completed([ex.submit(_c_rev, c) for c in todo_c]):
                    r = f.result()
                    if not r.empty:
                        frames.append(r)

        if frames:
            rdf = pd.concat(frames, ignore_index=True)
            try:
                os.makedirs("data", exist_ok=True)
                rdf.to_parquet(FULL_REV_CACHE_PATH, index=False, compression="snappy")
            except Exception:
                pass

    if rdf.empty:
        return pd.DataFrame()

    id_c = next((c for c in ("code", "stock_id", "data_id") if c in rdf.columns), None)
    rev_c = next((c for c in ("revenue", "month_revenue", "rev") if c in rdf.columns), None)
    if not id_c or not rev_c:
        return pd.DataFrame()

    rdf["code"] = rdf[id_c].astype(str).str.strip()
    rdf["rev"] = pd.to_numeric(rdf[rev_c], errors="coerce")
    rdf = rdf[(rdf["code"].str.len() == 4) & rdf["code"].str.isdigit() & (~rdf["code"].str.startswith(("00", "91"))) & (rdf["rev"] > 0)].copy()

    if ("revenue_year" in rdf.columns) and ("revenue_month" in rdf.columns):
        ry = pd.to_numeric(rdf["revenue_year"], errors="coerce").fillna(0).astype(int)
        rm = pd.to_numeric(rdf["revenue_month"], errors="coerce").fillna(0).astype(int)
        rdf = rdf[(ry >= 2015) & (rm >= 1) & (rm <= 12)].copy()
        ry = pd.to_numeric(rdf["revenue_year"]).astype(int).to_numpy()
        rm = pd.to_numeric(rdf["revenue_month"]).astype(int).to_numpy()
        rdf["ym_idx"] = ry * 12 + rm
        ny = np.where(rm == 12, ry + 1, ry)
        nm = np.where(rm == 12, 1, rm + 1)
        rdf["eff_date"] = [f"{y:04d}-{m:02d}-11" for y, m in zip(ny, nm)]
    else:
        dt_s = pd.to_datetime(rdf["date"].astype(str).str.slice(0, 10), errors="coerce")
        rdf = rdf[dt_s.notna()].copy()
        dt_s = pd.to_datetime(rdf["date"].astype(str).str.slice(0, 10))
        rdf["ym_idx"] = dt_s.dt.year * 12 + dt_s.dt.month - 1
        rdf["eff_date"] = [f"{d.year:04d}-{d.month:02d}-11" for d in dt_s]

    rdf = rdf.sort_values(["code", "ym_idx"]).drop_duplicates(["code", "ym_idx"], keep="last").reset_index(drop=True)
    g_r = rdf.groupby("code", group_keys=False)
    rdf["rev_obs_cnt"] = g_r.cumcount()
    rdf["prev_max_rev"] = g_r["rev"].cummax().groupby(rdf["code"]).shift(1)
    rev_lag12 = g_r["rev"].shift(12)
    ym_lag12 = g_r["ym_idx"].shift(12)
    rdf["rev_yoy_pct"] = np.where((ym_lag12 == rdf["ym_idx"] - 12) & (rev_lag12 > 0), (rdf["rev"] - rev_lag12) / rev_lag12 * 100.0, np.nan)
    rdf["is_rev_ath"] = (rdf["rev_obs_cnt"] >= WARMUP_REV_MONTHS) & (rdf["rev"] > rdf["prev_max_rev"]) & (rdf["rev_yoy_pct"].fillna(1.0) > 0.0)

    return rdf[["code", "ym_idx", "eff_date", "rev", "rev_yoy_pct", "is_rev_ath"]].reset_index(drop=True)


def build_unified_sector_map():
    """優先採用戰情室 107 細產業分類，未覆蓋之中小型股以 FinMind 官方上市櫃產業分類補齊"""
    code_to_subsecs = {}
    name_to_code = {}

    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                dash = json.load(f)
            for c, inf in (dash.get("all_quotes") or {}).items():
                if inf.get("n"):
                    name_to_code[str(inf["n"]).strip()] = str(c).strip()
            raw_ss = dash.get("stock_sectors") or {}
            for c, secs in raw_ss.items():
                if isinstance(secs, list) and secs:
                    code_to_subsecs[str(c).strip()] = [str(x).strip() for x in secs if str(x).strip()]
            for it in (dash.get("v7_stocks") or []):
                c = str(it.get("c", "")).strip()
                if c and c not in code_to_subsecs:
                    sc = it.get("secs") if isinstance(it.get("secs"), list) else ([it["sec"]] if it.get("sec") else [])
                    if sc:
                        code_to_subsecs[c] = [str(x).strip() for x in sc if str(x).strip()]
        except Exception:
            pass

    if os.path.exists(SECTOR_MAP_PATH):
        try:
            with open(SECTOR_MAP_PATH, "r", encoding="utf-8") as f:
                s_list = json.load(f)
            for sec in s_list:
                sn = str(sec.get("name", "")).strip()
                if not sn:
                    continue
                for m in (sec.get("members") or []):
                    mc = str(m.get("c") or name_to_code.get(str(m.get("n", "")).strip(), "") or "").strip()
                    if len(mc) == 4 and mc.isdigit():
                        lst = code_to_subsecs.setdefault(mc, [])
                        if sn not in lst:
                            lst.append(sn)
        except Exception:
            pass

    sec_sizes = {}
    for secs in code_to_subsecs.values():
        for sn in secs:
            sec_sizes[sn] = sec_sizes.get(sn, 0) + 1

    primary_sector = {}
    subsec_cnt = 0
    for c, secs in code_to_subsecs.items():
        valid_s = [sn for sn in secs if sec_sizes.get(sn, 0) >= 3]
        if valid_s:
            valid_s.sort(key=lambda sn: sec_sizes.get(sn, 999))
            primary_sector[c] = f"細:{valid_s[0]}"
            subsec_cnt += 1

    _, info_df = finmind_get("TaiwanStockInfo")
    off_cnt = 0
    if not info_df.empty and {"stock_id", "industry_category"}.issubset(set(info_df.columns)):
        bad_cats = {"其他", "其他業", "存託憑證", "受益證券", "指數投資證券(ETN)", "ETF", ""}
        for _, r in info_df.drop_duplicates("stock_id").iterrows():
            c = str(r["stock_id"]).strip()
            cat = str(r["industry_category"]).strip()
            if len(c) == 4 and c.isdigit() and (c not in primary_sector) and (cat not in bad_cats):
                primary_sector[c] = f"官:{cat}"
                off_cnt += 1

    return primary_sector, subsec_cnt, off_cnt


def summarize_long_bucket(title, records):
    if len(records) < 20:
        return [f"• <b>{title}</b>：樣本不足 ({len(records)}筆)"]
    df_b = pd.DataFrame(records)
    lines = [f"• <b>{title}</b>（樣本 <b>{len(df_b):,}</b> 筆）"]
    for h in HORIZONS:
        cn, ca, cma = f"net_{h}", f"alpha_{h}", f"med_alpha_{h}"
        if ca not in df_b.columns:
            continue
        sub = df_b[["date", cn, ca, cma]].dropna()
        if len(sub) < 20:
            continue
        na, aa, maa = sub[cn].to_numpy(float), sub[ca].to_numpy(float), sub[cma].to_numpy(float)
        dc = sub.groupby("date")[ca].mean().to_numpy(float)
        t_st = float(np.mean(dc) / (np.std(dc, ddof=1) / np.sqrt(len(dc)))) if (len(dc) >= 10 and np.std(dc, ddof=1) > 1e-9) else 0.0
        icon = "🔥顯著正超額" if (np.mean(aa) > 0.25 and t_st >= 2.0) else ("⚠️顯著落後" if (np.mean(aa) < -0.25 and t_st <= -2.0) else "⚪不顯著")
        lines.append(
            f"  ├ 抱<b>{HORIZON_LABELS[h]}</b>：均超額 <b>{np.mean(aa):+.2f}%</b> (中位 {np.median(maa):+.2f}%)｜"
            f"淨報 <b>{np.mean(na):+.2f}%</b>｜勝中位股 <b>{(maa > 0).mean()*100:.1f}%</b>｜t={t_st:+.2f} {icon}"
        )
    return lines


def summarize_pair_bucket(title, month_cohort_rows):
    if len(month_cohort_rows) < 8:
        return [f"• <b>{title}</b>：有效配對月份不足 ({len(month_cohort_rows)}個月)"]
    df_p = pd.DataFrame(month_cohort_rows)
    tot_pairs = int(df_p["n_sectors"].sum())
    lines = [f"• <b>{title}</b>（共 <b>{len(df_p)}</b> 個月 / 累計 <b>{tot_pairs}</b> 組同族群對決）"]
    for h in HORIZONS:
        cl, cs, csp, csa = f"long_net_{h}", f"short_prof_{h}", f"spread_net_{h}", f"short_alpha_{h}"
        if csp not in df_p.columns:
            continue
        sub = df_p[[cl, cs, csp, csa]].dropna()
        if len(sub) < 8:
            continue
        l_a = sub[cl].to_numpy(float)
        s_a = sub[cs].to_numpy(float)
        sp_a = sub[csp].to_numpy(float)
        sa_a = sub[csa].to_numpy(float)
        sd = float(np.std(sp_a, ddof=1))
        t_st = float(np.mean(sp_a) / (sd / np.sqrt(len(sp_a)))) if sd > 1e-9 else 0.0
        win_m = float((sp_a > 0).mean() * 100.0)
        worst_pair = float(np.min(sp_a))
        worst_long = float(np.min(l_a))
        icon = "🏆顯著正Alpha" if (np.mean(sp_a) > 0.30 and t_st >= 2.0) else ("❌拖累/軋空" if np.mean(sp_a) < 0 else "⚪微幅/不顯著")
        lines.append(
            f"  ├ 抱<b>{HORIZON_LABELS[h]}</b>：多空淨差 <b>{np.mean(sp_a):+.2f}%</b> (月勝率 <b>{win_m:.0f}%</b>｜t={t_st:+.2f} {icon})\n"
            f"  │   └ 多腿淨報 <b>{np.mean(l_a):+.2f}%</b> (最慘月{worst_long:+.1f}%) ｜ 空腿淨損益 <b>{np.mean(s_a):+.2f}%</b> (較大盤弱 <b>{np.mean(sa_a):+.2f}%</b>｜配對最慘月{worst_pair:+.1f}%)"
        )
    return lines


def main():
    t0 = time.time()
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1865)).strftime("%Y-%m-%d")

    sdf = load_or_build_full_market_5y_prices(start_5y, today_str)
    all_dates = sorted(sdf["date"].unique().tolist())
    cal_arr = np.array(all_dates, dtype="U10")

    tradable_codes_ever = sorted(sdf[sdf["avg_turn20"] >= MIN_TURNOVER_ALL]["code"].unique().tolist())
    rev_df = load_or_build_full_market_revenue(tradable_codes_ever, start_5y, today_str)
    sector_map, n_subsec, n_offsec = build_unified_sector_map()

    g_s = sdf.groupby("code", group_keys=False)
    for h in HORIZONS:
        sdf[f"open_fwd_{h}d"] = (g_s["adj_close"].shift(-h) - sdf["adj_open"]) / sdf["adj_open"] * 100.0

    sdf["prev_ath_high"] = g_s["adj_high"].cummax().groupby(sdf["code"]).shift(1)
    sdf["prev_close_raw"] = g_s["close"].shift(1)
    sdf["prev_turn20"] = g_s["avg_turn20"].shift(1)
    sdf["prev_bias20"] = g_s["bias_ma20_pct"].shift(1)
    sdf["tradable_prev"] = (sdf["bar_idx"] >= WARMUP_TRADING_DAYS) & (sdf["prev_close_raw"] >= MIN_PRICE) & (sdf["prev_turn20"] >= MIN_TURNOVER_ALL)
    sdf["tradable_cur"] = (sdf["bar_idx"] >= WARMUP_TRADING_DAYS) & (sdf["close"] >= MIN_PRICE) & (sdf["avg_turn20"] >= MIN_TURNOVER_ALL)

    liq_pool = sdf[sdf["tradable_prev"]]
    bench_mean, bench_med = {}, {}
    for h in HORIZONS:
        gd = liq_pool.groupby("date")[f"open_fwd_{h}d"]
        bench_mean[h] = gd.mean().to_dict()
        bench_med[h] = gd.median().to_dict()

    sdf["touch_ath"] = sdf["tradable_prev"] & (sdf["adj_high"] > sdf["prev_ath_high"])
    sdf["close_ath"] = sdf["tradable_cur"] & (sdf["adj_close"] > sdf["prev_ath_high"])

    c_arr = sdf["code"].to_numpy(str)
    raw_t = (sdf["adj_high"] > sdf["prev_ath_high"]).to_numpy(bool)
    gap_ath = np.full(len(sdf), 9999, dtype=int)
    last_p, cur_c = -9999, ""
    for idx in range(len(sdf)):
        if c_arr[idx] != cur_c:
            cur_c = c_arr[idx]
            last_p = -9999
        if last_p >= 0:
            gap_ath[idx] = idx - last_p
        if raw_t[idx]:
            last_p = idx
    sdf["gap_ath"] = gap_ath

    rev_events_by_code = {}
    rev_recent_by_code = {}
    rev_monthly_records = pd.DataFrame()
    n_total_rev_ath = 0
    if not rev_df.empty:
        pos_arr = np.searchsorted(cal_arr, rev_df["eff_date"].to_numpy(dtype="U10"), side="left")
        valid_m = pos_arr < len(cal_arr)
        rev_valid = rev_df[valid_m].copy()
        rev_valid["entry_date"] = cal_arr[pos_arr[valid_m]]
        rev_monthly_records = rev_valid

        for _, r in rev_valid[rev_valid["is_rev_ath"]].iterrows():
            c_str, ed_str = str(r["code"]), str(r["entry_date"])
            rev_events_by_code.setdefault(c_str, set()).add(ed_str)
            n_total_rev_ath += 1
            p0 = int(np.searchsorted(cal_arr, ed_str, side="left"))
            rc_set = rev_recent_by_code.setdefault(c_str, set())
            for wp in range(p0, min(p0 + 25, len(cal_arr))):
                rc_set.add(str(cal_arr[wp]))

    buckets = {
        "P1a_all": [], "P2a_all": [], "P2a_large": [], "P2a_small": [],
        "R1_all": [], "R2a_all": [], "R2b_all": [], "PR_all": [],
    }

    for code, grp in sdf.groupby("code", sort=False):
        n_g = len(grp)
        if n_g <= WARMUP_TRADING_DAYS + 10:
            continue
        ds = grp["date"].to_numpy(str)
        aop = grp["adj_open"].to_numpy(float)
        ahi = grp["adj_high"].to_numpy(float)
        acl = grp["adj_close"].to_numpy(float)
        path = grp["prev_ath_high"].to_numpy(float)
        t_ath = grp["touch_ath"].to_numpy(bool)
        c_ath = grp["close_ath"].to_numpy(bool)
        tr_p = grp["tradable_prev"].to_numpy(bool)
        g_ath = grp["gap_ath"].to_numpy(int)
        aturn = grp["avg_turn20"].to_numpy(float)
        b20 = grp["bias_ma20_pct"].to_numpy(float)

        c_rev_ev = rev_events_by_code.get(code)
        c_rev_rc = rev_recent_by_code.get(code)

        def _mk_rec(en_i, en_p, en_d):
            rec = {"date": en_d}
            ok = False
            for h in HORIZONS:
                if en_i + h < n_g and en_p > 0:
                    gr = (acl[en_i + h] - en_p) / en_p * 100.0
                    bm, bmd = bench_mean[h].get(en_d, np.nan), bench_med[h].get(en_d, np.nan)
                    if np.isfinite(bm) and np.isfinite(bmd):
                        rec[f"net_{h}"] = gr - LONG_COST_PCT
                        rec[f"alpha_{h}"] = gr - bm
                        rec[f"med_alpha_{h}"] = gr - bmd
                        ok = True
            return rec if ok else None

        cd1 = -999
        for i in np.flatnonzero(t_ath):
            if i < WARMUP_TRADING_DAYS or i >= n_g - 3:
                continue
            if g_ath[i] >= 20 and (i - cd1 >= 20):
                trig_p = min(ahi[i], max(aop[i], path[i] * 1.002))
                ro = _mk_rec(i, trig_p, ds[i])
                if ro:
                    buckets["P1a_all"].append(ro)
                    cd1 = i

        cd2, cd_pr = -999, -999
        for i in np.flatnonzero(c_ath):
            if i < WARMUP_TRADING_DAYS or i + 1 >= n_g - 3:
                continue
            dnxt, opnxt = ds[i + 1], aop[i + 1]
            if g_ath[i] >= 20 and (i - cd2 >= 20):
                ro = _mk_rec(i + 1, opnxt, dnxt)
                if ro:
                    buckets["P2a_all"].append(ro)
                    if aturn[i] >= LARGE_CAP_TURNOVER:
                        buckets["P2a_large"].append(ro)
                    else:
                        buckets["P2a_small"].append(ro)
                    cd2 = i
            if c_rev_rc and (ds[i] in c_rev_rc) and (i - cd_pr >= 15):
                ro = _mk_rec(i + 1, opnxt, dnxt)
                if ro:
                    buckets["PR_all"].append(ro)
                    cd_pr = i

        if c_rev_ev:
            ev_mask = np.isin(ds, list(c_rev_ev)) & tr_p
            for i in np.flatnonzero(ev_mask):
                if i < WARMUP_TRADING_DAYS or i >= n_g - 3:
                    continue
                ro = _mk_rec(i, aop[i], ds[i])
                if ro:
                    buckets["R1_all"].append(ro)
                    pb = b20[i - 1]
                    if np.isfinite(pb):
                        if 0.0 <= pb <= 10.0:
                            buckets["R2a_all"].append(ro)
                        elif pb > 12.0:
                            buckets["R2b_all"].append(ro)

    pair_cohorts = {"LS1_naive": [], "LS2_divergence": [], "LS3_extreme": []}
    if not rev_monthly_records.empty:
        snap_cols = ["code", "date", "prev_turn20", "prev_bias20", "tradable_prev"] + [f"open_fwd_{h}d" for h in HORIZONS]
        en_dates_set = set(rev_monthly_records["entry_date"].unique().tolist())
        stk_snap = sdf[sdf["date"].isin(en_dates_set) & sdf["tradable_prev"] & (sdf["prev_turn20"] >= PAIR_MIN_TURNOVER)][snap_cols].copy()
        merged_m = rev_monthly_records.merge(stk_snap, left_on=["code", "entry_date"], right_on=["code", "date"], how="inner")
        merged_m["sector"] = merged_m["code"].map(sector_map)
        merged_m = merged_m[merged_m["sector"].notna()].copy()

        for ym_val, m_grp in merged_m.groupby("ym_idx", sort=True):
            for ls_key in ("LS1_naive", "LS2_divergence", "LS3_extreme"):
                sec_spreads = {h: [] for h in HORIZONS}
                sec_longs = {h: [] for h in HORIZONS}
                sec_shorts = {h: [] for h in HORIZONS}
                sec_s_alphas = {h: [] for h in HORIZONS}
                active_secs = 0

                for sec_name, s_grp in m_grp.groupby("sector"):
                    if len(s_grp) < 3:
                        continue
                    if ls_key == "LS1_naive":
                        l_sub = s_grp[s_grp["is_rev_ath"]]
                        s_sub = s_grp[~s_grp["is_rev_ath"]]
                    elif ls_key == "LS2_divergence":
                        l_sub = s_grp[s_grp["is_rev_ath"] & (s_grp["prev_bias20"] >= 0.0)]
                        s_sub = s_grp[(~s_grp["is_rev_ath"]) & (s_grp["rev_yoy_pct"] < 0.0) & (s_grp["prev_bias20"] < 0.0)]
                    else:
                        yoy_q25 = float(s_grp["rev_yoy_pct"].quantile(0.25)) if s_grp["rev_yoy_pct"].notna().sum() >= 3 else 0.0
                        l_sub = s_grp[s_grp["is_rev_ath"] & (s_grp["prev_bias20"] >= 5.0)]
                        s_sub = s_grp[(~s_grp["is_rev_ath"]) & (s_grp["rev_yoy_pct"] <= min(0.0, yoy_q25)) & (s_grp["prev_bias20"] < -2.0)]

                    if l_sub.empty or s_sub.empty:
                        continue
                    active_secs += 1
                    ref_ed = str(l_sub["entry_date"].iloc[0])
                    for h in HORIZONS:
                        fc = f"open_fwd_{h}d"
                        lv = l_sub[fc].dropna()
                        sv = s_sub[fc].dropna()
                        if not lv.empty and not sv.empty:
                            l_gross = float(lv.mean())
                            s_gross = float(sv.mean())
                            mkt_b = float(bench_mean[h].get(ref_ed, 0.0))
                            sec_longs[h].append(l_gross - LONG_COST_PCT)
                            sec_shorts[h].append(-s_gross - SHORT_COST_PCT)
                            sec_s_alphas[h].append(mkt_b - s_gross)
                            sec_spreads[h].append((l_gross - s_gross) - PAIR_TOTAL_COST_PCT)

                if active_secs >= 1 and any(len(sec_spreads[h]) > 0 for h in HORIZONS):
                    row_m = {"ym_idx": int(ym_val), "n_sectors": active_secs}
                    for h in HORIZONS:
                        if sec_spreads[h]:
                            row_m[f"long_net_{h}"] = float(np.mean(sec_longs[h]))
                            row_m[f"short_prof_{h}"] = float(np.mean(sec_shorts[h]))
                            row_m[f"short_alpha_{h}"] = float(np.mean(sec_s_alphas[h]))
                            row_m[f"spread_net_{h}"] = float(np.mean(sec_spreads[h]))
                    pair_cohorts[ls_key].append(row_m)

    eval_d = all_dates[min(WARMUP_TRADING_DAYS, len(all_dates) - 1)]
    tradable_n = int(sdf[sdf["tradable_prev"]]["code"].nunique())

    sec1 = [
        f"🌐 <b>【全市場 {sdf['code'].nunique():,} 檔上市櫃普通股：股價創高 ＆ 月營收創高 實證總表】</b>",
        f"📦 掃描全體：<b>{sdf['code'].nunique():,} 檔</b>（通過前日 ≥12元 ＆ 20日均量 ≥1,500萬 可交易母體共 <b>{tradable_n:,} 檔</b>）",
        f"📅 實測視窗：<b>{eval_d} ~ {all_dates[-1]}</b>（前2年暖機｜已扣 0.35% 稅費並校正減資/分割斷層）",
        "━━━━━━━━━━━━━━━━━━",
        "📈 <b>【一、全市場股價創歷史新高：當下買 vs 隔天買 ＆ 大小型股差異】</b>",
    ]
    sec1.extend(summarize_long_bucket("P1a｜全市場久盤(≥20日)首破新高 ➔ 【當下觸價買】", buckets["P1a_all"]))
    sec1.extend(summarize_long_bucket("P2a｜全市場久盤(≥20日)收盤站上新高 ➔ 【隔天開盤買】", buckets["P2a_all"]))
    sec1.extend(summarize_long_bucket("  ↳ 拆解A：中大型熱門股(均量≥1億) 收盤創高隔天買", buckets["P2a_large"]))
    sec1.extend(summarize_long_bucket("  ↳ 拆解B：中小型股(均量1,500萬~1億) 收盤創高隔天買", buckets["P2a_small"]))

    sec2 = [
        "━━━━━━━━━━━━━━━━━━",
        f"📊 <b>【二、全市場月營收創歷史新高（每月11日開盤進場｜共 {n_total_rev_ath:,} 次創高）】</b>",
    ]
    sec2.extend(summarize_long_bucket("R1｜全市場月營收創高 ➔ 11日開盤無條件全買", buckets["R1_all"]))
    sec2.extend(summarize_long_bucket("R2a｜月營收創高 ＋ 股價溫吞未過熱(乖離 0%~+10%)", buckets["R2a_all"]))
    sec2.extend(summarize_long_bucket("R2b｜月營收創高 ＋ 股價強勢先漲(月乖離 >+12%)", buckets["R2b_all"]))
    sec2.extend(summarize_long_bucket("👑 PR｜全市場月營收創高 × 股價收盤破歷史新高", buckets["PR_all"]))

    sec3 = [
        "━━━━━━━━━━━━━━━━━━",
        "⚔️ <b>【三、同族群月營收多空配對實測（107細產業優先＋官方產業補齊）】</b>",
        f"🧭 族群覆蓋：107細產業 <b>{n_subsec}</b> 檔 ＋ 官方分類 <b>{n_offsec}</b> 檔｜限均量 ≥2,500萬｜已扣雙邊總摩擦 <b>0.80%</b>",
        "━━━━━━━━━━━━━━━━━━",
    ]
    sec3.extend(summarize_pair_bucket("LS1｜原版直覺配對：同族群【多:營收新高】vs【空:所有營收沒新高】", pair_cohorts["LS1_naive"]))
    sec3.extend(summarize_pair_bucket("LS2｜真掉單背離配對：同族群【多:營收新高且站上月線】vs【空:營收年減YoY<0%且破月線】", pair_cohorts["LS2_divergence"]))
    sec3.extend(summarize_pair_bucket("LS3｜極端強弱配對：同族群【多:營收新高+乖離>5%】vs【空:同業YoY墊底且乖離<-2%】", pair_cohorts["LS3_extreme"]))
    sec3.append(f"⏱️ 總運算耗時：{time.time() - t0:.1f} 秒")

    send_chunked_telegram([sec1, sec2, sec3])


if __name__ == "__main__":
    main()
