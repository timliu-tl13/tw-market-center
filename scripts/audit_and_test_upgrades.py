import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    send_telegram_text,
)

STOCK_CACHE_PATH = "data/stock_5y_cache.parquet"
REV_CACHE_PATH = "data/monthly_revenue_5y.parquet"
DASHBOARD_DATA_PATH = "public/market_dashboard_data.json"

HORIZONS = [3, 5, 10, 20, 60]
HORIZON_LABELS = {3: "3日", 5: "5日(1週)", 10: "10日(2週)", 20: "20日(1月)", 60: "60日(3月)"}
ROUND_TRIP_COST_PCT = 0.35  # 台股現貨單趟手續費雙邊 + 0.30% 證交稅 ≈ 0.35%
MIN_PRICE = 15.0
MIN_AVG_TURNOVER_NTD = 30_000_000  # 20日均成交金額 >= 3,000 萬台幣（確保基本面部位進出流動性）
WARMUP_TRADING_DAYS = 480          # 至少滿 ~2 年交易日暖機（涵蓋 2022 前波牛熊循環）
WARMUP_REV_MONTHS = 24             # 至少滿 24 個月營收歷史暖機


def send_chunked_telegram(sections):
    buf, cur_len, part = [], 0, 1
    for sec in sections:
        if not sec:
            continue
        txt_sec = "\n".join(sec)
        if cur_len + len(txt_sec) > 3500 and buf:
            out = "\n".join(buf)
            print(out)
            send_telegram_text(out, label=f"股價與營收創高超額報酬實測({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"股價與營收創高超額報酬實測({part})")


def load_clean_stock_universe():
    if not os.path.exists(STOCK_CACHE_PATH):
        raise FileNotFoundError(f"找不到 {STOCK_CACHE_PATH}")

    df = pd.read_parquet(STOCK_CACHE_PATH)
    id_c = "code" if "code" in df.columns else "stock_id"
    df["code"] = df[id_c].astype(str).str.strip()
    df["date"] = df["date"].astype(str).str.strip().str.replace("/", "-", regex=False).str.slice(0, 10)

    # 僅保留一般上市櫃 4 碼普通股（排除 ETF 00xx、TDR 91xx 與權證）
    df = df[
        (df["code"].str.len() == 4)
        & df["code"].str.isdigit()
        & (~df["code"].str.startswith(("00", "91")))
    ].copy()

    hi_c = "max" if "max" in df.columns else "high"
    lo_c = "min" if "min" in df.columns else "low"
    for target_c, src_c in [("open", "open"), ("high", hi_c), ("low", lo_c), ("close", "close")]:
        df[target_c] = pd.to_numeric(df[src_c], errors="coerce")

    if "vol_lots" in df.columns:
        df["vol_lots"] = pd.to_numeric(df["vol_lots"], errors="coerce").fillna(0.0)
    elif "Trading_Volume" in df.columns:
        df["vol_lots"] = pd.to_numeric(df["Trading_Volume"], errors="coerce").fillna(0.0) / 1000.0
    else:
        df["vol_lots"] = 1000.0

    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)].copy()
    df = df.sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)

    # 自動修補台股減資換發新股 / 股票面額分割 / 大額除權造成之超過 ±11.5% 隔夜斷層（滿2年上市櫃股受 ±10% 漲跌幅限制）
    g = df.groupby("code", group_keys=False)
    prev_raw_c = g["close"].shift(1)
    ov_ratio = df["open"] / prev_raw_c
    corp_jump = np.where((prev_raw_c > 0) & ((ov_ratio > 1.115) | (ov_ratio < 0.885)), ov_ratio, 1.0)
    df["_corp_jump"] = corp_jump
    cum_factor = df.groupby("code")["_corp_jump"].cumprod()

    # 以連續調整價計算真實報酬與創高突破，避免減資假創高或一拆十假崩盤污染 20d/60d 報酬
    df["adj_open"] = df["open"] / cum_factor
    df["adj_high"] = df["high"] / cum_factor
    df["adj_low"] = df["low"] / cum_factor
    df["adj_close"] = df["close"] / cum_factor

    # 流動性與均線指標（皆於 T 日收盤確立，零偷看）
    df["turnover_ntd"] = df["close"] * df["vol_lots"] * 1000.0
    df["avg_turn20"] = df.groupby("code")["turnover_ntd"].transform(lambda s: s.rolling(20, min_periods=10).mean()).fillna(0.0)
    df["ma20"] = df.groupby("code")["adj_close"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    df["bias_ma20_pct"] = (df["adj_close"] - df["ma20"]) / df["ma20"].replace(0, np.nan) * 100.0
    df["bar_idx"] = df.groupby("code").cumcount()

    return df[[
        "code", "date", "close", "avg_turn20", "bias_ma20_pct", "bar_idx",
        "adj_open", "adj_high", "adj_low", "adj_close"
    ]].reset_index(drop=True)


def load_or_fetch_monthly_revenue(codes_list, min_date_str, today_str):
    """
    讀取本地 monthly_revenue_5y.parquet（若缺檔則自動批次補抓），並嚴格建立零偷看生效日 eff_date：
      - 若含實際公告日欄位（日 != 01），取公告日之次一日；
      - 否則依台股法定營收截止日規範，統一設為 M+1 月 11 日（10日截止盤後全數揭露，11日開盤進場零偷看）。
    """
    rdf = pd.DataFrame()
    rev_mode_note = "法定 M+1 月 11 日開盤進場（零偷看基準）"

    if os.path.exists(REV_CACHE_PATH):
        try:
            rdf = pd.read_parquet(REV_CACHE_PATH)
        except Exception as e:
            print(f"⚠️ 讀取 {REV_CACHE_PATH} 失敗：{e}")

    if rdf.empty:
        print("🔄 本地無月營收快取，啟動 FinMind 批次抓取月營收...")
        start_rev = (pd.to_datetime(min_date_str) - timedelta(days=90)).strftime("%Y-%m-%d")

        def _job(c):
            d = fetch_finmind("TaiwanStockMonthRevenue", data_id=c, start_date=start_rev, end_date=today_str)
            return d if not d.empty else pd.DataFrame()

        frames = []
        with ThreadPoolExecutor(max_workers=14) as ex:
            for f in as_completed([ex.submit(_job, c) for c in codes_list[:600]]):
                r = f.result()
                if not r.empty:
                    frames.append(r)
        if frames:
            rdf = pd.concat(frames, ignore_index=True)

    if rdf.empty:
        return pd.DataFrame(), "無月營收資料"

    id_c = next((c for c in ("code", "stock_id", "data_id") if c in rdf.columns), None)
    rev_c = next((c for c in ("revenue", "month_revenue", "rev") if c in rdf.columns), None)
    if not id_c or not rev_c:
        return pd.DataFrame(), "月營收欄位無法識別"

    rdf["code"] = rdf[id_c].astype(str).str.strip()
    rdf["rev"] = pd.to_numeric(rdf[rev_c], errors="coerce")
    rdf = rdf[(rdf["code"].str.len() == 4) & (rdf["rev"] > 0)].copy()

    # 識別營收所屬年月 (ym_int = YYYY * 12 + MM) 與零偷看生效日 eff_date
    ann_col = next((c for c in ("announce_date", "release_date", "pub_date") if c in rdf.columns), None)
    has_ym = ("revenue_year" in rdf.columns) and ("revenue_month" in rdf.columns)

    if has_ym:
        ry = pd.to_numeric(rdf["revenue_year"], errors="coerce").fillna(0).astype(int)
        rm = pd.to_numeric(rdf["revenue_month"], errors="coerce").fillna(0).astype(int)
        rdf = rdf[(ry >= 2015) & (rm >= 1) & (rm <= 12)].copy()
        ry = pd.to_numeric(rdf["revenue_year"]).astype(int).to_numpy()
        rm = pd.to_numeric(rdf["revenue_month"]).astype(int).to_numpy()
        rdf["ym_idx"] = ry * 12 + rm
        nxt_y = np.where(rm == 12, ry + 1, ry)
        nxt_m = np.where(rm == 12, 1, rm + 1)
        default_eff = [f"{y:04d}-{m:02d}-11" for y, m in zip(nxt_y, nxt_m)]
    else:
        d_str = rdf["date"].astype(str).str.slice(0, 10)
        dt_s = pd.to_datetime(d_str, errors="coerce")
        rdf = rdf[dt_s.notna()].copy()
        dt_s = pd.to_datetime(rdf["date"].astype(str).str.slice(0, 10))
        max_ym = dt_s.max().strftime("%Y-%m")
        if max_ym >= today_str[:7]:
            rdf["ym_idx"] = dt_s.dt.year * 12 + dt_s.dt.month - 1
            default_eff = [f"{d.year:04d}-{d.month:02d}-11" for d in dt_s]
        else:
            rdf["ym_idx"] = dt_s.dt.year * 12 + dt_s.dt.month
            ny = np.where(dt_s.dt.month == 12, dt_s.dt.year + 1, dt_s.dt.year)
            nm = np.where(dt_s.dt.month == 12, 1, dt_s.dt.month + 1)
            default_eff = [f"{y:04d}-{m:02d}-11" for y, m in zip(ny, nm)]

    if ann_col:
        ann_s = pd.to_datetime(rdf[ann_col].astype(str).str.slice(0, 10), errors="coerce")
        if ann_s.notna().mean() > 0.7 and ann_s.dt.day.nunique() >= 5:
            rdf["eff_date"] = (ann_s + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d").fillna(pd.Series(default_eff, index=rdf.index))
            rev_mode_note = f"實際公告日({ann_col})隔天開盤進場"
        else:
            rdf["eff_date"] = default_eff
    elif "eff_date" in rdf.columns:
        rdf["eff_date"] = rdf["eff_date"].astype(str).str.slice(0, 10)
        rev_mode_note = "快取內建生效日(eff_date)開盤進場"
    else:
        d_raw = pd.to_datetime(rdf["date"].astype(str).str.slice(0, 10), errors="coerce") if "date" in rdf.columns else pd.Series(pd.NaT, index=rdf.index)
        if d_raw.notna().mean() > 0.8 and (d_raw.dt.day != 1).mean() > 0.5:
            rdf["eff_date"] = (d_raw + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
            rev_mode_note = "實際公告日隔天開盤進場"
        else:
            rdf["eff_date"] = default_eff

    rdf = rdf.sort_values(["code", "ym_idx"]).drop_duplicates(["code", "ym_idx"], keep="last").reset_index(drop=True)

    # 計算無偷看歷史最高月營收與 YoY 年增率
    g_r = rdf.groupby("code", group_keys=False)
    rdf["rev_obs_cnt"] = g_r.cumcount()
    rdf["prev_max_rev"] = g_r["rev"].transform(lambda s: s.cummax().shift(1))
    rev_lag12 = g_r["rev"].shift(12)
    ym_lag12 = g_r["ym_idx"].shift(12)
    rdf["rev_yoy_pct"] = np.where((ym_lag12 == rdf["ym_idx"] - 12) & (rev_lag12 > 0), (rdf["rev"] - rev_lag12) / rev_lag12 * 100.0, np.nan)
    rdf["is_rev_ath"] = (rdf["rev_obs_cnt"] >= WARMUP_REV_MONTHS) & (rdf["rev"] > rdf["prev_max_rev"]) & (rdf["rev_yoy_pct"].fillna(1.0) > 0.0)

    return rdf[["code", "ym_idx", "eff_date", "rev", "rev_yoy_pct", "is_rev_ath"]], rev_mode_note


def run_ath_and_revenue_event_study():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")

    sdf = load_clean_stock_universe()
    all_codes = sorted(sdf["code"].unique().tolist())
    all_dates = sorted(sdf["date"].unique().tolist())
    min_d, max_d = all_dates[0], all_dates[-1]

    # 1. 預計算全市場每日遠期報酬（同日開盤買 -> 抱 h 交易日收盤賣）
    g_s = sdf.groupby("code", group_keys=False)
    for h in HORIZONS:
        fut_c = g_s["adj_close"].shift(-h)
        sdf[f"open_fwd_{h}d"] = (fut_c - sdf["adj_open"]) / sdf["adj_open"] * 100.0

    # 2. 向量化建構每檔個股歷史最高價與前一日確立之可交易資格（嚴格截至 T-1 日，零偷看）
    sdf["prev_ath_high"] = g_s["adj_high"].transform(lambda s: s.cummax().shift(1))
    sdf["prev_ath_close"] = g_s["adj_close"].transform(lambda s: s.cummax().shift(1))
    sdf["prev_close_raw"] = g_s["close"].shift(1)
    sdf["prev_turn20"] = g_s["avg_turn20"].shift(1)
    sdf["tradable_prev"] = (sdf["bar_idx"] >= WARMUP_TRADING_DAYS) & (sdf["prev_close_raw"] >= MIN_PRICE) & (sdf["prev_turn20"] >= MIN_AVG_TURNOVER_NTD)
    sdf["tradable_cur"] = (sdf["bar_idx"] >= WARMUP_TRADING_DAYS) & (sdf["close"] >= MIN_PRICE) & (sdf["avg_turn20"] >= MIN_AVG_TURNOVER_NTD)

    # 以 T-1 日已確立可交易之全體普通股計算每日市場等權均值與中位數基準（事前對稱、無當日漲跌篩選偏誤）
    liq_pool = sdf[sdf["tradable_prev"]]
    bench_by_date = {}
    bench_med_by_date = {}
    for h in HORIZONS:
        grp_d = liq_pool.groupby("date")[f"open_fwd_{h}d"]
        bench_by_date[h] = grp_d.mean().to_dict()
        bench_med_by_date[h] = grp_d.median().to_dict()

    # 盤中觸及歷史新高 vs 收盤站上歷史新高
    sdf["touch_ath_today"] = sdf["tradable_prev"] & (sdf["adj_high"] > sdf["prev_ath_high"])
    sdf["close_ath_today"] = sdf["tradable_cur"] & (sdf["adj_close"] > sdf["prev_ath_high"])
    sdf["fakeout_ath_today"] = sdf["touch_ath_today"] & (sdf["adj_close"] < sdf["prev_ath_high"] * 0.995)

    # 計算距離上一次盤中創高相隔幾個交易日（區分『久盤 ≥20日首度突破』vs『10日內連續創高追價』）
    codes_arr = sdf["code"].to_numpy(str)
    raw_ath_touch = (sdf["adj_high"] > sdf["prev_ath_high"]).to_numpy(bool)
    gap_since_prev_ath = np.full(len(sdf), 9999, dtype=int)
    last_ath_pos = -9999
    cur_c = ""
    for idx in range(len(sdf)):
        if codes_arr[idx] != cur_c:
            cur_c = codes_arr[idx]
            last_ath_pos = -9999
        if last_ath_pos >= 0:
            gap_since_prev_ath[idx] = idx - last_ath_pos
        if raw_ath_touch[idx]:
            last_ath_pos = idx
    sdf["days_since_prev_ath"] = gap_since_prev_ath

    # 3. 載入月營收創新高事件並對齊至『生效後首個交易日』
    rev_df, rev_note = load_or_fetch_monthly_revenue(all_codes, min_d, today_str)
    rev_ath_events = set()
    rev_ath_recent_map = set()

    if not rev_df.empty:
        ath_revs = rev_df[rev_df["is_rev_ath"]].copy()
        cal_arr = np.array(all_dates, dtype="U10")
        for _, r in ath_revs.iterrows():
            c = str(r["code"])
            eff_d = str(r["eff_date"])
            pos = int(np.searchsorted(cal_arr, eff_d, side="left"))
            if pos < len(cal_arr):
                en_d = str(cal_arr[pos])
                rev_ath_events.add((c, en_d))
                for w_pos in range(pos, min(pos + 25, len(cal_arr))):
                    rev_ath_recent_map.add((c, str(cal_arr[w_pos])))

    # 4. 逐檔提取 9 組實驗事件並計算 3d / 5d / 10d / 20d / 60d 淨報酬與橫斷面超額 Alpha
    buckets = {
        "P1_intra_first": [],
        "P1_intra_all": [],
        "P2_next_first": [],
        "P2_next_chase": [],
        "P2_fakeout_next": [],
        "R1_rev_all": [],
        "R2_rev_healthy": [],
        "R2_rev_overheat": [],
        "PR_dual_king": [],
    }

    for code, grp in sdf.groupby("code", sort=False):
        g_df = grp.reset_index(drop=True)
        n_g = len(g_df)
        if n_g <= WARMUP_TRADING_DAYS + 10:
            continue

        dates_g = g_df["date"].to_numpy(str)
        adj_op = g_df["adj_open"].to_numpy(float)
        adj_hi = g_df["adj_high"].to_numpy(float)
        adj_cl = g_df["adj_close"].to_numpy(float)
        p_ath_hi = g_df["prev_ath_high"].to_numpy(float)
        touch_g = g_df["touch_ath_today"].to_numpy(bool)
        close_ath_g = g_df["close_ath_today"].to_numpy(bool)
        fake_g = g_df["fakeout_ath_today"].to_numpy(bool)
        tr_prev_g = g_df["tradable_prev"].to_numpy(bool)
        gap_ath_g = g_df["days_since_prev_ath"].to_numpy(int)
        bias20_g = g_df["bias_ma20_pct"].to_numpy(float)

        def _collect_fwd(entry_idx, entry_price, entry_date_str):
            rec = {"date": entry_date_str}
            any_h = False
            for h in HORIZONS:
                ex_idx = entry_idx + h
                if ex_idx < n_g and entry_price > 0:
                    gross_r = (adj_cl[ex_idx] - entry_price) / entry_price * 100.0
                    net_r = gross_r - ROUND_TRIP_COST_PCT
                    b_gross = bench_by_date[h].get(entry_date_str, np.nan)
                    b_med = bench_med_by_date[h].get(entry_date_str, np.nan)
                    if np.isfinite(b_gross) and np.isfinite(b_med):
                        rec[f"net_{h}"] = net_r
                        rec[f"alpha_{h}"] = gross_r - b_gross
                        rec[f"med_alpha_{h}"] = gross_r - b_med
                        any_h = True
            return rec if any_h else None

        cd_p1_first, cd_p1_all = -999, -999
        cd_p2_first, cd_p2_chase, cd_fake, cd_pr = -999, -999, -999, -999

        for i in range(WARMUP_TRADING_DAYS, n_g - 3):
            d_i = dates_g[i]

            # A. 盤中創高『當下進場』
            if touch_g[i]:
                trig_p = min(adj_hi[i], max(adj_op[i], p_ath_hi[i] * 1.002))
                if gap_ath_g[i] >= 20 and (i - cd_p1_first >= 20):
                    r_obj = _collect_fwd(i, trig_p, d_i)
                    if r_obj:
                        buckets["P1_intra_first"].append(r_obj)
                        cd_p1_first = i
                if i - cd_p1_all >= 5:
                    r_obj = _collect_fwd(i, trig_p, d_i)
                    if r_obj:
                        buckets["P1_intra_all"].append(r_obj)
                        cd_p1_all = i

            # B. 創高『隔天開盤進場』
            if i + 1 < n_g - 3:
                d_nxt = dates_g[i + 1]
                op_nxt = adj_op[i + 1]

                if close_ath_g[i]:
                    if gap_ath_g[i] >= 20 and (i - cd_p2_first >= 20):
                        r_obj = _collect_fwd(i + 1, op_nxt, d_nxt)
                        if r_obj:
                            buckets["P2_next_first"].append(r_obj)
                            cd_p2_first = i
                    elif (1 <= gap_ath_g[i] <= 10) and (i - cd_p2_chase >= 5):
                        r_obj = _collect_fwd(i + 1, op_nxt, d_nxt)
                        if r_obj:
                            buckets["P2_next_chase"].append(r_obj)
                            cd_p2_chase = i

                    if ((code, d_i) in rev_ath_recent_map) and (i - cd_pr >= 15):
                        r_obj = _collect_fwd(i + 1, op_nxt, d_nxt)
                        if r_obj:
                            buckets["PR_dual_king"].append(r_obj)
                            cd_pr = i

                if fake_g[i] and (i - cd_fake >= 10):
                    r_obj = _collect_fwd(i + 1, op_nxt, d_nxt)
                    if r_obj:
                        buckets["P2_fakeout_next"].append(r_obj)
                        cd_fake = i

            # C. 開出月營收創新高『隔天開盤進場』
            if ((code, d_i) in rev_ath_events) and tr_prev_g[i]:
                r_obj = _collect_fwd(i, adj_op[i], d_i)
                if r_obj:
                    buckets["R1_rev_all"].append(r_obj)
                    prev_bias = bias20_g[i - 1]
                    if np.isfinite(prev_bias):
                        if 0.0 <= prev_bias <= 10.0:
                            buckets["R2_rev_healthy"].append(r_obj)
                        elif prev_bias > 12.0:
                            buckets["R2_rev_overheat"].append(r_obj)

    return buckets, {
        "n_stocks": len(all_codes),
        "min_d": min_d,
        "max_d": max_d,
        "eval_start": all_dates[min(WARMUP_TRADING_DAYS, len(all_dates) - 1)],
        "rev_note": rev_note,
        "n_rev_events": len(rev_ath_events),
    }


def summarize_bucket(title, records):
    if len(records) < 15:
        return [f"• <b>{title}</b>：樣本不足 ({len(records)}筆)"]

    df_b = pd.DataFrame(records)
    lines = [f"• <b>{title}</b>（總樣本 <b>{len(df_b):,}</b> 筆）"]

    for h in HORIZONS:
        col_n, col_a, col_ma = f"net_{h}", f"alpha_{h}", f"med_alpha_{h}"
        if col_a not in df_b.columns:
            continue
        sub = df_b[["date", col_n, col_a, col_ma]].dropna()
        if len(sub) < 15:
            continue

        net_arr = sub[col_n].to_numpy(float)
        alp_arr = sub[col_a].to_numpy(float)
        malp_arr = sub[col_ma].to_numpy(float)
        mean_net = float(np.mean(net_arr))
        mean_alp = float(np.mean(alp_arr))
        med_alp = float(np.median(malp_arr))
        beat_pct = float((malp_arr > 0).mean() * 100.0)
        win_pct = float((net_arr > 0).mean() * 100.0)

        daily_cohort = sub.groupby("date")[col_a].mean().to_numpy(float)
        if len(daily_cohort) >= 10 and np.std(daily_cohort, ddof=1) > 1e-9:
            t_stat = float(np.mean(daily_cohort) / (np.std(daily_cohort, ddof=1) / np.sqrt(len(daily_cohort))))
        else:
            t_stat = 0.0

        sig_icon = "🔥顯著正超額" if (mean_alp > 0.25 and t_stat >= 2.0) else (
            "⚠️顯著落後" if (mean_alp < -0.25 and t_stat <= -2.0) else "⚪無顯著差異"
        )
        lbl = HORIZON_LABELS[h]
        lines.append(
            f"  ├ 抱<b>{lbl}</b>：均超額 <b>{mean_alp:+.2f}%</b> (中位超額 {med_alp:+.2f}%)｜"
            f"扣費淨報 <b>{mean_net:+.2f}%</b>｜勝中位股 <b>{beat_pct:.1f}%</b> (正報 {win_pct:.1f}%)｜"
            f"t={t_stat:+.2f} {sig_icon}"
        )
    return lines


def main():
    t0 = time.time()
    buckets, meta = run_ath_and_revenue_event_study()

    sec1 = [
        f"🔬 <b>【台股實證：股價創歷史新高(當下 vs 隔天) ＆ 月營收創新高 超額報酬全檢驗】</b>",
        f"📦 母體：上市櫃普通股 <b>{meta['n_stocks']}</b> 檔（排除ETF/殭屍股，限前日 ≥15元 ＆ 20日均量 ≥3,000萬）",
        f"📅 區間：{meta['min_d']} ~ {meta['max_d']}（前 2 年暖機，實測 <b>{meta['eval_start']} 起</b>；已扣 0.35% 稅費並校正減資/分割斷層）",
        f"基准：超額報酬 ＝ 策略報酬 − <b>同日全市場可交易母體等權基準報酬</b>（Fama-MacBeth 日期群聚 t 檢定，|t|≥2.0 為統計顯著）",
        "━━━━━━━━━━━━━━━━━━",
        "📈 <b>【第一部：股價創歷史新高 — 當下觸價買 vs 收盤確認隔天買】</b>",
    ]
    sec1.extend(summarize_bucket("P1a｜久盤(≥20日)首度突破新高 ➔ 【當下觸價進場】(含盤中假突破)", buckets["P1_intra_first"]))
    sec1.extend(summarize_bucket("P1b｜所有突破新高(5日冷卻) ➔ 【當下觸價進場】", buckets["P1_intra_all"]))
    sec1.extend(summarize_bucket("P2a｜久盤(≥20日)收盤確認站上新高 ➔ 【隔天開盤進場】", buckets["P2_next_first"]))
    sec1.extend(summarize_bucket("P2b｜連日創高追價(10日內已創高過) ➔ 【隔天開盤進場】", buckets["P2_next_chase"]))
    sec1.extend(summarize_bucket("P2c｜反面驗證：盤中創高但收盤殺回(假突破上影線) ➔ 隔天硬買", buckets["P2_fakeout_next"]))

    sec2 = [
        "━━━━━━━━━━━━━━━━━━",
        f"📊 <b>【第二部：開出月營收創新高隔天進場 ＆ 股價營收雙創高共振】</b>",
        f"🕒 營收時點：{meta['rev_note']}（共偵測 {meta['n_rev_events']:,} 次營收創高事件）",
        "━━━━━━━━━━━━━━━━━━",
    ]
    sec2.extend(summarize_bucket("R1｜月營收創歷史新高 ➔ 【隔天開盤無條件全買】", buckets["R1_rev_all"]))
    sec2.extend(summarize_bucket("R2a｜月營收創高 ＋ 股價站穩月線未過熱(乖離 0%~+10%) ➔ 隔天買", buckets["R2_rev_healthy"]))
    sec2.extend(summarize_bucket("R2b｜利多出盡檢驗：月營收創高 但 股價已大漲過熱(月乖離 >+12%) ➔ 隔天買", buckets["R2_rev_overheat"]))
    sec2.extend(summarize_bucket("👑 PR｜王牌雙重共振：月營收創高 ＋ 股價收盤突破歷史新高 ➔ 隔天買", buckets["PR_dual_king"]))
    sec2.append(f"⏱️ 運算耗時：{time.time() - t0:.1f} 秒")

    send_chunked_telegram([sec1, sec2])


if __name__ == "__main__":
    main()
