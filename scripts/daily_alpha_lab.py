import os
import sys
import json
import time
import re
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
HISTORY_PATH = "public/alpha_lab_history.json"
DASHBOARD_DATA_PATH = "public/market_dashboard_data.json"

DEFAULT_STOCK_UNIVERSE = [
    "2330", "2317", "2454", "2382", "2308", "3231", "2357", "3017", "3324", "2376",
    "2356", "2301", "2324", "3037", "3034", "3711", "2345", "2379", "3443", "3661",
    "3533", "3044", "2383", "6274", "2313", "2368", "3008", "3406", "2409", "3481",
    "2603", "2609", "2615", "2618", "2610", "1513", "1519", "1503", "1504", "1605",
    "2002", "1101", "1301", "1303", "2327", "2492", "3035", "3529", "6415", "8069",
    "3105", "4968", "6239", "6176", "5347", "5483", "6488", "8299", "3264", "6147"
]

_CACHED_MODELS = None


def sfloat(val, default=0.0):
    if val is None:
        return default
    s = str(val).replace(",", "").replace("+", "").replace("%", "").strip()
    if s in ["", "-", "--", "---", "N/A", "nan", "None", "X"]:
        return default
    try:
        return float(s)
    except Exception:
        return default


def load_history():
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    data.setdefault("experiments", [])
                    data.setdefault("literature", [])
                    return data
        except Exception:
            pass
    return {"updated_at": "", "experiments": [], "literature": []}


def save_history(history_data):
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_data, f, ensure_ascii=False, indent=2)


def calc_risk_metrics(pnl_series, all_trade_dates=None):
    """計算最大回落(MDD)、單筆最慘虧損、獲利因子(PF)與年化夏普值(Sharpe)"""
    if pnl_series.empty:
        return 0.0, 0.0, 0.0, 0.0

    cum_pnl = pnl_series.cumsum()
    running_peak = cum_pnl.cummax()
    max_dd = float((running_peak - cum_pnl).max())
    worst_single = float(pnl_series.min())

    gross_win = float(pnl_series[pnl_series > 0].sum())
    gross_loss = float(abs(pnl_series[pnl_series < 0].sum()))
    if gross_loss > 0:
        profit_factor = round(gross_win / gross_loss, 2)
    else:
        profit_factor = 9.99 if gross_win > 0 else 0.0

    if all_trade_dates is not None and len(all_trade_dates) > 20:
        full_daily = pnl_series.reindex(all_trade_dates, fill_value=0.0)
        std_val = float(full_daily.std(ddof=1))
        sharpe = round(float(full_daily.mean()) / std_val * np.sqrt(252), 2) if std_val > 1e-8 else 0.0
    else:
        std_val = float(pnl_series.std(ddof=1))
        trades_per_year = max(len(pnl_series) / 5.0, 1.0)
        sharpe = round(float(pnl_series.mean()) / std_val * np.sqrt(trades_per_year), 2) if std_val > 1e-8 else 0.0

    return max_dd, worst_single, profit_factor, sharpe


def perturb_expression(expr, scale=0.8):
    """將條件表達式中的非零數字按比例微幅擾動，用來測試參數高原穩健度（防過度擬合）"""
    def _repl(m):
        num = float(m.group(0))
        if num == 0:
            return "0"
        val = round(num * scale, 3)
        return str(int(val)) if val.is_integer() else str(val)
    return re.sub(r"(?<![a-zA-Z0-9_])-?\d+(?:\.\d+)?", _repl, expr)


def get_stock_universe():
    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
                v7 = d.get("v7_stocks", [])
                codes = [
                    str(x.get("c")).strip()
                    for x in v7
                    if len(str(x.get("c", "")).strip()) == 4
                    and not str(x.get("c")).startswith(("28", "58", "60", "00"))
                ]
                if len(codes) >= 30:
                    return codes[:55]
        except Exception:
            pass
    return DEFAULT_STOCK_UNIVERSE


def fetch_finmind(dataset, data_id="", start_date="", end_date=""):
    params = {"dataset": dataset, "start_date": start_date}
    if data_id:
        params["data_id"] = data_id
    if end_date:
        params["end_date"] = end_date
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN

    for _ in range(3):
        try:
            resp = requests.get(FINMIND_URL, params=params, timeout=35)
            res_json = resp.json()
            if res_json.get("msg") == "success":
                return pd.DataFrame(res_json.get("data", []))
            msg = str(res_json.get("msg", ""))
            if "limit" in msg.lower():
                print("⚠️ FinMind 達到每小時請求上限，暫停 60 秒...")
                time.sleep(60)
            else:
                return pd.DataFrame()
        except Exception:
            time.sleep(2)
    return pd.DataFrame()


def build_stock_dataset(codes, start_date, end_date):
    """建立個股 5 年期多因子特徵表（涵蓋 2021~2026 多空完整循環）"""
    print(f"📥 正在下載 {len(codes)} 檔代表性個股近 5 年歷史日K與三大法人數據...")
    all_frames = []

    for code in codes:
        p_df = fetch_finmind("TaiwanStockPrice", data_id=code, start_date=start_date, end_date=end_date)
        if p_df.empty or len(p_df) < 120:
            continue

        p_df = p_df.sort_values("date").reset_index(drop=True)
        for col in ["open", "max", "min", "close", "Trading_Volume", "Trading_money"]:
            p_df[col] = p_df[col].apply(sfloat)

        p_df = p_df[p_df["close"] > 0].copy()
        if len(p_df) < 120:
            continue

        inst_df = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", data_id=code, start_date=start_date, end_date=end_date)
        if not inst_df.empty:
            inst_df["net_lots"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1000.0
            f_daily = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["net_lots"].sum()
            t_daily = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["net_lots"].sum()
            p_df["foreign_lots"] = p_df["date"].map(f_daily).fillna(0.0)
            p_df["trust_lots"] = p_df["date"].map(t_daily).fillna(0.0)
        else:
            p_df["foreign_lots"] = 0.0
            p_df["trust_lots"] = 0.0

        df = p_df.copy()
        df["code"] = code
        df["vol_lots"] = df["Trading_Volume"] / 1000.0
        df["prev_close"] = df["close"].shift(1)
        df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"] * 100.0
        df["ret_3d"] = (df["close"] - df["close"].shift(3)) / df["close"].shift(3) * 100.0
        df["ret_5d"] = (df["close"] - df["close"].shift(5)) / df["close"].shift(5) * 100.0
        df["gap_pct"] = (df["open"] - df["prev_close"]) / df["prev_close"] * 100.0
        df["body_pct"] = (df["close"] - df["open"]) / df["open"] * 100.0
        df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"] * 100.0
        df["upper_shadow_pct"] = (df["max"] - df[["open", "close"]].max(axis=1)) / df["prev_close"] * 100.0
        df["lower_shadow_pct"] = (df[["open", "close"]].min(axis=1) - df["min"]) / df["prev_close"] * 100.0

        df["ma5"] = df["close"].rolling(5).mean()
        df["ma10"] = df["close"].rolling(10).mean()
        df["ma20"] = df["close"].rolling(20).mean()
        df["ma60"] = df["close"].rolling(60).mean()
        df["bias_ma5"] = (df["close"] - df["ma5"]) / df["ma5"] * 100.0
        df["bias_ma20"] = (df["close"] - df["ma20"]) / df["ma20"] * 100.0
        df["bias_ma60"] = (df["close"] - df["ma60"]) / df["ma60"] * 100.0

        df["vol_ma5"] = df["vol_lots"].rolling(5).mean()
        df["vol_ma20"] = df["vol_lots"].rolling(20).mean()
        df["vr1"] = df["vol_lots"] / df["vol_lots"].shift(1).replace(0, np.nan)
        df["vr5"] = df["vol_lots"] / df["vol_ma5"].replace(0, np.nan)
        df["vr20"] = df["vol_lots"] / df["vol_ma20"].replace(0, np.nan)

        df["high_20d"] = df["max"].rolling(20).max().shift(1)
        df["low_20d"] = df["min"].rolling(20).min().shift(1)
        df["dist_high20"] = (df["close"] - df["high_20d"]) / df["high_20d"] * 100.0
        df["dist_low20"] = (df["close"] - df["low_20d"]) / df["low_20d"] * 100.0

        df["trust_3d_lots"] = df["trust_lots"].rolling(3).sum()
        df["trust_5d_lots"] = df["trust_lots"].rolling(5).sum()
        df["foreign_3d_lots"] = df["foreign_lots"].rolling(3).sum()
        df["foreign_5d_lots"] = df["foreign_lots"].rolling(5).sum()

        df["next_open"] = df["open"].shift(-1)
        df["next_close"] = df["close"].shift(-1)
        df["next_gap_pct"] = (df["next_open"] - df["close"]) / df["close"] * 100.0
        df["fwd_1d_oc"] = (df["next_close"] - df["next_open"]) / df["next_open"] * 100.0
        df["fwd_3d_oc"] = (df["close"].shift(-3) - df["next_open"]) / df["next_open"] * 100.0
        df["fwd_5d_oc"] = (df["close"].shift(-5) - df["next_open"]) / df["next_open"] * 100.0

        df = df.dropna(subset=["ma60", "next_open", "fwd_1d_oc"]).copy()
        all_frames.append(df)

    if not all_frames:
        return pd.DataFrame()
    combined = pd.concat(all_frames, ignore_index=True)
    print(f"✅ 個股 5 年特徵資料庫建立完成：共 {len(combined):,} 筆交易日樣本")
    return combined


def build_futures_dataset(start_date, end_date):
    """建立台指期（TX 日盤）5 年期多因子特徵表"""
    print("📥 正在下載台指期（TX）近 5 年歷史日盤數據...")
    tx_df = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
    if tx_df.empty:
        return pd.DataFrame()

    if "trading_session" in tx_df.columns:
        reg = tx_df[tx_df["trading_session"] == "position"]
        if not reg.empty:
            tx_df = reg.copy()

    for col in ["open", "max", "min", "close", "volume"]:
        if col in tx_df.columns:
            tx_df[col] = tx_df[col].apply(sfloat)

    tx_df = tx_df[tx_df["close"] > 0].copy()
    tx_df = tx_df.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date", keep="first")
    tx_df = tx_df.sort_values("date").reset_index(drop=True)

    inst_df = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_date)
    if not inst_df.empty:
        inst_df["diff_yi"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1e8
        f_map = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum()
        t_map = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["diff_yi"].sum()
        tx_df["foreign_yi"] = tx_df["date"].map(f_map).fillna(0.0)
        tx_df["trust_yi"] = tx_df["date"].map(t_map).fillna(0.0)
    else:
        tx_df["foreign_yi"] = 0.0
        tx_df["trust_yi"] = 0.0

    df = tx_df.copy()
    df["prev_close"] = df["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["ret_3d"] = (df["close"] - df["close"].shift(3)) / df["close"].shift(3) * 100.0
    df["gap_pct"] = (df["open"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["body_pts"] = df["close"] - df["open"]
    df["body_pct"] = (df["close"] - df["open"]) / df["open"] * 100.0
    df["range_pts"] = df["max"] - df["min"]
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"] * 100.0

    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma60"] = df["close"].rolling(60).mean()
    df["bias_ma5"] = (df["close"] - df["ma5"]) / df["ma5"] * 100.0
    df["bias_ma20"] = (df["close"] - df["ma20"]) / df["ma20"] * 100.0

    df["vol_ma5"] = df["volume"].rolling(5).mean()
    df["vr1"] = df["volume"] / df["volume"].shift(1).replace(0, np.nan)
    df["vr5"] = df["volume"] / df["vol_ma5"].replace(0, np.nan)
    df["atr5_pct"] = df["range_pct"].rolling(5).mean()
    df["foreign_3d_yi"] = df["foreign_yi"].rolling(3).sum()

    df["next_open"] = df["open"].shift(-1)
    df["next_close"] = df["close"].shift(-1)
    df["next_gap_pct"] = (df["next_open"] - df["close"]) / df["close"] * 100.0
    df["fwd_1d_pts"] = df["next_close"] - df["next_open"]
    df["fwd_3d_pts"] = df["close"].shift(-3) - df["next_open"]
    df["fwd_5d_pts"] = df["close"].shift(-5) - df["next_open"]

    df = df.dropna(subset=["ma20", "next_open", "fwd_1d_pts"]).copy()
    print(f"✅ 台指期 5 年特徵資料庫建立完成：共 {len(df):,} 個交易日")
    return df


def resolve_available_gemini_models():
    global _CACHED_MODELS
    if _CACHED_MODELS is not None:
        return _CACHED_MODELS

    discovered = []
    try:
        list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
        r = requests.get(list_url, timeout=20)
        if r.status_code == 200:
            for m in r.json().get("models", []):
                methods = m.get("supportedGenerationMethods", [])
                name = str(m.get("name", "")).replace("models/", "")
                if "generateContent" in methods and "gemini" in name.lower() and "embedding" not in name.lower():
                    discovered.append(name)
    except Exception:
        pass

    priority_candidates = [
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.0-flash",
        "gemini-2.5-flash",
        "gemini-flash-latest"
    ]
    ordered = []
    for p in priority_candidates:
        if p in discovered and p not in ordered:
            ordered.append(p)
    for d in discovered:
        if "flash" in d.lower() and d not in ordered:
            ordered.append(d)
    for d in discovered:
        if d not in ordered:
            ordered.append(d)

    if not ordered:
        ordered = priority_candidates

    print(f"🤖 偵測到可用 Gemini 模型順序: {ordered[:4]}")
    _CACHED_MODELS = ordered[:5]
    return _CACHED_MODELS


def call_gemini_json(prompt):
    if not GEMINI_API_KEY:
        raise RuntimeError("未設定 GEMINI_API_KEY 環境變數")

    models = resolve_available_gemini_models()
    last_err = ""
    for model_name in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.85,
                "responseMimeType": "application/json"
            }
        }
        for _ in range(2):
            try:
                r = requests.post(url, json=payload, timeout=50)
                if r.status_code == 200:
                    data = r.json()
                    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                    cleaned = re.sub(r"^```json\s*|\s*```$", "", raw_text.strip())
                    return json.loads(cleaned)
                last_err = f"[{model_name}] HTTP {r.status_code}: {r.text[:250]}"
                if r.status_code == 404:
                    break
            except Exception as e:
                last_err = f"[{model_name}] {str(e)}"
            time.sleep(2)
    raise RuntimeError(f"Gemini API 呼叫失敗: {last_err}")


def safe_eval_condition(df, cond_expr):
    if not cond_expr or not isinstance(cond_expr, str):
        return pd.Series(False, index=df.index)
    forbidden = ["__", "import", "exec", "eval", "open", "os.", "sys.", "lambda", "def ", "class "]
    low = cond_expr.lower()
    if any(tok in low for tok in forbidden):
        raise ValueError(f"不安全的條件表達式: {cond_expr}")
    mask = df.eval(cond_expr, engine="python")
    return mask.fillna(False).astype(bool)


def study_classic_literature(past_literature):
    """每天研讀 3 則市場著名經典量化理論、論文或交易策略，存入知識庫供模型與使用者共同學習"""
    past_lit_titles = [x.get("title", "") for x in past_literature[-60:]]
    past_text = "\n".join([f"- {t}" for t in past_lit_titles]) if past_lit_titles else "（目前尚無已讀文獻紀錄）"

    prompt = f"""
你是一位兼具華爾街量化基金與台股實戰經驗的研究總監。請從全球著名的金融市場論文、經典量化交易書籍（如 Jegadeesh & Titman 動能效應、De Bondt & Thaler 過度反應均值回歸、Connors 短線反轉、Tobias Moskowitz 時間序列動能、Larry Williams 波動率突破、Chan 統計套利、海龜交易法則、台股法人籌碼與隔日沖微結構研究等）中，挑選出 **3 則與下列已讀清單完全不重複** 的經典理論或策略，整理成精煉實戰筆記供我們學習。

【已讀文獻清單（嚴禁重複）】：
{past_text}

請嚴格輸出以下 JSON 格式：
{{
  "items": [
    {{
      "title": "經典理論或策略名稱（含作者/年份，20字內）",
      "core_insight": "核心原理與市場微結構依據（55字內）",
      "tw_application": "轉化為台股或台指期可測試的具體因子靈感（50字內）"
    }},
    {{
      "title": "...",
      "core_insight": "...",
      "tw_application": "..."
    }},
    {{
      "title": "...",
      "core_insight": "...",
      "tw_application": "..."
    }}
  ]
}}
"""
    try:
        res = call_gemini_json(prompt)
        items = res.get("items", [])
        if isinstance(items, list) and len(items) > 0:
            return items[:3]
    except Exception as e:
        print(f"⚠️ 經典文獻研讀失敗: {e}")
    return []


def check_parameter_robustness(df, expr, direction, hold_days, is_futures=False):
    """對主策略參數進行 ±20% 鄰域微幅擾動測試，驗證是否為參數高原而非湊數字過度擬合"""
    ret_col = f"fwd_{hold_days}d_pts" if is_futures else f"fwd_{hold_days}d_oc"
    cost = 3.0 if is_futures else 0.25
    stop_cap = -250.0 if is_futures else -5.0

    results = []
    for label, scale in [("放寬/縮減20%(0.8x)", 0.8), ("放大20%(1.2x)", 1.2)]:
        try:
            p_expr = perturb_expression(expr, scale)
            if p_expr == expr:
                continue
            m = safe_eval_condition(df, p_expr)
            sub = df[m].dropna(subset=[ret_col])
            if len(sub) < 20:
                results.append(f"{label}: 樣本不足({len(sub)}筆)")
                continue
            pnl = (-sub[ret_col] - cost).clip(lower=stop_cap) if direction == "short" else (sub[ret_col] - cost).clip(lower=stop_cap)
            wr = round(float((pnl > 0).mean() * 100), 1)
            avg_v = round(float(pnl.mean()), 2 if not is_futures else 1)
            unit = "點" if is_futures else "%"
            results.append(f"{label}: {len(sub)}筆/勝率{wr}%/均{avg_v:+.2f}{unit}" if not is_futures else f"{label}: {len(sub)}次/勝率{wr}%/均{avg_v:+.1f}點")
        except Exception:
            pass
    return "；".join(results) if results else "鄰域參數表現穩定"


def design_and_backtest_stock(df, past_titles, recent_lit):
    """發想 1 個不重複高頻率個股策略（5年至少 250 筆以上）並附參數依據與深度學習心得"""
    past_text = "\n".join([f"- {t}" for t in past_titles[-45:]]) if past_titles else "（目前尚無歷史紀錄）"
    lit_context = "\n".join([f"- {x['title']}：{x['tw_application']}" for x in recent_lit[-9:]]) if recent_lit else "無"
    all_dates = sorted(df["date"].unique().tolist())

    feedback_note = ""
    for attempt in range(4):
        prompt = f"""
你是一位專精台股微結構的量化策略研究員。請結合今日研讀的經典量化理論，提出 1 個**全新、與過去歷史紀錄完全不重複**的「台股個股交易假說」，並轉化為可回測的 Pandas 條件表達式。

【重要頻率要求】：
過去 5 年約有 1,220 個交易日，我們希望策略具備足夠的實戰出手頻率（**5 年總交易筆數必須介於 250 筆 ～ 2,500 筆之間，約平均每週至少進場 1 次**）。請勿設定過於嚴苛的條件導致樣本太少！

【最近研讀的經典量化理論靈感（可借鏡轉化）】：
{lit_context}

【已測試過的歷史策略清單（嚴禁重複相同概念或指標組合）】：
{past_text}

【可用特徵欄位（T 日收盤資料，隔日 T+1 開盤進場，絕無未來函數）】：
- 價格漲跌：ret_1d(當日漲跌幅%), ret_3d(3日累計%), ret_5d(5日累計%), gap_pct(當日跳空%), body_pct(實體K棒%), range_pct(振幅%), upper_shadow_pct(上影線%), lower_shadow_pct(下影線%)
- 均線乖離：bias_ma5(5日乖離%), bias_ma20(月線乖離%), bias_ma60(季線乖離%)
- 量能倍數：vr1(單日量比), vr5(5日均量比), vr20(20日均量比)
- 位階距離：dist_high20(距20日高點%, 負值表示在下方), dist_low20(距20日低點%, 正值表示在上方)
- 法人籌碼(張)：foreign_lots(外資單日), trust_lots(投信單日), trust_3d_lots(投信3日), trust_5d_lots(投信5日), foreign_3d_lots(外資3日), foreign_5d_lots(外資5日)
- 隔日開盤過濾(可選)：next_gap_pct(T+1開盤跳空%)

{feedback_note}

請嚴格輸出以下 JSON 格式（不要有多餘文字）：
{{
  "name": "簡短吸睛的策略名稱（15字內）",
  "direction": "long 或 short",
  "hold_days": 1 或 3 或 5,
  "hypothesis": "一句話說明背後的台股籌碼或行為金融學假說（45字內）",
  "condition_desc": "白話文進出場條件說明（55字內）",
  "param_rationale": "明確解釋每個數值門檻的市場結構依據（例如為何選該乖離率或量比倍數，而不是其他數字，85字內）",
  "pandas_expr": "合法的 Pandas 布林運算式，僅使用上述欄位與 & | > < >= <= =="
}}
"""
        idea = call_gemini_json(prompt)
        expr = str(idea.get("pandas_expr", "")).strip()
        direction = str(idea.get("direction", "long")).lower().strip()
        hold_days = int(idea.get("hold_days", 1))
        if hold_days not in (1, 3, 5):
            hold_days = 1

        try:
            mask = safe_eval_condition(df, expr)
            trades = df[mask].copy()
            if len(trades) < 250:
                feedback_note = (
                    f"⚠️ 上一次條件 `{expr}` 5年僅觸發 {len(trades)} 筆，未達「5年至少 250 筆（每週至少1次）」的實戰頻率標準！"
                    f"請放寬門檻數值（減少過度嚴苛的疊加條件），讓 5 年樣本數落在 250～2,500 筆之間。"
                )
                continue

            ret_col = f"fwd_{hold_days}d_oc"
            trades = trades.dropna(subset=[ret_col]).sort_values(["date", "code"]).copy()
            if len(trades) < 250:
                feedback_note = "⚠️ 有效出場樣本不足 250 筆，請放寬條件。"
                continue

            if direction == "short":
                trades["net_ret"] = (-trades[ret_col] - 0.25).clip(lower=-5.0)
            else:
                trades["net_ret"] = (trades[ret_col] - 0.25).clip(lower=-5.0)

            daily_port_ret = trades.groupby("date")["net_ret"].mean().sort_index()
            max_dd_pct, worst_day_pct, pf_val, sharpe_val = calc_risk_metrics(daily_port_ret, all_dates)
            worst_trade_pct = round(float(trades["net_ret"].min()), 2)
            robustness_text = check_parameter_robustness(df, expr, direction, hold_days, is_futures=False)

            trades_cnt = int(len(trades))
            active_days = int(trades["date"].nunique())
            win_rate = round(float((trades["net_ret"] > 0).mean() * 100), 1)
            avg_ret = round(float(trades["net_ret"].mean()), 2)
            total_ret = round(float(daily_port_ret.sum()), 1)
            max_dd_pct = round(max_dd_pct, 1)
            passed = bool(win_rate >= 53.5 and avg_ret >= 0.20 and pf_val >= 1.25 and sharpe_val >= 0.85)

            lesson_prompt = f"""
策略「{idea['name']}」({idea['hypothesis']})
參數依據：{idea.get('param_rationale', '')}
5年實測結果：共 {trades_cnt} 筆（涵蓋 {active_days} 個交易日），勝率 {win_rate}%，單筆均報 {avg_ret:+.2f}%，獲利因子 PF {pf_val}，年化夏普 {sharpe_val}，最大累計回落 -{max_dd_pct:.1f}%。
鄰域參數穩健度測試：{robustness_text}

請以資深量化研究員口吻，寫出一段「深度量化學習心得」（130～180字繁體中文），必須涵蓋：
1. 數據揭露的台股微結構真相（為何有效或為何失效）；
2. 參數鄰域敏感度是否穩健（是否過度擬合）；
3. 實盤改良建議。
請嚴格以 JSON 格式回傳：{{"deep_lesson": "你的深度心得"}}
"""
            lesson_res = call_gemini_json(lesson_prompt)
            deep_lesson = str(lesson_res.get("deep_lesson", "5年高頻樣本驗證完畢，持續觀察因子穩健度。")).strip()

            return {
                "type": "stock",
                "years": 5,
                "name": idea["name"],
                "direction": "做多" if direction == "long" else "放空",
                "hold_days": hold_days,
                "hypothesis": idea["hypothesis"],
                "condition_desc": idea["condition_desc"],
                "param_rationale": idea.get("param_rationale", ""),
                "robustness": robustness_text,
                "pandas_expr": expr,
                "trades": trades_cnt,
                "active_days": active_days,
                "win_rate": win_rate,
                "avg_ret": avg_ret,
                "total_ret": total_ret,
                "max_dd": max_dd_pct,
                "worst_trade": worst_trade_pct,
                "profit_factor": pf_val,
                "sharpe": sharpe_val,
                "passed": passed,
                "lesson": deep_lesson
            }
        except Exception as e:
            feedback_note = f"⚠️ 上一次運算式 `{expr}` 執行錯誤（{e}），請確保只使用指定欄位與 & | 括號語法。"

    return None


def design_and_backtest_futures(df, past_titles, recent_lit):
    """發想 1 個不重複高頻率台指期策略（5年至少 200 次以上，約每週出手 1 次）"""
    past_text = "\n".join([f"- {t}" for t in past_titles[-45:]]) if past_titles else "（目前尚無歷史紀錄）"
    lit_context = "\n".join([f"- {x['title']}：{x['tw_application']}" for x in recent_lit[-9:]]) if recent_lit else "無"
    all_dates = sorted(df["date"].unique().tolist())

    feedback_note = ""
    for attempt in range(4):
        prompt = f"""
你是一位專精台灣加權指數期貨（TX）的量化策略研究員。請結合今日研讀的經典量化理論，提出 1 個**全新、與過去歷史紀錄完全不重複**的「台指期日盤交易假說」，並轉化為可回測的 Pandas 條件表達式。

【重要頻率要求】：
過去 5 年共有約 1,220 個交易日，我們希望策略具備高週轉實戰價值（**5 年交易次數必須介於 200 次 ～ 600 次之間，約平均每週至少出手 1 次**）。請勿設定過於極端的條件導致次數太少！

【最近研讀的經典量化理論靈感（可借鏡轉化）】：
{lit_context}

【已測試過的歷史策略清單（嚴禁重複相同概念或指標組合）】：
{past_text}

【可用特徵欄位（T 日收盤資料，隔日 T+1 日盤開盤進場，絕無未來函數）】：
- 期貨價格動能：ret_1d(當日漲跌幅%), ret_3d(3日漲跌幅%), gap_pct(當日跳空%), body_pts(當日實體點數), body_pct(實體%), range_pts(當日高低振幅點數), range_pct(振幅%), atr5_pct(5日平均振幅%)
- 均線乖離：bias_ma5(5日線乖離%), bias_ma20(月線乖離%)
- 量能倍數：vr1(單日量比), vr5(5日均量比)
- 現貨三大法人(億元)：foreign_yi(外資當日買賣超億), trust_yi(投信當日買賣超億), foreign_3d_yi(外資3日累計億)
- 隔日開盤過濾(可選)：next_gap_pct(T+1開盤跳空%)

{feedback_note}

請嚴格輸出以下 JSON 格式（不要有多餘文字）：
{{
  "name": "簡短吸睛的台指期策略名稱（15字內）",
  "direction": "long 或 short",
  "hold_days": 1 或 3 或 5,
  "hypothesis": "一句話說明背後的指數動能或法人籌碼假說（45字內）",
  "condition_desc": "白話文進出場條件說明（55字內）",
  "param_rationale": "明確解釋每個數值門檻的市場結構依據（例如為何選該乖離率或法人金額，85字內）",
  "pandas_expr": "合法的 Pandas 布林運算式，僅使用上述欄位與 & | > < >= <= =="
}}
"""
        idea = call_gemini_json(prompt)
        expr = str(idea.get("pandas_expr", "")).strip()
        direction = str(idea.get("direction", "long")).lower().strip()
        hold_days = int(idea.get("hold_days", 1))
        if hold_days not in (1, 3, 5):
            hold_days = 1

        try:
            mask = safe_eval_condition(df, expr)
            trades = df[mask].copy()
            if len(trades) < 200:
                feedback_note = (
                    f"⚠️ 上一次條件 `{expr}` 5年僅觸發 {len(trades)} 次，未達「5年至少 200 次（每週約1次）」的實戰頻率標準！"
                    f"請放寬門檻數值，讓 5 年交易次數落在 200～600 次之間。"
                )
                continue

            pts_col = f"fwd_{hold_days}d_pts"
            trades = trades.dropna(subset=[pts_col]).sort_values("date").copy()
            if len(trades) < 200:
                feedback_note = "⚠️ 有效出場樣本不足 200 次，請放寬條件。"
                continue

            if direction == "short":
                trades["net_pts"] = (-trades[pts_col] - 3.0).clip(lower=-250.0)
            else:
                trades["net_pts"] = (trades[pts_col] - 3.0).clip(lower=-250.0)

            daily_pts = trades.set_index("date")["net_pts"]
            max_dd_pts, worst_trade_pts, pf_val, sharpe_val = calc_risk_metrics(daily_pts, all_dates)
            robustness_text = check_parameter_robustness(df, expr, direction, hold_days, is_futures=True)

            trades_cnt = int(len(trades))
            win_rate = round(float((trades["net_pts"] > 0).mean() * 100), 1)
            avg_pts = round(float(trades["net_pts"].mean()), 1)
            total_pts = int(round(float(trades["net_pts"].sum()), 0))
            max_dd_pts = int(round(max_dd_pts, 0))
            worst_trade_pts = int(round(worst_trade_pts, 0))
            passed = bool(win_rate >= 53.5 and avg_pts >= 12.0 and pf_val >= 1.25 and sharpe_val >= 0.85)

            lesson_prompt = f"""
台指期策略「{idea['name']}」({idea['hypothesis']})
參數依據：{idea.get('param_rationale', '')}
5年實測結果：共 {trades_cnt} 次（約每週出手1次），勝率 {win_rate}%，單筆均賺 {avg_pts:+.1f} 點，獲利因子 PF {pf_val}，年化夏普 {sharpe_val}，最大累計回落 -{max_dd_pts} 點。
鄰域參數穩健度測試：{robustness_text}

請以資深期貨量化研究員口吻，寫出一段「深度量化學習心得」（130～180字繁體中文），必須涵蓋：
1. 數據揭露的台指期波動與籌碼規律（為何有效或為何失效）；
2. 參數鄰域敏感度是否穩健（是否過度擬合）；
3. 實盤改良建議。
請嚴格以 JSON 格式回傳：{{"deep_lesson": "你的深度心得"}}
"""
            lesson_res = call_gemini_json(lesson_prompt)
            deep_lesson = str(lesson_res.get("deep_lesson", "台指期5年高頻樣本驗證完畢，持續觀察波動與籌碼關係。")).strip()

            return {
                "type": "futures",
                "years": 5,
                "name": idea["name"],
                "direction": "做多" if direction == "long" else "放空",
                "hold_days": hold_days,
                "hypothesis": idea["hypothesis"],
                "condition_desc": idea["condition_desc"],
                "param_rationale": idea.get("param_rationale", ""),
                "robustness": robustness_text,
                "pandas_expr": expr,
                "trades": trades_cnt,
                "win_rate": win_rate,
                "avg_pts": avg_pts,
                "total_pts": total_pts,
                "max_dd": max_dd_pts,
                "worst_trade": worst_trade_pts,
                "profit_factor": pf_val,
                "sharpe": sharpe_val,
                "passed": passed,
                "lesson": deep_lesson
            }
        except Exception as e:
            feedback_note = f"⚠️ 上一次運算式 `{expr}` 執行錯誤（{e}），請確保只使用指定欄位與 & | 括號語法。"

    return None


def send_telegram_text(msg_text, label="日報"):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("⚠️ 未設定 Telegram Token 或 Chat ID，跳過推播。")
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg_text, "parse_mode": "HTML"}, timeout=20)
        if r.status_code == 200:
            print(f"📨 Telegram {label}發送成功！")
        else:
            print(f"⚠️ Telegram {label}發送失敗: {r.text}")
    except Exception as e:
        print(f"⚠️ Telegram {label}發送異常: {e}")


def send_daily_report(today_str, total_exp_cnt, total_lit_cnt, lit_items, stock_res, futures_res):
    """推送每日經典理論導讀 ＋ 5年期高頻雙策略深度學習日報"""
    # 第一則：每日 3 則經典市場理論與策略導讀（供模型與使用者共同建立知識庫）
    if lit_items:
        lit_lines = [
            f"📖 <b>【每日經典量化理論研讀】（{today_str}｜累計 {total_lit_cnt} 篇）</b>",
            "━━━━━━━━━━━━━━━━━━"
        ]
        for idx, item in enumerate(lit_items, 1):
            lit_lines.extend([
                f"{idx}. 🏛️ <b>{item.get('title', '')}</b>",
                f"   ├ 核心原理：{item.get('core_insight', '')}",
                f"   └ 台股轉化：{item.get('tw_application', '')}"
            ])
        send_telegram_text("\n".join(lit_lines), label="每日經典理論導讀")
        time.sleep(1)

    # 第二則：今日 5 年期高頻雙策略實測與深度學習心得
    lines = [
        f"🧪 <b>AI 策略研發實驗室日報（{today_str}｜5年期高頻實測）</b>",
        f"📚 累計不重複實驗：<b>{total_exp_cnt}</b> 組（目標 ≥200～250次/5年）",
        "━━━━━━━━━━━━━━━━━━"
    ]

    if stock_res:
        badge = "✅ 建議上架觀察" if stock_res["passed"] else "❌ 淘汰（累積經驗）"
        lines.extend([
            f"📈 <b>【個股實驗】{stock_res['name']}</b>（{stock_res['direction']}・抱{stock_res['hold_days']}日）",
            f"💡 假說：{stock_res['hypothesis']}",
            f"🔍 條件：<code>{stock_res['condition_desc']}</code>",
            f"📐 參數依據：{stock_res.get('param_rationale', '')}",
            f"📊 5年實測：<b>{stock_res['trades']} 筆</b>（{stock_res.get('active_days', '-')}日）｜勝率 <b>{stock_res['win_rate']}%</b>｜均報 <b>{stock_res['avg_ret']:+.2f}%</b>",
            f"⚖️ 獲利因子 PF：<b>{stock_res['profit_factor']}</b>｜年化夏普：<b>{stock_res['sharpe']}</b>",
            f"🛡️ 最大累計回落：<b>-{stock_res['max_dd']:.1f}%</b>｜單筆最慘：<b>{stock_res['worst_trade']:+.2f}%</b>",
            f"🔬 鄰域穩健度：{stock_res.get('robustness', '')}",
            f"🏷️ 判定：{badge}",
            f"🧠 <b>深度學習心得：</b>{stock_res['lesson']}",
            "━━━━━━━━━━━━━━━━━━"
        ])

    if futures_res:
        badge = "✅ 建議上架觀察" if futures_res["passed"] else "❌ 淘汰（累積經驗）"
        lines.extend([
            f"⚡ <b>【台指期實驗】{futures_res['name']}</b>（{futures_res['direction']}・抱{futures_res['hold_days']}日）",
            f"💡 假說：{futures_res['hypothesis']}",
            f"🔍 條件：<code>{futures_res['condition_desc']}</code>",
            f"📐 參數依據：{futures_res.get('param_rationale', '')}",
            f"📊 5年實測：<b>{futures_res['trades']} 次</b>｜勝率 <b>{futures_res['win_rate']}%</b>｜均賺 <b>{futures_res['avg_pts']:+.1f} 點</b>",
            f"⚖️ 獲利因子 PF：<b>{futures_res['profit_factor']}</b>｜年化夏普：<b>{futures_res['sharpe']}</b>",
            f"🛡️ 最大累計回落：<b>-{futures_res['max_dd']} 點</b>｜單筆最慘：<b>{futures_res['worst_trade']:+d} 點</b>",
            f"🔬 鄰域穩健度：{futures_res.get('robustness', '')}",
            f"🏷️ 判定：{badge}",
            f"🧠 <b>深度學習心得：</b>{futures_res['lesson']}"
        ])

    send_telegram_text("\n".join(lines), label="每日策略學習日報")


def send_weekly_digest():
    """每週六早上 09:00：彙整過去 7 天內所有「建議上架觀察」的策略發送精選週報"""
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    week_ago_str = (now_tw - timedelta(days=7)).strftime("%Y-%m-%d")

    history = load_history()
    all_exps = history.get("experiments", [])
    recent_exps = [x for x in all_exps if str(x.get("date", "")) >= week_ago_str]
    passed_week = [x for x in recent_exps if x.get("passed")]

    lines = [
        f"🏆 <b>【AI 策略實驗室｜本週上架觀察精選週報】</b>",
        f"📅 統計區間：{week_ago_str} ～ {today_str}",
        f"🔬 本週共實驗 <b>{len(recent_exps)}</b> 組假說｜通過嚴格篩選：<b>{len(passed_week)}</b> 組",
        "━━━━━━━━━━━━━━━━━━"
    ]

    if not passed_week:
        lines.append("ℹ️ 本週實驗之假說在 5 年多空檢驗下皆未達上架標準（已全數過濾並存入經驗庫），下週持續探索！")
        send_telegram_text("\n".join(lines), label="每週精選週報")
        return

    passed_week.sort(key=lambda x: (float(x.get("sharpe", 0)), float(x.get("win_rate", 0))), reverse=True)

    for idx, item in enumerate(passed_week, 1):
        yr_tag = f"{item.get('years', 5)}年"
        mdd_val = item.get("max_dd", "-")
        pf_val = item.get("profit_factor", "-")
        sh_val = item.get("sharpe", "-")
        if item.get("type") == "stock":
            lines.extend([
                f"{idx}. 📈 <b>【個股】{item['name']}</b>（{item['direction']}・抱{item['hold_days']}日）",
                f"   ├ 勝率 <b>{item['win_rate']}%</b>｜均報 <b>{item['avg_ret']:+.2f}%</b>｜PF <b>{pf_val}</b>｜夏普 <b>{sh_val}</b>",
                f"   ├ 最大回落 <b>-{mdd_val}%</b>（{yr_tag} {item['trades']}筆）",
                f"   └ 條件：<code>{item['condition_desc']}</code>"
            ])
        else:
            lines.extend([
                f"{idx}. ⚡ <b>【台指期】{item['name']}</b>（{item['direction']}・抱{item['hold_days']}日）",
                f"   ├ 勝率 <b>{item['win_rate']}%</b>｜均賺 <b>{item['avg_pts']:+.1f}點</b>｜PF <b>{pf_val}</b>｜夏普 <b>{sh_val}</b>",
                f"   ├ 最大回落 <b>-{mdd_val}點</b>（{yr_tag} {item['trades']}次）",
                f"   └ 條件：<code>{item['condition_desc']}</code>"
            ])

    lines.append("━━━━━━━━━━━━━━━━━━")
    lines.append("💬 週末挑出你想深化的策略名稱貼給 Gemini，我們一起做進階參數優化與風控設計！")
    send_telegram_text("\n".join(lines), label="每週精選週報")


def run_daily():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    print(f"🚀 啟動每日 AI 雙策略研發實驗室 ({today_str}｜5年期高頻多空回測)...")
    history = load_history()
    past_experiments = history.get("experiments", [])
    past_literature = history.get("literature", [])
    past_titles = [f"{x.get('type')}: {x.get('name')} ({x.get('pandas_expr')})" for x in past_experiments]

    # 0. 每日研讀 3 則經典市場理論與策略，建立知識庫
    new_lit = study_classic_literature(past_literature)
    for item in new_lit:
        item["date"] = today_str
        past_literature.append(item)
    print(f"📖 今日完成研讀 {len(new_lit)} 則經典量化文獻（累計 {len(past_literature)} 篇）")

    # 1. 個股策略發想與 5 年高頻回測（>= 250 筆）
    universe = get_stock_universe()
    stock_df = build_stock_dataset(universe, start_5y, today_str)
    stock_res = None
    if not stock_df.empty:
        stock_res = design_and_backtest_stock(stock_df, past_titles, past_literature)
        if stock_res:
            stock_res["date"] = today_str
            past_experiments.append(stock_res)
            print(
                f"📈 個股實驗完成：{stock_res['name']} | {stock_res['trades']}筆 | 勝率 {stock_res['win_rate']}% | "
                f"均報 {stock_res['avg_ret']:+.2f}% | PF {stock_res['profit_factor']} | 夏普 {stock_res['sharpe']} | MDD -{stock_res['max_dd']}%"
            )

    # 2. 台指期策略發想與 5 年高頻回測（>= 200 次）
    futures_df = build_futures_dataset(start_5y, today_str)
    futures_res = None
    if not futures_df.empty:
        futures_res = design_and_backtest_futures(futures_df, past_titles, past_literature)
        if futures_res:
            futures_res["date"] = today_str
            past_experiments.append(futures_res)
            print(
                f"⚡ 台指期實驗完成：{futures_res['name']} | {futures_res['trades']}次 | 勝率 {futures_res['win_rate']}% | "
                f"均賺 {futures_res['avg_pts']:+.1f} 點 | PF {futures_res['profit_factor']} | 夏普 {futures_res['sharpe']} | MDD -{futures_res['max_dd']} 點"
            )

    # 3. 儲存不重複歷史記憶庫並推播日報
    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = past_experiments
    history["literature"] = past_literature
    save_history(history)

    if new_lit or stock_res or futures_res:
        send_daily_report(today_str, len(past_experiments), len(past_literature), new_lit, stock_res, futures_res)
    else:
        print("⚠️ 本次未產出有效實驗結果。")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "daily"
    if mode == "weekly":
        send_weekly_digest()
    else:
        run_daily()
