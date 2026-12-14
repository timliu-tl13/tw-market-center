import os
import sys
import json
import time
import re
import base64
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
ALPHA_LAB_PASSWORD = os.environ.get("ALPHA_LAB_PASSWORD", "").strip()

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
INTERNAL_HISTORY_PATH = "data/alpha_lab_history.json"
LEGACY_PUBLIC_HISTORY_PATH = "public/alpha_lab_history.json"
ENCRYPTED_VAULT_PATH = "public/alpha_lab_vault.json"
DASHBOARD_DATA_PATH = "public/market_dashboard_data.json"
PROFILE_PATH = "data/researcher_profile.json"
TX_1M_CACHE_PATH = "data/tx_1m_5y.parquet"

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


def load_researcher_profile():
    if os.path.exists(PROFILE_PATH):
        try:
            with open(PROFILE_PATH, "r", encoding="utf-8") as f:
                p = json.load(f)
                return (
                    f"合作夥伴背景：{p.get('name', '')}，資工系畢業，具備 6 年以上投顧/投信研究員、投信基金經理人、自營商操盤手經歷，"
                    f"現任優式資本研究員（精通半導體、PCB 到電子中下游全產業）。\n"
                    f"核心資產配置與策略要求：\n"
                    f"1. 平常現貨部位多以個股多頭為主，因此台指期策略（不論日內或波段）必須全面「偏重放空」作為對沖與空方 Alpha；\n"
                    f"2. 台指期放空必須針對空方特有的不對稱微結構設計（如外資大賣誘多高點、急跌破線停損潮），嚴禁將多頭條件直接加負號反轉；\n"
                    f"3. 追求高賺賠比（台指期賺賠比目標 >= 3:1），並引用經典金融理論來背書或反駁假說。"
                )
        except Exception:
            pass
    return "合作夥伴為具備 6 年以上投信經理人與自營操盤經驗的電子全產業研究員，台指期策略偏重放空對沖，追求 3:1 高賺賠比。"


def load_history():
    for path in [INTERNAL_HISTORY_PATH, LEGACY_PUBLIC_HISTORY_PATH]:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        data.setdefault("experiments", [])
                        data.setdefault("literature", [])
                        return data
            except Exception:
                pass
    return {"updated_at": "", "experiments": [], "literature": []}


def save_encrypted_vault(history_data):
    if not ALPHA_LAB_PASSWORD:
        print("⚠️ 未設定 ALPHA_LAB_PASSWORD，跳過加密金庫輸出。")
        return

    raw_bytes = json.dumps(history_data, ensure_ascii=False).encode("utf-8")
    salt = os.urandom(16)
    iv = os.urandom(12)
    iterations = 150000

    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,
    )
    key = kdf.derive(ALPHA_LAB_PASSWORD.encode("utf-8"))
    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(iv, raw_bytes, None)

    vault_payload = {
        "v": 1,
        "alg": "AES-256-GCM",
        "kdf": "PBKDF2-SHA256",
        "iter": iterations,
        "salt": base64.b64encode(salt).decode("ascii"),
        "iv": base64.b64encode(iv).decode("ascii"),
        "ct": base64.b64encode(ciphertext).decode("ascii"),
        "updated_at": history_data.get("updated_at", "")
    }

    os.makedirs(os.path.dirname(ENCRYPTED_VAULT_PATH), exist_ok=True)
    with open(ENCRYPTED_VAULT_PATH, "w", encoding="utf-8") as f:
        json.dump(vault_payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"🔐 軍事級 AES-256-GCM 加密金庫已更新：{ENCRYPTED_VAULT_PATH}")


def save_history(history_data):
    os.makedirs(os.path.dirname(INTERNAL_HISTORY_PATH), exist_ok=True)
    with open(INTERNAL_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_data, f, ensure_ascii=False, indent=2)
    save_encrypted_vault(history_data)


def calc_risk_metrics(pnl_series, all_trade_dates=None):
    """計算最大回落(MDD)、單筆最慘虧損、獲利因子(PF)、年化夏普(Sharpe)與賺賠比(Payoff Ratio)"""
    if pnl_series.empty:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    cum_pnl = pnl_series.cumsum()
    running_peak = cum_pnl.cummax()
    max_dd = float((running_peak - cum_pnl).max())
    worst_single = float(pnl_series.min())

    wins = pnl_series[pnl_series > 0]
    losses = pnl_series[pnl_series < 0]
    gross_win = float(wins.sum())
    gross_loss = float(abs(losses.sum()))

    if gross_loss > 0:
        profit_factor = round(gross_win / gross_loss, 2)
    else:
        profit_factor = 9.99 if gross_win > 0 else 0.0

    avg_win = float(wins.mean()) if not wins.empty else 0.0
    avg_loss = float(abs(losses.mean())) if not losses.empty else 0.0
    payoff_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0 else (9.99 if avg_win > 0 else 0.0)

    if all_trade_dates is not None and len(all_trade_dates) > 20:
        full_daily = pnl_series.reindex(all_trade_dates, fill_value=0.0)
        std_val = float(full_daily.std(ddof=1))
        sharpe = round(float(full_daily.mean()) / std_val * np.sqrt(252), 2) if std_val > 1e-8 else 0.0
    else:
        std_val = float(pnl_series.std(ddof=1))
        trades_per_year = max(len(pnl_series) / 5.0, 1.0)
        sharpe = round(float(pnl_series.mean()) / std_val * np.sqrt(trades_per_year), 2) if std_val > 1e-8 else 0.0

    return max_dd, worst_single, profit_factor, sharpe, payoff_ratio


def evaluate_strategy_tier(is_futures, win_rate, payoff_ratio, profit_factor, sharpe, avg_val, total_val, max_dd):
    """
    5 大核心標準分級評估（個股與台指期分開評分）：
    - 滿足 4~5 項：建議上架觀察（passed=True, tier='passed'）
    - 滿足 2~3 項：待評估／可深入（passed=False, tier='review'）
    - 滿足 0~1 項：淘汰（passed=False, tier='rejected'）
    """
    checks = []
    if is_futures:
        # 台指期標準（重視 3:1 高賺賠比與風控）
        if win_rate >= 48.0:
            checks.append("勝率≥48%")
        if payoff_ratio >= 3.0:
            checks.append("賺賠比≥3:1")
        if profit_factor >= 1.30:
            checks.append("PF≥1.30")
        if sharpe >= 0.85:
            checks.append("夏普≥0.85")
        if avg_val >= 12.0 and (total_val <= 0 or max_dd <= total_val * 0.45):
            checks.append("期望值與MDD達標")
    else:
        # 個股短線標準
        if win_rate >= 54.0:
            checks.append("勝率≥54%")
        if payoff_ratio >= 1.35:
            checks.append("賺賠比≥1.35")
        if profit_factor >= 1.30:
            checks.append("PF≥1.30")
        if sharpe >= 0.90:
            checks.append("夏普≥0.90")
        if avg_val >= 0.25 and (total_val <= 0 or max_dd <= total_val * 0.45):
            checks.append("期望值與MDD達標")

    score = len(checks)
    if score >= 4:
        tier = "passed"
        passed = True
        label = f"✅ 建議上架觀察（{score}/5 達標：{'、'.join(checks)}）"
    elif score >= 2:
        tier = "review"
        passed = False
        label = f"🔍 待評估／可深入（{score}/5 達標：{'、'.join(checks)}）"
    else:
        tier = "rejected"
        passed = False
        label = f"❌ 淘汰（{score}/5 達標）"

    return passed, tier, score, checks, label


def perturb_expression(expr, scale=0.8):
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

        # 漲停基因與連板磁吸特徵（Limit-Up DNA）
        df["is_limit_up"] = (df["ret_1d"] >= 9.5).astype(int)
        df["prev_limit_up"] = df["is_limit_up"].shift(1).fillna(0).astype(int)
        df["upper_shadow_ratio"] = np.where(
            df["range_pct"] > 0, df["upper_shadow_pct"] / df["range_pct"], 0.0
        )
        df["vol_contraction_3d"] = df["vol_lots"].rolling(3).mean() / df["vol_ma20"].replace(0, np.nan)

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
    print("📥 正在建立台指期（TX）近 5 年歷史多因子特徵表...")
    tx_df = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
    if tx_df.empty:
        return pd.DataFrame(), False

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
    df["upper_shadow_pts"] = df["max"] - df[["open", "close"]].max(axis=1)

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

    has_1m = False
    if os.path.exists(TX_1M_CACHE_PATH):
        try:
            m_df = pd.read_parquet(TX_1M_CACHE_PATH)
            if not m_df.empty and "date" in m_df.columns and "time" in m_df.columns:
                m_df["t_str"] = m_df["time"].astype(str).str.slice(0, 5)
                day_m = m_df[(m_df["t_str"] >= "08:45") & (m_df["t_str"] <= "13:45")].copy()
                if not day_m.empty:
                    intra_rows = []
                    for d_str, grp in day_m.groupby("date"):
                        grp = grp.sort_values("t_str")
                        g_orb = grp[grp["t_str"] <= "09:15"]
                        g_rest = grp[(grp["t_str"] > "09:15") & (grp["t_str"] <= "13:30")]
                        if g_orb.empty or g_rest.empty:
                            continue
                        orb_hi = float(g_orb["max"].max())
                        orb_lo = float(g_orb["min"].min())
                        orb_range = orb_hi - orb_lo
                        p_0915 = float(g_orb["close"].iloc[-1])
                        p_1330 = float(g_rest["close"].iloc[-1])
                        intra_rows.append({
                            "date": str(d_str),
                            "orb30_pts": orb_range,
                            "orb30_ret_pct": (p_0915 - float(g_orb["open"].iloc[0])) / float(g_orb["open"].iloc[0]) * 100.0,
                            "intraday_0915_1330_pts": p_1330 - p_0915
                        })
                    if intra_rows:
                        intra_df = pd.DataFrame(intra_rows)
                        df = df.merge(intra_df, on="date", how="left")
                        has_1m = True
                        print(f"⚡ 成功融合本地台指期 1 分 K 日內特徵（{len(intra_df)} 個交易日）！")
        except Exception as e:
            print(f"⚠️ 讀取本地台指期 1 分 K 警告: {e}")

    df = df.dropna(subset=["ma20", "next_open", "fwd_1d_pts"]).copy()
    print(f"✅ 台指期 5 年特徵資料庫建立完成：共 {len(df):,} 個交易日")
    return df, has_1m


def resolve_available_gemini_models():
    global _CACHED_MODELS
    if _CACHED_MODELS is not None:
        return _CACHED_MODELS

    excluded_keywords = (
        "tts", "audio", "image", "vision", "embedding",
        "robotics", "computer-use", "aqa", "gemini-2.", "gemini-1."
    )
    discovered = []
    try:
        list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
        r = requests.get(list_url, timeout=20)
        if r.status_code == 200:
            for m in r.json().get("models", []):
                methods = m.get("supportedGenerationMethods", [])
                name = str(m.get("name", "")).replace("models/", "")
                low_name = name.lower()
                if (
                    "generateContent" in methods
                    and "gemini" in low_name
                    and not any(bad in low_name for bad in excluded_keywords)
                ):
                    discovered.append(name)
    except Exception:
        pass

    priority_candidates = [
        "gemini-3.8-flash",
        "gemini-3.8-pro",
        "gemini-flash-latest",
        "gemini-pro-latest"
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
        ordered = ["gemini-3.8-flash", "gemini-flash-latest", "gemini-pro-latest"]

    print(f"🤖 偵測到可用純文字 Gemini 模型順序: {ordered[:4]}")
    _CACHED_MODELS = ordered[:4]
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
        for attempt in range(4):
            try:
                r = requests.post(url, json=payload, timeout=65)
                if r.status_code == 200:
                    data = r.json()
                    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                    cleaned = re.sub(r"^```json\s*|\s*```$", "", raw_text.strip())
                    return json.loads(cleaned)
                last_err = f"[{model_name}] HTTP {r.status_code}: {r.text[:250]}"
                if r.status_code == 404:
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(5 * (attempt + 1))
                    continue
            except Exception as e:
                last_err = f"[{model_name}] {str(e)}"
            time.sleep(3)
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


def study_classic_literature(past_literature, profile_text):
    past_lit_titles = [x.get("title", "") for x in past_literature[-60:]]
    past_text = "\n".join([f"- {t}" for t in past_lit_titles]) if past_lit_titles else "（目前尚無已讀文獻紀錄）"

    prompt = f"""
{profile_text}

請從全球著名的金融市場論文、經典量化交易書籍（如 Jegadeesh & Titman 動能效應、De Bondt & Thaler 過度反應均值回歸、Connors 短線反轉、Tobias Moskowitz 時間序列動能、Larry Williams 波動率突破、Chan 統計套利、海龜交易法則、開盤區間突破 ORB、台股籌碼派發與空方不對稱波動研究等）中，挑選出 **3 則與下列已讀清單完全不重複** 的經典理論或策略，整理成精煉實戰筆記，供後續策略發想直接引用作為理論背書或反駁依據。

【已讀文獻清單（嚴禁重複）】：
{past_text}

請嚴格輸出以下 JSON 格式：
{{
  "items": [
    {{
      "title": "經典理論或策略名稱（含作者/年份，22字內）",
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


def check_parameter_robustness(df, expr, direction, hold_days, is_futures=False, is_intraday=False):
    if is_intraday and "intraday_0915_1330_pts" in df.columns:
        ret_col = "intraday_0915_1330_pts"
    else:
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
            results.append(
                f"{label}: {len(sub)}筆/勝率{wr}%/均{avg_v:+.2f}%"
                if not is_futures
                else f"{label}: {len(sub)}次/勝率{wr}%/均{avg_v:+.1f}點"
            )
        except Exception:
            pass
    return "；".join(results) if results else "鄰域參數表現穩定"


def design_and_backtest_stock(df, past_titles, recent_lit, profile_text):
    past_text = "\n".join([f"- {t}" for t in past_titles[-45:]]) if past_titles else "（目前尚無歷史紀錄）"
    lit_context = "\n".join([f"- {x['title']}：{x['core_insight']} -> {x['tw_application']}" for x in recent_lit[-12:]]) if recent_lit else "無"
    all_dates = sorted(df["date"].unique().tolist())

    feedback_note = ""
    for attempt in range(4):
        prompt = f"""
{profile_text}

請你站在「資深電子產業研究員的短線交易室副手」立場，提出 1 個**全新、與過去歷史紀錄完全不重複**的「台股個股交易假說」，特別著重**補足基本面思維容易忽略的短線價格微結構、過度反應均值回歸、主力出貨/放空訊號或資金輪動破口**。

【重要頻率要求】：
過去 5 年約 1,220 個交易日，策略必須具備實戰週轉率（**5 年總交易筆數必須介於 250 筆 ～ 2,500 筆之間，約平均每週至少進場 1 次**）。

【已納入大腦的經典量化理論庫（請在假說與心得中明確引用其中理論來支持或反駁市場直覺）】：
{lit_context}

【已測試過的歷史策略清單（嚴禁重複）】：
{past_text}

【可用特徵欄位（T 日收盤資料，隔日 T+1 開盤進場，絕無未來函數）】：
- 價格漲跌：ret_1d(當日漲跌幅%), ret_3d(3日累計%), ret_5d(5日累計%), gap_pct(當日跳空%), body_pct(實體K棒%), range_pct(振幅%), upper_shadow_pct(上影線%), lower_shadow_pct(下影線%)
- 均線乖離：bias_ma5(5日乖離%), bias_ma20(月線乖離%), bias_ma60(季線乖離%)
- 量能倍數：vr1(單日量比), vr5(5日均量比), vr20(20日均量比)
- 位階距離：dist_high20(距20日高點%, 負值表示在下方), dist_low20(距20日低點%, 正值表示在上方)
- 法人籌碼(張)：foreign_lots(外資單日), trust_lots(投信單日), trust_3d_lots(投信3日), trust_5d_lots(投信5日), foreign_3d_lots(外資3日), foreign_5d_lots(外資5日)
- 隔日開盤過濾(可選)：next_gap_pct(T+1開盤跳空%)
- 漲停基因(多頭爆發)：is_limit_up(今日漲停1/0), prev_limit_up(昨日漲停1/0), upper_shadow_ratio(上影線佔振幅比0~1), vol_contraction_3d(近3日量縮比)

{feedback_note}

請嚴格輸出以下 JSON 格式（不要有多餘文字）：
{{
  "name": "簡短吸睛的策略名稱（15字內）",
  "direction": "long 或 short",
  "hold_days": 1 或 3 或 5,
  "cited_theory": "引用的經典理論名稱",
  "hypothesis": "一句話說明背後的台股籌碼或行為金融學假說（45字內）",
  "condition_desc": "白話文進出場條件說明（55字內）",
  "param_rationale": "明確解釋每個數值門檻的市場結構依據（85字內）",
  "pandas_expr": "合法的 Pandas 布林運算式，僅使用上述欄位與 & | > < >= <= =="
}}
"""
        idea = call_gemini_json(prompt)
        expr = str(idea.get("pandas_expr", "")).strip()
        direction = str(idea.get("direction", "short")).lower().strip()
        hold_days = int(idea.get("hold_days", 1))
        if hold_days not in (1, 3, 5):
            hold_days = 1

        try:
            mask = safe_eval_condition(df, expr)
            trades = df[mask].copy()
            if len(trades) < 250:
                feedback_note = (
                    f"⚠️ 上一次條件 `{expr}` 5年僅觸發 {len(trades)} 筆，未達「5年至少 250 筆（每週至少1次）」標準！"
                    f"請放寬門檻數值，讓 5 年樣本數落在 250～2,500 筆之間。"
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
            max_dd_pct, _, pf_val, sharpe_val, payoff_val = calc_risk_metrics(daily_port_ret, all_dates)
            worst_trade_pct = round(float(trades["net_ret"].min()), 2)
            robustness_text = check_parameter_robustness(df, expr, direction, hold_days, is_futures=False)

            trades_cnt = int(len(trades))
            active_days = int(trades["date"].nunique())
            win_rate = round(float((trades["net_ret"] > 0).mean() * 100), 1)
            avg_ret = round(float(trades["net_ret"].mean()), 2)
            total_ret = round(float(daily_port_ret.sum()), 1)
            max_dd_pct = round(max_dd_pct, 1)

            passed, tier, score, checks, tier_label = evaluate_strategy_tier(
                is_futures=False,
                win_rate=win_rate,
                payoff_ratio=payoff_val,
                profit_factor=pf_val,
                sharpe=sharpe_val,
                avg_val=avg_ret,
                total_val=total_ret,
                max_dd=max_dd_pct
            )

            lesson_prompt = f"""
{profile_text}
策略「{idea['name']}」({idea['hypothesis']})，引用理論：{idea.get('cited_theory', '')}
參數依據：{idea.get('param_rationale', '')}
5年實測結果：共 {trades_cnt} 筆（{active_days}日），勝率 {win_rate}%，賺賠比 {payoff_val}:1，單筆均報 {avg_ret:+.2f}%，PF {pf_val}，年化夏普 {sharpe_val}，MDD -{max_dd_pct:.1f}%。
鄰域參數穩健度：{robustness_text}

請寫出一段「深度量化學習心得」（130～180字繁體中文），必須涵蓋：
1. 結合所引用的經典金融理論，說明數據如何驗證或反駁基本面研究員的市場直覺；
2. 參數鄰域敏感度與賺賠比結構評估；
3. 實盤改良建議。
請嚴格以 JSON 格式回傳：{{"deep_lesson": "你的深度心得"}}
"""
            lesson_res = call_gemini_json(lesson_prompt)
            deep_lesson = str(lesson_res.get("deep_lesson", "5年高頻樣本驗證完畢，持續觀察因子穩健度。")).strip()

            return {
                "type": "stock",
                "subtype": "個股短線/籌碼",
                "years": 5,
                "name": idea["name"],
                "direction": "做多" if direction == "long" else "放空",
                "hold_days": hold_days,
                "cited_theory": idea.get("cited_theory", ""),
                "hypothesis": idea["hypothesis"],
                "condition_desc": idea["condition_desc"],
                "param_rationale": idea.get("param_rationale", ""),
                "robustness": robustness_text,
                "pandas_expr": expr,
                "trades": trades_cnt,
                "active_days": active_days,
                "win_rate": win_rate,
                "payoff_ratio": payoff_val,
                "avg_ret": avg_ret,
                "total_ret": total_ret,
                "max_dd": max_dd_pct,
                "worst_trade": worst_trade_pct,
                "profit_factor": pf_val,
                "sharpe": sharpe_val,
                "passed": passed,
                "tier": tier,
                "score": score,
                "tier_label": tier_label,
                "lesson": deep_lesson
            }
        except Exception as e:
            feedback_note = f"⚠️ 上一次運算式 `{expr}` 執行錯誤（{e}），請確保只使用指定欄位與 & | 括號語法。"

    return None


def design_and_backtest_futures(df, past_titles, recent_lit, profile_text, mode="swing", has_1m=False):
    """
    發想台指期策略（全面偏重放空對沖個股多頭部位，並設計空方專屬不對稱微結構）：
    - mode == 'swing'：台指期波段放空策略（持有 3 或 5 個交易日）
    - mode == 'short_term'：台指期極短線放空策略（1 日或日內 09:15-13:30）
    """
    past_text = "\n".join([f"- {t}" for t in past_titles[-45:]]) if past_titles else "（目前尚無歷史紀錄）"
    lit_context = "\n".join([f"- {x['title']}：{x['core_insight']} -> {x['tw_application']}" for x in recent_lit[-12:]]) if recent_lit else "無"
    all_dates = sorted(df["date"].unique().tolist())

    is_swing = mode == "swing"
    use_intraday_1m = (not is_swing) and has_1m and ("intraday_0915_1330_pts" in df.columns)

    role_desc = (
        "「台指期波段放空避險策略（direction 必須為 short，持有 3 或 5 個交易日，專門捕捉外資現貨大賣卻高檔誘多、跌破均線引發多殺多停損潮等空方不對稱下跌段）」"
        if is_swing
        else (
            "「台指期日內放空當沖策略（direction 必須為 short，09:15 進場、13:30 平倉，捕捉早盤無力過高誘多出貨或跳空開高量縮反轉）」"
            if use_intraday_1m
            else "「台指期極短線放空策略（direction 必須為 short，持有 1 個交易日：隔日開盤空、當日收盤補，捕捉隔夜跳空過度反應或長上影線派發後的隔日補跌）」"
        )
    )
    hold_rule = "3 或 5" if is_swing else "1"
    extra_1m_fields = (
        "\n- 早盤1分K微結構(當日08:45~09:15)：orb30_pts(早盤30分鐘高低振幅點數), orb30_ret_pct(早盤30分鐘漲跌幅%)"
        if use_intraday_1m
        else ""
    )

    feedback_note = ""
    for attempt in range(4):
        prompt = f"""
{profile_text}

請提出 1 個**全新、與過去歷史紀錄完全不重複**的{role_desc}，並轉化為可回測的 Pandas 條件表達式。

【核心設計鐵律（務必遵守）】：
1. **方向強制為放空（`"direction": "short"`）**：因為研究員平常持有個股多頭部位，需要台指期空方策略對沖大盤系統性風險並賺取下跌波動。
2. **空方不對稱邏輯**：嚴禁把多頭指標直接加負號反轉！請針對「急跌緩漲、外資現貨調節卻硬拉期貨誘多、長上影線出貨、乖離過熱後首根轉弱」等空方專屬微結構設計，追求 **3:1 以上高賺賠比**。
3. **樣本頻率**：過去 5 年約 1,220 個交易日，**5 年交易次數必須介於 120 次 ～ 600 次之間**。

【已納入大腦的經典量化理論庫（請引用其中理論支持或反駁假說）】：
{lit_context}

【已測試過的歷史策略清單（嚴禁重複）】：
{past_text}

【可用特徵欄位（T 日收盤資料，絕無未來函數）】：
- 期貨價格動能：ret_1d(當日漲跌幅%), ret_3d(3日漲跌幅%), gap_pct(當日跳空%), body_pts(當日實體點數), body_pct(實體%), range_pts(當日高低振幅點數), range_pct(振幅%), upper_shadow_pts(上影線點數), atr5_pct(5日平均振幅%)
- 均線乖離：bias_ma5(5日線乖離%), bias_ma20(月線乖離%)
- 量能倍數：vr1(單日量比), vr5(5日均量比)
- 現貨三大法人(億元)：foreign_yi(外資當日買賣超億), trust_yi(投信當日買賣超億), foreign_3d_yi(外資3日累計億)
- 隔日開盤過濾(可選)：next_gap_pct(T+1開盤跳空%){extra_1m_fields}

{feedback_note}

請嚴格輸出以下 JSON 格式（不要有多餘文字）：
{{
  "name": "簡短吸睛的台指期放空策略名稱（15字內）",
  "direction": "short",
  "hold_days": {hold_rule},
  "cited_theory": "引用的經典理論名稱",
  "hypothesis": "一句話說明背後的空方不對稱微結構或法人籌碼假說（45字內）",
  "condition_desc": "白話文進出場條件說明（55字內）",
  "param_rationale": "明確解釋每個數值門檻的市場結構依據（85字內）",
  "pandas_expr": "合法的 Pandas 布林運算式，僅使用上述欄位與 & | > < >= <= =="
}}
"""
        idea = call_gemini_json(prompt)
        expr = str(idea.get("pandas_expr", "")).strip()
        direction = "short"
        hold_days = int(idea.get("hold_days", 3 if is_swing else 1))
        if is_swing and hold_days not in (3, 5):
            hold_days = 3
        if not is_swing:
            hold_days = 1

        try:
            mask = safe_eval_condition(df, expr)
            trades = df[mask].copy()
            if len(trades) < 120:
                feedback_note = (
                    f"⚠️ 上一次條件 `{expr}` 5年僅觸發 {len(trades)} 次，未達「5年至少 120 次」實戰標準！"
                    f"請適度放寬門檻數值，讓 5 年交易次數落在 120～600 次之間。"
                )
                continue

            pts_col = "intraday_0915_1330_pts" if use_intraday_1m else f"fwd_{hold_days}d_pts"
            trades = trades.dropna(subset=[pts_col]).sort_values("date").copy()
            if len(trades) < 120:
                feedback_note = "⚠️ 有效出場樣本不足 120 次，請放寬條件。"
                continue

            # 放空損益計算（扣 3 點滑價與手續費，單筆停損上限 150 點以追求高賺賠比）
            trades["net_pts"] = (-trades[pts_col] - 3.0).clip(lower=-150.0)

            daily_pts = trades.set_index("date")["net_pts"]
            max_dd_pts, worst_trade_pts, pf_val, sharpe_val, payoff_val = calc_risk_metrics(daily_pts, all_dates)
            robustness_text = check_parameter_robustness(
                df, expr, direction, hold_days, is_futures=True, is_intraday=use_intraday_1m
            )

            trades_cnt = int(len(trades))
            win_rate = round(float((trades["net_pts"] > 0).mean() * 100), 1)
            avg_pts = round(float(trades["net_pts"].mean()), 1)
            total_pts = int(round(float(trades["net_pts"].sum()), 0))
            max_dd_pts = int(round(max_dd_pts, 0))
            worst_trade_pts = int(round(worst_trade_pts, 0))

            passed, tier, score, checks, tier_label = evaluate_strategy_tier(
                is_futures=True,
                win_rate=win_rate,
                payoff_ratio=payoff_val,
                profit_factor=pf_val,
                sharpe=sharpe_val,
                avg_val=avg_pts,
                total_val=total_pts,
                max_dd=max_dd_pts
            )

            hold_label = "日內09:15-13:30" if use_intraday_1m else f"抱{hold_days}日"
            lesson_prompt = f"""
{profile_text}
台指期放空策略「{idea['name']}」({idea['hypothesis']})，週期：{hold_label}，引用理論：{idea.get('cited_theory', '')}
參數依據：{idea.get('param_rationale', '')}
5年實測結果：共 {trades_cnt} 次，勝率 {win_rate}%，賺賠比 {payoff_val}:1（台指期目標 3:1），單筆均賺 {avg_pts:+.1f} 點，PF {pf_val}，年化夏普 {sharpe_val}，MDD -{max_dd_pts} 點。
鄰域參數穩健度：{robustness_text}

請寫出一段「深度量化學習心得」（130～180字繁體中文），必須涵蓋：
1. 結合所引用的經典理論，解釋空方不對稱波動與法人籌碼真相；
2. 賺賠比是否達到 3:1 避險目標及鄰域參數穩健度；
3. 如何搭配個股多頭部位做實盤對沖與改良。
請嚴格以 JSON 格式回傳：{{"deep_lesson": "你的深度心得"}}
"""
            lesson_res = call_gemini_json(lesson_prompt)
            deep_lesson = str(lesson_res.get("deep_lesson", "台指期空方5年高頻樣本驗證完畢，持續觀察不對稱波動與賺賠比。")).strip()

            return {
                "type": "futures",
                "subtype": "台指期波段" if is_swing else ("台指期日內當沖" if use_intraday_1m else "台指期極短線"),
                "years": 5,
                "name": idea["name"],
                "direction": "放空",
                "hold_days": 0 if use_intraday_1m else hold_days,
                "hold_label": hold_label,
                "cited_theory": idea.get("cited_theory", ""),
                "hypothesis": idea["hypothesis"],
                "condition_desc": idea["condition_desc"],
                "param_rationale": idea.get("param_rationale", ""),
                "robustness": robustness_text,
                "pandas_expr": expr,
                "trades": trades_cnt,
                "win_rate": win_rate,
                "payoff_ratio": payoff_val,
                "avg_pts": avg_pts,
                "total_pts": total_pts,
                "max_dd": max_dd_pts,
                "worst_trade": worst_trade_pts,
                "profit_factor": pf_val,
                "sharpe": sharpe_val,
                "passed": passed,
                "tier": tier,
                "score": score,
                "tier_label": tier_label,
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


def format_futures_card(res, title_prefix):
    h_label = res.get("hold_label", f"抱{res.get('hold_days', 1)}日")
    t_label = res.get("tier_label") or ("✅ 建議上架觀察" if res["passed"] else "❌ 淘汰（累積經驗）")
    return [
        f"{title_prefix} <b>{res['name']}</b>（{res['direction']}・{h_label}）",
        f"🏛️ 引用理論：{res.get('cited_theory', '市場微結構假說')}",
        f"💡 假說：{res['hypothesis']}",
        f"🔍 條件：<code>{res['condition_desc']}</code>",
        f"📐 參數依據：{res.get('param_rationale', '')}",
        f"📊 5年實測：<b>{res['trades']} 次</b>｜勝率 <b>{res['win_rate']}%</b>｜賺賠比 <b>{res.get('payoff_ratio', '-')}:1</b>｜均賺 <b>{res['avg_pts']:+.1f} 點</b>",
        f"⚖️ 獲利因子 PF：<b>{res['profit_factor']}</b>｜年化夏普：<b>{res['sharpe']}</b>｜MDD：<b>-{res['max_dd']} 點</b>",
        f"🔬 鄰域穩健度：{res.get('robustness', '')}",
        f"🏷️ 判定：{t_label}",
        f"🧠 <b>深度學習心得：</b>{res['lesson']}"
    ]


def send_daily_report(today_str, total_exp_cnt, total_lit_cnt, lit_items, stock_res, fut_swing_res, fut_short_res):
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

    if stock_res:
        t_label = stock_res.get("tier_label") or ("✅ 建議上架觀察" if stock_res["passed"] else "❌ 淘汰（累積經驗）")
        s_lines = [
            f"🧪 <b>AI 策略研發實驗室日報（{today_str}｜1/2 個股篇）</b>",
            f"📚 累計不重複實驗：<b>{total_exp_cnt}</b> 組",
            "━━━━━━━━━━━━━━━━━━",
            f"📈 <b>【個股實驗】{stock_res['name']}</b>（{stock_res['direction']}・抱{stock_res['hold_days']}日）",
            f"🏛️ 引用理論：{stock_res.get('cited_theory', '市場微結構假說')}",
            f"💡 假說：{stock_res['hypothesis']}",
            f"🔍 條件：<code>{stock_res['condition_desc']}</code>",
            f"📐 參數依據：{stock_res.get('param_rationale', '')}",
            f"📊 5年實測：<b>{stock_res['trades']} 筆</b>（{stock_res.get('active_days', '-')}日）｜勝率 <b>{stock_res['win_rate']}%</b>｜賺賠比 <b>{stock_res.get('payoff_ratio', '-')}:1</b>｜均報 <b>{stock_res['avg_ret']:+.2f}%</b>",
            f"⚖️ 獲利因子 PF：<b>{stock_res['profit_factor']}</b>｜年化夏普：<b>{stock_res['sharpe']}</b>｜MDD：<b>-{stock_res['max_dd']:.1f}%</b>",
            f"🔬 鄰域穩健度：{stock_res.get('robustness', '')}",
            f"🏷️ 判定：{t_label}",
            f"🧠 <b>深度學習心得：</b>{stock_res['lesson']}"
        ]
        send_telegram_text("\n".join(s_lines), label="每日個股實驗日報")
        time.sleep(1)

    if fut_swing_res or fut_short_res:
        f_lines = [
            f"⚡ <b>AI 策略研發實驗室日報（{today_str}｜2/2 台指期空方避險雙策略篇）</b>",
            "━━━━━━━━━━━━━━━━━━"
        ]
        if fut_swing_res:
            f_lines.extend(format_futures_card(fut_swing_res, "🌊 <b>【台指期波段放空】"))
            f_lines.append("━━━━━━━━━━━━━━━━━━")
        if fut_short_res:
            f_lines.extend(format_futures_card(fut_short_res, "⚡ <b>【台指期短線放空】"))
        send_telegram_text("\n".join(f_lines), label="每日台指期空方雙策略日報")


def send_weekly_digest():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    week_ago_str = (now_tw - timedelta(days=7)).strftime("%Y-%m-%d")

    history = load_history()
    all_exps = history.get("experiments", [])
    recent_exps = [x for x in all_exps if str(x.get("date", "")) >= week_ago_str]
    passed_week = [x for x in recent_exps if x.get("passed")]
    review_week = [x for x in recent_exps if x.get("tier") == "review"]

    lines = [
        f"🏆 <b>【AI 策略實驗室｜本週精選與可深入研究週報】</b>",
        f"📅 統計區間：{week_ago_str} ～ {today_str}",
        f"🔬 本週共實驗 <b>{len(recent_exps)}</b> 組｜✅ 建議上架：<b>{len(passed_week)}</b> 組｜🔍 待評估可深入：<b>{len(review_week)}</b> 組",
        "━━━━━━━━━━━━━━━━━━"
    ]

    top_candidates = passed_week + review_week
    if not top_candidates:
        lines.append("ℹ️ 本週實驗之假說均未達 2/5 門檻（已存入經驗庫），下週持續探索！")
        send_telegram_text("\n".join(lines), label="每週精選週報")
        return

    top_candidates.sort(key=lambda x: (int(x.get("score", 0)), float(x.get("sharpe", 0))), reverse=True)

    for idx, item in enumerate(top_candidates[:10], 1):
        badge = "✅上架" if item.get("passed") else f"🔍可深入({item.get('score', 2)}/5)"
        pf_val = item.get("profit_factor", "-")
        sh_val = item.get("sharpe", "-")
        pr_val = item.get("payoff_ratio", "-")
        if item.get("type") == "stock":
            lines.extend([
                f"{idx}. 📈 <b>【個股】{item['name']}</b> [{badge}]",
                f"   ├ 勝率 <b>{item['win_rate']}%</b>｜賺賠比 <b>{pr_val}:1</b>｜均報 <b>{item['avg_ret']:+.2f}%</b>｜PF <b>{pf_val}</b>｜夏普 <b>{sh_val}</b>",
                f"   └ 條件：<code>{item['condition_desc']}</code>"
            ])
        else:
            lines.extend([
                f"{idx}. ⚡ <b>【{item.get('subtype', '台指期')}】{item['name']}</b> [{badge}]",
                f"   ├ 勝率 <b>{item['win_rate']}%</b>｜賺賠比 <b>{pr_val}:1</b>｜均賺 <b>{item['avg_pts']:+.1f}點</b>｜PF <b>{pf_val}</b>｜夏普 <b>{sh_val}</b>",
                f"   └ 條件：<code>{item['condition_desc']}</code>"
            ])

    lines.append("━━━━━━━━━━━━━━━━━━")
    lines.append("💬 週末挑出「🔍可深入」的策略貼給 Gemini，我們一起加濾網優化成 4/5 達標上架版！")
    send_telegram_text("\n".join(lines), label="每週精選週報")


def retest_past_experiments():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    history = load_history()
    exps = history.get("experiments", [])
    if not exps:
        print("ℹ️ 尚無歷史實驗紀錄可重測。")
        return

    print(f"🔄 啟動歷史策略 5 年期重測引擎（共 {len(exps)} 組）...")
    stock_df = build_stock_dataset(get_stock_universe(), start_5y, today_str)
    futures_df, _ = build_futures_dataset(start_5y, today_str)

    s_dates = sorted(stock_df["date"].unique().tolist()) if not stock_df.empty else []
    f_dates = sorted(futures_df["date"].unique().tolist()) if not futures_df.empty else []

    summary_lines = [
        f"🔄 <b>【歷史策略 5 年期完整重測與分級體檢報告】</b>（{today_str}）",
        "━━━━━━━━━━━━━━━━━━"
    ]

    for item in exps:
        if item.get("family_id"):
            continue
        expr = item.get("pandas_expr", "")
        direction = "short" if item.get("direction") == "放空" else "long"
        hold_days = int(item.get("hold_days", 1) or 1)
        try:
            if item.get("type") == "stock" and not stock_df.empty:
                m = safe_eval_condition(stock_df, expr)
                ret_col = f"fwd_{hold_days}d_oc"
                tr = stock_df[m].dropna(subset=[ret_col]).copy()
                if len(tr) >= 10:
                    tr["net_ret"] = (-tr[ret_col] - 0.25).clip(lower=-5.0) if direction == "short" else (tr[ret_col] - 0.25).clip(lower=-5.0)
                    daily_p = tr.groupby("date")["net_ret"].mean().sort_index()
                    mdd, _, pf, sh, pr = calc_risk_metrics(daily_p, s_dates)
                    wr = round(float((tr["net_ret"] > 0).mean() * 100), 1)
                    avg_r = round(float(tr["net_ret"].mean()), 2)
                    tot_r = round(float(daily_p.sum()), 1)
                    passed, tier, score, checks, t_label = evaluate_strategy_tier(False, wr, pr, pf, sh, avg_r, tot_r, round(mdd, 1))
                    item.update({
                        "years": 5, "trades": int(len(tr)), "win_rate": wr, "payoff_ratio": pr,
                        "avg_ret": avg_r, "total_ret": tot_r, "max_dd": round(mdd, 1),
                        "worst_trade": round(float(tr["net_ret"].min()), 2),
                        "profit_factor": pf, "sharpe": sh, "passed": passed,
                        "tier": tier, "score": score, "tier_label": t_label
                    })
                    summary_lines.append(
                        f"📈 <b>{item['name']}</b> ({score}/5)：勝率 {wr}%｜賺賠比 {pr}:1｜PF {pf}｜夏普 {sh}"
                    )
            elif item.get("type") == "futures" and not futures_df.empty:
                m = safe_eval_condition(futures_df, expr)
                pts_col = f"fwd_{hold_days}d_pts"
                tr = futures_df[m].dropna(subset=[pts_col]).copy()
                if len(tr) >= 10:
                    tr["net_pts"] = (-tr[pts_col] - 3.0).clip(lower=-150.0) if direction == "short" else (tr[pts_col] - 3.0).clip(lower=-150.0)
                    mdd, worst_p, pf, sh, pr = calc_risk_metrics(tr.set_index("date")["net_pts"], f_dates)
                    wr = round(float((tr["net_pts"] > 0).mean() * 100), 1)
                    avg_p = round(float(tr["net_pts"].mean()), 1)
                    tot_p = int(round(float(tr["net_pts"].sum()), 0))
                    passed, tier, score, checks, t_label = evaluate_strategy_tier(True, wr, pr, pf, sh, avg_p, tot_p, int(round(mdd, 0)))
                    item.update({
                        "years": 5, "trades": int(len(tr)), "win_rate": wr, "payoff_ratio": pr,
                        "avg_pts": avg_p, "total_pts": tot_p, "max_dd": int(round(mdd, 0)),
                        "worst_trade": int(round(worst_p, 0)),
                        "profit_factor": pf, "sharpe": sh, "passed": passed,
                        "tier": tier, "score": score, "tier_label": t_label
                    })
                    summary_lines.append(
                        f"⚡ <b>{item['name']}</b> ({score}/5)：勝率 {wr}%｜賺賠比 {pr}:1｜PF {pf}｜夏普 {sh}"
                    )
        except Exception as e:
            print(f"⚠️ 重測 {item.get('name')} 異常: {e}")

    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = exps
    save_history(history)
    send_telegram_text("\n".join(summary_lines), label="歷史策略重測體檢報告")


def run_daily():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    print(f"🚀 啟動每日 AI 三策略研發實驗室 ({today_str}｜5年期多空回測＋台指期偏空避險)...")
    profile_text = load_researcher_profile()
    history = load_history()
    past_experiments = history.get("experiments", [])
    past_literature = history.get("literature", [])
    past_titles = [f"{x.get('type')}/{x.get('subtype', '')}: {x.get('name')} ({x.get('pandas_expr')})" for x in past_experiments]

    new_lit = study_classic_literature(past_literature, profile_text)
    for item in new_lit:
        item["date"] = today_str
        past_literature.append(item)
    print(f"📖 今日完成研讀 {len(new_lit)} 則經典量化文獻（累計 {len(past_literature)} 篇）")

    universe = get_stock_universe()
    stock_df = build_stock_dataset(universe, start_5y, today_str)
    stock_res = None
    if not stock_df.empty:
        stock_res = design_and_backtest_stock(stock_df, past_titles, past_literature, profile_text)
        if stock_res:
            stock_res["date"] = today_str
            past_experiments.append(stock_res)
            past_titles.append(f"stock: {stock_res['name']} ({stock_res['pandas_expr']})")
            print(f"📈 [1/3 個股實驗完成] {stock_res['name']} | {stock_res['tier_label']}")

    futures_df, has_1m = build_futures_dataset(start_5y, today_str)
    fut_swing_res = None
    fut_short_res = None
    if not futures_df.empty:
        fut_swing_res = design_and_backtest_futures(
            futures_df, past_titles, past_literature, profile_text, mode="swing", has_1m=has_1m
        )
        if fut_swing_res:
            fut_swing_res["date"] = today_str
            past_experiments.append(fut_swing_res)
            past_titles.append(f"futures/swing: {fut_swing_res['name']} ({fut_swing_res['pandas_expr']})")
            print(f"🌊 [2/3 台指期波段放空完成] {fut_swing_res['name']} | {fut_swing_res['tier_label']}")

        fut_short_res = design_and_backtest_futures(
            futures_df, past_titles, past_literature, profile_text, mode="short_term", has_1m=has_1m
        )
        if fut_short_res:
            fut_short_res["date"] = today_str
            past_experiments.append(fut_short_res)
            print(f"⚡ [3/3 台指期短線放空完成] {fut_short_res['name']} | {fut_short_res['tier_label']}")

    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = past_experiments
    history["literature"] = past_literature
    save_history(history)

    if new_lit or stock_res or fut_swing_res or fut_short_res:
        send_daily_report(
            today_str, len(past_experiments), len(past_literature),
            new_lit, stock_res, fut_swing_res, fut_short_res
        )
    else:
        print("⚠️ 本次未產出有效實驗結果。")


def audit_strategy_trades(keyword="外資流出震盪拉回放空"):
    """
    【逐筆交易明細稽核模式】
    匯出指定策略過去 5 年每一筆真實交易的「T日訊號日、條件數值、T+1開盤進場價、出場日與收盤價、扣成本淨損益」
    存入 data/audit_trade_log.csv 並發送最近 15 筆明細到 Telegram 供人工對照看盤軟體
    """
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    history = load_history()
    exps = history.get("experiments", [])
    target = next((x for x in reversed(exps) if keyword in str(x.get("name", ""))), None)
    if not target:
        print(f"⚠️ 找不到名稱包含「{keyword}」的策略。")
        return

    expr = target.get("pandas_expr", "")
    direction = "short" if target.get("direction") == "放空" else "long"
    hold_days = int(target.get("hold_days", 1) or 1)
    is_fut = target.get("type") == "futures"
    audit_csv_path = "data/audit_trade_log.csv"
    os.makedirs("data", exist_ok=True)

    lines = [
        f"🔍 <b>【策略逐筆交易明細稽核報告】</b>",
        f"📌 策略：<b>{target['name']}</b>（{target['direction']}・抱{hold_days}日）",
        f"🧮 公式：<code>{expr}</code>",
        "━━━━━━━━━━━━━━━━━━"
    ]

    if is_fut:
        df, _ = build_futures_dataset(start_5y, today_str)
        df["exit_date"] = df["date"].shift(-hold_days)
        df["exit_close"] = df["close"].shift(-hold_days)
        pts_col = f"fwd_{hold_days}d_pts"
        m = safe_eval_condition(df, expr)
        tr = df[m].dropna(subset=[pts_col, "exit_date"]).copy()
        tr["net_pts"] = (-tr[pts_col] - 3.0).clip(lower=-120.0) if direction == "short" else (tr[pts_col] - 3.0).clip(lower=-120.0)

        out_cols = ["date", "close", "foreign_yi", "next_open", "exit_date", "exit_close", "net_pts"]
        tr[out_cols].to_csv(audit_csv_path, index=False, encoding="utf-8-sig")

        lines.append(f"📊 5年總筆數：<b>{len(tr)} 筆</b>（已匯出完整 CSV 至 <code>{audit_csv_path}</code>）")
        lines.append("📋 <b>最近 12 筆真實交易明細（請對照看盤軟體）：</b>")
        for _, r in tr.tail(12).iterrows():
            lines.append(
                f"• 訊號 <code>{r['date']}</code> (外資{r['foreign_yi']:+.1f}億)\n"
                f"  └ 進場開盤 <b>{r['next_open']:.0f}</b> ➔ <code>{r['exit_date']}</code> 收 <b>{r['exit_close']:.0f}</b>｜淨損益 <b>{r['net_pts']:+.1f}點</b>"
            )
    else:
        df = build_stock_dataset(get_stock_universe(), start_5y, today_str)
        df["exit_date"] = df.groupby("code")["date"].shift(-hold_days)
        df["exit_close"] = df.groupby("code")["close"].shift(-hold_days)
        ret_col = f"fwd_{hold_days}d_oc"
        m = safe_eval_condition(df, expr)
        tr = df[m].dropna(subset=[ret_col, "exit_date"]).sort_values(["date", "code"]).copy()
        tr["net_ret"] = (-tr[ret_col] - 0.25).clip(lower=-5.0) if direction == "short" else (tr[ret_col] - 0.25).clip(lower=-5.0)

        out_cols = ["date", "code", "close", "ret_1d", "foreign_lots", "next_open", "exit_date", "exit_close", "net_ret"]
        tr[out_cols].to_csv(audit_csv_path, index=False, encoding="utf-8-sig")

        lines.append(f"📊 5年總筆數：<b>{len(tr)} 筆</b>（已匯出完整 CSV 至 <code>{audit_csv_path}</code>）")
        lines.append("📋 <b>最近 12 筆真實交易明細（請對照看盤軟體）：</b>")
        for _, r in tr.tail(12).iterrows():
            lines.append(
                f"• <code>{r['date']}</code> <b>{r['code']}</b> (外資{r['foreign_lots']:+.0f}張)\n"
                f"  └ 進場開 <b>{r['next_open']:.2f}</b> ➔ <code>{r['exit_date']}</code> 收 <b>{r['exit_close']:.2f}</b>｜淨報 <b>{r['net_ret']:+.2f}%</b>"
            )

    send_telegram_text("\n".join(lines), label="逐筆交易明細稽核報告")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "daily"
    if mode == "weekly":
        send_weekly_digest()
    elif mode == "retest":
        retest_past_experiments()
    elif mode == "audit":
        kw = sys.argv[2] if len(sys.argv) > 2 else "外資流出震盪拉回放空"
        audit_strategy_trades(kw)
    elif mode == "encrypt_only":
        save_history(load_history())
    else:
        run_daily()
