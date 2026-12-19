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
TXO_CACHE_PATH = "data/txo_features_5y.parquet"
STOCK_CACHE_PATH = "data/stock_5y_cache.parquet"

MIN_FUTURES_TRADES = 80

DEFAULT_STOCK_UNIVERSE = [
    "2330", "2317", "2454", "2382", "2308", "3231", "2357", "3017", "3324", "2376",
    "2356", "2301", "2324", "3037", "3034", "3711", "2345", "2379", "3443", "3661",
    "3533", "3044", "2383", "6274", "2313", "2368", "3008", "3406", "2409", "3481",
    "2603", "2609", "2615", "2618", "2610", "1513", "1519", "1503", "1504", "1605",
    "2002", "1101", "1301", "1303", "2327", "2492", "3035", "3529", "6415", "8069",
    "3105", "4968", "6239", "6176", "5347", "5483", "6488", "8299", "3264", "6147"
]

PROTECTED_COLS = {
    "date", "code", "open", "max", "min", "close", "volume",
    "next_open", "next_day_open", "next_close", "next_gap_pct",
    "fwd_1d_oc", "fwd_3d_oc", "fwd_5d_oc",
    "fwd_1d_pts", "fwd_3d_pts", "fwd_5d_pts",
    "fwd_1d_dayopen_pts", "fwd_3d_dayopen_pts",
    "intraday_0915_1330_pts"
}

FORBIDDEN_EXPR_TOKENS = (
    "__", "import", "exec", "eval", "open", "os.", "sys.", "lambda",
    "def ", "class ", "while ", "for ", "globals", "locals", "getattr",
    "setattr", "delattr", "subprocess", "requests", "read_", "to_csv",
    "to_parquet", "to_json", "to_pickle", "fwd_", "next_open", "next_close",
    "intraday_0915_1330_pts"
)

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
                    f"1. 平常現貨部位多以個股多頭為主，因此台指期策略（不論日內或波段）必須全面「偏重放空」作為對沖與空方 Alpha，且必須包含日盤＋夜盤全天候微結構；\n"
                    f"2. 台指期放空必須針對空方特有的不對稱微結構設計（如外資大賣誘多高點、急跌破線停損潮、結算日 Gamma 效應），嚴禁將多頭條件直接加負號反轉；\n"
                    f"3. 追求高賺賠比（台指期賺賠比目標 >= 3:1），採用動態 ATR 停損上限與 100 萬淨值波動度等風險倉位控管，並引用經典金融理論來背書或反駁假說。"
                )
        except Exception:
            pass
    return "合作夥伴為具備 6 年以上投信經理人與自營操盤經驗的電子全產業研究員，台指期策略（含日盤＋夜盤）偏重放空對沖，追求 3:1 高賺賠比與動態 ATR 風控。"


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


def save_encrypted_vault(history_data):
    if not ALPHA_LAB_PASSWORD:
        print("⚠️ 未設定 ALPHA_LAB_PASSWORD，跳過加密金庫輸出。")
        return

    raw_bytes = json.dumps(history_data, ensure_ascii=False, default=_json_default).encode("utf-8")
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
        json.dump(history_data, f, ensure_ascii=False, indent=2, default=_json_default)
    save_encrypted_vault(history_data)


def calc_risk_metrics(pnl_series, all_trade_dates=None):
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

    profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else (9.99 if gross_win > 0 else 0.0)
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
    checks = []
    if is_futures:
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


def apply_derived_features(df, derived_features, group_col=None):
    """
    安全執行沙盒：允許 AI 自創衍生特徵公式（如 "basis_z20 = (ret_1d - ret_1d.rolling(20).mean()) / ret_1d.rolling(20).std()"）。
    - 個股資料會依 group_col="code" 分組計算，避免跨股污染。
    - 嚴格禁止寫入未來欄位、覆蓋基礎欄位或使用危險語法。
    """
    if not derived_features:
        return df.copy(), []
    if not isinstance(derived_features, list):
        raise ValueError("derived_features 必須為字串陣列")

    parsed = []
    for raw_line in derived_features[:6]:
        if not isinstance(raw_line, str) or "=" not in raw_line:
            continue
        feat_name, rhs = raw_line.split("=", 1)
        feat_name = feat_name.strip()
        rhs = rhs.strip()
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9_]{1,40}$", feat_name):
            raise ValueError(f"不合法的衍生特徵名稱：{feat_name}")
        if feat_name in PROTECTED_COLS:
            raise ValueError(f"禁止覆蓋保護欄位：{feat_name}")
        low_rhs = rhs.lower()
        for bad in FORBIDDEN_EXPR_TOKENS:
            if bad in low_rhs:
                raise ValueError(f"衍生特徵公式包含禁用或未來函數關鍵字 ({bad})：{raw_line}")
        parsed.append((feat_name, rhs))

    if not parsed:
        return df.copy(), []

    def _eval_block(block_df):
        b = block_df.copy()
        local_ns = {col: b[col] for col in b.columns}
        local_ns["np"] = np
        local_ns["pd"] = pd
        safe_builtins = {"abs": abs, "min": min, "max": max, "round": round}
        for f_name, f_rhs in parsed:
            res = eval(f_rhs, {"__builtins__": safe_builtins}, local_ns)
            if isinstance(res, pd.Series):
                s = res.reindex(b.index)
            else:
                s = pd.Series(res, index=b.index)
            s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
            b[f_name] = s
            local_ns[f_name] = s
        return b

    if group_col and group_col in df.columns:
        parts = []
        for _, grp in df.sort_values([group_col, "date"]).groupby(group_col, sort=False):
            parts.append(_eval_block(grp))
        work_df = pd.concat(parts, ignore_index=False).sort_index()
    else:
        work_df = _eval_block(df.sort_values("date"))

    applied_exprs = [f"{n} = {r}" for n, r in parsed]
    return work_df, applied_exprs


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
                    return codes[:50]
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
                print("⚠️ FinMind 達到每小時請求上限，暫停 30 秒...")
                time.sleep(30)
            else:
                return pd.DataFrame()
        except Exception:
            time.sleep(2)
    return pd.DataFrame()


def compute_stock_features_for_code(p_df, code):
    p_df = p_df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    for col in ["open", "max", "min", "close", "Trading_Volume", "Trading_money"]:
        p_df[col] = p_df[col].apply(sfloat)
    p_df = p_df[p_df["close"] > 0].copy()
    if len(p_df) < 120:
        return pd.DataFrame()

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

    df["is_limit_up"] = (df["ret_1d"] >= 9.5).astype(int)
    df["prev_limit_up"] = df["is_limit_up"].shift(1).fillna(0).astype(int)
    df["upper_shadow_ratio"] = np.where(df["range_pct"] > 0, df["upper_shadow_pct"] / df["range_pct"], 0.0)
    df["vol_contraction_3d"] = df["vol_lots"].rolling(3).mean() / df["vol_ma20"].replace(0, np.nan)

    df["next_open"] = df["open"].shift(-1)
    df["next_close"] = df["close"].shift(-1)
    df["next_gap_pct"] = (df["next_open"] - df["close"]) / df["close"] * 100.0
    df["fwd_1d_oc"] = (df["next_close"] - df["next_open"]) / df["next_open"] * 100.0
    df["fwd_3d_oc"] = (df["close"].shift(-3) - df["next_open"]) / df["next_open"] * 100.0
    df["fwd_5d_oc"] = (df["close"].shift(-5) - df["next_open"]) / df["next_open"] * 100.0

    return df.dropna(subset=["ma60", "next_open", "fwd_1d_oc"]).copy()


def build_stock_dataset(codes, start_date, end_date):
    """支援本地 Parquet 增量快取，5 秒完成 5 年資料庫組裝，避免 API 限流"""
    raw_cache = pd.DataFrame()
    if os.path.exists(STOCK_CACHE_PATH):
        try:
            raw_cache = pd.read_parquet(STOCK_CACHE_PATH)
            print(f"📂 載入本地個股 5 年日K快取庫：{len(raw_cache):,} 筆")
        except Exception:
            raw_cache = pd.DataFrame()

    new_raw_rows = []
    cached_codes = set(raw_cache["code"].unique()) if (not raw_cache.empty and "code" in raw_cache.columns) else set()
    max_cached_date = str(raw_cache["date"].max()) if (not raw_cache.empty and "date" in raw_cache.columns) else ""

    for code in codes:
        fetch_start = start_date
        if code in cached_codes and max_cached_date:
            dt_m = datetime.strptime(max_cached_date, "%Y-%m-%d") - timedelta(days=5)
            fetch_start = dt_m.strftime("%Y-%m-%d")
            if fetch_start >= end_date:
                continue

        p_df = fetch_finmind("TaiwanStockPrice", data_id=code, start_date=fetch_start, end_date=end_date)
        if p_df.empty:
            continue
        p_df["code"] = code

        inst_df = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", data_id=code, start_date=fetch_start, end_date=end_date)
        if not inst_df.empty:
            inst_df["net_lots"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1000.0
            f_daily = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["net_lots"].sum()
            t_daily = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["net_lots"].sum()
            p_df["foreign_lots"] = p_df["date"].map(f_daily).fillna(0.0)
            p_df["trust_lots"] = p_df["date"].map(t_daily).fillna(0.0)
        else:
            p_df["foreign_lots"] = 0.0
            p_df["trust_lots"] = 0.0

        keep_cols = ["code", "date", "open", "max", "min", "close", "Trading_Volume", "Trading_money", "foreign_lots", "trust_lots"]
        new_raw_rows.append(p_df[keep_cols])

    merged_raw = raw_cache.copy()
    if new_raw_rows:
        add_df = pd.concat(new_raw_rows, ignore_index=True)
        merged_raw = pd.concat([merged_raw, add_df], ignore_index=True) if not merged_raw.empty else add_df
        merged_raw = merged_raw.drop_duplicates(subset=["code", "date"], keep="last").sort_values(["code", "date"]).reset_index(drop=True)
        try:
            os.makedirs(os.path.dirname(STOCK_CACHE_PATH), exist_ok=True)
            merged_raw.to_parquet(STOCK_CACHE_PATH, index=False, compression="snappy")
        except Exception:
            pass

    if merged_raw.empty:
        return pd.DataFrame()

    all_frames = []
    for code, grp in merged_raw.groupby("code"):
        feat_df = compute_stock_features_for_code(grp.copy(), str(code))
        if not feat_df.empty:
            all_frames.append(feat_df)

    if not all_frames:
        return pd.DataFrame()
    combined = pd.concat(all_frames, ignore_index=True)
    print(f"✅ 個股 5 年特徵資料庫就緒：共 {len(combined):,} 筆交易日樣本")
    return combined


def build_futures_dataset(start_date, end_date):
    print("📥 正在建立台指期（TX 日盤＋夜盤全天候）近 5 年歷史多因子特徵表...")
    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
    if tx_raw.empty:
        return pd.DataFrame(), False

    for col in ["open", "max", "min", "close", "volume"]:
        if col in tx_raw.columns:
            tx_raw[col] = tx_raw[col].apply(sfloat)
    tx_raw = tx_raw[tx_raw["close"] > 0].copy()

    if "trading_session" in tx_raw.columns:
        day_df = tx_raw[tx_raw["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date", keep="first")
        night_df = tx_raw[tx_raw["trading_session"] == "after_market"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date", keep="first")
    else:
        day_df = tx_raw.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date", keep="first")
        night_df = pd.DataFrame()

    day_df = day_df.sort_values("date").reset_index(drop=True)
    night_map = night_df.set_index("date")[["open", "max", "min", "close"]].to_dict("index") if not night_df.empty else {}

    full_rows = []
    for idx, row in day_df.iterrows():
        d_str = str(row["date"])
        # 修正：期交所夜盤 (前一日15:00~當日05:00) 在 FinMind 的 date 已標記為 d_str
        n_bar = night_map.get(d_str)

        sess_open = n_bar["open"] if n_bar and n_bar["open"] > 0 else row["open"]
        sess_high = max(row["max"], n_bar["max"]) if n_bar and n_bar["max"] > 0 else row["max"]
        sess_low = min(row["min"], n_bar["min"]) if n_bar and n_bar["min"] > 0 else row["min"]
        sess_close = row["close"]

        full_rows.append({
            "date": d_str,
            "open": sess_open,
            "max": sess_high,
            "min": sess_low,
            "close": sess_close,
            "day_open": row["open"],
            "day_close": row["close"],
            "night_close": n_bar["close"] if n_bar else row["open"],
            "volume": row["volume"]
        })

    tx_df = pd.DataFrame(full_rows)

    inst_df = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_date)
    if not inst_df.empty:
        inst_df["diff_yi"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1e8
        f_map = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum()
        t_map = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["diff_yi"].sum()
        tot_map = inst_df.groupby("date")["diff_yi"].sum()
        tx_df["foreign_yi"] = tx_df["date"].map(f_map).fillna(0.0)
        tx_df["trust_yi"] = tx_df["date"].map(t_map).fillna(0.0)
        tx_df["inst_total_yi"] = tx_df["date"].map(tot_map).fillna(0.0)
    else:
        tx_df["foreign_yi"] = 0.0
        tx_df["trust_yi"] = 0.0
        tx_df["inst_total_yi"] = 0.0

    taiex = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=start_date, end_date=end_date)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        taiex = taiex.sort_values("date").drop_duplicates("date")
        tx_df = tx_df.merge(taiex[["date", "idx_c"]], on="date", how="left")
        tx_df["basis_pct"] = ((tx_df["close"] - tx_df["idx_c"]) / tx_df["idx_c"] * 100.0).round(3)
    else:
        tx_df["basis_pct"] = 0.0

    df = tx_df.copy()
    df["prev_close"] = df["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["ret_3d"] = (df["close"] - df["close"].shift(3)) / df["close"].shift(3) * 100.0
    df["gap_pct"] = (df["open"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["night_ret_pct"] = (df["night_close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["body_pts"] = df["close"] - df["open"]
    df["body_pct"] = (df["close"] - df["open"]) / df["open"] * 100.0
    df["range_pts"] = df["max"] - df["min"]
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"] * 100.0
    df["upper_shadow_pts"] = df["max"] - df[["open", "close"]].max(axis=1)
    df["lower_shadow_pts"] = df[["open", "close"]].min(axis=1) - df["min"]

    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma60"] = df["close"].rolling(60).mean()
    df["bias_ma5"] = (df["close"] - df["ma5"]) / df["ma5"] * 100.0
    df["bias_ma20"] = (df["close"] - df["ma20"]) / df["ma20"] * 100.0

    df["vol_ma5"] = df["volume"].rolling(5).mean()
    df["vr1"] = df["volume"] / df["volume"].shift(1).replace(0, np.nan)
    df["vr5"] = df["volume"] / df["vol_ma5"].replace(0, np.nan)
    df["atr3_pts"] = df["range_pts"].rolling(3).mean()
    df["atr20_pts"] = df["range_pts"].rolling(20).mean()
    df["atr3_over_atr20"] = df["atr3_pts"] / df["atr20_pts"].replace(0, np.nan)
    df["atr5_pct"] = df["range_pct"].rolling(5).mean()
    df["foreign_3d_yi"] = df["foreign_yi"].rolling(3).sum()

    # T+1 全天候交易日（15:00夜盤開盤進場）與 T+1 日盤開盤進場（隔日08:45進場，完全避開盤後籌碼公布時間差）
    df["next_open"] = df["open"].shift(-1)
    df["next_day_open"] = df["day_open"].shift(-1)
    df["next_close"] = df["close"].shift(-1)
    df["next_gap_pct"] = (df["next_open"] - df["close"]) / df["close"] * 100.0
    df["fwd_1d_pts"] = df["next_close"] - df["next_open"]
    df["fwd_3d_pts"] = df["close"].shift(-3) - df["next_open"]
    df["fwd_5d_pts"] = df["close"].shift(-5) - df["next_open"]
    df["fwd_1d_dayopen_pts"] = df["next_close"] - df["next_day_open"]
    df["fwd_3d_dayopen_pts"] = df["close"].shift(-3) - df["next_day_open"]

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

    if os.path.exists(TXO_CACHE_PATH):
        try:
            txo_df = pd.read_parquet(TXO_CACHE_PATH)
            if not txo_df.empty and "date" in txo_df.columns:
                txo_cols = [
                    c for c in [
                        "date", "txo_vix", "txo_vix_chg",
                        "txo_pc_ratio", "txo_pc_bias20",
                        "txo_max_call_oi_strike", "txo_max_put_oi_strike"
                    ]
                    if c in txo_df.columns
                ]
                df = df.merge(txo_df[txo_cols], on="date", how="left")
                if "txo_max_call_oi_strike" in df.columns:
                    df["dist_call_oi_pct"] = (
                        (df["txo_max_call_oi_strike"] - df["close"]) / df["close"] * 100.0
                    ).round(2)
                if "txo_max_put_oi_strike" in df.columns:
                    df["dist_put_oi_pct"] = (
                        (df["close"] - df["txo_max_put_oi_strike"]) / df["close"] * 100.0
                    ).round(2)
                print(f"🎯 成功融合 TXO 選擇權特徵（{len(txo_df)} 個交易日）！")
        except Exception as e:
            print(f"⚠️ 讀取 TXO 選擇權特徵失敗: {e}")

    df = df.dropna(subset=["ma20", "next_open", "fwd_1d_pts"]).copy()
    print(f"✅ 台指期 5 年全天候特徵資料庫建立完成：共 {len(df):,} 個交易日")
    return df, has_1m


def resolve_available_gemini_models():
    """優先鎖定高性價比且穩定的 Flash 系列，上限 3 個候補避免冗長重試"""
    global _CACHED_MODELS
    if _CACHED_MODELS is not None:
        return _CACHED_MODELS

    excluded_keywords = (
        "tts", "audio", "image", "vision", "embedding",
        "robotics", "computer-use", "aqa", "gemini-2.", "gemini-1.", "lite"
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
        ordered = ["gemini-flash-latest"]

    _CACHED_MODELS = ordered[:3]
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
                "temperature": 0.9,
                "responseMimeType": "application/json"
            }
        }
        for attempt in range(2):
            try:
                r = requests.post(url, json=payload, timeout=75)
                if r.status_code == 200:
                    data = r.json()
                    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                    cleaned = re.sub(r"^```json\s*|\s*```$", "", raw_text.strip())
                    parsed = json.loads(cleaned)
                    # 防呆：若模型回傳 JSON 陣列，安全解包成字典
                    if isinstance(parsed, list):
                        if (
                            parsed
                            and isinstance(parsed[0], dict)
                            and any(k in parsed[0] for k in ("name", "pandas_expr", "opt_name", "deep_lesson"))
                        ):
                            return parsed[0]
                        return {"items": parsed}
                    if not isinstance(parsed, dict):
                        raise ValueError(f"預期回傳 JSON 物件，但收到 {type(parsed).__name__}")
                    return parsed

                err_text = r.text[:250]
                last_err = f"[{model_name}] HTTP {r.status_code}: {err_text}"
                if r.status_code == 404:
                    break
                if r.status_code == 429 and "exceeded your current quota" in err_text.lower():
                    print(f"⛔ {model_name} 配額已用完，立刻切換下一個模型...")
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    wait_sec = 4 if attempt == 0 else 10
                    print(f"⚠️ {model_name} 暫時忙碌 ({r.status_code})，等待 {wait_sec} 秒後重試...")
                    time.sleep(wait_sec)
                    continue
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


def study_classic_literature(past_literature, profile_text):
    past_lit_titles = [x.get("title", "") for x in past_literature]
    past_set = {t.strip().lower() for t in past_lit_titles if t}
    past_text = "\n".join([f"- {t}" for t in past_lit_titles]) if past_lit_titles else "（目前尚無已讀文獻紀錄）"

    prompt = f"""
{profile_text}

請從全球著名的金融市場論文、經典量化交易書籍（如 Kyle 1985 市場微結構與資訊不對稱、Amihud 2002 非流動性溢價、Pastor & Stambaugh 流動性風險、Brunnermeier & Pedersen 融資流動性螺旋、Lo & MacKinlay 變異數比檢定、Potters & Bouchaud 波動率叢聚、Frazzini & Pedersen Betting Against Beta、Barber & Odean 散戶注意力效應、Lou et al. 2019 隔夜報酬異象、Moreira & Muir 2017 波動度目標化等）中，挑選出 **4 則與下列已讀清單完全不重複** 的經典理論或策略，整理成精煉實戰筆記。

【已讀文獻清單（嚴禁重複，包含任何相同作者與年份）】：
{past_text}

請嚴格輸出以下 JSON 格式：
{{
  "items": [
    {{
      "title": "經典理論或策略名稱（含作者/年份，22字內）",
      "core_insight": "核心原理與市場微結構依據（55字內）",
      "tw_application": "轉化為台股或台指期可測試的具體因子靈感（50字內）"
    }}
  ]
}}
"""
    try:
        res = call_gemini_json(prompt)
        items = res.get("items", []) if isinstance(res, dict) else []
        unique_items = []
        for it in items:
            if not isinstance(it, dict):
                continue
            t = str(it.get("title", "")).strip()
            if t and t.lower() not in past_set:
                unique_items.append(it)
                past_set.add(t.lower())
            if len(unique_items) >= 3:
                break
        return unique_items
    except Exception as e:
        print(f"⚠️ 經典文獻研讀失敗: {e}")
    return []


def check_parameter_robustness(df, expr, direction, hold_days, is_futures=False, is_intraday=False):
    if is_intraday and "intraday_0915_1330_pts" in df.columns:
        ret_col = "intraday_0915_1330_pts"
    else:
        ret_col = f"fwd_{hold_days}d_pts" if is_futures else f"fwd_{hold_days}d_oc"
    cost = 6.0 if is_futures else 0.25
    stop_cap = -350.0 if is_futures else -5.0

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
    for attempt in range(3):
        prompt = f"""
{profile_text}

請提出 1 個**全新、與過去歷史紀錄完全不重複**的「台股個股交易假說」。
**你可以自由在 `derived_features` 裡發明 1～3 個全新衍生特徵**（例如量價滾動相關係數、Z-score、偏態 skew、波動加速度、均線斜率等），再於 `pandas_expr` 中引用它們。

【重要頻率與簡潔要求】：
1. 過去 5 年約 1,220 個交易日，策略必須具備實戰週轉率（**5 年總交易筆數必須介於 250 筆 ～ 2,500 筆之間**）。
2. 為避免過擬合，`pandas_expr` 最多只組合 3～4 個條件。

【已納入大腦的經典量化理論庫】：
{lit_context}

【已測試過的歷史策略清單（嚴禁重複）】：
{past_text}

【基礎特徵欄位（嚴禁使用未列出的欄位名稱，如 net_vol_ratio、day、month、weekday；嚴禁在 derived_features 引用 next_open/next_close/fwd_）】：
- 價格漲跌：ret_1d, ret_3d, ret_5d, gap_pct, body_pct, range_pct, upper_shadow_pct, lower_shadow_pct
- 均線乖離：bias_ma5, bias_ma20, bias_ma60
- 量能倍數：vr1, vr5, vr20
- 位階距離：dist_high20, dist_low20
- 法人籌碼(張)：foreign_lots, trust_lots, trust_3d_lots, trust_5d_lots, foreign_3d_lots, foreign_5d_lots
- 隔日開盤過濾（僅限 pandas_expr）：next_gap_pct
- 漲停基因：is_limit_up, prev_limit_up, upper_shadow_ratio, vol_contraction_3d

【derived_features 範例（會自動依每檔股票獨立計算，支援 Series.rolling / shift / diff / pct_change / corr / skew / std / mean / rank / np）】：
- "vol_price_corr10 = ret_1d.rolling(10).corr(vr1)"
- "trust_z20 = (trust_lots - trust_lots.rolling(20).mean()) / trust_lots.rolling(20).std().replace(0, np.nan)"

{feedback_note}

請嚴格輸出單一 JSON 物件（不要外包陣列）：
{{
  "name": "簡短吸睛的策略名稱（15字內）",
  "direction": "long 或 short",
  "hold_days": 1 或 3 或 5,
  "cited_theory": "引用的經典理論名稱",
  "hypothesis": "一句話說明背後的台股籌碼或行為金融學假說（45字內）",
  "condition_desc": "白話文進出場條件說明（55字內）",
  "param_rationale": "明確解釋每個數值門檻的市場結構依據（85字內）",
  "derived_features": ["新特徵公式字串，若不需要可留空陣列 []"],
  "pandas_expr": "合法的 Pandas 布林運算式，只能使用基礎欄位與你在 derived_features 定義的新欄位"
}}
"""
        idea = call_gemini_json(prompt)
        if not isinstance(idea, dict) or not idea.get("pandas_expr"):
            print(f"  ↳ [個股實驗] 第 {attempt+1} 次回傳格式不正確")
            feedback_note = "⚠️ 上一次回傳格式不正確，請嚴格回傳包含 pandas_expr 的單一 JSON 物件。"
            continue

        expr = str(idea.get("pandas_expr", "")).strip()
        derived_list = idea.get("derived_features", [])
        direction = str(idea.get("direction", "long")).lower().strip()
        hold_days = int(idea.get("hold_days", 1))
        if hold_days not in (1, 3, 5):
            hold_days = 1

        try:
            work_df, applied_feats = apply_derived_features(df, derived_list, group_col="code")
            mask = safe_eval_condition(work_df, expr)
            trades = work_df[mask].copy()
            if len(trades) < 250:
                print(f"  ↳ [個股實驗] 第 {attempt+1} 次樣本不足（{len(trades)} 筆 < 250）：{expr}")
                feedback_note = f"⚠️ 上一次條件 `{expr}` 5年僅觸發 {len(trades)} 筆，未達至少 250 筆標準！請直接刪減 1～2 個條件並大幅放寬門檻。"
                continue

            ret_col = f"fwd_{hold_days}d_oc"
            trades = trades.dropna(subset=[ret_col]).sort_values(["date", "code"]).copy()
            if len(trades) < 250:
                print(f"  ↳ [個股實驗] 第 {attempt+1} 次有效出場樣本不足（{len(trades)} 筆）")
                feedback_note = "⚠️ 有效出場樣本不足 250 筆，請刪減條件並放寬門檻。"
                continue

            trades["net_ret"] = (-trades[ret_col] - 0.25).clip(lower=-5.0) if direction == "short" else (trades[ret_col] - 0.25).clip(lower=-5.0)
            daily_port_ret = trades.groupby("date")["net_ret"].mean().sort_index()
            max_dd_pct, _, pf_val, sharpe_val, payoff_val = calc_risk_metrics(daily_port_ret, all_dates)
            worst_trade_pct = round(float(trades["net_ret"].min()), 2)
            robustness_text = check_parameter_robustness(work_df, expr, direction, hold_days, is_futures=False)

            trades_cnt = int(len(trades))
            active_days = int(trades["date"].nunique())
            win_rate = round(float((trades["net_ret"] > 0).mean() * 100), 1)
            avg_ret = round(float(trades["net_ret"].mean()), 2)
            total_ret = round(float(daily_port_ret.sum()), 1)
            max_dd_pct = round(max_dd_pct, 1)

            passed, tier, score, checks, tier_label = evaluate_strategy_tier(
                is_futures=False, win_rate=win_rate, payoff_ratio=payoff_val,
                profit_factor=pf_val, sharpe=sharpe_val, avg_val=avg_ret,
                total_val=total_ret, max_dd=max_dd_pct
            )

            # 節省 API 呼叫：僅對達標或待評估 (score >= 2) 的策略產生 AI 深度心得
            if score >= 2:
                lesson_prompt = f"""
{profile_text}
策略「{idea['name']}」({idea['hypothesis']})，引用理論：{idea.get('cited_theory', '')}，自創特徵：{applied_feats}
5年實測結果：共 {trades_cnt} 筆，勝率 {win_rate}%，賺賠比 {payoff_val}:1，單筆均報 {avg_ret:+.2f}%，PF {pf_val}，夏普 {sharpe_val}，MDD -{max_dd_pct:.1f}%。
請寫出一段「深度量化學習心得」（130～180字繁體中文）。
請嚴格以 JSON 格式回傳：{{"deep_lesson": "你的深度心得"}}
"""
                lesson_res = call_gemini_json(lesson_prompt)
                deep_lesson = str(lesson_res.get("deep_lesson", "5年高頻樣本驗證完畢，持續觀察因子穩健度。")).strip()
            else:
                deep_lesson = f"5年實測共 {trades_cnt} 筆，勝率 {win_rate}%、PF {pf_val}、夏普 {sharpe_val}，僅 {score}/5 達標未過關，暫不耗費額外算力撰寫深度檢討。"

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
                "derived_features": applied_feats,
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
            print(f"  ↳ [個股實驗] 第 {attempt+1} 次執行錯誤：{e}｜公式：{expr}")
            feedback_note = f"⚠️ 上一次特徵或條件執行錯誤（{e}），請確保 derived_features 語法正確且只引用基礎欄位，嚴禁使用 day、month、weekday 等未定義欄位。"

    print("⚠️ [個股實驗] 連續 3 次未產出有效策略，本日跳過。")
    return None


def design_and_backtest_futures(df, past_titles, recent_lit, profile_text, mode="swing", direction="short", has_1m=False):
    past_text = "\n".join([f"- {t}" for t in past_titles[-45:]]) if past_titles else "（目前尚無歷史紀錄）"
    lit_context = "\n".join([f"- {x['title']}：{x['core_insight']} -> {x['tw_application']}" for x in recent_lit[-12:]]) if recent_lit else "無"
    all_dates = sorted(df["date"].unique().tolist())

    is_swing = mode == "swing"
    is_long = str(direction).lower().strip() == "long"
    dir_code = "long" if is_long else "short"
    dir_zh = "做多" if is_long else "放空"
    use_intraday_1m = (not is_swing) and has_1m and ("intraday_0915_1330_pts" in df.columns)
    min_trades = MIN_FUTURES_TRADES

    dir_override = (
        "【本題特別指示】：忽略上方偏重放空的預設限制，本題請專注設計台指期短線做多策略。"
        if is_long else ""
    )
    role_desc = (
        f"「台指期日盤＋夜盤全天候波段{dir_zh}策略（direction 必須為 {dir_code}，持有 3 或 5 個完整交易日）」"
        if is_swing
        else (
            f"「台指期日內{dir_zh}當沖策略（direction 必須為 {dir_code}，09:15 進場、13:30 平倉）」"
            if use_intraday_1m
            else f"「台指期日盤＋夜盤全天候極短線{dir_zh}策略（direction 必須為 {dir_code}，持有 1 個完整交易日）」"
        )
    )
    micro_hint = (
        "多方微結構、夜盤跳空續攻、急殺止穩、選擇權支撐或法人買盤籌碼假說"
        if is_long
        else "空方不對稱微結構、夜盤跳空誘多、選擇權壓力或法人賣超籌碼假說"
    )
    hold_rule = "3 或 5" if is_swing else "1"
    extra_1m_fields = "\n- 早盤1分K微結構：orb30_pts, orb30_ret_pct" if use_intraday_1m else ""

    feedback_note = ""
    for attempt in range(3):
        prompt = f"""
{profile_text}
{dir_override}

請提出 1 個**全新、與過去歷史紀錄完全不重複**的{role_desc}。
**你可以自由在 `derived_features` 裡發明 1～2 個全新衍生特徵**（例如基差 Z-score、量價滾動相關係數、報酬偏態/峰態、波動率加速度、期貨×選擇權背離等），再於 `pandas_expr` 中引用它們。
方向強制為{dir_zh}（`"direction": "{dir_code}"`），5 年（共約 1,217 個交易日）交易次數必須介於 **{min_trades} 次 ～ 500 次**之間。

【防過擬合與結構硬性規則（極重要，違反必導致樣本不足）】：
1. **`pandas_expr` 總條件數最多只能有 3～4 個**（即 `&` 連接號最多只能有 2～3 個：1 個核心因子 ＋ 最多 2 個輔助濾網）。嚴禁同時疊加 5 個以上條件！
2. 優先使用 T 日收盤已知因子（籌碼、選擇權 P/C 或 VIX、基差、均線乖離、波動率），**請勿習慣性加上雙邊 `next_gap_pct` 窄區間**，以免實盤滑價並切碎樣本。
3. 門檻請採用常見分位數尺度（例如 Z-score 用 `> 0.5` 或 `< -0.5`，不要設 `> 2.0` 極端值導致 5 年不到 {min_trades} 次）。

【已納入大腦的經典量化理論庫】：
{lit_context}

【已測試過的歷史策略清單（嚴禁重複）】：
{past_text}

【基礎特徵欄位（嚴禁使用未列出的欄位名稱，如 net_vol_ratio、day、month、weekday；嚴禁在 derived_features 引用 next_open/next_close/fwd_）】：
- 期貨價格動能：ret_1d, ret_3d, gap_pct, night_ret_pct, body_pts, body_pct, range_pts, range_pct, upper_shadow_pts, lower_shadow_pts, atr3_pts, atr20_pts, atr3_over_atr20, atr5_pct
- 均線乖離與基差：bias_ma5, bias_ma20, basis_pct
- 量能倍數：vr1, vr5
- 現貨三大法人(億元)：foreign_yi, trust_yi, inst_total_yi, foreign_3d_yi
- 選擇權情緒與支撐壓力：txo_vix, txo_vix_chg, txo_pc_ratio, txo_pc_bias20, dist_call_oi_pct, dist_put_oi_pct
- 隔日開盤過濾（非必要請勿使用，僅限 pandas_expr）：next_gap_pct{extra_1m_fields}

【derived_features 範例（支援 Series.rolling / shift / diff / pct_change / corr / skew / kurt / std / mean / rank / np）】：
- "basis_z20 = (basis_pct - basis_pct.rolling(20).mean()) / basis_pct.rolling(20).std().replace(0, np.nan)"
- "vix_accel = txo_vix.diff(1) - txo_vix.shift(1).diff(1)"
- "vol_price_corr10 = ret_1d.rolling(10).corr(vr1)"

{feedback_note}

請嚴格輸出單一 JSON 物件（不要外包陣列）：
{{
  "name": "簡短吸睛的台指期{dir_zh}策略名稱（15字內）",
  "direction": "{dir_code}",
  "hold_days": {hold_rule},
  "cited_theory": "引用的經典理論名稱",
  "hypothesis": "一句話說明背後的{micro_hint}（45字內）",
  "condition_desc": "白話文進出場條件說明（55字內）",
  "param_rationale": "明確解釋每個數值門檻的市場結構依據（85字內）",
  "derived_features": ["新特徵公式字串，若不需要可留空陣列 []"],
  "pandas_expr": "合法的 Pandas 布林運算式（最多 3~4 個條件），只能使用基礎欄位與你在 derived_features 定義的新欄位"
}}
"""
        idea = call_gemini_json(prompt)
        if not isinstance(idea, dict) or not idea.get("pandas_expr"):
            print(f"  ↳ [{role_desc}] 第 {attempt+1} 次回傳格式不正確")
            feedback_note = "⚠️ 上一次回傳格式不正確，請嚴格回傳包含 pandas_expr 的單一 JSON 物件。"
            continue

        expr = str(idea.get("pandas_expr", "")).strip()
        derived_list = idea.get("derived_features", [])
        hold_days = int(idea.get("hold_days", 3 if is_swing else 1))
        if is_swing and hold_days not in (3, 5):
            hold_days = 3
        if not is_swing:
            hold_days = 1

        try:
            work_df, applied_feats = apply_derived_features(df, derived_list, group_col=None)
            mask = safe_eval_condition(work_df, expr)
            trades = work_df[mask].copy()
            if len(trades) < min_trades:
                print(f"  ↳ [{role_desc}] 第 {attempt+1} 次樣本不足（{len(trades)} 次 < {min_trades}）：{expr}")
                feedback_note = (
                    f"⚠️ 嚴重警告：上一次條件 `{expr}` 5年僅觸發 {len(trades)} 次（未達至少 {min_trades} 次標準）！"
                    f"原因通常是條件疊太多或門檻太嚴。這次請**直接刪除 1～2 個輔助條件（特別是拿掉 next_gap_pct 或多餘的均線限制，只保留 2～3 個核心條件）**，並大幅放寬數值門檻！"
                )
                continue

            pts_col = "intraday_0915_1330_pts" if use_intraday_1m else f"fwd_{hold_days}d_pts"
            trades = trades.dropna(subset=[pts_col]).sort_values("date").copy()
            if len(trades) < min_trades:
                print(f"  ↳ [{role_desc}] 第 {attempt+1} 次有效出場樣本不足（{len(trades)} 次）")
                feedback_note = f"⚠️ 有效出場樣本不足 {min_trades} 次，請直接刪掉 1～2 個過濾條件並放寬門檻。"
                continue

            sl_cap = 600.0 if is_swing else 500.0
            sl_mult = 0.8 if is_swing else 0.6
            dyn_sl = (trades["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)
            raw_pts = (trades[pts_col] if is_long else -trades[pts_col]) - 6.0
            trades["net_pts"] = np.maximum(raw_pts, -dyn_sl - 6.0)

            daily_pts = trades.set_index("date")["net_pts"]
            max_dd_pts, worst_trade_pts, pf_val, sharpe_val, payoff_val = calc_risk_metrics(daily_pts, all_dates)
            robustness_text = check_parameter_robustness(
                work_df, expr, dir_code, hold_days, is_futures=True, is_intraday=use_intraday_1m
            )

            trades_cnt = int(len(trades))
            win_rate = round(float((trades["net_pts"] > 0).mean() * 100), 1)
            avg_pts = round(float(trades["net_pts"].mean()), 1)
            total_pts = int(round(float(trades["net_pts"].sum()), 0))
            max_dd_pts = int(round(max_dd_pts, 0))
            worst_trade_pts = int(round(worst_trade_pts, 0))

            passed, tier, score, checks, tier_label = evaluate_strategy_tier(
                is_futures=True, win_rate=win_rate, payoff_ratio=payoff_val,
                profit_factor=pf_val, sharpe=sharpe_val, avg_val=avg_pts,
                total_val=total_pts, max_dd=max_dd_pts
            )

            hold_label = "日內09:15-13:30" if use_intraday_1m else f"日夜盤抱{hold_days}日"
            # 節省 API 呼叫：僅對達標或待評估 (score >= 2) 的策略產生 AI 深度心得
            if score >= 2:
                lesson_prompt = f"""
{profile_text}
台指期{dir_zh}策略「{idea['name']}」({idea['hypothesis']})，週期：{hold_label}，自創特徵：{applied_feats}。
5年實測結果：共 {trades_cnt} 次，勝率 {win_rate}%，賺賠比 {payoff_val}:1，均賺 {avg_pts:+.1f} 點，PF {pf_val}，夏普 {sharpe_val}，MDD -{max_dd_pts} 點。
請寫出一段「深度量化學習心得」（130～180字繁體中文）。
請嚴格以 JSON 格式回傳：{{"deep_lesson": "你的深度心得"}}
"""
                lesson_res = call_gemini_json(lesson_prompt)
                deep_lesson = str(lesson_res.get("deep_lesson", f"台指期日夜盤全天候{dir_zh}樣本驗證完畢，持續觀察動態ATR風控與賺賠比。")).strip()
            else:
                deep_lesson = f"5年實測共 {trades_cnt} 次，勝率 {win_rate}%、賺賠比 {payoff_val}:1、PF {pf_val}、夏普 {sharpe_val}，僅 {score}/5 達標未過關，暫不耗費額外算力撰寫深度檢討。"

            return {
                "type": "futures",
                "subtype": "台指期波段" if is_swing else ("台指期日內當沖" if use_intraday_1m else "台指期極短線"),
                "years": 5,
                "name": idea["name"],
                "direction": dir_zh,
                "hold_days": 0 if use_intraday_1m else hold_days,
                "hold_label": hold_label,
                "cited_theory": idea.get("cited_theory", ""),
                "hypothesis": idea["hypothesis"],
                "condition_desc": idea["condition_desc"],
                "param_rationale": idea.get("param_rationale", ""),
                "derived_features": applied_feats,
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
            print(f"  ↳ [{role_desc}] 第 {attempt+1} 次執行錯誤：{e}｜公式：{expr}")
            feedback_note = f"⚠️ 上一次特徵或條件執行錯誤（{e}），請確保 derived_features 語法正確且只引用基礎欄位，嚴禁使用 day、month、weekday 等未定義欄位。"

    print(f"⚠️ [{role_desc}] 連續 3 次未產出有效策略，本日跳過。")
    return None


def evolve_existing_production_strategy(
    stock_df, futures_df, past_experiments, past_literature, profile_text, today_str, target_idx=None
):
    """挑選 1 支現有主力策略，針對其虧損樣本提出 1 個具體優化濾網（支援自創衍生特徵與 TXO 選擇權）並回測驗證"""
    prod_list = [x for x in past_experiments if x.get("tier") == "production" and x.get("pandas_expr")]
    if not prod_list:
        return None

    idx = (len(past_experiments) % len(prod_list)) if target_idx is None else (target_idx % len(prod_list))
    target = prod_list[idx]
    is_fut = target.get("type") == "futures"
    df = futures_df if is_fut else stock_df
    if df is None or df.empty:
        return None

    lit_context = "\n".join([f"- {x['title']}：{x['tw_application']}" for x in past_literature[-9:]])
    avail_fields = (
        "ret_1d, ret_3d, gap_pct, night_ret_pct, body_pct, range_pct, upper_shadow_pts, lower_shadow_pts, "
        "bias_ma5, bias_ma20, basis_pct, vr1, vr5, atr3_pts, atr20_pts, atr3_over_atr20, atr5_pct, "
        "foreign_yi, trust_yi, inst_total_yi, foreign_3d_yi, "
        "txo_vix, txo_vix_chg, txo_pc_ratio, txo_pc_bias20, dist_call_oi_pct, dist_put_oi_pct"
        if is_fut else
        "ret_1d, ret_3d, ret_5d, bias_ma5, bias_ma20, bias_ma60, vr1, vr5, vr20, dist_high20, "
        "foreign_lots, trust_lots, trust_3d_lots, foreign_3d_lots, is_limit_up, prev_limit_up, "
        "upper_shadow_ratio, vol_contraction_3d"
    )
    prompt = f"""
{profile_text}

請針對我們目前正在實戰的正式定案主力策略進行「虧損交易屍檢與結構優化」：
【目標主力策略】：{target.get('name')}
【目前條件式】：{target.get('pandas_expr')}
【目前 5 年績效】：勝率 {target.get('win_rate')}%｜賺賠比 {target.get('payoff_ratio')}:1｜夏普 {target.get('sharpe')}｜MDD {target.get('max_dd')}

【可用經典理論靈感】：
{lit_context}

請結合上述經典金融理論，提出 **1 個具體的濾網優化或出場改進條件**（可視需要於 `derived_features` 自創 1～2 個新特徵公式，並於 `pandas_expr` 中使用）。
可用基礎欄位：{avail_fields}
【重要限制】：只能使用上方明確列出的欄位名稱（或你在 derived_features 內自行定義的新名稱），嚴禁使用未定義欄位（如 net_vol_ratio、day、month、weekday 等）。

請嚴格輸出單一 JSON 物件：
{{
  "opt_name": "優化版策略名稱（含原策略名與版本號，20字內）",
  "opt_theory": "引用的金融理論依據",
  "opt_rationale": "為何這個新濾網能過濾掉原策略的虧損陷阱（60字內）",
  "derived_features": ["新特徵公式字串，若不需要可留空陣列 []"],
  "pandas_expr": "優化後的完整 Pandas 布林運算式"
}}
"""
    feedback_note = ""
    for attempt in range(2):
        try:
            idea = call_gemini_json(prompt + (f"\n\n{feedback_note}" if feedback_note else ""))
            if not isinstance(idea, dict) or not idea.get("pandas_expr"):
                print(f"  ↳ [主力優化] 第 {attempt+1} 次回傳格式不正確")
                feedback_note = "⚠️ 回傳格式不正確，請嚴格輸出單一 JSON 物件。"
                continue
            new_expr = str(idea.get("pandas_expr", "")).strip()
            derived_list = idea.get("derived_features", [])
            work_df, applied_feats = apply_derived_features(df, derived_list, group_col=(None if is_fut else "code"))
            mask = safe_eval_condition(work_df, new_expr)
            hold_days = int(target.get("hold_days", 3 if is_fut else 5))
            if hold_days not in (1, 3, 5):
                hold_days = 3 if is_fut else 5
            ret_col = f"fwd_{hold_days}d_pts" if is_fut else f"fwd_{hold_days}d_oc"
            sub = work_df[mask].dropna(subset=[ret_col]).copy()
            if len(sub) < 40:
                print(f"  ↳ [主力優化] 第 {attempt+1} 次樣本不足（{len(sub)} 筆 < 40）：{new_expr}")
                feedback_note = f"⚠️ 上一次條件 `{new_expr}` 僅觸發 {len(sub)} 筆（至少需 40 筆），請適度放寬門檻。"
                continue

            is_short = target.get("direction") == "放空"
            all_dates = sorted(df["date"].unique().tolist())
            if is_fut:
                dyn_sl = (sub["atr3_pts"] * 0.7).clip(lower=80.0, upper=600.0)
                raw_pts = (-sub[ret_col] if is_short else sub[ret_col]) - 6.0
                sub["net"] = np.maximum(raw_pts, -dyn_sl - 6.0)
                s_series = sub.set_index("date")["net"]
                mdd, worst, pf, sharpe, payoff = calc_risk_metrics(s_series, all_dates)
                wr = round(float((sub["net"] > 0).mean() * 100), 1)
                avg_v = round(float(sub["net"].mean()), 1)
            else:
                sub["net"] = ((-sub[ret_col] if is_short else sub[ret_col]) - 0.25).clip(lower=-4.5)
                daily_s = sub.groupby("date")["net"].mean().sort_index()
                mdd, worst, pf, sharpe, payoff = calc_risk_metrics(daily_s, all_dates)
                wr = round(float((sub["net"] > 0).mean() * 100), 1)
                avg_v = round(float(sub["net"].mean()), 2)

            return {
                "date": today_str,
                "type": target.get("type"),
                "subtype": target.get("subtype", "主力進化優化"),
                "version": "v-opt",
                "family_id": target.get("family_id", target.get("name")),
                "name": idea["opt_name"],
                "direction": target.get("direction"),
                "hold_days": hold_days,
                "cited_theory": idea.get("opt_theory", ""),
                "hypothesis": idea.get("opt_rationale", ""),
                "condition_desc": f"基於【{target.get('name')}】新增濾網優化",
                "delta_note": f"原版夏普 {target.get('sharpe')} ➔ 優化版夏普 {sharpe}｜勝率 {target.get('win_rate')}% ➔ {wr}%｜賺賠比 {target.get('payoff_ratio')}:1 ➔ {payoff}:1",
                "derived_features": applied_feats,
                "pandas_expr": new_expr,
                "trades": int(len(sub)),
                "win_rate": wr,
                "payoff_ratio": payoff,
                "avg_ret": avg_v,
                "avg_pts": avg_v if is_fut else None,
                "max_dd": int(round(mdd)) if is_fut else round(mdd, 1),
                "profit_factor": pf,
                "sharpe": sharpe,
                "passed": bool(sharpe > float(target.get("sharpe", 0))),
                "tier": "passed" if sharpe > float(target.get("sharpe", 0)) else "review",
                "lesson": f"【每日主力屍檢優化】針對「{target.get('name')}」套用「{idea.get('opt_theory')}」濾網後，夏普值由 {target.get('sharpe')} 變化為 {sharpe}，賺賠比由 {target.get('payoff_ratio')}:1 變化為 {payoff}:1。"
            }
        except Exception as e:
            print(f"  ↳ [主力優化] 第 {attempt+1} 次失敗：{e}")
            feedback_note = f"⚠️ 上一次公式執行錯誤（{e}）。嚴禁使用 day、month、weekday 等未定義欄位，只能使用上方列出的欄位名稱！"
    print(f"⚠️ 主力策略優化實驗跳過（{target.get('name')} 連續 2 次失敗）")
    return None


def send_telegram_text(msg_text, label="日報"):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print(f"⚠️ 未設定 Telegram Token 或 Chat ID，跳過推播 [{label}]。")
        return False
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    safe_html = (
        msg_text.replace("<b>", "__B_OPEN__")
        .replace("</b>", "__B_CLOSE__")
        .replace("<code>", "__C_OPEN__")
        .replace("</code>", "__C_CLOSE__")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("__B_OPEN__", "<b>")
        .replace("__B_CLOSE__", "</b>")
        .replace("__C_OPEN__", "<code>")
        .replace("__C_CLOSE__", "</code>")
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
                r = requests.post(url, json=payload, timeout=20)
                if r.status_code == 200:
                    sent = True
                    break
                if r.status_code == 400 and "parse entities" in r.text:
                    plain_text = (
                        chunk.replace("<b>", "").replace("</b>", "")
                        .replace("<code>", "").replace("</code>", "")
                        .replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
                    )
                    r2 = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": plain_text, "disable_web_page_preview": True}, timeout=20)
                    if r2.status_code == 200:
                        sent = True
                        break
                print(f"⚠️ Telegram [{label}] 發送失敗: {r.text[:140]}")
            except Exception as e:
                print(f"⚠️ Telegram [{label}] 發送異常: {e}")
            time.sleep(3)
        if not sent:
            return False
    print(f"📨 Telegram {label}發送成功！")
    return True


def format_futures_card(res, title_prefix):
    h_label = res.get("hold_label", f"抱{res.get('hold_days', 1)}日")
    t_label = res.get("tier_label") or ("✅ 建議上架觀察" if res["passed"] else "❌ 淘汰（累積經驗）")
    lines = [
        f"{title_prefix} <b>{res['name']}</b>（{res['direction']}・{h_label}）",
        f"🏛️ 引用理論：{res.get('cited_theory', '市場微結構假說')}",
        f"💡 假說：{res['hypothesis']}",
        f"🔍 條件：<code>{res['condition_desc']}</code>",
    ]
    if res.get("derived_features"):
        lines.append(f"🧬 自創特徵：<code>{'；'.join(res['derived_features'])}</code>")
    lines.extend([
        f"📐 參數依據：{res.get('param_rationale', '')}",
        f"📊 5年實測：<b>{res['trades']} 次</b>｜勝率 <b>{res['win_rate']}%</b>｜賺賠比 <b>{res.get('payoff_ratio', '-')}:1</b>｜均賺 <b>{res['avg_pts']:+.1f} 點</b>",
        f"⚖️ 獲利因子 PF：<b>{res['profit_factor']}</b>｜年化夏普：<b>{res['sharpe']}</b>｜MDD：<b>-{res['max_dd']} 點</b>",
        f"🔬 鄰域穩健度：{res.get('robustness', '')}",
        f"🏷️ 判定：{t_label}",
        f"🧠 <b>深度學習心得：</b>{res['lesson']}"
    ])
    return lines


def send_daily_report(
    today_str, total_exp_cnt, total_lit_cnt, lit_items,
    stock_res, fut_swing_res, fut_short_long_res, fut_short_short_res
):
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
        ]
        if stock_res.get("derived_features"):
            s_lines.append(f"🧬 自創特徵：<code>{'；'.join(stock_res['derived_features'])}</code>")
        s_lines.extend([
            f"📐 參數依據：{stock_res.get('param_rationale', '')}",
            f"📊 5年實測：<b>{stock_res['trades']} 筆</b>（{stock_res.get('active_days', '-')}日）｜勝率 <b>{stock_res['win_rate']}%</b>｜賺賠比 <b>{stock_res.get('payoff_ratio', '-')}:1</b>｜均報 <b>{stock_res['avg_ret']:+.2f}%</b>",
            f"⚖️ 獲利因子 PF：<b>{stock_res['profit_factor']}</b>｜年化夏普：<b>{stock_res['sharpe']}</b>｜MDD：<b>-{stock_res['max_dd']:.1f}%</b>",
            f"🔬 鄰域穩健度：{stock_res.get('robustness', '')}",
            f"🏷️ 判定：{t_label}",
            f"🧠 <b>深度學習心得：</b>{stock_res['lesson']}"
        ])
        send_telegram_text("\n".join(s_lines), label="每日個股實驗日報")
        time.sleep(1)

    if fut_swing_res or fut_short_long_res or fut_short_short_res:
        f_lines = [
            f"⚡ <b>AI 策略研發實驗室日報（{today_str}｜2/2 台指期三策略篇）</b>",
            "━━━━━━━━━━━━━━━━━━"
        ]
        if fut_swing_res:
            f_lines.extend(format_futures_card(fut_swing_res, "🌊 <b>【台指期日夜盤波段放空】"))
            f_lines.append("━━━━━━━━━━━━━━━━━━")
        if fut_short_long_res:
            f_lines.extend(format_futures_card(fut_short_long_res, "📈 <b>【台指期短線做多】"))
            f_lines.append("━━━━━━━━━━━━━━━━━━")
        if fut_short_short_res:
            f_lines.extend(format_futures_card(fut_short_short_res, "⚡ <b>【台指期短線放空】"))
        send_telegram_text("\n".join(f_lines), label="每日台指期三策略日報")


def run_daily():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    print(f"🚀 啟動每日 AI 策略研發實驗室 ({today_str}｜自創特徵沙盒＋TXO選擇權＋短線多空各1＋優化2主力)...")
    profile_text = load_researcher_profile()
    history = load_history()
    past_experiments = history.get("experiments", [])
    past_literature = history.get("literature", [])
    past_titles = [f"{x.get('type')}/{x.get('subtype', '')}: {x.get('name')} ({x.get('pandas_expr')})" for x in past_experiments]

    # 步驟 1：研讀 3 篇不重複經典文獻並立即斷點存檔
    new_lit = study_classic_literature(past_literature, profile_text)
    for item in new_lit:
        item["date"] = today_str
        past_literature.append(item)
    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["literature"] = past_literature
    save_history(history)
    print(f"📖 [1/4 經典文獻] 完成研讀 {len(new_lit)} 則新經典量化文獻（累計 {len(past_literature)} 篇）")
    time.sleep(3)

    # 步驟 2：個股新假說實驗並立即斷點存檔
    universe = get_stock_universe()
    stock_df = build_stock_dataset(universe, start_5y, today_str)
    stock_res = None
    if not stock_df.empty:
        try:
            stock_res = design_and_backtest_stock(stock_df, past_titles, past_literature, profile_text)
            if stock_res:
                stock_res["date"] = today_str
                past_experiments.append(stock_res)
                past_titles.append(f"stock: {stock_res['name']} ({stock_res['pandas_expr']})")
                history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
                history["experiments"] = past_experiments
                save_history(history)
                print(f"📈 [2/4 個股新實驗] {stock_res['name']} | {stock_res['tier_label']}")
        except Exception as e:
            print(f"⚠️ 個股實驗暫時跳過（API 忙碌或異常）：{e}")
    time.sleep(3)

    # 步驟 3：台指期（1 波段放空 ＋ 1 短線做多 ＋ 1 短線放空）
    futures_df, has_1m = build_futures_dataset(start_5y, today_str)
    fut_swing_res = None
    fut_short_long_res = None
    fut_short_short_res = None
    if not futures_df.empty:
        for key, mode, direction, label in [
            ("swing", "swing", "short", "台指期日夜盤波段放空"),
            ("short_long", "short_term", "long", "台指期短線做多"),
            ("short_short", "short_term", "short", "台指期短線放空"),
        ]:
            try:
                res = design_and_backtest_futures(
                    futures_df, past_titles, past_literature, profile_text,
                    mode=mode, direction=direction, has_1m=has_1m
                )
                if res:
                    res["date"] = today_str
                    past_experiments.append(res)
                    past_titles.append(f"futures/{mode}/{direction}: {res['name']} ({res['pandas_expr']})")
                    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
                    history["experiments"] = past_experiments
                    save_history(history)
                    print(f"⚡ [3/4 {label}] {res['name']} | {res['tier_label']}")
                    if key == "swing":
                        fut_swing_res = res
                    elif key == "short_long":
                        fut_short_long_res = res
                    else:
                        fut_short_short_res = res
            except Exception as e:
                print(f"⚠️ {label}實驗暫時跳過（API 忙碌或異常）：{e}")
            time.sleep(3)

    # 步驟 4：每日輪流挑選 2 個不重複的現有主力策略進行屍檢優化
    prod_count = len([x for x in past_experiments if x.get("tier") == "production" and x.get("pandas_expr")])
    base_opt_idx = len(past_experiments)
    opt_targets = min(2, prod_count)
    for k in range(opt_targets):
        opt_res = evolve_existing_production_strategy(
            stock_df, futures_df, past_experiments, past_literature, profile_text, today_str,
            target_idx=base_opt_idx + k
        )
        if opt_res:
            past_experiments.append(opt_res)
            history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
            history["experiments"] = past_experiments
            save_history(history)
            print(f"🧬 [4/4 現有主力屍檢優化 {k+1}/{opt_targets}] {opt_res['name']} | {opt_res['delta_note']}")
            feat_line = f"\n🧬 自創特徵：<code>{'；'.join(opt_res['derived_features'])}</code>" if opt_res.get("derived_features") else ""
            send_telegram_text(
                f"🧬 <b>【每日既有主力策略進化優化報告 {k+1}/{opt_targets}】</b>（{today_str}）\n"
                f"🎯 優化標的：<b>{opt_res['name']}</b>\n"
                f"🏛️ 融入理論：{opt_res['cited_theory']}\n"
                f"💡 改進邏輯：{opt_res['hypothesis']}{feat_line}\n"
                f"📊 5年對比：<b>{opt_res['delta_note']}</b>\n"
                f"🔍 新條件式：<code>{opt_res['pandas_expr']}</code>",
                label=f"每日主力優化報告({k+1}/{opt_targets})"
            )
            time.sleep(3)

    if new_lit or stock_res or fut_swing_res or fut_short_long_res or fut_short_short_res:
        send_daily_report(
            today_str, len(past_experiments), len(past_literature),
            new_lit, stock_res, fut_swing_res, fut_short_long_res, fut_short_short_res
        )


def run_weekly():
    """每週六 09:00 彙整過去 7 天的策略研發實驗與主力優化結果，發送 1 則精選週報"""
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    cutoff_str = (now_tw - timedelta(days=7)).strftime("%Y-%m-%d")

    history = load_history()
    exps = history.get("experiments", [])
    lits = history.get("literature", [])

    week_exps = [x for x in exps if str(x.get("date", "")) >= cutoff_str]
    week_lits = [x for x in lits if str(x.get("date", "")) >= cutoff_str]

    new_exps = [x for x in week_exps if x.get("version") != "v-opt"]
    opt_exps = [x for x in week_exps if x.get("version") == "v-opt"]

    passed_list = [x for x in new_exps if x.get("tier") == "passed"]
    review_list = [x for x in new_exps if x.get("tier") == "review"]
    rejected_cnt = sum(1 for x in new_exps if x.get("tier") == "rejected")
    opt_improved = [x for x in opt_exps if x.get("passed")]

    def _sort_key(x):
        return (int(x.get("score", 0)), float(x.get("sharpe", 0) or 0))

    top_picks = sorted(passed_list + review_list, key=_sort_key, reverse=True)[:8]

    lines = [
        f"🏆 <b>【AI 策略研發實驗室・每週精選週報】</b>",
        f"📅 統計區間：<code>{cutoff_str}</code> ～ <code>{today_str}</code>",
        "━━━━━━━━━━━━━━━━━━",
        f"📊 <b>本週研發總覽</b>",
        f"• 新測試策略：<b>{len(new_exps)}</b> 組（✅ 達標 <b>{len(passed_list)}</b>｜🔍 待評估 <b>{len(review_list)}</b>｜❌ 淘汰 {rejected_cnt}）",
        f"• 主力屍檢優化：<b>{len(opt_exps)}</b> 組（夏普勝過原版：<b>{len(opt_improved)}</b> 組）",
        f"• 新研讀經典理論：<b>{len(week_lits)}</b> 篇",
    ]

    if top_picks:
        lines.append("━━━━━━━━━━━━━━━━━━")
        lines.append("<b>🌟 本週精選潛力策略（Top 依達標數／夏普排序）</b>")
        for idx, s in enumerate(top_picks, 1):
            is_fut = s.get("type") == "futures"
            avg_txt = f"均 {s.get('avg_pts', 0):+.1f} 點" if is_fut else f"均 {s.get('avg_ret', 0):+.2f}%"
            icon = "✅" if s.get("tier") == "passed" else "🔍"
            lines.append(
                f"{idx}. {icon} <b>{s.get('name', '')}</b>（{s.get('subtype', '')}・{s.get('direction', '')}）\n"
                f"   └ {s.get('trades', 0)}筆｜勝率 <b>{s.get('win_rate', 0)}%</b>｜賺賠比 <b>{s.get('payoff_ratio', '-')}:1</b>｜夏普 <b>{s.get('sharpe', 0)}</b>｜{avg_txt}"
            )
    else:
        lines.append("━━━━━━━━━━━━━━━━━━")
        lines.append("ℹ️ 本週暫無達標或待評估的新策略，已全數紀錄供後續因子避雷。")

    if opt_improved:
        lines.append("━━━━━━━━━━━━━━━━━━")
        lines.append("<b>🧬 本週主力策略成功進化（夏普提升）</b>")
        for idx, o in enumerate(opt_improved, 1):
            lines.append(
                f"{idx}. <b>{o.get('name', '')}</b>\n"
                f"   └ {o.get('delta_note', '')}"
            )

    if week_lits:
        lines.append("━━━━━━━━━━━━━━━━━━")
        lines.append("<b>📖 本週新增經典理論清單</b>")
        for item in week_lits[-10:]:
            lines.append(f"• {item.get('title', '')}")

    send_telegram_text("\n".join(lines), label="每週精選週報")
    print(f"📊 週報統計完成（{cutoff_str} ~ {today_str}）：新策略 {len(new_exps)}、優化 {len(opt_exps)}、文獻 {len(week_lits)}")


def run_audit(keyword=""):
    """依策略名稱關鍵字撈出 5 年逐筆交易明細、年度拆解與最大連虧，並輸出 data/audit_trade_log.csv"""
    kw = str(keyword or "").strip()
    if not kw:
        print("⚠️ 請提供要稽核的策略名稱關鍵字。")
        return

    history = load_history()
    exps = history.get("experiments", [])
    matches = [x for x in exps if kw.lower() in str(x.get("name", "")).lower()]
    if not matches:
        print(f"⚠️ 在歷史紀錄中找不到名稱包含「{kw}」的策略（共 {len(exps)} 筆實驗）。")
        return

    target = matches[-1]
    is_fut = target.get("type") == "futures"
    print(f"🔎 找到策略：{target.get('name')}（{target.get('type')} / {target.get('direction')} / date={target.get('date')}）")
    print(f"🔍 條件式：{target.get('pandas_expr')}")
    if target.get("derived_features"):
        print(f"🧬 自創特徵：{target.get('derived_features')}")

    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    expr = str(target.get("pandas_expr", "")).strip()
    derived_list = target.get("derived_features", [])
    is_short = target.get("direction") == "放空"
    hold_days = int(target.get("hold_days", 1) or 1)
    if hold_days not in (0, 1, 3, 5):
        hold_days = 1

    if is_fut:
        df, has_1m = build_futures_dataset(start_5y, today_str)
        if df.empty:
            print("⚠️ 無法建立台指期資料集。")
            return
        use_intraday = (hold_days == 0) and has_1m and ("intraday_0915_1330_pts" in df.columns)
        pts_col = "intraday_0915_1330_pts" if use_intraday else f"fwd_{max(hold_days, 1)}d_pts"
        work_df, _ = apply_derived_features(df, derived_list, group_col=None)
        mask = safe_eval_condition(work_df, expr)
        trades = work_df[mask].dropna(subset=[pts_col]).sort_values("date").copy()
        if trades.empty:
            print("⚠️ 符合條件之交易筆數為 0。")
            return

        is_swing = hold_days in (3, 5)
        sl_cap = 600.0 if is_swing else 500.0
        sl_mult = 0.8 if is_swing else 0.6
        dyn_sl = (trades["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)
        raw_pts = (-trades[pts_col] if is_short else trades[pts_col]) - 6.0
        trades["net_pnl"] = np.maximum(raw_pts, -dyn_sl - 6.0).round(1)
        unit = "點"
    else:
        universe = get_stock_universe()
        df = build_stock_dataset(universe, start_5y, today_str)
        if df.empty:
            print("⚠️ 無法建立個股資料集。")
            return
        ret_col = f"fwd_{max(hold_days, 1)}d_oc"
        work_df, _ = apply_derived_features(df, derived_list, group_col="code")
        mask = safe_eval_condition(work_df, expr)
        trades = work_df[mask].dropna(subset=[ret_col]).sort_values(["date", "code"]).copy()
        if trades.empty:
            print("⚠️ 符合條件之交易筆數為 0。")
            return

        trades["net_pnl"] = ((-trades[ret_col] if is_short else trades[ret_col]) - 0.25).clip(lower=-5.0).round(2)
        unit = "%"

    trades["year"] = trades["date"].astype(str).str.slice(0, 4)

    max_lose_streak = 0
    curr_streak = 0
    for val in trades["net_pnl"].tolist():
        if val <= 0:
            curr_streak += 1
            if curr_streak > max_lose_streak:
                max_lose_streak = curr_streak
        else:
            curr_streak = 0

    print("\n📊 === 年度績效拆解 ===")
    for yr, grp in trades.groupby("year"):
        wr = float((grp["net_pnl"] > 0).mean() * 100)
        tot = float(grp["net_pnl"].sum())
        avg = float(grp["net_pnl"].mean())
        print(f"  {yr}：{len(grp):>3} 筆｜勝率 {wr:>5.1f}%｜均 {avg:>+6.1f}{unit}｜合計 {tot:>+8.1f}{unit}")

    print(f"\n📌 總計：{len(trades)} 筆｜最大連續虧損：{max_lose_streak} 次｜最差單筆：{trades['net_pnl'].min():+.1f}{unit}｜最佳單筆：{trades['net_pnl'].max():+.1f}{unit}")

    keep_cols = [c for c in ["date", "code", "close", "next_open", "next_gap_pct", "atr3_pts", "txo_pc_ratio", "txo_pc_bias20", "foreign_yi", "inst_total_yi", "net_pnl"] if c in trades.columns]
    os.makedirs("data", exist_ok=True)
    out_csv = "data/audit_trade_log.csv"
    trades[keep_cols].to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n💾 完整逐筆明細已匯出：{out_csv}")

    print("\n📝 === 最近 15 筆交易明細 ===")
    print(trades[keep_cols].tail(15).to_string(index=False))


def run_retest():
    """針對『台指流動性抽離誘多空』進行原版 vs 改版（收緊外資賣超、移除 next_gap_pct、指數比例動態停損上限）對比回測"""
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    df, _ = build_futures_dataset(start_5y, today_str)
    if df.empty:
        print("⚠️ 無法建立台指期資料集。")
        return

    all_dates = sorted(df["date"].unique().tolist())
    derived = ["pc_decay = txo_pc_ratio - txo_pc_ratio.rolling(5).mean()"]
    work_df, _ = apply_derived_features(df, derived, group_col=None)

    variants = [
        {
            "label": "原版 Baseline（含 next_gap_pct + inst_total_yi<30 + 500點硬上限）",
            "expr": "(pc_decay < 0.0) & (inst_total_yi < 30) & (night_ret_pct < 0.4) & (bias_ma5 < 0.8) & (bias_ma20 > -3.5) & (next_gap_pct >= -0.7) & (next_gap_pct <= 0.8)",
            "hold_days": 1,
            "pct_sl_cap": None
        },
        {
            "label": "改版 V1（移除 next_gap_pct 與 bias_ma5 + 收緊外資 foreign_yi < -50）",
            "expr": "(pc_decay < 0.0) & (foreign_yi < -50) & (night_ret_pct < 0.4) & (bias_ma20 > -3.5)",
            "hold_days": 1,
            "pct_sl_cap": None
        },
        {
            "label": "改版 V2（移除 next_gap_pct + 外資重賣 foreign_yi < -100 + VIX未急縮）",
            "expr": "(pc_decay < 0.0) & (foreign_yi < -100) & (txo_vix_chg > -0.5) & (bias_ma20 > -4.0)",
            "hold_days": 1,
            "pct_sl_cap": None
        },
        {
            "label": "改版 V3（V1 條件 + 停損上限隨指數點位彈性擴展 max(500點, 指數×1.8%)）",
            "expr": "(pc_decay < 0.0) & (foreign_yi < -50) & (night_ret_pct < 0.4) & (bias_ma20 > -3.5)",
            "hold_days": 1,
            "pct_sl_cap": 0.018
        }
    ]

    report_lines = [
        f"🔬 <b>【台指流動性抽離誘多空・改版對比實驗】</b>（{today_str}）",
        "━━━━━━━━━━━━━━━━━━"
    ]

    for v in variants:
        print(f"\n========================================\n🧪 {v['label']}\n條件：{v['expr']}")
        pts_col = f"fwd_{v['hold_days']}d_pts"
        mask = safe_eval_condition(work_df, v["expr"])
        sub = work_df[mask].dropna(subset=[pts_col]).sort_values("date").copy()
        if sub.empty:
            print("  ⚠️ 無觸發交易")
            continue

        if v["pct_sl_cap"] is not None:
            dyn_cap = np.maximum(500.0, sub["close"] * float(v["pct_sl_cap"]))
            dyn_sl = np.minimum(np.maximum(sub["atr3_pts"] * 0.6, 80.0), dyn_cap)
        else:
            dyn_sl = (sub["atr3_pts"] * 0.6).clip(lower=80.0, upper=500.0)

        raw_pts = -sub[pts_col] - 6.0
        sub["net_pts"] = np.maximum(raw_pts, -dyn_sl - 6.0)
        sub["year"] = sub["date"].astype(str).str.slice(0, 4)

        daily_pts = sub.set_index("date")["net_pts"]
        mdd, _, pf, sharpe, payoff = calc_risk_metrics(daily_pts, all_dates)
        wr = round(float((sub["net_pts"] > 0).mean() * 100), 1)
        avg_pts = round(float(sub["net_pts"].mean()), 1)
        tot_pts = int(round(float(sub["net_pts"].sum()), 0))
        mdd_pts = int(round(mdd, 0))

        print(f"📌 5年總計：{len(sub)} 次｜勝率 {wr}%｜賺賠比 {payoff}:1｜均 {avg_pts:+.1f} 點｜合計 {tot_pts:+} 點｜PF {pf}｜夏普 {sharpe}｜MDD -{mdd_pts} 點")
        yr_summaries = []
        for yr, grp in sub.groupby("year"):
            y_wr = float((grp["net_pts"] > 0).mean() * 100)
            y_tot = int(round(float(grp["net_pts"].sum()), 0))
            y_avg = float(grp["net_pts"].mean())
            print(f"  {yr}：{len(grp):>3} 筆｜勝率 {y_wr:>5.1f}%｜均 {y_avg:>+6.1f}點｜合計 {y_tot:>+6}點")
            if yr in ("2025", "2026"):
                yr_summaries.append(f"{yr}: {len(grp)}筆/{y_tot:+}點")

        report_lines.append(
            f"• <b>{v['label']}</b>\n"
            f"  └ 5年 {len(sub)}次｜勝率 <b>{wr}%</b>｜賺賠比 <b>{payoff}:1</b>｜均 <b>{avg_pts:+.1f}點</b>｜PF <b>{pf}</b>｜夏普 <b>{sharpe}</b>｜MDD -{mdd_pts}點\n"
            f"  └ 近兩年：{'｜'.join(yr_summaries)}"
        )

    send_telegram_text("\n".join(report_lines), label="策略改版對比回測")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "daily"
    if mode == "encrypt_only":
        save_history(load_history())
    elif mode == "weekly":
        run_weekly()
    elif mode == "audit":
        kw = sys.argv[2] if len(sys.argv) > 2 else ""
        run_audit(kw)
    elif mode == "retest":
        run_retest()
    else:
        run_daily()
