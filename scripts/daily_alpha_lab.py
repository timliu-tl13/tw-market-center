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
try:
    from quant_upgrades import build_antipattern_memory, deduplicate_literature
except Exception:
    build_antipattern_memory = None
    deduplicate_literature = None
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

FINMIND_TOKEN = (
    os.environ.get("FINMIND_TOKEN", "").strip()
    or os.environ.get("FINMIND_API_TOKEN", "").strip()
)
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
BREADTH_FEAT_CACHE = "data/weight_breadth_5y.parquet"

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
    "day_open", "day_max", "day_min", "day_close", "night_close",
    "next_open", "next_day_open", "next_close", "next_gap_pct", "next_day_gap_pct",
    "fwd_1d_oc", "fwd_3d_oc", "fwd_5d_oc",
    "path_min_1d_oc", "path_min_3d_oc", "path_min_5d_oc",
    "path_max_1d_oc", "path_max_3d_oc", "path_max_5d_oc",
    "fwd_1d_pts", "fwd_3d_pts", "fwd_5d_pts",
    "fwd_1d_dayopen_pts", "fwd_3d_dayopen_pts", "fwd_5d_dayopen_pts",
    "path_min_1d_pts", "path_min_3d_pts", "path_min_5d_pts",
    "path_max_1d_pts", "path_max_3d_pts", "path_max_5d_pts",
    "path_min_1d_dayopen_pts", "path_min_3d_dayopen_pts", "path_min_5d_dayopen_pts",
    "path_max_1d_dayopen_pts", "path_max_3d_dayopen_pts", "path_max_5d_dayopen_pts",
    "intraday_0915_1330_pts", "intraday_0915_1330_max_pts", "intraday_0915_1330_min_pts"
}

FORBIDDEN_COND_TOKENS = (
    "__", "import", "exec", "eval", "open", "os.", "sys.", "lambda",
    "def ", "class ", "while ", "for ", "globals", "locals", "getattr",
    "setattr", "delattr", "subprocess", "requests", "read_", "to_csv",
    "to_parquet", "to_json", "to_pickle",
    "fwd_", "next_open", "next_day_open", "next_close",
    "path_min_", "path_max_", "_fut_d",
    "intraday_0915_1330_pts", "intraday_0915_1330_max_pts", "intraday_0915_1330_min_pts"
)

FORBIDDEN_DERIVED_TOKENS = FORBIDDEN_COND_TOKENS + ("next_gap_pct", "next_day_gap_pct")

POST_1500_CHIP_TOKENS = (
    "foreign_yi", "trust_yi", "inst_total_yi", "foreign_3d_yi",
    "txo_pc_ratio", "txo_pc_bias20", "dist_call_oi_pct", "dist_put_oi_pct",
    "txo_vix", "txo_vix_chg",
    "tsmc_foreign_yi", "tech_foreign_yi", "fin_foreign_yi", "elec_fin_foreign_yi",
    "next_day_gap_pct"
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
                    f"2. 台指期放空必須針對空方特有的不對稱微結構設計（如外資大賣誘多高點、急跌破線停損潮、結算日 Gamma 效應、電金權值廣度背離），嚴禁將多頭條件直接加負號反轉；\n"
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
    if deduplicate_literature is not None and isinstance(history_data, dict) and "literature" in history_data:
        history_data["literature"] = deduplicate_literature(history_data.get("literature", []))
    os.makedirs(os.path.dirname(INTERNAL_HISTORY_PATH), exist_ok=True)
    with open(INTERNAL_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_data, f, ensure_ascii=False, indent=2, default=_json_default)
    save_encrypted_vault(history_data)


def calc_risk_metrics(pnl_series, all_trade_dates=None, hold_days=1):
    """計算風險指標；當 hold_days > 1 時採用 Newey-West 自相關變異數校正，消除多日重疊訊號造成的夏普虛胖"""
    if pnl_series.empty:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    if pnl_series.index.duplicated().any():
        pnl_series = pnl_series.groupby(level=0).sum()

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

    k_hold = max(1, int(hold_days or 1))
    if all_trade_dates is not None and len(all_trade_dates) > 20:
        full_daily = pnl_series.reindex(all_trade_dates, fill_value=0.0).astype(float)
        arr = full_daily.to_numpy()
        mean_val = float(np.mean(arr))
        centered = arr - mean_val
        n_obs = len(arr)
        gamma0 = float(np.dot(centered, centered) / max(n_obs - 1, 1))
        nw_var = gamma0
        if k_hold > 1 and gamma0 > 1e-12:
            for lag in range(1, k_hold):
                weight = 1.0 - (lag / float(k_hold))
                gamma_l = float(np.dot(centered[lag:], centered[:-lag]) / max(n_obs - 1, 1))
                nw_var += 2.0 * weight * gamma_l
            nw_var = max(nw_var, gamma0)
        std_val = float(np.sqrt(nw_var))
        sharpe = round(mean_val / std_val * np.sqrt(252), 2) if std_val > 1e-8 else 0.0
    else:
        std_val = float(pnl_series.std(ddof=1))
        trades_per_year = max(len(pnl_series) / 5.0, 1.0)
        sharpe = round(float(pnl_series.mean()) / std_val * np.sqrt(trades_per_year), 2) if std_val > 1e-8 else 0.0

    return max_dd, worst_single, profit_factor, sharpe, payoff_ratio


def requires_day_open_entry(expr, derived_features=None):
    combined = str(expr or "") + " " + " ".join(str(x) for x in (derived_features or []))
    if "next_gap_pct" in combined and "next_day_gap_pct" not in combined:
        return False
    return any(tok in combined for tok in POST_1500_CHIP_TOKENS)


def calc_stock_trade_pnl(
    trades_df, hold_days, direction,
    stop_loss_pct=-5.0, cost_pct=0.25,
    use_dynamic_atr=True, use_trailing=True
):
    n = len(trades_df)
    if n == 0:
        return pd.Series(dtype=float, index=trades_df.index)

    is_short = str(direction).lower().strip() in ("short", "放空")
    if use_dynamic_atr and ("atr3_pct" in trades_df.columns):
        atr3_arr = trades_df["atr3_pct"].fillna(3.0).to_numpy(dtype=float)
        init_sl = -np.clip(atr3_arr * 1.5, 3.5, 6.5)
    else:
        init_sl = np.full(n, float(stop_loss_pct), dtype=float)

    has_daily_path = all(
        f"_fut_d{i}_{k}" in trades_df.columns
        for i in range(1, hold_days + 1)
        for k in ("op", "hi", "lo", "cl")
    )

    if not has_daily_path:
        ret_col = f"fwd_{hold_days}d_oc"
        raw_close_ret = (-trades_df[ret_col] if is_short else trades_df[ret_col]).to_numpy(dtype=float)
        adv_col = f"path_max_{hold_days}d_oc" if is_short else f"path_min_{hold_days}d_oc"
        if adv_col in trades_df.columns:
            worst_ret = (-trades_df[adv_col] if is_short else trades_df[adv_col]).to_numpy(dtype=float)
            eff_raw = np.where(worst_ret <= init_sl, init_sl, raw_close_ret)
        else:
            eff_raw = np.maximum(raw_close_ret, init_sl)
        return pd.Series(eff_raw - cost_pct, index=trades_df.index)

    active = np.ones(n, dtype=bool)
    cur_sl = init_sl.copy()
    best_prof = np.zeros(n, dtype=float)
    exit_raw = np.zeros(n, dtype=float)

    for i in range(1, hold_days + 1):
        op_r = trades_df[f"_fut_d{i}_op"].to_numpy(dtype=float)
        hi_r = trades_df[f"_fut_d{i}_hi"].to_numpy(dtype=float)
        lo_r = trades_df[f"_fut_d{i}_lo"].to_numpy(dtype=float)
        cl_r = trades_df[f"_fut_d{i}_cl"].to_numpy(dtype=float)

        if is_short:
            op_pnl, worst_pnl, best_pnl, cl_pnl = -op_r, -hi_r, -lo_r, -cl_r
        else:
            op_pnl, worst_pnl, best_pnl, cl_pnl = op_r, lo_r, hi_r, cl_r

        if i > 1:
            gap_hit = active & (op_pnl <= cur_sl)
            exit_raw = np.where(gap_hit, op_pnl, exit_raw)
            active = active & (~gap_hit)

        sl_hit = active & (worst_pnl <= cur_sl)
        exit_raw = np.where(sl_hit, cur_sl, exit_raw)
        active = active & (~sl_hit)

        if use_trailing and i < hold_days:
            best_prof = np.where(active, np.maximum(best_prof, best_pnl), best_prof)
            if not is_short:
                cur_sl = np.where(active & (best_prof >= 5.0), np.maximum(cur_sl, 0.5), cur_sl)
                cur_sl = np.where(active & (best_prof >= 10.0), np.maximum(cur_sl, best_prof - 4.5), cur_sl)
            else:
                cur_sl = np.where(active & (best_prof >= 2.5), np.maximum(cur_sl, 0.3), cur_sl)

        if i == hold_days:
            exit_raw = np.where(active, cl_pnl, exit_raw)

    return pd.Series(exit_raw - cost_pct, index=trades_df.index)


def calc_futures_trade_pnl(
    trades_df, hold_days, is_long, dyn_sl_series,
    use_intraday=False, use_day_open=False, cost_pts=6.0, use_trailing=True
):
    n = len(trades_df)
    if n == 0:
        return pd.Series(dtype=float, index=trades_df.index)

    sl_arr = np.asarray(dyn_sl_series, dtype=float)
    if use_intraday and "intraday_0915_1330_pts" in trades_df.columns:
        pts_col = "intraday_0915_1330_pts"
        raw_close_pts = (trades_df[pts_col] if is_long else -trades_df[pts_col]).to_numpy(dtype=float)
        if is_long and "intraday_0915_1330_min_pts" in trades_df.columns:
            worst_intra = trades_df["intraday_0915_1330_min_pts"].to_numpy(dtype=float)
            eff_raw = np.where(worst_intra <= -sl_arr, -sl_arr, raw_close_pts)
        elif (not is_long) and "intraday_0915_1330_max_pts" in trades_df.columns:
            worst_intra = -trades_df["intraday_0915_1330_max_pts"].to_numpy(dtype=float)
            eff_raw = np.where(worst_intra <= -sl_arr, -sl_arr, raw_close_pts)
        else:
            eff_raw = np.maximum(raw_close_pts, -sl_arr)
        return pd.Series(eff_raw - cost_pts, index=trades_df.index)

    prefix = "_fut_d"
    mode_tag = "dayopen" if use_day_open else "full"
    has_daily_path = all(
        f"{prefix}{i}_{k}_{mode_tag}_pts" in trades_df.columns
        for i in range(1, hold_days + 1)
        for k in ("op", "hi", "lo", "cl")
    )

    if not has_daily_path:
        suffix = "_dayopen_pts" if use_day_open else "_pts"
        pts_col = f"fwd_{hold_days}d{suffix}"
        adv_col = f"path_min_{hold_days}d{suffix}" if is_long else f"path_max_{hold_days}d{suffix}"
        raw_close_pts = (trades_df[pts_col] if is_long else -trades_df[pts_col]).to_numpy(dtype=float)
        if adv_col in trades_df.columns:
            worst_pts = (trades_df[adv_col] if is_long else -trades_df[adv_col]).to_numpy(dtype=float)
            eff_raw = np.where(worst_pts <= -sl_arr, -sl_arr, raw_close_pts)
        else:
            eff_raw = np.maximum(raw_close_pts, -sl_arr)
        return pd.Series(eff_raw - cost_pts, index=trades_df.index)

    atr3_arr = trades_df["atr3_pts"].fillna(250.0).to_numpy(dtype=float)
    active = np.ones(n, dtype=bool)
    cur_sl = sl_arr.copy()
    best_prof = np.zeros(n, dtype=float)
    exit_raw = np.zeros(n, dtype=float)

    for i in range(1, hold_days + 1):
        op_p = trades_df[f"{prefix}{i}_op_{mode_tag}_pts"].to_numpy(dtype=float)
        hi_p = trades_df[f"{prefix}{i}_hi_{mode_tag}_pts"].to_numpy(dtype=float)
        lo_p = trades_df[f"{prefix}{i}_lo_{mode_tag}_pts"].to_numpy(dtype=float)
        cl_p = trades_df[f"{prefix}{i}_cl_{mode_tag}_pts"].to_numpy(dtype=float)

        if is_long:
            op_pnl, worst_pnl, best_pnl, cl_pnl = op_p, lo_p, hi_p, cl_p
        else:
            op_pnl, worst_pnl, best_pnl, cl_pnl = -op_p, -hi_p, -lo_p, -cl_p

        if i > 1:
            gap_hit = active & (op_pnl <= -cur_sl)
            exit_raw = np.where(gap_hit, op_pnl, exit_raw)
            active = active & (~gap_hit)

        sl_hit = active & (worst_pnl <= -cur_sl)
        exit_raw = np.where(sl_hit, -cur_sl, exit_raw)
        active = active & (~sl_hit)

        if use_trailing and i < hold_days:
            best_prof = np.where(active, np.maximum(best_prof, best_pnl), best_prof)
            be_hit = active & (best_prof >= atr3_arr * 0.45)
            cur_sl = np.where(be_hit, np.minimum(cur_sl, -20.0), cur_sl)
            tr_hit = active & (best_prof >= atr3_arr * 0.90)
            eff_back = np.where((not is_long) & (best_prof >= atr3_arr * 1.5), atr3_arr * 0.35, atr3_arr * 0.45)
            locked = best_prof - eff_back
            cur_sl = np.where(tr_hit, np.minimum(cur_sl, -locked), cur_sl)

        if i == hold_days:
            exit_raw = np.where(active, cl_pnl, exit_raw)

    return pd.Series(exit_raw - cost_pts, index=trades_df.index)


def evaluate_strategy_tier(is_futures, win_rate, payoff_ratio, profit_factor, sharpe, avg_val, total_val, max_dd):
    checks = []
    if is_futures:
        if win_rate >= 48.0:
            checks.append("勝率≥48%")
        if payoff_ratio >= 1.35:
            checks.append("賺賠比≥1.35")
        if profit_factor >= 1.25:
            checks.append("PF≥1.25")
        if sharpe >= 0.45:
            checks.append("夏普≥0.45")
        if avg_val >= 15.0 and (total_val <= 0 or max_dd <= total_val * 0.55):
            checks.append("期望值與MDD達標")
        is_cand = (profit_factor >= 1.25) and (sharpe >= 0.45) and (avg_val >= 15.0)
    else:
        if win_rate >= 52.0:
            checks.append("勝率≥52%")
        if payoff_ratio >= 1.25:
            checks.append("賺賠比≥1.25")
        if profit_factor >= 1.25:
            checks.append("PF≥1.25")
        if sharpe >= 0.50:
            checks.append("夏普≥0.50")
        if avg_val >= 0.25 and (total_val <= 0 or max_dd <= total_val * 0.55):
            checks.append("期望值與MDD達標")
        is_cand = (profit_factor >= 1.25) and (sharpe >= 0.50) and (avg_val >= 0.25)

    score = len(checks)
    if is_cand and score >= 3:
        tier = "candidate"
        passed = True
        label = f"🔍 潛力候補（{score}/5 達標：{'、'.join(checks)}）"
    elif score >= 2:
        tier = "review"
        passed = False
        label = f"🧪 待優化（{score}/5 達標：{'、'.join(checks)}）"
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
        for bad in FORBIDDEN_DERIVED_TOKENS:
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
    df["atr3_pct"] = df["range_pct"].rolling(3).mean().fillna(3.0)
    df["atr10_pct"] = df["range_pct"].rolling(10).mean().fillna(3.0)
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

    for i in range(1, 6):
        df[f"_fut_d{i}_op"] = (df["open"].shift(-i) - df["next_open"]) / df["next_open"] * 100.0
        df[f"_fut_d{i}_hi"] = (df["max"].shift(-i) - df["next_open"]) / df["next_open"] * 100.0
        df[f"_fut_d{i}_lo"] = (df["min"].shift(-i) - df["next_open"]) / df["next_open"] * 100.0
        df[f"_fut_d{i}_cl"] = (df["close"].shift(-i) - df["next_open"]) / df["next_open"] * 100.0

    for k in (1, 3, 5):
        df[f"fwd_{k}d_oc"] = df[f"_fut_d{k}_cl"]
        df[f"path_min_{k}d_oc"] = pd.concat([df[f"_fut_d{i}_lo"] for i in range(1, k + 1)], axis=1).min(axis=1)
        df[f"path_max_{k}d_oc"] = pd.concat([df[f"_fut_d{i}_hi"] for i in range(1, k + 1)], axis=1).max(axis=1)

    return df.dropna(subset=["ma60", "next_open", "fwd_1d_oc"]).copy()


def build_stock_dataset(codes, start_date, end_date):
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

    taiex = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=start_date, end_date=end_date)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        taiex = taiex[taiex["idx_c"] > 0].sort_values("date").drop_duplicates("date").copy()
        taiex["idx_ma20"] = taiex["idx_c"].rolling(20).mean()
        taiex["idx_ma60"] = taiex["idx_c"].rolling(60).mean()
        taiex["taiex_above_ma60"] = (taiex["idx_c"] > taiex["idx_ma60"]).astype(int)
        taiex["taiex_bias20"] = ((taiex["idx_c"] - taiex["idx_ma20"]) / taiex["idx_ma20"] * 100.0).round(2)
        combined = combined.merge(taiex[["date", "taiex_above_ma60", "taiex_bias20"]], on="date", how="left")
        combined["taiex_above_ma60"] = combined["taiex_above_ma60"].fillna(1).astype(int)
        combined["taiex_bias20"] = combined["taiex_bias20"].fillna(0.0)
    else:
        combined["taiex_above_ma60"] = 1
        combined["taiex_bias20"] = 0.0

    print(f"✅ 個股 5 年特徵資料庫就緒：共 {len(combined):,} 筆交易日樣本（已整合大盤季線濾網與動態 ATR）")
    return combined


def _extract_clean_1m_intraday_features(m_df):
    if m_df.empty:
        return pd.DataFrame()

    col_map = {}
    for c in m_df.columns:
        cl = str(c).lower().strip()
        if cl == "high" and "max" not in m_df.columns:
            col_map[c] = "max"
        elif cl == "low" and "min" not in m_df.columns:
            col_map[c] = "min"
        elif cl in ("minute", "kbar_time") and "time" not in m_df.columns:
            col_map[c] = "time"
        elif cl == "trading_volume" and "volume" not in m_df.columns:
            col_map[c] = "volume"
    if col_map:
        m_df = m_df.rename(columns=col_map)

    req_cols = {"date", "time", "open", "max", "min", "close"}
    if not req_cols.issubset(set(m_df.columns)):
        return pd.DataFrame()

    work = m_df.copy()
    work["date"] = work["date"].astype(str).str.slice(0, 10)
    work["t_str"] = work["time"].astype(str).str.strip().str.slice(0, 5)
    day_m = work[(work["t_str"] >= "08:45") & (work["t_str"] <= "13:45")].copy()
    if day_m.empty:
        return pd.DataFrame()

    if "contract_date" in day_m.columns:
        day_m["c_str"] = day_m["contract_date"].astype(str).str.strip()
        day_m = day_m[~day_m["c_str"].str.contains("/") & (day_m["c_str"].str.len() <= 6)].copy()
        if not day_m.empty:
            if "volume" in day_m.columns:
                day_m["vol_n"] = pd.to_numeric(day_m["volume"], errors="coerce").fillna(0.0)
                dom_contract = (
                    day_m.groupby(["date", "c_str"])["vol_n"].sum()
                    .reset_index()
                    .sort_values(["date", "vol_n", "c_str"], ascending=[True, False, True])
                    .drop_duplicates("date", keep="first")
                    .set_index("date")["c_str"]
                )
            else:
                dom_contract = day_m.groupby("date")["c_str"].min()
            day_m = day_m[day_m["c_str"] == day_m["date"].map(dom_contract)].copy()

    for col in ["open", "max", "min", "close"]:
        day_m[col] = pd.to_numeric(day_m[col], errors="coerce")
    day_m = day_m.dropna(subset=["open", "max", "min", "close"])
    day_m = day_m[day_m["close"] > 0].sort_values(["date", "t_str"]).drop_duplicates(["date", "t_str"], keep="last")

    intra_rows = []
    for d_str, grp in day_m.groupby("date", sort=True):
        g_orb = grp[grp["t_str"] <= "09:15"]
        g_rest = grp[(grp["t_str"] > "09:15") & (grp["t_str"] <= "13:30")]
        if len(g_orb) < 5 or len(g_rest) < 30:
            continue
        orb_hi = float(g_orb["max"].max())
        orb_lo = float(g_orb["min"].min())
        p_0845 = float(g_orb["open"].iloc[0])
        p_0915_cl = float(g_orb["close"].iloc[-1])
        p_0916_op = float(g_rest["open"].iloc[0])
        p_1330 = float(g_rest["close"].iloc[-1])
        rest_hi = float(g_rest["max"].max())
        rest_lo = float(g_rest["min"].min())
        if p_0845 <= 0 or p_0916_op <= 0:
            continue
        intra_rows.append({
            "date": str(d_str),
            "orb30_pts": round(orb_hi - orb_lo, 1),
            "orb30_ret_pct": round((p_0915_cl - p_0845) / p_0845 * 100.0, 3),
            "intraday_0915_1330_pts": round(p_1330 - p_0916_op, 1),
            "intraday_0915_1330_max_pts": round(rest_hi - p_0916_op, 1),
            "intraday_0915_1330_min_pts": round(rest_lo - p_0916_op, 1),
        })

    return pd.DataFrame(intra_rows) if intra_rows else pd.DataFrame()


def build_futures_dataset(start_date, end_date):
    print("📥 正在建立台指期（TX 日盤＋夜盤全天候）近 5 年歷史多因子特徵表...")
    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
    if tx_raw.empty:
        return pd.DataFrame(), False

    if "contract_date" in tx_raw.columns:
        c_ser = tx_raw["contract_date"].astype(str).str.strip()
        tx_raw = tx_raw[~c_ser.str.contains("/") & (c_ser.str.len() <= 6)].copy()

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
    for _, row in day_df.iterrows():
        d_str = str(row["date"])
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
            "day_max": row["max"],
            "day_min": row["min"],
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

    dt_f = pd.to_datetime(df["date"])
    next_dt_f = dt_f.shift(-1)
    df["next_is_3rd_wed"] = ((next_dt_f.dt.weekday == 2) & (next_dt_f.dt.day >= 15) & (next_dt_f.dt.day <= 21)).fillna(False).astype(int)

    df["next_open"] = df["open"].shift(-1)
    df["next_day_open"] = df["day_open"].shift(-1)
    df["next_close"] = df["close"].shift(-1)
    df["next_gap_pct"] = (df["next_open"] - df["close"]) / df["close"] * 100.0
    df["next_day_gap_pct"] = (df["next_day_open"] - df["close"]) / df["close"] * 100.0

    for i in range(1, 6):
        df[f"_fut_d{i}_op_full_pts"] = df["open"].shift(-i) - df["next_open"]
        df[f"_fut_d{i}_hi_full_pts"] = df["max"].shift(-i) - df["next_open"]
        df[f"_fut_d{i}_lo_full_pts"] = df["min"].shift(-i) - df["next_open"]
        df[f"_fut_d{i}_cl_full_pts"] = df["close"].shift(-i) - df["next_open"]

        op_s = df["day_open"].shift(-1) if i == 1 else df["open"].shift(-i)
        hi_s = df["day_max"].shift(-1) if i == 1 else df["max"].shift(-i)
        lo_s = df["day_min"].shift(-1) if i == 1 else df["min"].shift(-i)
        cl_s = df["close"].shift(-i)
        df[f"_fut_d{i}_op_dayopen_pts"] = op_s - df["next_day_open"]
        df[f"_fut_d{i}_hi_dayopen_pts"] = hi_s - df["next_day_open"]
        df[f"_fut_d{i}_lo_dayopen_pts"] = lo_s - df["next_day_open"]
        df[f"_fut_d{i}_cl_dayopen_pts"] = cl_s - df["next_day_open"]

    for k in (1, 3, 5):
        df[f"fwd_{k}d_pts"] = df[f"_fut_d{k}_cl_full_pts"]
        df[f"path_min_{k}d_pts"] = pd.concat([df[f"_fut_d{i}_lo_full_pts"] for i in range(1, k + 1)], axis=1).min(axis=1)
        df[f"path_max_{k}d_pts"] = pd.concat([df[f"_fut_d{i}_hi_full_pts"] for i in range(1, k + 1)], axis=1).max(axis=1)

        df[f"fwd_{k}d_dayopen_pts"] = df[f"_fut_d{k}_cl_dayopen_pts"]
        df[f"path_min_{k}d_dayopen_pts"] = pd.concat([df[f"_fut_d{i}_lo_dayopen_pts"] for i in range(1, k + 1)], axis=1).min(axis=1)
        df[f"path_max_{k}d_dayopen_pts"] = pd.concat([df[f"_fut_d{i}_hi_dayopen_pts"] for i in range(1, k + 1)], axis=1).max(axis=1)

    has_1m = False
    if os.path.exists(TX_1M_CACHE_PATH):
        try:
            m_df = pd.read_parquet(TX_1M_CACHE_PATH)
            intra_df = _extract_clean_1m_intraday_features(m_df)
            if not intra_df.empty:
                df = df.merge(intra_df, on="date", how="left")
                for _ic in (
                    "orb30_pts", "orb30_ret_pct",
                    "intraday_0915_1330_pts", "intraday_0915_1330_max_pts", "intraday_0915_1330_min_pts"
                ):
                    if _ic in df.columns:
                        df[_ic] = df[_ic].shift(-1)
                valid_1m_cnt = int(df["intraday_0915_1330_pts"].notna().sum())
                max_1m_d = str(intra_df["date"].max())
                max_tx_d = str(df["date"].max())
                gap_days = (datetime.strptime(max_tx_d, "%Y-%m-%d") - datetime.strptime(max_1m_d, "%Y-%m-%d")).days
                if valid_1m_cnt >= int(len(df) * 0.75) and gap_days <= 45:
                    has_1m = True
                    print(f"⚡ 成功融合本地台指期 1 分 K 近月主力特徵（{valid_1m_cnt} 日，最新至 {max_1m_d}，含盤中觸損高低點）！")
                else:
                    print(
                        f"ℹ️ 本地 1 分 K 快取區間為 {intra_df['date'].min()} ~ {max_1m_d}（有效 {valid_1m_cnt}/{len(df)} 日），"
                        f"尚未更新至最新季度 ({max_tx_d})；短線研發暫維持全樣本 T+1 回測以免漏失近期年份。"
                    )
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
                df = df.merge(txo_df[txo_cols].drop_duplicates("date"), on="date", how="left")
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

    if os.path.exists(BREADTH_FEAT_CACHE):
        try:
            b_df = pd.read_parquet(BREADTH_FEAT_CACHE)
            if not b_df.empty and "date" in b_df.columns:
                b_cols = [
                    c for c in [
                        "date", "tsmc_ret", "tsmc_tech_div", "fin_tech_div",
                        "tech_up_ratio", "tech_bk_ratio", "core_bk_ratio", "core_up_ratio",
                        "tsmc_foreign_yi", "tech_foreign_yi", "fin_foreign_yi",
                        "elec_fin_foreign_yi", "cdf_basis_pct", "cdf_basis_diff5"
                    ]
                    if c in b_df.columns
                ]
                df = df.merge(b_df[b_cols].drop_duplicates("date"), on="date", how="left")
                print(f"🧭 成功融合 17 檔電金權值廣度與台積期特徵（{len(b_df)} 個交易日）！")
        except Exception as e:
            print(f"⚠️ 讀取電金權值廣度快取失敗: {e}")

    df = df.dropna(subset=["ma20", "next_open", "fwd_1d_pts"]).copy()
    print(f"✅ 台指期 5 年全天候特徵資料庫建立完成：共 {len(df):,} 個交易日")
    return df, has_1m


def resolve_available_gemini_models():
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
    low = cond_expr.lower()
    for tok in FORBIDDEN_COND_TOKENS:
        if tok in low:
            raise ValueError(f"條件表達式包含禁用或未來函數關鍵字 ({tok}): {cond_expr}")
    mask = df.eval(cond_expr, engine="python")
    return mask.fillna(False).astype(bool)


def study_classic_literature(past_literature, profile_text):
    past_lit_titles = [x.get("title", "") for x in past_literature]
    past_set = {t.strip().lower() for t in past_lit_titles if t}
    past_text = "\n".join([f"- {t}" for t in past_lit_titles]) if past_lit_titles else "（目前尚無已讀文獻紀錄）"

    prompt = f"""
{profile_text}

請從全球著名的金融市場論文、經典量化交易書籍（如 Kyle 1985 市場微結構與資訊不對稱、Amihud 2002 非流動性溢價、Pastor & Stambaugh 流動性風險、Brunnermeier & Pedersen 融資流動性螺旋、Lo & MacKinlay 變異數比與跨資產領先落後、Pan & Poteshman 衍生品知情訂單流、Frazzini & Pedersen Betting Against Beta、Barber & Odean 散戶注意力效應、Lou et al. 2019 隔夜報酬異象、Moreira & Muir 2017 波動度目標化等）中，挑選出 **4 則與下列已讀清單完全不重複** 的經典理論或策略，整理成精煉實戰筆記。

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


def check_parameter_robustness(df, expr, direction, hold_days, is_futures=False, is_intraday=False, use_day_open=False):
    is_long = str(direction).lower().strip() in ("long", "做多")
    if is_futures:
        if is_intraday and "intraday_0915_1330_pts" in df.columns:
            ret_col = "intraday_0915_1330_pts"
        else:
            ret_col = f"fwd_{hold_days}d_dayopen_pts" if use_day_open else f"fwd_{hold_days}d_pts"
    else:
        ret_col = f"fwd_{hold_days}d_oc"

    results = []
    for label, scale in [("放寬/縮減20%(0.8x)", 0.8), ("放大20%(1.2x)", 1.2)]:
        try:
            p_expr = perturb_expression(expr, scale)
            if p_expr == expr:
                continue
            m = safe_eval_condition(df, p_expr)
            sub = df[m].dropna(subset=[ret_col]).copy()
            if len(sub) < 20:
                results.append(f"{label}: 樣本不足({len(sub)}筆)")
                continue
            if is_futures:
                is_swing = hold_days >= 3
                sl_cap = 600.0 if is_swing else 500.0
                sl_mult = 0.8 if is_swing else 0.6
                dyn_sl = (sub["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)
                pnl = calc_futures_trade_pnl(
                    sub, hold_days, is_long=is_long, dyn_sl_series=dyn_sl,
                    use_intraday=is_intraday, use_day_open=use_day_open, use_trailing=True
                )
            else:
                pnl = calc_stock_trade_pnl(sub, hold_days, direction=direction, use_dynamic_atr=True, use_trailing=True)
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


def _filter_full_coverage_cols(df, candidate_cols, min_ratio=0.70):
    if df.empty:
        return []
    n_rows = float(len(df))
    return [c for c in candidate_cols if c in df.columns and (df[c].notna().sum() / n_rows) >= min_ratio]


def design_and_backtest_stock(df, past_titles, recent_lit, profile_text):
    past_text = "\n".join([f"- {t}" for t in past_titles[-45:]]) if past_titles else "（目前尚無歷史紀錄）"
    lit_context = "\n".join([f"- {x['title']}：{x['core_insight']} -> {x['tw_application']}" for x in recent_lit[-12:]]) if recent_lit else "無"
    all_dates = sorted(df["date"].unique().tolist())

    feedback_note = ""
    for attempt in range(3):
        prompt = f"""
{profile_text}

請提出 1 個**全新、與過去歷史紀錄完全不重複**的「台股個股交易假說」。
**你可以自由在 `derived_features` 裡發明 1～2 個全新衍生特徵**，再於 `pandas_expr` 中引用它們。

【重要頻率與簡潔要求】：
1. 過去 5 年約 1,220 個交易日，策略必須具備實戰週轉率（**5 年總交易筆數必須介於 250 筆 ～ 2,500 筆之間**）。
2. 為避免過擬合，`pandas_expr` 最多只組合 3～4 個條件。
3. 做多策略建議善用 `taiex_above_ma60 == 1` 避開大盤空頭期，並可搭配 `next_gap_pct <= 3.5` 避免追高開盤。

【已納入大腦的經典量化理論庫】：
{lit_context}

【已測試過的歷史策略清單（嚴禁重複）】：
{past_text}

【基礎特徵欄位（嚴禁使用未列出的欄位名稱；嚴禁在 derived_features 引用 next_open/next_close/fwd_/next_gap_pct）】：
- 價格漲跌與波動：ret_1d, ret_3d, ret_5d, gap_pct, body_pct, range_pct, upper_shadow_pct, lower_shadow_pct, atr3_pct, atr10_pct
- 均線乖離與大盤環境：bias_ma5, bias_ma20, bias_ma60, taiex_above_ma60, taiex_bias20
- 量能倍數：vr1, vr5, vr20
- 位階距離：dist_high20, dist_low20
- 法人籌碼(張)：foreign_lots, trust_lots, trust_3d_lots, trust_5d_lots, foreign_3d_lots, foreign_5d_lots
- 隔日開盤過濾（僅限 pandas_expr）：next_gap_pct
- 漲停基因：is_limit_up, prev_limit_up, upper_shadow_ratio, vol_contraction_3d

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
        if build_antipattern_memory is not None:
            prompt = build_antipattern_memory(load_history()) + "\n\n" + prompt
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
                print(f"  ↳ [個股實驗] 第 {attempt+1} 次樣本不足（{len(trades)} 筆 低於 250）：{expr}")
                feedback_note = f"⚠️ 上一次條件 `{expr}` 5年僅觸發 {len(trades)} 筆，未達至少 250 筆標準！請直接刪減 1～2 個條件並大幅放寬門檻。"
                continue

            ret_col = f"fwd_{hold_days}d_oc"
            trades = trades.dropna(subset=[ret_col]).sort_values(["date", "code"]).copy()
            if len(trades) < 250:
                print(f"  ↳ [個股實驗] 第 {attempt+1} 次有效出場樣本不足（{len(trades)} 筆）")
                feedback_note = "⚠️ 有效出場樣本不足 250 筆，請刪減條件並放寬門檻。"
                continue

            trades["net_ret"] = calc_stock_trade_pnl(
                trades, hold_days, direction=direction, use_dynamic_atr=True, use_trailing=True
            )
            daily_port_ret = trades.groupby("date")["net_ret"].mean().sort_index() / float(hold_days)
            max_dd_pct, _, pf_val, sharpe_val, payoff_val = calc_risk_metrics(daily_port_ret, all_dates, hold_days=hold_days)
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

            if score >= 2:
                lesson_prompt = f"""
{profile_text}
策略「{idea['name']}」({idea['hypothesis']})，引用理論：{idea.get('cited_theory', '')}，自創特徵：{applied_feats}
5年實測結果（動態ATR停損＋逐日保本鎖利＋分批輪動MDD）：共 {trades_cnt} 筆，勝率 {win_rate}%，賺賠比 {payoff_val}:1，單筆均報 {avg_ret:+.2f}%，PF {pf_val}，夏普 {sharpe_val}，MDD -{max_dd_pct:.1f}%。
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
                "engine_ver": "v2_no_lookahead",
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

    opt_cols = _filter_full_coverage_cols(df, ["txo_pc_ratio", "txo_pc_bias20", "dist_call_oi_pct", "dist_put_oi_pct"])
    breadth_cols = _filter_full_coverage_cols(
        df,
        [
            "tsmc_ret", "tsmc_tech_div", "fin_tech_div", "tech_up_ratio",
            "tech_bk_ratio", "core_bk_ratio", "core_up_ratio",
            "tsmc_foreign_yi", "tech_foreign_yi", "fin_foreign_yi",
            "elec_fin_foreign_yi", "cdf_basis_pct", "cdf_basis_diff5"
        ]
    )

    opt_line = f"\n- 選擇權情緒與支撐壓力：{', '.join(opt_cols)}" if opt_cols else ""
    breadth_line = f"\n- 17大電金權值廣度與台積期基差：{', '.join(breadth_cols)}" if breadth_cols else ""
    extra_1m_fields = "\n- 早盤1分K微結構：orb30_pts, orb30_ret_pct" if use_intraday_1m else ""

    dir_override = (
        "【本題特別指示】：忽略上方偏重放空的預設限制，本題請專注設計台指期短線做多策略。"
        if is_long else ""
    )
    role_desc = (
        f"「台指期波段{dir_zh}策略（direction 必須為 {dir_code}，持有 3 或 5 個交易日）」"
        if is_swing
        else (
            f"「台指期日內{dir_zh}當沖策略（direction 必須為 {dir_code}，09:15 進場、13:30 平倉）」"
            if use_intraday_1m
            else f"「台指期極短線{dir_zh}策略（direction 必須為 {dir_code}，持有 1 個交易日）」"
        )
    )
    micro_hint = (
        "多方微結構、權值恐慌止穩、選擇權支撐或法人買盤籌碼假說"
        if is_long
        else "空方不對稱微結構、拉積盤電金背離、開盤誘多不追大開低、選擇權壓力或法人賣超籌碼假說"
    )
    hold_rule = "3 或 5" if is_swing else "1"

    feedback_note = ""
    for attempt in range(3):
        prompt = f"""
{profile_text}
{dir_override}

請提出 1 個**全新、與過去歷史紀錄完全不重複**的{role_desc}。
**你可以自由在 `derived_features` 裡發明 1～2 個全新衍生特徵**，再於 `pandas_expr` 中引用它們。
方向強制為{dir_zh}（`"direction": "{dir_code}"`），5 年（共約 1,217 個交易日）交易次數必須介於 **{min_trades} 次 ～ 500 次**之間。

【防過擬合與實戰結構規則】：
1. **`pandas_expr` 總條件數最多只能有 3～4 個**（1 個核心因子 ＋ 最多 2～3 個輔助濾網）。
2. 放空策略若引用盤後籌碼/選擇權，強烈建議搭配 `next_day_gap_pct > -0.35`（隔早 08:45 拒絕在跳空大開低處追空）與 `bias_ma20 < 2.5`（避開強勢軋空段）。
3. 嚴禁使用未列於下方清單的欄位（`txo_vix` 因歷史年份不足 5 年已停用，請改用 `atr3_over_atr20` 或 `txo_pc_bias20`）。

【已納入大腦的經典量化理論庫】：
{lit_context}

【已測試過的歷史策略清單（嚴禁重複）】：
{past_text}

【基礎特徵欄位（嚴禁在 derived_features 引用 next_open/next_close/fwd_/next_gap_pct/next_day_gap_pct）】：
- 期貨價格動能：ret_1d, ret_3d, gap_pct, night_ret_pct, body_pts, body_pct, range_pts, range_pct, upper_shadow_pts, lower_shadow_pts, atr3_pts, atr20_pts, atr3_over_atr20, atr5_pct
- 均線乖離與基差：bias_ma5, bias_ma20, basis_pct
- 量能倍數：vr1, vr5
- 現貨三大法人(億元)：foreign_yi, trust_yi, inst_total_yi, foreign_3d_yi
- 結算與隔早08:45開盤位置過濾（僅限 pandas_expr）：next_is_3rd_wed, next_day_gap_pct{opt_line}{breadth_line}{extra_1m_fields}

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
        if build_antipattern_memory is not None:
            prompt = build_antipattern_memory(load_history()) + "\n\n" + prompt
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
                print(f"  ↳ [{role_desc}] 第 {attempt+1} 次樣本不足（{len(trades)} 次 低於 {min_trades}）：{expr}")
                feedback_note = (
                    f"⚠️ 嚴重警告：上一次條件 `{expr}` 5年僅觸發 {len(trades)} 次（未達至少 {min_trades} 次標準）！"
                    f"這次請**直接刪除 1～2 個輔助條件（只保留 2～3 個核心條件）**，並大幅放寬數值門檻！"
                )
                continue

            use_day_open = (not use_intraday_1m) and requires_day_open_entry(expr, derived_list)
            pts_col = (
                "intraday_0915_1330_pts" if use_intraday_1m
                else (f"fwd_{hold_days}d_dayopen_pts" if use_day_open else f"fwd_{hold_days}d_pts")
            )
            trades = trades.dropna(subset=[pts_col]).sort_values("date").copy()
            if len(trades) < min_trades:
                print(f"  ↳ [{role_desc}] 第 {attempt+1} 次有效出場樣本不足（{len(trades)} 次）")
                feedback_note = f"⚠️ 有效出場樣本不足 {min_trades} 次，請直接刪掉 1～2 個過濾條件並放寬門檻。"
                continue

            sl_cap = 600.0 if is_swing else 500.0
            sl_mult = 0.8 if is_swing else 0.6
            dyn_sl = (trades["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)
            trades["net_pts"] = calc_futures_trade_pnl(
                trades, hold_days, is_long=is_long, dyn_sl_series=dyn_sl,
                use_intraday=use_intraday_1m, use_day_open=use_day_open, use_trailing=True
            )

            daily_pts = trades.set_index("date")["net_pts"]
            eff_hold = 1 if use_intraday_1m else hold_days
            max_dd_pts, worst_trade_pts, pf_val, sharpe_val, payoff_val = calc_risk_metrics(daily_pts, all_dates, hold_days=eff_hold)
            robustness_text = check_parameter_robustness(
                work_df, expr, dir_code, hold_days, is_futures=True,
                is_intraday=use_intraday_1m, use_day_open=use_day_open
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

            if use_intraday_1m:
                hold_label = "日內09:15-13:30"
            elif use_day_open:
                hold_label = f"隔日08:45進抱{hold_days}日"
            else:
                hold_label = f"15:00夜盤進抱{hold_days}日"

            if score >= 2:
                lesson_prompt = f"""
{profile_text}
台指期{dir_zh}策略「{idea['name']}」({idea['hypothesis']})，進出場週期：{hold_label}，自創特徵：{applied_feats}。
5年無未來函數實測結果：共 {trades_cnt} 次，勝率 {win_rate}%，賺賠比 {payoff_val}:1，均賺 {avg_pts:+.1f} 點，PF {pf_val}，夏普 {sharpe_val}，MDD -{max_dd_pts} 點。
請寫出一段「深度量化學習心得」（130～180字繁體中文）。
請嚴格以 JSON 格式回傳：{{"deep_lesson": "你的深度心得"}}
"""
                lesson_res = call_gemini_json(lesson_prompt)
                deep_lesson = str(lesson_res.get("deep_lesson", f"台指期{dir_zh}樣本驗證完畢，持續觀察動態ATR風控與賺賠比。")).strip()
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
                "entry_timing": "intraday_0915" if use_intraday_1m else ("day_open_0845" if use_day_open else "night_open_1500"),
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
                "avg_ret": avg_pts,
                "total_pts": total_pts,
                "max_dd": max_dd_pts,
                "worst_trade": worst_trade_pts,
                "profit_factor": pf_val,
                "sharpe": sharpe_val,
                "passed": passed,
                "tier": tier,
                "score": score,
                "tier_label": tier_label,
                "engine_ver": "v2_no_lookahead",
                "lesson": deep_lesson
            }
        except Exception as e:
            print(f"  ↳ [{role_desc}] 第 {attempt+1} 次執行錯誤：{e}｜公式：{expr}")
            feedback_note = f"⚠️ 上一次特徵或條件執行錯誤（{e}），請確保 derived_features 語法正確且只引用基礎欄位，嚴禁使用 txo_vix、day、month、weekday 等未列出欄位。"

    print(f"⚠️ [{role_desc}] 連續 3 次未產出有效策略，本日跳過。")
    return None


def evolve_existing_production_strategy(
    stock_df, futures_df, past_experiments, past_literature, profile_text, today_str, target_idx=None
):
    raw_prods = [
        x for x in past_experiments
        if x.get("tier") == "production"
        and x.get("pandas_expr")
        and x.get("engine_ver") not in ("v2_intraday_1m", "v2_special_chip")
    ]
    prod_list = []
    for p_item in raw_prods:
        p_df_check = futures_df if p_item.get("type") == "futures" else stock_df
        if p_df_check is None or p_df_check.empty:
            continue
        try:
            w_chk, _ = apply_derived_features(
                p_df_check, p_item.get("derived_features", []),
                group_col=(None if p_item.get("type") == "futures" else "code")
            )
            _ = safe_eval_condition(w_chk, str(p_item.get("pandas_expr", "")))
            prod_list.append(p_item)
        except Exception:
            continue

    if not prod_list:
        return None

    idx = (len(past_experiments) % len(prod_list)) if target_idx is None else (target_idx % len(prod_list))
    target = prod_list[idx]
    is_fut = target.get("type") == "futures"
    df = futures_df if is_fut else stock_df
    if df is None or df.empty:
        return None

    if is_fut:
        fut_candidates = [
            "ret_1d", "ret_3d", "gap_pct", "night_ret_pct", "body_pct", "range_pct",
            "upper_shadow_pts", "lower_shadow_pts", "bias_ma5", "bias_ma20", "basis_pct",
            "vr1", "vr5", "atr3_pts", "atr20_pts", "atr3_over_atr20", "atr5_pct",
            "foreign_yi", "trust_yi", "inst_total_yi", "foreign_3d_yi",
            "next_is_3rd_wed", "next_day_gap_pct",
            "txo_pc_ratio", "txo_pc_bias20", "dist_call_oi_pct", "dist_put_oi_pct",
            "tsmc_tech_div", "fin_tech_div", "tech_up_ratio", "tech_bk_ratio", "core_bk_ratio",
            "tech_foreign_yi", "fin_foreign_yi", "elec_fin_foreign_yi", "cdf_basis_diff5"
        ]
        avail_fields = ", ".join(_filter_full_coverage_cols(df, fut_candidates))
    else:
        avail_fields = (
            "ret_1d, ret_3d, ret_5d, bias_ma5, bias_ma20, bias_ma60, taiex_above_ma60, taiex_bias20, "
            "atr3_pct, atr10_pct, next_gap_pct, vr1, vr5, vr20, dist_high20, "
            "foreign_lots, trust_lots, trust_3d_lots, foreign_3d_lots, is_limit_up, prev_limit_up, "
            "upper_shadow_ratio, vol_contraction_3d"
        )

    orig_trades_hint = int(target.get("trades", 40) or 40)
    min_opt_trades = max(12, int(orig_trades_hint * 0.70))
    lit_context = "\n".join([f"- {x['title']}：{x['tw_application']}" for x in past_literature[-9:]])
    prompt = f"""
{profile_text}

請針對我們目前正在實戰的正式定案主力策略進行「擂台挑戰優化（Champion-Challenger）」：
【目標衛冕主力】：{target.get('name')}
【目前條件式】：{target.get('pandas_expr')}
【目前 5 年績效】：{target.get('trades')}筆｜勝率 {target.get('win_rate')}%｜賺賠比 {target.get('payoff_ratio')}:1｜夏普 {target.get('sharpe')}｜MDD {target.get('max_dd')}

【可用經典理論靈感】：
{lit_context}

【擂台晉級鐵律】：
1. 只能微幅排除極端誘多／誘空尾端陷阱，**至少須保留原策略 75% 以上交易筆數（至少 ≥ {min_opt_trades} 筆）**，嚴禁大砍樣本導致夏普退化！
2. 挑戰版必須在**夏普值與獲利因子 (PF) 雙雙勝過原版**才會獲准推播報告。
可用基礎欄位：{avail_fields}
【重要限制】：只能使用上方明確列出的欄位名稱（或你在 derived_features 內自行定義的新名稱），嚴禁使用 txo_vix、day、month、weekday 等未列出欄位。

請嚴格輸出單一 JSON 物件：
{{
  "opt_name": "優化版策略名稱（含原策略名與版本號，20字內）",
  "opt_theory": "引用的金融理論依據",
  "opt_rationale": "為何這個微調濾網能在保留多數樣本下剔除極端虧損陷阱（60字內）",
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
            hold_days = int(target.get("hold_days", 1 if is_fut else 5) or (1 if is_fut else 5))
            if hold_days not in (1, 3, 5):
                hold_days = 1 if is_fut else 5

            use_day_open = is_fut and requires_day_open_entry(new_expr, derived_list)
            ret_col = (f"fwd_{hold_days}d_dayopen_pts" if use_day_open else f"fwd_{hold_days}d_pts") if is_fut else f"fwd_{hold_days}d_oc"
            sub = work_df[mask].dropna(subset=[ret_col]).copy()
            if len(sub) < min_opt_trades:
                print(f"  ↳ [主力優化] 第 {attempt+1} 次樣本保留不足（{len(sub)} 筆 低於 {min_opt_trades}）：{new_expr}")
                feedback_note = f"⚠️ 上一次條件 `{new_expr}` 僅剩 {len(sub)} 筆（至少須保留 {min_opt_trades} 筆），請放寬濾網門檻，只剔除最極端 10%~20% 異常值！"
                continue

            is_short = target.get("direction") == "放空"
            all_dates = sorted(df["date"].unique().tolist())

            base_sharpe = float(target.get("sharpe", 0) or 0)
            base_pf = float(target.get("profit_factor", 1.0) or 1.0)
            base_wr = float(target.get("win_rate", 0) or 0)
            base_payoff = float(target.get("payoff_ratio", 0) or 0)
            base_cnt = orig_trades_hint
            try:
                base_work, _ = apply_derived_features(df, target.get("derived_features", []), group_col=(None if is_fut else "code"))
                base_mask = safe_eval_condition(base_work, str(target.get("pandas_expr", "")))
                base_sub = base_work[base_mask].dropna(subset=[ret_col]).copy()
                if len(base_sub) >= 10:
                    base_cnt = int(len(base_sub))
                    if is_fut:
                        b_sl = (base_sub["atr3_pts"] * 0.7).clip(lower=80.0, upper=600.0)
                        b_net = calc_futures_trade_pnl(base_sub, hold_days, is_long=(not is_short), dyn_sl_series=b_sl, use_day_open=use_day_open, use_trailing=True)
                        _, _, base_pf, base_sharpe, base_payoff = calc_risk_metrics(b_net.set_axis(base_sub["date"]), all_dates, hold_days=hold_days)
                        base_wr = round(float((b_net > 0).mean() * 100), 1)
                    else:
                        b_net = calc_stock_trade_pnl(base_sub, hold_days, direction=("short" if is_short else "long"), use_dynamic_atr=True, use_trailing=True)
                        b_daily = base_sub.assign(_n=b_net).groupby("date")["_n"].mean().sort_index() / float(hold_days)
                        _, _, base_pf, base_sharpe, base_payoff = calc_risk_metrics(b_daily, all_dates, hold_days=hold_days)
                        base_wr = round(float((b_net > 0).mean() * 100), 1)
            except Exception:
                pass

            if is_fut:
                dyn_sl = (sub["atr3_pts"] * 0.7).clip(lower=80.0, upper=600.0)
                sub["net"] = calc_futures_trade_pnl(sub, hold_days, is_long=(not is_short), dyn_sl_series=dyn_sl, use_day_open=use_day_open, use_trailing=True)
                s_series = sub.set_index("date")["net"]
                mdd, _, pf, sharpe, payoff = calc_risk_metrics(s_series, all_dates, hold_days=hold_days)
                wr = round(float((sub["net"] > 0).mean() * 100), 1)
                avg_v = round(float(sub["net"].mean()), 1)
            else:
                sub["net"] = calc_stock_trade_pnl(sub, hold_days, direction=("short" if is_short else "long"), use_dynamic_atr=True, use_trailing=True)
                daily_s = sub.groupby("date")["net"].mean().sort_index() / float(hold_days)
                mdd, _, pf, sharpe, payoff = calc_risk_metrics(daily_s, all_dates, hold_days=hold_days)
                wr = round(float((sub["net"] > 0).mean() * 100), 1)
                avg_v = round(float(sub["net"].mean()), 2)

            retention_ratio = len(sub) / max(float(base_cnt), 1.0)
            improved = bool((retention_ratio >= 0.70) and (sharpe >= base_sharpe + 0.03) and (pf >= base_pf))
            return {
                "date": today_str,
                "type": target.get("type"),
                "subtype": target.get("subtype", "主力進化優化"),
                "version": "v-opt",
                "family_id": target.get("family_id", target.get("name")),
                "target_base_name": target.get("name"),
                "name": idea["opt_name"],
                "direction": target.get("direction"),
                "hold_days": hold_days,
                "cited_theory": idea.get("opt_theory", ""),
                "hypothesis": idea.get("opt_rationale", ""),
                "condition_desc": f"基於【{target.get('name')}】新增濾網優化",
                "delta_note": f"原版({base_cnt}筆)➔挑戰({len(sub)}筆)｜夏普 {base_sharpe}➔{sharpe}｜PF {base_pf}➔{pf}｜勝率 {base_wr}%➔{wr}%｜賺賠比 {base_payoff}:1➔{payoff}:1",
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
                "passed": improved,
                "tier": "passed" if improved else "rejected_opt",
                "engine_ver": "v2_no_lookahead",
                "lesson": f"【擂台挑戰{'成功' if improved else '未過(原版衛冕)'}】針對「{target.get('name')}」套用「{idea.get('opt_theory')}」濾網，筆數 {base_cnt}->{len(sub)}，夏普 {base_sharpe}->{sharpe}，PF {base_pf}->{pf}。"
            }
        except Exception as e:
            print(f"  ↳ [主力優化] 第 {attempt+1} 次失敗：{e}")
            feedback_note = f"⚠️ 上一次公式執行錯誤（{e}）。嚴禁使用 txo_vix、day、month、weekday 等未列出欄位，只能使用上方列出的欄位名稱！"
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
    stock_res, fut_swing_res, fut_short_long_res, fut_short_short_res,
    defended_notes=None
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

    if fut_swing_res or fut_short_long_res or fut_short_short_res or defended_notes:
        f_lines = [
            f"⚡ <b>AI 策略研發實驗室日報（{today_str}｜2/2 台指期三策略篇）</b>",
            "━━━━━━━━━━━━━━━━━━"
        ]
        if fut_swing_res:
            f_lines.extend(format_futures_card(fut_swing_res, "🌊 <b>【台指期波段放空】"))
            f_lines.append("━━━━━━━━━━━━━━━━━━")
        if fut_short_long_res:
            f_lines.extend(format_futures_card(fut_short_long_res, "📈 <b>【台指期短線做多】"))
            f_lines.append("━━━━━━━━━━━━━━━━━━")
        if fut_short_short_res:
            f_lines.extend(format_futures_card(fut_short_short_res, "⚡ <b>【台指期短線放空】"))
        if defended_notes:
            f_lines.append("━━━━━━━━━━━━━━━━━━")
            f_lines.append(
                f"🛡️ <b>【主力擂台防衛紀錄】</b>今日 {len(defended_notes)} 組濾網挑戰未超越原版（{'；'.join(defended_notes)}），已收錄避雷庫、線上主力維持不變。"
            )
        send_telegram_text("\n".join(f_lines), label="每日台指期三策略日報")


def run_daily():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    print(f"🚀 啟動每日 AI 策略研發實驗室 ({today_str}｜擂台挑戰閘門＋日內1m觸損校準＋動態ATR遞推)...")
    profile_text = load_researcher_profile()
    history = load_history()
    past_experiments = history.get("experiments", [])
    past_literature = history.get("literature", [])
    past_titles = [f"{x.get('type')}/{x.get('subtype', '')}: {x.get('name')} ({x.get('pandas_expr')})" for x in past_experiments]

    new_lit = study_classic_literature(past_literature, profile_text)
    for item in new_lit:
        item["date"] = today_str
        past_literature.append(item)
    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["literature"] = past_literature
    save_history(history)
    print(f"📖 [1/4 經典文獻] 完成研讀 {len(new_lit)} 則新經典量化文獻（累計 {len(history['literature'])} 篇）")
    time.sleep(3)

    universe = get_stock_universe()
    stock_df = build_stock_dataset(universe, start_5y, today_str)
    stock_res = None
    if not stock_df.empty:
        try:
            stock_res = design_and_backtest_stock(stock_df, past_titles, history["literature"], profile_text)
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

    futures_df, has_1m = build_futures_dataset(start_5y, today_str)
    fut_swing_res = None
    fut_short_long_res = None
    fut_short_short_res = None
    if not futures_df.empty:
        for key, mode, direction, label in [
            ("swing", "swing", "short", "台指期波段放空"),
            ("short_long", "short_term", "long", "台指期短線做多"),
            ("short_short", "short_term", "short", "台指期短線放空"),
        ]:
            try:
                res = design_and_backtest_futures(
                    futures_df, past_titles, history["literature"], profile_text,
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

    eligible_prods = [
        x for x in past_experiments
        if x.get("tier") == "production"
        and x.get("pandas_expr")
        and x.get("engine_ver") not in ("v2_intraday_1m", "v2_special_chip")
    ]
    base_opt_idx = len(past_experiments)
    opt_targets = min(2, len(eligible_prods))
    defended_notes = []
    for k in range(opt_targets):
        opt_res = evolve_existing_production_strategy(
            stock_df, futures_df, past_experiments, history["literature"], profile_text, today_str,
            target_idx=base_opt_idx + k
        )
        if opt_res:
            past_experiments.append(opt_res)
            history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
            history["experiments"] = past_experiments
            save_history(history)
            print(f"🧬 [4/4 現有主力擂台挑戰 {k+1}/{opt_targets}] {opt_res['name']} | passed={opt_res['passed']} | {opt_res['delta_note']}")
            if opt_res.get("passed"):
                feat_line = f"\n🧬 自創特徵：<code>{'；'.join(opt_res['derived_features'])}</code>" if opt_res.get("derived_features") else ""
                send_telegram_text(
                    f"🧬 <b>【主力擂台挑戰成功！進化優化報告 {k+1}/{opt_targets}】</b>（{today_str}）\n"
                    f"🎯 升級標的：<b>{opt_res['name']}</b>\n"
                    f"🏛️ 融入理論：{opt_res['cited_theory']}\n"
                    f"💡 改進邏輯：{opt_res['hypothesis']}{feat_line}\n"
                    f"📊 5年對比：<b>{opt_res['delta_note']}</b>\n"
                    f"🔍 新條件式：<code>{opt_res['pandas_expr']}</code>",
                    label=f"主力擂台挑戰成功({k+1}/{opt_targets})"
                )
                time.sleep(2)
            else:
                base_nm = opt_res.get("target_base_name") or opt_res["name"]
                defended_notes.append(f"{base_nm}衛冕[挑戰夏普{opt_res['sharpe']}]")

    if new_lit or stock_res or fut_swing_res or fut_short_long_res or fut_short_short_res or defended_notes:
        send_daily_report(
            today_str, len(past_experiments), len(history["literature"]),
            new_lit, stock_res, fut_swing_res, fut_short_long_res, fut_short_short_res,
            defended_notes=defended_notes
        )


def run_weekly():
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

    passed_list = [x for x in new_exps if x.get("tier") in ("passed", "candidate")]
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
        f"• 新測試策略：<b>{len(new_exps)}</b> 組（✅ 潛力候補 <b>{len(passed_list)}</b>｜🔍 待評估 <b>{len(review_list)}</b>｜❌ 淘汰 {rejected_cnt}）",
        f"• 主力擂台挑戰：<b>{len(opt_exps)}</b> 組（挑戰成功超越原版：<b>{len(opt_improved)}</b> 組）",
        f"• 新研讀經典理論：<b>{len(week_lits)}</b> 篇",
    ]

    if top_picks:
        lines.append("━━━━━━━━━━━━━━━━━━")
        lines.append("<b>🌟 本週精選潛力策略（Top 依達標數／夏普排序）</b>")
        for idx, s in enumerate(top_picks, 1):
            is_fut = s.get("type") == "futures"
            avg_txt = f"均 {s.get('avg_pts', 0):+.1f} 點" if is_fut else f"均 {s.get('avg_ret', 0):+.2f}%"
            icon = "✅" if s.get("tier") in ("passed", "candidate") else "🔍"
            lines.append(
                f"{idx}. {icon} <b>{s.get('name', '')}</b>（{s.get('subtype', '')}・{s.get('direction', '')}）\n"
                f"   └ {s.get('trades', 0)}筆｜勝率 <b>{s.get('win_rate', 0)}%</b>｜賺賠比 <b>{s.get('payoff_ratio', '-')}:1</b>｜夏普 <b>{s.get('sharpe', 0)}</b>｜{avg_txt}"
            )
    else:
        lines.append("━━━━━━━━━━━━━━━━━━")
        lines.append("ℹ️ 本週暫無達標或待評估的新策略，已全數紀錄供後續因子避雷。")

    if opt_improved:
        lines.append("━━━━━━━━━━━━━━━━━━")
        lines.append("<b>🧬 本週主力擂台挑戰成功清單</b>")
        for idx, o in enumerate(opt_improved, 1):
            lines.append(f"{idx}. <b>{o.get('name', '')}</b>\n   └ {o.get('delta_note', '')}")

    if week_lits:
        lines.append("━━━━━━━━━━━━━━━━━━")
        lines.append("<b>📖 本週新增經典理論清單</b>")
        for item in week_lits[-10:]:
            lines.append(f"• {item.get('title', '')}")

    send_telegram_text("\n".join(lines), label="每週精選週報")
    print(f"📊 週報統計完成（{cutoff_str} ~ {today_str}）：新策略 {len(new_exps)}、優化 {len(opt_exps)}、文獻 {len(week_lits)}")


def run_audit(keyword=""):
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
        eff_hold = max(hold_days, 1)
        use_day_open = (not use_intraday) and requires_day_open_entry(expr, derived_list)
        pts_col = (
            "intraday_0915_1330_pts" if use_intraday
            else (f"fwd_{eff_hold}d_dayopen_pts" if use_day_open else f"fwd_{eff_hold}d_pts")
        )
        entry_note = "09:16日內進場" if use_intraday else ("隔日08:45日盤開盤進場" if use_day_open else "15:00夜盤開盤進場")
        print(f"⏱️ 進場基準：{entry_note}（抱 {eff_hold} 日）")

        work_df, _ = apply_derived_features(df, derived_list, group_col=None)
        mask = safe_eval_condition(work_df, expr)
        trades = work_df[mask].dropna(subset=[pts_col]).sort_values("date").copy()
        if trades.empty:
            print("⚠️ 符合條件之交易筆數為 0。")
            return

        is_swing = eff_hold in (3, 5)
        sl_cap = 600.0 if is_swing else 500.0
        sl_mult = 0.8 if is_swing else 0.6
        dyn_sl = (trades["atr3_pts"] * sl_mult).clip(lower=80.0, upper=sl_cap)
        trades["net_pnl"] = calc_futures_trade_pnl(
            trades, eff_hold, is_long=(not is_short), dyn_sl_series=dyn_sl,
            use_intraday=use_intraday, use_day_open=use_day_open, use_trailing=True
        ).round(1)
        unit = "點"
    else:
        universe = get_stock_universe()
        df = build_stock_dataset(universe, start_5y, today_str)
        if df.empty:
            print("⚠️ 無法建立個股資料集。")
            return
        eff_hold = max(hold_days, 1)
        ret_col = f"fwd_{eff_hold}d_oc"
        work_df, _ = apply_derived_features(df, derived_list, group_col="code")
        mask = safe_eval_condition(work_df, expr)
        trades = work_df[mask].dropna(subset=[ret_col]).sort_values(["date", "code"]).copy()
        if trades.empty:
            print("⚠️ 符合條件之交易筆數為 0。")
            return

        trades["net_pnl"] = calc_stock_trade_pnl(
            trades, eff_hold, direction=("short" if is_short else "long"),
            use_dynamic_atr=True, use_trailing=True
        ).round(2)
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

    print("\n📊 === 年度績效拆解（動態ATR＋保守逐日停利停損） ===")
    for yr, grp in trades.groupby("year"):
        wr = float((grp["net_pnl"] > 0).mean() * 100)
        tot = float(grp["net_pnl"].sum())
        avg = float(grp["net_pnl"].mean())
        print(f"  {yr}：{len(grp):>3} 筆｜勝率 {wr:>5.1f}%｜均 {avg:>+6.1f}{unit}｜合計 {tot:>+8.1f}{unit}")

    print(f"\n📌 總計：{len(trades)} 筆｜最大連續虧損：{max_lose_streak} 次｜最差單筆：{trades['net_pnl'].min():+.1f}{unit}｜最佳單筆：{trades['net_pnl'].max():+.1f}{unit}")

    keep_cols = [c for c in ["date", "code", "close", "next_day_open", "next_day_gap_pct", "atr3_pts", "txo_pc_ratio", "txo_pc_bias20", "foreign_yi", "inst_total_yi", "net_pnl"] if c in trades.columns]
    os.makedirs("data", exist_ok=True)
    out_csv = "data/audit_trade_log.csv"
    trades[keep_cols].to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n💾 完整逐筆明細已匯出：{out_csv}")

    print("\n📝 === 最近 15 筆交易明細 ===")
    print(trades[keep_cols].tail(15).to_string(index=False))


def run_retest():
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
            "label": "V1 基準（08:45盲空：pc_decay<0 & foreign<-50）",
            "expr": "(pc_decay < 0.0) & (foreign_yi < -50) & (night_ret_pct < 0.4) & (bias_ma20 > -3.5)",
            "hold_days": 1
        },
        {
            "label": "V1-AntiChase（拒追大開低 next_day_gap>-0.35 ＋ 強多禁空 bias20<2.5）",
            "expr": "(pc_decay < 0.0) & (foreign_yi < -50) & (bias_ma20 > -3.5) & (bias_ma20 < 2.5) & (next_day_gap_pct > -0.35)",
            "hold_days": 1
        },
        {
            "label": "V1-OpenHigh（誘多開高空 next_day_gap>=0.15 ＋ 外資賣超<-50）",
            "expr": "(pc_decay < 0.0) & (foreign_yi < -50) & (bias_ma20 < 2.5) & (next_day_gap_pct >= 0.15)",
            "hold_days": 1
        },
        {
            "label": "S7 實盤校正基準（法人<-100億 & 正價差>0.25% & P/C乖離<0）",
            "expr": "(inst_total_yi < -100) & (basis_pct > 0.25) & (txo_pc_bias20 < 0)",
            "hold_days": 1
        },
        {
            "label": "S7-AntiChase（S7 ＋ 拒追大開低 next_day_gap>-0.35）",
            "expr": "(inst_total_yi < -100) & (basis_pct > 0.25) & (txo_pc_bias20 < 0) & (next_day_gap_pct > -0.35)",
            "hold_days": 1
        }
    ]

    report_lines = [
        f"🔬 <b>【台指期日線空方・防追大開低＋強多禁空對比實驗】</b>（{today_str}）",
        "⏱️ 統一隔日 08:45 日盤開盤進場｜ATR 動態停損｜零未來函數",
        "━━━━━━━━━━━━━━━━━━"
    ]

    for v in variants:
        print(f"\n========================================\n🧪 {v['label']}\n條件：{v['expr']}")
        pts_col = f"fwd_{v['hold_days']}d_dayopen_pts"
        mask = safe_eval_condition(work_df, v["expr"])
        sub = work_df[mask].dropna(subset=[pts_col]).sort_values("date").copy()
        if sub.empty:
            print("  ⚠️ 無觸發交易")
            continue

        dyn_sl = (sub["atr3_pts"] * 0.6).clip(lower=80.0, upper=500.0)
        sub["net_pts"] = calc_futures_trade_pnl(
            sub, v["hold_days"], is_long=False, dyn_sl_series=dyn_sl,
            use_intraday=False, use_day_open=True, use_trailing=True
        )
        sub["year"] = sub["date"].astype(str).str.slice(0, 4)

        daily_pts = sub.set_index("date")["net_pts"]
        mdd, _, pf, sharpe, payoff = calc_risk_metrics(daily_pts, all_dates, hold_days=v["hold_days"])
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
            if yr in ("2024", "2025", "2026"):
                yr_summaries.append(f"{yr}: {len(grp)}筆/{y_tot:+}點")

        report_lines.append(
            f"• <b>{v['label']}</b>\n"
            f"  └ 5年 {len(sub)}次｜勝率 <b>{wr}%</b>｜賺賠比 <b>{payoff}:1</b>｜均 <b>{avg_pts:+.1f}點</b>｜PF <b>{pf}</b>｜夏普 <b>{sharpe}</b>｜MDD -{mdd_pts}點\n"
            f"  └ 近三年：{'｜'.join(yr_summaries)}"
        )

    send_telegram_text("\n".join(report_lines), label="台指空方防追大開低對比實驗")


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
