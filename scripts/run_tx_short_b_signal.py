import os
import re
import json
import warnings
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

from daily_alpha_lab import (
    INTERNAL_HISTORY_PATH,
    fetch_finmind,
    sfloat,
    apply_derived_features,
    safe_eval_condition,
)

warnings.filterwarnings("ignore")

TARGET_KEYWORD = "限價簿斷層開高誘多短空"
SIGNAL_LOG_PATH = "data/tx_short_b_signals_log.csv"
OUT_JSON_PATH = "public/tx_short_b_latest.json"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()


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


def load_strategy_b():
    if not os.path.exists(INTERNAL_HISTORY_PATH):
        raise FileNotFoundError(f"找不到 {INTERNAL_HISTORY_PATH}")
    with open(INTERNAL_HISTORY_PATH, "r", encoding="utf-8") as f:
        exps = json.load(f).get("experiments", [])
    for exp in reversed(exps):
        if TARGET_KEYWORD in str(exp.get("name", "")) and exp.get("pandas_expr"):
            return exp
    raise ValueError(f"在 {INTERNAL_HISTORY_PATH} 中找不到策略：{TARGET_KEYWORD}")


def extract_used_columns(expr, df_columns):
    tokens = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", expr))
    return sorted(c for c in df_columns if c in tokens)


def build_latest_futures_features(start_date, end_date):
    """與 daily_alpha_lab.py 同口徑，但保留最新交易日（不 drop next_open）"""
    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
    if tx_raw.empty:
        return pd.DataFrame()

    for col in ["open", "max", "min", "close", "volume"]:
        if col in tx_raw.columns:
            tx_raw[col] = tx_raw[col].apply(sfloat)
    tx_raw = tx_raw[tx_raw["close"] > 0].copy()

    if "trading_session" in tx_raw.columns:
        day_df = (
            tx_raw[tx_raw["trading_session"] == "position"]
            .sort_values(["date", "volume"], ascending=[True, False])
            .drop_duplicates("date", keep="first")
        )
        night_df = (
            tx_raw[tx_raw["trading_session"] == "after_market"]
            .sort_values(["date", "volume"], ascending=[True, False])
            .drop_duplicates("date", keep="first")
        )
    else:
        day_df = tx_raw.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date", keep="first")
        night_df = pd.DataFrame()

    day_df = day_df.sort_values("date").reset_index(drop=True)
    night_map = night_df.set_index("date")[["open", "max", "min", "close"]].to_dict("index") if not night_df.empty else {}

    rows = []
    dates_list = day_df["date"].tolist()
    for idx, row in day_df.iterrows():
        d_str = str(row["date"])
        prev_d_str = str(dates_list[idx - 1]) if idx > 0 else ""
        n_bar = night_map.get(prev_d_str)

        rows.append({
            "date": d_str,
            "open": n_bar["open"] if n_bar and n_bar["open"] > 0 else row["open"],
            "max": max(row["max"], n_bar["max"]) if n_bar and n_bar["max"] > 0 else row["max"],
            "min": min(row["min"], n_bar["min"]) if n_bar and n_bar["min"] > 0 else row["min"],
            "close": row["close"],
            "day_open": row["open"],
            "day_close": row["close"],
            "night_close": n_bar["close"] if n_bar else row["open"],
            "volume": row["volume"],
        })

    df = pd.DataFrame(rows)

    inst_df = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_date)
    if not inst_df.empty:
        inst_df["diff_yi"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1e8
        f_map = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum()
        t_map = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["diff_yi"].sum()
        tot_map = inst_df.groupby("date")["diff_yi"].sum()
        df["foreign_yi"] = df["date"].map(f_map).fillna(0.0)
        df["trust_yi"] = df["date"].map(t_map).fillna(0.0)
        df["inst_total_yi"] = df["date"].map(tot_map).fillna(0.0)
    else:
        df["foreign_yi"] = 0.0
        df["trust_yi"] = 0.0
        df["inst_total_yi"] = 0.0

    taiex = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=start_date, end_date=end_date)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        taiex = taiex.sort_values("date").drop_duplicates("date")
        df = df.merge(taiex[["date", "idx_c"]], on="date", how="left")
        df["basis_pct"] = ((df["close"] - df["idx_c"]) / df["idx_c"] * 100.0).round(3)
    else:
        df["basis_pct"] = 0.0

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

    # 預設佔位欄位，供安全評估函數替換網格掃描用
    df["next_gap_pct"] = np.nan
    return df.dropna(subset=["ma20"]).reset_index(drop=True)


def find_trigger_gap_range(latest_row_df, expr):
    """將 next_gap_pct 依 -2.0% ~ +2.0% (間距 0.05%) 代入原公式，找出觸發區間"""
    if "next_gap_pct" not in expr:
        triggered = bool(safe_eval_condition(latest_row_df, expr).iloc[0])
        return triggered, None, None

    grid = np.round(np.arange(-2.0, 2.01, 0.05), 2)
    probe = pd.concat([latest_row_df] * len(grid), ignore_index=True)
    probe["next_gap_pct"] = grid
    hits = grid[safe_eval_condition(probe, expr).values]
    if len(hits) == 0:
        return False, None, None
    return True, float(hits.min()), float(hits.max())


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=180)).strftime("%Y-%m-%d")

    exp = load_strategy_b()
    expr = exp["pandas_expr"]
    derived = exp.get("derived_features", [])

    df = build_latest_futures_features(start_str, today_str)
    if df.empty:
        raise ValueError("無法取得台指期最新日線資料")

    work_df, _ = apply_derived_features(df, derived, group_col=None)
    used_cols = extract_used_columns(expr, work_df.columns)
    latest = work_df.iloc[[-1]].copy()
    sig_date = str(latest["date"].iloc[0])
    close_px = float(latest["close"].iloc[0])
    atr3_pts = float(latest["atr3_pts"].iloc[0])
    dyn_sl_pts = round(float(np.clip(atr3_pts * 0.6, 80.0, 500.0)), 0)

    is_ready, gap_lo, gap_hi = find_trigger_gap_range(latest, expr)
    px_lo = round(close_px * (1.0 + gap_lo / 100.0), 0) if gap_lo is not None else None
    px_hi = round(close_px * (1.0 + gap_hi / 100.0), 0) if gap_hi is not None else None

    feat_snapshot = {c: (round(float(latest[c].iloc[0]), 3) if pd.notna(latest[c].iloc[0]) else None) for c in used_cols if c != "next_gap_pct"}

    print(f"🔎 策略 B 實際引用欄位：{used_cols}")
    print(f"🧾 原始條件式：{expr}")

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "signal_date": sig_date,
        "strategy_name": exp["name"],
        "pandas_expr": expr,
        "used_columns": used_cols,
        "close": round(close_px, 0),
        "atr3_pts": round(atr3_pts, 0),
        "dyn_sl_pts": int(dyn_sl_pts),
        "t_day_ready": is_ready,
        "trigger_gap_min_pct": gap_lo,
        "trigger_gap_max_pct": gap_hi,
        "trigger_price_min": int(px_lo) if px_lo is not None else None,
        "trigger_price_max": int(px_hi) if px_hi is not None else None,
        "features": feat_snapshot,
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    os.makedirs(os.path.dirname(SIGNAL_LOG_PATH), exist_ok=True)
    log_row = {
        "signal_date": sig_date,
        "close": round(close_px, 0),
        "t_day_ready": is_ready,
        "gap_range": f"{gap_lo:+.2f}%~{gap_hi:+.2f}%" if gap_lo is not None else "",
        "px_range": f"{int(px_lo)}~{int(px_hi)}" if px_lo is not None else "",
        "dyn_sl_pts": int(dyn_sl_pts),
        "foreign_yi": feat_snapshot.get("foreign_yi"),
        "night_ret_pct": feat_snapshot.get("night_ret_pct"),
        "range_pct": feat_snapshot.get("range_pct"),
    }
    if os.path.exists(SIGNAL_LOG_PATH):
        log_df = pd.read_csv(SIGNAL_LOG_PATH)
        if sig_date not in set(log_df["signal_date"].astype(str)):
            log_df = pd.concat([log_df, pd.DataFrame([log_row])], ignore_index=True)
            log_df.to_csv(SIGNAL_LOG_PATH, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame([log_row]).to_csv(SIGNAL_LOG_PATH, index=False, encoding="utf-8-sig")

    feat_lines = "｜".join(f"{k}={v}" for k, v in feat_snapshot.items())
    if is_ready:
        gap_text = (
            f"<code>{gap_lo:+.2f}% ~ {gap_hi:+.2f}%</code>（約 <b>{int(px_lo)} ~ {int(px_hi)}</b> 點）"
            if gap_lo is not None
            else "無開盤跳空限制，可依規則進場"
        )
        status_block = (
            f"🚨 <b>明日空方警戒：T 日條件已達標！</b>\n"
            f"• 觸發開盤區間：{gap_text}\n"
            f"• 動態 ATR 停損上限：<b>-{int(dyn_sl_pts)} 點</b>（ATR3={round(atr3_pts, 0):.0f} 點 × 0.6）"
        )
    else:
        status_block = "⚪ 今日未觸發（維持空手觀望，不硬空）"

    msg = "\n".join([
        f"⚡ <b>【策略 B 盤後訊號｜限價簿斷層開高誘多短空】</b>（{sig_date}）",
        f"📏 收盤：{round(close_px, 0):.0f}｜持有：日夜盤 1 日",
        "━━━━━━━━━━━━━━━━━━",
        status_block,
        "━━━━━━━━━━━━━━━━━━",
        f"📊 當日特徵：{feat_lines}",
        f"🧬 引用欄位：<code>{', '.join(used_cols)}</code>",
    ])
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
