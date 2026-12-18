import os
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np

CACHE_PATH = "data/stock_5y_cache.parquet"
OUT_CSV_PATH = "data/s1_diagnosis_detail.csv"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

COST_PCT = 0.25       # 來回交易成本 0.25%
STOP_LOSS_PCT = -4.0  # S1 固定停損 -4.0%
ALLOC_NTD = 200_000   # 對照原本滿倉 20 萬的單筆損益金額


def sfloat(v, default=0.0):
    try:
        val = float(v)
        return default if np.isnan(val) else val
    except Exception:
        return default


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=20)
    except Exception as e:
        print(f"⚠️ Telegram 發送異常: {e}")


def calc_pf(rets):
    gains = rets[rets > 0].sum()
    losses = abs(rets[rets < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return round(float(gains / losses), 2)


def diagnose_s1():
    if not os.path.exists(CACHE_PATH):
        print(f"❌ 找不到 {CACHE_PATH}，無法執行 S1 體檢。")
        return

    df = pd.read_parquet(CACHE_PATH)
    if df.empty:
        print(f"❌ {CACHE_PATH} 是空的。")
        return

    id_col = "code" if "code" in df.columns else ("stock_id" if "stock_id" in df.columns else None)
    if not id_col or "date" not in df.columns:
        print(f"❌ 缺少必要欄位，實際欄位：{list(df.columns)}")
        return

    # 確保數值型態與排序
    for col in ["open", "max", "min", "close"]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)
    df["date"] = df["date"].astype(str)
    df = df[df["close"] > 0].sort_values([id_col, "date"]).reset_index(drop=True)

    # 補齊基礎技術指標（若 cache 內已存在則直接使用）
    g = df.groupby(id_col)
    if "vol_lots" not in df.columns:
        if "Trading_Volume" in df.columns:
            df["vol_lots"] = df["Trading_Volume"].apply(sfloat) / 1000.0
        else:
            df["vol_lots"] = 0.0
    else:
        df["vol_lots"] = df["vol_lots"].apply(sfloat)

    if "prev_close" not in df.columns:
        df["prev_close"] = g["close"].shift(1)
    if "ret_1d" not in df.columns:
        df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"] * 100.0
    if "range_pct" not in df.columns:
        df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"] * 100.0
    if "atr10_pct" not in df.columns:
        df["atr10_pct"] = g["range_pct"].transform(lambda s: s.rolling(10).mean())
    if "vr1" not in df.columns:
        prev_vol = g["vol_lots"].shift(1).replace(0, np.nan)
        df["vr1"] = df["vol_lots"] / prev_vol

    # 黑K上影誘多訊號（相容 cache 欄位；若無 isBlackKPrime 則用經典黑K條件代理）
    if "isBlackKPrime" in df.columns:
        df["sig_s1"] = df["isBlackKPrime"].fillna(False).astype(bool)
    else:
        body_red = df["close"] < df["open"]
        upper_shadow = (df["max"] - df[["open", "close"]].max(axis=1)) / df["prev_close"] * 100.0
        prev_gain = g["ret_1d"].shift(1).fillna(0.0)
        df["sig_s1"] = body_red & (upper_shadow >= 2.0) & (prev_gain >= 2.0) & (df["vr1"] <= 0.90)

    # 對齊 T+1（隔日進場做空，抱 1 日）
    df["next_date"] = g["date"].shift(-1)
    df["next_open"] = g["open"].shift(-1)
    df["next_high"] = g["max"].shift(-1)
    df["next_close"] = g["close"].shift(-1)
    df["next_vr1"] = g["vr1"].shift(-1)

    sig = df[df["sig_s1"] & df["next_open"].notna() & (df["next_open"] > 0)].copy()
    sig["gap_pct"] = (sig["next_open"] - sig["close"]) / sig["close"] * 100.0

    # S1 實盤進場確認：明早跳空 0.5% ~ 5.5% 且量縮 <= 0.85x
    trades = sig[(sig["gap_pct"] >= 0.5) & (sig["gap_pct"] <= 5.5) & (sig["next_vr1"] <= 0.85)].copy()
    if trades.empty:
        print("⚠️ 條件篩選後無符合交易，請確認 cache 是否包含 isBlackKPrime 或成交量欄位。")
        return

    # 放空損益模擬（盤中最高觸及停損價則以停損價出場，否則收盤回補）
    worst_short_ret = (trades["next_open"] - trades["next_high"]) / trades["next_open"] * 100.0
    close_short_ret = (trades["next_open"] - trades["next_close"]) / trades["next_open"] * 100.0
    trades["hit_sl"] = worst_short_ret <= STOP_LOSS_PCT
    trades["raw_ret_pct"] = np.where(trades["hit_sl"], STOP_LOSS_PCT, close_short_ret)
    trades["net_ret_pct"] = trades["raw_ret_pct"] - COST_PCT
    trades["pnl_ntd"] = trades["net_ret_pct"] / 100.0 * ALLOC_NTD
    trades["month"] = trades["next_date"].str.slice(0, 7)

    # 切分近 1 年
    max_dt = datetime.strptime(trades["next_date"].max(), "%Y-%m-%d")
    cutoff_1y = (max_dt - timedelta(days=365)).strftime("%Y-%m-%d")
    t_1y = trades[trades["next_date"] >= cutoff_1y].copy()

    def stats_line(sub, label):
        if sub.empty:
            return f"• {label}：0 筆"
        wr = (sub["net_ret_pct"] > 0).mean() * 100.0
        pf = calc_pf(sub["net_ret_pct"])
        tot = sub["pnl_ntd"].sum()
        sl_rate = sub["hit_sl"].mean() * 100.0
        return f"• {label}：<b>{len(sub)}筆</b>｜勝率 {wr:.1f}%｜PF <b>{pf}</b>｜停損率 {sl_rate:.1f}%｜損益 <b>{tot:+,.0f}元</b>"

    # 依特徵分箱體檢（全樣本 & 近 1 年）
    trades["gap_bin"] = pd.cut(trades["gap_pct"], bins=[0.5, 1.5, 3.0, 5.5], include_lowest=True)
    trades["atr_bin"] = pd.cut(trades["atr10_pct"], bins=[0, 3.0, 4.5, 6.0, 100.0], include_lowest=True)
    trades["vr_bin"] = pd.cut(trades["next_vr1"], bins=[0, 0.5, 0.7, 0.85], include_lowest=True)

    os.makedirs(os.path.dirname(OUT_CSV_PATH), exist_ok=True)
    trades.sort_values("next_date", ascending=False).to_csv(OUT_CSV_PATH, index=False, encoding="utf-8-sig")

    lines = [
        f"🔬 <b>【S1 隔日打黑K v5.0・虧損體檢報告】</b>（截至 {max_dt.strftime('%Y-%m-%d')}）",
        "━━━━━━━━━━━━━━━━━━",
        stats_line(trades, "全樣本（5年）"),
        stats_line(t_1y, "近 1 年"),
        "━━━━━━━━━━━━━━━━━━",
        "<b>📅 近 1 年逐月損益：</b>"
    ]

    if not t_1y.empty:
        m_grp = t_1y.groupby("month").agg(
            cnt=("net_ret_pct", "count"),
            wr=("net_ret_pct", lambda s: (s > 0).mean() * 100.0),
            ntd=("pnl_ntd", "sum")
        )
        for m, r in m_grp.iterrows():
            lines.append(f"  {m}：{int(r['cnt'])}筆｜勝率 {r['wr']:.0f}%｜<b>{r['ntd']:+,.0f}元</b>")

    lines.append("━━━━━━━━━━━━━━━━━━")
    lines.append("<b>📊 ATR10 波動率分箱（全樣本）：</b>")
    for b, sub in trades.groupby("atr_bin", observed=False):
        if len(sub) > 0:
            lines.append(f"  {b}：{len(sub)}筆｜勝率 {(sub['net_ret_pct']>0).mean()*100:.1f}%｜PF {calc_pf(sub['net_ret_pct'])}｜{sub['pnl_ntd'].sum():+,.0f}元")

    lines.append("<b>📊 隔日跳空幅度分箱（全樣本）：</b>")
    for b, sub in trades.groupby("gap_bin", observed=False):
        if len(sub) > 0:
            lines.append(f"  {b}：{len(sub)}筆｜勝率 {(sub['net_ret_pct']>0).mean()*100:.1f}%｜PF {calc_pf(sub['net_ret_pct'])}｜{sub['pnl_ntd'].sum():+,.0f}元")

    lines.append("━━━━━━━━━━━━━━━━━━")
    lines.append("<b>💥 近 1 年最差 5 筆明細：</b>")
    if not t_1y.empty:
        worst5 = t_1y.sort_values("net_ret_pct").head(5)
        for _, r in worst5.iterrows():
            sl_tag = " [停損]" if r["hit_sl"] else ""
            lines.append(f"  {r['next_date']} {r[id_col]}｜跳空{r['gap_pct']:+.1f}%｜ATR10={r['atr10_pct']:.1f}%｜<b>{r['net_ret_pct']:+.2f}%</b>{sl_tag}")

    # 新增：2026-11 全部交易明細
    nov = trades[trades["month"] == "2026-11"].sort_values("next_date")
    lines.append("━━━━━━━━━━━━━━━━━━")
    lines.append(f"<b>🔍 2026-11 全部明細（共 {len(nov)} 筆）：</b>")
    if not nov.empty:
        for _, r in nov.iterrows():
            sl_tag = " [停損]" if r["hit_sl"] else ""
            lines.append(
                f"  {r['next_date']} {r[id_col]}｜跳空{r['gap_pct']:+.1f}%｜ATR10={r['atr10_pct']:.1f}%｜量比{r['next_vr1']:.2f}｜<b>{r['net_ret_pct']:+.2f}%</b>{sl_tag}"
            )
    else:
        lines.append("  （無資料）")

    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)

    print("\n=== 2026-11 全部明細（表格） ===")
    print(nov[["next_date", id_col, "gap_pct", "atr10_pct", "next_vr1", "net_ret_pct", "hit_sl"]].to_string(index=False))
    print(f"\n✅ 完整明細已存檔：{OUT_CSV_PATH}")


if __name__ == "__main__":
    diagnose_s1()
