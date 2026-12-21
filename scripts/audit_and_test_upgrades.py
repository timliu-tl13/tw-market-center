import os
import sys
from glob import glob
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import calc_risk_metrics, send_telegram_text

STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"


def load_clean_5m_stock_data():
    files = sorted(glob(os.path.join(STOCK_5M_MONTHLY_DIR, "*.parquet"))) + sorted(glob(os.path.join(STOCK_5M_DAILY_DIR, "*.parquet")))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(fp) for fp in files], ignore_index=True)
    df["code"] = df["code"].astype(str).str.strip()
    df = df[(df["code"].str.len() == 4) & df["code"].str.isdigit() & (~df["code"].str.startswith(("00", "28", "58", "60")))].copy()
    df = df.drop_duplicates(subset=["code", "date", "time"], keep="last").sort_values(["code", "date", "time"]).reset_index(drop=True)
    return df


def run_s2_deep_stress_test():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    df = load_clean_5m_stock_data()
    if df.empty:
        print("⚠️ 找不到 data/stock_5m 快取資料。")
        return

    all_dates = sorted(df["date"].unique().tolist())

    # 1. 計算每日個股日K與「全市場當日紅黑K環境」（用來拆解大盤順風日 vs 逆風日）
    daily = df.groupby(["code", "date"], as_index=False).agg(
        d_open=("open", "first"), d_close=("close", "last"), d_vol=("volume", "sum")
    ).sort_values(["code", "date"]).reset_index(drop=True)
    daily["day_oc_ret"] = (daily["d_close"] - daily["d_open"]) / daily["d_open"] * 100.0
    daily["is_red"] = (daily["d_close"] > daily["d_open"]).astype(float)

    mkt_env = daily.groupby("date", as_index=False).agg(
        mkt_oc_ret=("day_oc_ret", "mean"),
        mkt_red_ratio=("is_red", "mean")
    )
    bull_dates = set(mkt_env[mkt_env["mkt_oc_ret"] > 0.0]["date"].tolist())
    bear_dates = set(mkt_env[mkt_env["mkt_oc_ret"] <= 0.0]["date"].tolist())

    daily["prev_c"] = daily.groupby("code")["d_close"].shift(1)
    daily["prev2_c"] = daily.groupby("code")["d_close"].shift(2)
    daily["prev_vol"] = daily.groupby("code")["d_vol"].shift(1)
    daily["prev_ret"] = (daily["prev_c"] - daily["prev2_c"]) / daily["prev2_c"] * 100.0
    daily["prev_amt"] = daily["prev_c"] * daily["prev_vol"]
    liquid = daily[(daily["prev_c"] >= 15.0) & (daily["prev_amt"] >= 8e7) & (daily["prev_vol"] > 0)].copy()

    df["tp_v"] = ((df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3.0) * df["volume"].astype(float)

    def _build_snap(cutoff_time):
        s = df[df["time"] <= cutoff_time].groupby(["code", "date"], as_index=False).agg(
            op0900=("open", "first"), hi_s=("high", "max"), lo_s=("low", "min"),
            cl_s=("close", "last"), vol_s=("volume", "sum"), pv_s=("tp_v", "sum")
        )
        s["vwap_s"] = s["pv_s"] / s["vol_s"].replace(0, np.nan)
        m = liquid.merge(s, on=["code", "date"], how="inner")
        m["gap_pct"] = (m["op0900"] - m["prev_c"]) / m["prev_c"] * 100.0
        m["vol_share"] = m["vol_s"] / m["prev_vol"]
        return m

    m10 = _build_snap("09:05")  # 09:10:00 已知完整前2根5分K
    m15 = _build_snap("09:10")  # 09:15:00 已知完整前3根5分K

    def _sim(cand_df, entry_t, exit_t="13:20", max_picks=3, cost_pct=0.30):
        if cand_df.empty:
            return pd.DataFrame()
        picked = cand_df.sort_values(["date", "vol_share"], ascending=[True, False]).groupby("date").head(max_picks).copy()
        picked["cd_key"] = picked["code"] + "_" + picked["date"]
        key_set = set(picked["cd_key"].tolist())

        sub_5m = df[(df["date"].isin(picked["date"].unique())) & (df["code"].isin(picked["code"].unique()))].copy()
        sub_5m["cd_key"] = sub_5m["code"] + "_" + sub_5m["date"]
        sub_5m = sub_5m[sub_5m["cd_key"].isin(key_set) & (sub_5m["time"] >= entry_t) & (sub_5m["time"] <= exit_t)]
        bar_groups = {k: g for k, g in sub_5m.groupby("cd_key", sort=False)}

        rows = []
        for _, r in picked.iterrows():
            bars = bar_groups.get(r["cd_key"])
            if bars is None or len(bars) < 3 or str(bars.iloc[0]["time"]) != entry_t:
                continue
            entry_p = float(bars.iloc[0]["open"])
            prev_c = float(r["prev_c"])
            # 確保進場時仍在平盤附近或以上、且未鎖漲跌停，降低無券/禁止平盤下當沖誤差
            if entry_p <= prev_c * 0.985 or entry_p >= prev_c * 1.090:
                continue

            sl_p = min(entry_p * 1.045, max(float(r["hi_s"]) * 1.008, entry_p * 1.015))
            lu_p = prev_c * 1.098

            hi_arr = bars["high"].to_numpy(dtype=float)
            cl_arr = bars["close"].to_numpy(dtype=float)
            raw_ret = None
            exit_reason = "13:20尾盤補"
            for idx in range(len(cl_arr)):
                if hi_arr[idx] >= lu_p:
                    raw_ret = -((lu_p - entry_p) / entry_p * 100.0 + 0.50)
                    exit_reason = "觸漲停懲罰"
                    break
                if hi_arr[idx] >= sl_p:
                    raw_ret = -((sl_p - entry_p) / entry_p * 100.0)
                    exit_reason = "破早盤高停損"
                    break
            if raw_ret is None:
                raw_ret = (entry_p - float(cl_arr[-1])) / entry_p * 100.0

            rows.append({
                "date": str(r["date"]),
                "ym": str(r["date"])[:7],
                "code": str(r["code"]),
                "net_ret": raw_ret - cost_pct,
                "reason": exit_reason
            })
        return pd.DataFrame(rows)

    c10 = m10[
        (m10["prev_ret"] >= 5.5) & (m10["gap_pct"] >= 1.0) & (m10["gap_pct"] <= 6.5)
        & (m10["vol_share"] >= 0.15) & (m10["cl_s"] < m10["vwap_s"]) & (m10["cl_s"] < m10["op0900"])
    ]
    c15_a = m15[
        (m15["prev_ret"] >= 5.5) & (m15["gap_pct"] >= 1.0) & (m15["gap_pct"] <= 6.5)
        & (m15["vol_share"] >= 0.20) & (m15["cl_s"] < m15["vwap_s"]) & (m15["cl_s"] < m15["op0900"])
    ]
    c15_b = m15[
        (m15["prev_ret"] >= 4.5) & (m15["gap_pct"] >= 1.0) & (m15["gap_pct"] <= 6.5)
        & (m15["vol_share"] >= 0.18) & (m15["cl_s"] < m15["vwap_s"]) & (m15["cl_s"] < m15["op0900"])
    ]

    t10 = _sim(c10, "09:10")
    t15_a = _sim(c15_a, "09:15")
    t15_b = _sim(c15_b, "09:15")

    def _fmt(title, tdf):
        if tdf.empty:
            return f"• {title}：0筆"
        dp = tdf.groupby("date")["net_ret"].mean().sort_index()
        mdd, _, pf, sh, pay = calc_risk_metrics(dp, all_dates, hold_days=1)
        wr = (tdf["net_ret"] > 0).mean() * 100.0
        lu_cnt = int((tdf["reason"] == "觸漲停懲罰").sum())
        return (
            f"• <b>{title}</b>\n"
            f"  └ {len(tdf)}筆({tdf['date'].nunique()}日)｜勝率 <b>{wr:.1f}%</b>｜賺賠 {pay}:1｜均 <b>{tdf['net_ret'].mean():+.2f}%</b>｜"
            f"PF <b>{pf}</b>｜累計 <b>{dp.sum():+.1f}%</b>｜MDD -{mdd:.1f}%（撞漲停 {lu_cnt}筆）"
        )

    lines = [
        f"🛡️ <b>【隔日沖爆量破VWAP空・逆風盤抗壓 ＆ 09:15同班車檢驗】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📊 全市場 5m 樣本：{all_dates[0]} ~ {all_dates[-1]}（共 {len(all_dates)} 日：市場收紅逆風 {len(bull_dates)} 日 / 收黑順風 {len(bear_dates)} 日）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>一、09:10 專車 vs. 09:15 同班車（免加排程）對決</b>",
        _fmt("原版 09:10 進場 (昨漲≥5.5% & 10分爆量≥15%)", t10),
        _fmt("同班車 09:15-標準 (昨漲≥5.5% & 15分爆量≥20%)", t15_a),
        _fmt("同班車 09:15-擴樣 (昨漲≥4.5% & 15分爆量≥18%)", t15_b),
    ]

    # 拆解最佳版本在「全市場收紅逆風日 vs 收黑順風日」以及「逐月」的表現
    best_label, best_df = ("09:15-標準版", t15_a) if (not t15_a.empty and t15_a["net_ret"].mean() >= 0.80) else ("09:10-原版", t10)
    if not best_df.empty:
        g_bull = best_df[best_df["date"].isin(bull_dates)]
        g_bear = best_df[best_df["date"].isin(bear_dates)]
        lines.extend([
            "━━━━━━━━━━━━━━━━━━",
            f"<b>二、{best_label}「大盤逆風 vs 順風」與逐月拆解</b>",
            f"• ❤️ <b>全市場普漲逆風日</b>：{len(g_bull)}筆｜勝率 <b>{(g_bull['net_ret']>0).mean()*100:.1f}%</b>｜單筆均報 <b>{g_bull['net_ret'].mean():+.2f}%</b>" if not g_bull.empty else "• ❤️ 全市場普漲逆風日：0筆",
            f"• 🖤 <b>全市場普跌順風日</b>：{len(g_bear)}筆｜勝率 <b>{(g_bear['net_ret']>0).mean()*100:.1f}%</b>｜單筆均報 <b>{g_bear['net_ret'].mean():+.2f}%</b>" if not g_bear.empty else "• 🖤 全市場普跌順風日：0筆",
        ])
        ym_parts = []
        for ym, grp in best_df.groupby("ym"):
            ym_parts.append(f"{ym}: {len(grp)}筆/勝率{(grp['net_ret']>0).mean()*100:.0f}%/均{grp['net_ret'].mean():+.2f}%")
        lines.append("• 📅 <b>逐月穩定度</b>：" + "｜".join(ym_parts))

    msg = "\n".join(lines)
    print(msg)
    send_telegram_text(msg, label="隔日沖閃電空逆風抗壓與時點檢驗")


if __name__ == "__main__":
    run_s2_deep_stress_test()
