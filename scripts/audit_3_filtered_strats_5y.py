import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import audit_5y_overnight_daily as a5


def load_tx_full():
    """由 5 年台指期 1m 同時計算隔夜 (13:30->09:00)、日內 (09:00->13:30) 與 MA20 多空"""
    tx = pd.read_parquet(a5.TX_1M_PATH, columns=["date", "time", "open", "close"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx.sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    tx["open"] = pd.to_numeric(tx["open"], errors="coerce")
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")

    day_tx = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)]
    c1330 = day_tx[day_tx["hhmm"] <= 1330].groupby("date")["close"].last()
    o0900 = day_tx[day_tx["hhmm"] >= 900].groupby("date")["open"].first()
    dates = sorted(set(c1330.index) & set(o0900.index))

    tx_on, tx_day = {}, {}
    for i, d0 in enumerate(dates):
        p_o, p_c = float(o0900.loc[d0]), float(c1330.loc[d0])
        if p_o > 0 and p_c > 0:
            tx_day[d0] = (p_c - p_o) / p_o * 100.0
        if i < len(dates) - 1:
            d1 = dates[i + 1]
            p_next = float(o0900.loc[d1])
            if p_c > 0 and p_next > 0:
                tx_on[d0] = (p_next - p_c) / p_c * 100.0

    c_ser = c1330.reindex(dates)
    bull_map = (c_ser > c_ser.rolling(20, min_periods=10).mean()).to_dict()
    return tx_on, tx_day, bull_map


def build_raw_5y_panel(tx_on: dict, tx_day: dict, bull_map: dict):
    """保留漲停股 (供策略③反殺隔日沖使用)，並補齊 20 日新高與昨日特徵"""
    df = pd.read_parquet(
        a5.STOCK_5Y_PATH,
        columns=["code", "date", "open", "max", "min", "close", "Trading_Volume", "Trading_money"],
    )
    df["code"] = df["code"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "max", "min", "close", "Trading_Volume", "Trading_money"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "close"]).query("close > 0 and open > 0")
    df = df.sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    df = df[df["code"].str.match(r"^[1-9]\d{3}$")].copy()
    df["turn_yi"] = (df["Trading_money"].fillna(0.0) / 1e8).clip(lower=0.0)

    g = df.groupby("code", sort=False)
    df["prev_close"] = g["close"].shift(1)
    df["prev_date"] = g["date"].shift(1)
    df["next_open"] = g["open"].shift(-1)
    df["next_date"] = g["date"].shift(-1)
    df["high_20d_prev"] = g["max"].transform(lambda s: s.shift(1).rolling(20, min_periods=15).max())
    df["vol_ma5_prev"] = g["Trading_Volume"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())

    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["gap_open"] = (df["open"] - df["prev_close"]) / df["prev_close"] * 100.0
    rng = (df["max"] - df["min"]).replace(0, np.nan)
    df["close_pos"] = ((df["close"] - df["min"]) / rng).fillna(0.5)
    df["vol_ratio_5d"] = (df["Trading_Volume"] / df["vol_ma5_prev"].replace(0, np.nan)).clip(0, 30).fillna(1.0)

    # 昨日狀態 (供策略③在今日開盤時判定昨日是否爆量強漲/鎖漲停)
    df["prev_ret_1d"] = g["ret_1d"].shift(1)
    df["prev_vol_ratio"] = g["vol_ratio_5d"].shift(1)
    df["prev_close_pos"] = g["close_pos"].shift(1)
    df["prev_turn_yi"] = g["turn_yi"].shift(1)

    all_dates = sorted(df["date"].unique())
    next_d_map = {all_dates[i]: all_dates[i + 1] for i in range(len(all_dates) - 1)}
    prev_d_map = {all_dates[i]: all_dates[i - 1] for i in range(1, len(all_dates))}
    df["is_next_contig"] = df["next_date"] == df["date"].map(next_d_map)
    df["is_prev_contig"] = df["prev_date"] == df["date"].map(prev_d_map)

    df["raw_on"] = (df["next_open"] - df["close"]) / df["close"] * 100.0
    df["short_day"] = (df["open"] - df["close"]) / df["open"] * 100.0  # 當日開盤空 ➔ 收盤補
    df["tx_on"] = df["date"].map(tx_on)
    df["tx_day"] = df["date"].map(tx_day)
    df["is_bull"] = df["date"].map(bull_map).fillna(False)
    df["alpha_on"] = df["raw_on"] - df["tx_on"]
    df["short_hedged"] = df["short_day"] + df["tx_day"]  # 空個股期 ＋ 多微台鎖 Beta
    return df[df["date"] >= "2022-01-01"].copy()


def format_block(title: str, rule_desc: str, daily_df: pd.DataFrame, total_days: int,
                 col_raw: str, col_hedged: str, raw_label: str, hedged_label: str):
    n_days = len(daily_df)
    act_pct = n_days / max(total_days, 1) * 100.0
    g_raw = a5.calc_stat(daily_df[col_raw])
    g_hdg = a5.calc_stat(daily_df[col_hedged])
    n_raw25 = a5.calc_stat(daily_df[col_raw] - 0.25)
    n_hdg25 = a5.calc_stat(daily_df[col_hedged] - 0.25)
    n_hdg19 = a5.calc_stat(daily_df[col_hedged] - 0.19)

    lines = [
        f"<b>📌 {title}</b>",
        f"條件：{rule_desc}",
        f"• 出手率：<b>{n_days}/{total_days} 日 ({act_pct:.1f}%)</b>｜總筆數 {int(daily_df['cnt'].sum())} 筆",
        f"• {raw_label}：單日毛均 <b>{g_raw[0]:+.3f}%</b>｜扣0.25% 累計 <b>{n_raw25[1]:+.1f}%</b> (PF {n_raw25[2]} / 勝率 {n_raw25[3]}% / MDD {n_raw25[4]}%)",
        f"• {hedged_label}：單日毛均 <b>{g_hdg[0]:+.3f}%</b>｜扣0.19% <b>{n_hdg19[1]:+.1f}%</b>(PF {n_hdg19[2]})｜扣0.25% <b>{n_hdg25[1]:+.1f}%</b>(PF <b>{n_hdg25[2]}</b> / MDD <b>{n_hdg25[4]}%</b>)",
    ]

    d_yr = daily_df.copy()
    d_yr["yr"] = d_yr.index.str.slice(0, 4)
    yr_rows = []
    for yr, grp in d_yr.groupby("yr"):
        r25 = (grp[col_raw] - 0.25).sum()
        h25 = (grp[col_hedged] - 0.25).sum()
        h_pf = a5.calc_stat(grp[col_hedged] - 0.25)[2]
        yr_rows.append(f"  <code>{yr}</code>({len(grp):3d}日): {raw_label} {r25:+.1f}%｜鎖Beta {h25:+.1f}%(PF {h_pf})")
    lines.append("📅 逐年 (扣0.25%)：\n" + "\n".join(yr_rows))
    return lines


def main():
    tx_on, tx_day, bull_map = load_tx_full()
    raw = build_raw_5y_panel(tx_on, tx_day, bull_map)
    total_days = raw["date"].nunique()

    lines = [
        "🎯 <b>5年跨多空 (2022~2026)｜三大加嚴篩選流派同場大考</b>",
        f"母體：2022~2026 共 {total_days} 交易日｜出單標的皆限成交≥5億｜加壓成本統一扣 0.25%",
        "━━━━━━━━━━━━━━",
    ]

    # === 策略 ①：順勢強勢突破隔日沖 ===
    s1 = raw[
        (raw["is_next_contig"]) & (raw["is_bull"]) & (raw["prev_close"] >= 10.0)
        & (raw["turn_yi"] >= 5.0) & (raw["close"] >= raw["high_20d_prev"])
        & (raw["vol_ratio_5d"] >= 1.5) & (raw["close_pos"] >= 0.80)
        & raw["ret_1d"].between(4.0, 8.8) & raw["raw_on"].between(-11.0, 11.0)
        & raw["tx_on"].notna()
    ].copy()
    p1 = s1.sort_values(["date", "ret_1d"], ascending=[True, False]).groupby("date", sort=True).head(3)
    d1 = p1.groupby("date").agg(raw_on=("raw_on", "mean"), alpha_on=("alpha_on", "mean"), cnt=("code", "count"))
    lines.extend(format_block(
        "策略① 順勢強勢突破隔日沖 (買強)",
        "TX高於MA20 ＋ 創20日新高 ＋ 量比≥1.5 ＋ 收盤位置≥0.8 ＋ 漲4%~8.8%",
        d1, total_days, "raw_on", "alpha_on", "SSF純多", "SSF鎖Beta",
    ))
    lines.append("━━━━━━━━━━━━━━")

    # === 策略 ②：高信心 ML 狙擊 (只做多頭日 + 動態 Top25% 極端訊號) ===
    clean = a5.prepare_5y_panel(tx_on, bull_map)
    res_ml, _ = a5.run_wf(clean, win_days=60, retrain_step=5)
    sub_ml = res_ml[res_ml["turn_yi"] >= 5.0].copy()
    top3_ml = sub_ml.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(3)
    daily_ml = top3_ml.groupby("date").agg(
        raw_on=("raw_on", "mean"), alpha_tx=("alpha_tx", "mean"),
        pred_mean=("pred", "mean"), is_bull=("is_bull", "first"), cnt=("code", "count"),
    ).sort_index()
    # 嚴格零前視：用過去 60 日預測分數第 75 百分位 (shift(1)) 當今日出手門檻
    daily_ml["thr_q75"] = daily_ml["pred_mean"].shift(1).rolling(60, min_periods=20).quantile(0.75)
    d2 = daily_ml[(daily_ml["is_bull"]) & (daily_ml["pred_mean"] >= daily_ml["thr_q75"])].copy()
    lines.extend(format_block(
        "策略② 高信心 ML 狙擊 (不天天出單)",
        "60日滾動純價量模型 ＋ TX高於MA20 ＋ 預測分數突破近60日P75",
        d2, len(daily_ml), "raw_on", "alpha_tx", "SSF純多", "SSF鎖Beta",
    ))
    lines.append("━━━━━━━━━━━━━━")

    # === 策略 ③：反向狙擊隔日沖 (昨日爆量強漲/鎖漲停 ➔ 今日開高空至收盤) ===
    s3 = raw[
        (raw["is_prev_contig"]) & (raw["prev_close"] >= 10.0)
        & (raw["prev_turn_yi"] >= 5.0) & (raw["prev_ret_1d"] >= 6.0)
        & (raw["prev_vol_ratio"] >= 1.8) & (raw["prev_close_pos"] >= 0.80)
        & raw["gap_open"].between(1.5, 8.5) & raw["short_day"].between(-12.0, 12.0)
        & raw["tx_day"].notna()
    ].copy()
    p3 = s3.sort_values(["date", "gap_open"], ascending=[True, False]).groupby("date", sort=True).head(3)
    d3 = p3.groupby("date").agg(short_day=("short_day", "mean"), short_hedged=("short_hedged", "mean"), cnt=("code", "count"))
    lines.extend(format_block(
        "策略③ 反向狙擊隔日沖 (開高放空)",
        "昨日漲≥6%(含漲停)＋量比≥1.8＋收高≥0.8 ➔ 今日開高1.5%~8.5%開盤空、尾盤補",
        d3, total_days, "short_day", "short_hedged", "SSF純空", "SSF空+多微台",
    ))

    report = "\n".join(lines)
    print(report)
    a5.send_tg(report)


if __name__ == "__main__":
    main()
