import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import audit_5y_overnight_daily as a5


def summarize_group(title: str, df: pd.DataFrame, total_days: int, show_yearly: bool = False):
    n = len(df)
    pct = n / max(total_days, 1) * 100.0
    ga = a5.calc_stat(df["alpha_tx"])
    l25 = a5.calc_stat(df["raw_on"] - 0.25)
    h19 = a5.calc_stat(df["alpha_tx"] - 0.19)
    h25 = a5.calc_stat(df["alpha_tx"] - 0.25)
    h35 = a5.calc_stat(df["alpha_tx"] - 0.35)

    lines = [
        f"<b>📌 {title}</b>",
        f"• 出手率：<b>{n}/{total_days} 日 ({pct:.1f}%)</b>｜扣TX毛α日均 <b>{ga[0]:+.3f}%</b> (勝率 {ga[3]}%)",
        f"• SSF純多(扣0.25%)：累計 <b>{l25[1]:+.1f}%</b>｜PF {l25[2]}｜勝率 {l25[3]}%｜MDD {l25[4]}%",
        f"• SSF鎖Beta(空微台)：",
        f"  ├ 基準0.19%：累計 <b>{h19[1]:+.1f}%</b>｜PF <b>{h19[2]}</b>｜MDD {h19[4]}%",
        f"  ├ 加壓0.25%：累計 <b>{h25[1]:+.1f}%</b>｜PF <b>{h25[2]}</b>｜勝率 {h25[3]}%｜MDD <b>{h25[4]}%</b>",
        f"  └ 折損0.35%：累計 <b>{h35[1]:+.1f}%</b>｜PF <b>{h35[2]}</b>｜MDD {h35[4]}%",
    ]

    if show_yearly:
        d_yr = df.copy()
        d_yr["yr"] = d_yr.index.str.slice(0, 4)
        yr_rows = []
        for yr, grp in d_yr.groupby("yr"):
            g_m = grp["alpha_tx"].mean()
            h_s = (grp["alpha_tx"] - 0.25).sum()
            h_pf = a5.calc_stat(grp["alpha_tx"] - 0.25)[2]
            l_s = (grp["raw_on"] - 0.25).sum()
            yr_rows.append(f"  <code>{yr}</code>({len(grp):3d}日): 毛α{g_m:+.2f}%｜鎖Beta {h_s:+.1f}%(PF {h_pf})｜純多 {l_s:+.1f}%")
        lines.append("📅 <b>逐年拆帳 (扣0.25%)</b>：\n" + "\n".join(yr_rows))

        d26 = df[df.index >= "2026-01-01"].copy()
        d26["half"] = np.where(d26.index < "2026-07-01", "2026 H1", "2026 H2")
        h_rows = []
        for k, grp in d26.groupby("half"):
            hs = a5.calc_stat(grp["alpha_tx"] - 0.25)
            ls = a5.calc_stat(grp["raw_on"] - 0.25)
            h_rows.append(f"  <code>{k}</code>({len(grp):2d}日): 毛α{grp['alpha_tx'].mean():+.2f}%｜鎖Beta <b>{hs[1]:+.1f}%</b>(PF {hs[2]}/MDD {hs[4]}%)｜純多 {ls[1]:+.1f}%")
        lines.append("🔎 <b>2026 上下半年拆帳 (扣0.25%)</b>：\n" + "\n".join(h_rows))

    return lines


def main():
    tx_on, bull_map = a5.load_tx_overnight_and_regime()
    clean = a5.prepare_5y_panel(tx_on, bull_map)
    res, _ = a5.run_wf(clean, win_days=60, retrain_step=5)

    sub = res[res["turn_yi"] >= 5.0].copy()
    top3 = sub.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(3)
    daily = top3.groupby("date").agg(
        raw_on=("raw_on", "mean"),
        alpha_tx=("alpha_tx", "mean"),
        tx_on=("tx_on", "mean"),
        pred_mean=("pred", "mean"),
        is_bull=("is_bull", "first"),
    ).sort_index()
    daily["thr_q75"] = daily["pred_mean"].shift(1).rolling(60, min_periods=20).quantile(0.75)

    total_days = len(daily)
    d_ma20 = daily[daily["is_bull"]].copy()
    d_p75 = daily[(daily["is_bull"]) & (daily["pred_mean"] >= daily["thr_q75"])].copy()

    lines = [
        "⚖️ <b>5年 (2022~2026)｜只留 TX高於MA20 濾網（拿掉 P75）對決</b>",
        f"母體：60日滾動純價量模型 ➔ ≥5億 Top-3｜總交易日 {total_days} 日",
        "註：折損0.35% 用於模擬「日K收盤 ➔ 實盤提早進場」的額外時間差與滑價",
        "━━━━━━━━━━━━━━",
    ]
    lines.extend(summarize_group("B. 只留 TX高於MA20 多頭濾網（本次主角）", d_ma20, total_days, show_yearly=True))
    lines.append("━━━━━━━━━━━━━━")
    lines.extend(summarize_group("A. 全日未濾（對照基準）", daily, total_days, show_yearly=False))
    lines.append("━━━━━━━━━━━━━━")
    lines.extend(summarize_group("C. TX高於MA20 ＋ P75（舊版策略②）", d_p75, total_days, show_yearly=False))

    report = "\n".join(lines)
    print(report)
    a5.send_tg(report)


if __name__ == "__main__":
    main()
