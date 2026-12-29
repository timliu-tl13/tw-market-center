import os, sys, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import audit_5y_overnight_daily as a5


def main():
    tx_on, bull_map = a5.load_tx_overnight_and_regime()
    clean = a5.prepare_5y_panel(tx_on, bull_map)
    clean = clean[clean["date"] >= "2025-06-01"].copy()

    dates = sorted(clean["date"].unique())
    win_days, start_idx = 60, 62
    preds, model = [], None

    for idx in range(start_idx, len(dates)):
        d_cur = dates[idx]
        if model is None or (idx - start_idx) % 5 == 0:
            tr = clean[clean["date"].isin(set(dates[idx - 1 - win_days:idx - 1]))]
            model = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.04, num_leaves=15,
                min_child_samples=60, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=-1, n_jobs=2,
            )
            model.fit(tr[a5.FEATS], tr["alpha_tx"].clip(-5.0, 5.0))
        te = clean[clean["date"] == d_cur].copy()
        te["pred"] = model.predict(te[a5.FEATS])
        preds.append(te)

    res = pd.concat(preds, ignore_index=True)
    sub = res[res["turn_yi"] >= 5.0].copy()
    top3 = sub.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(3)

    daily = top3.groupby("date").agg(
        raw_on=("raw_on", "mean"), alpha_tx=("alpha_tx", "mean"),
        tx_on=("tx_on", "mean"), pred_mean=("pred", "mean"), is_bull=("is_bull", "first"),
    ).sort_index()
    daily["thr_q75"] = daily["pred_mean"].shift(1).rolling(60, min_periods=20).quantile(0.75)

    d26_all = daily[daily.index >= "2026-01-01"].copy()
    d26_s2 = d26_all[(d26_all["is_bull"]) & (d26_all["pred_mean"] >= d26_all["thr_q75"])].copy()

    lines = ["🔎 <b>2026 策略② 績效鈍化診斷｜上半年 vs 下半年</b>", "━━━━━━━━━━━━━━"]

    for label, df in (
        ("1. 2026 全日未濾 (60日ML 每日Top-3)", d26_all),
        ("2. 2026 策略② (多頭 ＋ 分數≥P75 狙擊)", d26_s2),
    ):
        df = df.copy()
        df["half"] = np.where(df.index < "2026-07-01", "2026 H1 (1-6月)", "2026 H2 (7-12月)")
        lines.append(f"<b>📌 {label}</b>")
        for k, grp in df.groupby("half"):
            ga = a5.calc_stat(grp["alpha_tx"])
            h25 = a5.calc_stat(grp["alpha_tx"] - 0.25)
            l25 = a5.calc_stat(grp["raw_on"] - 0.25)
            lines.append(
                f"• <b>{k}</b> ({len(grp)}日): 毛α日均 <b>{ga[0]:+.3f}%</b>\n"
                f"  鎖Beta(-0.25%): <b>{h25[1]:+.2f}%</b> (PF {h25[2]} / 勝率 {h25[3]}% / MDD {h25[4]}%)｜純多 {l25[1]:+.2f}%"
            )
        lines.append("")

    lines.append("📅 <b>3. 策略② 2026 逐月拆帳 (扣 0.25%)</b>")
    d26_s2["ym"] = d26_s2.index.str.slice(0, 7)
    for ym, grp in d26_s2.groupby("ym"):
        h_sum = (grp["alpha_tx"] - 0.25).sum()
        l_sum = (grp["raw_on"] - 0.25).sum()
        wr = (grp["alpha_tx"] - 0.25 > 0).mean() * 100
        lines.append(f"  <code>{ym}</code>({len(grp):2d}日): 毛α{grp['alpha_tx'].mean():+.2f}%｜鎖Beta <b>{h_sum:+.2f}%</b>(勝{wr:.0f}%)｜純多 {l_sum:+.2f}%")

    lines.append("\n💥 <b>4. 策略② 2026 鎖Beta 最慘 8 天明細</b>")
    d26_s2["h25"] = d26_s2["alpha_tx"] - 0.25
    for dt, r in d26_s2.nsmallest(8, "h25").iterrows():
        p_sub = top3[top3["date"] == dt]
        stks = " / ".join(f"{x['code']}({x['raw_on']:+.1f}%)" for _, x in p_sub.iterrows())
        lines.append(f"  <code>{dt}</code> 淨<b>{r['h25']:+.2f}%</b> (股{r['raw_on']:+.1f}% vs TX{r['tx_on']:+.1f}%)｜{stks}")

    report = "\n".join(lines)
    print(report)
    a5.send_tg(report)


if __name__ == "__main__":
    main()
