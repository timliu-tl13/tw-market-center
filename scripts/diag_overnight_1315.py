import os, sys, html, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import poc_overnight_1315 as poc

FEATS = poc.FEATS


def run_rolling_wf(df_elig: pd.DataFrame, target_col: str, tmf_map: dict, win_days=None, min_train: int = 30):
    dates = sorted(df_elig["date"].unique())
    preds, imp_list = [], []
    model = None
    for idx in range(min_train, len(dates)):
        d_cur = dates[idx]
        if model is None or (idx - min_train) % 3 == 0:  # 每3個交易日滾動重訓
            tr_dates = dates[max(0, idx - 1 - win_days):idx - 1] if win_days else dates[:idx - 1]
            tr = df_elig[df_elig["date"].isin(set(tr_dates))]
            if len(tr) < 500:
                continue
            model = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.04, num_leaves=15,
                min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=-1, n_jobs=2,
            )
            model.fit(tr[FEATS], tr[target_col].clip(-5.0, 5.0))
            imp_list.append(model.booster_.feature_importance(importance_type="gain"))
        if model is None:
            continue
        te = df_elig[df_elig["date"] == d_cur].copy()
        te["pred"] = model.predict(te[FEATS])
        preds.append(te)

    res = pd.concat(preds, ignore_index=True)
    res["tmf_on"] = res["date"].map(tmf_map)
    mean_imp = np.mean(imp_list, axis=0) if imp_list else np.zeros(len(FEATS))
    return res, pd.Series(mean_imp, index=FEATS).sort_values(ascending=False)


def eval_top_k(res: pd.DataFrame, top_k: int = 3):
    picks = res.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(top_k)
    daily = picks.groupby("date").agg(
        raw_on=("raw_on", "mean"),
        alpha_0050=("alpha_0050", "mean"),
        drift_15_30=("drift_15_30", "mean"),
        tmf_on=("tmf_on", "mean"),
        ret_1315=("ret_1315", "mean"),
        turn_yi=("turn_1315_yi", "mean"),
    ).reset_index()

    def _s(arr):
        s = pd.Series(arr).dropna()
        if len(s) == 0: return 0.0, 0.0, 0.0, 0.0
        gp, gl = float(s[s > 0].sum()), float(-s[s < 0].sum())
        pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
        return round(float(s.mean()), 3), round(float(s.sum()), 2), round(pf, 2), round(float((s > 0).mean() * 100.0), 1)

    ic = res.groupby("date").apply(lambda x: x["pred"].corr(x["alpha_0050"], method="spearman")).mean()
    pa = _s(daily["raw_on"] - poc.STOCK_COST_PCT)
    pb = _s((daily["raw_on"] - daily["tmf_on"]) - poc.HEDGE_COST_PCT)
    ga = _s(daily["alpha_0050"])
    return {
        "days": len(daily), "ic": round(float(ic), 4), "ga": ga, "pa": pa, "pb": pb,
        "avg_ret1315": round(float(daily["ret_1315"].mean()), 2),
        "avg_drift": round(float(daily["drift_15_30"].mean()), 3),
        "avg_turn": round(float(daily["turn_yi"].mean()), 2),
        "picks": picks,
    }


def main():
    panel = poc.build_daily_panel()
    elig = poc.engineer_features_and_labels(panel)
    elig["drift_15_30"] = (elig["close_1330"] - elig["close_1315"]) / elig["close_1315"] * 100.0
    tmf_map = poc.load_tmf_overnight()

    lines = ["🔬 <b>13:15 隔日沖模型①・黑盒子拆解與流動性壓測</b>", "━━━━━━━━━━━━━━"]

    # 1. 流動性 & 排除跌停 & 滾動視窗對照 (全數採每3日重訓)
    clean = elig[elig["ret_1315"].between(-8.0, 8.0) & (elig["ret_1330"] < 8.8)].copy()
    cases = [
        ("乾淨基準: 真實≥0.5億 & -8~+8%", clean, None),
        ("真實≥1億 & -8~+8% (擴張窗)", clean[clean["turn_1315_yi"] >= 1.0], None),
        ("真實≥2億 & -8~+8% (擴張窗)", clean[clean["turn_1315_yi"] >= 2.0], None),
        ("真實≥5億 & -8~+8% (高流動)", clean[clean["turn_1315_yi"] >= 5.0], None),
        ("滾動25日窗: 真實≥1億 & -8~+8%", clean[clean["turn_1315_yi"] >= 1.0], 25),
    ]

    ref_imp, ref_picks = None, None
    for name, sub_df, win in cases:
        res, imp = run_rolling_wf(sub_df, "alpha_0050", tmf_map, win_days=win, min_train=30)
        st = eval_top_k(res, top_k=3)
        if "真實≥1億" in name and win is None:
            ref_imp, ref_picks = imp, st["picks"]
        lines.append(
            f"• <b>{html.escape(name)}</b> (Top-3｜IC {st['ic']:+.4f})\n"
            f"  扣0050毛Alpha: 日均 <b>{st['ga'][0]:+.3f}%</b> (勝率 {st['ga'][3]}%)\n"
            f"  路徑A純現股: 累計 <b>{st['pa'][1]:+.2f}%</b> (PF {st['pa'][2]} / 勝率 {st['pa'][3]}%)｜"
            f"路徑B鎖Beta: 累計 <b>{st['pb'][1]:+.2f}%</b> (PF {st['pb'][2]})\n"
            f"  選股體質：均13:15漲跌 {st['avg_ret1315']:+.2f}%｜均成交 {st['avg_turn']:.1f}億｜13:15→30搶跑 {st['avg_drift']:+.3f}%"
        )

    # 2. 特徵權重拆解 (看模型到底在學反轉還是順勢)
    if ref_imp is not None:
        tot = max(float(ref_imp.sum()), 1.0)
        top_f = [f"{k}({v/tot*100:.1f}%)" for k, v in ref_imp.head(8).items()]
        lines.append("\n🧠 <b>特徵權重 Top-8 (真實≥1億且非漲停母體)</b>:\n  " + "｜".join(top_f))

    # 3. 最近 8 個交易日實際 Top-3 選股明細 (真實≥1億且非漲停母體)
    if ref_picks is not None:
        lines.append("\n📋 <b>最近 8 日實際 Top-3 選股明細 (真實≥1億且非漲停母體)</b>:")
        last_dates = sorted(ref_picks["date"].unique())[-8:]
        for d in last_dates:
            sub = ref_picks[ref_picks["date"] == d]
            items = [
                f"{r['code']}(13:15 {r['ret_1315']:+.1f}%/{r['turn_1315_yi']:.1f}億➔隔夜{r['raw_on']:+.1f}%/α{r['alpha_0050']:+.1f}%)"
                for _, r in sub.iterrows()
            ]
            lines.append(f"  <code>{d}</code>: " + " | ".join(items))

    report = "\n".join(lines)
    print(report)
    poc.send_tg(report)


if __name__ == "__main__":
    main()
