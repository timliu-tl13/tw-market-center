import os, sys, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import audit_5y_overnight_daily as a5


def run_pool_ml(clean: pd.DataFrame, pool_name: str, mask_col: str, win_days: int = 60, retrain_step: int = 5):
    sub = clean[clean[mask_col]].copy()
    sub = sub[sub.groupby("date")["code"].transform("count") >= 8].copy()
    dates = sorted(sub["date"].unique())
    start_idx = next((i for i, d in enumerate(dates) if d >= "2022-01-01"), win_days + 5)
    start_idx = max(start_idx, win_days + 2)

    preds, model = [], None
    for idx in range(start_idx, len(dates)):
        d_cur = dates[idx]
        if model is None or (idx - start_idx) % retrain_step == 0:
            tr_dates = set(dates[max(0, idx - 1 - win_days):idx - 1])
            tr = sub[sub["date"].isin(tr_dates)]
            if len(tr) < 250:
                continue
            y_bin = ((tr["alpha_tx"] - 0.25) > 0).astype(int)
            model = lgb.LGBMClassifier(
                n_estimators=100, learning_rate=0.04, num_leaves=15,
                min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=-1, n_jobs=2,
            )
            model.fit(tr[a5.FEATS], y_bin)
        if model is None:
            continue
        te = sub[sub["date"] == d_cur].copy()
        te["pred"] = model.predict_proba(te[a5.FEATS])[:, 1]
        preds.append(te)

    res = pd.concat(preds, ignore_index=True)
    picks = res.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(3)
    daily = picks.groupby("date").agg(
        raw_on=("raw_on", "mean"),
        alpha_tx=("alpha_tx", "mean"),
        pred_mean=("pred", "mean"),
        is_bull=("is_bull", "first"),
    ).sort_index()
    d_bull = daily[daily["is_bull"]]
    h25 = a5.calc_stat(d_bull["alpha_tx"] - 0.25)
    h35 = a5.calc_stat(d_bull["alpha_tx"] - 0.35)
    return (
        f"• <b>{pool_name}</b> ({len(d_bull)}日, 機率均值 {d_bull['pred_mean'].mean():.2f}): "
        f"-0.25% <b>{h25[1]:+.1f}%</b>(PF {h25[2]}/勝{h25[3]}%/MDD {h25[4]}%)｜-0.35% {h35[1]:+.1f}%(PF {h35[2]})"
    )


def main():
    tx_on, bull_map = a5.load_tx_overnight_and_regime()
    clean = a5.prepare_5y_panel(tx_on, bull_map)
    clean["pool_liq5"] = clean["turn_yi"] >= 5.0
    clean["pool_mom_unloc"] = (clean["turn_yi"] >= 5.0) & (clean["ret_1d"].between(2.0, 8.5)) & (clean["close_pos"] >= 0.65)
    clean["pool_dip_liq5"] = (clean["turn_yi"] >= 5.0) & (clean["ret_1d"].between(-6.5, -1.0))

    lines = [
        "🤖 <b>硬性縮池 ＋ ML 分類排序 (2022~2026｜TX>MA20)</b>",
        "目標：預測隔夜扣0.25%後是否為正，每日池內挑 Top-3",
        "━━━━━━━━━━━━━━",
        run_pool_ml(clean, "M1 流動性池(≥5億)", "pool_liq5"),
        run_pool_ml(clean, "M2 強勢未鎖池(漲2~8.5%+收高)", "pool_mom_unloc"),
        run_pool_ml(clean, "M3 回檔承接池(跌1~6.5%+≥5億)", "pool_dip_liq5"),
    ]
    report = "\n".join(lines)
    print(report)
    a5.send_tg(report)


if __name__ == "__main__":
    main()
