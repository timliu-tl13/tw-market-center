import os, sys, glob, html, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import poc_overnight_1315 as poc

FEATS = poc.FEATS


def run_upgrade1_ssf(panel: pd.DataFrame, tmf_map: dict):
    """升級①：全市場(>=0.5億)訓練滾動25日模型，推論時只挑高流動(>=2億 / >=5億)出單，比較現股 vs 個股期低成本"""
    elig = poc.engineer_features_and_labels(panel)
    clean = elig[elig["ret_1315"].between(-8.0, 8.0) & (elig["ret_1330"] < 8.8)].copy()
    dates = sorted(clean["date"].unique())

    preds = []
    model = None
    min_train, win_days = 30, 25
    for idx in range(min_train, len(dates)):
        d_cur = dates[idx]
        if model is None or (idx - min_train) % 3 == 0:
            tr_dates = set(dates[max(0, idx - 1 - win_days):idx - 1])
            tr = clean[clean["date"].isin(tr_dates)]
            model = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.04, num_leaves=15,
                min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=-1, n_jobs=2,
            )
            model.fit(tr[FEATS], tr["alpha_0050"].clip(-5.0, 5.0))
        te = clean[clean["date"] == d_cur].copy()
        te["pred"] = model.predict(te[FEATS])
        preds.append(te)

    res = pd.concat(preds, ignore_index=True)
    res["tmf_on"] = res["date"].map(tmf_map)

    lines = ["⚡ <b>測試 B｜升級①：全市場訓(滾動25日) ➔ 高流動/個股期出單 (Top-3)</b>"]
    for min_turn, tag in ((1.0, "出單≥1億"), (2.0, "出單≥2億"), (5.0, "出單≥5億(準個股期池)")):
        sub = res[res["turn_1315_yi"] >= min_turn]
        picks = sub.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(3)
        daily = picks.groupby("date").agg(
            raw_on=("raw_on", "mean"), alpha_0050=("alpha_0050", "mean"), tmf_on=("tmf_on", "mean"),
        ).dropna(subset=["tmf_on"])

        def _s(s):
            gp, gl = float(s[s > 0].sum()), float(-s[s < 0].sum())
            pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
            return round(float(s.mean()), 3), round(float(s.sum()), 2), round(pf, 2), round(float((s > 0).mean() * 100.0), 1)

        ga = _s(daily["alpha_0050"])
        stk_b = _s((daily["raw_on"] - daily["tmf_on"]) - 0.52)
        ssf_a = _s(daily["raw_on"] - 0.15)
        ssf_b = _s((daily["raw_on"] - daily["tmf_on"]) - 0.19)
        lines.append(
            f"• <b>{tag}</b> ({len(daily)}日｜毛Alpha日均 <b>{ga[0]:+.3f}%</b> / 勝率 {ga[3]}%)\n"
            f"  現股鎖Beta(扣0.52%): 累計 {stk_b[1]:+.2f}% (PF {stk_b[2]})\n"
            f"  個股期純多(扣0.15%): 累計 <b>{ssf_a[1]:+.2f}%</b> (PF {ssf_a[2]} / 勝率 {ssf_a[3]}%)\n"
            f"  個股期鎖Beta(扣0.19%): 累計 <b>{ssf_b[1]:+.2f}%</b> (PF {ssf_b[2]} / 勝率 {ssf_b[3]}%)"
        )
    return lines


def run_intraday_limitup_test(panel: pd.DataFrame):
    """測試 A：盤中追準漲停 (觸及 8.8~9.5% ➔ 下一根 5m 開盤進場、鎖死>=9.8%跳過、炸板照算)"""
    p = panel.sort_values(["code", "date"]).copy()
    g = p.groupby("code", sort=False)
    p["prev_close"] = g["close_1330"].shift(1)
    p["next_open"] = g["open_0900"].shift(-1)
    p["next_date"] = g["date"].shift(-1)

    all_dates = sorted(p["date"].unique())
    next_d_map = {all_dates[i]: all_dates[i + 1] for i in range(len(all_dates) - 1)}
    p = p[(p["next_date"] == p["date"].map(next_d_map)) & (p["prev_close"] >= 10.0)].copy()

    etf50_map = p[p["code"] == "0050"].set_index("date")["next_open"].to_dict()
    etf50_prev = p[p["code"] == "0050"].set_index("date")["close_1330"].to_dict()

    is_stk = p["code"].str.match(r"^[1-9]\d{3}$")
    meta = p[is_stk].set_index(["code", "date"])[["prev_close", "close_1330", "next_open"]].to_dict("index")

    files = sorted(glob.glob(poc.STOCK_5M_MONTHLY)) + sorted(glob.glob(poc.STOCK_5M_DAILY))
    trades = []
    missed_locked = 0

    for f in files:
        df = pd.read_parquet(f, columns=["code", "date", "time", "open", "high", "low", "close", "volume"])
        df["code"] = df["code"].astype(str).str.strip()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["t5"] = df["time"].astype(str).str.slice(0, 5)
        hm = df["t5"].str.split(":", expand=True)
        df["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
        for c in ("open", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        df = df[(df["close"] > 0) & (df["hhmm"] >= 900) & (df["hhmm"] <= 1330)].sort_values(["code", "date", "hhmm"])

        # 先快篩當日最高漲幅有摸到 8.5% 的股票，大幅加速掃描
        df["prev_c"] = [meta.get((c, d), {}).get("prev_close", np.nan) for c, d in zip(df["code"], df["date"])]
        df = df[df["prev_c"].notna()].copy()
        df["ret_c"] = (df["close"] - df["prev_c"]) / df["prev_c"] * 100.0
        cand_keys = set(df[df["ret_c"] >= 8.5].set_index(["code", "date"]).index)
        if not cand_keys:
            continue
        sub = df[df.set_index(["code", "date"]).index.isin(cand_keys)].copy()

        for (code, d), grp in sub.groupby(["code", "date"], sort=False):
            m = meta[(code, d)]
            prev_c, c1330, next_o = m["prev_close"], m["close_1330"], m["next_open"]
            hhmm = grp["hhmm"].to_numpy()
            op = grp["open"].to_numpy()
            cl = grp["close"].to_numpy()
            vol = grp["volume"].to_numpy()
            cum_yi = np.cumsum(cl * vol) / 1e8

            # 找第一根收盤進入 [8.8%, 9.5%] 且當下累積成交額 >= 1億 的 5m K棒 (截止 13:15)
            for i in range(len(hhmm) - 1):
                if hhmm[i] < 905 or hhmm[i] > 1315:
                    continue
                r_i = (cl[i] - prev_c) / prev_c * 100.0
                if 8.8 <= r_i <= 9.5 and cum_yi[i] >= 1.0:
                    ent_px = float(op[i + 1])
                    ent_ret = (ent_px - prev_c) / prev_c * 100.0
                    if ent_ret >= 9.8:
                        missed_locked += 1
                    else:
                        gross = (next_o - ent_px) / ent_px * 100.0
                        intra = (c1330 - ent_px) / ent_px * 100.0
                        ov = (next_o - c1330) / c1330 * 100.0
                        locked = ((c1330 - prev_c) / prev_c * 100.0) >= 9.5
                        b0, b1 = etf50_prev.get(d), etf50_map.get(d)
                        b_on = ((b1 - b0) / b0 * 100.0) if (b0 and b1) else 0.0
                        trades.append({
                            "date": d, "code": code, "hhmm": int(hhmm[i]), "turn_yi": float(cum_yi[i]),
                            "ent_ret": ent_ret, "gross": gross, "intra": intra, "ov": ov,
                            "locked": locked, "alpha_0050": gross - b_on,
                        })
                    break

    tdf = pd.DataFrame(trades)
    lines = [
        f"🔥 <b>測試 A｜盤中追準漲停 (8.8~9.5% ➔ 下根5m開盤買 ➔ 隔早09:00賣)</b>",
        f"全區間總成交 {len(tdf)} 筆（另有 {missed_locked} 筆下根已鎖死≥9.8% 追不到已剔除）",
    ]
    if tdf.empty:
        return lines + ["無符合樣本"]

    buckets = [
        ("全時段 (09:05~13:15｜≥1億)", tdf),
        ("全時段高流動 (≥3億)", tdf[tdf["turn_yi"] >= 3.0]),
        ("早盤衝板 (09:05~10:30)", tdf[tdf["hhmm"] <= 1030]),
        ("中盤衝板 (10:35~12:25)", tdf[(tdf["hhmm"] > 1030) & (tdf["hhmm"] <= 1225)]),
        ("尾盤偷襲 (12:30~13:15)", tdf[tdf["hhmm"] >= 1230]),
    ]
    for lbl, x in buckets:
        if len(x) == 0:
            continue
        lock_r = x["locked"].mean() * 100.0
        n48 = x["gross"] - 0.48
        n58 = x["gross"] - 0.58
        gp, gl = float(n58[n58 > 0].sum()), float(-n58[n58 < 0].sum())
        pf58 = gp / gl if gl > 0 else 9.99
        # 每日等權重累計
        d_eq = x.groupby("date")["gross"].mean() - 0.58
        lines.append(
            f"• <b>{lbl}</b> ({len(x)}筆/{x['date'].nunique()}日｜封板率 <b>{lock_r:.1f}%</b>)\n"
            f"  均當日(含炸板): {x['intra'].mean():+.2f}%｜均隔夜跳空: {x['ov'].mean():+.2f}%\n"
            f"  扣0.48%均報酬: <b>{n48.mean():+.2f}%</b>｜加壓扣0.58%均報酬: <b>{n58.mean():+.2f}%</b> (PF {pf58:.2f} / 勝率 {(n58>0).mean()*100:.1f}%)\n"
            f"  日均等權累計(扣0.58%): <b>{d_eq.sum():+.2f}%</b>｜扣0050均超額: {x['alpha_0050'].mean():+.2f}%"
        )
    return lines


def main():
    panel = poc.build_daily_panel()
    tmf_map = poc.load_tmf_overnight()
    lines = ["🧪 <b>個股隔日沖雙軌對決：盤中打板 vs. 13:15 個股期升級①</b>", "━━━━━━━━━━━━━━"]
    lines.extend(run_intraday_limitup_test(panel))
    lines.append("━━━━━━━━━━━━━━")
    lines.extend(run_upgrade1_ssf(panel, tmf_map))
    report = "\n".join(lines)
    print(report)
    poc.send_tg(report)


if __name__ == "__main__":
    main()
