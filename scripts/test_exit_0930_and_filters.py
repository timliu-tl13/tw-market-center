import os, sys, glob, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import audit_5y_overnight_daily as a5
import poc_overnight_1315 as poc


def load_tx_regime_and_slope():
    tx_on, _ = a5.load_tx_overnight_and_regime()
    tx = pd.read_parquet(a5.TX_1M_PATH, columns=["date", "time", "close"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx.sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")
    c1330 = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1330)].groupby("date")["close"].last()
    ma20 = c1330.rolling(20, min_periods=15).mean()
    slope_ok = (c1330 > ma20) & (ma20 > ma20.shift(5))
    return tx_on, slope_ok.to_dict()


def eval_5y_variants():
    tx_on, slope_map = load_tx_regime_and_slope()
    clean = a5.prepare_5y_panel(tx_on, slope_map)
    g = clean.groupby("code", sort=False)
    clean["ma20_now"] = g["close"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    clean["ma20_slope_ok"] = (clean["close"] > clean["ma20_now"]) & (
        clean["ma20_now"] > g["ma20_now"].shift(5)
    )
    # 籌碼/量價發散代理：排除爆量超過 5 日均量 3.5 倍或收盤位置過低 (<0.35)
    clean["no_dispersion"] = (clean["vol_ratio_5d"].between(0.7, 3.5)) & (clean["close_pos"] >= 0.35)

    res, _ = a5.run_wf(clean, win_days=60, retrain_step=5)
    sub = res[res["turn_yi"] >= 5.0].copy()
    top3 = sub.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(3)

    daily = top3.groupby("date").agg(
        raw_on=("raw_on", "mean"),
        alpha_tx=("alpha_tx", "mean"),
        tx_on=("tx_on", "mean"),
        pred_mean=("pred", "mean"),
        is_bull=("is_bull", "first"),
        slope_ok=("ma20_slope_ok", "mean"),
        no_disp=("no_dispersion", "mean"),
    ).sort_index()
    daily["thr_q75"] = daily["pred_mean"].shift(1).rolling(60, min_periods=20).quantile(0.75)

    variants = {
        "C 基準(TX>MA20+P75)": daily[(daily["is_bull"]) & (daily["pred_mean"] >= daily["thr_q75"])],
        "D 濾網(斜率向上+不發散+P75)": daily[
            (daily["is_bull"]) & (daily["slope_ok"] >= 0.67) & (daily["no_disp"] >= 0.67) & (daily["pred_mean"] >= daily["thr_q75"])
        ],
        "E 濾網(斜率向上+不發散,無P75)": daily[
            (daily["is_bull"]) & (daily["slope_ok"] >= 0.67) & (daily["no_disp"] >= 0.67)
        ],
    }

    lines = ["🧪 <b>5年日K濾網升級 (2022~2026｜扣0.25%鎖Beta)</b>"]
    for name, df in variants.items():
        if len(df) == 0:
            lines.append(f"• {name}: 0 日")
            continue
        h25 = a5.calc_stat(df["alpha_tx"] - 0.25)
        h35 = a5.calc_stat(df["alpha_tx"] - 0.35)
        # 代理敏感度：假設早盤 09:00~09:30 均價比開盤多拿 0.15% (僅供參考，非真實分K均價)
        h25_proxy = a5.calc_stat(df["alpha_tx"] + 0.15 - 0.25)
        lines.append(
            f"• <b>{name}</b> ({len(df)}日): -0.25% <b>{h25[1]:+.1f}%</b>(PF {h25[2]}/勝{h25[3]}%/MDD {h25[4]}%)"
            f"｜-0.35% {h35[1]:+.1f}%(PF {h35[2]})｜均價代理+0.15% {h25_proxy[1]:+.1f}%(PF {h25_proxy[2]})"
        )
    return lines


def eval_5m_0900_0930():
    files = sorted(glob.glob(poc.STOCK_5M_MONTHLY)) + sorted(glob.glob(poc.STOCK_5M_DAILY))
    if not files:
        return ["⚠️ 找不到 5m 檔案，跳過 09:00~09:30 實測"]

    chunks = []
    for f in files:
        df = pd.read_parquet(f, columns=["code", "date", "time", "open", "close", "volume"])
        df["code"] = df["code"].astype(str).str.strip()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["t5"] = df["time"].astype(str).str.slice(0, 5)
        hm = df["t5"].str.split(":", expand=True)
        df["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
        for c in ("open", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        df = df[(df["close"] > 0) & (df["hhmm"] >= 900) & (df["hhmm"] <= 1335)]

        c1330 = df[df["hhmm"] <= 1330].groupby(["code", "date"], sort=False)["close"].last().rename("close_1330")
        o0900 = df[df["hhmm"] >= 900].groupby(["code", "date"], sort=False)["open"].first().rename("open_0900")
        sub30 = df[(df["hhmm"] >= 900) & (df["hhmm"] <= 925)]
        val30 = (sub30["close"] * sub30["volume"]).groupby([sub30["code"], sub30["date"]]).sum()
        vol30 = sub30["volume"].groupby([sub30["code"], sub30["date"]]).sum().replace(0, np.nan)
        vwap30 = (val30 / vol30).rename("vwap_0930")
        chunks.append(pd.concat([c1330, o0900, vwap30], axis=1).reset_index())

    p = pd.concat(chunks, ignore_index=True).drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
    g = p.groupby("code", sort=False)
    p["prev_close"] = g["close_1330"].shift(1)
    p["ret_1d"] = (p["close_1330"] - p["prev_close"]) / p["prev_close"] * 100.0
    p["next_0900"] = g["open_0900"].shift(-1)
    p["next_vwap30"] = g["vwap_0930"].shift(-1)
    p["next_date"] = g["date"].shift(-1)
    dates = sorted(p["date"].unique())
    nxt = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    p = p[p["next_date"] == p["date"].map(nxt)].copy()

    # 動能/強勢代理 (尾盤漲 4%~8.8%, 排除一字鎖或弱勢)
    mom = p[p["code"].str.match(r"^[1-9]\d{3}$") & p["ret_1d"].between(4.0, 8.8) & p["next_0900"].notna() & p["next_vwap30"].notna()].copy()
    mom["r_0900"] = (mom["next_0900"] - mom["close_1330"]) / mom["close_1330"] * 100.0
    mom["r_0930"] = (mom["next_vwap30"] - mom["close_1330"]) / mom["close_1330"] * 100.0
    d = mom.groupby("date")[["r_0900", "r_0930"]].mean().dropna()
    s0 = a5.calc_stat(d["r_0900"] - 0.25)
    s3 = a5.calc_stat(d["r_0930"] - 0.25)
    return [
        "⏱️ <b>現有5m實測：09:00開盤出 vs 09:00~09:30均價出 (扣0.25%)</b>",
        f"• 樣本：{dates[0]}~{dates[-1]} ({len(d)}日, 強勢4~8.8%隔日沖)",
        f"• 09:00 開盤出：累計 <b>{s0[1]:+.2f}%</b>｜PF {s0[2]}｜勝率 {s0[3]}%｜MDD {s0[4]}%",
        f"• 09:00~09:30 均價出：累計 <b>{s3[1]:+.2f}%</b>｜PF {s3[2]}｜勝率 {s3[3]}%｜MDD {s3[4]}%",
    ]


def main():
    lines = ["🔬 <b>濾網升級 ＋ 09:00~09:30 均價出場驗證</b>", "━━━━━━━━━━━━━━"]
    lines.extend(eval_5y_variants())
    lines.append("━━━━━━━━━━━━━━")
    lines.extend(eval_5m_0900_0930())
    report = "\n".join(lines)
    print(report)
    a5.send_tg(report)


if __name__ == "__main__":
    main()
