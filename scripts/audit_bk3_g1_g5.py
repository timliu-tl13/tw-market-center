import os, re, warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def send_tg_safe(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text[:3800], "parse_mode": "HTML"}, timeout=15)
    if r.status_code != 200:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": re.sub(r"<[^>]+>", "", text)[:3800]}, timeout=15)

def pf_val(arr):
    a = np.asarray(arr, dtype=float)
    a = a[a != 0]
    if len(a) == 0:
        return 0.0
    gp, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
    return gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)

def mdd_val(arr):
    eq = np.cumsum(np.asarray(arr, dtype=float))
    if len(eq) == 0:
        return 0.0
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    return float((pk - eq).max())

def load_bk3_df(ma_win=20, stop_mult=1.0015, cost_pct=0.03):
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx.sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    for c in ("open", "close"):
        tx[c] = pd.to_numeric(tx[c], errors="coerce")
    h_col = "high" if "high" in tx.columns else ("max" if "max" in tx.columns else None)
    tx["high_p"] = pd.to_numeric(tx[h_col], errors="coerce") if h_col else tx[["open", "close"]].max(axis=1)
    day = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].dropna(subset=["open", "close"])

    base = day.groupby("date").agg(o0845=("open", "first"))
    o0900 = day[day["hhmm"] >= 900].groupby("date")["open"].first().rename("o0900")
    w915 = day[day["hhmm"] <= 915].groupby("date").agg(c0915=("close", "last"), h0915=("high_p", "max"))
    aft915 = day[(day["hhmm"] > 915) & (day["hhmm"] <= 1325)].groupby("date").agg(aft915_h=("high_p", "max"), c1325=("close", "last"))
    c1330 = day[day["hhmm"] <= 1330].groupby("date")["close"].last().rename("c1330")

    d = base.join([o0900, w915, aft915, c1330]).dropna()
    d["prev_c"] = d["c1330"].shift(1)
    d["prev_ma"] = d["c1330"].rolling(ma_win).mean().shift(1)
    d["gap_pct"] = (d["o0900"] - d["prev_c"]) / d["prev_c"] * 100.0
    d["weekday"] = pd.to_datetime(d.index).weekday
    d = d[d.index >= "2022-01-01"].dropna(subset=["prev_c", "prev_ma"]).copy()

    stop_px = d["h0915"] * stop_mult
    stopped = d["aft915_h"] >= stop_px
    d["all_short_r"] = np.where(
        stopped,
        (d["c0915"] - stop_px) / d["c0915"] * 100.0 - (cost_pct + 0.01),
        (d["c0915"] - d["c1325"]) / d["c0915"] * 100.0 - cost_pct,
    )
    d["sig"] = (d["prev_c"] < d["prev_ma"]) & (d["c0915"] < d["o0845"]) & (d["c0915"] < d["o0900"])
    d["ret"] = np.where(d["sig"], d["all_short_r"], 0.0)
    # 100萬台幣本金、固定 1 口微台 (10元/點) 之帳戶淨值報酬率(%)
    d["eq_ret_1tmf"] = d["ret"] * (d["c0915"] * 10.0 / 1_000_000.0)
    return d

def main():
    d = load_bk3_df(ma_win=20, stop_mult=1.0015, cost_pct=0.03)
    r = d["ret"].to_numpy(float)
    r_eq = d["eq_ret_1tmf"].to_numpy(float)
    all_r = d["all_short_r"].to_numpy(float)
    sig = d["sig"].to_numpy(bool)
    n, k = len(r), int(sig.sum())

    # G1: IS/OOS & 3等分
    sp = int(n * 0.6)
    is_sum, oos_sum = float(r[:sp].sum()), float(r[sp:].sum())
    oos_pf = pf_val(r[sp:])
    thirds = [float(x.sum()) for x in np.array_split(r, 3)]
    g1_ok = (is_sum > 0) and (oos_sum > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in thirds) >= 2)

    # G2: 去 Top 5% 大單 & 2x 成本 (約12點摩擦 0.06%)
    act_r = r[sig]
    top_k = max(1, int(np.ceil(len(act_r) * 0.05)))
    no_top_pf = pf_val(np.sort(act_r)[:-top_k])
    d2x = load_bk3_df(cost_pct=0.06)
    pf_2x = pf_val(d2x["ret"])
    g2_ok = (no_top_pf >= 1.05) and (pf_2x >= 1.10)

    # G3: 2D 參數高原 (MA週期 ±15% x 停損係數 ±15%)
    grid_pfs = []
    for mw in (17, 20, 23):
        for sm in (1.0012, 1.0015, 1.0018):
            dg = load_bk3_df(ma_win=mw, stop_mult=sm, cost_pct=0.03)
            grid_pfs.append(pf_val(dg["ret"]))
    g3_ok = all(p > 1.0 for p in grid_pfs) and (float(np.median(grid_pfs)) >= 1.15)

    # G4: 正規訊號遮罩隨機置換 5,000 次 (從全部交易日無放回隨機抽 K 天做相同 09:15->13:25 放空)
    rng = np.random.default_rng(42)
    obs_sum = float(r.sum())
    perm_sums = np.array([rng.choice(all_r, size=k, replace=False).sum() for _ in range(5000)])
    p_val = float((perm_sums >= obs_sum).mean())
    g4_ok = p_val <= 0.05

    # G5: 環狀區塊重抽 5,000 次 (以 100 萬本金 1 口微台實盤校準倉位計 MDD) + 8% 雜訊
    blk = 10
    n_blk = int(np.ceil(n / blk))
    mc_mdd_nom, mc_mdd_1tmf, mc_sums = [], [], []
    for _ in range(5000):
        starts = rng.integers(0, n, size=n_blk)
        idx = np.concatenate([np.arange(s, s + blk) % n for s in starts])[:n]
        mc_mdd_nom.append(mdd_val(r[idx]))
        mc_mdd_1tmf.append(mdd_val(r_eq[idx]))
        mc_sums.append(float(r[idx].sum()))
    mc95_nom = float(np.percentile(mc_mdd_nom, 95))
    mc95_1tmf = float(np.percentile(mc_mdd_1tmf, 95))
    mc99_1tmf = float(np.percentile(mc_mdd_1tmf, 99))
    pos_rate = float((np.array(mc_sums) > 0).mean() * 100.0)
    noise_pfs = [pf_val(act_r * (1.0 + rng.normal(0, 0.08, size=len(act_r)))) for _ in range(300)]
    p05_noise = float(np.percentile(noise_pfs, 5))
    g5_ok = (mc95_1tmf <= 8.0) and (mc99_1tmf <= 12.0) and (pos_rate >= 90.0) and (p05_noise >= 1.05)

    # 與既有 I2b 重疊度檢查 (I2b 軌一需跳空>=+0.15% 且週三休兵)
    bk_days = d[d["sig"]]
    wed_cnt = int((bk_days["weekday"] == 2).sum())
    gap_up_cnt = int((bk_days["gap_pct"] >= 0.15).sum())
    i2b_proxy_overlap = int(((bk_days["weekday"] != 2) & (bk_days["gap_pct"] >= 0.15)).sum())
    wed_ret = float(bk_days[bk_days["weekday"] == 2]["ret"].sum())
    non_wed_ret = float(bk_days[bk_days["weekday"] != 2]["ret"].sum())

    score = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    msg = (
        f"🛡️ <b>BK3 單腿正規五關審計 ({score}/5 關｜{k}筆｜總計 {obs_sum:+.1f}%｜PF {pf_val(r):.2f})</b>\n"
        f"• G1 分段存活：{'✅' if g1_ok else '❌'} IS {is_sum:+.1f}% / OOS {oos_sum:+.1f}% (PF {oos_pf:.2f}) / 3段 {[round(x,1) for x in thirds]}\n"
        f"• G2 去極端＆2x成本：{'✅' if g2_ok else '❌'} 去Top5% PF {no_top_pf:.2f} / 2x成本 PF {pf_2x:.2f}\n"
        f"• G3 2D高原：{'✅' if g3_ok else '❌'} 9組全正={all(p>1 for p in grid_pfs)} / 中位PF {float(np.median(grid_pfs)):.2f}\n"
        f"• G4 正規訊號置換(5000次)：{'✅' if g4_ok else '❌'} <b>p = {p_val:.4f}</b>\n"
        f"• G5 環狀MC5000(100萬×1口微台)：{'✅' if g5_ok else '❌'} MC95 MDD <b>{mc95_1tmf:.2f}%</b> (名目{mc95_nom:.1f}%) / MC99 {mc99_1tmf:.2f}% / 正路徑 {pos_rate:.1f}% / 8%雜訊P05-PF {p05_noise:.2f}\n"
        f"━━━━━━━━━━━━━━\n"
        f"🔍 <b>與 I2b 重疊度與週三效應檢查</b>\n"
        f"• 落於 I2b 軌一跳空開高區間(≥+0.15%且非週三)：<b>{i2b_proxy_overlap}/{k} 筆 ({i2b_proxy_overlap/max(k,1)*100:.1f}%)</b>\n"
        f"• 週三結算日觸發：{wed_cnt} 筆 (合計 {wed_ret:+.1f}%) vs 非週三 {k-wed_cnt} 筆 (合計 {non_wed_ret:+.1f}%)"
    )
    print(msg)
    send_tg_safe(msg)

if __name__ == "__main__":
    main()
