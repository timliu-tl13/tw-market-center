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

def build_legs(gap_thr=0.30, stop_mult=1.0015, ma_filter_on=True, cost_pct=0.03):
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

    base = day.groupby("date").agg(o0845=("open", "first"), c1345=("close", "last"))
    o0900 = day[day["hhmm"] >= 900].groupby("date")["open"].first().rename("o0900")
    w915 = day[day["hhmm"] <= 915].groupby("date").agg(c0915=("close", "last"), h0915=("high_p", "max"))
    aft915 = day[(day["hhmm"] > 915) & (day["hhmm"] <= 1325)].groupby("date").agg(aft915_h=("high_p", "max"), c1325=("close", "last"))
    c1330 = day[day["hhmm"] <= 1330].groupby("date")["close"].last().rename("c1330")

    d = base.join([o0900, w915, aft915, c1330]).dropna()
    d["ma20"] = d["c1330"].rolling(20).mean()
    d["ma60"] = d["c1330"].rolling(60).mean()
    d["day_ret"] = (d["c1330"] - d["o0900"]) / d["o0900"] * 100.0
    d["on_gross"] = (d["o0900"].shift(-1) - d["c1330"]) / d["c1330"] * 100.0
    d = d[d.index >= "2022-01-01"].dropna(subset=["on_gross", "ma60"]).copy()

    if ma_filter_on:
        m_on = (d["c1330"] > d["ma60"]) | ((d["c1330"] > d["ma20"]) & (d["day_ret"] > -1.5))
        on_r = np.where(m_on, d["on_gross"] - cost_pct, 0.0)
    else:
        on_r = d["on_gross"].to_numpy(float) - cost_pct

    m_bk3 = (d["c1330"].shift(1) < d["ma20"].shift(1)) & (d["c0915"] < d["o0845"]) & (d["c0915"] < d["o0900"])
    stop_px = d["h0915"] * stop_mult
    stopped = d["aft915_h"] >= stop_px
    bk_raw = np.where(stopped, (d["c0915"] - stop_px) / d["c0915"] * 100.0 - (cost_pct + 0.01),
                      (d["c0915"] - d["c1325"]) / d["c0915"] * 100.0 - cost_pct)
    bk_r = np.where(m_bk3, bk_raw, 0.0)
    return d.index.to_numpy(), on_r + bk_r

def main():
    dates, r = build_legs(cost_pct=0.03)
    n = len(r)
    obs_sum = float(r.sum())

    # G1: IS/OOS 與 3 等分
    split = int(n * 0.6)
    is_sum, oos_sum = float(r[:split].sum()), float(r[split:].sum())
    oos_pf = pf_val(r[split:])
    thirds = [float(x.sum()) for x in np.array_split(r, 3)]
    g1_ok = (is_sum > 0) and (oos_sum > 0) and (oos_pf >= 1.15) and (sum(x > 0 for x in thirds) >= 2)

    # G2: 去 Top 5% 與 2x 成本 (約 0.06% 摩擦)
    top_k = max(1, int(np.ceil(n * 0.05)))
    r_no_top = np.delete(r, np.argsort(r)[-top_k:])
    _, r_2x = build_legs(cost_pct=0.06)
    g2_ok = (pf_val(r_no_top) >= 1.05) and (pf_val(r_2x) >= 1.10)

    # G3: 2D 參數高原 (停損係數 x 成本/滑價鄰域)
    grid_pfs = []
    for sm in (0.9985, 1.0000, 1.0015, 1.0030):
        for cp in (0.025, 0.035):
            _, rg = build_legs(stop_mult=sm, cost_pct=cp)
            grid_pfs.append(pf_val(rg))
    g3_ok = all(p > 1.0 for p in grid_pfs) and (float(np.median(grid_pfs)) >= 1.15)

    # G4 & G5: 5,000 次置換與環狀區塊重抽
    rng = np.random.default_rng(42)
    perm_sums = np.array([rng.permutation(r).sum() for _ in range(5000)])
    p_val = float((perm_sums >= obs_sum).mean())
    g4_ok = p_val <= 0.05

    blk = 10
    n_blk = int(np.ceil(n / blk))
    mc_mdds, mc_sums = [], []
    for _ in range(5000):
        starts = rng.integers(0, n, size=n_blk)
        idx = np.concatenate([np.arange(s, s + blk) % n for s in starts])[:n]
        samp = r[idx]
        mc_mdds.append(mdd_val(samp))
        mc_sums.append(float(samp.sum()))
    mc95_mdd = float(np.percentile(mc_mdds, 95))
    mc99_mdd = float(np.percentile(mc_mdds, 99))
    pos_rate = float((np.array(mc_sums) > 0).mean() * 100.0)

    # 8% 微擾雜訊
    noise_pfs = [pf_val(r * (1.0 + rng.normal(0, 0.08, size=n))) for _ in range(200)]
    p05_noise_pf = float(np.percentile(noise_pfs, 5))
    g5_ok = (mc95_mdd <= 25.0) and (pos_rate >= 90.0) and (p05_noise_pf >= 1.05)

    score = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    msg = (
        f"🧪 <b>DUAL_TMF 五關＋蒙地卡羅審計 ({score}/5 關)</b>\n"
        f"• G1 分段存活：{'✅' if g1_ok else '❌'} IS {is_sum:+.1f}% / OOS {oos_sum:+.1f}% (PF {oos_pf:.2f}) / 3段 {[round(x,1) for x in thirds]}\n"
        f"• G2 去極端＆2x成本：{'✅' if g2_ok else '❌'} 去Top5% PF {pf_val(r_no_top):.2f} / 2x成本 PF {pf_val(r_2x):.2f}\n"
        f"• G3 2D高原：{'✅' if g3_ok else '❌'} 中位PF {float(np.median(grid_pfs)):.2f}\n"
        f"• G4 置換檢定：{'✅' if g4_ok else '❌'} p = {p_val:.4f}\n"
        f"• G5 環狀MC5000：{'✅' if g5_ok else '❌'} MC95 MDD {mc95_mdd:.1f}% / MC99 {mc99_mdd:.1f}% / 正路徑 {pos_rate:.1f}% / 8%雜訊P05-PF {p05_noise_pf:.2f}"
    )
    print(msg)
    send_tg_safe(msg)

if __name__ == "__main__":
    main()
