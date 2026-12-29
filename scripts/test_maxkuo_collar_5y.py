import math, os, re, warnings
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

def bs_price(S, K, T, r, sigma, is_call=True):
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if is_call else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    ncdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    return (S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d2)) if is_call else (K * math.exp(-r * T) * ncdf(-d2) - S * ncdf(-d1))

def calc_stats(w_ret: pd.Series):
    s = pd.Series(w_ret).fillna(0.0)
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    mdd = float((pk - eq).max())
    std = float(s.std())
    sharpe = (float(s.mean()) / std * np.sqrt(50.0)) if std > 0 else 0.0
    wr = float((s > 0).mean() * 100.0) if len(s) else 0.0
    return round(float(s.sum()), 1), round(float(s.mean()) * 50.0, 1), round(sharpe, 2), round(mdd, 1), round(wr, 1)

def main():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx.sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")
    day = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].dropna(subset=["close"])

    c1330 = day[day["hhmm"] <= 1330].groupby("date")["close"].last()
    settle = day[(day["hhmm"] >= 1300) & (day["hhmm"] <= 1330)].groupby("date")["close"].mean()
    d = pd.DataFrame({"c": c1330, "settle": settle}).dropna().sort_index()
    d["ret1"] = d["c"].pct_change() * 100.0
    d["ma20"] = d["c"].rolling(20).mean()
    d["rv20"] = d["ret1"].rolling(20).std() * np.sqrt(242.0)
    d["rv5"] = d["ret1"].rolling(5).std() * np.sqrt(242.0)
    d = d[d.index >= "2022-01-01"].dropna(subset=["rv20", "ma20"]).copy()

    # 切出每週三為週選結算點，並標記每月第 3 個週三 (或該月第 3 週) 為月結算換倉日
    d["dt"] = pd.to_datetime(d.index)
    d["iso_yw"] = d["dt"].dt.strftime("%G-%V")
    d["wed_dist"] = (d["dt"].dt.weekday - 2).abs()
    weds = d.sort_values(["iso_yw", "wed_dist", "dt"]).groupby("iso_yw").first().sort_values("dt")
    wed_dates = [dt.strftime("%Y-%m-%d") for dt in weds["dt"]]

    # 每月標記一次月選 BP 建倉週 (每 4 週建一次月選 -5% BP 保險)
    w_fut, w_bp_cost, w_bp_pay, w_sell_net, w_dates = [], [], [], [], []
    bp_strike, bp_rem_weeks = None, 0

    for i in range(len(wed_dates) - 1):
        d0, d1 = wed_dates[i], wed_dates[i + 1]
        S0, S1 = float(d.loc[d0, "c"]), float(d.loc[d1, "settle"])
        T_w = max(len(d.loc[d0:d1]) - 1, 1) / 242.0
        base_iv = max(float(d.loc[d0, "rv20"]) * 1.18, float(d.loc[d0, "rv5"]) * 1.10, 11.5) / 100.0

        # 1. 台指無限轉倉多單 (1.0x 名目基準，每月換倉扣 0.02%)
        roll_fee = 0.02 if (i % 4 == 0) else 0.0
        fut_r = (S1 - S0) / S0 * 100.0 - roll_fee

        # 2. 月選價外 -5% BP 保險 (每 4 週買 1 次，覆蓋 80% 部位，抱到月結算)
        bp_c, bp_p = 0.0, 0.0
        if i % 4 == 0:
            bp_strike = S0 * 0.95
            bp_c = 0.80 * (bs_price(S0, bp_strike, 20.0 / 242.0, 0.015, base_iv + 0.035, False) / S0 * 100.0 + 0.02)
        if (i % 4 == 3) and (bp_strike is not None):
            bp_p = 0.80 * (max(0.0, bp_strike - S1) / S0 * 100.0)

        # 3. 週選收租：每週賣 +2.5% SC (覆蓋 80% 多單)；若跌破 MA20 或低波動 (RV20<16%) 額外賣 -3.0% SP (40% 部位)
        K_sc = S0 * 1.025
        sc_prem = 0.80 * (bs_price(S0, K_sc, T_w, 0.015, base_iv, True) / S0 * 100.0 - 0.02)
        sc_pay = 0.80 * (max(0.0, S1 - K_sc) / S0 * 100.0)

        sp_net = 0.0
        if (S0 < float(d.loc[d0, "ma20"])) or (float(d.loc[d0, "rv20"]) < 16.0):
            K_sp = S0 * 0.97
            sp_prem = 0.40 * (bs_price(S0, K_sp, T_w, 0.015, base_iv + 0.025, False) / S0 * 100.0 - 0.02)
            sp_pay = 0.40 * (max(0.0, K_sp - S1) / S0 * 100.0)
            sp_net = sp_prem - sp_pay

        w_fut.append(fut_r)
        w_bp_cost.append(bp_c)
        w_bp_pay.append(bp_p)
        w_sell_net.append(sc_prem - sc_pay + sp_net)
        w_dates.append(d1)

    res = pd.DataFrame({
        "fut": w_fut, "bp_cost": w_bp_cost, "bp_pay": w_bp_pay, "sell_net": w_sell_net
    }, index=w_dates)
    res["opt_net"] = res["sell_net"] + res["bp_pay"] - res["bp_cost"]
    res["strat_1x"] = res["fut"] + res["opt_net"]
    res["yr"] = res.index.str.slice(0, 4)

    tot_bp_cost = float(res["bp_cost"].sum())
    tot_sell_net = float(res["sell_net"].sum())
    rec_rate = (tot_sell_net / tot_bp_cost * 100.0) if tot_bp_cost > 0 else 0.0

    lines = [
        "📊 <b>@maxkuo1989 結構 5年量化還原 (台指無限轉倉＋月選-5% BP＋週選SC/SP收租)</b>",
        "━━━━━━━━━━━━━━",
        f"• 5年 BP 總保費成本：{tot_bp_cost:.1f}%｜週選 SC/SP 淨收租：{tot_sell_net:+.1f}%｜<b>BP 淨回收率：{rec_rate:.1f}%</b>",
        "",
        "<b>📌 1. 基準對照與槓桿壓測 (2022~2026，單利累計%)</b>",
    ]
    for name, ser in [
        ("純台指無限轉倉 (1x 基準)", res["fut"]),
        ("MaxKuo 結構 (1x 溫和版)", res["strat_1x"]),
        ("MaxKuo 結構 (2x 進階版)", res["strat_1x"] * 2.0),
        ("MaxKuo 結構 (4x 原版高槓桿)", res["strat_1x"] * 4.0),
    ]:
        cum, ann, sh, mdd, wr = calc_stats(ser)
        lines.append(f"• {name}：累計 <b>{cum:+.1f}%</b>｜年化 {ann:+.1f}%｜Sharpe <b>{sh:.2f}</b>｜MDD <b>{mdd:.1f}%</b>｜週勝率 {wr:.1f}%")

    lines.append("")
    lines.append("<b>📅 逐年拆解 (1x 基準：純期貨 vs. MaxKuo 結構)</b>")
    for yr, grp in res.groupby("yr"):
        f_sum = float(grp["fut"].sum())
        s_sum = float(grp["strat_1x"].sum())
        o_sum = float(grp["opt_net"].sum())
        _, _, _, s_mdd, _ = calc_stats(grp["strat_1x"])
        _, _, _, f_mdd, _ = calc_stats(grp["fut"])
        lines.append(f"• {yr}：純期貨 {f_sum:+.1f}% (MDD {f_mdd:.1f}%) ➔ 結構版 <b>{s_sum:+.1f}%</b> (MDD {s_mdd:.1f}%｜期權貢獻 {o_sum:+.1f}%)")

    lines.append("<i>註：選擇權端採 BS×歷史RV溢價校準估計，實盤仍須考量保證金維持率與跳空滑價。</i>")
    report = "\n".join(lines)
    print(report)
    send_tg_safe(report)

if __name__ == "__main__":
    main()
