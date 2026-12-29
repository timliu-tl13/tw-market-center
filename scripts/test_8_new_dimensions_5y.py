import math, os, re, warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TX_1M_PATH = "data/tx_1m_5y.parquet"
STOCK_5Y_PATH = "data/stock_5y_cache.parquet"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def send_tg_safe(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    chunks, cur, cur_len = [], [], 0
    for line in text.splitlines():
        if cur_len + len(line) + 1 > 3500 and cur:
            chunks.append("\n".join(cur)); cur, cur_len = [], 0
        cur.append(line); cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    for part in chunks:
        r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": part, "parse_mode": "HTML"}, timeout=15)
        if r.status_code != 200:
            requests.post(url, json={"chat_id": TG_CHAT_ID, "text": re.sub(r"<[^>]+>", "", part)}, timeout=15)

def calc_m(s: pd.Series, ppy: float = 242.0):
    s = pd.Series(s).fillna(0.0)
    act = s[s != 0]
    if len(act) == 0:
        return {"cum": 0.0, "pf": 0.0, "wr": 0.0, "mdd": 0.0, "sh": 0.0, "n": 0}
    gp, gl = float(act[act > 0].sum()), float(-act[act < 0].sum())
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    std = float(s.std())
    sh = (float(s.mean()) / std * np.sqrt(ppy)) if std > 0 else 0.0
    return {
        "cum": round(float(s.sum()), 1), "pf": round(pf, 2),
        "wr": round(float((act > 0).mean() * 100.0), 1),
        "mdd": round(float((pk - eq).max()), 1), "sh": round(sh, 2), "n": int(len(act)),
    }

def fm(m: dict, unit="趟") -> str:
    return f"累計 <b>{m['cum']:+.1f}%</b>｜Sharpe <b>{m['sh']:.2f}</b>｜PF {m['pf']:.2f}｜MDD {m['mdd']:.1f}%｜勝 {m['wr']:.1f}% ({m['n']}{unit})"

def bs_price(S, K, T, r, sigma, is_call=True):
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if is_call else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    ncdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    return (S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d2)) if is_call else (K * math.exp(-r * T) * ncdf(-d2) - S * ncdf(-d1))

def sim_hedge_1m(o_sub, h_sub, l_sub, S0, S1, trig_pct, exit_pct, max_tr=3):
    up_in, up_out = S0 * (1 + trig_pct / 100), S0 * (1 + exit_pct / 100)
    dn_in, dn_out = S0 * (1 - trig_pct / 100), S0 * (1 - exit_pct / 100)
    pos, ep, pnl, n_tr = 0, 0.0, 0.0, 0
    for k in range(len(o_sub)):
        bo, bh, bl = o_sub[k], h_sub[k], l_sub[k]
        if pos == 0 and n_tr < max_tr:
            if bo >= up_in: pos, ep, n_tr = 1, bo, n_tr + 1
            elif bo <= dn_in: pos, ep, n_tr = -1, bo, n_tr + 1
            elif bh >= up_in: pos, ep, n_tr = 1, up_in, n_tr + 1
            elif bl <= dn_in: pos, ep, n_tr = -1, dn_in, n_tr + 1
        elif pos == 1:
            if bo <= up_out: pnl += 0.6 * ((bo - ep) / S0 * 100 - 0.03); pos = 0
            elif bl <= up_out: pnl += 0.6 * ((up_out - ep) / S0 * 100 - 0.03); pos = 0
        elif pos == -1:
            if bo >= dn_out: pnl += 0.6 * ((ep - bo) / S0 * 100 - 0.03); pos = 0
            elif bh >= dn_out: pnl += 0.6 * ((ep - dn_out) / S0 * 100 - 0.03); pos = 0
    if pos == 1: pnl += 0.6 * ((S1 - ep) / S0 * 100 - 0.03)
    elif pos == -1: pnl += 0.6 * ((ep - S1) / S0 * 100 - 0.03)
    return pnl

def main():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx.sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    for c in ("open", "close"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    hc = "high" if "high" in tx.columns else ("max" if "max" in tx.columns else None)
    lc = "low" if "low" in tx.columns else ("min" if "min" in tx.columns else None)
    tx["hp"] = pd.to_numeric(tx[hc], errors="coerce") if hc else tx[["open", "close"]].max(axis=1)
    tx["lp"] = pd.to_numeric(tx[lc], errors="coerce") if lc else tx[["open", "close"]].min(axis=1)
    day = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].dropna(subset=["open", "close"]).query("open>0 and close>0").copy()

    o845 = day.groupby("date")["open"].first().rename("o0845")
    o900 = day[day["hhmm"] >= 900].groupby("date")["open"].first().rename("o0900")
    w915 = day[day["hhmm"] <= 915].groupby("date").agg(c0915=("close", "last"), h0915=("hp", "max"))
    w930 = day[day["hhmm"] <= 930].groupby("date").agg(c0930=("close", "last"))
    w945 = day[day["hhmm"] <= 945].groupby("date").agg(c0945=("close", "last"), h0945=("hp", "max"), l0945=("lp", "min"))
    a915 = day[(day["hhmm"] > 915) & (day["hhmm"] <= 1325)].groupby("date").agg(a915_h=("hp", "max"), c1325=("close", "last"))
    a945 = day[(day["hhmm"] > 945) & (day["hhmm"] <= 1325)].groupby("date").agg(a945_h=("hp", "max"), a945_l=("lp", "min"))
    c1330 = day[day["hhmm"] <= 1330].groupby("date")["close"].last().rename("c1330")
    settle = day[(day["hhmm"] >= 1300) & (day["hhmm"] <= 1330)].groupby("date")["close"].mean().rename("settle")

    d = pd.concat([o845, o900, w915, w930, w945, a915, a945, c1330, settle], axis=1).dropna()
    d["ret1"] = d["c1330"].pct_change() * 100.0
    d["ma20"] = d["c1330"].rolling(20).mean()
    d["ma60"] = d["c1330"].rolling(60).mean()
    d["rv20"] = d["ret1"].rolling(20).std() * np.sqrt(242.0)
    d["rv5"] = d["ret1"].rolling(5).std() * np.sqrt(242.0)
    d["on_gross"] = (d["o0900"].shift(-1) - d["c1330"]) / d["c1330"] * 100.0
    d["wday"] = pd.to_datetime(d.index).weekday
    d_eval = d[d.index >= "2022-01-01"].dropna(subset=["ma60", "rv20", "on_gross"]).copy()

    # --- 領域三：低波動日盤微結構 (前日 RV20 < 16%) ---
    low_vol_prev = d_eval["rv20"].shift(1) < 16.0
    r930 = (d_eval["c0930"] - d_eval["o0845"]) / d_eval["o0845"] * 100.0

    m_d3a = low_vol_prev & r930.between(0.35, 0.90) & (d_eval["c0945"] < d_eval["c0930"])
    sp_a = d_eval["h0945"] * 1.0012
    raw_a = np.where(d_eval["a945_h"] >= sp_a, (d_eval["c0945"] - sp_a) / d_eval["c0945"] * 100 - 0.04, (d_eval["c0945"] - d_eval["c1325"]) / d_eval["c0945"] * 100 - 0.03)
    s_d3a = pd.Series(np.where(m_d3a, raw_a, 0.0), index=d_eval.index)

    m_d3b = low_vol_prev & (d_eval["c1330"].shift(1) > d_eval["ma60"].shift(1)) & r930.between(-0.90, -0.30) & (d_eval["c0945"] > d_eval["c0930"])
    sp_b = d_eval["l0945"] * 0.9988
    raw_b = np.where(d_eval["a945_l"] <= sp_b, (sp_b - d_eval["c0945"]) / d_eval["c0945"] * 100 - 0.04, (d_eval["c1325"] - d_eval["c0945"]) / d_eval["c0945"] * 100 - 0.03)
    s_d3b = pd.Series(np.where(m_d3b, raw_b, 0.0), index=d_eval.index)

    # --- 領域四：非對稱只減不加閘門 vs 高低波雙態切換機 ---
    m_bk3 = (d_eval["wday"] != 2) & (d_eval["c1330"].shift(1) < d_eval["ma20"].shift(1)) & (d_eval["c0915"] < d_eval["o0845"]) & (d_eval["c0915"] < d_eval["o0900"])
    sp_bk = d_eval["h0915"] * 1.0015
    raw_bk = np.where(d_eval["a915_h"] >= sp_bk, (d_eval["c0915"] - sp_bk) / d_eval["c0915"] * 100 - 0.04, (d_eval["c0915"] - d_eval["c1325"]) / d_eval["c0915"] * 100 - 0.03)
    s_bk3_nowed = pd.Series(np.where(m_bk3, raw_bk, 0.0), index=d_eval.index)

    day_ret = (d_eval["c1330"] - d_eval["o0900"]) / d_eval["o0900"] * 100.0
    m_on = (d_eval["c1330"] > d_eval["ma60"]) | ((d_eval["c1330"] > d_eval["ma20"]) & (day_ret > -1.5))
    s_on = pd.Series(np.where(m_on, d_eval["on_gross"] - 0.03, 0.0), index=d_eval.index)
    cap_mult = np.where(d_eval["rv20"] > 22.0, 0.5, 1.0)
    s_d4a = s_on * cap_mult + s_bk3_nowed
    s_d4b = pd.Series(np.where(~low_vol_prev, s_bk3_nowed, s_d3a + s_d3b), index=d_eval.index)

    # --- 領域五：週二末日 1-DTE 雙賣 vs 低波專屬週選 B2 ---
    m1 = day[day["date"] >= "2022-01-01"].sort_values(["date", "hhmm"]).reset_index(drop=True)
    ymd_arr = m1["date"].str.replace("-", "").astype(np.int64).to_numpy() * 10000 + m1["hhmm"].astype(np.int64).to_numpy()
    o_arr, h_arr, l_arr = m1["open"].to_numpy(float), m1["hp"].to_numpy(float), m1["lp"].to_numpy(float)

    dt_idx = pd.to_datetime(d_eval.index)
    yw = dt_idx.strftime("%G-%V")
    wed_df = pd.DataFrame({"dt": dt_idx, "yw": yw, "dist": np.abs(dt_idx.weekday - 2)}, index=d_eval.index)
    weds = wed_df.sort_values(["yw", "dist", "dt"]).groupby("yw").first().sort_values("dt")
    wed_list = [x.strftime("%Y-%m-%d") for x in weds["dt"]]
    all_d_list = list(d_eval.index)

    r_1dte, r_lv_vrp = [], []
    for i in range(1, len(wed_list)):
        w_cur = wed_list[i]
        idx_w = all_d_list.index(w_cur)
        if idx_w >= 1:
            tue_d = all_d_list[idx_w - 1]
            S0_t, S1_w = float(d_eval.loc[tue_d, "c1330"]), float(d_eval.loc[w_cur, "settle"])
            iv_t = max(float(d_eval.loc[tue_d, "rv20"]) * 1.18, float(d_eval.loc[tue_d, "rv5"]) * 1.10, 11.5) / 100.0
            Kc1, Kp1 = S0_t * 1.015, S0_t * 0.985
            prem1 = (bs_price(S0_t, Kc1, 1.0 / 242.0, 0.015, iv_t, True) + bs_price(S0_t, Kp1, 1.0 / 242.0, 0.015, iv_t + 0.02, False)) / S0_t * 100 - 0.035
            pay1 = (max(0.0, S1_w - Kc1) + max(0.0, Kp1 - S1_w)) / S0_t * 100
            k0, k1 = int(tue_d.replace("-", "")) * 10000 + 1331, int(w_cur.replace("-", "")) * 10000 + 1325
            i0, i1 = np.searchsorted(ymd_arr, k0, "left"), np.searchsorted(ymd_arr, k1, "right")
            hp1 = sim_hedge_1m(o_arr[i0:i1], h_arr[i0:i1], l_arr[i0:i1], S0_t, S1_w, 1.1, 0.7, 2)
            r_1dte.append(prem1 - pay1 + hp1)

        w_prev = wed_list[i - 1]
        if float(d_eval.loc[w_prev, "rv20"]) < 18.0:
            S0_w, S1_w = float(d_eval.loc[w_prev, "c1330"]), float(d_eval.loc[w_cur, "settle"])
            T_w = max(len(d_eval.loc[w_prev:w_cur]) - 1, 1) / 242.0
            iv_w = max(float(d_eval.loc[w_prev, "rv20"]) * 1.18, float(d_eval.loc[w_prev, "rv5"]) * 1.10, 11.5) / 100.0
            Kc, Kp = S0_w * 1.03, S0_w * 0.97
            prem = (bs_price(S0_w, Kc, T_w, 0.015, iv_w, True) + bs_price(S0_w, Kp, T_w, 0.015, iv_w + 0.025, False)) / S0_w * 100 - 0.04
            pay = (max(0.0, S1_w - Kc) + max(0.0, Kp - S1_w)) / S0_w * 100
            k0, k1 = int(w_prev.replace("-", "")) * 10000 + 1331, int(w_cur.replace("-", "")) * 10000 + 1325
            i0, i1 = np.searchsorted(ymd_arr, k0, "left"), np.searchsorted(ymd_arr, k1, "right")
            hp = sim_hedge_1m(o_arr[i0:i1], h_arr[i0:i1], l_arr[i0:i1], S0_w, S1_w, 2.2, 1.6, 3)
            r_lv_vrp.append(prem - pay + hp)

    # --- 領域二：可成交個股隔日沖 (±8.0%內無漲跌停鎖死) ---
    st = pd.read_parquet(STOCK_5Y_PATH)
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].str.match(r"^[1-9]\d{3}$")].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    hc_s = "max" if "max" in st.columns else ("high" if "high" in st.columns else "close")
    lc_s = "min" if "min" in st.columns else ("low" if "low" in st.columns else "close")
    for c in ("open", "close", "Trading_money", hc_s, lc_s): st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna(subset=["open", "close", "Trading_money"]).query("open>0 and close>0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])

    g = st.groupby("code", group_keys=False)
    st["prev_c"] = g["close"].shift(1)
    st["next_o"] = g["open"].shift(-1)
    st["ret1"] = (st["close"] / st["prev_c"] - 1) * 100
    st["on_g"] = (st["next_o"] / st["close"] - 1) * 100
    rng_s = (st[hc_s] - st[lc_s]).replace(0, np.nan)
    st["cpos"] = ((st["close"] - st[lc_s]) / rng_s).fillna(0.5)
    st["amp"] = (st[hc_s] - st[lc_s]) / st["prev_c"] * 100
    st["amp10"] = g["amp"].transform(lambda x: x.rolling(10).mean().shift(1))
    st["h10"] = g["close"].transform(lambda x: x.rolling(10).max().shift(1))
    st["ma20"] = g["close"].transform(lambda x: x.rolling(20).mean())
    st["ret20_prev"] = g["close"].transform(lambda x: x.pct_change(20).shift(1) * 100)
    st["turn_e8"] = st["Trading_money"] / 1e8
    st["tma20"] = g["turn_e8"].transform(lambda x: x.rolling(20, min_periods=10).mean())
    st["vr20"] = st["turn_e8"] / st["tma20"].replace(0, np.nan)

    st = st[(st["date"] >= "2022-01-01") & st["on_g"].between(-11.0, 11.0) & st["ret1"].between(-8.0, 8.0)].copy()
    st = st.join(d_eval[["c1330", "ma20", "ma60"]].rename(columns={"c1330": "tx_c", "ma20": "tx_m20", "ma60": "tx_m60"}), on="date")

    # D2-A: 強勢股急跌錯殺反彈 (前日>MA20 & 20日漲>5% & 均量>=5億, 當日跌-3%~-7.5%未鎖死)
    c_2a = st[(st["tma20"] >= 5.0) & (st["prev_c"] > st["ma20"]) & (st["ret20_prev"] > 5.0) & st["ret1"].between(-7.5, -3.0) & (st["cpos"] >= 0.15) & (st["tx_c"] > st["tx_m60"])]
    g_2a = c_2a.sort_values(["date", "ret1"]).groupby("date").head(2).groupby("date")["on_g"].mean().reindex(d_eval.index)
    s_2a_spot = (g_2a - 0.35).fillna(0.0)
    s_2a_ssf = (g_2a - 0.10).fillna(0.0)

    # D2-B: 低波壓縮溫和突破 (均量>=10億個股期池, 前10日均振幅<3.2%, 當日漲1.5~5.5%破10日高且收高)
    c_2b = st[(st["tma20"] >= 10.0) & (st["amp10"] < 3.2) & (st["close"] > st["h10"]) & st["ret1"].between(1.5, 5.5) & (st["cpos"] >= 0.75) & (st["vr20"] >= 1.3) & (st["tx_c"] > st["tx_m20"])]
    g_2b = c_2b.sort_values(["date", "vr20"], ascending=[True, False]).groupby("date").head(2).groupby("date")["on_g"].mean().reindex(d_eval.index)
    s_2b_spot = (g_2b - 0.35).fillna(0.0)
    s_2b_ssf = (g_2b - 0.10).fillna(0.0)

    lines = [
        "🧭 <b>四大領域 × 8 支新維度策略 5年開腦實證 (2022~2026)</b>",
        "━━━━━━━━━━━━━━",
        "<b>📌 領域二：可成交個股隔日沖 (嚴限漲跌±8%內無鎖死)</b>",
        f"• D2-A 強勢股急跌錯殺反彈(扣現股0.35%)：{fm(calc_m(s_2a_spot), '日')}",
        f"  └ 若改用個股期摩擦(扣0.10%)：{fm(calc_m(s_2a_ssf), '日')}",
        f"• D2-B 低波壓縮溫和突破(扣現股0.35%)：{fm(calc_m(s_2b_spot), '日')}",
        f"  └ 若改用熱門個股期(≥10億,扣0.10%)：{fm(calc_m(s_2b_ssf), '日')}",
        "",
        "<b>📌 領域三：低波動死魚盤(RV20&lt;16%) 日盤均值回歸</b>",
        f"• D3-A 低波早盤急拉衰竭短空(09:45➔13:25)：{fm(calc_m(s_d3a))}",
        f"• D3-B 低波慢牛早盤急殺翻多(09:45➔13:25)：{fm(calc_m(s_d3b))}",
        "",
        "<b>📌 領域四：波動度風控新維度 (附加 BK3週三休 基準)</b>",
        f"• 升級版 BK3 (加入週三休兵)：{fm(calc_m(s_bk3_nowed))}",
        f"• D4-A 非對稱只減不加(RV&gt;22%隔夜縮半+BK3)：{fm(calc_m(s_d4a))}",
        f"• D4-B 高低波雙態切換機(高波BK3 / 低波D3回歸)：{fm(calc_m(s_d4b))}",
        "",
        "<b>📌 領域五：週選低波收租新結構 (1分K對沖路徑｜BS校準)</b>",
        f"• D5-A 週二13:30末日24h雙賣(±1.5%+對沖)：{fm(calc_m(pd.Series(r_1dte), 50.0), '週')}",
        f"• D5-B 低波專屬(RV20&lt;18%才雙賣±3%+B2對沖)：{fm(calc_m(pd.Series(r_lv_vrp), 50.0), '週')}",
    ]
    rep = "\n".join(lines)
    print(rep)
    send_tg_safe(rep)

if __name__ == "__main__":
    main()
