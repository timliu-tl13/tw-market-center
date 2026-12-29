import glob, os, re, warnings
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
    chunks, cur, clen = [], [], 0
    for line in text.splitlines():
        if clen + len(line) + 1 > 3500 and cur:
            chunks.append("\n".join(cur)); cur, clen = [], 0
        cur.append(line); clen += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    for part in chunks:
        r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": part, "parse_mode": "HTML"}, timeout=15)
        if r.status_code != 200:
            requests.post(url, json={"chat_id": TG_CHAT_ID, "text": re.sub(r"<[^>]+>", "", part)}, timeout=15)

def calc_m(arr, ppy=242.0):
    s = pd.Series(arr, dtype=float).fillna(0.0)
    act = s[s != 0]
    if len(act) == 0:
        return {"cum": 0.0, "pf": 0.0, "wr": 0.0, "mdd": 0.0, "sh": 0.0, "n": 0, "avg": 0.0}
    gp, gl = float(act[act > 0].sum()), float(-act[act < 0].sum())
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    std = float(s.std())
    sh = (float(s.mean()) / std * np.sqrt(ppy)) if std > 0 else 0.0
    return {
        "cum": round(float(s.sum()), 1), "pf": round(pf, 2),
        "wr": round(float((act > 0).mean() * 100.0), 1),
        "mdd": round(float((pk - eq).max()), 1), "sh": round(sh, 2),
        "n": int(len(act)), "avg": round(float(act.mean()), 3),
    }

def fm(m: dict, u="趟") -> str:
    return f"累計 <b>{m['cum']:+.1f}%</b>｜Sharpe <b>{m['sh']:.2f}</b>｜PF {m['pf']:.2f}｜MDD {m['mdd']:.1f}%｜勝 {m['wr']:.1f}% ({m['n']}{u}, 均{m['avg']:+.2f}%)"

def prep_tx_k15():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["dt_str"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    for c in ("open", "close"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    hc = "high" if "high" in tx.columns else ("max" if "max" in tx.columns else None)
    lc = "low" if "low" in tx.columns else ("min" if "min" in tx.columns else None)
    tx["hp"] = pd.to_numeric(tx[hc], errors="coerce") if hc else tx[["open", "close"]].max(axis=1)
    tx["lp"] = pd.to_numeric(tx[lc], errors="coerce") if lc else tx[["open", "close"]].min(axis=1)
    tx = tx.dropna(subset=["open", "close"]).query("open>0 and close>0")
    tx["ts"] = pd.to_datetime(tx["dt_str"] + " " + tx["t5"])
    tx = tx.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

    day1m = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)]
    d_daily = day1m.groupby("dt_str").agg(do=("open", "first"), dc=("close", "last"))
    d_daily["ret1"] = d_daily["dc"].pct_change() * 100.0
    d_daily["rv20"] = d_daily["ret1"].rolling(20).std() * np.sqrt(242.0)
    d_daily["next_o0845"] = d_daily["do"].shift(-1)

    tx["b15"] = tx["ts"].dt.floor("15min")
    k15 = tx.groupby("b15").agg(
        dt_str=("dt_str", "first"), hhmm=("hhmm", "first"),
        o=("open", "first"), h=("hp", "max"), l=("lp", "min"), c=("close", "last")
    ).reset_index()
    k15 = k15[k15["dt_str"] >= "2022-01-01"].reset_index(drop=True)

    n15 = k15[(k15["hhmm"] >= 1500) | (k15["hhmm"] < 500)].copy()
    s_dates, cur_sd = [], None
    for h_v, d_v in zip(n15["hhmm"].to_numpy(), n15["dt_str"].to_numpy()):
        if h_v >= 1500: cur_sd = d_v
        s_dates.append(cur_sd)
    n15["sdate"] = s_dates
    return d_daily, k15, n15.dropna(subset=["sdate"]).copy()

def sim_lv_counter(d_daily, k15, n15):
    rv_prev_map = d_daily["rv20"].shift(1).to_dict()
    rv_curr_map = d_daily["rv20"].to_dict()
    eval_idx = sorted(d_daily[d_daily.index >= "2022-01-01"].index)
    lv_day = pd.Series(0.0, index=eval_idx)
    lv_night = pd.Series(0.0, index=eval_idx)

    for dt, grp in k15[(k15["hhmm"] >= 845) & (k15["hhmm"] <= 1330)].groupby("dt_str"):
        rv = rv_prev_map.get(dt, 99.0)
        if pd.isna(rv) or rv >= 16.5 or len(grp) < 12: continue
        oa, ha, la, ca, hma = grp["o"].to_numpy(), grp["h"].to_numpy(), grp["l"].to_numpy(), grp["c"].to_numpy(), grp["hhmm"].to_numpy()
        pos, ep, sp, tp = 0, 0.0, 0.0, 0.0
        for i in range(4, len(ca) - 1):
            if pos == 0 and hma[i] <= 1215:
                ma = ca[max(0, i-6):i].mean()
                dev = (ca[i-1] - ma) / ma * 100.0
                if dev >= 0.35 and ca[i] < oa[i] and ca[i] < ca[i-1]:
                    pos, ep, sp, tp = -1, ca[i], max(ha[i], ha[i-1]) * 1.0012, ma
                elif dev <= -0.35 and ca[i] > oa[i] and ca[i] > ca[i-1]:
                    pos, ep, sp, tp = 1, ca[i], min(la[i], la[i-1]) * 0.9988, ma
            elif pos == -1:
                if ha[i] >= sp: lv_day[dt] = (ep - sp) / ep * 100 - 0.04; pos = 2; break
                if la[i] <= tp: lv_day[dt] = (ep - tp) / ep * 100 - 0.03; pos = 2; break
            elif pos == 1:
                if la[i] <= sp: lv_day[dt] = (sp - ep) / ep * 100 - 0.04; pos = 2; break
                if ha[i] >= tp: lv_day[dt] = (tp - ep) / ep * 100 - 0.03; pos = 2; break
        if pos in (1, -1): lv_day[dt] = (pos * (ca[-1] - ep) / ep * 100) - 0.03

    for sd, grp in n15.groupby("sdate"):
        if sd not in lv_night.index: continue
        pre = grp[(grp["hhmm"] >= 1500) & (grp["hhmm"] <= 2115)]
        rv_now = rv_curr_map.get(sd, 99.0)
        if len(pre) < 8 or pd.isna(rv_now) or rv_now >= 18.0: continue
        no = float(pre["o"].iloc[0])
        oa, ha, la, ca = pre["o"].to_numpy(), pre["h"].to_numpy(), pre["l"].to_numpy(), pre["c"].to_numpy()
        pos, ep, sp, tp = 0, 0.0, 0.0, no
        for i in range(2, len(ca) - 1):
            dev = (ca[i-1] - no) / no * 100.0
            if pos == 0:
                if 0.30 <= dev <= 0.85 and ca[i] < oa[i]:
                    pos, ep, sp, tp = -1, ca[i], max(ha[i], ha[i-1]) * 1.0015, no + (ca[i] - no) * 0.25
                elif -0.85 <= dev <= -0.30 and ca[i] > oa[i]:
                    pos, ep, sp, tp = 1, ca[i], min(la[i], la[i-1]) * 0.9985, no + (ca[i] - no) * 0.25
            elif pos == -1:
                if ha[i] >= sp: lv_night[sd] = (ep - sp) / ep * 100 - 0.04; pos = 2; break
                if la[i] <= tp: lv_night[sd] = (ep - tp) / ep * 100 - 0.03; pos = 2; break
            elif pos == 1:
                if la[i] <= sp: lv_night[sd] = (sp - ep) / ep * 100 - 0.04; pos = 2; break
                if ha[i] >= tp: lv_night[sd] = (tp - ep) / ep * 100 - 0.03; pos = 2; break
        if pos in (1, -1): lv_night[sd] = (pos * (ca[-1] - ep) / ep * 100) - 0.03
    return lv_day, lv_night

def sim_us_open_night(d_daily, n15, eval_idx):
    next_o_map = d_daily["next_o0845"].to_dict()
    us_all = pd.Series(0.0, index=eval_idx)
    us_short = pd.Series(0.0, index=eval_idx)
    us_vfade = pd.Series(0.0, index=eval_idx)
    us_hist = []

    for sd, grp in n15.groupby("sdate"):
        if sd not in us_all.index or len(grp) < 15: continue
        w_pre = grp[(grp["hhmm"] >= 1500) & (grp["hhmm"] < 2130)]
        w_us1 = grp[(grp["hhmm"] >= 2130) & (grp["hhmm"] <= 2245)]
        w_us2 = grp[(grp["hhmm"] >= 2300) & (grp["hhmm"] <= 2330)]
        w_aft = grp[(grp["hhmm"] > 2300) | (grp["hhmm"] < 500)]
        nxt_o = next_o_map.get(sd, np.nan)
        if len(w_pre) < 4 or len(w_us1) < 3 or len(w_aft) < 4 or pd.isna(nxt_o): continue

        p2130, p2245 = float(w_us1["o"].iloc[0]), float(w_us1["c"].iloc[-1])
        mv_us = (p2245 - p2130) / p2130 * 100.0
        abs_mv = abs(mv_us)
        thr = float(np.percentile(us_hist[-20:], 85)) if len(us_hist) >= 15 else 0.55
        us_hist.append(abs_mv)

        pre_h, pre_l = float(w_pre["h"].max()), float(w_pre["l"].min())
        if abs_mv >= max(thr, 0.45):
            if mv_us > 0 and p2245 > pre_h:
                sp = p2245 * 0.994
                us_all[sd] = (sp - p2245) / p2245 * 100 - 0.04 if float(w_aft["l"].min()) <= sp else (nxt_o - p2245) / p2245 * 100 - 0.03
            elif mv_us < 0 and p2245 < pre_l:
                sp = p2245 * 1.006
                r_tr = (p2245 - sp) / p2245 * 100 - 0.04 if float(w_aft["h"].max()) >= sp else (p2245 - nxt_o) / p2245 * 100 - 0.03
                us_all[sd] = r_tr
                us_short[sd] = r_tr

        w_rem = grp[(grp["hhmm"] > 2330) | (grp["hhmm"] < 500)]
        if len(w_us2) >= 2 and len(w_rem) >= 2:
            us1_h, us1_l = float(w_us1["h"].max()), float(w_us1["l"].min())
            p2315, p_end = float(w_us2["c"].iloc[-1]), float(w_aft["c"].iloc[-1])
            if (us1_l - p2130) / p2130 * 100 <= -0.40 and p2315 > p2130:
                sp = us1_l * 0.999
                us_vfade[sd] = (sp - p2315) / p2315 * 100 - 0.04 if float(w_rem["l"].min()) <= sp else (p_end - p2315) / p2315 * 100 - 0.03
            elif (us1_h - p2130) / p2130 * 100 >= 0.40 and p2315 < p2130:
                sp = us1_h * 1.001
                us_vfade[sd] = (p2315 - sp) / p2315 * 100 - 0.04 if float(w_rem["h"].max()) >= sp else (p2315 - p_end) / p2315 * 100 - 0.03

    return us_all, us_short, us_vfade

def prep_stock_daily_and_5y_lu():
    st = pd.read_parquet(STOCK_5Y_PATH)
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].str.match(r"^[1-9]\d{3}$")].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    hc = "max" if "max" in st.columns else ("high" if "high" in st.columns else "close")
    lc = "min" if "min" in st.columns else ("low" if "low" in st.columns else "close")
    for c in ("open", "close", "Trading_money", hc, lc): st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna(subset=["open", "close", "Trading_money"]).query("open>0 and close>0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])

    g = st.groupby("code", group_keys=False)
    st["prev_c"] = g["close"].shift(1)
    st["next_o"] = g["open"].shift(-1)
    st["ret_c"] = (st["close"] / st["prev_c"] - 1) * 100
    st["ret_o"] = (st["open"] / st["prev_c"] - 1) * 100
    st["ret_l"] = (st[lc] / st["prev_c"] - 1) * 100
    st["on_g"] = (st["next_o"] / st["close"] - 1) * 100
    st["turn_e8"] = st["Trading_money"] / 1e8
    st["tma20"] = g["turn_e8"].transform(lambda x: x.rolling(20, min_periods=10).mean())
    st["vr20"] = st["turn_e8"] / st["tma20"].replace(0, np.nan)
    st["prev_lu"] = g["ret_c"].shift(1) >= 9.0

    sub5y = st[(st["date"] >= "2022-01-01") & st["on_g"].between(-11, 11)].copy()
    lu_turn = sub5y[
        (~sub5y["prev_lu"]) & (sub5y["ret_o"] < 5.0) & (sub5y["ret_l"] < 4.0)
        & (sub5y["ret_c"].between(9.1, 10.2)) & (sub5y["turn_e8"] >= 3.0) & (sub5y["vr20"] >= 2.0)
    ]
    all_d = sorted(sub5y["date"].unique())
    g_lu5y = lu_turn.sort_values(["date", "vr20"], ascending=[True, False]).groupby("date").head(2).groupby("date")["on_g"].mean().reindex(all_d)
    lu5y_spot = (g_lu5y - 0.35).fillna(0.0)
    ref_map = st.set_index(["code", "date"])[["prev_c", "next_o", "tma20"]]
    return lu5y_spot, ref_map

def sim_stock_5m_lu(ref_map):
    f5m = sorted(glob.glob("data/stock_5m/**/*.parquet", recursive=True))
    if not f5m:
        return "無 stock_5m 檔案", pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)

    list_a, list_b, seen_dates = [], [], set()
    for fp in f5m:
        try: m5 = pd.read_parquet(fp)
        except Exception: continue
        c_col = next((c for c in ("code", "stock_id", "symbol") if c in m5.columns), None)
        d_col = next((c for c in ("date", "dt") if c in m5.columns), None)
        t_col = next((c for c in ("time", "datetime", "ts", "timestamp") if c in m5.columns), None)
        cl_col = next((c for c in ("close", "Close", "c") if c in m5.columns), None)
        hi_col = next((c for c in ("high", "High", "max", "h") if c in m5.columns), cl_col)
        lo_col = next((c for c in ("low", "Low", "min", "l") if c in m5.columns), cl_col)
        if not (c_col and cl_col and (d_col or t_col)): continue

        m5["code"] = m5[c_col].astype(str).str.strip()
        m5 = m5[m5["code"].str.match(r"^[1-9]\d{3}$")].copy()
        if d_col and t_col:
            m5["date"] = pd.to_datetime(m5[d_col]).dt.strftime("%Y-%m-%d")
            m5["t_str"] = m5[t_col].astype(str).str[-8:].str.slice(0, 5)
        else:
            dt_s = pd.to_datetime(m5[t_col or d_col])
            m5["date"], m5["t_str"] = dt_s.dt.strftime("%Y-%m-%d"), dt_s.dt.strftime("%H:%M")
        for cx in (cl_col, hi_col, lo_col): m5[cx] = pd.to_numeric(m5[cx], errors="coerce")
        m5 = m5.dropna(subset=[cl_col]).join(ref_map, on=["code", "date"]).dropna(subset=["prev_c", "next_o"])
        m5 = m5[m5["tma20"] >= 2.0].sort_values(["date", "code", "t_str"])
        if m5.empty: continue
        seen_dates.update(m5["date"].unique())

        m5["chg"] = (m5[cl_col] / m5["prev_c"] - 1.0) * 100.0
        m5["h_chg"] = (m5[hi_col] / m5["prev_c"] - 1.0) * 100.0
        m5["l_chg"] = (m5[lo_col] / m5["prev_c"] - 1.0) * 100.0

        ca = m5[(m5["t_str"] >= "09:15") & (m5["t_str"] <= "12:30") & m5["chg"].between(7.5, 9.0)].groupby(["date", "code"], as_index=False).first()
        if not ca.empty:
            ca["tg"] = (ca["next_o"] / ca[cl_col] - 1.0) * 100.0
            list_a.append(ca[["date", "code", "t_str", "tg"]])

        m5["ev_lu"] = m5.groupby(["date", "code"])["h_chg"].cummax() >= 9.5
        m5["dip"] = (m5["ev_lu"] & (m5["l_chg"] <= 8.9))
        m5["had_dip"] = m5.groupby(["date", "code"])["dip"].cummax()
        cb = m5[(m5["t_str"] >= "09:15") & (m5["t_str"] <= "13:15") & m5["had_dip"] & m5["chg"].between(8.8, 9.6)].groupby(["date", "code"], as_index=False).first()
        if not cb.empty:
            cb["tg"] = (cb["next_o"] / cb[cl_col] - 1.0) * 100.0
            list_b.append(cb[["date", "code", "t_str", "tg"]])

    if not seen_dates:
        return "stock_5m 無有效重疊交易日", pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
    d5_list = sorted(seen_dates)
    info = f"{d5_list[0]} ~ {d5_list[-1]} ({len(d5_list)}交易日)"
    s_pre_spot, s_pre_ssf, s_rel_spot = pd.Series(0.0, index=d5_list), pd.Series(0.0, index=d5_list), pd.Series(0.0, index=d5_list)
    if list_a:
        fa = pd.concat(list_a, ignore_index=True).query("-15 <= tg <= 22").sort_values(["date", "code", "t_str"]).groupby(["date", "code"], as_index=False).first()
        ga = fa.sort_values(["date", "t_str"]).groupby("date").head(3).groupby("date")["tg"].mean().reindex(d5_list)
        s_pre_spot, s_pre_ssf = (ga - 0.35).fillna(0.0), (ga - 0.10).fillna(0.0)
    if list_b:
        fb = pd.concat(list_b, ignore_index=True).query("-15 <= tg <= 22").sort_values(["date", "code", "t_str"]).groupby(["date", "code"], as_index=False).first()
        gb = fb.sort_values(["date", "t_str"]).groupby("date").head(2).groupby("date")["tg"].mean().reindex(d5_list)
        s_rel_spot = (gb - 0.35).fillna(0.0)
    return info, s_pre_spot, s_pre_ssf, s_rel_spot

def main():
    d_daily, k15, n15 = prep_tx_k15()
    lv_day, lv_night = sim_lv_counter(d_daily, k15, n15)
    us_all, us_short, us_vfade = sim_us_open_night(d_daily, n15, lv_day.index)
    lu5y_spot, ref_map = prep_stock_daily_and_5y_lu()
    m5_info, s5_pre_spot, s5_pre_ssf, s5_rel_spot = sim_stock_5m_lu(ref_map)

    lines = [
        "🌙 <b>台指「日夜逆勢 ＋ 22:00美股定錨」＆ 個股「5分K準漲停隔日沖」實證</b>",
        "━━━━━━━━━━━━━━",
        "<b>📌 一、台指「低波動逆勢」均值回歸 (15m連續掃描)</b>",
        f"• LV-Day 低波(RV&lt;16.5%)日盤乖離逆勢單：{fm(calc_m(lv_day))}",
        f"• LV-Night 歐美盤前(15:00~21:15)箱型逆勢單：{fm(calc_m(lv_night))} [夜盤15m:{len(n15)}棒]",
        "",
        "<b>📌 二、台指「夜盤 21:30~23:30 美股開盤」策略 (呼應10-12點籌碼斜率)</b>",
        f"• US-Slope 極端動能順勢(雙向抱至08:45)：{fm(calc_m(us_all))}",
        f"  └ 其中<b>純夜盤空單腿</b>：{fm(calc_m(us_short))}",
        f"• US-V-Fade 22:30華爾街急刷騙線深V反轉：{fm(calc_m(us_vfade))}",
        "",
        "<b>📌 三、個股「鎖漲停／準漲停」隔日沖 (排除一字鎖死)</b>",
        f"• 5年日線「開低爆2倍量換手首鎖漲停」(扣現股0.35%)：{fm(calc_m(lu5y_spot), '日')}",
        f"• 盤中 5分K 實測區間：<b>{m5_info}</b>",
    ]
    if len(s5_pre_spot) > 0:
        lines.extend([
            f"• LU-5m-A 盤中衝+7.5%~9.0%準鎖買➔隔早賣(扣現股0.35%)：{fm(calc_m(s5_pre_spot), '日')}",
            f"  └ 同訊號改用個股期摩擦(扣0.10%)：{fm(calc_m(s5_pre_ssf), '日')}",
            f"• LU-5m-B 盤中漲停「打開回封」買➔隔早賣(扣現股0.35%)：{fm(calc_m(s5_rel_spot), '日')}",
        ])
    rep = "\n".join(lines)
    print(rep)
    send_tg_safe(rep)

if __name__ == "__main__":
    main()
