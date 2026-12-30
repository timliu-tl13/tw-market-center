import os, re, warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def send_tg_safe(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID: return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text[:3800], "parse_mode": "HTML"}, timeout=15)
    if r.status_code != 200:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": re.sub(r"<[^>]+>", "", text)[:3800]}, timeout=15)

def calc_stats(rets):
    a = np.asarray(rets, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return {"n": 0, "cum": 0.0, "pf": 0.0, "wr": 0.0, "mdd": 0.0, "avg": 0.0}
    gp, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(a)
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    return {
        "n": int(len(a)), "cum": round(float(a.sum()), 2), "pf": round(pf, 2),
        "wr": round(float((a > 0).mean() * 100.0), 1), "mdd": round(float((pk - eq).max()), 2),
        "avg": round(float(a.mean()), 3),
    }

def build_tue_walls():
    raw = pd.read_parquet("data/txo_daily_raw_5y.parquet")
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw["contract_date"] = raw["contract_date"].astype(str).str.strip()
    raw["strike_price"] = pd.to_numeric(raw["strike_price"], errors="coerce")
    raw["open_interest"] = pd.to_numeric(raw["open_interest"], errors="coerce").fillna(0.0)
    cp = raw["call_put"].astype(str).str.upper().str.strip()
    raw["is_c"] = cp.str.startswith("C") | cp.str.contains("買")
    raw = raw.dropna(subset=["strike_price"]).query("open_interest > 0")

    rows = []
    for d, g in raw.groupby("date"):
        # 取最近到期且總 OI >= 10000 的活躍合約 (週二收盤即為明日週三結算約)
        oi_by_exp = g.groupby("contract_date")["open_interest"].sum().sort_index()
        valid_exps = oi_by_exp[oi_by_exp >= 10000]
        exp = valid_exps.index[0] if len(valid_exps) > 0 else oi_by_exp.idxmax()
        sub = g[g["contract_date"] == exp]
        c_oi = sub[sub["is_c"]].groupby("strike_price")["open_interest"].sum()
        p_oi = sub[~sub["is_c"]].groupby("strike_price")["open_interest"].sum()
        if c_oi.empty or p_oi.empty:
            continue
        strikes = np.sort(sub["strike_price"].unique())
        c_arr = c_oi.reindex(strikes, fill_value=0.0).to_numpy(float)
        p_arr = p_oi.reindex(strikes, fill_value=0.0).to_numpy(float)
        # 向量化計算每個結算價 S 的總選擇權買方獲利 (賣方痛點)
        diff = strikes[:, None] - strikes[None, :]
        pain = (np.maximum(0.0, diff) * c_arr[None, :]).sum(axis=1) + (np.maximum(0.0, -diff) * p_arr[None, :]).sum(axis=1)
        rows.append({
            "prev_date": d, "exp": exp,
            "max_pain": float(strikes[int(np.argmin(pain))]),
            "call_wall": float(c_oi.idxmax()),
            "put_wall": float(p_oi.idxmax()),
        })
    return pd.DataFrame(rows).set_index("prev_date")

def main():
    walls = build_tue_walls()
    txo_f = pd.read_parquet("data/txo_features_5y.parquet")
    txo_f["date"] = pd.to_datetime(txo_f["date"]).dt.strftime("%Y-%m-%d")
    vix_map = txo_f.drop_duplicates("date").set_index("date")["txo_vix"].to_dict()

    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "open", "max", "min", "close"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:30")].dropna(subset=["close"]).sort_values(["date", "t5"])

    all_dates = sorted(day["date"].unique())
    prev_map = {all_dates[i]: all_dates[i - 1] for i in range(1, len(all_dates))}
    wed_dates = [d for d in all_dates if d >= "2022-01-01" and pd.Timestamp(d).weekday() == 2]
    day_grp = {d: g for d, g in day[day["date"].isin(wed_dates)].groupby("date")}

    w1_r, w2_r, w3_r, w4_r = [], [], [], []
    w1_yr = {}
    cost = 0.03

    for d in wed_dates:
        pd_prev = prev_map.get(d)
        if pd_prev not in walls.index or d not in day_grp:
            continue
        w = walls.loc[pd_prev]
        mp, cw, pw = w["max_pain"], w["call_wall"], w["put_wall"]
        prev_vix = float(vix_map.get(pd_prev, 20.0))
        g = day_grp[d]
        g10 = g[g["t5"] <= "10:00"]
        g_end = g[g["t5"] <= "13:25"]
        if g10.empty or g_end.empty:
            continue
        px10 = float(g10["close"].iloc[-1])
        px_end = float(g_end["close"].iloc[-1])
        aft10 = g[(g["t5"] > "10:00") & (g["t5"] <= "13:25")]
        if aft10.empty:
            continue

        # W1 & W2: 10:00 偏離 Max Pain 0.4%~1.8%，做回歸至 13:25 (附 0.8% 硬停損)
        dist_mp = (px10 - mp) / px10 * 100.0
        if 0.40 <= abs(dist_mp) <= 1.80:
            side = -1.0 if dist_mp > 0 else 1.0  # 高於 Max Pain 做空、低於做多
            if side > 0 and float(aft10["min"].min()) <= px10 * 0.992:
                ret = -0.80 - cost
            elif side < 0 and float(aft10["max"].max()) >= px10 * 1.008:
                ret = -0.80 - cost
            else:
                ret = side * (px_end / px10 - 1.0) * 100.0 - cost
            w1_r.append(ret)
            w1_yr.setdefault(d[:4], []).append(ret)
            if prev_vix < 20.0:
                w2_r.append(ret)

        # W3: 09:30~11:30 觸及/逼近 Call/Put Wall (±0.25%) 反向防守，附 0.5% 停損
        win_m = g[(g["t5"] >= "09:30") & (g["t5"] <= "11:30")]
        hit_c = win_m[win_m["close"] >= cw * 0.9975]
        hit_p = win_m[win_m["close"] <= pw * 1.0025]
        ev_c = (hit_c.iloc[0]["t5"], float(hit_c.iloc[0]["close"]), -1.0) if not hit_c.empty else None
        ev_p = (hit_p.iloc[0]["t5"], float(hit_p.iloc[0]["close"]), 1.0) if not hit_p.empty else None
        ev = min([x for x in (ev_c, ev_p) if x is not None], key=lambda x: x[0], default=None)
        if ev is not None:
            t_in, ep, side = ev
            aft = g[(g["t5"] > t_in) & (g["t5"] <= "13:25")]
            if not aft.empty:
                if side > 0 and float(aft["min"].min()) <= ep * 0.995:
                    w3_r.append(-0.50 - cost)
                elif side < 0 and float(aft["max"].max()) >= ep * 1.005:
                    w3_r.append(-0.50 - cost)
                else:
                    w3_r.append(side * (px_end / ep - 1.0) * 100.0 - cost)

        # W4: 10:00 已強勢貫穿 Call/Put Wall (倒莊順勢追擊，附 0.5% 停損)
        if px10 > cw * 1.001 or px10 < pw * 0.999:
            side = 1.0 if px10 > cw else -1.0
            if side > 0 and float(aft10["min"].min()) <= px10 * 0.995:
                w4_r.append(-0.50 - cost)
            elif side < 0 and float(aft10["max"].max()) >= px10 * 1.005:
                w4_r.append(-0.50 - cost)
            else:
                w4_r.append(side * (px_end / px10 - 1.0) * 100.0 - cost)

    lines = [
        f"🧲 <b>週三結算日「Max Pain / 選擇權牆」磁吸效應 5年實證 (2022~2026｜扣0.03%)</b>",
        "━━━━━━━━━━━━━━",
        f"• 樣本範圍：共掃描 {len(wed_dates)} 個週三結算日（嚴格取週二收盤 T-1 近約 OI）",
        "",
    ]
    for lbl, arr in [
        ("W1 Max Pain 磁吸回歸 (10:00偏離0.4~1.8%反向)", w1_r),
        ("W2 低波週三 Max Pain 磁吸 (前日VIX < 20)", w2_r),
        ("W3 選擇權最大OI牆 邊界反折 (09:30~11:30)", w3_r),
        ("W4 牆外貫穿「倒莊順勢」追擊 (10:00已破牆)", w4_r),
    ]:
        s = calc_stats(arr)
        lines.append(
            f"• <b>{lbl}</b>\n"
            f"  └ 累計 <b>{s['cum']:+.2f}%</b>｜PF <b>{s['pf']:.2f}</b>｜勝 {s['wr']:.1f}%｜"
            f"MDD {s['mdd']:.2f}%｜均 {s['avg']:+.3f}% ({s['n']}筆)"
        )
    yr_str = "｜".join([f"{y}: {sum(v):+.1f}%" for y, v in sorted(w1_yr.items())])
    lines.append(f"\n• 📅 W1 逐年累計：{yr_str}")
    rep = "\n".join(lines)
    print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
