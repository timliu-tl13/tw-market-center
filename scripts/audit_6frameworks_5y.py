import os, re, warnings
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
        if cur_len + len(line) + 1 > 3600 and cur:
            chunks.append("\n".join(cur)); cur, cur_len = [], 0
        cur.append(line); cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    for part in chunks:
        r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": part, "parse_mode": "HTML"}, timeout=15)
        if r.status_code != 200:
            plain = re.sub(r"<[^>]+>", "", part)
            requests.post(url, json={"chat_id": TG_CHAT_ID, "text": plain}, timeout=15)


def calc_metrics(ret_pct: pd.Series, periods_per_year: float = 242.0):
    s = pd.Series(ret_pct).dropna()
    if len(s) == 0:
        return {"cum": 0.0, "ann": 0.0, "pf": 0.0, "wr": 0.0, "mdd": 0.0, "sharpe": 0.0, "n": 0}
    gp, gl = float(s[s > 0].sum()), float(-s[s < 0].sum())
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    mdd = float((pk - eq).max())
    std = float(s.std())
    sharpe = (float(s.mean()) / std * np.sqrt(periods_per_year)) if std > 0 else 0.0
    ann = float(s.mean()) * periods_per_year
    active = s[s != 0]
    wr = float((active > 0).mean() * 100.0) if len(active) > 0 else 0.0
    return {
        "cum": round(float(s.sum()), 1),
        "ann": round(ann, 1),
        "pf": round(pf, 2),
        "wr": round(wr, 1),
        "mdd": round(mdd, 1),
        "sharpe": round(sharpe, 2),
        "n": int(len(active)),
    }


def load_tx_bars():
    tx = pd.read_parquet(TX_1M_PATH)
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx = tx.sort_values(["date", "t5"]).drop_duplicates(["date", "t5"], keep="first")
    hm = tx["t5"].str.split(":", expand=True)
    tx["hhmm"] = hm[0].astype(int) * 100 + hm[1].astype(int)
    for c in ("open", "close"):
        tx[c] = pd.to_numeric(tx[c], errors="coerce")
    h_col = "high" if "high" in tx.columns else ("max" if "max" in tx.columns else None)
    l_col = "low" if "low" in tx.columns else ("min" if "min" in tx.columns else None)
    tx["high_p"] = pd.to_numeric(tx[h_col], errors="coerce") if h_col else tx[["open", "close"]].max(axis=1)
    tx["low_p"] = pd.to_numeric(tx[l_col], errors="coerce") if l_col else tx[["open", "close"]].min(axis=1)
    tx = tx.dropna(subset=["open", "close"]).query("close > 0 and open > 0")
    return tx


def test_tx_strategies(tx: pd.DataFrame):
    day = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].copy()
    d_bar = day.groupby("date").agg(
        o0845=("open", "first"),
        c1345=("close", "last"),
        h_day=("high_p", "max"),
        l_day=("low_p", "min"),
    )
    o0900 = day[day["hhmm"] >= 900].groupby("date")["open"].first()
    c1330 = day[day["hhmm"] <= 1330].groupby("date")["close"].last()
    c1325 = day[day["hhmm"] <= 1325].groupby("date")["close"].last()
    d_bar = d_bar.join(o0900.rename("o0900")).join(c1330.rename("c1330")).join(c1325.rename("c1325")).dropna()

    # 1. TSMOM (20/60/120 日動能平均訊號) + 4. 波動度調倉 (目標年化波動 15%)
    d_bar["cc_ret"] = d_bar["c1345"].pct_change() * 100.0
    s20 = np.sign(d_bar["c1345"].pct_change(20))
    s60 = np.sign(d_bar["c1345"].pct_change(60))
    s120 = np.sign(d_bar["c1345"].pct_change(120))
    pos_raw = ((s20 + s60 + s120) / 3.0).shift(1).fillna(0.0)  # T日收盤決定 T+1 部位

    ann_vol = (d_bar["cc_ret"].rolling(20).std() * np.sqrt(242)).shift(1)
    vol_scale = (15.0 / ann_vol.replace(0, np.nan)).clip(0.4, 2.0).fillna(1.0)
    pos_vol = (pos_raw * vol_scale).round(2)

    d22 = d_bar[d_bar.index >= "2022-01-01"].copy()
    p_raw = pos_raw.reindex(d22.index)
    p_vol = pos_vol.reindex(d22.index)
    turn_raw = p_raw.diff().abs().fillna(0.0)
    turn_vol = p_vol.diff().abs().fillna(0.0)

    ret_tsmom = p_raw * d22["cc_ret"] - turn_raw * 0.02
    ret_tsmom_vol = p_vol * d22["cc_ret"] - turn_vol * 0.02
    ret_bh = d22["cc_ret"]

    # 2. 夜盤/隔夜持有 (13:30 買 -> 次日 09:00 賣) vs 日盤 (09:00 -> 13:30)
    d_bar["on_ret"] = (d_bar["o0900"].shift(-1) - d_bar["c1330"]) / d_bar["c1330"] * 100.0
    d_bar["day_ret"] = (d_bar["c1330"] - d_bar["o0900"]) / d_bar["o0900"] * 100.0
    d_bar["ma60_bull"] = (d_bar["c1330"] > d_bar["c1330"].rolling(60).mean()).astype(float)
    d22_on = d_bar[d_bar.index >= "2022-01-01"].dropna(subset=["on_ret"]).copy()

    on_gross = d22_on["on_ret"]
    on_cost03 = d22_on["on_ret"] - 0.03
    on_cost05 = d22_on["on_ret"] - 0.05
    on_ma60_cost03 = np.where(d22_on["ma60_bull"] > 0, d22_on["on_ret"] - 0.03, 0.0)

    # 6. 開盤區間突破 ORB (08:45~09:14 高低突破, 13:25 平倉, 扣雙邊 0.03%)
    orb_win = day[(day["hhmm"] >= 845) & (day["hhmm"] <= 914)].groupby("date").agg(
        orb_h=("high_p", "max"), orb_l=("low_p", "min")
    )
    aft = day[(day["hhmm"] >= 915) & (day["hhmm"] <= 1325) & (day["date"] >= "2022-01-01")].join(orb_win, on="date")
    orb_rets = []
    for dt, grp in aft.groupby("date"):
        oh, ol = float(grp["orb_h"].iloc[0]), float(grp["orb_l"].iloc[0])
        rng_pct = (oh - ol) / ol * 100.0 if ol > 0 else 99.0
        # 區間過大(>1.2%)或過窄(<0.15%)常為假突破，同時記錄無濾網與有濾網
        hit_up = grp[grp["high_p"] > oh]
        hit_dn = grp[grp["low_p"] < ol]
        t_up = int(hit_up["hhmm"].iloc[0]) if len(hit_up) else 9999
        t_dn = int(hit_dn["hhmm"].iloc[0]) if len(hit_dn) else 9999
        exit_px = float(grp["close"].iloc[-1])
        r_raw = 0.0
        if t_up < t_dn and t_up < 1300:
            r_raw = (exit_px - oh) / oh * 100.0 - 0.03
        elif t_dn < t_up and t_dn < 1300:
            r_raw = (ol - exit_px) / ol * 100.0 - 0.03
        r_flt = r_raw if (0.20 <= rng_pct <= 0.90) else 0.0
        orb_rets.append((dt, r_raw, r_flt))
    orb_df = pd.DataFrame(orb_rets, columns=["date", "orb_all", "orb_flt"]).set_index("date")

    return {
        "bh": calc_metrics(ret_bh),
        "tsmom": calc_metrics(ret_tsmom),
        "tsmom_vol": calc_metrics(ret_tsmom_vol),
        "on_gross": calc_metrics(on_gross),
        "on_03": calc_metrics(on_cost03),
        "on_05": calc_metrics(on_cost05),
        "on_ma60": calc_metrics(pd.Series(on_ma60_cost03, index=d22_on.index)),
        "day_gross": calc_metrics(d22_on["day_ret"]),
        "orb_all": calc_metrics(orb_df["orb_all"]),
        "orb_flt": calc_metrics(orb_df["orb_flt"]),
    }


def test_quarterly_laggards():
    """3. 季頻買進落後股 (每 60 交易日換倉，買過去 120 日最差後 15% 大型流動股，扣 0.50% 現股成本)"""
    df = pd.read_parquet(STOCK_5Y_PATH, columns=["code", "date", "close", "Trading_money"])
    df["code"] = df["code"].astype(str).str.strip()
    df = df[df["code"].str.match(r"^[1-9]\d{3}$")].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["Trading_money"] = pd.to_numeric(df["Trading_money"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["close"]).query("close > 0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])

    piv_c = df.pivot(index="date", columns="code", values="close")
    piv_m = df.pivot(index="date", columns="code", values="Trading_money")
    ret_120 = piv_c.pct_change(120)
    avg_turn_20 = piv_m.rolling(20, min_periods=10).mean() / 1e8

    dates = [d for d in piv_c.index if d >= "2022-04-01"]
    reb_idx = list(range(0, len(dates) - 20, 60))
    q_lag, q_win, q_ew = [], [], []

    for k in range(len(reb_idx)):
        d0 = dates[reb_idx[k]]
        d1 = dates[reb_idx[k + 1]] if k + 1 < len(reb_idx) else dates[-1]
        liq_codes = avg_turn_20.loc[d0]
        liq_codes = liq_codes[liq_codes >= 3.0].index
        past = ret_120.loc[d0, liq_codes].dropna()
        fwd = (piv_c.loc[d1, past.index] / piv_c.loc[d0, past.index] - 1.0) * 100.0
        fwd = fwd.dropna()
        past = past.reindex(fwd.index)
        if len(past) < 20:
            continue
        n_pick = max(5, int(len(past) * 0.15))
        lag_picks = past.nsmallest(n_pick).index
        win_picks = past.nlargest(n_pick).index
        q_lag.append(float(fwd.loc[lag_picks].mean()) - 0.50)
        q_win.append(float(fwd.loc[win_picks].mean()) - 0.50)
        q_ew.append(float(fwd.mean()) - 0.10)

    return {
        "lag": calc_metrics(pd.Series(q_lag), periods_per_year=4.0),
        "win": calc_metrics(pd.Series(q_win), periods_per_year=4.0),
        "ew": calc_metrics(pd.Series(q_ew), periods_per_year=4.0),
    }


def fmt(m: dict) -> str:
    return f"累計 <b>{m['cum']:+.1f}%</b>｜年化 {m['ann']:+.1f}%｜Sharpe <b>{m['sharpe']:.2f}</b>｜PF {m['pf']:.2f}｜MDD {m['mdd']:.1f}%"


def main():
    tx = load_tx_bars()
    tm = test_tx_strategies(tx)
    qm = test_quarterly_laggards()

    lines = [
        "🧭 <b>六大經典量化框架｜5年 (2022~2026) 台股與台指期實證總體檢</b>",
        "━━━━━━━━━━━━━━",
        "<b>📌 基準：台指期長抱不賣 (Buy & Hold)</b>",
        f"• {fmt(tm['bh'])}",
        "",
        "<b>📌 框架①＋④：中長期趨勢追蹤 (20/60/120日動能) ＋ 波動調倉</b>",
        f"• 純趨勢固定口數(扣0.02%)：{fmt(tm['tsmom'])}",
        f"• 疊加15%目標波動調倉：{fmt(tm['tsmom_vol'])}",
        "",
        "<b>📌 框架②：台指期隔夜持有 (13:30買 ➔ 隔早09:00賣) vs 日盤</b>",
        f"• 日盤毛報酬 (09:00➔13:30)：{fmt(tm['day_gross'])}",
        f"• 隔夜毛報酬 (0成本診斷尺)：{fmt(tm['on_gross'])}",
        f"• 隔夜天天做 (扣每趟0.03%)：{fmt(tm['on_03'])}",
        f"• 隔夜天天做 (扣每趟0.05%)：{fmt(tm['on_05'])}",
        f"• 隔夜順勢做 (站上MA60才抱,扣0.03%)：{fmt(tm['on_ma60'])}",
        "",
        "<b>📌 框架⑥：台指期 1分K 開盤區間突破 ORB (08:45~09:15突破 ➔ 13:25平倉)</b>",
        f"• 天天做(扣雙邊0.03%, {tm['orb_all']['n']}日)：{fmt(tm['orb_all'])}｜勝率 {tm['orb_all']['wr']}%",
        f"• 加區間壓縮濾網(0.2%~0.9%, {tm['orb_flt']['n']}日)：{fmt(tm['orb_flt'])}｜勝率 {tm['orb_flt']['wr']}%",
        "",
        "<b>📌 框架③：台股季頻買落後股 vs 買強勢股 (每季換倉｜≥3億流動股｜扣0.5%)</b>",
        f"• 買過去半年最差15% ({qm['lag']['n']}季)：{fmt(qm['lag'])}｜季勝率 {qm['lag']['wr']}%",
        f"• 買過去半年最強15% ({qm['win']['n']}季)：{fmt(qm['win'])}｜季勝率 {qm['win']['wr']}%",
        f"• 同池等權重基準 ({qm['ew']['n']}季)：{fmt(qm['ew'])}",
        "",
        "<b>📌 框架⑤：賣台指選擇權 VRP</b>",
        "• 目前 Repo 尚無 5 年 TXO 選擇權歷史報價檔，若要實測需先匯入期交所 TXO 日結算/分K資料。",
    ]
    report = "\n".join(lines)
    print(report)
    send_tg_safe(report)


if __name__ == "__main__":
    main()
