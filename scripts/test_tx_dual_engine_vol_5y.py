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
    s = pd.Series(ret_pct).fillna(0.0)
    if len(s) == 0:
        return {"cum": 0.0, "ann": 0.0, "pf": 0.0, "wr": 0.0, "mdd": 0.0, "sharpe": 0.0, "n": 0, "avg": 0.0}
    active = s[s != 0]
    gp, gl = float(active[active > 0].sum()), float(-active[active < 0].sum())
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    mdd = float((pk - eq).max())
    std = float(s.std())
    sharpe = (float(s.mean()) / std * np.sqrt(periods_per_year)) if std > 0 else 0.0
    ann = float(s.mean()) * periods_per_year
    wr = float((active > 0).mean() * 100.0) if len(active) > 0 else 0.0
    avg_tr = float(active.mean()) if len(active) > 0 else 0.0
    return {
        "cum": round(float(s.sum()), 1), "ann": round(ann, 1), "pf": round(pf, 2),
        "wr": round(wr, 1), "mdd": round(mdd, 1), "sharpe": round(sharpe, 2),
        "n": int(len(active)), "avg": round(avg_tr, 3),
    }

def fmt(m: dict) -> str:
    return (
        f"累計 <b>{m['cum']:+.1f}%</b>｜年化 {m['ann']:+.1f}%｜"
        f"Sharpe <b>{m['sharpe']:.2f}</b>｜PF {m['pf']:.2f}｜"
        f"MDD {m['mdd']:.1f}%｜勝率 {m['wr']:.1f}% ({m['n']}趟)"
    )

def build_daily_features():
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
    tx = tx.dropna(subset=["open", "close"]).query("open > 0 and close > 0")

    day = tx[(tx["hhmm"] >= 845) & (tx["hhmm"] <= 1345)].copy()
    base = day.groupby("date").agg(o0845=("open", "first"), c1345=("close", "last"))
    o0900 = day[day["hhmm"] >= 900].groupby("date")["open"].first().rename("o0900")
    w915 = day[day["hhmm"] <= 915].groupby("date").agg(c0915=("close", "last"), h0915=("high_p", "max"), l0915=("low_p", "min"))
    w930 = day[day["hhmm"] <= 930].groupby("date").agg(c0930=("close", "last"), h0930=("high_p", "max"), l0930=("low_p", "min"))
    aft915 = day[(day["hhmm"] > 915) & (day["hhmm"] <= 1325)].groupby("date").agg(aft915_h=("high_p", "max"), c1325=("close", "last"))
    aft930 = day[(day["hhmm"] > 930) & (day["hhmm"] <= 1325)].groupby("date").agg(aft930_h=("high_p", "max"))
    c1330 = day[day["hhmm"] <= 1330].groupby("date")["close"].last().rename("c1330")

    d = base.join([o0900, w915, w930, aft915, aft930, c1330]).dropna()
    d["prev_c1330"] = d["c1330"].shift(1)
    d["cc_ret"] = d["c1330"].pct_change() * 100.0
    d["ma20"] = d["c1330"].rolling(20).mean()
    d["ma60"] = d["c1330"].rolling(60).mean()
    d["ann_vol_t"] = d["cc_ret"].rolling(20).std() * np.sqrt(242.0)
    d["vol_mult_on"] = (15.0 / d["ann_vol_t"].replace(0, np.nan)).clip(0.5, 2.0).fillna(1.0)
    d["vol_mult_day"] = d["vol_mult_on"].shift(1).fillna(1.0)
    d["on_gross"] = (d["o0900"].shift(-1) - d["c1330"]) / d["c1330"] * 100.0
    d["gap_today"] = (d["o0900"] - d["prev_c1330"]) / d["prev_c1330"] * 100.0
    d["day_ret_today"] = (d["c1330"] - d["o0900"]) / d["o0900"] * 100.0
    return d

def sim_short(entry_px: pd.Series, stop_px: pd.Series, aft_high: pd.Series, exit_px: pd.Series, mask: pd.Series):
    stopped = aft_high >= stop_px
    r_stop = (entry_px - stop_px) / entry_px * 100.0 - 0.04
    r_hold = (entry_px - exit_px) / entry_px * 100.0 - 0.03
    raw = np.where(stopped, r_stop, r_hold)
    return pd.Series(np.where(mask, raw, 0.0), index=entry_px.index)

def main():
    d_all = build_daily_features()
    d = d_all[d_all.index >= "2022-01-01"].dropna(subset=["on_gross", "prev_c1330", "ma60"]).copy()

    on_tx = d["on_gross"] - 0.03
    on_0050 = d["on_gross"] - 0.22
    on_spot = d["on_gross"] - 0.45

    bk0 = (d["o0900"] - d["c1325"]) / d["o0900"] * 100.0 - 0.03
    m_bk1 = (d["gap_today"] >= 0.30) & (d["c0915"] < d["o0900"])
    bk1 = sim_short(d["c0915"], d["h0915"] * 1.0015, d["aft915_h"], d["c1325"], m_bk1)

    upper_wick_930 = (d["h0930"] - d["c0930"]) / d["c0930"] * 100.0
    m_bk2 = (d["c0930"] < d["o0845"]) & (d["c0930"] < d["o0900"]) & (upper_wick_930 >= 0.25)
    bk2 = sim_short(d["c0930"], d["h0930"] * 1.0010, d["aft930_h"], d["c1325"], m_bk2)

    m_bk3 = (d["prev_c1330"] < d["ma20"].shift(1)) & (d["c0915"] < d["o0845"]) & (d["c0915"] < d["o0900"])
    bk3 = sim_short(d["c0915"], d["h0915"] * 1.0015, d["aft915_h"], d["c1325"], m_bk3)

    m_bk4 = m_bk1 | m_bk3
    bk4 = sim_short(d["c0915"], d["h0915"] * 1.0015, d["aft915_h"], d["c1325"], m_bk4)

    bk_candidates = {"BK1(開高翻黑)": bk1, "BK2(上影破雙開)": bk2, "BK3(空頭早盤黑K)": bk3, "BK4(開高∪空頭黑K)": bk4}
    best_bk_name, best_bk = max(bk_candidates.items(), key=lambda kv: calc_metrics(kv[1])["sharpe"])

    m_on_smart = (d["c1330"] > d["ma60"]) | ((d["c1330"] > d["ma20"]) & (d["day_ret_today"] > -1.5))
    on_smart = pd.Series(np.where(m_on_smart, d["on_gross"] - 0.03, 0.0), index=d.index)

    dual_fixed = on_smart + best_bk
    dual_vol15 = on_smart * d["vol_mult_on"] + best_bk * d["vol_mult_day"]

    yr_lines = []
    d["yr"] = d.index.str.slice(0, 4)
    d["dual_vol15"] = dual_vol15
    for yr, grp in d.groupby("yr"):
        ym = calc_metrics(grp["dual_vol15"])
        avg_lot = float(grp["vol_mult_on"].mean() * 2.0)
        yr_lines.append(
            f"• {yr}：<b>{ym['cum']:+.1f}%</b>｜Sharpe {ym['sharpe']:.2f}｜PF {ym['pf']:.2f}｜MDD {ym['mdd']:.1f}%｜微台均口數 {avg_lot:.1f}口"
        )

    lines = [
        "⚔️ <b>台指「隔夜多 × 日盤黑K空」雙引擎 ＋ 框架④ 波動調倉 5年實證</b>",
        "━━━━━━━━━━━━━━",
        "<b>📌 一、為什麼收盤買台指賺、買 0050/現股開盤賣會賠？(2022~2026 天天做)</b>",
        f"• 台指/微台 (扣0.03%)：{fmt(calc_metrics(on_tx))}",
        f"• 0050 ETF (扣0.22%稅費價差)：{fmt(calc_metrics(on_0050))}",
        f"• 一般現股 (扣0.45%非當沖稅費)：{fmt(calc_metrics(on_spot))}",
        "",
        "<b>📌 二、深化日盤黑K做空微結構 (含1分K前高停損｜扣0.03%~0.04%)</b>",
        f"• 基準 無腦日盤空(09:00➔13:25)：{fmt(calc_metrics(bk0))}",
        f"• BK1 跳空開高≥0.3%早盤翻黑空：{fmt(calc_metrics(bk1))}",
        f"• BK2 09:30留上影破雙開盤空：{fmt(calc_metrics(bk2))}",
        f"• BK3 空頭(&lt;MA20)早盤破雙開空：{fmt(calc_metrics(bk3))}",
        f"• BK4 全天候黑K(BK1∪BK3)：{fmt(calc_metrics(bk4))}",
        "",
        f"<b>📌 三、時段錯開雙引擎：順勢隔夜多 ＋ {best_bk_name}</b>",
        f"• 單腿 順勢隔夜多 (13:30➔09:00)：{fmt(calc_metrics(on_smart))}",
        f"• 雙引擎 固定口數 (1.0x)：{fmt(calc_metrics(dual_fixed))}",
        f"• 雙引擎 ＋ <b>框架④ 15%目標波動調倉</b>：{fmt(calc_metrics(dual_vol15))}",
        "",
        "<b>📅 雙引擎＋15%波動調倉 逐年成績單 (以基準2口微台計，動態1~4口)</b>",
        *yr_lines,
    ]
    report = "\n".join(lines)
    print(report)
    send_tg_safe(report)

if __name__ == "__main__":
    main()
