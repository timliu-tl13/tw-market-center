import json, os, re, sys, warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
sys.path.append("scripts")
from build_feature_bank import build_bank, scan_strategy_features

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

def send_tg_safe(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID: return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text[:3800], "parse_mode": "HTML"}, timeout=15)
    if r.status_code != 200:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": re.sub(r"<[^>]+>", "", text)[:3800]}, timeout=15)

def mdd_val(arr):
    eq = np.cumsum(np.asarray(arr, dtype=float))
    if len(eq) == 0: return 0.0
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    return float((pk - eq).max())

def pf_val(arr):
    a = np.asarray(arr, dtype=float); a = a[a != 0]
    if len(a) == 0: return 0.0
    gp, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
    return gp / gl if gl > 0 else 9.99

def build_core_curves():
    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "open", "max", "min", "close", "volume"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close", "volume"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    tx = tx.dropna(subset=["open", "max", "min", "close"]).query("close > 0")
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:45")].sort_values(["date", "t5", "volume"]).drop_duplicates(["date", "t5"], keep="last")

    d = day[day["t5"] <= "13:30"].groupby("date").agg(o=("open", "first"), h=("max", "max"), l=("min", "min"), c=("close", "last")).sort_index()
    d["ma20"] = d["c"].rolling(20).mean()
    d["ma60"] = d["c"].rolling(60).mean()
    d["prev_c"] = d["c"].shift(1)
    d["prev_bear20"] = (d["c"] < d["ma20"]).shift(1).fillna(False)
    d["prev_bear60"] = ((d["c"] < d["ma60"]) & (d["ma20"] < d["ma60"])).shift(1).fillna(False)
    d["hh20"] = d["h"].rolling(20).max().shift(1)
    d["ll20"] = d["l"].rolling(20).min().shift(1)
    d["next_o"] = d["o"].shift(-1)
    d_list = [dt for dt in d.index if dt >= "2022-01-01"]

    # 1. A2_Trend (20日波段順勢核, lev=0.45) & H1_Bear (空頭季線雙均護盾, lev=0.45)
    pos = 0
    a2_r, h1_r, n1_r = {}, {}, {}
    for dt, row in d.iterrows():
        if pd.notna(row["prev_c"]) and row["prev_c"] > 0:
            ret_d = (row["c"] / row["prev_c"] - 1.0) * 100.0
            a2_r[dt] = pos * ret_d * 0.45
            h1_r[dt] = (-ret_d * 0.45) if row["prev_bear60"] else 0.0
        if pd.notna(row["hh20"]) and row["c"] > row["hh20"]: pos = 1
        elif pd.notna(row["ll20"]) and row["c"] < row["ll20"]: pos = -1
        # N1_Night: 日盤站月線且收紅 -> 隔夜多單 (13:30~隔早08:45, lev=0.35)
        if pd.notna(row["ma20"]) and pd.notna(row["next_o"]) and (row["c"] > row["ma20"]) and (row["c"] > row["o"]):
            n1_r[dt] = ((row["next_o"] / row["c"] - 1.0) * 100.0 - 0.03) * 0.35
        else:
            n1_r[dt] = 0.0

    # 2. BK3 (09:15空頭破雙開黑K空・週三休, 1口微台 lev=0.225) & I2b_Proxy (開高≥0.25%後09:15翻黑破開盤空・週三休, lev=0.60)
    bk3_r, i2b_r = {}, {}
    for dt, gd in day[day["date"].isin(d_list)].groupby("date"):
        is_wed = pd.Timestamp(dt).weekday() == 2
        p15 = gd[gd["t5"] <= "09:15"]
        aft = gd[(gd["t5"] > "09:15") & (gd["t5"] <= "13:25")]
        if is_wed or len(p15) < 10 or len(aft) < 30:
            bk3_r[dt] = 0.0; i2b_r[dt] = 0.0; continue
        o845 = float(p15["open"].iloc[0])
        g900 = p15[p15["t5"] >= "09:00"]
        o900 = float(g900["open"].iloc[0]) if not g900.empty else o845
        c915, h915 = float(p15["close"].iloc[-1]), float(p15["max"].max())
        pc = float(d.loc[dt, "prev_c"]) if pd.notna(d.loc[dt, "prev_c"]) else o845
        aft_hi, c_end = aft["max"].to_numpy(float), float(aft["close"].iloc[-1])

        if bool(d.loc[dt, "prev_bear20"]) and (c915 < min(o845, o900)):
            sl_px = h915 * 1.0015
            ret = (c915 - sl_px) / c915 * 100.0 - 0.03 if aft_hi.max() >= sl_px else (c915 - c_end) / c915 * 100.0 - 0.03
            bk3_r[dt] = ret * 0.225
        else: bk3_r[dt] = 0.0

        if (o845 / pc - 1.0) * 100.0 >= 0.25 and (c915 < o845 * 0.999):
            sl_px = h915 * 1.001
            ret = (c915 - sl_px) / c915 * 100.0 - 0.03 if aft_hi.max() >= sl_px else (c915 - c_end) / c915 * 100.0 - 0.03
            i2b_r[dt] = ret * 0.60
        else: i2b_r[dt] = 0.0

    # 3. D2-A2 (真實SSF-C ≥15億 強勢股急跌錯殺＋下影承接, 單槽基準 unit, 後續乘2槽或3槽)
    ssf_set = set(json.load(open("data/ssf_underlying_list.json", encoding="utf-8")))
    st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "open", "max", "min", "close", "Trading_money"])
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].isin(ssf_set)].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "max", "min", "close", "Trading_money"): st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna().query("open>0 and close>0").sort_values(["code", "date"]).drop_duplicates(["code", "date"])
    g = st.groupby("code", group_keys=False)
    st["ret1"] = (st["close"] / g["close"].shift(1) - 1.0) * 100.0
    st["on_g"] = (g["open"].shift(-1) / st["close"] - 1.0) * 100.0
    st["prev_tma20"] = (st["Trading_money"] / 1e8).groupby(st["code"]).transform(lambda x: x.rolling(20, min_periods=10).mean().shift(1))
    st["ma60"] = g["close"].transform(lambda x: x.rolling(60).mean())
    st["prev_ret20"] = g["close"].transform(lambda x: x.pct_change(20).shift(1) * 100.0)
    st["l_shad"] = ((np.minimum(st["open"], st["close"]) - st["min"]) / (st["max"] - st["min"]).replace(0, np.nan)).fillna(0.0)
    cand = st[(st["date"] >= "2022-01-01") & st["on_g"].between(-11, 11) & (st["prev_tma20"] >= 15.0) &
              (st["close"] > st["ma60"]) & (st["prev_ret20"] >= 10.0) & st["ret1"].between(-8.5, -4.0) & (st["l_shad"] >= 0.20)]

    d2_2s = pd.Series(0.0, index=d_list)
    d2_3s = pd.Series(0.0, index=d_list)
    for dt, grp in cand.sort_values(["date", "ret1"]).groupby("date"):
        if dt in d2_2s.index:
            d2_2s.loc[dt] = float(((grp.head(2)["on_g"].to_numpy(float) - 0.10) * 0.10).sum())
            d2_3s.loc[dt] = float(((grp.head(3)["on_g"].to_numpy(float) - 0.10) * 0.10).sum())

    df_c = pd.DataFrame({
        "I2b": pd.Series(i2b_r), "H1": pd.Series(h1_r), "A2": pd.Series(a2_r),
        "N1": pd.Series(n1_r), "BK3": pd.Series(bk3_r), "D2A2": d2_2s, "D2A2_3S": d2_3s,
    }).reindex(d_list).fillna(0.0)
    return df_c

def mc_port(ser, n_sim=5000):
    r = ser.to_numpy(float); n = len(r)
    sh = (float(r.mean()) / float(r.std()) * np.sqrt(242.0)) if float(r.std()) > 0 else 0.0
    rng = np.random.default_rng(42)
    nb = int(np.ceil(n / 10))
    mdds = [mdd_val(r[np.concatenate([np.arange(s, s + 10) % n for s in rng.integers(0, n, size=nb)])[:n]]) for _ in range(n_sim)]
    return float(r.sum()), sh, mdd_val(r), float(np.percentile(mdds, 95)), float(np.percentile(mdds, 99))

def main():
    bank, _ = build_bank()
    clean_bank = bank.drop(columns=[c for c in ("prev_txo_max_call_oi_strike", "prev_txo_max_put_oi_strike") if c in bank.columns])
    df = build_core_curves()

    corr = df[["I2b", "H1", "A2", "N1", "BK3", "D2A2"]].corr()
    c_d2 = "｜".join([f"{k}:{corr.loc['D2A2', k]:+.2f}" for k in ("I2b", "H1", "A2", "N1", "BK3")])
    c_bk = "｜".join([f"{k}:{corr.loc['BK3', k]:+.2f}" for k in ("I2b", "H1", "A2", "N1", "D2A2")])

    p0 = df["I2b"] + df["H1"] + df["A2"] + df["N1"]
    p1 = p0 + df["BK3"] + df["D2A2"]
    p2 = p0 + df["BK3"] + df["D2A2_3S"]

    lines = [
        "🏛️ <b>方向4：新晉主力合體相關性壓測 ＆ Feature Bank 體檢 (2022~2026｜100萬基準)</b>",
        "━━━━━━━━━━━━━━",
        "🔗 <b>新主力日損益相關係數（越近 0 或負值越互補）</b>",
        f"• <b>D2-A2 (SSF錯殺多)</b> vs 各核 ➔ {c_d2}",
        f"• <b>BK3 (早盤破雙開空)</b> vs 各核 ➔ {c_bk}",
        "",
        "🛡️ <b>合體投組 5,000 次環狀蒙地卡羅壓測</b>",
    ]
    for lbl, sp in [
        ("P0 既有四核基準 (I2b+H1+A2+N1)", p0),
        ("P1 納入新雙星 (+BK3 + D2-A2 [2槽×10萬])", p1),
        ("P2 D2-A2 擴編3槽 (+BK3 + D2-A2 [3槽×10萬])", p2),
    ]:
        cum, sh, mdd, mc95, mc99 = mc_port(sp)
        calmar = (cum / 5.0) / mc95 if mc95 > 0 else 0.0
        lines.append(
            f"• <b>{lbl}</b>\n"
            f"  └ 5年淨值 <b>{cum:+.1f}%</b>｜Sharpe <b>{sh:.2f}</b>｜實MDD {mdd:.1f}%｜MC95 <b>{mc95:.1f}%</b> (MC99 {mc99:.1f}%)｜年化/MC95={calmar:.2f}"
        )

    lines.extend(["", "🧬 <b>Feature Bank v1.0 核心主力順逆風因子體檢 (Top 1 顯著開關)</b>"])
    for k, tag in [("I2b", "I2b 早盤背離空"), ("N1", "N1 夜盤順勢多"), ("H1", "H1 空頭季線盾"), ("D2A2", "D2-A2 錯殺反彈多")]:
        sc_df = scan_strategy_features(clean_bank, df[k], min_n=25)
        if not sc_df.empty:
            r0 = sc_df.iloc[0]
            lines.append(f"• <b>{tag}</b> ➔ <code>{r0['feature']}</code> ({r0['better_side']}勝：低PF {r0['lo_pf']:.2f} vs 高PF {r0['hi_pf']:.2f})")

    rep = "\n".join(lines)
    print(rep); send_tg_safe(rep)

if __name__ == "__main__":
    main()
