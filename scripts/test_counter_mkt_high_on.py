import os, re, sys, warnings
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

def calc_m(s: pd.Series):
    s = pd.Series(s, dtype=float).fillna(0.0)
    act = s[s != 0]
    if len(act) == 0:
        return {"cum": 0.0, "pf": 0.0, "wr": 0.0, "mdd": 0.0, "sh": 0.0, "n": 0, "avg": 0.0}
    gp, gl = float(act[act > 0].sum()), float(-act[act < 0].sum())
    pf = gp / gl if gl > 0 else 9.99
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    std = float(s.std())
    sh = (float(s.mean()) / std * np.sqrt(242.0)) if std > 0 else 0.0
    return {
        "cum": round(float(s.sum()), 1), "pf": round(pf, 2),
        "wr": round(float((act > 0).mean() * 100.0), 1),
        "mdd": round(float((pk - eq).max()), 1), "sh": round(sh, 2),
        "n": int(len(act)), "avg": round(float(act.mean()), 2),
    }

def fm(m: dict) -> str:
    return f"累計 <b>{m['cum']:+.1f}%</b>｜Sharpe <b>{m['sh']:.2f}</b>｜PF {m['pf']:.2f}｜MDD {m['mdd']:.1f}%｜勝 {m['wr']:.1f}% ({m['n']}日, 均{m['avg']:+.2f}%)"

def eval_strat(cand: pd.DataFrame, all_dates, sort_col="vr20", top_k=2, cost=0.35):
    if cand.empty:
        return pd.Series(0.0, index=all_dates)
    g = cand.sort_values(["date", sort_col], ascending=[True, False]).groupby("date").head(top_k)
    daily = g.groupby("date")["on_g"].mean().reindex(all_dates)
    return (daily - cost).fillna(0.0)

def main():
    bank, _ = build_bank()
    tx_d = bank[["tx_o", "tx_c"]].copy()
    tx_d["tx_ret1"] = tx_d["tx_c"].pct_change() * 100.0
    tx_d["tx_black"] = tx_d["tx_c"] < tx_d["tx_o"]
    tx_d["tx_drop"] = tx_d["tx_ret1"] <= -0.70

    st = pd.read_parquet("data/stock_5y_cache.parquet")
    st["code"] = st["code"].astype(str).str.strip()
    st = st[st["code"].str.match(r"^[1-9]\d{3}$")].copy()
    st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
    for c in ("open", "max", "min", "close", "Trading_money", "foreign_lots", "trust_lots"):
        st[c] = pd.to_numeric(st[c], errors="coerce")
    st = st.dropna(subset=["open", "max", "min", "close", "Trading_money"]).query("open>0 and close>0")
    st = st.sort_values(["code", "date"]).drop_duplicates(["code", "date"])

    g = st.groupby("code", group_keys=False)
    st["prev_c"] = g["close"].shift(1)
    st["next_o"] = g["open"].shift(-1)
    st["ret1"] = (st["close"] / st["prev_c"] - 1.0) * 100.0
    st["on_g"] = (st["next_o"] / st["close"] - 1.0) * 100.0
    rng = (st["max"] - st["min"]).replace(0, np.nan)
    st["cpos"] = ((st["close"] - st["min"]) / rng).fillna(0.5)
    st["turn_e8"] = st["Trading_money"] / 1e8
    st["prev_tma20"] = g["turn_e8"].transform(lambda x: x.rolling(20, min_periods=10).mean().shift(1))
    st["vr20"] = st["turn_e8"] / st["prev_tma20"].replace(0, np.nan)
    st["prev_ma20"] = g["close"].transform(lambda x: x.rolling(20).mean().shift(1))
    st["prev_inst_buy"] = (g["foreign_lots"].shift(1).fillna(0) + g["trust_lots"].shift(1).fillna(0)) > 0

    st = st.join(tx_d[["tx_black", "tx_drop", "tx_ret1"]], on="date")
    st = st[(st["date"] >= "2022-01-01") & st["on_g"].between(-11.0, 11.0)].copy()
    all_dates = sorted(st["date"].unique())

    # 嚴格排除漲停鎖死 (ret1 <= 8.5%) 確保尾盤買得到，且收在當日最高附近 (cpos >= 0.92)
    at_high = (st["cpos"] >= 0.92) & (st["close"] >= st["max"] * 0.995) & st["ret1"].between(1.5, 8.5)
    liquid = st["prev_tma20"] >= 5.0

    # 4 種變形
    c1 = st[st["tx_black"] & at_high & liquid]
    c2 = st[st["tx_drop"] & at_high & liquid]
    c3 = st[st["tx_black"] & at_high & liquid & (st["vr20"] >= 1.5) & (st["close"] > st["prev_ma20"])]
    c4 = st[st["tx_black"] & at_high & (st["prev_tma20"] >= 10.0) & (st["vr20"] >= 1.3) & st["prev_inst_buy"]]

    lines = [
        "🔥 <b>逆勢抗跌「大盤黑K × 個股尾盤創高」隔日沖 5年實證 (2022~2026｜≤8.5%可買池)</b>",
        "━━━━━━━━━━━━━━",
    ]
    best_ser, best_name = None, ""
    for name, cdf in [
        ("R1 大盤收黑 ＋ 個股尾盤收最高(≥5億)", c1),
        ("R2 大盤重挫≤-0.7% ＋ 個股逆勢收最高", c2),
        ("R3 大盤收黑 ＋ 逆勢收最高＋爆量1.5x站月線", c3),
        ("R4 大盤收黑 ＋ 個股期池(≥10億)＋昨法人買", c4),
    ]:
        s_spot = eval_strat(cdf, all_dates, cost=0.35)
        s_ssf = eval_strat(cdf, all_dates, cost=0.10)
        lines.append(f"• <b>{name}</b>")
        lines.append(f"  ├ 現股(扣0.35%)：{fm(calc_m(s_spot))}")
        lines.append(f"  └ 個股期(扣0.10%)：{fm(calc_m(s_ssf))}")
        if name.startswith("R3"):
            best_ser, best_name = s_ssf, "R3 (個股期扣0.10%)"

    # 直接呼叫 Feature Bank 萬用掃描器，看哪 5 個總體特徵最能強化這支策略
    if best_ser is not None:
        scan_df = scan_strategy_features(bank, best_ser, min_n=40).head(5)
        lines.append("")
        lines.append(f"🧬 <b>Feature Bank 自動掃描：{best_name} Top 5 濾網線索</b>")
        for _, r in scan_df.iterrows():
            lines.append(f"• <code>{r['feature']}</code>：{r['better_side']}勝｜低PF {r['lo_pf']:.2f} vs 高PF {r['hi_pf']:.2f}")

    rep = "\n".join(lines)
    print(rep)
    send_tg_safe(rep)

if __name__ == "__main__":
    main()
