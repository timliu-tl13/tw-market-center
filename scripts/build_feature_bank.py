import json, os, re, warnings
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

def build_bank():
    # 1. 台指日盤 1m -> 價格、波動率、Parkinson5
    tx = pd.read_parquet("data/tx_1m_5y.parquet")
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close"): tx[c] = pd.to_numeric(tx[c], errors="coerce")
    day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:45")].dropna(subset=["open", "close"])
    f = day.groupby("date").agg(
        tx_o=("open", "first"), tx_h=("max", "max"), tx_l=("min", "min"), tx_c=("close", "last")
    ).sort_index()
    f["tx_ret1"] = f["tx_c"].pct_change() * 100.0
    f["tx_ma20_dist"] = (f["tx_c"] / f["tx_c"].rolling(20).mean() - 1.0) * 100.0
    f["tx_ma60_dist"] = (f["tx_c"] / f["tx_c"].rolling(60).mean() - 1.0) * 100.0
    f["tx_rv5"] = f["tx_ret1"].rolling(5).std() * np.sqrt(242.0)
    f["tx_rv20"] = f["tx_ret1"].rolling(20).std() * np.sqrt(242.0)
    hl_ln = np.log((f["tx_h"] / f["tx_l"]).clip(lower=1.0))
    f["tx_parkinson5"] = np.sqrt((hl_ln ** 2).rolling(5).mean() / (4.0 * np.log(2.0))) * 100.0
    f["tx_weekday"] = pd.to_datetime(f.index).weekday

    # 2. TXO 選擇權籌碼與最大量牆距離
    if os.path.exists("data/txo_features_5y.parquet"):
        txo = pd.read_parquet("data/txo_features_5y.parquet")
        txo["date"] = pd.to_datetime(txo["date"]).dt.strftime("%Y-%m-%d")
        txo = txo.drop_duplicates("date").set_index("date")
        f = f.join(txo[["txo_pc_ratio", "txo_pc_bias20", "txo_vix", "txo_vix_chg",
                        "txo_max_call_oi_strike", "txo_max_put_oi_strike"]], how="left")
        f["txo_call_wall_dist"] = (f["txo_max_call_oi_strike"] - f["tx_c"]) / f["tx_c"] * 100.0
        f["txo_put_wall_dist"] = (f["tx_c"] - f["txo_max_put_oi_strike"]) / f["tx_c"] * 100.0

    # 3. 權值廣度 (電金/台積電)
    if os.path.exists("data/weight_breadth_5y.parquet"):
        wb = pd.read_parquet("data/weight_breadth_5y.parquet")
        wb["date"] = pd.to_datetime(wb["date"]).dt.strftime("%Y-%m-%d")
        wb = wb.drop_duplicates("date").set_index("date")
        keep = [c for c in ("tsmc_ret", "tsmc_foreign_yi", "tech_ret_mean", "tech_up_ratio",
                            "tech_bk_ratio", "tech_foreign_yi", "fin_ret_mean", "fin_up_ratio") if c in wb.columns]
        f = f.join(wb[keep], how="left")

    # 4. 全市場融資水位正規化 (融資/指數代理) 與 頂部背離 / 清洗反身性因子
    if os.path.exists("data/chip_margin_5y.parquet"):
        mg = pd.read_parquet("data/chip_margin_5y.parquet")
        mg["date"] = pd.to_datetime(mg["date"]).dt.strftime("%Y-%m-%d")
        mg["margin_bal"] = pd.to_numeric(mg["margin_bal"], errors="coerce")
        mg_d = mg.groupby("date")["margin_bal"].sum().rename("mkt_margin_bal")
        f = f.join(mg_d, how="left")
        f["margin_norm"] = f["mkt_margin_bal"] / f["tx_c"]
        f["margin_pct240"] = f["margin_norm"].rolling(240, min_periods=60).rank(pct=True) * 100.0
        f["margin_chg20"] = f["margin_norm"].pct_change(20) * 100.0
        f["margin_top_div"] = ((f["margin_norm"] >= f["margin_norm"].rolling(20).max()) &
                               (f["tx_c"] < f["tx_c"].rolling(20).max())).astype(int)

    # 5. 全市場權證避險 (dealer_hedging) 與 市場廣度 (上漲家數比)
    if os.path.exists("data/dealer_hedging_5y.parquet"):
        dh = pd.read_parquet("data/dealer_hedging_5y.parquet")
        dh["date"] = pd.to_datetime(dh["date"]).dt.strftime("%Y-%m-%d")
        dh["dh_lots"] = pd.to_numeric(dh["dh_lots"], errors="coerce")
        f = f.join(dh.groupby("date")["dh_lots"].sum().rename("mkt_dh_lots"), how="left")

    if os.path.exists("data/stock_5y_cache.parquet"):
        st = pd.read_parquet("data/stock_5y_cache.parquet", columns=["code", "date", "open", "close", "Trading_money", "foreign_lots", "trust_lots"])
        st["date"] = pd.to_datetime(st["date"]).dt.strftime("%Y-%m-%d")
        st["is_up"] = (pd.to_numeric(st["close"], errors="coerce") > pd.to_numeric(st["open"], errors="coerce")).astype(float)
        st["turn_e8"] = pd.to_numeric(st["Trading_money"], errors="coerce") / 1e8
        mkt_s = st.groupby("date").agg(
            mkt_turn_e8=("turn_e8", "sum"), mkt_red_ratio=("is_up", "mean"),
            mkt_foreign_lots=("foreign_lots", "sum"), mkt_trust_lots=("trust_lots", "sum")
        )
        mkt_s["mkt_turn_pct60"] = mkt_s["mkt_turn_e8"].rolling(60, min_periods=20).rank(pct=True) * 100.0
        f = f.join(mkt_s, how="left")

    # 全部加上 prev_ (T-1收盤確立) 確保任何日內策略引用皆零未來函數
    feat_cols = [c for c in f.columns if c not in ("tx_o", "tx_h", "tx_l", "tx_c", "tx_weekday")]
    prev_f = f[feat_cols].shift(1).add_prefix("prev_")
    bank = pd.concat([f[["tx_o", "tx_h", "tx_l", "tx_c", "tx_weekday"]], prev_f], axis=1)
    bank.to_parquet("data/feature_bank_daily.parquet")
    return bank, day

def scan_strategy_features(bank: pd.DataFrame, strat_ret: pd.Series, min_n: int = 30):
    """萬用特徵掃描器：輸入任一策略的 (date -> ret) 序列，自動掃描特徵庫中所有數值特徵的高低分位 PF 落差"""
    act_idx = strat_ret[strat_ret != 0].index
    df = bank.loc[bank.index.intersection(act_idx)].copy()
    df["_ret"] = strat_ret.reindex(df.index)
    results = []
    for col in [c for c in bank.columns if c.startswith("prev_")]:
        sub = df[[col, "_ret"]].dropna()
        if len(sub) < min_n or sub[col].nunique() < 3:
            continue
        q30, q70 = sub[col].quantile(0.30), sub[col].quantile(0.70)
        lo = sub[sub[col] <= q30]["_ret"]
        hi = sub[sub[col] >= q70]["_ret"]
        if len(lo) < 10 or len(hi) < 10:
            continue
        def _pf(s):
            gp, gl = float(s[s > 0].sum()), float(-s[s < 0].sum())
            return round(gp / gl, 2) if gl > 0 else 9.99
        pf_lo, pf_hi = _pf(lo), _pf(hi)
        spread = round(float(hi.mean() - lo.mean()), 3)
        results.append({
            "feature": col, "n": len(sub),
            "lo_pf": pf_lo, "hi_pf": pf_hi,
            "pf_gap": round(abs(pf_hi - pf_lo), 2),
            "mean_spread": spread,
            "better_side": "高分位(Top30%)" if pf_hi > pf_lo else "低分位(Bot30%)",
        })
    return pd.DataFrame(results).sort_values("pf_gap", ascending=False)

def main():
    bank, day = build_bank()
    # 建立初始特徵履歷表 data/feature_registry.json
    prev_cols = [c for c in bank.columns if c.startswith("prev_")]
    reg = {
        "updated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "bank_rows": int(len(bank)),
        "feature_count": len(prev_cols),
        "features": {c: {"status": "CANDIDATE", "notes": "auto-registered from feature_bank_daily"} for c in prev_cols},
        "graveyard_notes": [
            "台指低波(RV<16.5%) 15m小乖離裸逆勢 (LV-Day PF 0.81 / LV-Night PF 0.52)",
            "日線收盤價追漲停隔夜 (含尾盤鎖死買不到與未炸板偷看偏差)",
            "低波20%目標波動放大槓桿 (遇跳空擴大MDD)",
        ],
    }
    with open("data/feature_registry.json", "w", encoding="utf-8") as fp:
        json.dump(reg, fp, ensure_ascii=False, indent=2)

    # 示範：一鍵拿全特徵庫掃描 BK3 單腿 (2022~2026)
    o845 = day.groupby("date")["open"].first()
    o900 = day[day["t5"] >= "09:00"].groupby("date")["open"].first()
    w915 = day[day["t5"] <= "09:15"].groupby("date").agg(c915=("close", "last"), h915=("max", "max"))
    a915 = day[(day["t5"] > "09:15") & (day["t5"] <= "13:25")].groupby("date").agg(ah=("max", "max"), c1325=("close", "last"))
    d = pd.concat([bank[["tx_c", "prev_tx_ma20_dist"]], o845.rename("o845"), o900.rename("o900"), w915, a915], axis=1).dropna()
    d = d[d.index >= "2022-01-01"]
    sig = (d["prev_tx_ma20_dist"] < 0) & (d["c915"] < d["o845"]) & (d["c915"] < d["o900"])
    sp = d["h915"] * 1.0015
    ret = pd.Series(np.where(sig, np.where(d["ah"] >= sp, (d["c915"] - sp)/d["c915"]*100 - 0.04, (d["c915"] - d["c1325"])/d["c915"]*100 - 0.03), 0.0), index=d.index)

    scan_df = scan_strategy_features(bank, ret)
    top6 = scan_df.head(6)
    lines = [
        f"🧬 <b>量化特徵資料庫 (Feature Bank v1.0) 建置完成</b>",
        f"━━━━━━━━━━━━━━",
        f"• 已彙整特徵數：<b>{len(prev_cols)} 個</b>（{bank.index[0]} ~ {bank.index[-1]}｜{len(bank)}交易日）",
        f"• 檔案：`data/feature_bank_daily.parquet` ＆ `data/feature_registry.json`",
        "",
        f"🔍 <b>一鍵全特徵掃描示範：BK3 ({int(sig.sum())}筆) 最具區辨力 Top 6 特徵</b>",
    ]
    for _, r in top6.iterrows():
        lines.append(f"• <code>{r['feature']}</code>：{r['better_side']}勝出｜低位PF {r['lo_pf']:.2f} vs 高位PF {r['hi_pf']:.2f} (落差 {r['pf_gap']:.2f})")
    rep = "\n".join(lines)
    print(rep)
    send_tg_safe(rep)

if __name__ == "__main__":
    main()
