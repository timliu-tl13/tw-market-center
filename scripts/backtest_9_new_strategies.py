import os
import sys
import time
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    load_history,
    save_history,
    get_stock_universe,
    build_stock_dataset,
    safe_eval_condition,
    calc_risk_metrics,
    evaluate_strategy_tier,
    check_parameter_robustness,
    send_telegram_text
)

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"


def sfloat(v, default=0.0):
    try:
        val = float(v)
        return default if np.isnan(val) else val
    except Exception:
        return default


def fetch_fm(dataset, data_id="", start_date="", end_date=""):
    params = {"dataset": dataset, "start_date": start_date}
    if data_id:
        params["data_id"] = data_id
    if end_date:
        params["end_date"] = end_date
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN
    for _ in range(3):
        try:
            r = requests.get(FINMIND_URL, params=params, timeout=35)
            js = r.json()
            if js.get("msg") == "success":
                return pd.DataFrame(js.get("data", []))
        except Exception:
            time.sleep(2)
    return pd.DataFrame()


def build_tx_5y_enriched(start_str, end_str):
    """建立 5 年期台指期 (TX) 多維度特徵表（含法人現貨、價差、選擇權 P/C Ratio、波動率壓縮 NR7）"""
    tx = fetch_fm("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    if tx.empty:
        return pd.DataFrame()
    if "trading_session" in tx.columns:
        tx = tx[tx["trading_session"] == "position"]
    tx["vol_n"] = tx["volume"].apply(sfloat)
    tx = tx.sort_values("vol_n", ascending=False).drop_duplicates("date").sort_values("date").reset_index(drop=True)

    for col in ["open", "max", "min", "close"]:
        tx[col] = tx[col].apply(sfloat)

    tx["ma5"] = tx["close"].rolling(5).mean()
    tx["ma20"] = tx["close"].rolling(20).mean()
    tx["ma60"] = tx["close"].rolling(60).mean()
    tx["ma60_slope"] = tx["ma60"].diff(5)
    tx["high_20"] = tx["close"].rolling(20).max()
    tx["vol_ma10"] = tx["vol_n"].rolling(10).mean()
    tx["vol_ratio_10"] = tx["vol_n"] / tx["vol_ma10"].replace(0, np.nan)
    tx["ret_1d"] = tx["close"].pct_change(1) * 100
    tx["lower_shadow_pct"] = (tx[["open", "close"]].min(axis=1) - tx["min"]) / tx["close"].shift(1) * 100

    # NR7 波動率壓縮：當日高低點震幅為近 7 個交易日最小
    tx["daily_range"] = tx["max"] - tx["min"]
    tx["min_range_7"] = tx["daily_range"].rolling(7).min()
    tx["is_nr7"] = (tx["daily_range"] <= tx["min_range_7"] * 1.01).astype(int)

    # 次日與波段損益欄位（扣 6 點手續費與滑價）
    tx["next_open"] = tx["open"].shift(-1)
    tx["next_high"] = tx["max"].shift(-1)
    tx["next_low"] = tx["min"].shift(-1)
    tx["next_close"] = tx["close"].shift(-1)
    tx["next_gap_pct"] = (tx["next_open"] - tx["close"]) / tx["close"] * 100

    # 日內當沖報酬（T+1 開盤進、T+1 收盤出）
    tx["intraday_long_pts"] = (tx["next_close"] - tx["next_open"] - 6.0).clip(lower=-160.0)
    tx["intraday_short_pts"] = (tx["next_open"] - tx["next_close"] - 6.0).clip(lower=-160.0)

    # 波段 5 日報酬（T+1 開盤進、T+5 收盤出）
    tx["swing5_long_pts"] = (tx["close"].shift(-5) - tx["next_open"] - 6.0).clip(lower=-260.0)
    tx["swing5_short_pts"] = (tx["next_open"] - tx["close"].shift(-5) - 6.0).clip(lower=-260.0)

    # 加權指數與大盤成交量（計算價差與量價背離）
    taiex = fetch_fm("TaiwanStockPrice", data_id="TAIEX", start_date=start_str, end_date=end_str)
    if not taiex.empty:
        t_idx = taiex[["date", "close", "Trading_money"]].copy()
        t_idx["idx_c"] = t_idx["close"].apply(sfloat)
        t_idx["idx_amt"] = t_idx["Trading_money"].apply(sfloat) / 1e8
        t_idx = t_idx.sort_values("date").drop_duplicates("date")
        t_idx["idx_amt_ma20"] = t_idx["idx_amt"].rolling(20).mean()
        t_idx["idx_vol_ratio20"] = t_idx["idx_amt"] / t_idx["idx_amt_ma20"].replace(0, np.nan)
        tx = tx.merge(t_idx[["date", "idx_c", "idx_vol_ratio20"]], on="date", how="left")
        tx["basis_pct"] = (tx["close"] - tx["idx_c"]) / tx["idx_c"] * 100
    else:
        tx["basis_pct"] = 0.0
        tx["idx_vol_ratio20"] = 1.0

    # 三大法人現貨買賣超
    inst = fetch_fm("TaiwanStockTotalInstitutionalInvestors", start_date=start_str, end_date=end_str)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        f_s = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        t_s = inst[inst["name"] == "Investment_Trust"].groupby("date")["diff_yi"].sum().rename("trust_yi")
        tx = tx.merge(f_s, on="date", how="left").merge(t_s, on="date", how="left")
    else:
        tx["foreign_yi"] = 0.0
        tx["trust_yi"] = 0.0
    tx["foreign_yi"] = tx["foreign_yi"].fillna(0.0)
    tx["trust_yi"] = tx["trust_yi"].fillna(0.0)
    tx["foreign_3d_yi"] = tx["foreign_yi"].rolling(3).sum()
    tx["inst_1d_yi"] = tx["foreign_yi"] + tx["trust_yi"]

    # 選擇權 Put/Call Ratio
    opt = fetch_fm("TaiwanOptionDaily", data_id="TXO", start_date=start_str, end_date=end_str)
    if not opt.empty and "call_put" in opt.columns and "open_interest" in opt.columns:
        if "trading_session" in opt.columns:
            opt = opt[opt["trading_session"] == "position"]
        opt["oi_n"] = opt["open_interest"].apply(sfloat)
        p_oi = opt[opt["call_put"] == "put"].groupby("date")["oi_n"].sum()
        c_oi = opt[opt["call_put"] == "call"].groupby("date")["oi_n"].sum()
        pc = (p_oi / c_oi.replace(0, np.nan) * 100).rename("pc_ratio").reset_index()
        tx = tx.merge(pc, on="date", how="left")
    if "pc_ratio" not in tx.columns:
        tx["pc_ratio"] = 100.0
    tx["pc_ratio"] = tx["pc_ratio"].fillna(100.0)

    return tx


def eval_futures_trades(sub_df, pts_col, total_years=5.0):
    pts = sub_df[pts_col].dropna()
    cnt = int(len(pts))
    if cnt == 0:
        return None
    wr = round(float((pts > 0).mean() * 100), 1)
    avg_p = round(float(pts.mean()), 1)
    tot_p = round(float(pts.sum()), 0)
    wins = pts[pts > 0]
    losses = pts[pts <= 0].abs()
    pf = round(float(wins.sum() / losses.sum()), 2) if losses.sum() > 0 else 99.0
    pr = round(float(wins.mean() / losses.mean()), 2) if (len(wins) > 0 and len(losses) > 0) else 99.0
    cum = pts.cumsum()
    mdd = round(float((cum.cummax() - cum).max()), 0)
    worst = round(float(pts.min()), 1)
    sharpe = round(float((pts.mean() / pts.std()) * np.sqrt(cnt / total_years)), 2) if pts.std() > 0 else 0.0
    passed, tier, score, _, t_label = evaluate_strategy_tier(
        is_futures=True, win_rate=wr, payoff_ratio=pr,
        profit_factor=pf, sharpe=sharpe, avg_val=avg_p,
        total_val=tot_p, max_dd=mdd
    )
    return {
        "trades": cnt,
        "active_days": cnt,
        "win_rate": wr,
        "payoff_ratio": pr,
        "avg_ret": avg_p,
        "total_ret": tot_p,
        "max_dd": mdd,
        "worst_trade": worst,
        "profit_factor": pf,
        "sharpe": sharpe,
        "passed": passed,
        "tier": tier,
        "score": score,
        "tier_label": t_label
    }


def run_batch_9_strategies():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    print("🚀 啟動【3 大戰場 × 9 組全新量化策略批量 5 年回測引擎】...")
    history = load_history()
    exps = history.get("experiments", [])

    # ==========================================================================
    # 第一部分：個股多空策略 3 組（使用 5 年全市場日K與籌碼庫）
    # ==========================================================================
    universe = get_stock_universe()
    sdf = build_stock_dataset(universe, start_5y, today_str)
    stock_reports = []

    if not sdf.empty:
        all_dates = sorted(sdf["date"].unique().tolist())
        sdf["dt_obj"] = pd.to_datetime(sdf["date"])
        sdf["month"] = sdf["dt_obj"].dt.month
        sdf["day"] = sdf["dt_obj"].dt.day
        sdf["ret_20d"] = (sdf["close"] / sdf.groupby("code")["close"].shift(20) - 1.0) * 100
        sdf["margin_chg"] = sdf["margin_util"] - sdf.groupby("code")["margin_util"].shift(3)

        stock_specs = [
            {
                "family_id": "stock_quarter_end_window",
                "family_name": "投信季底作帳低基期補漲波段",
                "name": "個股新策①：投信季底作帳低基期補漲多（抱5日）",
                "direction": "做多",
                "hold_days": 5,
                "fwd_col": "fwd_5d_oc",
                "theory": "Lakonishok et al. (1991) 機構季底作帳效應 (Window Dressing)",
                "hypothesis": "3/6/9/12月季底作帳窗口期，投信連續買超但20日漲幅未過熱的低基期股具備強烈補漲慣性。",
                "condition_desc": "季底月(3/6/9/12月)後半月 + 投信3日>80張且5日>150張 + 20日漲幅<10% + 站穩月線（抱5日）",
                "param_rationale": "鎖定季底結算前15日窗口，限制20日漲幅<10%避開高檔出貨股。",
                "expr": "(month.isin([3, 6, 9, 12])) & (day >= 10) & (trust_3d_lots > 80) & (trust_5d_lots > 150) & (ret_20d < 10.0) & (bias_ma20 > 0)"
            },
            {
                "family_id": "stock_short_squeeze_season",
                "family_name": "股東會除權息前資減價穩法人鎖碼波段",
                "name": "個股新策②：股東會除權息前資減價穩＋投信卡位多（抱5日）",
                "direction": "做多",
                "hold_days": 5,
                "fwd_col": "fwd_5d_oc",
                "theory": "Diamond & Verrecchia (1987) 融券強制回補約束與籌碼沉澱效應",
                "hypothesis": "每年3~6月股東會與除權息強制回補旺季，融資餘額減少、使用率低且法人買超標的具備強勁軋空與填息動能。",
                "condition_desc": "3~6月回補旺季 + 融資餘額減少(margin_chg<0) + 融資使用率<30% + 投信3日買超 + 站穩月線（抱5日）",
                "param_rationale": "融資減少且使用率<30%確保籌碼乾淨無浮額，搭配投信買超與量比>=1.2x確認資金點火。",
                "expr": "(month.isin([3, 4, 5, 6])) & (margin_chg < 0) & (margin_util < 30.0) & (trust_3d_lots > 50) & (bias_ma20 > 0) & (vr5 >= 1.2)"
            },
            {
                "family_id": "stock_pre_revenue_stealth",
                "family_name": "營收公布前法人偷偷吃貨量縮波段",
                "name": "個股新策③：營收公布前法人潛伏量縮整理多（抱5日）",
                "direction": "做多",
                "hold_days": 5,
                "fwd_col": "fwd_5d_oc",
                "theory": "Kyle (1985) 知情交易者隱匿下單與財報前漂移 (PEAD)",
                "hypothesis": "每月1~8號營收公布前夕，外資與投信同步買超但成交量萎縮整理，代表知情買盤低調卡位。",
                "condition_desc": "每月1~8日營收公告窗 + 外資3日買超且投信3日買超 + 3日量縮<=0.85x + 站穩季線（抱5日）",
                "param_rationale": "每月1~8日精準對齊月營收公告前夕，量縮<=0.85x確保尚未爆量噴出。",
                "expr": "(day <= 8) & (foreign_3d_lots > 100) & (trust_3d_lots > 30) & (vol_contraction_3d <= 0.85) & (bias_ma60 > 0)"
            }
        ]

        for sp in stock_specs:
            m = safe_eval_condition(sdf, sp["expr"])
            trades = sdf[m].dropna(subset=[sp["fwd_col"]]).sort_values(["date", "code"]).copy()
            if trades.empty:
                continue
            trades["net_ret"] = (trades[sp["fwd_col"]] - 0.25).clip(lower=-5.0)
            daily_ret = trades.groupby("date")["net_ret"].mean().sort_index()
            mdd, _, pf, sh, pr = calc_risk_metrics(daily_ret, all_dates)
            cnt = int(len(trades))
            act_d = int(trades["date"].nunique())
            wr = round(float((trades["net_ret"] > 0).mean() * 100), 1)
            avg_r = round(float(trades["net_ret"].mean()), 2)
            tot_r = round(float(daily_ret.sum()), 1)
            mdd_r = round(mdd, 1)
            rob = check_parameter_robustness(sdf, sp["expr"], "long", sp["hold_days"], is_futures=False)
            passed, tier, score, _, t_label = evaluate_strategy_tier(
                is_futures=False, win_rate=wr, payoff_ratio=pr, profit_factor=pf, sharpe=sh, avg_val=avg_r, total_val=tot_r, max_dd=mdd_r
            )
            rec = {
                "date": today_str, "type": "stock", "subtype": "個股波段多頭",
                "family_id": sp["family_id"], "family_name": sp["family_name"], "version": "v1.0", "years": 5,
                "name": sp["name"], "direction": sp["direction"], "hold_days": sp["hold_days"],
                "cited_theory": sp["theory"], "hypothesis": sp["hypothesis"], "condition_desc": sp["condition_desc"],
                "param_rationale": sp["param_rationale"], "robustness": rob, "pandas_expr": sp["expr"],
                "trades": cnt, "active_days": act_d, "win_rate": wr, "payoff_ratio": pr,
                "avg_ret": avg_r, "total_ret": tot_r, "max_dd": mdd_r, "worst_trade": round(float(trades["net_ret"].min()), 2),
                "profit_factor": pf, "sharpe": sh, "passed": passed, "tier": tier, "score": score, "tier_label": t_label,
                "delta_note": "全新維度策略初版實測",
                "lesson": f"5年實測 {cnt} 筆（{act_d}日），勝率 {wr}%、賺賠比 {pr}:1、單筆均報 {avg_r:+.2f}%、PF {pf}、夏普 {sh}、MDD -{mdd_r}%。"
            }
            exps = [x for x in exps if x.get("family_id") != sp["family_id"]]
            exps.append(rec)
            stock_reports.append(f"• <b>{sp['name']}</b>\n  └ {cnt}筆｜勝率 <b>{wr}%</b>｜賺賠比 {pr}:1｜均報 <b>{avg_r:+.2f}%</b>｜PF <b>{pf}</b>｜夏普 <b>{sh}</b>｜{t_label}")

    # ==========================================================================
    # 第二與第三部分：台指期波段 3 組 ＋ 台指期當沖/短線 3 組
    # ==========================================================================
    tx = build_tx_5y_enriched(start_5y, today_str)
    fut_swing_reports = []
    fut_intraday_reports = []

    if not tx.empty:
        valid_tx = tx.dropna(subset=["ma60", "swing5_long_pts", "intraday_long_pts"]).copy()

        # 台指期波段 3 組
        swing_specs = [
            {
                "family_id": "tx_swing_basis_divergence_short",
                "family_name": "期現貨背離新高外資賣超波段空",
                "name": "台指期波段④：指數創20日高＋外資3日賣超＋逆價差波段空（抱5日）",
                "direction": "放空", "hold_days": 5, "pts_col": "swing5_short_pts",
                "theory": "Chan (2008) 跨市場期現貨領先滯後背離套利",
                "hypothesis": "指數創20日高但外資連續大幅賣超且台指期轉逆價差，顯示現貨假突破、期貨聰明錢已先行避險。",
                "condition_desc": "接近20日高點(>=99%) + 外資3日賣超<-200億 + 台指期逆價差<-0.1%（抱5日）",
                "expr": "(close >= high_20 * 0.99) & (foreign_3d_yi < -200) & (basis_pct < -0.10)"
            },
            {
                "family_id": "tx_swing_pcr_panic_reversal_long",
                "family_name": "選擇權P/C極端恐慌下影線波段多",
                "name": "台指期波段⑤：選擇權P/C<85%恐慌＋下影線止跌波段多（抱5日）",
                "direction": "做多", "hold_days": 5, "pts_col": "swing5_long_pts",
                "theory": "Bolton & Whinston 選擇權隱含情緒極端反轉效應",
                "hypothesis": "選擇權Put/Call Ratio跌破85%反映市場極度悲觀，當日收長下影線顯示低接買盤進場，抱5日捕捉反彈。",
                "condition_desc": "選擇權 P/C Ratio < 85% + 單日下跌<-0.5%且下影線>0.6%（抱5日）",
                "expr": "(pc_ratio < 85.0) & (ret_1d < -0.5) & (lower_shadow_pct > 0.6)"
            },
            {
                "family_id": "tx_swing_hollow_high_vol_div_short",
                "family_name": "季線走平無量創高量價背離波段空",
                "name": "台指期波段⑥：季線上方無量創高＋外資偏空波段空（抱5日）",
                "direction": "放空", "hold_days": 5, "pts_col": "swing5_short_pts",
                "theory": "Karpoff (1987) 價量關係與流動性動能枯竭假說",
                "hypothesis": "大盤創20日新高但成交量萎縮至20日均量0.85x以下且外資現貨賣超，買盤追價無力易引發波段回檔。",
                "condition_desc": "創20日高點(>=99.5%) + 大盤量比<0.85x + 外資當日賣超<0（抱5日）",
                "expr": "(close >= high_20 * 0.995) & (idx_vol_ratio20 < 0.85) & (foreign_yi < 0)"
            }
        ]

        for sp in swing_specs:
            sub = valid_tx[safe_eval_condition(valid_tx, sp["expr"])]
            res = eval_futures_trades(sub, sp["pts_col"])
            if not res:
                continue
            rec = {
                "date": today_str, "type": "futures", "subtype": "台指期波段",
                "family_id": sp["family_id"], "family_name": sp["family_name"], "version": "v1.0", "years": 5,
                "name": sp["name"], "direction": sp["direction"], "hold_days": sp["hold_days"],
                "cited_theory": sp["theory"], "hypothesis": sp["hypothesis"], "condition_desc": sp["condition_desc"],
                "param_rationale": "台指期波段多因子微結構與跨市場情緒驗證", "robustness": "初版批量測試",
                "pandas_expr": sp["expr"], **res,
                "delta_note": "全新台指期波段策略初版",
                "lesson": f"5年實測 {res['trades']} 次，勝率 {res['win_rate']}%、賺賠比 {res['payoff_ratio']}:1、均賺 {res['avg_ret']:+.1f}點、PF {res['profit_factor']}、夏普 {res['sharpe']}、MDD -{res['max_dd']:.0f}點。"
            }
            exps = [x for x in exps if x.get("family_id") != sp["family_id"]]
            exps.append(rec)
            fut_swing_reports.append(f"• <b>{sp['name']}</b>\n  └ {res['trades']}次｜勝率 <b>{res['win_rate']}%</b>｜均賺 <b>{res['avg_ret']:+.1f}點</b>｜PF <b>{res['profit_factor']}</b>｜夏普 <b>{res['sharpe']}</b>｜{res['tier_label']}")

        # 台指期當沖 / 短線 3 組
        intraday_specs = [
            {
                "family_id": "tx_intra_mild_gap_fade_short",
                "family_name": "溫和跳空開高量能不足缺口回補空",
                "name": "台指期當沖⑦：溫和跳空開高(0.35%~0.95%)＋前日量縮回補空（當沖）",
                "direction": "放空", "hold_days": 1, "pts_col": "intraday_short_pts",
                "theory": "Cooper et al. 隔夜跳空過度反應與日內缺口回補效應",
                "hypothesis": "前日成交量未放大情況下，次日受夜盤情緒影響溫和開高0.35%~0.95%，缺乏現貨追價易回補缺口。",
                "condition_desc": "次日開高 +0.35% ~ +0.95% + 前日量比<1.1x（T+1開盤空、尾盤平）",
                "expr": "(next_gap_pct >= 0.35) & (next_gap_pct <= 0.95) & (vol_ratio_10 < 1.10)"
            },
            {
                "family_id": "tx_intra_late_squeeze_basis_fade",
                "family_name": "法人大賣但期貨強拉正價差隔日回吐空",
                "name": "台指期短線⑧：三大法人現貨賣超>100億＋期貨強拉正價差隔日空（當沖）",
                "direction": "放空", "hold_days": 1, "pts_col": "intraday_short_pts",
                "theory": "Garman & Klass 尾盤作價與期現貨無套利收斂定理",
                "hypothesis": "三大法人現貨合計大賣超百億，但期貨收盤卻強拉出正價差(> +0.15%)，隔日早盤正價差收斂回吐機率高。",
                "condition_desc": "三大法人現貨合計<-100億 + 台指期正價差>+0.15%（隔日開盤空、尾盤平）",
                "expr": "(inst_1d_yi < -100.0) & (basis_pct > 0.15)"
            },
            {
                "family_id": "tx_intra_nr7_compression_long",
                "family_name": "NR7極致波動壓縮多頭順勢突破日內多",
                "name": "台指期當沖⑨：季線上NR7窄幅壓縮＋量縮隔日順勢日內多（當沖）",
                "direction": "做多", "hold_days": 1, "pts_col": "intraday_long_pts",
                "theory": "Toby Crabel (1990) NR7 波動率週期壓縮與動能釋放理論",
                "hypothesis": "多頭趨勢中出現近7日最小震幅(NR7)且成交量萎縮，能量壓縮後隔日開盤順勢突破易走出單邊趨勢。",
                "condition_desc": "站穩月線與季線 + 近7日最小震幅(NR7) + 量比<0.85x + 次日開高>0%（當沖做多）",
                "expr": "(close > ma20) & (close > ma60) & (is_nr7 == 1) & (vol_ratio_10 < 0.85) & (next_gap_pct > 0.0)"
            }
        ]

        for sp in intraday_specs:
            sub = valid_tx[safe_eval_condition(valid_tx, sp["expr"])]
            res = eval_futures_trades(sub, sp["pts_col"])
            if not res:
                continue
            rec = {
                "date": today_str, "type": "futures", "subtype": "台指期日內當沖",
                "family_id": sp["family_id"], "family_name": sp["family_name"], "version": "v1.0", "years": 5,
                "name": sp["name"], "direction": sp["direction"], "hold_days": sp["hold_days"],
                "cited_theory": sp["theory"], "hypothesis": sp["hypothesis"], "condition_desc": sp["condition_desc"],
                "param_rationale": "台指期日內微結構與波動壓縮週期驗證", "robustness": "初版批量測試",
                "pandas_expr": sp["expr"], **res,
                "delta_note": "全新台指期當沖策略初版",
                "lesson": f"5年實測 {res['trades']} 次，勝率 {res['win_rate']}%、賺賠比 {res['payoff_ratio']}:1、均賺 {res['avg_ret']:+.1f}點、PF {res['profit_factor']}、夏普 {res['sharpe']}、MDD -{res['max_dd']:.0f}點。"
            }
            exps = [x for x in exps if x.get("family_id") != sp["family_id"]]
            exps.append(rec)
            fut_intraday_reports.append(f"• <b>{sp['name']}</b>\n  └ {res['trades']}次｜勝率 <b>{res['win_rate']}%</b>｜均賺 <b>{res['avg_ret']:+.1f}點</b>｜PF <b>{res['profit_factor']}</b>｜夏普 <b>{res['sharpe']}</b>｜{res['tier_label']}")

    history["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    history["experiments"] = exps
    save_history(history)

    msg_lines = [
        f"🧪 <b>【3 大戰場 × 9 組新策略 5 年批量回測戰報】</b>（{today_str}）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>📈 一、個股多空新策略（3 組）</b>",
        *(stock_reports or ["暫無合格樣本"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>🌊 二、台指期波段新策略（3 組）</b>",
        *(fut_swing_reports or ["暫無合格樣本"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>⚡ 三、台指期當沖／短線新策略（3 組）</b>",
        *(fut_intraday_reports or ["暫無合格樣本"]),
        "━━━━━━━━━━━━━━━━━━",
        "🔐 9 組實驗數據已全數寫入 AES-256 加密策略實驗室金庫！"
    ]
    send_telegram_text("\n".join(msg_lines), label="9組新策略批量回測報告")
    print("🎉 9 組新策略批量回測全部完成！")


if __name__ == "__main__":
    run_batch_9_strategies()
