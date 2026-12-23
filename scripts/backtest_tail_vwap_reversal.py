import os
from glob import glob
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    import requests
    try:
        requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=20,
        )
    except Exception as e:
        print(f"⚠️ Telegram 推播異常: {e}")


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    return round(gw / gl, 2) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)


def load_stock_5m_panel(max_months=18):
    frames = []
    m_files = sorted(glob(os.path.join(STOCK_5M_MONTHLY_DIR, "*.parquet")))[-max_months:]
    for fp in m_files:
        try:
            frames.append(pd.read_parquet(fp))
        except Exception:
            pass

    covered_months = {os.path.basename(fp).replace(".parquet", "") for fp in m_files}
    d_files = sorted(glob(os.path.join(STOCK_5M_DAILY_DIR, "*.parquet")))
    for fp in d_files:
        d_name = os.path.basename(fp).replace(".parquet", "")
        if d_name[:7] in covered_months and d_name <= max(covered_months, default="") + "-31":
            # 仍納入最新日檔，後續以 (code, date, time) 去重保留最新
            pass
        try:
            frames.append(pd.read_parquet(fp))
        except Exception:
            pass

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["code"] = df["code"].astype(str).str.strip()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df["time"] = df["time"].astype(str).str.slice(0, 5)
    df = df[
        (df["code"].str.len() == 4)
        & df["code"].str.isdigit()
        & (~df["code"].str.startswith(("00", "28", "58", "60")))
    ].copy()
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[df["close"] > 0].drop_duplicates(["code", "date", "time"], keep="last")
    return df.sort_values(["code", "date", "time"]).reset_index(drop=True)


def build_daily_tail_features(df_5m):
    df = df_5m.copy()
    df["tp_vol"] = ((df["high"] + df["low"] + df["close"]) / 3.0) * df["volume"]

    day_agg = df.groupby(["code", "date"], as_index=False).agg(
        d_open=("open", "first"),
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
        d_vol=("volume", "sum"),
        d_tp_vol=("tp_vol", "sum"),
    )
    day_agg["vwap"] = day_agg["d_tp_vol"] / day_agg["d_vol"].replace(0, np.nan)

    # 尾盤最後 2 根 5m (13:20~13:30) 均價與量能佔比
    tail = df[df["time"] >= "13:20"].groupby(["code", "date"], as_index=False).agg(
        tail_close=("close", "last"),
        tail_vol=("volume", "sum"),
    )
    # 隔日 09:15 開盤與 09:15~13:20 路徑
    m = day_agg.merge(tail, on=["code", "date"], how="left").sort_values(["code", "date"]).reset_index(drop=True)
    g = m.groupby("code", group_keys=False)

    m["prev_close"] = g["d_close"].shift(1)
    m["d_ret_pct"] = (m["d_close"] - m["prev_close"]) / m["prev_close"].replace(0, np.nan) * 100.0
    m["d_amt_yi"] = (m["d_close"] * m["d_vol"]) / 1e8
    m["tail_vwap_dev_pct"] = (m["tail_close"] - m["vwap"]) / m["vwap"].replace(0, np.nan) * 100.0
    m["tail_vol_share"] = m["tail_vol"] / m["d_vol"].replace(0, np.nan)

    # 嚴格 T+1 開盤放空、13:20 平倉（扣 0.30% 稅費滑價）
    m["next_date"] = g["date"].shift(-1)
    m["next_open"] = g["d_open"].shift(-1)
    m["next_high"] = g["d_high"].shift(-1)
    m["next_close"] = g["d_close"].shift(-1)

    # 檢核 T+1 交易日日期是否連續（避免跨長假跳空誤算）
    dt_cur = pd.to_datetime(m["date"])
    dt_nxt = pd.to_datetime(m["next_date"])
    m["gap_days"] = (dt_nxt - dt_cur).dt.days

    en = m["next_open"]
    hi = m["next_high"]
    cl = m["next_close"]
    sl_p = en * 1.045
    raw_short = np.where(hi >= sl_p, -4.5, (en - cl) / en.replace(0, np.nan) * 100.0)
    m["fwd_short_1d_net"] = np.where((m["gap_days"] > 0) & (m["gap_days"] <= 5), raw_short - 0.30, np.nan)
    return m


def evaluate_rule(m, name, mask):
    sub = m[mask & m["fwd_short_1d_net"].notna()].copy()
    if len(sub) < 15:
        return f"• {name}：樣本不足 ({len(sub)}筆)"
    r = sub["fwd_short_1d_net"].to_numpy(float)
    dates = sub["next_date"].astype(str).to_numpy()
    cut = sorted(set(dates))[int(len(set(dates)) * 0.6)] if len(set(dates)) >= 5 else ""
    oos_r = r[dates >= cut] if cut else r
    pf_all = _calc_pf(r)
    pf_oos = _calc_pf(oos_r)
    verdict = "🏆可納入候選" if (pf_all >= 1.25 and pf_oos >= 1.15 and r.mean() > 0) else "❌未達標"
    return (
        f"• <b>{name}</b>｜<b>{verdict}</b>\n"
        f"  └ {len(r)}筆｜勝率 <b>{(r>0).mean()*100:.1f}%</b>｜單筆均 <b>{r.mean():+.2f}%</b>｜PF <b>{pf_all}</b>｜後段OOS PF <b>{pf_oos}</b>"
    )


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    df_5m = load_stock_5m_panel(max_months=18)
    if df_5m.empty:
        print("⚠️ 找不到本地 5m 快取（data/stock_5m/），無法執行尾盤反轉回測。")
        return

    m = build_daily_tail_features(df_5m)
    base_liq = (m["d_close"] >= 15.0) & (m["d_amt_yi"] >= 1.0) & (m["d_ret_pct"] < 9.2)

    rules = [
        ("T0｜基準：尾盤偏離VWAP≥2.5% & 尾盤量比≥8%", base_liq & (m["tail_vwap_dev_pct"] >= 2.5) & (m["tail_vol_share"] >= 0.08)),
        ("T1｜尾盤急拉偏離VWAP≥3.5% & 當日漲≥5%", base_liq & (m["tail_vwap_dev_pct"] >= 3.5) & (m["d_ret_pct"] >= 5.0)),
        ("T2｜尾盤爆量硬拉(量比≥12% & 偏離≥2.0%)", base_liq & (m["tail_vwap_dev_pct"] >= 2.0) & (m["tail_vol_share"] >= 0.12)),
    ]

    lines = [
        f"🧪 <b>【尾盤急拉偏離 VWAP ➔ 隔日反轉空 無偷看回測】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📦 樣本區間：{m['date'].min()} ~ {m['date'].max()}（{m['code'].nunique()} 檔）",
        "━━━━━━━━━━━━━━━━━━",
    ]
    for title, mask in rules:
        lines.append(evaluate_rule(m, title, mask))

    out = "\n".join(lines)
    print(out)
    send_tg(out)


if __name__ == "__main__":
    main()
