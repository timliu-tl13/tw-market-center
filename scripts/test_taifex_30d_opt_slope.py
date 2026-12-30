import io, os, re, warnings, zipfile
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

def send_tg_safe(text: str):
    if not TG_BOT_TOKEN or not TG_CHAT_ID: return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text[:3800], "parse_mode": "HTML"}, timeout=15)
    if r.status_code != 200:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": re.sub(r"<[^>]+>", "", text)[:3800]}, timeout=15)

def load_tx_1m():
    tx = pd.read_parquet("data/tx_1m_5y.parquet", columns=["date", "time", "close"])
    tx["date"] = pd.to_datetime(tx["date"]).dt.strftime("%Y-%m-%d")
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx["close"] = pd.to_numeric(tx["close"], errors="coerce")
    tx = tx.dropna(subset=["close"]).query("close > 0")
    tx["ts"] = pd.to_datetime(tx["date"] + " " + tx["t5"])
    tx = tx.sort_values("ts").drop_duplicates("ts").set_index("ts")
    return tx

def fetch_day_ticks(date_str: str):
    ymd = date_str.replace("-", "_")
    url = f"https://www.taifex.com.tw/file/taifex/Dailydownload/OptionsDailydownloadCSV/OptionsDaily_{ymd}.zip"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200 or len(r.content) < 500:
            return None
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            csv_name = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
            if not csv_name: return None
            raw = zf.read(csv_name)
        df = pd.read_csv(io.BytesIO(raw), encoding="cp950", dtype=str, low_memory=False)
    except Exception:
        return None
    df.columns = [c.strip() for c in df.columns]
    if df.shape[1] < 8: return None
    df = df.iloc[:, :8].copy()
    df.columns = ["d", "prod", "strike", "exp", "cp", "t", "px", "vol"]
    for c in ("d", "prod", "exp", "cp", "t"): df[c] = df[c].astype(str).str.strip()
    df = df[df["prod"].str.startswith("TX") & df["cp"].isin(["C", "P"])].copy()
    if df.empty: return None
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["px"] = pd.to_numeric(df["px"], errors="coerce")
    df["vol"] = pd.to_numeric(df["vol"], errors="coerce") / 2.0  # 期交所逐筆數量為買賣雙邊合計
    df = df.dropna(subset=["strike", "px", "vol"]).query("vol > 0 and px > 0")
    # 鎖定當日成交量最大的近月/週選到期約
    top_exp = df.groupby("exp")["vol"].sum().idxmax()
    df = df[df["exp"] == top_exp].copy()
    df["t6"] = df["t"].str.zfill(6)
    df["ts_min"] = pd.to_datetime(df["d"] + " " + df["t6"].str.slice(0, 4), format="%Y%m%d %H%M", errors="coerce")
    return df.dropna(subset=["ts_min"]).sort_values(["strike", "cp", "ts_min", "t6"])

def calc_10m_slopes(df: pd.DataFrame, tx_close: pd.Series):
    # 標準 Tick Rule：依同合約逐筆價差判主動買(+1)/主動賣(-1)，平盤延續前筆方向
    dp = df.groupby(["strike", "cp"])["px"].diff()
    sgn = np.where(dp > 0, 1.0, np.where(dp < 0, -1.0, np.nan))
    df["sgn"] = pd.Series(sgn, index=df.index).groupby([df["strike"], df["cp"]]).ffill().fillna(0.0)
    df = df[df["sgn"] != 0].copy()
    if df.empty: return None

    df["spot"] = df["ts_min"].map(tx_close)
    df = df.dropna(subset=["spot"])
    # 過濾現價 ±1000 點履約價
    df = df[(df["strike"] - df["spot"]).abs() <= 1000.0].copy()
    if df.empty: return None

    # 精確計算每筆主動單對「現價 ±50點 (=每100點)」之損益斜率貢獻 (單位：萬元)
    s_hi, s_lo, k = df["spot"] + 50.0, df["spot"] - 50.0, df["strike"]
    is_c = (df["cp"] == "C").to_numpy()
    dpay_c = np.maximum(0.0, s_hi - k) - np.maximum(0.0, s_lo - k)
    dpay_p = np.maximum(0.0, k - s_hi) - np.maximum(0.0, k - s_lo)
    dpay = np.where(is_c, dpay_c, dpay_p)
    df["slope_wan"] = df["sgn"] * df["vol"] * dpay * 50.0 / 10000.0
    df["b10"] = df["ts_min"].dt.floor("10min")
    return df.groupby("b10").agg(slope_10m=("slope_wan", "sum"), vol_10m=("vol", "sum"))

def eval_segment(sub: pd.DataFrame, name: str, q_cut: float = 0.85, win: int = 120):
    if len(sub) < 40:
        return f"• <b>{name}</b>：樣本不足 ({len(sub)}筆)"
    sub = sub.copy()
    sub["thr"] = sub["slope_30m"].abs().rolling(win, min_periods=25).quantile(q_cut).shift(1)
    ext = sub.dropna(subset=["thr"])
    ext = ext[ext["slope_30m"].abs() >= ext["thr"].clip(lower=15.0)]
    # 60 分鐘冷卻去重：同一波行情不重複計數
    kept, last_ts = [], None
    for ts in ext.index:
        if last_ts is None or (ts - last_ts) >= pd.Timedelta(minutes=60):
            kept.append(ts)
            last_ts = ts
    ext = ext.loc[kept]
    if len(ext) < 10:
        return f"• <b>{name}</b>：去重後獨立樣本不足 ({len(ext)}筆)"
    sgn = np.sign(ext["slope_30m"])
    med_thr = float(ext["thr"].median())
    parts = [f"• <b>{name}</b> (滾動門檻中位 ±{med_thr:.0f}萬｜去重獨立 <b>{len(ext)}</b> 筆)"]
    for h_lbl, col in [("+30m", "r30"), ("+60m", "r60"), ("+120m", "r120")]:
        v = ext[col].dropna()
        if len(v) < 8: continue
        dir_r = (sgn.loc[v.index] * v) - 0.03
        wr = float((dir_r > 0).mean() * 100.0)
        gp, gl = float(dir_r[dir_r > 0].sum()), float(-dir_r[dir_r < 0].sum())
        pf = gp / gl if gl > 0 else 9.99
        avg_pts = float((sgn.loc[v.index] * v / 100.0 * ext.loc[v.index, "entry_px"]).mean())
        parts.append(f"  ├ 順勢 {h_lbl}：勝率 <b>{wr:.1f}%</b>｜PF <b>{pf:.2f}</b>｜均 {dir_r.mean():+.3f}% ({avg_pts:+.1f}點)")
    return "\n".join(parts)

def main():
    tx = load_tx_1m()
    tx_close = tx["close"]
    dates = sorted(tx["date"].unique())[-35:]
    b10_list, ok_days = [], 0
    for d in dates:
        df = fetch_day_ticks(d)
        if df is None: continue
        b10 = calc_10m_slopes(df, tx_close)
        if b10 is not None and not b10.empty:
            b10_list.append(b10)
            ok_days += 1
    if not b10_list:
        send_tg_safe("⚠️ 期交所近30日選擇權逐筆下載失敗"); return

    m10 = pd.concat(b10_list).groupby(level=0).sum().sort_index()
    gap_min = m10.index.to_series().diff().dt.total_seconds().div(60.0).fillna(999)
    sess_id = (gap_min > 25).cumsum()
    m10["slope_30m"] = m10.groupby(sess_id)["slope_10m"].transform(lambda x: x.rolling(3, min_periods=2).sum())

    # 嚴格零偷看：b10 涵蓋 [t, t+10m)，故必須在 t+10m 棒尾才能進場
    entry_ts = m10.index + pd.Timedelta(minutes=10)
    m10["entry_px"] = pd.Series(entry_ts.map(tx_close).to_numpy(), index=m10.index)
    m10 = m10.dropna(subset=["entry_px"]).copy()
    entry_ts = m10.index + pd.Timedelta(minutes=10)
    hm_e = entry_ts.hour * 100 + entry_ts.minute

    for mins, col in [(30, "r30"), (60, "r60"), (120, "r120")]:
        fut_ts = entry_ts + pd.Timedelta(minutes=mins)
        fut_px = pd.Series(fut_ts.map(tx_close).to_numpy(), index=m10.index)
        m10[col] = (fut_px / m10["entry_px"] - 1.0) * 100.0
        fut_hm = fut_ts.hour * 100 + fut_ts.minute
        # 嚴禁跨日夜盤跳空
        cross_day = (hm_e <= 1345) & ((fut_ts.date != entry_ts.date) | (fut_hm > 1345))
        cross_night = ((hm_e >= 1500) | (hm_e <= 500)) & (fut_hm > 500) & (fut_hm < 1500)
        m10.loc[cross_day | cross_night, col] = np.nan

    seg_day = m10[(hm_e >= 910) & (hm_e <= 1310)]
    seg_night = m10[(hm_e >= 1530) | (hm_e <= 400)]
    seg_us = m10[(hm_e >= 2130) | (hm_e <= 30)]

    lines = [
        f"🛡️ <b>零偷看複驗：近 {ok_days} 日「±1000點 TXO 30m 斜率」棒尾進場＋60m去重</b>",
        "━━━━━━━━━━━━━━",
        f"• 嚴格防線：t+10m 棒尾進場｜純歷史滾動 85% 門檻｜60m 冷卻去重｜扣 0.03%",
        "",
        eval_segment(seg_day, "日盤 (09:10~13:10)", win=120),
        "",
        eval_segment(seg_night, "夜盤全段 (15:30~04:00)", win=180),
        "",
        eval_segment(seg_us, "夜盤美股開盤段 (21:30~00:30)", win=80),
    ]
    rep = "\n".join(lines)
    print(rep)
    send_tg_safe(rep)

if __name__ == "__main__":
    main()
