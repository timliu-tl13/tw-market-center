import React, { useState, useEffect, useMemo } from 'react';
import { Activity, RefreshCw, CalendarRange, Sparkles, ShieldAlert, Layers, Crosshair, Radio } from 'lucide-react';

const pctColor = (v) => (Number(v) > 0 ? 'text-rose-400' : Number(v) < 0 ? 'text-emerald-400' : 'text-slate-300');
const pctBg = (v) => (Number(v) > 0 ? 'bg-rose-500/15 border-rose-500/35 text-rose-300' : Number(v) < 0 ? 'bg-emerald-500/15 border-emerald-500/35 text-emerald-300' : 'bg-slate-800/70 border-slate-700 text-slate-300');
const fmtPct = (v) => `${Number(v || 0) > 0 ? '+' : ''}${Number(v || 0).toFixed(2)}%`;

const STATE_META = {
  strong: { label: '🔥 強勢傳導', cls: 'bg-rose-500/20 text-rose-300 border-rose-500/40', bar: 'bg-rose-500' },
  wait: { label: '⏳ 溫和待觸發', cls: 'bg-sky-500/20 text-sky-300 border-sky-500/40', bar: 'bg-sky-400' },
  warn: { label: '⚠️ 逆風警戒', cls: 'bg-amber-500/20 text-amber-300 border-amber-500/40', bar: 'bg-amber-400' }
};

export default function MacroChainPulse({ stockPriceMap = {}, isVaultUnlocked = false }) {
  const [pulse, setPulse] = useState(null);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState('ALL');

  const loadData = () => {
    setLoading(true);
    fetch('/macro_chain_pulse.json?t=' + Date.now())
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (d) setPulse(d); setLoading(false); })
      .catch(() => setLoading(false));
  };
  useEffect(() => { loadData(); }, []);

  const chains = pulse?.chains || [];
  const counts = useMemo(() => ({
    ALL: chains.length,
    strong: chains.filter((c) => c.state_code === 'strong').length,
    wait: chains.filter((c) => c.state_code === 'wait').length,
    warn: chains.filter((c) => c.state_code === 'warn').length
  }), [chains]);
  const visibleChains = useMemo(() => (filter === 'ALL' ? chains : chains.filter((c) => c.state_code === filter)), [chains, filter]);

  const getTwQuote = (code) => {
    const it = stockPriceMap?.[code];
    if (!it || typeof it === 'number') return null;
    return it.chg_pct ?? it.pct ?? it.change_pct ?? null;
  };
  const tnxPx = Number(pulse?.us10y?.price || 0);
  const tnxAlert = tnxPx >= 5.2;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="bg-slate-900/75 border border-slate-800 rounded-xl p-4">
          <div className="text-xs text-slate-400 flex justify-between"><span>費城半導體 (SOXX)</span><Activity className="w-4 h-4 text-sky-400" /></div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold">{pulse?.soxx?.price || '-'}</span>
            <span className={`text-sm font-semibold ${pctColor(pulse?.soxx?.chg_pct)}`}>{pulse?.soxx ? fmtPct(pulse.soxx.chg_pct) : '-'}</span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">海外半導體硬體傳導主軸</div>
        </div>
        <div className={`border rounded-xl p-4 ${tnxAlert ? 'bg-amber-950/30 border-amber-500/50' : 'bg-slate-900/75 border-slate-800'}`}>
          <div className="text-xs text-slate-400 flex justify-between"><span>美債 10Y 殖利率 (^TNX)</span><ShieldAlert className={`w-4 h-4 ${tnxAlert ? 'text-amber-400' : 'text-slate-400'}`} /></div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold">{tnxPx ? `${tnxPx.toFixed(2)}%` : '-'}</span>
            <span className={`text-sm font-semibold ${pctColor(pulse?.us10y?.chg_pct)}`}>{pulse?.us10y ? fmtPct(pulse.us10y.chg_pct) : '-'}</span>
          </div>
          <div className={`mt-1 text-[11px] ${tnxAlert ? 'text-amber-300 font-medium' : 'text-slate-500'}`}>{tnxAlert ? '⚠️ 逼近 5.30% 突破警戒線' : '距 5.30% 警戒線尚有緩衝'}</div>
        </div>
        <div className="bg-slate-900/75 border border-slate-800 rounded-xl p-4">
          <div className="text-xs text-slate-400 flex justify-between"><span>傳導鏈狀態分布</span><Layers className="w-4 h-4 text-indigo-400" /></div>
          <div className="mt-2 flex items-center gap-3 text-sm font-semibold">
            <span className="text-rose-400">強勢 {counts.strong}</span><span className="text-slate-600">|</span>
            <span className="text-sky-400">待觸發 {counts.wait}</span><span className="text-slate-600">|</span>
            <span className="text-amber-400">警戒 {counts.warn}</span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">依美股龍頭昨夜動能自動定性</div>
        </div>
        <div className="bg-slate-900/75 border border-slate-800 rounded-xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>雷達同步時間</span>
            <button onClick={loadData} className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"><RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />刷新</button>
          </div>
          <div className="text-base font-mono font-semibold mt-1">{pulse?.updated_at || '載入中...'}</div>
          <div className="text-[11px] text-slate-500">06:00 / 08:30 / 16:15 / 22:30 自動校準</div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 bg-slate-900/75 border border-slate-800 rounded-xl p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-bold flex items-center gap-2"><Sparkles className="w-4 h-4 text-amber-400" />Polymarket 真金白銀總經定價</h3>
            <span className="text-[11px] text-slate-400">依總成交量排序</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {(pulse?.polymarket || []).map((p, idx) => (
              <div key={idx} className="bg-slate-950/60 border border-slate-800/90 rounded-lg p-3.5 flex flex-col justify-between">
                <div className="text-xs text-slate-300 font-medium leading-snug">{p.title}</div>
                <div className="mt-2.5">
                  <div className="flex justify-between text-xs mb-1"><span className="font-bold text-amber-300">{p.odds}</span><span className="text-[11px] text-slate-500 font-mono">${p.vol_m}M</span></div>
                  <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden"><div className="h-full bg-gradient-to-r from-sky-500 to-amber-400 rounded-full" style={{ width: `${Math.min(100, Math.max(4, Number(p.prob || 0)))}%` }} /></div>
                </div>
              </div>
            ))}
          </div>
        </div>
        <div className="bg-slate-900/75 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-bold flex items-center gap-2 mb-3"><CalendarRange className="w-4 h-4 text-sky-400" />關鍵總經與法說催化日曆</h3>
          <div className="space-y-2.5">
            {(pulse?.catalysts || []).map((ev, i) => (
              <div key={i} className="flex items-start justify-between gap-2 bg-slate-950/60 border border-slate-800/80 rounded-lg px-3 py-2">
                <div><div className="text-xs font-medium text-slate-200">{ev.event}</div><div className="text-[11px] text-slate-500 font-mono">{ev.date}</div></div>
                <span className={`shrink-0 px-2 py-0.5 rounded text-[11px] font-mono font-bold border ${ev.days_left <= 2 ? 'bg-rose-500/20 text-rose-300 border-rose-500/40' : ev.days_left <= 7 ? 'bg-amber-500/15 text-amber-300 border-amber-500/30' : 'bg-slate-800 text-slate-300 border-slate-700'}`}>{ev.days_left === 0 ? '今日' : `D-${ev.days_left}`}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="bg-slate-900/75 border border-slate-800 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold flex items-center gap-2"><Radio className="w-4 h-4 text-rose-400" />美股龍頭 ➔ 台股供應鏈跨市場傳導矩陣</h2>
            <p className="text-xs text-slate-400 mt-0.5">結合海外收盤動能、催化檢核點與證偽退場線，避免敘事信仰化與跳空追高</p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'ALL', label: `全部 (${counts.ALL})` },
              { id: 'strong', label: `🔥 強勢傳導 (${counts.strong})` },
              { id: 'wait', label: `⏳ 待觸發 (${counts.wait})` },
              { id: 'warn', label: `⚠️ 逆風警戒 (${counts.warn})` }
            ].map((b) => (
              <button key={b.id} onClick={() => setFilter(b.id)} className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${filter === b.id ? 'bg-sky-500/20 border-sky-400 text-sky-200' : 'bg-slate-950/60 border-slate-800 text-slate-400 hover:text-slate-200'}`}>{b.label}</button>
            ))}
          </div>
        </div>

        <div className="space-y-4">
          {visibleChains.map((c) => {
            const meta = STATE_META[c.state_code] || STATE_META.wait;
            return (
              <div key={c.id} className="bg-slate-950/70 border border-slate-800/90 rounded-xl overflow-hidden">
                <div className={`h-1 w-full ${meta.bar}`} />
                <div className="p-4 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <span className="text-sm font-bold">{c.name}</span>
                      <span className={`px-2.5 py-0.5 text-xs font-semibold rounded-full border ${meta.cls}`}>{meta.label}</span>
                    </div>
                    <div className="text-xs text-slate-400">美股龍頭均值：<span className={`font-mono font-bold ml-1 ${pctColor(c.avg_us_chg)}`}>{fmtPct(c.avg_us_chg)}</span></div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-center">
                    <div className="lg:col-span-5 bg-slate-900/80 border border-slate-800 rounded-lg p-3">
                      <div className="text-[11px] text-slate-400 mb-2 font-medium">🇺🇸 海外／美股先行龍頭</div>
                      <div className="flex flex-wrap gap-2">
                        {(c.us_nodes || []).map((u) => (
                          <div key={u.sym} className={`px-2.5 py-1.5 rounded-lg border text-xs font-mono ${pctBg(u.chg_pct)}`}>
                            <span className="font-bold">{u.sym}</span><span className="ml-1.5">{fmtPct(u.chg_pct)}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                    <div className="lg:col-span-1 flex justify-center text-slate-500 text-sm font-bold">
                      <span className="hidden lg:inline">━━▶</span><span className="lg:hidden">▼ 傳導連動 ▼</span>
                    </div>
                    <div className="lg:col-span-6 bg-slate-900/80 border border-slate-800 rounded-lg p-3">
                      <div className="text-[11px] text-slate-400 mb-2 font-medium">🇹🇼 台股一二線連動供應鏈</div>
                      <div className="flex flex-wrap gap-2">
                        {(c.tw_nodes || []).map((t) => {
                          const qPct = getTwQuote(t.code);
                          return (
                            <div key={t.code} className={`px-2.5 py-1.5 rounded-lg border text-xs flex items-center gap-1.5 ${t.held ? 'bg-indigo-500/15 border-indigo-400/50' : t.watch ? 'bg-sky-500/15 border-sky-400/40' : 'bg-slate-950/70 border-slate-800'}`}>
                              <span className="font-mono text-slate-400">{t.code}</span>
                              <span className="font-semibold">{t.name}</span>
                              {qPct !== null && <span className={`font-mono font-semibold ${pctColor(qPct)}`}>{fmtPct(qPct)}</span>}
                              {t.held && <span className="px-1.5 rounded bg-indigo-500/30 text-indigo-200 text-[10px]">{isVaultUnlocked ? '📦持股' : '⭐核心'}</span>}
                              {t.watch && <span className="px-1.5 rounded bg-sky-500/30 text-sky-200 text-[10px]">👀雷達</span>}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-1 text-xs">
                    <div className="bg-slate-900/50 border border-slate-800/80 rounded-lg px-3 py-2 flex items-start gap-2">
                      <Crosshair className="w-3.5 h-3.5 text-sky-400 shrink-0 mt-0.5" />
                      <div><span className="text-slate-400 font-medium">催化下一步：</span><span className="text-slate-200">{c.next_catalyst}</span></div>
                    </div>
                    <div className="bg-slate-900/50 border border-rose-950/60 rounded-lg px-3 py-2 flex items-start gap-2">
                      <ShieldAlert className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
                      <div><span className="text-rose-300/90 font-medium">證偽／降級線：</span><span className="text-slate-300">{c.invalidation}</span></div>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
