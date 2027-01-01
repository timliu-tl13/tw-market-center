import React, { useState, useEffect, useMemo } from 'react';
import {
  LayoutDashboard, Radar, CalendarRange, Building2, Layers,
  TrendingUp, TrendingDown, Search, SlidersHorizontal, RefreshCw,
  Sparkles, BarChart3, Activity, Crosshair, X, Coins,
  Lock, Unlock, FlaskConical, BookOpen, ShieldCheck, ChevronDown, ChevronUp, Award, ShieldAlert, Radio
} from 'lucide-react';
import RiskJournalVault from './RiskJournalVault';
import MacroChainPulse from './MacroChainPulse';

const fmtNum = (n, d = 2) =>
  n === null || n === undefined || Number.isNaN(Number(n))
    ? '-'
    : Number(n).toLocaleString('zh-TW', { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtInt = (n) =>
  n === null || n === undefined || Number.isNaN(Number(n))
    ? '-'
    : Math.round(Number(n)).toLocaleString('zh-TW');
const pctColor = (v) => (Number(v) > 0 ? 'text-rose-400' : Number(v) < 0 ? 'text-emerald-400' : 'text-slate-300');
const pctSign = (v) => (v === null || v === undefined ? '-' : Number(v) > 0 ? `+${fmtNum(v)}%` : `${fmtNum(v)}%`);
const amtSign = (v) => (Number(v) > 0 ? `+${fmtNum(v, 2)}` : `${fmtNum(v, 2)}`);

const HEAVY_EXCLUDE = new Set([
  '2330', '2317', '2454', '2412', '2308', '2382', '3045', '4904',
  '6505', '1301', '1303', '2002', '1216', '2633', '2912', '9904'
]);
const isExcludedMegaCap = (code) => {
  const c = String(code || '').trim();
  return c.startsWith('28') || c.startsWith('58') || c.startsWith('60') || HEAVY_EXCLUDE.has(c);
};

// 保底預設目錄（實際執行時優先動態讀取 /strategy_registry.json 單一來源）
const FALLBACK_LIVE_CATALOG = [
  { id: 'I2b', name: '⚡ 09:15 I2b v2.0 雙軌空 (台積翻黑/跨日電子失血・週三休)', asset: '台指期(1m日內雙軌)', dir: '放空', hold: '09:16-13:30(週三休)', sharpe: 1.78, tierTag: '🏆 雙軌5/5關・AA 1.0% / A 0.75%' },
  { id: 'I6',  name: '⚡ 09:30 平開強電子擴散多 (Parkinson 1.5R)',              asset: '台指期(1m日內)',     dir: '做多', hold: '09:31-13:30',         sharpe: 1.16, tierTag: '🏆 5/5關・A級(0.75%)' },
  { id: 'N1',  name: '🌙 15:15 外資大買夜盤順勢多 (隔早08:45平)',                asset: '台指期(15:15夜盤)',  dir: '做多', hold: '15:15-隔早08:45',     sharpe: 1.12, tierTag: '🏆 5/5關・A級(0.75%)' },
  { id: 'S8',  name: '⑧ 月結算日偏多順勢',                                       asset: '台指期(08:45日盤)',  dir: '做多', hold: '抱1日(08:45-13:45)',  sharpe: 0.84, tierTag: '🏆 5/5關・AA級(1.0%)' },
  { id: 'A2',  name: '🌪️ 30m 壓縮甦醒全天候突破 (多36h/空8h)',                   asset: '台指期(30m日夜全盤)', dir: '多空雙向', hold: '多36h / 空8h',    sharpe: 1.34, tierTag: '🏆 5/5關・A級(0.30%・雙槽鎖)' },
  { id: 'H1',  name: '🛡️ 空頭季線雙均底倉護盾 (破季線+外資5日賣・站回月線解)',   asset: '台指期(空頭波段護盾)', dir: '放空', hold: '最長25日/站回MA20解', sharpe: 1.08, tierTag: '🏆 5/5關・A級(0.50% / 現貨50%對沖)' },
  { id: 'A1',  name: '⚡ 15m 衝擊波肯特納順勢 (多16h/閃崩空4.5h)',               asset: '台指期(15m日夜全盤)', dir: '多空雙向', hold: '多16h / 空4.5h',  sharpe: 1.29, tierTag: '🏆 5/5關・A級(0.35%・雙槽鎖)' },
  { id: 'A3L', name: '🚀 15m 急跌深V絕地大軋空 (純多16h)',                       asset: '台指期(15m日夜全盤)', dir: '做多', hold: '純多最長16h',         sharpe: 1.24, tierTag: '🏆 5/5關・A級(0.30%・雙槽鎖)' },
  { id: 'S7',  name: '⑦ 法人賣超正價差空 (TXO濾網)',                            asset: '台指期(08:45日盤)',  dir: '放空', hold: '抱1日(08:45進)',      sharpe: 0.78, tierTag: '🟡 3/5關・B/AA級(0.5~1.0%)' },
  { id: 'M1',  name: '🤖 AI自動選股波段多單 v2.0 (T+20吊燈防禦)',                asset: '個股波段多(5槽×10萬)', dir: '做多', hold: '最長20日(吊燈出)',   sharpe: 1.10, tierTag: '🤖 3年盲測・A級(5槽×10萬)' },
  { id: 'S2',  name: '② 隔日沖爆量破VWAP空 (09:15當沖空)',                      asset: '個股5m當沖空',       dir: '放空', hold: '09:15-13:20',         sharpe: 1.45, tierTag: '✅ 4/5關・B級(0.5%)' },
  { id: 'S1',  name: '① 隔日打黑K v5.0 (09:15無量誘多空)',                      asset: '個股當沖/隔日空',     dir: '放空', hold: '09:15-13:25',         sharpe: 0.95, tierTag: '📋 樣本外・B級(0.5%)' }
];

function b64ToBytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

async function decryptAlphaVault(vaultJson, password) {
  const enc = new TextEncoder();
  const salt = b64ToBytes(vaultJson.salt);
  const iv = b64ToBytes(vaultJson.iv);
  const ct = b64ToBytes(vaultJson.ct);
  const iterations = Number(vaultJson.iter || 150000);

  const keyMaterial = await window.crypto.subtle.importKey(
    'raw',
    enc.encode(password),
    { name: 'PBKDF2' },
    false,
    ['deriveKey']
  );

  const aesKey = await window.crypto.subtle.deriveKey(
    { name: 'PBKDF2', salt, iterations, hash: 'SHA-256' },
    keyMaterial,
    { name: 'AES-GCM', length: 256 },
    false,
    ['decrypt']
  );

  const plainBuffer = await window.crypto.subtle.decrypt(
    { name: 'AES-GCM', iv },
    aesKey,
    ct
  );

  const plainText = new TextDecoder().decode(plainBuffer);
  return JSON.parse(plainText);
}

async function safeFetchJson(url) {
  try {
    const r = await fetch(url);
    if (!r.ok) return null;
    const ct = r.headers.get('content-type') || '';
    if (ct.includes('text/html')) return null;
    return await r.json();
  } catch {
    return null;
  }
}

export default function App() {
  const [data, setData] = useState(null);
  const [regimeData, setRegimeData] = useState(null);
  const [certReport, setCertReport] = useState(null);
  const [registryData, setRegistryData] = useState(null);
  const [t20Forward, setT20Forward] = useState(null);
  const [cbRadar, setCbRadar] = useState(null);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState('home');
  const [diagQuery, setDiagQuery] = useState('');

  const [dispThresh, setDispThresh] = useState(20);
  const [dtThresh, setDtThresh] = useState(40);
  const [marginThresh, setMarginThresh] = useState(25);
  const [itMinAmt, setItMinAmt] = useState(20000);
  const [showParams, setShowParams] = useState(false);

  const [sectorGroup, setSectorGroup] = useState('ALL');
  const [sectorSort, setSectorSort] = useState('d');

  // 加密策略實驗室、正式上線策略帳本、私房月營收雷達 & 部位覆盤金庫共用密碼狀態
  const [sharedVaultPwd, setSharedVaultPwd] = useState('');
  const [vaultPassInput, setVaultPassInput] = useState('');
  const [vaultError, setVaultError] = useState('');
  const [vaultUnlocking, setVaultUnlocking] = useState(false);
  const [unlockedLabData, setUnlockedLabData] = useState(null);
  const [unlockedLiveLedger, setUnlockedLiveLedger] = useState(null);
  const [unlockedRevRadar, setUnlockedRevRadar] = useState(null);
  const [revRadarSubView, setRevRadarSubView] = useState('KINGS');
  const [labCategory, setLabCategory] = useState('PRODUCTION');
  const [labDirection, setLabDirection] = useState('ALL');
  const [labSort, setLabSort] = useState('date');
  const [labSearch, setLabSearch] = useState('');
  const [expandedCards, setExpandedCards] = useState({});

  // 清除舊版瀏覽器本機覆寫快取，確保「正式上線策略」與「策略實驗室」100% 由 strategy_registry.json 單一來源同步
  useEffect(() => {
    try {
      localStorage.removeItem('alpha_lab_custom_prod_v3');
    } catch {
      // ignore
    }
  }, []);

  const isV2Verified = (item) => String(item?.engine_ver || '').startsWith('v2');
  const isExpProduction = (item) => Boolean(item?._isCanonicalProd);
  const isExpCandidate = (item) =>
    !item?._isCanonicalProd &&
    !item?._supersededByProdId &&
    isV2Verified(item) &&
    item.engine_ver !== 'v2_unverifiable' &&
    (Boolean(item._isRegistryCandidate) || Boolean(item.arena_certified) || Number(item.gates_passed || 0) >= 4);

  useEffect(() => {
    fetch('/market_dashboard_data.json?t=' + Date.now())
      .then((res) => res.json())
      .then((json) => {
        setData(json);
        setLoading(false);
      })
      .catch(() => setLoading(false));

    fetch('/market_regime_backtest.json?t=' + Date.now())
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (json) setRegimeData(json);
      })
      .catch(() => {});

    fetch('/strategy_certification_report.json?t=' + Date.now())
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (json) setCertReport(json);
      })
      .catch(() => {});

    fetch('/strategy_registry.json?t=' + Date.now())
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (json) setRegistryData(json);
      })
      .catch(() => {});

    fetch('/t20_forward_latest.json?t=' + Date.now())
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (json) setT20Forward(json);
      })
      .catch(() => {});

    fetch('/cb_sponsor_radar.json?t=' + Date.now())
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (json) setCbRadar(json);
      })
      .catch(() => {});
  }, []);

  const tryUnlockAllVaults = async (pwd, silent = false) => {
    if (!pwd) return;
    setVaultUnlocking(true);
    if (!silent) setVaultError('');
    try {
      const ts = Date.now();
      const [labJson, liveJson, revVaultJson] = await Promise.all([
        safeFetchJson('/alpha_lab_vault.json?t=' + ts),
        safeFetchJson('/live_strategies_vault.json?t=' + ts),
        safeFetchJson('/monthly_rev_radar_vault.json?t=' + ts)
      ]);

      let anyUnlocked = false;
      if (labJson && labJson.ct && labJson.salt && labJson.iv) {
        const decLab = await decryptAlphaVault(labJson, pwd);
        setUnlockedLabData(decLab);
        anyUnlocked = true;
      }
      if (liveJson && liveJson.ct && liveJson.salt && liveJson.iv) {
        const decLive = await decryptAlphaVault(liveJson, pwd);
        setUnlockedLiveLedger(decLive);
        anyUnlocked = true;
      }
      if (revVaultJson && revVaultJson.ct && revVaultJson.salt && revVaultJson.iv) {
        const decRev = await decryptAlphaVault(revVaultJson, pwd);
        setUnlockedRevRadar(decRev);
        anyUnlocked = true;
      } else if (anyUnlocked) {
        // 向下相容過渡期：若尚未執行新版加密腳本，僅在主金庫密碼通過驗證後才載入既有 JSON
        const legacyRev = await safeFetchJson('/monthly_rev_radar.json?t=' + ts);
        if (legacyRev && legacyRev.target_ym) {
          setUnlockedRevRadar(legacyRev);
        }
      }

      if (!anyUnlocked) {
        throw new Error('尚未找到加密金庫檔，請先執行一次排程產生加密金庫');
      }
      setSharedVaultPwd(pwd);
      setVaultPassInput('');
    } catch (err) {
      if (!silent) {
        if (err?.name === 'OperationError') {
          setVaultError('密碼錯誤，AES-256-GCM 解密失敗');
        } else {
          setVaultError(err?.message || '解密失敗，請確認密碼是否與 GitHub Secrets 一致');
        }
      }
    } finally {
      setVaultUnlocking(false);
    }
  };

  const handleUnlockVault = async (e) => {
    e.preventDefault();
    const pwd = vaultPassInput.trim();
    if (!pwd) return;
    await tryUnlockAllVaults(pwd, false);
  };

  const handleLockVault = () => {
    setUnlockedLabData(null);
    setUnlockedLiveLedger(null);
    setUnlockedRevRadar(null);
    setSharedVaultPwd('');
    setVaultPassInput('');
    setVaultError('');
  };

  const jumpToPrivateRevRadar = (subView = 'KINGS') => {
    setRevRadarSubView(subView);
    setActiveTab('rev');
    setTimeout(() => {
      const el = document.getElementById('private-rev-radar');
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 80);
  };

  const toggleCardExpand = (idx) => {
    setExpandedCards((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  // 從單一來源 /strategy_registry.json 動態建立正式主力清單（同時驅動 Tab 7 實盤戰情室與 Tab 8 策略實驗室）
  const dynamicLiveCatalog = useMemo(() => {
    const mapDirZh = (d) =>
      d === 'long' || d === '做多'
        ? '做多'
        : d === 'short' || d === '放空'
        ? '放空'
        : '多空雙向';
    const regList = (registryData?.strategies || [])
      .filter((s) => s.active !== false)
      .map((s) => ({
        id: s.id,
        name: s.name,
        asset: s.asset || (s.asset_type === 'futures' ? '台指期' : '個股'),
        dir: s.dir_zh || mapDirZh(s.direction),
        hold: s.hold_label || s.timeframe || (s.hold_days === 0 ? '日內當沖' : `${s.hold_days || 1}日`),
        sharpe: s.bench_sharpe ?? null,
        tier: s.tier || 'B',
        gates: s.gates || '',
        tierTag: s.tier_tag || `${s.gates ? `🏆 ${s.gates}關・` : ''}${s.tier || 'B'}級`
      }));
    return regList.length > 0 ? regList : FALLBACK_LIVE_CATALOG;
  }, [registryData]);

  // 將策略實驗室金庫 (alpha_lab_vault.json) 與單一來源註冊中心 (strategy_registry.json) 即時對齊：
  // 1. 確保「正式定案主力」永遠與 strategy_registry.json 的在線主力 (12支) 1:1 精準同步，不因排程時差缺漏新主力；
  // 2. 將已併入在線主力之舊版演進卡或子軌道 (如 F4 併入 I2b v2.0、M1 舊版) 自動標記歸檔，避免誤入「潛力候補池」；
  // 3. 「潛力候補池」僅收錄非在線主力且通過五關審計 (gates_passed >= 4 / status === 'candidate') 之正式候補。
  const reconciledLabExperiments = useMemo(() => {
    if (!unlockedLabData) return [];
    const rawExps = Array.isArray(unlockedLabData.experiments) ? unlockedLabData.experiments : [];
    const regStrategies = Array.isArray(registryData?.strategies) && registryData.strategies.length > 0
      ? registryData.strategies
      : FALLBACK_LIVE_CATALOG.map((fb) => ({
          id: fb.id,
          name: fb.name,
          asset: fb.asset,
          asset_type: fb.asset.includes('台指期') ? 'futures' : 'stock',
          dir_zh: fb.dir,
          hold_label: fb.hold,
          bench_sharpe: fb.sharpe,
          tier_tag: fb.tierTag,
          lab_keyword: fb.id,
          active: true
        }));

    const activeRegs = regStrategies.filter((s) => s.active !== false);
    const candidateRegs = regStrategies.filter((s) => s.active === false && s.status === 'candidate');

    const mapDirZh = (d) =>
      d === 'long' || d === '做多'
        ? '做多'
        : d === 'short' || d === '放空'
        ? '放空'
        : '多空雙向';

    const matchesReg = (exp, rs) => {
      const sid = String(rs.id || '').trim().toLowerCase();
      if (!sid) return false;
      for (const fld of ['strat_id', 'id', 'family_id']) {
        const val = String(exp[fld] || '').trim().toLowerCase();
        if (val && val === sid) return true;
      }
      const hay = `${exp.name || ''} ${exp.family_name || ''} ${exp.family_id || ''}`.toLowerCase();
      const kws = [...(Array.isArray(rs.match_keywords) ? rs.match_keywords : [])];
      if (rs.lab_keyword) kws.push(rs.lab_keyword);
      return kws.some((kw) => {
        const k = String(kw || '').trim().toLowerCase();
        return k && hay.includes(k);
      });
    };

    const primaryIdxByReg = {};
    const belongsToRegByIdx = {};

    activeRegs.forEach((rs) => {
      const matchedIndices = [];
      rawExps.forEach((exp, idx) => {
        if (!Object.prototype.hasOwnProperty.call(belongsToRegByIdx, idx) && matchesReg(exp, rs)) {
          matchedIndices.push(idx);
        }
      });
      if (matchedIndices.length > 0) {
        matchedIndices.sort((aIdx, bIdx) => {
          const ea = rawExps[aIdx];
          const eb = rawExps[bIdx];
          const pa = ea.tier === 'production' ? 1 : 0;
          const pb = eb.tier === 'production' ? 1 : 0;
          if (pb !== pa) return pb - pa;
          const mainKw = String(rs.lab_keyword || rs.id || '').toLowerCase();
          const ka = mainKw && String(ea.name || '').toLowerCase().includes(mainKw) ? 1 : 0;
          const kb = mainKw && String(eb.name || '').toLowerCase().includes(mainKw) ? 1 : 0;
          if (kb !== ka) return kb - ka;
          const da = String(ea.date || '');
          const db = String(eb.date || '');
          if (db !== da) return db.localeCompare(da);
          return String(eb.version || '').localeCompare(String(ea.version || ''));
        });
        primaryIdxByReg[rs.id] = matchedIndices[0];
        matchedIndices.forEach((mi) => {
          belongsToRegByIdx[mi] = rs.id;
        });
      }
    });

    const canonicalProdCards = activeRegs.map((rs, orderIdx) => {
      const isStk = rs.asset_type === 'stock';
      const dirZh = rs.dir_zh || mapDirZh(rs.direction);
      const bestIdx = primaryIdxByReg[rs.id];
      if (bestIdx !== undefined) {
        const base = rawExps[bestIdx];
        const forceRegistryMetrics = rs.id === 'I2b';
        return {
          ...base,
          strat_id: rs.id,
          family_id: base.family_id || rs.id,
          name: rs.name || base.name,
          date: rs.updated_date || base.date,
          version: rs.version || base.version,
          type: isStk ? 'stock' : 'futures',
          subtype: rs.subtype || base.subtype || (isStk ? '個股策略' : '台指期策略'),
          direction: dirZh || base.direction,
          hold_label: rs.hold_label || base.hold_label,
          trades: forceRegistryMetrics && rs.bench_trades !== undefined ? rs.bench_trades : (base.trades ?? rs.bench_trades ?? 0),
          win_rate: forceRegistryMetrics && rs.bench_wr !== undefined ? rs.bench_wr : (base.win_rate ?? rs.bench_wr ?? 0),
          payoff_ratio: forceRegistryMetrics && rs.bench_payoff !== undefined ? rs.bench_payoff : (base.payoff_ratio ?? rs.bench_payoff),
          avg_pts: !isStk ? (forceRegistryMetrics && rs.bench_avg_pts !== undefined ? rs.bench_avg_pts : (base.avg_pts ?? rs.bench_avg_pts)) : base.avg_pts,
          avg_ret: isStk ? (forceRegistryMetrics && rs.bench_avg_ret !== undefined ? rs.bench_avg_ret : (base.avg_ret ?? rs.bench_avg_ret)) : base.avg_ret,
          profit_factor: forceRegistryMetrics && rs.bench_pf !== undefined ? rs.bench_pf : (base.profit_factor ?? rs.bench_pf),
          sharpe: forceRegistryMetrics && rs.bench_sharpe !== undefined ? rs.bench_sharpe : (base.sharpe ?? rs.bench_sharpe),
          max_dd: forceRegistryMetrics && rs.bench_mdd !== undefined ? rs.bench_mdd : (base.max_dd ?? rs.bench_mdd),
          hypothesis: forceRegistryMetrics && rs.summary_desc ? rs.summary_desc : (base.hypothesis || rs.summary_desc || ''),
          delta_note: rs.cert_note || base.delta_note,
          condition_desc: base.condition_desc || rs.summary_desc || '',
          robustness: base.robustness || rs.cert_note || '',
          lesson: base.lesson || rs.summary_desc || '',
          tier: 'production',
          passed: true,
          _isCanonicalProd: true,
          _prodOrder: orderIdx,
          _tierTag: rs.tier_tag || ''
        };
      }

      return {
        strat_id: rs.id,
        family_id: rs.id,
        name: rs.name,
        date: rs.updated_date || registryData?.updated_at || '2026-12-24',
        version: rs.version || 'v1.0',
        type: isStk ? 'stock' : 'futures',
        subtype: rs.subtype || (isStk ? '個股策略' : '台指期策略'),
        direction: dirZh,
        hold_label: rs.hold_label || rs.timeframe || '波段',
        engine_ver: rs.engine_ver || 'v2_intraday_1m',
        trades: rs.bench_trades ?? 0,
        win_rate: rs.bench_wr ?? 0,
        payoff_ratio: rs.bench_payoff,
        avg_pts: !isStk ? (rs.bench_avg_pts ?? 0) : undefined,
        avg_ret: isStk ? (rs.bench_avg_ret ?? 0) : undefined,
        profit_factor: rs.bench_pf,
        sharpe: rs.bench_sharpe,
        max_dd: rs.bench_mdd,
        hypothesis: rs.summary_desc || `${rs.name}（單一來源註冊中心同步）`,
        delta_note: rs.cert_note || '',
        condition_desc: rs.summary_desc || rs.timeframe || '',
        pandas_expr: `[${rs.id}] 已通過五關審計並納編至 public/strategy_registry.json (${registryData?.version || 'v3.5'}) 實盤自動追蹤`,
        robustness: rs.cert_note || '',
        lesson: rs.summary_desc || '',
        tier: 'production',
        passed: true,
        _isCanonicalProd: true,
        _isSynthesized: true,
        _prodOrder: orderIdx,
        _tierTag: rs.tier_tag || ''
      };
    });

    const regCandidateCards = candidateRegs.map((rs) => {
      const isStk = rs.asset_type === 'stock';
      return {
        strat_id: rs.id,
        family_id: rs.id,
        name: rs.name,
        date: rs.updated_date || registryData?.updated_at || '',
        version: rs.version || 'v1.0',
        type: isStk ? 'stock' : 'futures',
        subtype: rs.subtype || (isStk ? '個股策略' : '台指期策略'),
        direction: rs.dir_zh || mapDirZh(rs.direction),
        hold_label: rs.hold_label || rs.timeframe || '波段',
        engine_ver: rs.engine_ver || 'v2_daily',
        trades: rs.bench_trades ?? 0,
        win_rate: rs.bench_wr ?? 0,
        payoff_ratio: rs.bench_payoff,
        avg_pts: !isStk ? (rs.bench_avg_pts ?? 0) : undefined,
        avg_ret: isStk ? (rs.bench_avg_ret ?? 0) : undefined,
        profit_factor: rs.bench_pf,
        sharpe: rs.bench_sharpe,
        max_dd: rs.bench_mdd,
        hypothesis: rs.summary_desc || '',
        delta_note: rs.cert_note || '',
        condition_desc: rs.summary_desc || '',
        pandas_expr: '',
        robustness: rs.cert_note || '',
        lesson: rs.summary_desc || '',
        tier: 'candidate',
        passed: true,
        _isCanonicalProd: false,
        _isRegistryCandidate: true
      };
    });

    const primaryIdxSet = new Set(Object.values(primaryIdxByReg));
    const historicalCards = [];
    rawExps.forEach((exp, idx) => {
      if (primaryIdxSet.has(idx)) return;
      historicalCards.push({
        ...exp,
        _isCanonicalProd: false,
        _supersededByProdId: belongsToRegByIdx[idx] || null
      });
    });

    return [...canonicalProdCards, ...regCandidateCards, ...historicalCards];
  }, [unlockedLabData, registryData]);

  const stockPriceMap = useMemo(() => {
    const map = {};
    if (data?.all_quotes) {
      Object.entries(data.all_quotes).forEach(([code, info]) => {
        map[code] = { close: Number(info.p || 0), name: info.n || '' };
      });
    }
    if (data?.v7_stocks) {
      data.v7_stocks.forEach((s) => {
        if (s.c && s.p) {
          map[s.c] = { close: Number(s.p), name: s.n || map[s.c]?.name || '' };
        }
      });
    }
    return map;
  }, [data]);

  const evaluatedAllV7 = useMemo(() => {
    if (!data?.v7_stocks) return [];
    return data.v7_stocks.map((s) => {
      const sd = s.d1 > dispThresh && s.dd > 10 ? 1 : 0;
      const sdt = s.dt1 > dtThresh && (s.dt1 - (s.dt5 || 0)) >= 0 ? 1 : 0;
      const sm = s.m1 > marginThresh && (s.m1 - (s.m5 || 0)) >= 0 ? 1 : 0;
      const smf = s.smf || (s.mf1 < -5 && s.mf5 < -3 ? 1 : 0);
      const sit = s.it5_amt < -itMinAmt ? 1 : 0;
      const bs = sd + sdt + sm + smf + sit;

      const hasSingleChipData =
        Math.abs(Number(s.d1 ?? 0)) > 0.001 ||
        Math.abs(Number(s.mf1 ?? 0)) > 0.001 ||
        Math.abs(Number(s.mf5 ?? 0)) > 0.001;
      const hasNewsRisk = Array.isArray(s.news_risk) && s.news_risk.length > 0;

      const isChipCleanAndFocused = hasSingleChipData && bs === 0 && s.d1 <= -5 && s.mf5 >= 1.0 && s.mf1 >= 0;
      const sms = s.sms === 1 ? 1 : 0;
      const sit_buy = isChipCleanAndFocused && s.it5_amt >= itMinAmt && (s.sit_buy === 1 || sms === 1) ? 1 : 0;
      const sg = isChipCleanAndFocused && s.mf5 > 3 && s.d1 < -15 && (s.sg === 1 || s.dd < -10) && s.dt1 >= 15 && s.dt1 <= dtThresh ? 1 : 0;
      const isWavePrime = isChipCleanAndFocused && sms === 1;

      const volRatio = Number(s.vr1 ?? s.vr5 ?? 1.0);
      const isChipConcentrated = Number(s.d1 ?? 0) <= -15 || Number(s.mf5 ?? 0) >= 3.5;
      const isSurgeVolWeak = !isChipConcentrated && s.chg >= -2.0 && (bs === 1 || bs === 2) && volRatio >= 1.5;
      const isEarlyCrack = !isChipConcentrated && s.chg >= -2.0 && bs === 1 && ((s.chg || 0) >= 1.0 || (s.dt1 || 0) >= 18);

      const isBlackKPrime =
        hasSingleChipData &&
        !hasNewsRisk &&
        !isChipConcentrated &&
        s.chg >= -2.0 &&
        bs >= 1 &&
        bs <= 3 &&
        (isSurgeVolWeak || bs === 2 || bs === 3 || isEarlyCrack);

      let blackKPriority = 0;
      if (isSurgeVolWeak) {
        blackKPriority = 100 + volRatio * 10;
      } else if (bs === 2 || bs === 3) {
        blackKPriority = 60 + (4 - bs) * 5 + ((s.chg || 0) >= 1.0 ? 10 : 0);
      } else if (isEarlyCrack) {
        blackKPriority = 40 + (s.chg || 0);
      }

      let dynamicAdv = s.adv || '－中性觀望';
      if (!hasSingleChipData) {
        dynamicAdv = '⏳盤後分點資料尚未完整（暫不納入評選）';
      } else if (hasNewsRisk) {
        dynamicAdv = `⚠️突發利多/漲停防雷(${s.news_risk.join('/')})：禁空警戒`;
      } else if (isWavePrime && sit_buy === 1) {
        dynamicAdv = '★波段首選(投信加分)：主力+投信雙引擎+資減價穩（開盤打大）';
      } else if (isWavePrime) {
        dynamicAdv = '★波段首選：主力分點集中+資減價穩（開盤可進場）';
      } else if (sit_buy === 1) {
        dynamicAdv = '🏦投信真金認養：機構連買且分點集中（沿月線操作）';
      } else if (sg === 1) {
        dynamicAdv = '▲主力吸籌集中：分點籌碼高度集中（觀察突破）';
      } else if (bs >= 4) {
        dynamicAdv = '⚠️極端惡化(4~5分防軋空)：禁空警戒 / 波段避開';
      } else if (isSurgeVolWeak) {
        dynamicAdv = '🔥爆量轉弱(量縮空首選)：隔日預估量≤0.75x狙擊';
      } else if (isBlackKPrime && (bs === 2 || bs === 3)) {
        dynamicAdv = '▼高檔籌碼惡化：打黑K首選 / 隔日量縮才空';
      } else if (isEarlyCrack) {
        dynamicAdv = '⚡初期裂痕(量縮觀察)：1分轉弱＋誘多波動';
      } else if (bs >= 1 && isChipConcentrated) {
        dynamicAdv = '🛡️分點集中/主力偏多(防軋空)：不列入打黑K首選';
      } else if (bs >= 2 && s.chg < -2.0) {
        dynamicAdv = '▽籌碼惡化(已跌)：波段避開 / 勿追低空';
      } else if (bs === 1) {
        dynamicAdv = '△籌碼微幅轉差：波段延後尾盤觀察';
      }

      return {
        ...s,
        sd, sdt, sm, smf, sit, bs, sg, sit_buy, sms,
        hasSingleChipData, hasNewsRisk,
        volRatio, isChipConcentrated, isWavePrime, isBlackKPrime, isSurgeVolWeak, blackKPriority, dynamicAdv
      };
    });
  }, [data, dispThresh, dtThresh, marginThresh, itMinAmt]);

  const evaluatedV7 = useMemo(
    () => evaluatedAllV7.filter((s) => !isExcludedMegaCap(s.c)),
    [evaluatedAllV7]
  );

  const v7Stats = useMemo(() => {
    const completeCnt = evaluatedV7.filter((s) => s.hasSingleChipData).length;
    const chipCoveragePct = evaluatedV7.length > 0 ? Math.round((completeCnt / evaluatedV7.length) * 1000) / 10 : 0;
    const isChipDataComplete = evaluatedV7.length > 0 && chipCoveragePct >= 50;

    const wavePrime = isChipDataComplete ? evaluatedV7.filter((s) => s.isWavePrime) : [];
    const itAdopt = isChipDataComplete ? evaluatedV7.filter((s) => s.sit_buy === 1) : [];
    const mfFocus = isChipDataComplete ? evaluatedV7.filter((s) => s.sg === 1) : [];

    const pureGoodList = isChipDataComplete
      ? evaluatedV7
          .filter((s) => s.isWavePrime || s.sg === 1 || s.sit_buy === 1)
          .sort((a, b) => {
            const tierA = a.isWavePrime && a.sit_buy === 1 ? 4 : a.isWavePrime ? 3 : a.sit_buy === 1 ? 2 : 1;
            const tierB = b.isWavePrime && b.sit_buy === 1 ? 4 : b.isWavePrime ? 3 : b.sit_buy === 1 ? 2 : 1;
            if (tierB !== tierA) return tierB - tierA;
            return (b.sc || 0) - (a.sc || 0);
          })
      : [];

    const pureBadList = isChipDataComplete
      ? evaluatedV7
          .filter((s) => s.isBlackKPrime)
          .sort((a, b) => {
            if (b.blackKPriority !== a.blackKPriority) return b.blackKPriority - a.blackKPriority;
            return (a.sc || 0) - (b.sc || 0);
          })
          .slice(0, 30)
      : [];

    const dispList = isChipDataComplete ? evaluatedV7.filter((s) => s.sd === 1).sort((a, b) => b.d1 - a.d1) : [];
    const dtHotList = evaluatedV7.filter((s) => s.sdt === 1).sort((a, b) => b.dt1 - a.dt1);
    const retailList = evaluatedV7.filter((s) => s.sm === 1).sort((a, b) => b.m1 - a.m1);

    return {
      isChipDataComplete,
      chipCoveragePct,
      wavePrime,
      itAdopt,
      mfFocus,
      dispList,
      dtHotList,
      retailList,
      pureGoodList,
      pureBadList
    };
  }, [evaluatedV7]);

  const sortedItStreak = useMemo(() => {
    const raw = (data?.it_streak || []).filter((s) => s.c && s.c !== '代碼' && Number(s.days) >= 2);
    return [...raw].sort((a, b) => {
      const dDiff = Number(b.days || 0) - Number(a.days || 0);
      if (dDiff !== 0) return dDiff;
      const hDiff = Number(b.hold || 0) - Number(a.hold || 0);
      if (hDiff !== 0) return hDiff;
      return Number(b.chg || 0) - Number(a.chg || 0);
    });
  }, [data]);

  // 僅在金庫解鎖後建立私房月營收雷達個股索引（上鎖時為空物件，不洩漏任何私房訊號）
  const privateRevLookup = useMemo(() => {
    if (!unlockedRevRadar) return {};
    const map = {};
    (unlockedRevRadar.tier_pr_dual_ath || []).forEach((x) => {
      map[x.code] = { ...(map[x.code] || {}), pr: x };
    });
    (unlockedRevRadar.tier_r2b_momentum_ath || []).forEach((x) => {
      map[x.code] = { ...(map[x.code] || {}), r2b: x };
    });
    (unlockedRevRadar.tier_r2a_steady_ath || []).forEach((x) => {
      map[x.code] = { ...(map[x.code] || {}), r2a: x };
    });
    (unlockedRevRadar.sector_divergences_ls2 || []).forEach((p) => {
      (p.losers || []).forEach((ls) => {
        map[ls.code] = { ...(map[ls.code] || {}), loser: ls, pairSector: p.sector };
      });
    });
    return map;
  }, [unlockedRevRadar]);

  const diagResult = useMemo(() => {
    const kw = diagQuery.trim().toLowerCase();
    if (!kw || !data) return null;

    const target =
      evaluatedAllV7.find((s) => String(s.c).toLowerCase() === kw || String(s.n).toLowerCase() === kw) ||
      evaluatedAllV7.find((s) => String(s.c).toLowerCase().includes(kw) || String(s.n).toLowerCase().includes(kw));

    const breakoutHit = (data.sd_breakout || []).find((s) => String(s.c).toLowerCase() === kw || String(s.n).toLowerCase().includes(kw));
    const volRedHit = (data.sd_vol_red || []).find((s) => String(s.c).toLowerCase() === kw || String(s.n).toLowerCase().includes(kw));
    const shortHit = (data.sd_short || []).filter((s) => /^\d+$/.test(String(s.c || '').trim())).find((s) => String(s.c).toLowerCase() === kw || String(s.n).toLowerCase().includes(kw));
    const streakHit = sortedItStreak.find((s) => String(s.c).toLowerCase() === kw || String(s.n).toLowerCase().includes(kw));
    const freshHit = (data.it_fresh || []).find((s) => String(s.c).toLowerCase() === kw || String(s.n).toLowerCase().includes(kw));

    let quoteEntry = null;
    if (!target && data.all_quotes) {
      if (data.all_quotes[kw]) {
        quoteEntry = { c: kw, ...data.all_quotes[kw] };
      } else {
        const foundKey = Object.keys(data.all_quotes).find(
          (k) => k.toLowerCase().includes(kw) || String(data.all_quotes[k].n || '').toLowerCase().includes(kw)
        );
        if (foundKey) {
          quoteEntry = { c: foundKey, ...data.all_quotes[foundKey] };
        }
      }
    }

    const code = target?.c || quoteEntry?.c || breakoutHit?.c || volRedHit?.c || shortHit?.c || streakHit?.c || freshHit?.c;
    const name = target?.n || quoteEntry?.n || breakoutHit?.n || volRedHit?.n || shortHit?.n || streakHit?.n || freshHit?.n;
    if (!code) return { notFound: true, kw };

    const price = target?.p ?? quoteEntry?.p ?? breakoutHit?.p ?? volRedHit?.p ?? streakHit?.p ?? freshHit?.p;
    const chg = target?.chg ?? quoteEntry?.chg ?? shortHit?.chg ?? streakHit?.chg ?? freshHit?.chg;
    const revInfo = data.monthly_revenue?.stock_map?.[code];
    const privRev = privateRevLookup[code];

    const badges = [];
    if (isExcludedMegaCap(code)) badges.push({ label: '權值/金融股(不入選股榜)', tone: 'slate' });
    if (target && !target.hasSingleChipData) badges.push({ label: '⏳盤後分點尚未完整更新', tone: 'amber' });
    if (target?.news_risk && target.news_risk.length > 0) badges.push({ label: `⚠️突發利多防軋空(${target.news_risk.join('/')})`, tone: 'rose' });
    if (privRev?.pr) {
      badges.push({ label: `👑PR營收×股價雙創高(初損${privRev.pr.long_sl_price})`, tone: 'rose' });
    } else if (privRev?.r2b) {
      badges.push({ label: `🔥R2b強動能營收創高(初損${privRev.r2b.long_sl_price})`, tone: 'amber' });
    } else if (privRev?.r2a) {
      badges.push({ label: `🌱R2a穩健營收創高(YoY+${privRev.r2a.yoy_pct}%)`, tone: 'sky' });
    } else if (revInfo?.ath) {
      badges.push({ label: `🏆${revInfo.ym}營收創歷史新高`, tone: 'rose' });
    } else if (revInfo && Number(revInfo.yoy) >= 30) {
      badges.push({ label: `💰${revInfo.ym}營收年增 ${pctSign(revInfo.yoy)}`, tone: 'amber' });
    }
    if (privRev?.loser) {
      badges.push({ label: `⚔️同業掉單破線警訊(空損${privRev.loser.short_sl_price})`, tone: 'emerald' });
    }
    if (target?.isWavePrime) badges.push({ label: '★波段首選', tone: 'rose' });
    if (target?.sit_buy === 1) badges.push({ label: '🏦投信加分', tone: 'sky' });
    if (target?.sg === 1) badges.push({ label: '▲主力集中', tone: 'amber' });
    if (target?.sms === 1) badges.push({ label: '◇資減價穩', tone: 'rose' });
    if (streakHit) badges.push({ label: `📈投信連買 ${streakHit.days}日`, tone: 'amber' });
    if (freshHit) badges.push({ label: '🎯投信近60日首度進場', tone: 'rose' });
    if (target?.pin === 1 || breakoutHit) badges.push({ label: '🏆帶量突破多均線', tone: 'rose' });
    if ((target?.vin === 1 || volRedHit) && Number(chg ?? 0) > 0) {
      badges.push({ label: '🔥爆量長紅表態', tone: 'amber' });
    }
    if (shortHit) badges.push({ label: `⚡高券資比 ${fmtNum(shortHit.ratio, 1)}%`, tone: 'purple' });

    if ((target?.bs || 0) >= 4) {
      badges.push({ label: '⚠️極端惡化(4~5分防軋空)', tone: 'amber' });
    } else if ((target?.bs || 0) >= 1 && target?.isChipConcentrated) {
      badges.push({ label: `🛡️分點集中/主力偏多(${fmtNum(target.d1, 1)}%・防軋空)`, tone: 'amber' });
    } else if ((target?.bs || 0) >= 1 && target?.hasNewsRisk) {
      badges.push({ label: `🛡️籌碼惡化(${target.bs}分・觸發防雷禁空)`, tone: 'amber' });
    } else if (target?.isSurgeVolWeak) {
      badges.push({ label: `🔥爆量轉弱(${target.bs}分・量縮空首選)`, tone: 'rose' });
    } else if (target?.isBlackKPrime) {
      badges.push({ label: `▼打黑K首選 (${target.bs}分・量縮空)`, tone: 'emerald' });
    } else if ((target?.bs || 0) >= 2 && target?.hasSingleChipData && Number(chg ?? 0) < -2.0) {
      badges.push({ label: `▽籌碼惡化 (${target.bs}分・已跌不追空)`, tone: 'emerald' });
    } else if ((target?.bs || 0) >= 2 && target?.hasSingleChipData) {
      badges.push({ label: `△籌碼惡化 (${target.bs}分・多空拉鋸勿硬空)`, tone: 'amber' });
    }
    if (target?.sd === 1) badges.push({ label: '籌碼發散', tone: 'emerald' });
    if (target?.sdt === 1) badges.push({ label: '當沖過熱', tone: 'emerald' });
    if (target?.sm === 1) badges.push({ label: '融資追價', tone: 'emerald' });
    if (target?.smf === 1) badges.push({ label: '主力倒貨', tone: 'emerald' });
    if (target?.sit === 1) badges.push({ label: '投信倒貨', tone: 'emerald' });

    if (!target && quoteEntry) {
      badges.push({ label: `成交 ${fmtInt(quoteEntry.v)}張 (未達分點掃描量能)`, tone: 'slate' });
    } else if (badges.length === 0) {
      badges.push({ label: '－籌碼與技術中性觀望', tone: 'slate' });
    }

    return { notFound: false, code, name, price, chg, target, quoteEntry, badges };
  }, [diagQuery, data, evaluatedAllV7, sortedItStreak, privateRevLookup]);

  const filteredLabExps = useMemo(() => {
    if (!reconciledLabExperiments.length) return [];
    const kw = labSearch.trim().toLowerCase();
    return [...reconciledLabExperiments]
      .filter((item) => {
        if (labCategory === 'PRODUCTION' && !isExpProduction(item)) return false;
        if (labCategory === 'EVOLUTION' && !item.family_id) return false;
        if (labCategory === 'PASSED' && !isExpCandidate(item)) return false;
        if (labCategory === 'STOCK' && item.type !== 'stock') return false;
        if (labCategory === 'FUT_SWING' && !(item.type === 'futures' && item.subtype === '台指期波段')) return false;
        if (labCategory === 'FUT_SHORT' && !(item.type === 'futures' && item.subtype !== '台指期波段')) return false;
        if (labDirection !== 'ALL' && item.direction !== labDirection) return false;
        if (kw) {
          const blob = `${item.strat_id || ''} ${item.name || ''} ${item.family_name || ''} ${item.version || ''} ${item.hypothesis || ''} ${item.condition_desc || ''} ${item.lesson || ''} ${item.pandas_expr || ''}`.toLowerCase();
          if (!blob.includes(kw)) return false;
        }
        return true;
      })
      .sort((a, b) => {
        if (labCategory === 'EVOLUTION') {
          const famCmp = String(a.family_id || '').localeCompare(String(b.family_id || ''));
          if (famCmp !== 0) return famCmp;
          if (Boolean(b._isCanonicalProd) !== Boolean(a._isCanonicalProd)) return b._isCanonicalProd ? 1 : -1;
          return String(b.version || '').localeCompare(String(a.version || ''));
        }
        if (labSort === 'sharpe') return Number(b.sharpe ?? -99) - Number(a.sharpe ?? -99);
        if (labSort === 'pf') return Number(b.profit_factor ?? -99) - Number(a.profit_factor ?? -99);
        if (labSort === 'win_rate') return Number(b.win_rate ?? 0) - Number(a.win_rate ?? 0);
        if (labSort === 'mdd') return Number(a.max_dd ?? 99999) - Number(b.max_dd ?? 99999);
        const dateCmp = String(b.date || '').localeCompare(String(a.date || ''));
        if (dateCmp !== 0) return dateCmp;
        return Number(a._prodOrder ?? 999) - Number(b._prodOrder ?? 999);
      });
  }, [reconciledLabExperiments, labCategory, labDirection, labSort, labSearch]);

  const filteredLabLit = useMemo(() => {
    if (!unlockedLabData?.literature) return [];
    const kw = labSearch.trim().toLowerCase();
    return [...unlockedLabData.literature]
      .filter((item) => {
        if (!kw) return true;
        return `${item.title} ${item.core_insight} ${item.tw_application}`.toLowerCase().includes(kw);
      })
      .reverse();
  }, [unlockedLabData, labSearch]);

  if (loading) {
    return (
      <div className="min-h-screen bg-[#0B0F19] flex items-center justify-center text-slate-300">
        <div className="flex items-center gap-3 text-lg font-medium">
          <RefreshCw className="w-6 h-6 animate-spin text-sky-400" />
          正在載入台股多空戰情數據...
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="min-h-screen bg-[#0B0F19] flex items-center justify-center text-rose-400">
        無法讀取 market_dashboard_data.json，請確認檔案已上傳至 public 資料夾。
      </div>
    );
  }

  const ms = data.market_summary || {};
  const revData = data.monthly_revenue || {};
  const pickTracker = data.pick_tracker || {};
  const nowTwDay = new Date(Date.now() + 8 * 3600 * 1000).getUTCDate();
  const hasDailyNewRev =
    nowTwDay <= 10 &&
    ((revData.daily_new_ath || []).length > 0 ||
      (revData.daily_new_mom || []).length > 0 ||
      (revData.daily_new_yoy || []).length > 0);

  const isVaultUnlocked = Boolean(unlockedLabData || unlockedLiveLedger || unlockedRevRadar || sharedVaultPwd);

  const latestRegime = regimeData?.latest || null;
  const regimeTemp = latestRegime?.temperature ?? null;
  const regimeExp = latestRegime?.target_exposure_pct ?? regimeData?.today?.max_exposure_pct ?? null;
  const regimeCmd = latestRegime?.action_cmd || '';
  const regimeOi = latestRegime?.f_oi_net;
  const regimePc = latestRegime?.pc_ratio;

  const revPrList = unlockedRevRadar?.tier_pr_dual_ath || [];
  const revR2bList = unlockedRevRadar?.tier_r2b_momentum_ath || [];
  const revR2aList = unlockedRevRadar?.tier_r2a_steady_ath || [];
  const revPairList = unlockedRevRadar?.sector_divergences_ls2 || [];
  const revMktTemp = unlockedRevRadar?.market_temperature ?? regimeTemp;

  const tabs = [
    { id: 'home', label: '首頁大盤總覽', icon: LayoutDashboard },
    { id: 'chain', label: '🌐 跨市場傳導鏈', icon: Activity },
    { id: 'v7', label: '籌碼篩選', icon: Radar },
    { id: 'inst', label: '法人買賣超', icon: Building2 },
    { id: 'month', label: '當月漲跌幅排行', icon: CalendarRange },
    { id: 'sector', label: '技術突破', icon: Layers },
    { id: 'rev', label: '單月營收', icon: Coins },
    { id: 'live', label: isVaultUnlocked ? '📡 正式上線策略' : '🔒 正式上線策略', icon: Radio },
    { id: 'lab', label: isVaultUnlocked ? '🔓 策略實驗室' : '🔒 策略實驗室', icon: FlaskConical },
    { id: 'risk', label: isVaultUnlocked ? '部位表' : '🔒 部位表', icon: ShieldAlert }
  ];

  const monthStrongList = (data.m_top_liq || []).filter((s) => Number(s.amt_yi) >= 0.5 && Number(s.m_curr) > 0).slice(0, 25);
  const monthWeakList = (data.m_bot_liq || []).filter((s) => Number(s.amt_yi) >= 0.5 && Number(s.m_curr) < 0).slice(0, 25);

  const sortedSectors = [...(data.sectors || [])]
    .filter((s) => sectorGroup === 'ALL' || s.g === sectorGroup)
    .sort((a, b) => (b[sectorSort] ?? -999) - (a[sectorSort] ?? -999));

  const badgeToneClass = {
    rose: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
    sky: 'bg-sky-500/20 text-sky-300 border-sky-500/40',
    amber: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
    purple: 'bg-purple-500/20 text-purple-300 border-purple-500/40',
    emerald: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
    slate: 'bg-slate-800 text-slate-300 border-slate-700'
  };

  const totalProductionCount = reconciledLabExperiments.filter((x) => isExpProduction(x)).length;
  const totalCandidateCount = reconciledLabExperiments.filter((x) => isExpCandidate(x)).length;
  const recentClosedTrades = [...(unlockedLiveLedger?.closed_trades || [])].reverse().slice(0, 20);

  const renderRevRadarStockTable = (items, emptyMsg, mode = 'PR') => {
    if (!items || items.length === 0) {
      return <p className="py-6 text-center text-xs text-slate-500">{emptyMsg}</p>;
    }
    return (
      <div className="overflow-x-auto max-h-[460px] overflow-y-auto">
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-slate-900 z-10">
            <tr className="text-slate-400 border-b border-slate-800 whitespace-nowrap">
              <th className="py-2 text-left">排名 / 個股 / 細產業</th>
              <th className="py-2 text-right">收盤 / 漲跌</th>
              <th className="py-2 text-right">月線乖離</th>
              <th className="py-2 text-right">🛡️ 初始吊燈停損</th>
              <th className="py-2 text-right">單月營收(億)</th>
              <th className="py-2 text-right">年增 YoY / 月增</th>
              <th className="py-2 text-left pl-3">建議週期 / 均量 / 官方備註</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {items.map((x, idx) => {
              const secClean = (x.sector || '').replace(/^細:/, '').replace(/^官:/, '');
              return (
                <tr key={x.code} className="hover:bg-slate-800/40">
                  <td className="py-2.5 pr-2 whitespace-nowrap">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-[11px] text-slate-500">#{idx + 1}</span>
                      <span className="font-mono text-xs text-sky-400">{x.code}</span>
                      <span className="font-bold text-slate-100">{x.name}</span>
                      {x.is_new_today && (
                        <span className="px-1.5 py-0.5 rounded bg-rose-500/25 text-rose-200 border border-rose-400/40 text-[10px] font-bold">
                          🆕新開
                        </span>
                      )}
                      {mode === 'PR' && (
                        <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px]">
                          {x.is_close_ath_today ? '破歷史新高' : '近5日創高'}
                        </span>
                      )}
                    </div>
                    {secClean && (
                      <div className="text-[10px] text-slate-400 mt-0.5 pl-5">
                        {x.sector?.startsWith('細:') ? `🧭 細產業：${secClean}` : `產業：${secClean}`}
                      </div>
                    )}
                  </td>
                  <td className="py-2.5 text-right font-mono whitespace-nowrap">
                    <div className="text-slate-100 font-semibold">{fmtNum(x.close)}</div>
                    <div className={`text-[11px] ${pctColor(x.ret_1d_pct)}`}>{pctSign(x.ret_1d_pct)}</div>
                  </td>
                  <td className={`py-2.5 text-right font-mono font-semibold whitespace-nowrap ${pctColor(x.bias_ma20_pct)}`}>
                    {pctSign(x.bias_ma20_pct)}
                  </td>
                  <td className="py-2.5 text-right font-mono whitespace-nowrap">
                    <div className="text-sky-300 font-bold">{fmtNum(x.long_sl_price)}</div>
                    <div className="text-[10px] text-slate-400">(-{fmtNum(x.sl_width_pct, 1)}%)</div>
                  </td>
                  <td className="py-2.5 text-right font-mono text-amber-300 font-semibold whitespace-nowrap">
                    {fmtNum(x.rev_yi, 2)} 億
                  </td>
                  <td className="py-2.5 text-right font-mono whitespace-nowrap">
                    <div className="text-rose-400 font-bold">{pctSign(x.yoy_pct)}</div>
                    <div className={`text-[10px] ${pctColor(x.mom_pct)}`}>MoM {pctSign(x.mom_pct)}</div>
                  </td>
                  <td className="py-2.5 pl-3 min-w-[210px]">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                        x.is_large_cap
                          ? 'bg-indigo-500/20 text-indigo-300 border border-indigo-500/30'
                          : 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                      }`}>
                        ⏱️ {x.horizon_tag}
                      </span>
                      <span className="font-mono text-[11px] text-slate-400">
                        均量 {fmtNum(x.avg_turn20_yi, 2)}億
                      </span>
                      {x.v7_bs >= 2 && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px]">
                          ⚠️分點惡化{x.v7_bs}分
                        </span>
                      )}
                    </div>
                    {x.note && (
                      <div className="text-[11px] text-slate-400 mt-1 leading-snug">
                        💬 {x.note}
                      </div>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-[#0B0F19] text-slate-100 pb-16">
      <header className="sticky top-0 z-30 bg-[#0B0F19]/95 backdrop-blur border-b border-slate-800/80">
        <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-rose-500/20 to-amber-500/20 border border-rose-500/30 flex items-center justify-center">
              <Activity className="w-5 h-5 text-rose-400" />
            </div>
            <div>
              <h1 className="text-base sm:text-lg font-bold tracking-tight text-white flex items-center gap-2">
                台股多空戰情指揮中心
                <span className="text-[11px] font-normal px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
                  雲端自動同步
                </span>
              </h1>
              <p className="text-xs text-slate-400">
                大盤基準日：<span className="text-slate-200 font-medium">{data.trade_date}</span>
                {data.v7_trade_date && data.v7_trade_date !== data.trade_date && (
                  <> ｜ 籌碼基準日：<span className="text-amber-300 font-medium">{data.v7_trade_date}</span></>
                )}
                {' '}｜ 更新：{data.updated_at}
              </p>
            </div>
          </div>

          {isVaultUnlocked && (
            <button
              onClick={handleLockVault}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 border border-amber-500/40 transition"
            >
              <Unlock className="w-3.5 h-3.5" /> 私人金庫已解鎖（點擊一鍵上鎖）
            </button>
          )}
        </div>

        <div className="max-w-7xl mx-auto px-4 flex overflow-x-auto gap-1 no-scrollbar border-t border-slate-800/50">
          {tabs.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                onClick={() => setActiveTab(t.id)}
                className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 whitespace-nowrap transition-colors ${
                  active
                    ? 'border-rose-500 text-white bg-slate-900/60'
                    : 'border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-900/30'
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? 'text-rose-400' : 'text-slate-500'}`} />
                {t.label}
              </button>
            );
          })}
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 pt-6 space-y-6">
        {/* TAB 1: 首頁大盤總覽 */}
        {activeTab === 'home' && (
          <>
            <div className="bg-slate-900/95 border border-sky-500/30 rounded-xl p-3.5 shadow-lg shadow-sky-950/20">
              <div className="flex flex-col lg:flex-row lg:items-center gap-3">
                <div className="flex items-center gap-2 shrink-0">
                  <div className="w-8 h-8 rounded-lg bg-sky-500/15 border border-sky-500/30 flex items-center justify-center">
                    <Crosshair className="w-4 h-4 text-sky-400" />
                  </div>
                  <div>
                    <div className="text-xs font-bold text-white">個股多空體檢快搜</div>
                    <div className="text-[11px] text-slate-400">支援全市場個股即時診斷</div>
                  </div>
                </div>

                <div className="relative w-full lg:w-64 shrink-0">
                  <Search className="w-4 h-4 text-sky-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={diagQuery}
                    onChange={(e) => setDiagQuery(e.target.value)}
                    placeholder="輸入股號或股名（如 2330）..."
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg pl-9 pr-8 py-1.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-sky-400"
                  />
                  {diagQuery && (
                    <button
                      onClick={() => setDiagQuery('')}
                      className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white"
                      title="清除"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>

                <div className="flex-1 min-h-[36px] flex items-center">
                  {!diagResult ? (
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                      <span>快速點擊測試：</span>
                      {['2330', '3661', '6245', '2313'].map((sample) => (
                        <button
                          key={sample}
                          onClick={() => setDiagQuery(sample)}
                          className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 font-mono text-[11px] border border-slate-700 transition"
                        >
                          {sample}
                        </button>
                      ))}
                    </div>
                  ) : diagResult.notFound ? (
                    <span className="text-xs text-amber-300">
                      找不到「{diagResult.kw}」，請確認代號或股名是否正確
                    </span>
                  ) : (
                    <div className="w-full flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 bg-slate-950/80 border border-slate-800 rounded-lg px-3 py-2">
                      <div className="flex items-center gap-3 shrink-0">
                        <div>
                          <span className="font-mono text-xs text-sky-400 mr-1.5">{diagResult.code}</span>
                          <span className="text-sm font-bold text-white">{diagResult.name}</span>
                        </div>
                        {diagResult.price !== undefined && (
                          <div className="font-mono text-xs">
                            <span className="text-slate-200 font-semibold mr-1.5">{fmtNum(diagResult.price)}</span>
                            <span className={pctColor(diagResult.chg)}>{pctSign(diagResult.chg)}</span>
                          </div>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        {diagResult.badges.map((b, i) => (
                          <span
                            key={i}
                            className={`px-2 py-0.5 rounded border text-[11px] font-semibold whitespace-nowrap ${badgeToneClass[b.tone] || badgeToneClass.slate}`}
                          >
                            {b.label}
                          </span>
                        ))}
                      </div>

                      {diagResult.target ? (
                        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400 font-mono border-t sm:border-t-0 pt-1.5 sm:pt-0 border-slate-800 shrink-0">
                          <span>均線 <strong className="text-slate-200">{diagResult.target.ma_cnt ?? '-'}/3</strong></span>
                          <span>日量比 <strong className="text-amber-300">{fmtNum(diagResult.target.volRatio, 2)}x</strong></span>
                          <span>分散 <strong className={diagResult.target.d1 < 0 ? 'text-rose-300' : 'text-emerald-300'}>{fmtNum(diagResult.target.d1, 1)}%</strong></span>
                          <span>5日主力 <strong className={pctColor(diagResult.target.mf5)}>{pctSign(diagResult.target.mf5)}</strong></span>
                        </div>
                      ) : diagResult.quoteEntry ? (
                        <div className="flex items-center gap-3 text-[11px] text-slate-400 font-mono border-t sm:border-t-0 pt-1.5 sm:pt-0 border-slate-800 shrink-0">
                          <span>日量比 <strong className="text-amber-300">{fmtNum(diagResult.quoteEntry.vr1 ?? diagResult.quoteEntry.vr5, 2)}x</strong></span>
                        </div>
                      ) : null}
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* 大盤五大核心卡片 */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <div className="flex justify-between items-center text-xs text-slate-400 mb-1">
                  <span>加權指數 (TAIEX)</span>
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300">集中市場</span>
                </div>
                <div className={`text-2xl font-bold font-mono ${pctColor(ms.twse_chg)}`}>
                  {fmtNum(ms.twse_index, 2)}
                </div>
                <div className="mt-2 flex items-center justify-between text-xs">
                  <span className={`font-mono font-semibold ${pctColor(ms.twse_chg)}`}>
                    {ms.twse_pts > 0 ? '▲' : '▼'} {fmtNum(Math.abs(ms.twse_pts), 2)} ({pctSign(ms.twse_chg)})
                  </span>
                  <span className="text-slate-400">成交 <strong className="text-slate-200">{fmtNum(ms.twse_amt, 1)}</strong> 億</span>
                </div>
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <div className="flex justify-between items-center text-xs text-slate-400 mb-1">
                  <span>櫃買指數 (TPEx)</span>
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300">中小型股</span>
                </div>
                <div className={`text-2xl font-bold font-mono ${pctColor(ms.tpex_chg)}`}>
                  {fmtNum(ms.tpex_index, 2)}
                </div>
                <div className="mt-2 flex items-center justify-between text-xs">
                  <span className={`font-mono font-semibold ${pctColor(ms.tpex_chg)}`}>
                    {ms.tpex_pts > 0 ? '▲' : '▼'} {fmtNum(Math.abs(ms.tpex_pts), 2)} ({pctSign(ms.tpex_chg)})
                  </span>
                  <span className="text-slate-400">成交 <strong className="text-slate-200">{fmtNum(ms.tpex_amt, 1)}</strong> 億</span>
                </div>
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <div className="flex justify-between items-center text-xs text-slate-400 mb-1">
                  <span>台指期 (TX 日盤)</span>
                  <span className="px-2 py-0.5 rounded bg-sky-950 text-sky-300 border border-sky-800/60">期貨日盤</span>
                </div>
                <div className={`text-2xl font-bold font-mono ${pctColor(ms.tx_chg)}`}>
                  {ms.tx_index ? fmtInt(ms.tx_index) : '-'}
                </div>
                <div className="mt-2 flex items-center justify-between text-xs">
                  <span className={`font-mono font-semibold ${pctColor(ms.tx_chg)}`}>
                    {ms.tx_index ? (
                      <>
                        {Number(ms.tx_pts) >= 0 ? '▲' : '▼'} {fmtInt(Math.abs(ms.tx_pts || 0))} ({pctSign(ms.tx_chg)})
                      </>
                    ) : (
                      '盤後更新後顯示'
                    )}
                  </span>
                  {ms.tx_basis !== undefined && ms.tx_basis !== null && (
                    <span className="text-slate-400">
                      價差 <strong className={`font-mono ${pctColor(ms.tx_basis)}`}>{ms.tx_basis > 0 ? `+${fmtNum(ms.tx_basis, 0)}` : fmtNum(ms.tx_basis, 0)}</strong>
                    </span>
                  )}
                </div>
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <div className="flex justify-between items-center text-xs text-slate-400 mb-1">
                  <span>三大法人合計買賣超</span>
                  <span className="text-slate-500">單位：億元</span>
                </div>
                <div className={`text-2xl font-bold font-mono ${pctColor(ms.inst_total)}`}>
                  {ms.inst_total > 0 ? `+${fmtNum(ms.inst_total, 2)}` : fmtNum(ms.inst_total, 2)} 億
                </div>
                <div className="mt-2 grid grid-cols-3 gap-1 text-[11px] pt-1 border-t border-slate-800/80">
                  <div>外資 <span className={`font-mono font-semibold ${pctColor(ms.foreign_net)}`}>{ms.foreign_net > 0 ? '+' : ''}{fmtNum(ms.foreign_net, 1)}</span></div>
                  <div>投信 <span className={`font-mono font-semibold ${pctColor(ms.trust_net)}`}>{ms.trust_net > 0 ? '+' : ''}{fmtNum(ms.trust_net, 1)}</span></div>
                  <div>自營 <span className={`font-mono font-semibold ${pctColor(ms.dealer_net)}`}>{ms.dealer_net > 0 ? '+' : ''}{fmtNum(ms.dealer_net, 1)}</span></div>
                </div>
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <div className="flex justify-between items-center text-xs text-slate-400 mb-1">
                  <span>大盤融資餘額 ＆ 增減</span>
                  <span className="text-slate-500">散戶槓桿</span>
                </div>
                <div className="text-2xl font-bold font-mono text-amber-300">
                  {fmtNum(ms.margin_bal, 1)} 億
                </div>
                <div className="mt-2 flex items-center justify-between text-xs pt-1 border-t border-slate-800/80">
                  <span>今日增減：<strong className={`font-mono ${pctColor(ms.margin_chg)}`}>{ms.margin_chg > 0 ? `+${fmtNum(ms.margin_chg, 1)}` : fmtNum(ms.margin_chg, 1)} 億</strong></span>
                  <span className="text-slate-400">融券 {fmtNum(ms.short_bal, 1)} 萬張</span>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-5 bg-slate-900/90 border border-slate-800 rounded-xl p-5">
                <h2 className="text-sm font-bold text-white mb-4 flex items-center gap-2">
                  <BarChart3 className="w-4 h-4 text-sky-400" /> 全市場多空與均線結構
                </h2>
                <div className="space-y-3">
                  {(ms.breadth || []).filter((b) => b.name !== '個股總數').map((b) => {
                    const isBull = b.name.includes('紅K') || b.name.includes('上漲') || b.name.includes('突破');
                    return (
                      <div key={b.name}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className="text-slate-300">{b.name}</span>
                          <span className="font-mono text-slate-200">{fmtInt(b.count)} 檔 ({fmtNum(b.pct, 2)}%)</span>
                        </div>
                        <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${isBull ? 'bg-rose-500' : 'bg-emerald-500'}`}
                            style={{ width: `${Math.min(100, Math.max(2, b.pct))}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="lg:col-span-7 bg-slate-900/90 border border-slate-800 rounded-xl p-5">
                <div className="flex items-center justify-between mb-4">
                  <h2 className="text-sm font-bold text-white flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-amber-400" /> 多空策略雷達即時統計（點擊前往明細）
                  </h2>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <button onClick={() => setActiveTab('v7')} className="text-left p-3.5 rounded-xl bg-rose-950/30 border border-rose-500/30 hover:border-rose-400 transition">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-semibold text-rose-300">★ 波段首選（嚴格四底線＋投信加分）</span>
                      <span className="text-xl font-bold font-mono text-rose-400">{v7Stats.wavePrime.length} 檔</span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1">零惡化＋分點集中＋主力偏多＋資減站穩月線</p>
                  </button>

                  <button onClick={() => setActiveTab('v7')} className="text-left p-3.5 rounded-xl bg-amber-950/30 border border-amber-500/30 hover:border-amber-400 transition">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-semibold text-amber-300">▲ 主力吸籌 ＆ 🏦 投信認養</span>
                      <span className="text-xl font-bold font-mono text-amber-400">{v7Stats.pureGoodList.length} 檔</span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1">有投信真金認養加分者自動置頂優先排序</p>
                  </button>

                  <button onClick={() => setActiveTab('v7')} className="text-left p-3.5 rounded-xl bg-emerald-950/30 border border-emerald-500/30 hover:border-emerald-400 transition">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-semibold text-emerald-300">▼ 打黑K首選（已過濾漲停與防雷股）</span>
                      <span className="text-xl font-bold font-mono text-emerald-400">
                        {v7Stats.isChipDataComplete ? `${v7Stats.pureBadList.length} 檔` : '資料更新中'}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1">自動驗證分點完整度・排除漲停/併購/處置軋空陷阱</p>
                  </button>

                  <button onClick={() => setActiveTab('live')} className="text-left p-3.5 rounded-xl bg-purple-950/30 border border-purple-500/30 hover:border-purple-400 transition">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-semibold text-purple-300">
                        {isVaultUnlocked ? `📡 正式上線 ${dynamicLiveCatalog.length} 大精銳帳本` : '🔒 私人量化策略與部位金庫'}
                      </span>
                      <span className="text-sm font-bold font-mono text-amber-400">
                        {isVaultUnlocked
                          ? `已平倉 ${(unlockedLiveLedger?.closed_trades || []).length}｜明日 ${(unlockedLiveLedger?.pending_signals || []).length}`
                          : 'AES-256 加密鎖定'}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1">
                      {isVaultUnlocked
                        ? '已解鎖：檢視日夜盤台指、M1波段、CB/CBAS與月營收雙王牌雷達'
                        : '僅限本人輸入金庫密碼解鎖檢視策略訊號、私房雷達與真實部位'}
                    </p>
                  </button>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <div className="flex justify-between items-center mb-3">
                  <h3 className="text-sm font-bold text-rose-300">★ 今日波段首選 ＆ 籌碼轉佳精選</h3>
                  <button onClick={() => setActiveTab('v7')} className="text-xs text-sky-400 hover:underline">查看完整籌碼篩選 →</button>
                </div>
                {v7Stats.pureGoodList.length === 0 ? (
                  <p className="py-8 text-center text-xs text-slate-400">當日無符合嚴格波段首選或主力吸籌之標的</p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="text-slate-400 border-b border-slate-800">
                          <th className="py-2 text-left">個股</th>
                          <th className="py-2 text-right">收盤/漲幅</th>
                          <th className="py-2 text-right">5日主力%</th>
                          <th className="py-2 text-left pl-2">策略判讀</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {v7Stats.pureGoodList.slice(0, 8).map((s) => (
                          <tr key={s.c} className="hover:bg-slate-800/40">
                            <td className="py-2">
                              <div className="font-mono text-[11px] text-slate-400">{s.c}</div>
                              <div className="font-semibold text-slate-100">{s.n}</div>
                            </td>
                            <td className="py-2 text-right font-mono">
                              <div className="text-slate-100">{fmtNum(s.p)}</div>
                              <div className={`text-[11px] ${pctColor(s.chg)}`}>{pctSign(s.chg)}</div>
                            </td>
                            <td className={`py-2 text-right font-mono ${pctColor(s.mf5)}`}>{pctSign(s.mf5)}</td>
                            <td className="py-2 pl-2 text-amber-300">{s.dynamicAdv.split('：')[0]}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <div className="flex justify-between items-center mb-3">
                  <h3 className="text-sm font-bold text-amber-300">🔥 強勢細產業類股 TOP 8（今日漲幅）</h3>
                  <button onClick={() => setActiveTab('sector')} className="text-xs text-sky-400 hover:underline">查看全部技術突破 →</button>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="text-slate-400 border-b border-slate-800">
                        <th className="py-2 text-left">族群</th>
                        <th className="py-2 text-left">細產業名稱</th>
                        <th className="py-2 text-right">日報酬</th>
                        <th className="py-2 text-right">週報酬</th>
                        <th className="py-2 text-right">月報酬</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {[...(data.sectors || [])].sort((a, b) => b.d - a.d).slice(0, 8).map((sec, idx) => (
                        <tr key={idx} className="hover:bg-slate-800/40">
                          <td className="py-2 text-slate-400">{sec.g}</td>
                          <td className="py-2 font-medium text-slate-200">{sec.n}</td>
                          <td className={`py-2 text-right font-mono font-semibold ${pctColor(sec.d)}`}>{pctSign(sec.d)}</td>
                          <td className={`py-2 text-right font-mono ${pctColor(sec.w)}`}>{pctSign(sec.w)}</td>
                          <td className={`py-2 text-right font-mono ${pctColor(sec.m)}`}>{sec.m !== null ? pctSign(sec.m) : '-'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </>
        )}

        {/* TAB 2: 籌碼篩選 */}
        {activeTab === 'v7' && (
          <>
            {!v7Stats.isChipDataComplete && (
              <div className="bg-amber-950/50 border border-amber-500/50 rounded-xl p-4 flex items-center justify-between gap-3">
                <div className="text-xs text-amber-200">
                  <strong className="text-amber-300 text-sm block mb-0.5">⚠️ 今日盤後分點籌碼資料尚未更新完全（有效覆蓋率僅 {v7Stats.chipCoveragePct}%）</strong>
                  為確保準確率，系統已自動暫停產出「打黑K首選」與「波段首選」名單，請待盤後分點結算完成後再行參考。
                </div>
              </div>
            )}

            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="px-2.5 py-1 rounded-lg bg-sky-500/15 text-sky-300 border border-sky-500/30">
                    分點資料完整度：<strong>{v7Stats.chipCoveragePct}%</strong>
                  </span>
                  <span className="px-2.5 py-1 rounded-lg bg-rose-500/15 text-rose-300 border border-rose-500/30">
                    籌碼發散(空)：<strong>{v7Stats.dispList.length} 檔</strong>
                  </span>
                  <span className="px-2.5 py-1 rounded-lg bg-amber-500/15 text-amber-300 border border-amber-500/30">
                    當沖過熱(空)：<strong>{v7Stats.dtHotList.length} 檔</strong>
                  </span>
                  <span className="px-2.5 py-1 rounded-lg bg-purple-500/15 text-purple-300 border border-purple-500/30">
                    散戶追價(空)：<strong>{v7Stats.retailList.length === 0 ? '0 檔（無觸發）' : `${v7Stats.retailList.length} 檔`}</strong>
                  </span>
                </div>

                <button
                  onClick={() => setShowParams(!showParams)}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-sky-500/15 text-sky-300 border border-sky-500/30 hover:bg-sky-500/25"
                >
                  <SlidersHorizontal className="w-3.5 h-3.5" /> 參數門檻設定
                </button>
              </div>

              {showParams && (
                <div className="mt-4 pt-4 border-t border-slate-800 grid grid-cols-1 sm:grid-cols-4 gap-4 text-xs">
                  <div>
                    <label className="text-slate-400 block mb-1">籌碼發散門檻：{dispThresh}%</label>
                    <input type="range" min="10" max="50" value={dispThresh} onChange={(e) => setDispThresh(Number(e.target.value))} className="w-full accent-rose-500" />
                  </div>
                  <div>
                    <label className="text-slate-400 block mb-1">當沖過熱門檻：{dtThresh}%</label>
                    <input type="range" min="25" max="70" value={dtThresh} onChange={(e) => setDtThresh(Number(e.target.value))} className="w-full accent-amber-500" />
                  </div>
                  <div>
                    <label className="text-slate-400 block mb-1">融資使用率追價門檻：{marginThresh}%</label>
                    <input type="range" min="10" max="50" value={marginThresh} onChange={(e) => setMarginThresh(Number(e.target.value))} className="w-full accent-purple-500" />
                  </div>
                  <div>
                    <label className="text-slate-400 block mb-1">5日投信買超加分門檻：{fmtInt(itMinAmt)} 千</label>
                    <input type="range" min="5000" max="100000" step="5000" value={itMinAmt} onChange={(e) => setItMinAmt(Number(e.target.value))} className="w-full accent-sky-500" />
                  </div>
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="bg-slate-900/90 border border-rose-500/25 rounded-xl p-4">
                <div className="flex items-center justify-between mb-3">
                  <h2 className="text-sm font-bold text-rose-400 flex items-center gap-2">
                    <TrendingUp className="w-4 h-4" /> 波段首選 ＆ 籌碼轉佳名單（共 {v7Stats.pureGoodList.length} 檔）
                  </h2>
                  <span className="text-[11px] text-slate-400">投信加分置頂</span>
                </div>
                {v7Stats.pureGoodList.length === 0 ? (
                  <div className="py-10 text-center text-xs text-slate-400">
                    當日無符合「零惡化＋分點集中＋主力偏多＋資減價穩」條件之個股
                  </div>
                ) : (
                  <div className="overflow-x-auto max-h-[520px] overflow-y-auto">
                    <table className="w-full text-xs">
                      <thead className="sticky top-0 bg-slate-900">
                        <tr className="text-slate-400 border-b border-slate-800 whitespace-nowrap">
                          <th className="py-2 text-left">個股</th>
                          <th className="py-2 text-right">收盤/漲跌</th>
                          <th className="py-2 text-right">1日分散</th>
                          <th className="py-2 text-right">5日主力%</th>
                          <th className="py-2 text-left pl-2">實戰判讀</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {v7Stats.pureGoodList.map((s) => (
                          <tr key={s.c} className="hover:bg-slate-800/40">
                            <td className="py-2.5 whitespace-nowrap">
                              <div className="font-mono text-[11px] text-slate-400 leading-tight">{s.c}</div>
                              <div className="font-semibold text-slate-100 leading-tight mt-0.5">{s.n}</div>
                            </td>
                            <td className="py-2.5 text-right font-mono whitespace-nowrap">
                              <div className="text-slate-100 leading-tight">{fmtNum(s.p)}</div>
                              <div className={`text-[11px] leading-tight mt-0.5 ${pctColor(s.chg)}`}>{pctSign(s.chg)}</div>
                            </td>
                            <td className="py-2.5 text-right font-mono text-rose-300 whitespace-nowrap">{fmtNum(s.d1, 1)}%</td>
                            <td className={`py-2.5 text-right font-mono whitespace-nowrap ${pctColor(s.mf5)}`}>{pctSign(s.mf5)}</td>
                            <td className="py-2.5 pl-2 min-w-[125px]">
                              <div className="text-[11px] text-amber-300 whitespace-nowrap">{s.dynamicAdv.split('：')[0]}</div>
                              <div className="flex flex-wrap gap-1 mt-1">
                                {s.sit_buy === 1 && <span className="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 text-[10px] whitespace-nowrap">投信加分</span>}
                                {s.sms === 1 && <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 text-[10px] whitespace-nowrap">資減價穩</span>}
                                {s.sg === 1 && <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px] whitespace-nowrap">主力集中</span>}
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="bg-slate-900/90 border border-emerald-500/25 rounded-xl p-4">
                <div className="flex items-center justify-between mb-3">
                  <h2 className="text-sm font-bold text-emerald-400 flex items-center gap-2">
                    <TrendingDown className="w-4 h-4" /> 打黑K首選（已排除漲停防雷 TOP {v7Stats.pureBadList.length}）
                  </h2>
                  <span className="text-[11px] text-amber-300">隔日09:15預估量 ≤ 0.75x 才空</span>
                </div>
                {v7Stats.pureBadList.length === 0 ? (
                  <div className="py-10 text-center text-xs text-slate-400">
                    {v7Stats.isChipDataComplete
                      ? '當日全市場籌碼面正面（已過濾漲停防雷股），無符合高檔轉弱打黑K條件之標的'
                      : '⚠️ 盤後分點資料尚未完全更新，已自動暫停推薦'}
                  </div>
                ) : (
                  <div className="overflow-x-auto max-h-[520px] overflow-y-auto">
                    <table className="w-full text-xs">
                      <thead className="sticky top-0 bg-slate-900">
                        <tr className="text-slate-400 border-b border-slate-800 whitespace-nowrap">
                          <th className="py-2 text-left">個股</th>
                          <th className="py-2 text-right">收盤/漲跌</th>
                          <th className="py-2 text-center">惡化/量比</th>
                          <th className="py-2 text-right">分散</th>
                          <th className="py-2 text-left pl-2">操作建議與警訊</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {v7Stats.pureBadList.map((s) => (
                          <tr key={s.c} className="hover:bg-slate-800/40">
                            <td className="py-2.5 whitespace-nowrap">
                              <div className="font-mono text-[11px] text-slate-400 leading-tight">{s.c}</div>
                              <div className="font-semibold text-slate-100 leading-tight mt-0.5">{s.n}</div>
                            </td>
                            <td className="py-2.5 text-right font-mono whitespace-nowrap">
                              <div className="text-slate-100 leading-tight">{fmtNum(s.p)}</div>
                              <div className={`text-[11px] leading-tight mt-0.5 ${pctColor(s.chg)}`}>{pctSign(s.chg)}</div>
                            </td>
                            <td className="py-2.5 text-center whitespace-nowrap">
                              <span className={`px-1.5 py-0.5 rounded font-mono font-bold ${s.isSurgeVolWeak ? 'bg-rose-500/25 text-rose-300' : 'bg-emerald-500/20 text-emerald-300'}`}>
                                {s.bs}分
                              </span>
                              <div className="text-[10px] font-mono text-amber-300 mt-0.5">{fmtNum(s.volRatio, 2)}x</div>
                            </td>
                            <td className="py-2.5 text-right font-mono text-emerald-300 whitespace-nowrap">{fmtNum(s.d1, 1)}%</td>
                            <td className="py-2.5 pl-2 min-w-[140px]">
                              <div className="text-[11px] text-slate-200 whitespace-nowrap">{s.dynamicAdv.split('：')[0]}</div>
                              <div className="flex flex-wrap gap-1 mt-1">
                                {s.isSurgeVolWeak && <span className="px-1.5 py-0.5 rounded bg-rose-500/25 text-rose-300 text-[10px] font-semibold whitespace-nowrap">爆量≥1.5x</span>}
                                {s.sd === 1 && <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 text-[10px] whitespace-nowrap">發散</span>}
                                {s.sdt === 1 && <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px] whitespace-nowrap">當沖熱</span>}
                                {s.sm === 1 && <span className="px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300 text-[10px] whitespace-nowrap">融資增</span>}
                                {s.smf === 1 && <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] whitespace-nowrap">主力倒</span>}
                                {s.sit === 1 && <span className="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 text-[10px] whitespace-nowrap">投信賣</span>}
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <h3 className="text-sm font-bold text-rose-300 mb-2">🚨 籌碼發散明細（買家數 &gt; 賣家數）</h3>
                {v7Stats.dispList.length === 0 ? (
                  <p className="text-xs text-slate-400 py-6 text-center">當日無觸發籌碼發散之個股</p>
                ) : (
                  <div className="max-h-72 overflow-y-auto">
                    <table className="w-full text-xs">
                      <thead className="sticky top-0 bg-slate-900 text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="py-1.5 text-left">個股</th>
                          <th className="py-1.5 text-right">家數差</th>
                          <th className="py-1.5 text-right">1日分散</th>
                          <th className="py-1.5 text-right">較5日增</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/50">
                        {v7Stats.dispList.slice(0, 20).map((s) => (
                          <tr key={s.c}>
                            <td className="py-1.5 text-slate-200">{s.c} {s.n}</td>
                            <td className="py-1.5 text-right font-mono text-rose-300">+{s.bd}</td>
                            <td className="py-1.5 text-right font-mono">{fmtNum(s.d1, 1)}%</td>
                            <td className="py-1.5 text-right font-mono text-amber-300">+{fmtNum(s.dd, 1)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <h3 className="text-sm font-bold text-amber-300 mb-2">🔥 當沖過熱明細（當沖比 &gt; {dtThresh}%）</h3>
                {v7Stats.dtHotList.length === 0 ? (
                  <p className="text-xs text-slate-400 py-6 text-center">當日無觸發當沖過熱之個股</p>
                ) : (
                  <div className="max-h-72 overflow-y-auto">
                    <table className="w-full text-xs">
                      <thead className="sticky top-0 bg-slate-900 text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="py-1.5 text-left">個股</th>
                          <th className="py-1.5 text-right">漲幅</th>
                          <th className="py-1.5 text-right">今日當沖</th>
                          <th className="py-1.5 text-right">5日均沖</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/50">
                        {v7Stats.dtHotList.slice(0, 20).map((s) => (
                          <tr key={s.c}>
                            <td className="py-1.5 text-slate-200">{s.c} {s.n}</td>
                            <td className={`py-1.5 text-right font-mono ${pctColor(s.chg)}`}>{pctSign(s.chg)}</td>
                            <td className="py-1.5 text-right font-mono text-amber-300 font-semibold">{fmtNum(s.dt1, 1)}%</td>
                            <td className="py-1.5 text-right font-mono text-slate-400">{fmtNum(s.dt5, 1)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <h3 className="text-sm font-bold text-purple-300 mb-2">💳 散戶追價明細（融資使用率激增）</h3>
                {v7Stats.retailList.length === 0 ? (
                  <div className="py-8 text-center">
                    <span className="inline-block px-3 py-1 rounded-full bg-slate-800 text-slate-300 text-xs mb-2">
                      當日無觸發（0 檔）
                    </span>
                    <p className="text-xs text-slate-500">無個股同時符合融資使用率 &gt; {marginThresh}% 且較 5 日激增</p>
                  </div>
                ) : (
                  <div className="max-h-72 overflow-y-auto">
                    <table className="w-full text-xs">
                      <thead className="sticky top-0 bg-slate-900 text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="py-1.5 text-left">個股</th>
                          <th className="py-1.5 text-right">使用率</th>
                          <th className="py-1.5 text-right">5日均</th>
                          <th className="py-1.5 text-right">資增減</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/50">
                        {v7Stats.retailList.map((s) => (
                          <tr key={s.c}>
                            <td className="py-1.5 text-slate-200">{s.c} {s.n}</td>
                            <td className="py-1.5 text-right font-mono text-purple-300">{fmtNum(s.m1, 1)}%</td>
                            <td className="py-1.5 text-right font-mono text-slate-400">{fmtNum(s.m5, 1)}%</td>
                            <td className="py-1.5 text-right font-mono">{fmtInt(s.mc)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        {/* TAB 3: 法人買賣超 */}
        {activeTab === 'inst' && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <h3 className="text-sm font-bold text-rose-400 mb-3">🌐 外資上市櫃買超金額 TOP 10（億元）</h3>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-400 border-b border-slate-800">
                      <th className="py-1.5 text-left">#</th>
                      <th className="py-1.5 text-left">上市買超</th>
                      <th className="py-1.5 text-right">金額(億)</th>
                      <th className="py-1.5 text-left pl-3">上櫃買超</th>
                      <th className="py-1.5 text-right">金額(億)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    {(data.inst_top?.foreign_buy || []).map((r, i) => (
                      <tr key={i}>
                        <td className="py-1.5 font-mono text-slate-500">{i + 1}</td>
                        <td className="py-1.5 font-medium text-slate-200">{r.twse_n}</td>
                        <td className="py-1.5 text-right font-mono text-rose-400">{amtSign(r.twse_v)}</td>
                        <td className="py-1.5 font-medium text-slate-200 pl-3">{r.tpex_n}</td>
                        <td className="py-1.5 text-right font-mono text-rose-400">{amtSign(r.tpex_v)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <h3 className="text-sm font-bold text-amber-400 mb-3">🏦 投信上市櫃買超金額 TOP 10（億元）</h3>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-400 border-b border-slate-800">
                      <th className="py-1.5 text-left">#</th>
                      <th className="py-1.5 text-left">上市買超</th>
                      <th className="py-1.5 text-right">金額(億)</th>
                      <th className="py-1.5 text-left pl-3">上櫃買超</th>
                      <th className="py-1.5 text-right">金額(億)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    {(data.inst_top?.trust_buy || []).map((r, i) => (
                      <tr key={i}>
                        <td className="py-1.5 font-mono text-slate-500">{i + 1}</td>
                        <td className="py-1.5 font-medium text-slate-200">{r.twse_n}</td>
                        <td className="py-1.5 text-right font-mono text-amber-400">{amtSign(r.twse_v)}</td>
                        <td className="py-1.5 font-medium text-slate-200 pl-3">{r.tpex_n}</td>
                        <td className="py-1.5 text-right font-mono text-amber-400">{amtSign(r.tpex_v)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <h3 className="text-sm font-bold text-emerald-400 mb-3">🌐 外資上市櫃賣超金額 TOP 10（億元）</h3>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-400 border-b border-slate-800">
                      <th className="py-1.5 text-left">#</th>
                      <th className="py-1.5 text-left">上市賣超</th>
                      <th className="py-1.5 text-right">金額(億)</th>
                      <th className="py-1.5 text-left pl-3">上櫃賣超</th>
                      <th className="py-1.5 text-right">金額(億)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    {(data.inst_top?.foreign_sell || []).map((r, i) => (
                      <tr key={i}>
                        <td className="py-1.5 font-mono text-slate-500">{i + 1}</td>
                        <td className="py-1.5 font-medium text-slate-200">{r.twse_n}</td>
                        <td className="py-1.5 text-right font-mono text-emerald-400">{amtSign(r.twse_v)}</td>
                        <td className="py-1.5 font-medium text-slate-200 pl-3">{r.tpex_n}</td>
                        <td className="py-1.5 text-right font-mono text-emerald-400">{amtSign(r.tpex_v)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <h3 className="text-sm font-bold text-emerald-400 mb-3">🏦 投信上市櫃賣超金額 TOP 10（億元）</h3>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-400 border-b border-slate-800">
                      <th className="py-1.5 text-left">#</th>
                      <th className="py-1.5 text-left">上市賣超</th>
                      <th className="py-1.5 text-right">金額(億)</th>
                      <th className="py-1.5 text-left pl-3">上櫃賣超</th>
                      <th className="py-1.5 text-right">金額(億)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    {(data.inst_top?.trust_sell || []).map((r, i) => (
                      <tr key={i}>
                        <td className="py-1.5 font-mono text-slate-500">{i + 1}</td>
                        <td className="py-1.5 font-medium text-slate-200">{r.twse_n}</td>
                        <td className="py-1.5 text-right font-mono text-emerald-400">{amtSign(r.twse_v)}</td>
                        <td className="py-1.5 font-medium text-slate-200 pl-3">{r.tpex_n}</td>
                        <td className="py-1.5 text-right font-mono text-emerald-400">{amtSign(r.tpex_v)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-sm font-bold text-amber-300">📈 策略：投信連買認養清單</h3>
                  <span className="text-[11px] text-slate-400">依連買日 → 持股% → 漲幅排序</span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="text-slate-400 border-b border-slate-800 whitespace-nowrap">
                        <th className="py-2 text-left">個股</th>
                        <th className="py-2 text-right">收盤/漲跌</th>
                        <th className="py-2 text-center">連買日</th>
                        <th className="py-2 text-right">買超張</th>
                        <th className="py-2 text-right">持股%</th>
                        <th className="py-2 text-right">投本比%</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/50">
                      {sortedItStreak.map((s) => (
                        <tr key={s.c} className="hover:bg-slate-800/40">
                          <td className="py-2 whitespace-nowrap">
                            <div className="font-mono text-[11px] text-slate-400">{s.c}</div>
                            <div className="font-semibold text-slate-100">{s.n}</div>
                          </td>
                          <td className="py-2 text-right font-mono whitespace-nowrap">
                            <div className="text-slate-100">{fmtNum(s.p)}</div>
                            <div className={`text-[11px] ${pctColor(s.chg)}`}>{pctSign(s.chg)}</div>
                          </td>
                          <td className="py-2 text-center whitespace-nowrap">
                            <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 font-mono font-bold">{s.days}日</span>
                          </td>
                          <td className="py-2 text-right font-mono text-rose-400 whitespace-nowrap">+{fmtNum(s.lots, 1)}</td>
                          <td className="py-2 text-right font-mono text-slate-200 whitespace-nowrap">{fmtNum(s.hold, 2)}%</td>
                          <td className="py-2 text-right font-mono text-sky-300 whitespace-nowrap">{fmtNum(s.cap_r, 2)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                <h3 className="text-sm font-bold text-rose-300 mb-3">🎯 策略：投信剛買（近60日無買賣超・首度進場）</h3>
                {(data.it_fresh || []).length === 0 ? (
                  <p className="py-8 text-center text-xs text-slate-400">當日無「過去60個交易日投信無買賣超且今日首度買超」之個股</p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="text-slate-400 border-b border-slate-800 whitespace-nowrap">
                          <th className="py-2 text-left">個股</th>
                          <th className="py-2 text-right">收盤/漲跌</th>
                          <th className="py-2 text-center">連買日</th>
                          <th className="py-2 text-right">買超張</th>
                          <th className="py-2 text-right">占成交%</th>
                          <th className="py-2 text-right">5日量比</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/50">
                        {(data.it_fresh || []).map((s) => (
                          <tr key={s.c} className="hover:bg-slate-800/40">
                            <td className="py-2 whitespace-nowrap">
                              <div className="font-mono text-[11px] text-slate-400">{s.c}</div>
                              <div className="font-semibold text-slate-100">{s.n}</div>
                            </td>
                            <td className="py-2 text-right font-mono whitespace-nowrap">
                              <div className="text-slate-100">{fmtNum(s.p)}</div>
                              <div className={`text-[11px] ${pctColor(s.chg)}`}>{pctSign(s.chg)}</div>
                            </td>
                            <td className="py-2 text-center whitespace-nowrap">
                              <span className="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 font-mono">{s.days}日</span>
                            </td>
                            <td className="py-2 text-right font-mono text-rose-400 whitespace-nowrap">+{fmtNum(s.lots, 1)}</td>
                            <td className="py-2 text-right font-mono text-sky-300 whitespace-nowrap">{fmtNum(s.cap_r, 2)}%</td>
                            <td className="py-2 text-right font-mono whitespace-nowrap">{fmtNum(s.vr5, 2)}x</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: 當月漲跌幅排行 */}
        {activeTab === 'month' && (
          <div className="space-y-4">
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-bold text-white">全市場當月個股漲跌幅強弱勢排行</h2>
                <p className="text-xs text-slate-400">掃描全市場上市櫃個股（含創新板），強勢與弱勢雙榜皆統一過濾日成交值 &gt; 5,000 萬</p>
              </div>
              <span className="px-3 py-1.5 rounded-lg text-xs font-medium bg-sky-500/15 text-sky-300 border border-sky-500/30">
                ✓ 雙榜統一門檻：日成交值 &gt; 5,000 萬
              </span>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="bg-slate-900/90 border border-rose-500/25 rounded-xl p-4">
                <h3 className="text-sm font-bold text-rose-400 mb-3">🚀 本月漲幅最強勢 TOP 25（成交值 &gt; 5,000 萬）</h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="text-slate-400 border-b border-slate-800">
                        <th className="py-2 text-left">排名/個股</th>
                        <th className="py-2 text-right">收盤價</th>
                        <th className="py-2 text-right">本月漲幅</th>
                        <th className="py-2 text-right">上月漲幅</th>
                        <th className="py-2 text-right">前二月</th>
                        <th className="py-2 text-right">成交值(億)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {monthStrongList.map((s, i) => (
                        <tr key={s.c} className="hover:bg-slate-800/40">
                          <td className="py-2 font-medium text-slate-200">
                            <span className="text-slate-500 font-mono mr-1.5">#{i + 1}</span>{s.c} {s.n}
                          </td>
                          <td className="py-2 text-right font-mono">{fmtNum(s.p)}</td>
                          <td className={`py-2 text-right font-mono font-bold ${pctColor(s.m_curr)}`}>{pctSign(s.m_curr)}</td>
                          <td className={`py-2 text-right font-mono ${pctColor(s.m_prev1)}`}>{pctSign(s.m_prev1)}</td>
                          <td className={`py-2 text-right font-mono ${pctColor(s.m_prev2)}`}>{pctSign(s.m_prev2)}</td>
                          <td className="py-2 text-right font-mono text-slate-300">{fmtNum(s.amt_yi, 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="bg-slate-900/90 border border-emerald-500/25 rounded-xl p-4">
                <h3 className="text-sm font-bold text-emerald-400 mb-3">📉 本月回檔最深 TOP 25（成交值 &gt; 5,000 萬）</h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="text-slate-400 border-b border-slate-800">
                        <th className="py-2 text-left">排名/個股</th>
                        <th className="py-2 text-right">收盤價</th>
                        <th className="py-2 text-right">本月跌幅</th>
                        <th className="py-2 text-right">上月漲幅</th>
                        <th className="py-2 text-right">前二月</th>
                        <th className="py-2 text-right">成交值(億)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {monthWeakList.map((s, i) => (
                        <tr key={s.c} className="hover:bg-slate-800/40">
                          <td className="py-2 font-medium text-slate-200">
                            <span className="text-slate-500 font-mono mr-1.5">#{i + 1}</span>{s.c} {s.n}
                          </td>
                          <td className="py-2 text-right font-mono">{fmtNum(s.p)}</td>
                          <td className={`py-2 text-right font-mono font-bold ${pctColor(s.m_curr)}`}>{pctSign(s.m_curr)}</td>
                          <td className={`py-2 text-right font-mono ${pctColor(s.m_prev1)}`}>{pctSign(s.m_prev1)}</td>
                          <td className={`py-2 text-right font-mono ${pctColor(s.m_prev2)}`}>{pctSign(s.m_prev2)}</td>
                          <td className="py-2 text-right font-mono text-slate-300">{fmtNum(s.amt_yi, 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 5: 技術突破 */}
        {activeTab === 'sector' && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="bg-slate-900/90 border border-rose-500/25 rounded-xl p-4">
                <h3 className="text-sm font-bold text-rose-400 mb-2">🏆 帶量突破多均線（量增 &gt; 50%）</h3>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-400 border-b border-slate-800">
                      <th className="py-1.5 text-left">個股</th>
                      <th className="py-1.5 text-right">收盤價</th>
                      <th className="py-1.5 text-right">量增%</th>
                      <th className="py-1.5 text-right">成交值(萬)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    {[...(data.sd_breakout || [])]
                      .filter((s) => Number(s.vol_chg) > 50)
                      .sort((a, b) => Number(b.vol_chg) - Number(a.vol_chg))
                      .map((s) => (
                        <tr key={s.c}>
                          <td className="py-1.5 font-medium text-slate-200">{s.c} {s.n}</td>
                          <td className="py-1.5 text-right font-mono">{fmtNum(s.p)}</td>
                          <td className="py-1.5 text-right font-mono text-rose-400 font-semibold">+{fmtNum(s.vol_chg, 0)}%</td>
                          <td className="py-1.5 text-right font-mono text-slate-300">{fmtInt(s.amt_k / 10)}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-slate-900/90 border border-amber-500/25 rounded-xl p-4">
                <h3 className="text-sm font-bold text-amber-400 mb-2">🔥 量增紅K（爆量長紅表態）</h3>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-400 border-b border-slate-800">
                      <th className="py-1.5 text-left">個股</th>
                      <th className="py-1.5 text-right">收盤價</th>
                      <th className="py-1.5 text-right">量增%</th>
                      <th className="py-1.5 text-right">成交張</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    {[...(data.sd_vol_red || [])]
                      .sort((a, b) => Number(b.vol_chg) - Number(a.vol_chg))
                      .map((s) => (
                        <tr key={s.c}>
                          <td className="py-1.5 font-medium text-slate-200">{s.c} {s.n}</td>
                          <td className="py-1.5 text-right font-mono">{fmtNum(s.p)}</td>
                          <td className="py-1.5 text-right font-mono text-amber-400 font-semibold">+{fmtNum(s.vol_chg, 0)}%</td>
                          <td className="py-1.5 text-right font-mono text-slate-300">{fmtInt(s.v)}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-slate-900/90 border border-purple-500/25 rounded-xl p-4">
                <h3 className="text-sm font-bold text-purple-400 mb-2">⚡ 高券資比軋空潛力（&gt; 30%）</h3>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-400 border-b border-slate-800">
                      <th className="py-1.5 text-left">個股</th>
                      <th className="py-1.5 text-right">券資比</th>
                      <th className="py-1.5 text-right">當沖比</th>
                      <th className="py-1.5 text-right">漲幅%</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    {(data.sd_short || []).filter((s) => /^\d+$/.test(String(s.c || '').trim())).map((s) => (
                      <tr key={s.c}>
                        <td className="py-1.5 font-medium text-slate-200">{s.c} {s.n}</td>
                        <td className="py-1.5 text-right font-mono text-purple-300 font-bold">{fmtNum(s.ratio, 1)}%</td>
                        <td className="py-1.5 text-right font-mono text-slate-400">{fmtNum(s.dt * 100, 1)}%</td>
                        <td className={`py-1.5 text-right font-mono ${pctColor(s.chg)}`}>{pctSign(s.chg)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
              <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                <div>
                  <h3 className="text-base font-bold text-white">📊 107 個自訂細產業類股強弱輪動</h3>
                  <p className="text-xs text-slate-400">涵蓋傳產、電子上游、電子下游所有核心次產業族群</p>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs">
                  {['ALL', '電子上游', '電子下游', '傳產'].map((g) => (
                    <button
                      key={g}
                      onClick={() => setSectorGroup(g)}
                      className={`px-3 py-1.5 rounded-lg border ${
                        sectorGroup === g ? 'bg-rose-500/20 text-rose-300 border-rose-500/40' : 'bg-slate-800 text-slate-300 border-slate-700'
                      }`}
                    >
                      {g === 'ALL' ? '全部 (107)' : g}
                    </button>
                  ))}
                  <select
                    value={sectorSort}
                    onChange={(e) => setSectorSort(e.target.value)}
                    className="bg-slate-800 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200"
                  >
                    <option value="d">依日報酬排序</option>
                    <option value="w">依週報酬排序</option>
                    <option value="m">依月報酬排序</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-2.5 max-h-[540px] overflow-y-auto pr-1">
                {sortedSectors.map((sec, idx) => (
                  <div
                    key={idx}
                    className={`p-3 rounded-lg border ${
                      sec.d > 0
                        ? 'bg-rose-950/20 border-rose-500/25'
                        : sec.d < 0
                        ? 'bg-emerald-950/20 border-emerald-500/25'
                        : 'bg-slate-800/40 border-slate-800'
                    }`}
                  >
                    <div className="flex justify-between items-start gap-1">
                      <div>
                        <span className="text-[10px] text-slate-400 block">{sec.g}</span>
                        <span className="text-sm font-bold text-slate-100">{sec.n}</span>
                      </div>
                      <span className={`text-sm font-bold font-mono ${pctColor(sec.d)}`}>
                        {pctSign(sec.d)}
                      </span>
                    </div>
                    <div className="mt-2 pt-1.5 border-t border-slate-800/70 flex justify-between text-[11px] text-slate-400 font-mono">
                      <span>週 <strong className={pctColor(sec.w)}>{pctSign(sec.w)}</strong></span>
                      <span>月 <strong className={pctColor(sec.m)}>{sec.m !== null ? pctSign(sec.m) : '-'}</strong></span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 6: 單月營收（最下方內嵌 AES-256 私人加密之「月營收雙王牌 ＆ 純同業搶單/掉單雷達」） */}
        {activeTab === 'rev' && (
          <div className="space-y-5">
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-bold text-white flex items-center gap-2">
                  💰 單月營收基本面追蹤（{revData.target_ym || '最新申報期'}）
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  每月 10 號（含）以前每日更新當日新開出營收亮點；下方彙整公開總排行與私人加密雙王牌／同業掉單雷達
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    const el = document.getElementById('private-rev-radar');
                    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
                  }}
                  className={`flex items-center gap-1.5 px-3 py-1 rounded-lg font-semibold border transition ${
                    isVaultUnlocked
                      ? 'bg-rose-500/20 text-rose-200 border-rose-500/40 hover:bg-rose-500/30'
                      : 'bg-purple-500/15 text-purple-300 border-purple-500/35 hover:bg-purple-500/25'
                  }`}
                >
                  {isVaultUnlocked ? <Unlock className="w-3.5 h-3.5" /> : <Lock className="w-3.5 h-3.5" />}
                  {isVaultUnlocked ? '🏆 跳至下方私房雙王牌雷達' : '🔒 下方含私房雙王牌雷達（點擊解鎖）'}
                </button>
                {revData.latest_ann_date && (
                  <span className="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300 border border-slate-700 font-mono">
                    最新公告日：{revData.latest_ann_date}
                  </span>
                )}
                <span className="px-3 py-1 rounded-lg font-medium bg-sky-500/15 text-sky-300 border border-sky-500/30">
                  已公告 {fmtInt(revData.total_reported || 0)} 檔
                </span>
              </div>
            </div>

            {!hasDailyNewRev ? (
              <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 flex items-center justify-between">
                <div className="flex items-center gap-2.5 text-sm text-slate-400">
                  <span className="px-2.5 py-0.5 rounded bg-slate-800 text-slate-300 text-xs font-semibold">
                    當日新開出營收
                  </span>
                  <span>無新增營收（每月 10 號營收公告截止日後自動切換，下方為本月已開出總排行）</span>
                </div>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-amber-300 flex items-center gap-2">
                    ✨ 最新公告日（{revData.latest_ann_date}）當日新開出營收聚焦
                  </h3>
                  <span className="text-[11px] text-slate-400">每月 1～10 號自動追蹤當日新公布名單</span>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                  <div className="bg-slate-900/90 border border-rose-500/30 rounded-xl p-4">
                    <h4 className="text-xs font-bold text-rose-400 mb-2.5">🏆 當日新開出：單月營收創歷史新高</h4>
                    {(revData.daily_new_ath || []).length === 0 ? (
                      <p className="text-xs text-slate-500 py-6 text-center">當日新開出名單中無創歷史新高個股</p>
                    ) : (
                      <div className="max-h-64 overflow-y-auto">
                        <table className="w-full text-xs">
                          <thead className="sticky top-0 bg-slate-900 text-slate-400 border-b border-slate-800">
                            <tr>
                              <th className="py-1.5 text-left">個股</th>
                              <th className="py-1.5 text-right">營收(億)</th>
                              <th className="py-1.5 text-right">月增%</th>
                              <th className="py-1.5 text-right">年增%</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/50">
                            {(revData.daily_new_ath || []).map((s) => (
                              <tr key={s.c} className="hover:bg-slate-800/40">
                                <td className="py-1.5 font-medium text-slate-200">{s.c} {s.n}</td>
                                <td className="py-1.5 text-right font-mono text-slate-200">{fmtNum(s.rev_yi, 2)}</td>
                                <td className={`py-1.5 text-right font-mono ${pctColor(s.mom)}`}>{pctSign(s.mom)}</td>
                                <td className={`py-1.5 text-right font-mono font-bold ${pctColor(s.yoy)}`}>{pctSign(s.yoy)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>

                  <div className="bg-slate-900/90 border border-amber-500/30 rounded-xl p-4">
                    <h4 className="text-xs font-bold text-amber-400 mb-2.5">🚀 當日新開出：月增率（MoM）TOP 10</h4>
                    {(revData.daily_new_mom || []).length === 0 ? (
                      <p className="text-xs text-slate-500 py-6 text-center">當日無新增正成長營收</p>
                    ) : (
                      <div className="max-h-64 overflow-y-auto">
                        <table className="w-full text-xs">
                          <thead className="sticky top-0 bg-slate-900 text-slate-400 border-b border-slate-800">
                            <tr>
                              <th className="py-1.5 text-left">個股</th>
                              <th className="py-1.5 text-right">營收(億)</th>
                              <th className="py-1.5 text-right">月增%</th>
                              <th className="py-1.5 text-right">漲幅%</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/50">
                            {(revData.daily_new_mom || []).map((s) => (
                              <tr key={s.c} className="hover:bg-slate-800/40">
                                <td className="py-1.5 font-medium text-slate-200">
                                  {s.c} {s.n}
                                  {s.ath && <span className="ml-1 px-1 py-0.2 rounded bg-rose-500/20 text-rose-300 text-[10px]">新高</span>}
                                </td>
                                <td className="py-1.5 text-right font-mono text-slate-200">{fmtNum(s.rev_yi, 2)}</td>
                                <td className="py-1.5 text-right font-mono font-bold text-amber-300">{pctSign(s.mom)}</td>
                                <td className={`py-1.5 text-right font-mono ${pctColor(s.chg)}`}>{pctSign(s.chg)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>

                  <div className="bg-slate-900/90 border border-sky-500/30 rounded-xl p-4">
                    <h4 className="text-xs font-bold text-sky-400 mb-2.5">🔥 當日新開出：年增率（YoY）TOP 10</h4>
                    {(revData.daily_new_yoy || []).length === 0 ? (
                      <p className="text-xs text-slate-500 py-6 text-center">當日無新增正成長營收</p>
                    ) : (
                      <div className="max-h-64 overflow-y-auto">
                        <table className="w-full text-xs">
                          <thead className="sticky top-0 bg-slate-900 text-slate-400 border-b border-slate-800">
                            <tr>
                              <th className="py-1.5 text-left">個股</th>
                              <th className="py-1.5 text-right">營收(億)</th>
                              <th className="py-1.5 text-right">年增%</th>
                              <th className="py-1.5 text-right">漲幅%</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/50">
                            {(revData.daily_new_yoy || []).map((s) => (
                              <tr key={s.c} className="hover:bg-slate-800/40">
                                <td className="py-1.5 font-medium text-slate-200">
                                  {s.c} {s.n}
                                  {s.ath && <span className="ml-1 px-1 py-0.2 rounded bg-rose-500/20 text-rose-300 text-[10px]">新高</span>}
                                </td>
                                <td className="py-1.5 text-right font-mono text-slate-200">{fmtNum(s.rev_yi, 2)}</td>
                                <td className="py-1.5 text-right font-mono font-bold text-rose-400">{pctSign(s.yoy)}</td>
                                <td className={`py-1.5 text-right font-mono ${pctColor(s.chg)}`}>{pctSign(s.chg)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="bg-slate-900/90 border border-amber-500/25 rounded-xl p-4">
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-sm font-bold text-amber-400">📈 當月已開出：營收月增率（MoM%）最多 TOP 25</h3>
                  <span className="text-[11px] text-slate-400">{revData.target_ym}</span>
                </div>
                {(revData.top_mom || []).length === 0 ? (
                  <p className="py-10 text-center text-xs text-slate-400">尚未載入營收資料，請執行盤後爬蟲更新</p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="text-slate-400 border-b border-slate-800 whitespace-nowrap">
                          <th className="py-2 text-left">排名/個股</th>
                          <th className="py-2 text-right">單月營收(億)</th>
                          <th className="py-2 text-right">月增率%</th>
                          <th className="py-2 text-right">年增率%</th>
                          <th className="py-2 text-right">收盤/漲跌</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {(revData.top_mom || []).map((s, i) => (
                          <tr key={s.c} className="hover:bg-slate-800/40">
                            <td className="py-2 font-medium text-slate-200 whitespace-nowrap">
                              <span className="text-slate-500 font-mono mr-1.5">#{i + 1}</span>
                              {s.c} {s.n}
                              {s.ath && (
                                <span className="ml-1.5 px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 text-[10px] font-semibold">
                                  歷史新高
                                </span>
                              )}
                            </td>
                            <td className="py-2 text-right font-mono text-slate-200">{fmtNum(s.rev_yi, 2)}</td>
                            <td className="py-2 text-right font-mono font-bold text-amber-300">{pctSign(s.mom)}</td>
                            <td className={`py-2 text-right font-mono ${pctColor(s.yoy)}`}>{pctSign(s.yoy)}</td>
                            <td className="py-2 text-right font-mono whitespace-nowrap">
                              <span className="text-slate-200 mr-1.5">{fmtNum(s.p)}</span>
                              <span className={pctColor(s.chg)}>{pctSign(s.chg)}</span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="bg-slate-900/90 border border-rose-500/25 rounded-xl p-4">
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-sm font-bold text-rose-400">🚀 當月已開出：營收年增率（YoY%）最多 TOP 25</h3>
                  <span className="text-[11px] text-slate-400">{revData.target_ym}</span>
                </div>
                {(revData.top_yoy || []).length === 0 ? (
                  <p className="py-10 text-center text-xs text-slate-400">尚未載入營收資料，請執行盤後爬蟲更新</p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="text-slate-400 border-b border-slate-800 whitespace-nowrap">
                          <th className="py-2 text-left">排名/個股</th>
                          <th className="py-2 text-right">單月營收(億)</th>
                          <th className="py-2 text-right">年增率%</th>
                          <th className="py-2 text-right">月增率%</th>
                          <th className="py-2 text-right">收盤/漲跌</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {(revData.top_yoy || []).map((s, i) => (
                          <tr key={s.c} className="hover:bg-slate-800/40">
                            <td className="py-2 font-medium text-slate-200 whitespace-nowrap">
                              <span className="text-slate-500 font-mono mr-1.5">#{i + 1}</span>
                              {s.c} {s.n}
                              {s.ath && (
                                <span className="ml-1.5 px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 text-[10px] font-semibold">
                                  歷史新高
                                </span>
                              )}
                            </td>
                            <td className="py-2 text-right font-mono text-slate-200">{fmtNum(s.rev_yi, 2)}</td>
                            <td className="py-2 text-right font-mono font-bold text-rose-400">{pctSign(s.yoy)}</td>
                            <td className={`py-2 text-right font-mono ${pctColor(s.mom)}`}>{pctSign(s.mom)}</td>
                            <td className="py-2 text-right font-mono whitespace-nowrap">
                              <span className="text-slate-200 mr-1.5">{fmtNum(s.p)}</span>
                              <span className={pctColor(s.chg)}>{pctSign(s.chg)}</span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>

            {/* 單月營收最下方：私人金庫加密鎖定之「月營收創高雙王牌 ＆ 107純細產業搶單/掉單雷達」 */}
            <div id="private-rev-radar" className="pt-2">
              {!isVaultUnlocked ? (
                <div className="bg-slate-900/95 border border-purple-500/35 rounded-2xl p-5 shadow-xl shadow-purple-950/20">
                  <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                    <div className="flex items-start gap-3.5">
                      <div className="w-10 h-10 rounded-xl bg-purple-500/15 border border-purple-500/40 flex items-center justify-center shrink-0 mt-0.5">
                        <Lock className="w-5 h-5 text-purple-400" />
                      </div>
                      <div>
                        <h3 className="text-sm sm:text-base font-bold text-white flex items-center gap-2">
                          研究員私房雷達：月營收創高雙王牌 (PR / R2b) ＆ 純同業搶單/掉單配對 (LS2)
                          <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/30">
                            AES-256 加密鎖定
                          </span>
                        </h3>
                        <p className="text-xs text-slate-400 mt-1 leading-relaxed">
                          完整雙王牌清單（附初始吊燈停損價、大小型股建議持有期、MOPS 官方營收備註）、穩健未過熱創高觀察池（R2a）
                        </p>
                      </div>
                    </div>

                    <form onSubmit={handleUnlockVault} className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 shrink-0">
                      <input
                        type="password"
                        value={vaultPassInput}
                        onChange={(e) => setVaultPassInput(e.target.value)}
                        placeholder="輸入私人金庫密碼解鎖..."
                        className="w-full sm:w-56 bg-slate-950 border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-purple-400"
                      />
                      <button
                        type="submit"
                        disabled={vaultUnlocking}
                        className="px-4 py-2 rounded-xl bg-gradient-to-r from-purple-600 to-rose-600 hover:from-purple-500 hover:to-rose-500 text-white text-xs font-bold flex items-center justify-center gap-1.5 transition disabled:opacity-50 whitespace-nowrap"
                      >
                        <ShieldCheck className="w-4 h-4" />
                        {vaultUnlocking ? '解密中...' : '解鎖私房營收雷達'}
                      </button>
                    </form>
                  </div>
                  {vaultError && (
                    <div className="mt-3 text-xs text-rose-400 bg-rose-950/40 border border-rose-500/30 rounded-lg px-3 py-2">
                      ⚠️ {vaultError}
                    </div>
                  )}
                </div>
              ) : !unlockedRevRadar ? (
                <div className="bg-slate-900/90 border border-amber-500/30 rounded-xl p-5 text-center text-xs text-slate-400">
                  🔓 私人金庫已解鎖，但尚未偵測到月營收私房雷達資料檔（請至 GitHub Actions 執行一次 Monthly Revenue Radar 排程產生加密金庫）。
                </div>
              ) : (
                <div className="bg-slate-900/95 border border-rose-500/40 rounded-2xl p-4 sm:p-5 space-y-4 shadow-xl shadow-rose-950/20">
                  {/* 標題列與一鍵上鎖 */}
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-bold text-white flex flex-wrap items-center gap-2">
                        🏆 研究員私房雷達：月營收創高雙王牌 (PR / R2b) ＆ 純同業搶單/掉單配對 (LS2)
                        <span className="text-xs font-mono px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30">
                          {unlockedRevRadar.target_ym} 月營收
                        </span>
                      </h3>
                      <p className="text-xs text-slate-400 mt-0.5">
                        行情基準日：<strong className="text-slate-200">{unlockedRevRadar.latest_trade_date}</strong>
                        {' '}｜累計已揭露 <strong className="text-sky-300">{fmtInt(unlockedRevRadar.announced_count || 0)} 檔</strong>
                        （今日新開 <strong className="text-amber-300">{fmtInt(unlockedRevRadar.newly_announced_today_count || 0)} 檔</strong>）
                        {' '}｜更新：{unlockedRevRadar.updated_at}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={handleLockVault}
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-amber-300 border border-slate-700"
                    >
                      <Unlock className="w-3.5 h-3.5" /> 立即重新上鎖
                    </button>
                  </div>

                  {/* 第一行操作結論置頂盒 */}
                  <div className="bg-slate-950/90 border border-amber-500/30 rounded-xl p-3.5 space-y-1.5 text-xs">
                    <div className="text-slate-100 leading-relaxed">
                      <strong className="text-rose-300">👉 多方結論：</strong>
                      {revPrList.length + revR2bList.length === 0 ? (
                        <span className="text-slate-300">目前當期尚無滿足「雙創高 (PR)」或「強動能創高 (R2b)」買點，可先參考 R2a 穩健未過熱觀察池（{revR2aList.length} 檔）。</span>
                      ) : revMktTemp !== null && revMktTemp < 45 ? (
                        <span>
                          市場溫度 <strong className="text-amber-300">{revMktTemp}/100</strong> 偏弱警戒，僅建議輕倉精選 <strong className="text-rose-300">{revPrList.length + revR2bList.length} 檔</strong>雙王牌（首選{' '}
                          {[...revPrList, ...revR2bList].slice(0, 3).map((x) => `${x.code} ${x.name}(收${x.close}/損${x.long_sl_price})`).join('、')}），並搭配同業掉單股短空減震。
                        </span>
                      ) : (
                        <span>
                          共篩出 <strong className="text-rose-300">{revPrList.length + revR2bList.length} 檔</strong>雙王牌（首選{' '}
                          {[...revPrList, ...revR2bList].slice(0, 3).map((x) => `${x.code} ${x.name}(收${x.close}/損${x.long_sl_price})`).join('、')}），中小型建議抱 20 日、中大型可抱 20～60 日並嚴守吊燈停損。
                        </span>
                      )}
                    </div>
                    <div className="text-slate-100 leading-relaxed">
                      <strong className="text-emerald-300">👉 配對 / 汰弱結論：</strong>
                      {revPairList.length === 0 ? (
                        <span className="text-slate-300">目前無同細產業「一邊創高站月線、一邊年減破月線」之掉單警訊。</span>
                      ) : (
                        <span>
                          偵測到 <strong className="text-emerald-300">{revPairList.length} 組</strong>純同業強弱分化（重點警戒：
                          {revPairList.slice(0, 3).map((p) => `${p.losers?.[0]?.code} ${p.losers?.[0]?.name}(${(p.sector || '').replace(/^細:/, '').replace(/^官:/, '')} YoY ${pctSign(p.losers?.[0]?.yoy_pct)})`).join('、')}
                          ），{revMktTemp !== null && revMktTemp < 45 ? '盤弱可挑高量股期短空 5～20 日對沖，或優先砍除手中掉單持股。' : '多頭期免硬綁空單，請優先檢視手中持股避開掉單股（短空限 5 日內）。'}
                        </span>
                      )}
                    </div>
                  </div>

                  {/* 子視圖切換按鈕（不新增頂層分頁，完整收納三大清單） */}
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <button
                      type="button"
                      onClick={() => setRevRadarSubView('KINGS')}
                      className={`px-3.5 py-1.5 rounded-lg border font-bold transition ${
                        revRadarSubView === 'KINGS'
                          ? 'bg-rose-500/25 text-rose-200 border-rose-400/60'
                          : 'bg-slate-800/80 text-slate-300 border-slate-700 hover:bg-slate-800'
                      }`}
                    >
                      👑🔥 雙王牌完整買點（PR {revPrList.length} ＋ R2b {revR2bList.length} 檔）
                    </button>
                    <button
                      type="button"
                      onClick={() => setRevRadarSubView('PAIRS')}
                      className={`px-3.5 py-1.5 rounded-lg border font-bold transition ${
                        revRadarSubView === 'PAIRS'
                          ? 'bg-emerald-500/25 text-emerald-200 border-emerald-400/60'
                          : 'bg-slate-800/80 text-slate-300 border-slate-700 hover:bg-slate-800'
                      }`}
                    >
                      ⚔️ 純同業搶單 vs. 掉單破線（{revPairList.length} 組）
                    </button>
                    <button
                      type="button"
                      onClick={() => setRevRadarSubView('R2A')}
                      className={`px-3.5 py-1.5 rounded-lg border font-bold transition ${
                        revRadarSubView === 'R2A'
                          ? 'bg-sky-500/25 text-sky-200 border-sky-400/60'
                          : 'bg-slate-800/80 text-slate-300 border-slate-700 hover:bg-slate-800'
                      }`}
                    >
                      🌱 R2a 穩健未過熱創高觀察池（{revR2aList.length} 檔）
                    </button>
                  </div>

                  {/* 子視圖 1：PR 雙創高 + R2b 強動能完整清單（第 6~25 名一目了然） */}
                  {revRadarSubView === 'KINGS' && (
                    <div className="space-y-4">
                      <div className="bg-slate-950/70 border border-rose-500/30 rounded-xl p-3.5 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h4 className="text-xs sm:text-sm font-bold text-rose-300">
                            👑 王牌一｜PR 月營收創高 × 股價突破歷史新高（共 {revPrList.length} 檔）
                          </h4>
                          <span className="text-[11px] text-slate-400 font-mono">
                            全市場實證：20日均超額 +4.24% / 60日均超額 +7.57%
                          </span>
                        </div>
                        {renderRevRadarStockTable(revPrList, '當期目前無同時滿足「月營收創歷史新高 ＋ 股價近5日創歷史新高」且籌碼乾淨之標的', 'PR')}
                      </div>

                      <div className="bg-slate-950/70 border border-amber-500/30 rounded-xl p-3.5 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h4 className="text-xs sm:text-sm font-bold text-amber-300">
                            🔥 王牌二｜R2b 股價強勢先漲（月乖離 ≥ +12%）× 月營收創歷史新高（完整 {revR2bList.length} 檔）
                          </h4>
                          <span className="text-[11px] text-slate-400 font-mono">
                            全市場實證：20日均超額 +4.19% / 60日均超額 +9.39%（主升段業績驗證）
                          </span>
                        </div>
                        {renderRevRadarStockTable(revR2bList, '當期目前無滿足「月線乖離 ≥ +12% ＋ 月營收創歷史新高」之標的', 'R2B')}
                      </div>
                    </div>
                  )}

                  {/* 子視圖 2：107 純細產業搶單贏家 vs LS2 掉單破線警訊 */}
                  {revRadarSubView === 'PAIRS' && (
                    <div className="space-y-3">
                      {revPairList.length === 0 ? (
                        <p className="py-8 text-center text-xs text-slate-500">
                          當期目前無同細產業同時出現「營收創高站月線贏家」與「營收年減破月線掉單股」之配對。
                        </p>
                      ) : (
                        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                          {revPairList.map((p, idx) => (
                            <div key={idx} className="bg-slate-950/85 border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs">
                              <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-800">
                                <div className="flex items-center gap-2">
                                  <span className="px-2 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/30 font-bold">
                                    {p.sector}
                                  </span>
                                  {p.has_new_today && (
                                    <span className="px-1.5 py-0.5 rounded bg-rose-500/25 text-rose-200 text-[10px] font-bold">
                                      🆕今日新成形
                                    </span>
                                  )}
                                </div>
                                <span className="font-mono text-amber-300 font-bold">
                                  同業 YoY 剪刀差 {fmtNum(p.yoy_gap_pct, 1)}%
                                </span>
                              </div>

                              <div className="space-y-1.5">
                                <div className="text-[11px] font-bold text-rose-300">📈 同業搶單創高贏家（營收新高＋站上月線）：</div>
                                {(p.winners || []).map((w) => (
                                  <div key={w.code} className="flex flex-wrap items-center justify-between gap-2 bg-rose-950/20 border border-rose-500/20 rounded-lg px-2.5 py-1.5">
                                    <div>
                                      <span className="font-mono text-sky-300 mr-1">{w.code}</span>
                                      <span className="font-bold text-white">{w.name}</span>
                                      <span className="ml-2 font-mono text-rose-300 font-semibold">YoY {pctSign(w.yoy_pct)}</span>
                                    </div>
                                    <div className="font-mono text-[11px] text-slate-300">
                                      收 <strong>{fmtNum(w.close)}</strong>（乖離 {pctSign(w.bias_ma20_pct)}｜初損 {fmtNum(w.long_sl_price)}）
                                    </div>
                                  </div>
                                ))}
                              </div>

                              <div className="space-y-1.5">
                                <div className="text-[11px] font-bold text-emerald-300">📉 同業掉單破線警訊（營收年減 YoY &lt; 0% ＋ 跌破月線）：</div>
                                {(p.losers || []).map((ls) => (
                                  <div key={ls.code} className="flex flex-wrap items-center justify-between gap-2 bg-emerald-950/20 border border-emerald-500/25 rounded-lg px-2.5 py-1.5">
                                    <div className="flex flex-wrap items-center gap-1.5">
                                      <span className="font-mono text-sky-300">{ls.code}</span>
                                      <span className="font-bold text-white">{ls.name}</span>
                                      <span className="font-mono text-emerald-400 font-bold">YoY {pctSign(ls.yoy_pct)}</span>
                                      {ls.is_large_cap && (
                                        <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px]">
                                          高量可查股期
                                        </span>
                                      )}
                                    </div>
                                    <div className="font-mono text-[11px] text-slate-300">
                                      收 <strong>{fmtNum(ls.close)}</strong>（破月線 {pctSign(ls.bias_ma20_pct)}｜🛡️空損 <strong className="text-amber-300">{fmtNum(ls.short_sl_price)}</strong>）
                                    </div>
                                  </div>
                                ))}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {/* 子視圖 3：R2a 穩健未過熱創高觀察池（Telegram 隱藏挖寶池） */}
                  {revRadarSubView === 'R2A' && (
                    <div className="bg-slate-950/70 border border-sky-500/30 rounded-xl p-3.5 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h4 className="text-xs sm:text-sm font-bold text-sky-300">
                          🌱 R2a 穩健未過熱營收創高觀察池（月乖離 0%~+12% ＆ YoY ≥ +15% ＆ 分點乾淨｜共 {revR2aList.length} 檔）
                        </h4>
                        <span className="text-[11px] text-slate-400">
                          適合基本面研究員提前建立觀察清單，待帶量突破或長線抱滿 60 日（實證60日超額 +3.58%）
                        </span>
                      </div>
                      {renderRevRadarStockTable(revR2aList, '當期目前無滿足 R2a 穩健未過熱創高條件之標的', 'R2A')}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 7: 正式上線實盤策略戰情室（單一來源驅動） */}
        {activeTab === 'live' && (
          <div className="space-y-5">
            {!isVaultUnlocked ? (
              <div className="max-w-md mx-auto mt-10 bg-slate-900/95 border border-rose-500/35 rounded-2xl p-6 shadow-2xl shadow-rose-950/30">
                <div className="w-12 h-12 rounded-2xl bg-rose-500/15 border border-rose-500/40 flex items-center justify-center mx-auto mb-4">
                  <Lock className="w-6 h-6 text-rose-400" />
                </div>
                <h2 className="text-lg font-bold text-white text-center">正式上線策略與實盤訊號金庫</h2>
                <p className="text-xs text-slate-400 text-center mt-1.5 leading-relaxed">
                  包含 09:15 I2b / 09:30 I6 / 15:15 N1 夜盤多 / M1 波段 v2.0、CB/CBAS 與月營收雙王牌私房雷達，均經 <strong className="text-rose-300">AES-256-GCM</strong> 加密鎖定。
                </p>

                <form onSubmit={handleUnlockVault} className="mt-5 space-y-3">
                  <input
                    type="password"
                    value={vaultPassInput}
                    onChange={(e) => setVaultPassInput(e.target.value)}
                    placeholder="請輸入私人金庫解密密碼..."
                    className="w-full bg-slate-950 border border-slate-700 rounded-xl px-4 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-rose-400"
                    autoFocus
                  />
                  {vaultError && (
                    <div className="text-xs text-rose-400 bg-rose-950/40 border border-rose-500/30 rounded-lg px-3 py-2">
                      ⚠️ {vaultError}
                    </div>
                  )}
                  <button
                    type="submit"
                    disabled={vaultUnlocking}
                    className="w-full py-2.5 rounded-xl bg-gradient-to-r from-rose-600 to-amber-600 hover:from-rose-500 hover:to-amber-500 text-white text-sm font-bold flex items-center justify-center gap-2 transition disabled:opacity-50"
                  >
                    <ShieldCheck className="w-4 h-4" />
                    {vaultUnlocking ? '正在解密實盤策略帳本...' : '解鎖正式上線策略戰情室'}
                  </button>
                </form>
              </div>
            ) : (
              <>
                <div className="bg-slate-900/90 border border-rose-500/35 rounded-xl p-4 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h2 className="text-base font-bold text-white flex items-center gap-2">
                        <Radio className="w-5 h-5 text-rose-400" />
                        正式上線策略庫實盤追蹤戰情室（{dynamicLiveCatalog.length} 大精銳｜單一來源同步）
                      </h2>
                      <p className="text-xs text-slate-400 mt-0.5">
                        帳本更新：<strong className="text-slate-200">{unlockedLiveLedger?.updated_at || '等待首次同步'}</strong>
                        {' '}｜市場溫度：<strong className="text-amber-300">{regimeTemp !== null ? `${regimeTemp} / 100` : '讀取中'}</strong>
                        {regimeExp !== null && (
                          <>（目標總曝險 <strong className={pctColor(regimeExp)}>{regimeExp > 0 ? `+${regimeExp}%` : `${regimeExp}%`}</strong>）</>
                        )}
                      </p>
                    </div>
                    <button
                      onClick={handleLockVault}
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-amber-300 border border-slate-700"
                    >
                      <Unlock className="w-3.5 h-3.5" /> 立即重新上鎖
                    </button>
                  </div>
                  {(regimeCmd || regimeOi !== undefined) && (
                    <div className="flex flex-wrap items-center gap-3 pt-2 border-t border-slate-800/80 text-xs">
                      {regimeCmd && <span className="text-amber-200 font-medium">{regimeCmd}</span>}
                      {regimeOi !== undefined && (
                        <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
                          外資期貨淨OI：<strong className={pctColor(regimeOi)}>{regimeOi > 0 ? `+${fmtInt(regimeOi)}` : fmtInt(regimeOi)} 口</strong>
                        </span>
                      )}
                      {regimePc !== undefined && (
                        <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
                          TXO P/C：<strong className="text-sky-300">{fmtNum(regimePc, 1)}%</strong>
                        </span>
                      )}
                    </div>
                  )}
                </div>

                {/* M1 v2.0 (T+20 Sponsor 籌碼完全體) 即時 Top 5 看板 */}
                {t20Forward && (
                  <div className="bg-slate-900/90 border border-indigo-500/35 rounded-xl p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-bold text-indigo-300">
                          🤖 M1 v2.0（T+20 Sponsor 54因子雙引擎・5槽×10萬・吊燈防禦）即時 Top 5
                        </h3>
                        <p className="text-[11px] text-slate-400">
                          訊號日：{t20Forward.signal_date}｜全池預估均報 {(t20Forward.market_avg_exp_ret20 ?? 0) >= 0 ? '+' : ''}{fmtNum(t20Forward.market_avg_exp_ret20, 2)}%｜達標廣度 {fmtNum(t20Forward.high_conv_breadth_pct, 1)}%
                        </p>
                      </div>
                      <span className={`px-2.5 py-1 rounded-lg text-xs font-bold border ${
                        t20Forward.defensive_shield_alert
                          ? 'bg-rose-500/20 text-rose-300 border-rose-500/40'
                          : 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                      }`}>
                        {t20Forward.defensive_shield_alert ? '🛡️ 護盾減倉警示(暫停開新倉)' : '🟢 可依序補槽(冷卻3日+收紅防呆)'}
                      </span>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
                      {(t20Forward.top5 || []).map((x) => (
                        <div key={x.code} className="bg-slate-950/90 border border-slate-800 rounded-lg p-3 text-xs space-y-1.5">
                          <div className="flex items-center justify-between gap-1">
                            <span className="font-bold text-white truncate">{x.rank}. {x.code} {x.name}</span>
                            <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300 shrink-0">{x.tag}</span>
                          </div>
                          <div className="font-mono text-[11px] text-slate-300">
                            勝率 <strong className="text-rose-300">{x.prob_pct}%</strong>｜淨報 <strong className="text-amber-300">{x.exp_ret_pct >= 0 ? '+' : ''}{x.exp_ret_pct}%</strong>
                          </div>
                          <div className="font-mono text-[10px] text-slate-400">
                            收 {x.close}｜ATR {x.atr10_pct}%{x.v7_bs >= 2 ? `｜⚠️惡化${x.v7_bs}分` : ''}
                          </div>
                          {(x.dual_resonance || (x.chip_highlights && x.chip_highlights.length > 0)) && (
                            <div className="flex flex-wrap gap-1 pt-0.5">
                              {x.dual_resonance && (
                                <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 text-[10px] font-semibold">
                                  🔥雙模共振
                                </span>
                              )}
                              {(x.chip_highlights || []).map((hl, hIdx) => (
                                <span key={hIdx} className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px] font-mono">
                                  {hl}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* 研究員私房雷達：全市場 CB/CBAS 鎖倉 & 大戶吸籌看板 */}
                {cbRadar && (
                  <div className="bg-slate-900/90 border border-teal-500/35 rounded-xl p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-bold text-teal-300">
                          💎 研究員私房雷達：全市場 CB/CBAS 鎖倉 ＆ 大戶吸籌榜
                        </h3>
                        <p className="text-[11px] text-slate-400">
                          訊號日：{cbRadar.signal_date}｜掃描全市場 <strong className="text-slate-200">{cbRadar.scanned_active_cbs}</strong> 檔現役可轉債（A級已過濾 400張大戶減碼股）
                        </p>
                      </div>
                      <div className="flex items-center gap-2 text-xs font-mono">
                        <span className="px-2.5 py-1 rounded-lg bg-rose-500/15 text-rose-300 border border-rose-500/30">
                          🔥 A級共振：<strong>{(cbRadar.tier_a_resonance || []).length} 檔</strong>
                        </span>
                        <span className="px-2.5 py-1 rounded-lg bg-amber-500/15 text-amber-300 border border-amber-500/30">
                          ⚡ B級觀察：<strong>{(cbRadar.tier_b_watch || []).length} 檔</strong>
                        </span>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                      <div className="bg-slate-950/80 border border-rose-500/25 rounded-lg p-3 space-y-2">
                        <div className="text-xs font-bold text-rose-300">
                          🔥 [A級] CB/CBAS 點火 ＋ 集保大戶未減碼／資減共振
                        </div>
                        {(cbRadar.tier_a_resonance || []).length === 0 ? (
                          <p className="text-xs text-slate-500 py-4 text-center">當日無同時滿足 CB 點火與大戶未減碼共振之標的</p>
                        ) : (
                          <div className="space-y-2">
                            {(cbRadar.tier_a_resonance || []).slice(0, 6).map((r) => (
                              <div key={r.cb_id} className="p-2.5 rounded-lg bg-slate-900/90 border border-slate-800 text-xs space-y-1">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div>
                                    <span className="font-bold text-white">{r.code} {r.stock_name}</span>
                                    <span className="ml-2 font-mono text-[11px] text-teal-300">
                                      債 {r.cb_id} 收 {r.cb_close} ({r.cb_vol}張・{r.cb_vol_r20}x)
                                    </span>
                                  </div>
                                  <div className="flex items-center gap-1.5 font-mono text-[11px]">
                                    {r.cbas_z60 >= 1.5 && (
                                      <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 font-bold">
                                        CBAS +{r.cbas_z60}σ
                                      </span>
                                    )}
                                    {r.conv_premium_pct !== null && r.conv_premium_pct !== undefined && (
                                      <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                                        溢價 {r.conv_premium_pct > 0 ? `+${r.conv_premium_pct}%` : `${r.conv_premium_pct}%`}
                                      </span>
                                    )}
                                  </div>
                                </div>
                                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
                                  <span>
                                    現貨 <strong className="text-slate-200">{r.stock_close}</strong> ({pctSign(r.stock_ret_pct)}・月乖離 {pctSign(r.bias_ma20_pct)})
                                  </span>
                                  <span>
                                    400張大戶 <strong className={pctColor(r.tdcc_big400_chg2w)}>{r.tdcc_big400_chg2w > 0 ? `+${r.tdcc_big400_chg2w}%` : `${r.tdcc_big400_chg2w}%`}</strong>
                                    {' '}｜10日資 <strong className={r.margin_chg_10d_pct < 0 ? 'text-rose-300' : 'text-slate-300'}>{r.margin_chg_10d_pct > 0 ? `+${r.margin_chg_10d_pct}%` : `${r.margin_chg_10d_pct}%`}</strong>
                                  </span>
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>

                      <div className="bg-slate-950/80 border border-amber-500/25 rounded-lg p-3 space-y-2">
                        <div className="text-xs font-bold text-amber-300">
                          ⚡ [B級] CB 甜蜜區爆量 ／ CBAS 拆解異常觀察
                        </div>
                        {(cbRadar.tier_b_watch || []).length === 0 ? (
                          <p className="text-xs text-slate-500 py-4 text-center">當日無額外 B 級觀察標的</p>
                        ) : (
                          <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                            {(cbRadar.tier_b_watch || []).slice(0, 6).map((r) => (
                              <div key={r.cb_id} className="p-2.5 rounded-lg bg-slate-900/90 border border-slate-800 text-xs space-y-1">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div>
                                    <span className="font-bold text-slate-100">{r.code} {r.stock_name}</span>
                                    <span className="ml-2 font-mono text-[11px] text-amber-300">
                                      債 {r.cb_id} 收 {r.cb_close} ({r.cb_vol}張・{r.cb_vol_r20}x)
                                    </span>
                                  </div>
                                  {r.cbas_z60 >= 1.5 && (
                                    <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 font-mono text-[11px] font-bold">
                                      CBAS +{r.cbas_z60}σ
                                    </span>
                                  )}
                                </div>
                                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
                                  <span>
                                    現貨 <strong className="text-slate-200">{r.stock_close}</strong> ({pctSign(r.stock_ret_pct)}・月乖離 {pctSign(r.bias_ma20_pct)})
                                  </span>
                                  <span>
                                    400張大戶 <strong className={pctColor(r.tdcc_big400_chg2w)}>{r.tdcc_big400_chg2w > 0 ? `+${r.tdcc_big400_chg2w}%` : `${r.tdcc_big400_chg2w}%`}</strong>
                                    {' '}｜10日資 <strong>{r.margin_chg_10d_pct > 0 ? `+${r.margin_chg_10d_pct}%` : `${r.margin_chg_10d_pct}%`}</strong>
                                  </span>
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )}

                {/* 私房月營收雙王牌 & 同業掉單雷達快捷摘要條（點擊一鍵跳至單月營收下方完整看板） */}
                {unlockedRevRadar && (
                  <div className="bg-slate-900/90 border border-rose-500/35 rounded-xl p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="text-sm font-bold text-rose-300">
                          🏆 私房月營收雙王牌 ＆ 107純細產業搶單/掉單雷達（{unlockedRevRadar.target_ym}）
                        </h3>
                        <span className="px-2 py-0.5 rounded bg-rose-500/15 text-rose-300 border border-rose-500/30 font-mono text-[11px]">
                          👑 PR雙創高 {revPrList.length} 檔
                        </span>
                        <span className="px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30 font-mono text-[11px]">
                          🔥 R2b強動能 {revR2bList.length} 檔
                        </span>
                        <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-mono text-[11px]">
                          ⚔️ 純同業掉單 {revPairList.length} 組
                        </span>
                        <span className="px-2 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/30 font-mono text-[11px]">
                          🌱 R2a穩健池 {revR2aList.length} 檔
                        </span>
                      </div>
                      <p className="text-xs text-slate-400">
                        首選預覽：
                        {[...revPrList, ...revR2bList].slice(0, 4).map((x) => `${x.code} ${x.name}`).join('、') || '無'}
                        {revPairList.length > 0 && (
                          <> ｜ 同業掉單警戒：{revPairList.slice(0, 2).map((p) => `${p.losers?.[0]?.code} ${p.losers?.[0]?.name}`).join('、')}</>
                        )}
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => jumpToPrivateRevRadar('KINGS')}
                        className="px-3 py-1.5 rounded-lg text-xs font-bold bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 border border-rose-500/40 transition"
                      >
                        查看完整雙王牌清單 →
                      </button>
                      <button
                        type="button"
                        onClick={() => jumpToPrivateRevRadar('PAIRS')}
                        className="px-3 py-1.5 rounded-lg text-xs font-bold bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-200 border border-emerald-500/40 transition"
                      >
                        查看同業掉單對決 →
                      </button>
                    </div>
                  </div>
                )}

                {/* 1. 明日進場指令看板（日線開盤單置頂 ＋ S1 打黑K首選完整清單橫向捲軸） */}
                {(() => {
                  const rawPending = unlockedLiveLedger?.pending_signals || [];
                  const directOpenOrders = rawPending.filter((sig) => sig.asset === 'futures' || sig.strat_id === 'M1');
                  const ledgerS1 = rawPending.filter((sig) => sig.strat_id === 'S1');
                  const seenCodes = new Set(ledgerS1.map((sig) => String(sig.code || '').trim()));
                  const v7Map = new Map((evaluatedV7 || []).map((s) => [String(s.c || '').trim(), s]));

                  const mergedS1List = [
                    ...ledgerS1.map((sig) => ({
                      ...sig,
                      _v7: v7Map.get(String(sig.code || '').trim()) || null
                    }))
                  ];
                  if (v7Stats.isChipDataComplete) {
                    (v7Stats.pureBadList || []).forEach((s) => {
                      const c = String(s.c || '').trim();
                      if (!c || seenCodes.has(c)) return;
                      seenCodes.add(c);
                      mergedS1List.push({
                        strat_id: 'S1',
                        strat_name: '① 隔日打黑K v5.0 (09:15無量誘多空)',
                        asset: 'stock',
                        code: c,
                        name: s.n,
                        direction: '放空',
                        hold_days: 1,
                        signal_close: s.p,
                        bs: s.bs,
                        vol_ratio: s.volRatio,
                        note: `惡化${s.bs}分/昨量${fmtNum(s.volRatio, 2)}x｜09:15開高+1~4.5%且預估量≤0.75x才空`,
                        _v7: s
                      });
                    });
                  }

                  return (
                    <div className="bg-slate-900/90 border border-amber-500/35 rounded-xl p-4 space-y-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h3 className="text-sm font-bold text-amber-300">🎯 下一交易日準備進場指令（日線開盤單 ＆ 打黑K完整首選池）</h3>
                        <span className="text-[11px] text-slate-400">日線期貨隔早 08:45・M1波段 09:00 開盤執行・打黑K等 09:15 量縮確認</span>
                      </div>

                      {directOpenOrders.length > 0 && (
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          {directOpenOrders.map((sig, idx) => (
                            <div key={idx} className="bg-slate-950/90 border border-rose-500/35 rounded-xl p-3.5 space-y-1.5">
                              <div className="flex items-center justify-between">
                                <span className="text-xs font-bold text-rose-300">🚨 開盤執行｜{sig.strat_name}</span>
                                <span className={`px-2 py-0.5 rounded text-[11px] font-bold ${
                                  sig.direction === '做多' ? 'bg-rose-500/20 text-rose-300' : 'bg-emerald-500/20 text-emerald-300'
                                }`}>
                                  {sig.direction}・抱{sig.hold_days}日
                                </span>
                              </div>
                              <div className="text-sm font-bold text-white">
                                {sig.asset === 'futures' ? `台指期 TX（建議 ${sig.tmf_lots || 1} 口微台）` : `${sig.code} ${sig.name}`}
                                <span className="ml-2 text-xs font-mono font-normal text-slate-400">訊號價 {fmtNum(sig.signal_close, sig.asset === 'futures' ? 0 : 2)}</span>
                              </div>
                              <p className="text-xs text-sky-300">{sig.note}</p>
                            </div>
                          ))}
                        </div>
                      )}

                      {mergedS1List.length > 0 ? (
                        <div className="space-y-2.5">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="text-xs font-bold text-emerald-300 flex items-center gap-2">
                              <span>① 隔日打黑K v5.0 首選觀察母體（共 {mergedS1List.length} 檔・按契合度排序）</span>
                              <span className="text-[11px] font-normal text-slate-400">拉動下方橫向捲軸或點箭頭向右檢視</span>
                            </div>
                            <div className="flex items-center gap-1.5">
                              <button
                                type="button"
                                onClick={() => document.getElementById('s1-pending-scroll')?.scrollBy({ left: -340, behavior: 'smooth' })}
                                className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-bold transition"
                                title="向左滑動"
                              >
                                ◀
                              </button>
                              <button
                                type="button"
                                onClick={() => document.getElementById('s1-pending-scroll')?.scrollBy({ left: 340, behavior: 'smooth' })}
                                className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-bold transition"
                                title="向右滑動"
                              >
                                ▶
                              </button>
                            </div>
                          </div>

                          <div
                            id="s1-pending-scroll"
                            className="flex overflow-x-auto gap-3 pb-3 pt-0.5 snap-x snap-mandatory"
                          >
                            {mergedS1List.map((sig, idx) => {
                              const v7 = sig._v7;
                              const closeP = Number(sig.signal_close || v7?.p || 0);
                              const slRef = closeP > 0 ? fmtNum(closeP * 1.04, 2) : '-';
                              const tierBadge = v7?.isSurgeVolWeak
                                ? `🔥爆量轉弱(${fmtNum(v7.volRatio, 2)}x)`
                                : (v7?.bs || sig.bs || 0) >= 2
                                ? `▼高檔惡化(${v7?.bs || sig.bs}分)`
                                : '⚡初期裂痕(1分)';
                              return (
                                <div
                                  key={sig.code || idx}
                                  className="w-[300px] sm:w-[325px] shrink-0 snap-start bg-slate-950/90 border border-amber-500/30 hover:border-amber-400/60 rounded-xl p-3.5 space-y-2 transition"
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <span className="text-xs font-bold text-amber-300">
                                      #{idx + 1} 打黑K首選｜{tierBadge}
                                    </span>
                                    <span className="px-2 py-0.5 rounded text-[11px] font-bold bg-emerald-500/20 text-emerald-300 shrink-0">
                                      09:15量縮空
                                    </span>
                                  </div>

                                  <div className="flex items-baseline justify-between gap-2">
                                    <div className="text-sm font-bold text-white truncate">
                                      {sig.code} {sig.name}
                                    </div>
                                    <div className="text-xs font-mono text-slate-300 shrink-0">
                                      昨收 <strong className="text-white">{fmtNum(closeP, 2)}</strong>
                                      <span className="text-slate-500 ml-1.5">初損參考 {slRef}</span>
                                    </div>
                                  </div>

                                  {v7 && (
                                    <div className="flex flex-wrap gap-1">
                                      {v7.isSurgeVolWeak && <span className="px-1.5 py-0.5 rounded bg-rose-500/25 text-rose-300 text-[10px] font-semibold">昨爆量≥1.5x</span>}
                                      {v7.sd === 1 && <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 text-[10px]">籌碼發散</span>}
                                      {v7.sdt === 1 && <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px]">當沖過熱</span>}
                                      {v7.sm === 1 && <span className="px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300 text-[10px]">融資追價</span>}
                                      {v7.smf === 1 && <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px]">主力倒貨</span>}
                                      {v7.sit === 1 && <span className="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 text-[10px]">投信倒貨</span>}
                                    </div>
                                  )}

                                  <p className="text-[11px] text-sky-300 leading-relaxed">{sig.note}</p>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      ) : directOpenOrders.length === 0 ? (
                        <p className="py-6 text-center text-xs text-slate-400">
                          目前無待執行之日線新訊號與打黑K首選標的（盤中請留意 09:15 / 09:30 與 15:10 N1 夜盤雷達）
                        </p>
                      ) : null}
                    </div>
                  );
                })()}

                {/* 2. 目前持有中部位 */}
                <div className="bg-slate-900/90 border border-sky-500/30 rounded-xl p-4">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-sm font-bold text-sky-300">📦 目前持有中波段部位與動態保護線</h3>
                    <span className="text-[11px] text-slate-400">短線個股上限 3 檔・M1 波段 5 槽×10萬・日內 13:30 / 夜盤 N1 隔早 08:45 準時平倉</span>
                  </div>
                  {(unlockedLiveLedger?.open_positions || []).length === 0 ? (
                    <p className="py-6 text-center text-xs text-slate-400">目前無持有中波段追蹤部位</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs">
                        <thead>
                          <tr className="text-slate-400 border-b border-slate-800 whitespace-nowrap">
                            <th className="py-2 text-left">策略來源</th>
                            <th className="py-2 text-left">標的</th>
                            <th className="py-2 text-center">方向/天數</th>
                            <th className="py-2 text-right">進場成本</th>
                            <th className="py-2 text-right">目前保護線</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/60">
                          {(unlockedLiveLedger?.open_positions || []).map((p, idx) => (
                            <tr key={idx} className="hover:bg-slate-800/40 whitespace-nowrap">
                              <td className="py-2 font-semibold text-amber-300">{p.strat_name}</td>
                              <td className="py-2 text-white font-medium">
                                {p.asset === 'futures' ? `台指期 (${p.tmf_lots || 1}口微台)` : `${p.code} ${p.name}`}
                              </td>
                              <td className="py-2 text-center">
                                <span className={p.direction === '做多' ? 'text-rose-400' : 'text-emerald-400'}>{p.direction}</span>
                                {' '}({p.days_held}/{p.hold_days}日)
                              </td>
                              <td className="py-2 text-right font-mono">{fmtNum(p.entry_price, p.asset === 'futures' ? 0 : 2)}</td>
                              <td className="py-2 text-right font-mono text-sky-300">
                                {p.asset === 'futures'
                                  ? `${Number(p.stop_pts) < 0 ? `已鎖利 +${Math.abs(Number(p.stop_pts))}點` : `硬停損 -${p.stop_pts}點`}`
                                  : p.trail_stop_price
                                  ? `吊燈 ${fmtNum(p.trail_stop_price, 2)}`
                                  : `${Number(p.stop_pct) > 0 ? `+${p.stop_pct}%` : `${p.stop_pct}%`}`}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* 3. 正式策略庫累計實盤總表 */}
                <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                    <h3 className="text-sm font-bold text-white">📊 正式上線策略庫（{dynamicLiveCatalog.length} 大精銳）累計實盤追蹤總表</h3>
                    {registryData?.updated_at && (
                      <span className="text-[11px] text-purple-300 font-mono">
                        策略總表版本：{registryData.updated_at}
                      </span>
                    )}
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="text-slate-400 border-b border-slate-800 whitespace-nowrap">
                          <th className="py-2 text-left">策略名稱</th>
                          <th className="py-2 text-left">交易標的</th>
                          <th className="py-2 text-center">方向/週期</th>
                          <th className="py-2 text-right">無偷看夏普</th>
                          <th className="py-2 text-center">認證與風險分級</th>
                          <th className="py-2 text-right">上線平倉數</th>
                          <th className="py-2 text-right">上線累計損益</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60">
                        {dynamicLiveCatalog.map((cat) => {
                          const closed = (unlockedLiveLedger?.closed_trades || []).filter((t) => t.strat_id === cat.id);
                          const cnt = closed.length;
                          const wins = closed.filter((t) => Number(t.net_pnl || 0) > 0).length;
                          const tot = closed.reduce((acc, t) => acc + Number(t.net_pnl || 0), 0);
                          const totNtd = closed.reduce((acc, t) => acc + Number(t.net_ntd || 0), 0);
                          const isFut = cat.asset.includes('台指期');
                          const isTopTier = cat.tier === 'AA' || cat.tier === 'A' || ['I2b', 'I6', 'N1', 'S8', 'A2', 'H1', 'A1', 'A3L', 'M1'].includes(cat.id);
                          return (
                            <tr key={cat.id} className="hover:bg-slate-800/40 whitespace-nowrap">
                              <td className="py-2.5 font-bold text-slate-100">{cat.name}</td>
                              <td className="py-2.5 text-slate-300">{cat.asset}</td>
                              <td className="py-2.5 text-center">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                                  cat.dir === '做多'
                                    ? 'bg-rose-500/20 text-rose-300'
                                    : cat.dir === '放空'
                                    ? 'bg-emerald-500/20 text-emerald-300'
                                    : 'bg-indigo-500/20 text-indigo-300'
                                }`}>
                                  {cat.dir}・{cat.hold}
                                </span>
                              </td>
                              <td className="py-2.5 text-right font-mono text-amber-300">
                                {cat.sharpe !== null && cat.sharpe !== undefined ? Number(cat.sharpe).toFixed(2) : '-'}
                              </td>
                              <td className="py-2.5 text-center">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                                  isTopTier
                                    ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
                                    : 'bg-purple-500/20 text-purple-200 border-purple-400/40'
                                }`}>
                                  {cat.tierTag}
                                </span>
                              </td>
                              <td className="py-2.5 text-right font-mono text-slate-300">
                                {cnt > 0 ? `${cnt} 筆 (${Math.round((wins / cnt) * 100)}%)` : '0 筆'}
                              </td>
                              <td className={`py-2.5 text-right font-mono font-bold ${cnt > 0 ? pctColor(tot) : 'text-slate-500'}`}>
                                {cnt === 0
                                  ? '監控中'
                                  : isFut
                                  ? `${tot > 0 ? '+' : ''}${fmtNum(tot, 1)} 點${totNtd !== 0 ? ` (${totNtd > 0 ? '+' : ''}${fmtInt(totNtd)}元)` : ''}`
                                  : `${tot > 0 ? '+' : ''}${fmtNum(tot, 2)}%`}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* 4. 近期實盤已平倉明細 */}
                {recentClosedTrades.length > 0 && (
                  <div className="bg-slate-900/90 border border-emerald-500/30 rounded-xl p-4">
                    <h3 className="text-sm font-bold text-emerald-300 mb-3">🧾 近期實盤已結算明細（最近 {recentClosedTrades.length} 筆）</h3>
                    <div className="overflow-x-auto max-h-64 overflow-y-auto">
                      <table className="w-full text-xs">
                        <thead className="sticky top-0 bg-slate-900 text-slate-400 border-b border-slate-800 whitespace-nowrap">
                          <tr>
                            <th className="py-2 text-left">平倉日</th>
                            <th className="py-2 text-left">策略</th>
                            <th className="py-2 text-left">標的/口數</th>
                            <th className="py-2 text-right">進場價</th>
                            <th className="py-2 text-right">出場價</th>
                            <th className="py-2 text-left pl-3">出場原因</th>
                            <th className="py-2 text-right">淨損益</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/50">
                          {recentClosedTrades.map((t, i) => {
                            const isFut = t.asset === 'futures';
                            return (
                              <tr key={t.id || i} className="hover:bg-slate-800/40 whitespace-nowrap">
                                <td className="py-1.5 font-mono text-slate-400">{t.exit_date || t.entry_date}</td>
                                <td className="py-1.5 font-semibold text-amber-300">{t.strat_name}</td>
                                <td className="py-1.5 text-slate-200">
                                  {isFut ? `台指期 ${t.tmf_lots || 1}口微台` : `${t.code} ${t.name}`}
                                </td>
                                <td className="py-1.5 text-right font-mono text-slate-300">{fmtNum(t.entry_price, isFut ? 0 : 2)}</td>
                                <td className="py-1.5 text-right font-mono text-slate-300">{fmtNum(t.exit_price, isFut ? 0 : 2)}</td>
                                <td className="py-1.5 pl-3 text-slate-400">{t.exit_reason || '-'}</td>
                                <td className={`py-1.5 text-right font-mono font-bold ${pctColor(t.net_pnl)}`}>
                                  {isFut
                                    ? `${Number(t.net_pnl) > 0 ? '+' : ''}${fmtNum(t.net_pnl, 1)}點${t.net_ntd ? ` (${Number(t.net_ntd) > 0 ? '+' : ''}${fmtInt(t.net_ntd)}元)` : ''}`
                                    : pctSign(t.net_pnl)}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {/* 5. 歷史選股 T+1 / T+3 樣本外追蹤榜 */}
                <div className="bg-slate-900/90 border border-sky-500/30 rounded-xl p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-bold text-sky-300 flex items-center gap-2">
                        📊 籌碼雷達選股 T+1 / T+3 樣本外實際績效追蹤榜（近 20 交易日）
                      </h3>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        已移入私人金庫保護・以隔日（T+1）開盤進場扣 0.25% 交易成本計算真實勝率
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
                      <span className="px-2.5 py-1 rounded-lg bg-rose-950/50 border border-rose-500/30 text-rose-300">
                        波段首選(T+3)：<strong>{pickTracker.long_count || 0}筆</strong>｜勝率 <strong>{pickTracker.long_win_rate !== null && pickTracker.long_win_rate !== undefined ? `${pickTracker.long_win_rate}%` : '累積中'}</strong>
                      </span>
                      <span className="px-2.5 py-1 rounded-lg bg-emerald-950/50 border border-emerald-500/30 text-emerald-300">
                        打黑K首選(T+1)：<strong>{pickTracker.short_count || 0}筆</strong>｜勝率 <strong>{pickTracker.short_win_rate !== null && pickTracker.short_win_rate !== undefined ? `${pickTracker.short_win_rate}%` : '累積中'}</strong>
                      </span>
                    </div>
                  </div>

                  {(pickTracker.recent_records || []).length === 0 ? (
                    <p className="py-6 text-center text-xs text-slate-400">
                      已啟動紀錄建檔，下一個交易日收盤後將自動結算 T+1 與 T+3 真實績效！
                    </p>
                  ) : (
                    <div className="overflow-x-auto max-h-64 overflow-y-auto">
                      <table className="w-full text-xs">
                        <thead className="sticky top-0 bg-slate-900 text-slate-400 border-b border-slate-800 whitespace-nowrap">
                          <tr>
                            <th className="py-2 text-left">訊號日</th>
                            <th className="py-2 text-left">策略類型</th>
                            <th className="py-2 text-left">個股</th>
                            <th className="py-2 text-right">訊號收盤</th>
                            <th className="py-2 text-right">T+1 進場開盤</th>
                            <th className="py-2 text-right">T+1 淨報酬</th>
                            <th className="py-2 text-right">T+3 淨報酬</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/50">
                          {(pickTracker.recent_records || []).map((r, i) => (
                            <tr key={i} className="hover:bg-slate-800/40 whitespace-nowrap">
                              <td className="py-1.5 font-mono text-slate-400">{r.date}</td>
                              <td className="py-1.5">
                                <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                                  r.side === 'long' ? 'bg-rose-500/20 text-rose-300' : 'bg-emerald-500/20 text-emerald-300'
                                }`}>
                                  {r.tag}
                                </span>
                              </td>
                              <td className="py-1.5 font-medium text-slate-200">{r.c} {r.n}</td>
                              <td className="py-1.5 text-right font-mono text-slate-300">{fmtNum(r.signal_p)}</td>
                              <td className="py-1.5 text-right font-mono text-slate-300">{r.entry_p > 0 ? fmtNum(r.entry_p) : '待開盤'}</td>
                              <td className={`py-1.5 text-right font-mono font-semibold ${pctColor(r.t1_ret)}`}>
                                {r.t1_ret !== null && r.t1_ret !== undefined ? pctSign(r.t1_ret) : '-'}
                              </td>
                              <td className={`py-1.5 text-right font-mono font-semibold ${pctColor(r.t3_ret)}`}>
                                {r.t3_ret !== null && r.t3_ret !== undefined ? pctSign(r.t3_ret) : '-'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        )}

        {/* TAB 8: 私人 AES-256-GCM 加密策略實驗室金庫 */}
        {activeTab === 'lab' && (
          <div className="space-y-5">
            {!unlockedLabData ? (
              <div className="max-w-md mx-auto mt-10 bg-slate-900/95 border border-purple-500/35 rounded-2xl p-6 shadow-2xl shadow-purple-950/30">
                <div className="w-12 h-12 rounded-2xl bg-purple-500/15 border border-purple-500/40 flex items-center justify-center mx-auto mb-4">
                  <Lock className="w-6 h-6 text-purple-400" />
                </div>
                <h2 className="text-lg font-bold text-white text-center">AI 量化策略研發實驗室金庫</h2>
                <p className="text-xs text-slate-400 text-center mt-1.5 leading-relaxed">
                  本區策略假說、無偷看回測參數與研究心得均經 <strong className="text-purple-300">AES-256-GCM</strong> 端對端加密保護，僅在瀏覽器本地解密顯示。
                </p>

                <form onSubmit={handleUnlockVault} className="mt-5 space-y-3">
                  <input
                    type="password"
                    value={vaultPassInput}
                    onChange={(e) => setVaultPassInput(e.target.value)}
                    placeholder="請輸入金庫解密密碼（ALPHA_LAB_PASSWORD）..."
                    className="w-full bg-slate-950 border border-slate-700 rounded-xl px-4 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-purple-400"
                    autoFocus
                  />
                  {vaultError && (
                    <div className="text-xs text-rose-400 bg-rose-950/40 border border-rose-500/30 rounded-lg px-3 py-2">
                      ⚠️ {vaultError}
                    </div>
                  )}
                  <button
                    type="submit"
                    disabled={vaultUnlocking}
                    className="w-full py-2.5 rounded-xl bg-gradient-to-r from-purple-600 to-sky-600 hover:from-purple-500 hover:to-sky-500 text-white text-sm font-bold flex items-center justify-center gap-2 transition disabled:opacity-50"
                  >
                    <ShieldCheck className="w-4 h-4" />
                    {vaultUnlocking ? '正在使用 PBKDF2-SHA256 解密金庫...' : '解鎖私人策略知識庫'}
                  </button>
                </form>
              </div>
            ) : (
              <>
                <div className="bg-slate-900/90 border border-purple-500/30 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-base font-bold text-white flex items-center gap-2">
                      <FlaskConical className="w-5 h-5 text-purple-400" />
                      AI 量化策略研發實驗室知識庫（AES-256 已解鎖｜與實盤單一來源同步）
                    </h2>
                    <p className="text-xs text-slate-400 mt-0.5">
                      主力清單版本：<strong className="text-purple-300">{registryData?.version || 'v3.5'} ({registryData?.updated_at || '最新'})</strong>
                      {' '}｜實驗庫更新：{unlockedLabData.updated_at || '-'} ｜ 正式定案主力：
                      <strong className="text-amber-300"> {totalProductionCount} 支</strong> ｜ 潛力候補：
                      <strong className="text-emerald-300"> {totalCandidateCount} 組</strong> ｜ 累計不重複實驗：
                      <strong className="text-slate-200"> {reconciledLabExperiments.length} 組</strong> ｜ 經典論文筆記：
                      <strong className="text-slate-200"> {(unlockedLabData.literature || []).length} 篇</strong>
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={handleLockVault}
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-amber-300 border border-slate-700"
                    >
                      <Unlock className="w-3.5 h-3.5" /> 立即重新上鎖
                    </button>
                  </div>
                </div>

                {(() => {
                  const exps = reconciledLabExperiments;
                  const candidatePool = exps.filter((x) => isExpCandidate(x));
                  const strictV2Pool = exps.filter(
                    (x) =>
                      (isExpProduction(x) || isExpCandidate(x)) &&
                      isV2Verified(x) &&
                      Number(x.trades || 0) >= 20 &&
                      x.engine_ver !== 'v2_special_chip' &&
                      x.engine_ver !== 'v2_unverifiable'
                  );
                  const bestSharpe = strictV2Pool.reduce((mx, x) => Math.max(mx, Number(x.sharpe ?? -99)), -99);
                  const bestPf = strictV2Pool.reduce((mx, x) => Math.max(mx, Number(x.profit_factor ?? 0)), 0);
                  return (
                    <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                      <div className="bg-slate-900/90 border border-amber-500/40 rounded-xl p-3.5">
                        <div className="text-xs text-amber-300 font-semibold">🏆 正式定案主力（與實盤同步）</div>
                        <div className="text-2xl font-bold font-mono text-amber-400 mt-1">{totalProductionCount} 支</div>
                      </div>
                      <div className="bg-slate-900/90 border border-emerald-500/30 rounded-xl p-3.5">
                        <div className="text-xs text-emerald-300">🔍 潛力候補池（不含主力）</div>
                        <div className="text-2xl font-bold font-mono text-emerald-400 mt-1">{candidatePool.length} 組</div>
                      </div>
                      <div className="bg-slate-900/90 border border-sky-500/30 rounded-xl p-3.5">
                        <div className="text-xs text-sky-300">v2 無偷看最高夏普 / PF</div>
                        <div className="text-xl font-bold font-mono text-sky-400 mt-1">
                          {bestSharpe > -90 ? fmtNum(bestSharpe, 2) : '-'} / {bestPf > 0 ? fmtNum(bestPf, 2) : '-'}
                        </div>
                      </div>
                      <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-3.5">
                        <div className="text-xs text-slate-400">📖 累計經典理論導讀</div>
                        <div className="text-2xl font-bold font-mono text-slate-200 mt-1">{(unlockedLabData.literature || []).length} 篇</div>
                      </div>
                    </div>
                  );
                })()}

                <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    {[
                      { id: 'PRODUCTION', label: `🏆 正式定案主力 (${totalProductionCount})` },
                      { id: 'PASSED', label: `🔍 潛力候補池（不含主力） (${totalCandidateCount})` },
                      { id: 'ALL', label: '全部策略' },
                      { id: 'EVOLUTION', label: '🧬 核心策略演進樹' },
                      { id: 'STOCK', label: '📈 個股短線/籌碼' },
                      { id: 'FUT_SWING', label: '🌊 台指期波段' },
                      { id: 'FUT_SHORT', label: '⚡ 台指期短線/日內/夜盤' },
                      { id: 'LIT', label: '📖 經典理論知識庫' }
                    ].map((cat) => (
                      <button
                        key={cat.id}
                        onClick={() => setLabCategory(cat.id)}
                        className={`px-3 py-1.5 rounded-lg border font-medium transition ${
                          labCategory === cat.id
                            ? cat.id === 'PRODUCTION'
                              ? 'bg-amber-500/25 text-amber-200 border-amber-400/60 font-bold'
                              : 'bg-purple-500/25 text-purple-200 border-purple-400/50'
                            : 'bg-slate-800/80 text-slate-300 border-slate-700 hover:bg-slate-800'
                        }`}
                      >
                        {cat.label}
                      </button>
                    ))}
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800/70">
                    <div className="relative w-full sm:w-72">
                      <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                      <input
                        type="text"
                        value={labSearch}
                        onChange={(e) => setLabSearch(e.target.value)}
                        placeholder="搜尋假說關鍵字（如 Parkinson、夜盤、結算）..."
                        className="w-full bg-slate-950 border border-slate-700 rounded-lg pl-9 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-purple-400"
                      />
                    </div>

                    {labCategory !== 'LIT' && (
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <select
                          value={labDirection}
                          onChange={(e) => setLabDirection(e.target.value)}
                          className="bg-slate-800 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200"
                        >
                          <option value="ALL">多空方向：全部</option>
                          <option value="做多">僅看做多</option>
                          <option value="放空">僅看放空</option>
                          <option value="多空雙向">僅看多空雙向</option>
                        </select>

                        <select
                          value={labSort}
                          onChange={(e) => setLabSort(e.target.value)}
                          className="bg-slate-800 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-200"
                        >
                          <option value="date">依最新實驗日期排序</option>
                          <option value="sharpe">依年化夏普值（高➔低）</option>
                          <option value="pf">依獲利因子 PF（高➔低）</option>
                          <option value="win_rate">依勝率（高➔低）</option>
                          <option value="mdd">依最大虧損 MDD（小➔大）</option>
                        </select>
                      </div>
                    )}
                  </div>
                </div>

                {labCategory === 'LIT' ? (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {filteredLabLit.map((lit, idx) => (
                      <div key={idx} className="bg-slate-900/90 border border-amber-500/25 rounded-xl p-4 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-mono text-amber-400 flex items-center gap-1.5">
                            <BookOpen className="w-3.5 h-3.5" /> {lit.date || ''}
                          </span>
                        </div>
                        <h3 className="text-sm font-bold text-white">{lit.title}</h3>
                        <p className="text-xs text-slate-300 leading-relaxed">
                          <strong className="text-slate-400">核心原理：</strong>{lit.core_insight}
                        </p>
                        <p className="text-xs text-sky-300 bg-sky-950/30 border border-sky-500/20 rounded-lg p-2.5 leading-relaxed">
                          <strong>台股因子轉化：</strong>{lit.tw_application}
                        </p>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="space-y-3">
                    {filteredLabExps.length === 0 ? (
                      <div className="bg-slate-900/80 border border-slate-800 rounded-xl py-12 text-center text-xs text-slate-400">
                        {labCategory === 'PASSED'
                          ? `目前所有通過五關審計之策略均已正式納編至「🏆 正式定案主力（${totalProductionCount} 支）」，尚無待晉升之候補策略`
                          : '目前篩選條件下無符合的實驗策略'}
                      </div>
                    ) : (
                      filteredLabExps.map((item, idx) => {
                        const isStock = item.type === 'stock';
                        const isOpen = !!expandedCards[idx];
                        const isProd = isExpProduction(item);
                        const isCand = isExpCandidate(item);
                        const isUnverifiable = item.engine_ver === 'v2_unverifiable';
                        const hLabel = item.hold_label || `抱${item.hold_days || 1}日`;
                        const isV2 = isV2Verified(item);
                        return (
                          <div
                            key={idx}
                            className={`rounded-xl p-4 transition border ${
                              isProd
                                ? 'bg-gradient-to-br from-slate-900 via-slate-900 to-amber-950/25 border-amber-500/50 shadow-lg shadow-amber-950/20'
                                : isCand
                                ? 'bg-slate-900/95 border-emerald-500/40'
                                : 'bg-slate-900/95 border-slate-800'
                            }`}
                          >
                            <div
                              onClick={() => toggleCardExpand(idx)}
                              className="cursor-pointer flex flex-col lg:flex-row lg:items-center justify-between gap-3"
                            >
                              <div className="space-y-1.5">
                                <div className="flex flex-wrap items-center gap-2">
                                  <span className="text-xs font-mono text-slate-400">{item.date}</span>
                                  {item.version && (
                                    <span className="px-2 py-0.5 rounded bg-purple-500/25 text-purple-200 border border-purple-400/40 text-[11px] font-mono font-bold">
                                      {item.version}
                                    </span>
                                  )}
                                  {isV2 && (
                                    <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${
                                      isUnverifiable
                                        ? 'bg-slate-800 text-slate-300 border-slate-600'
                                        : 'bg-sky-500/20 text-sky-300 border-sky-400/40'
                                    }`}>
                                      {item.engine_ver === 'v2_intraday_1m'
                                        ? '✓ 1m逐棒認證'
                                        : item.engine_ver === 'v2_special_chip'
                                        ? '✓ 樣本外籌碼實測'
                                        : item.engine_ver === 'v2_ml_walkforward'
                                        ? '✓ 3年滾動盲測'
                                        : isUnverifiable
                                        ? '📦 缺5年分點封存'
                                        : '✓ v2無偷看重測'}
                                    </span>
                                  )}
                                  <span className={`px-2 py-0.5 rounded text-[11px] font-semibold ${
                                    isStock ? 'bg-sky-500/20 text-sky-300' : 'bg-amber-500/20 text-amber-300'
                                  }`}>
                                    {item.subtype || (isStock ? '個股策略' : '台指期策略')}
                                  </span>
                                  <span className={`px-2 py-0.5 rounded text-[11px] font-semibold ${
                                    item.direction === '做多'
                                      ? 'bg-rose-500/20 text-rose-300'
                                      : item.direction === '放空'
                                      ? 'bg-emerald-500/20 text-emerald-300'
                                      : 'bg-indigo-500/20 text-indigo-300'
                                  }`}>
                                    {item.direction}・{hLabel}
                                  </span>

                                  {isProd ? (
                                    <>
                                      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-amber-500 text-slate-950 shadow-sm">
                                        <Award className="w-3 h-3" />
                                        🏆 正式定案主力
                                      </span>
                                      {item._tierTag && (
                                        <span className="px-2 py-0.5 rounded bg-amber-500/15 text-amber-200 border border-amber-400/40 text-[10px] font-semibold">
                                          {item._tierTag}
                                        </span>
                                      )}
                                    </>
                                  ) : isCand ? (
                                    <span className="px-2 py-0.5 rounded bg-emerald-500/25 text-emerald-300 border border-emerald-500/40 text-[11px] font-bold">
                                      🔍 五關認證候補
                                    </span>
                                  ) : item._supersededByProdId ? (
                                    <span className="px-2 py-0.5 rounded bg-purple-500/20 text-purple-200 border border-purple-400/40 text-[11px]">
                                      🧬 已併入主力 {item._supersededByProdId}
                                    </span>
                                  ) : isUnverifiable ? (
                                    <span className="px-2 py-0.5 rounded bg-slate-800 text-amber-300/80 border border-amber-500/30 text-[11px]">
                                      📦 封存備查
                                    </span>
                                  ) : Boolean(item.passed) || item.tier === 'candidate' || item.tier === 'review' ? (
                                    <span className="px-2 py-0.5 rounded bg-sky-950/60 text-sky-300 border border-sky-500/30 text-[11px]">
                                      🧪 AI初篩觀察(待五關壓測)
                                    </span>
                                  ) : (
                                    <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 text-[11px]">
                                      ❌ 淘汰經驗
                                    </span>
                                  )}
                                </div>
                                <h3 className="text-base font-bold text-white">{item.name}</h3>
                                <p className="text-xs text-slate-300">{item.hypothesis}</p>
                                {item.delta_note && (
                                  <div className="inline-block px-2.5 py-0.5 rounded bg-emerald-950/60 border border-emerald-500/30 text-[11px] text-emerald-300 font-medium">
                                    📈 校正/演進：{item.delta_note}
                                  </div>
                                )}
                              </div>

                              <div className="flex flex-wrap items-center gap-4 font-mono text-xs shrink-0 bg-slate-950/70 border border-slate-800/80 rounded-lg px-3.5 py-2.5">
                                <div>
                                  <span className="text-slate-500 block text-[10px]">樣本數</span>
                                  <strong className="text-slate-200">{item.trades} {isStock ? '筆' : '次'}</strong>
                                </div>
                                <div>
                                  <span className="text-slate-500 block text-[10px]">勝率</span>
                                  <strong className={item.win_rate >= 54 ? 'text-rose-400' : 'text-slate-200'}>{item.win_rate}%</strong>
                                </div>
                                {item.payoff_ratio !== undefined && (
                                  <div>
                                    <span className="text-slate-500 block text-[10px]">賺賠比</span>
                                    <strong className="text-amber-300">{item.payoff_ratio}:1</strong>
                                  </div>
                                )}
                                <div>
                                  <span className="text-slate-500 block text-[10px]">{isStock ? '均報酬' : '均點數'}</span>
                                  <strong className={pctColor(isStock ? item.avg_ret : item.avg_pts)}>
                                    {isStock ? `${item.avg_ret > 0 ? '+' : ''}${item.avg_ret}%` : `${item.avg_pts > 0 ? '+' : ''}${item.avg_pts}點`}
                                  </strong>
                                </div>
                                <div>
                                  <span className="text-slate-500 block text-[10px]">PF / 夏普</span>
                                  <strong className="text-sky-300">{item.profit_factor ?? '-'} / {item.sharpe ?? '-'}</strong>
                                </div>
                                <div>
                                  <span className="text-slate-500 block text-[10px]">最大回落</span>
                                  <strong className="text-amber-300">-{item.max_dd ?? '-'}{isStock ? '%' : '點'}</strong>
                                </div>
                                <div className="text-slate-400 pl-1">
                                  {isOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                                </div>
                              </div>
                            </div>

                            {isOpen && (
                              <div className="mt-3 pt-3 border-t border-slate-800/80 space-y-2.5 text-xs">
                                <div className="bg-slate-950/80 rounded-lg p-2.5 border border-slate-800">
                                  <span className="text-slate-400 font-semibold">進出場條件：</span>
                                  <span className="text-slate-200">{item.condition_desc}</span>
                                  <div className="mt-1 font-mono text-[11px] text-purple-300 break-all">
                                    {item.pandas_expr}
                                  </div>
                                </div>
                                {item.param_rationale && (
                                  <p className="text-slate-300">
                                    <strong className="text-amber-300">📐 參數依據：</strong>{item.param_rationale}
                                  </p>
                                )}
                                {item.robustness && (
                                  <p className="text-slate-300">
                                    <strong className="text-sky-300">🔬 鄰域穩健度：</strong>{item.robustness}
                                  </p>
                                )}
                                <div className="bg-purple-950/25 border border-purple-500/25 rounded-lg p-3 text-slate-200 leading-relaxed">
                                  <strong className="text-purple-300">🧠 深度量化學習心得：</strong>{item.lesson}
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })
                    )}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {activeTab === 'chain' && <MacroChainPulse stockPriceMap={stockPriceMap} isVaultUnlocked={isVaultUnlocked} />}

        {/* TAB 9: 私人 AES-256 加密部位管理與實戰覆盤中心 */}
        {activeTab === 'risk' && (
          <RiskJournalVault
            sharedPassword={sharedVaultPwd}
            onUnlockSuccess={(pwd) => {
              setSharedVaultPwd(pwd);
              tryUnlockAllVaults(pwd, true);
            }}
            regimeData={regimeData}
            stockPriceMap={stockPriceMap}
            productionStrategies={dynamicLiveCatalog.map((s) => `${s.name}（${s.dir}）`)}
          />
        )}
      </main>
    </div>
  );
}
