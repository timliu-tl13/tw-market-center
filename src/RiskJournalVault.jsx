import React, { useState, useEffect, useMemo } from 'react';
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine
} from 'recharts';

// ============================================================================
// Web Crypto API AES-GCM 256-bit 本地金庫加解密引擎
// ============================================================================
const STORAGE_KEY = 'tw_quant_risk_journal_vault_v1';

async function deriveKey(password, salt) {
  const enc = new TextEncoder();
  const keyMaterial = await window.crypto.subtle.importKey(
    'raw',
    enc.encode(password),
    { name: 'PBKDF2' },
    false,
    ['deriveKey']
  );
  return window.crypto.subtle.deriveKey(
    { name: 'PBKDF2', salt, iterations: 120000, hash: 'SHA-256' },
    keyMaterial,
    { name: 'AES-GCM', length: 256 },
    false,
    ['encrypt', 'decrypt']
  );
}

async function encryptVaultData(password, payloadObj) {
  const enc = new TextEncoder();
  const salt = window.crypto.getRandomValues(new Uint8Array(16));
  const iv = window.crypto.getRandomValues(new Uint8Array(12));
  const key = await deriveKey(password, salt);
  const cipher = await window.crypto.subtle.encrypt(
    { name: 'AES-GCM', iv },
    key,
    enc.encode(JSON.stringify(payloadObj))
  );
  const toB64 = (buf) => btoa(String.fromCharCode(...new Uint8Array(buf)));
  return JSON.stringify({
    v: 1,
    salt: toB64(salt),
    iv: toB64(iv),
    ct: toB64(cipher)
  });
}

async function decryptVaultData(password, rawJsonStr) {
  const parsed = JSON.parse(rawJsonStr);
  const fromB64 = (str) => Uint8Array.from(atob(str), (c) => c.charCodeAt(0));
  const salt = fromB64(parsed.salt);
  const iv = fromB64(parsed.iv);
  const ct = fromB64(parsed.ct);
  const key = await deriveKey(password, salt);
  const plainBuf = await window.crypto.subtle.decrypt(
    { name: 'AES-GCM', iv },
    key,
    ct
  );
  return JSON.parse(new TextDecoder().decode(plainBuf));
}

// 主觀交易與紀律分類（永久常駐選項）
const SUBJECTIVE_STRATEGY_OPTIONS = [
  '📚 主觀基本面（產業研究／估值波段）',
  '🔍 主觀技術籌碼（盤面掃描／型態轉強）',
  '📰 主觀消息催化（營收財報／題材利多）',
  '⚠️ 計畫外衝動單（無依據追高／待檢討）'
];

const EXIT_PATTERN_OPTIONS = [
  '🎯 觸及停利目標出場',
  '🛡️ 嚴守停損點位出場',
  '⏱️ 抱滿 N 日時間到期出場',
  '⚡ 當沖尾盤平倉出場',
  '😰 盤中洗盤提早賣飛',
  '🩸 違規凹單／未設停損大賠'
];

const DEFAULT_JOURNAL_STATE = {
  totalCapital: 2000000,
  tmfHedgeLots: 0,
  openPositions: [],
  closedTrades: []
};

export default function RiskJournalVault({
  sharedPassword = '',
  onUnlockSuccess,
  regimeData = null,
  stockPriceMap = {},
  productionStrategies = []
}) {
  const [passwordInput, setPasswordInput] = useState(sharedPassword || '');
  const [activePassword, setActivePassword] = useState(sharedPassword || '');
  const [isUnlocked, setIsUnlocked] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [journal, setJournal] = useState(DEFAULT_JOURNAL_STATE);
  const [activeSubTab, setActiveSubTab] = useState('open');

  // 合併所有可用選項（動態定案策略 + 主觀操作模式）
  const availableStrategyOptions = useMemo(() => {
    const uniqueQuant = Array.from(new Set(productionStrategies));
    return [...uniqueQuant, ...SUBJECTIVE_STRATEGY_OPTIONS];
  }, [productionStrategies]);

  // 新增部位表單狀態
  const [newPos, setNewPos] = useState({
    date: new Date().toISOString().slice(0, 10),
    code: '',
    name: '',
    direction: '做多',
    qty: 1,
    entryPrice: '',
    stopLossPrice: '',
    strategy: '',
    note: ''
  });

  // 當動態定案策略清單載入或被下線移除時，確保表單預設選取有效項目
  useEffect(() => {
    if (availableStrategyOptions.length > 0) {
      setNewPos((prev) => {
        if (!prev.strategy || !availableStrategyOptions.includes(prev.strategy)) {
          return { ...prev, strategy: availableStrategyOptions[0] };
        }
        return prev;
      });
    }
  }, [availableStrategyOptions]);

  // 平倉結算視窗狀態
  const [closingItem, setClosingItem] = useState(null);
  const [closePrice, setClosePrice] = useState('');
  const [closeDate, setCloseDate] = useState(new Date().toISOString().slice(0, 10));
  const [exitPattern, setExitPattern] = useState(EXIT_PATTERN_OPTIONS[0]);
  const [closeReview, setCloseReview] = useState('');

  // 若外層策略實驗室已輸入密碼，自動嘗試解鎖本金庫
  useEffect(() => {
    if (sharedPassword && !isUnlocked) {
      handleUnlock(sharedPassword, true);
    }
  }, [sharedPassword]);

  const handleUnlock = async (pwdToTry, silent = false) => {
    const pwd = (pwdToTry || passwordInput).trim();
    if (!pwd) {
      if (!silent) setErrorMsg('請輸入策略實驗室解鎖密碼');
      return;
    }
    try {
      const savedCipher = localStorage.getItem(STORAGE_KEY);
      if (savedCipher) {
        const decrypted = await decryptVaultData(pwd, savedCipher);
        setJournal({ ...DEFAULT_JOURNAL_STATE, ...decrypted });
      } else {
        const cipherStr = await encryptVaultData(pwd, DEFAULT_JOURNAL_STATE);
        localStorage.setItem(STORAGE_KEY, cipherStr);
        setJournal(DEFAULT_JOURNAL_STATE);
      }
      setActivePassword(pwd);
      setIsUnlocked(true);
      setErrorMsg('');
      if (onUnlockSuccess) onUnlockSuccess(pwd);
    } catch (e) {
      if (!silent) setErrorMsg('❌ 密碼錯誤，無法解密部位表金庫');
    }
  };

  const saveEncryptedJournal = async (nextState) => {
    setJournal(nextState);
    if (!activePassword) return;
    const cipherStr = await encryptVaultData(activePassword, nextState);
    localStorage.setItem(STORAGE_KEY, cipherStr);
  };

  const regimeScore = regimeData?.today?.score ?? 4;
  const maxAllowedPct = regimeData?.today?.max_exposure_pct ?? (regimeScore <= 8 ? 45 : regimeScore <= 10 ? 70 : 100);
  const regimeLabel = regimeData?.today?.label ?? '🔴 系統性空頭防禦期';

  const calcFourTierLevels = (entry, direction) => {
    const p = Number(entry);
    if (!p || p <= 0) return null;
    const isLong = direction === '做多';
    const sign = isLong ? 1 : -1;
    return {
      stopLoss: +(p * (1 - sign * 0.045)).toFixed(2),
      tp1: +(p * (1 + sign * 0.05)).toFixed(2),
      tp2: +(p * (1 + sign * 0.10)).toFixed(2),
      tp3: +(p * (1 + sign * 0.18)).toFixed(2)
    };
  };

  // 新增庫存部位（將當下選取的策略字串寫入該筆紀錄快照）
  const handleAddOpenPosition = async (e) => {
    e.preventDefault();
    const ep = parseFloat(newPos.entryPrice);
    const qty = parseFloat(newPos.qty);
    if (!newPos.code || !ep || !qty) return;

    const chosenStrategy = newPos.strategy || availableStrategyOptions[0] || '未指定策略';
    const autoSl = newPos.stopLossPrice
      ? parseFloat(newPos.stopLossPrice)
      : +(ep * (newPos.direction === '做多' ? 0.955 : 1.045)).toFixed(2);

    const item = {
      id: Date.now().toString(),
      ...newPos,
      strategy: chosenStrategy,
      entryPrice: ep,
      stopLossPrice: autoSl,
      qty,
      regimeAtEntry: regimeScore,
      compliant: newPos.direction === '放空' ? true : regimeScore > 8 || true
    };
    const nextState = {
      ...journal,
      openPositions: [item, ...journal.openPositions]
    };
    await saveEncryptedJournal(nextState);
    setNewPos({
      ...newPos,
      code: '',
      name: '',
      entryPrice: '',
      stopLossPrice: '',
      note: ''
    });
  };

  // 確認平倉並保留完整歷史策略快照
  const handleConfirmClose = async () => {
    if (!closingItem || !closePrice) return;
    const cp = parseFloat(closePrice);
    const ep = closingItem.entryPrice;
    const qty = closingItem.qty;
    const isLong = closingItem.direction === '做多';
    const isFutures = closingItem.code.toUpperCase().startsWith('TX') || closingItem.code.toUpperCase().startsWith('TMF');

    let netPnl = 0;
    let retPct = 0;
    if (isFutures) {
      const pointVal = closingItem.code.toUpperCase().startsWith('TMF') ? 10 : 50;
      const pts = (isLong ? cp - ep : ep - cp) - 6;
      netPnl = Math.round(pts * pointVal * qty);
      retPct = +((pts / ep) * 100).toFixed(2);
    } else {
      const gross = (isLong ? cp - ep : ep - cp) * 1000 * qty;
      const fee = (ep + cp) * 1000 * qty * 0.0022;
      netPnl = Math.round(gross - fee);
      retPct = +(((isLong ? cp - ep : ep - cp) / ep - 0.0044) * 100).toFixed(2);
    }

    const riskPerUnit = Math.abs(ep - (closingItem.stopLossPrice || ep * 0.955));
    const oneR = isFutures
      ? riskPerUnit * (closingItem.code.toUpperCase().startsWith('TMF') ? 10 : 50) * qty
      : riskPerUnit * 1000 * qty;
    const rMultiple = oneR > 0 ? +(netPnl / oneR).toFixed(2) : 0;

    const closedRecord = {
      ...closingItem,
      closeDate,
      closePrice: cp,
      netPnl,
      retPct,
      rMultiple,
      exitPattern,
      closeReview
    };

    const nextState = {
      ...journal,
      openPositions: journal.openPositions.filter((p) => p.id !== closingItem.id),
      closedTrades: [closedRecord, ...journal.closedTrades]
    };
    await saveEncryptedJournal(nextState);
    setClosingItem(null);
    setClosePrice('');
    setCloseReview('');
  };

  const handleExportEncryptedBackup = () => {
    const raw = localStorage.getItem(STORAGE_KEY) || '{}';
    const blob = new Blob([raw], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `risk_journal_vault_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const analytics = useMemo(() => {
    const sortedClosed = [...journal.closedTrades].sort((a, b) =>
      (a.closeDate || '').localeCompare(b.closeDate || '')
    );
    let cumPnl = 0;
    let peak = 0;
    const equityCurve = sortedClosed.map((t, idx) => {
      cumPnl += t.netPnl || 0;
      if (cumPnl > peak) peak = cumPnl;
      const dd = cumPnl - peak;
      return {
        idx: idx + 1,
        date: t.closeDate,
        label: `${t.closeDate} (${t.code})`,
        cumPnl,
        drawdown: dd,
        pnl: t.netPnl
      };
    });

    const totalClosed = sortedClosed.length;
    const wins = sortedClosed.filter((t) => t.netPnl > 0);
    const winRate = totalClosed > 0 ? +((wins.length / totalClosed) * 100).toFixed(1) : 0;
    const avgR =
      totalClosed > 0
        ? +(sortedClosed.reduce((acc, t) => acc + (t.rMultiple || 0), 0) / totalClosed).toFixed(2)
        : 0;

    // 歷史所有使用過的策略（即使該策略已從策略實驗室下線，依然完整保留統計）
    const byStrategy = {};
    sortedClosed.forEach((t) => {
      const k = t.strategy || '未分類';
      if (!byStrategy[k]) {
        byStrategy[k] = {
          name: k,
          count: 0,
          wins: 0,
          pnl: 0,
          rSum: 0,
          isRetired: k.startsWith('🤖') && !productionStrategies.includes(k)
        };
      }
      byStrategy[k].count += 1;
      if (t.netPnl > 0) byStrategy[k].wins += 1;
      byStrategy[k].pnl += t.netPnl || 0;
      byStrategy[k].rSum += t.rMultiple || 0;
    });
    const strategyStats = Object.values(byStrategy).sort((a, b) => b.pnl - a.pnl);

    const byExit = {};
    sortedClosed.forEach((t) => {
      const k = t.exitPattern || '未標記';
      if (!byExit[k]) {
        byExit[k] = { name: k, count: 0, wins: 0, pnl: 0 };
      }
      byExit[k].count += 1;
      if (t.netPnl > 0) byExit[k].wins += 1;
      byExit[k].pnl += t.netPnl || 0;
    });
    const exitStats = Object.values(byExit).sort((a, b) => b.pnl - a.pnl);

    const longStockValue = journal.openPositions
      .filter((p) => p.direction === '做多' && !p.code.toUpperCase().startsWith('T'))
      .reduce((acc, p) => {
        const curPrice = stockPriceMap[p.code]?.close || p.entryPrice;
        return acc + curPrice * 1000 * p.qty;
      }, 0);

    const cap = Number(journal.totalCapital) || 2000000;
    const grossLongPct = +((longStockValue / cap) * 100).toFixed(1);
    const hedgeValue = (Number(journal.tmfHedgeLots) || 0) * 220000;
    const netExposurePct = +(((longStockValue - hedgeValue) / cap) * 100).toFixed(1);

    const maxAllowedValue = cap * (maxAllowedPct / 100);
    const excessValue = Math.max(0, longStockValue - hedgeValue - maxAllowedValue);
    const suggestedExtraTmf = Math.ceil(excessValue / 220000);

    return {
      equityCurve,
      cumPnl,
      winRate,
      avgR,
      totalClosed,
      strategyStats,
      exitStats,
      longStockValue,
      grossLongPct,
      netExposurePct,
      suggestedExtraTmf
    };
  }, [journal, stockPriceMap, maxAllowedPct, productionStrategies]);

  if (!isUnlocked) {
    return (
      <div className="max-w-md mx-auto my-12 p-6 bg-slate-900/90 border border-amber-500/40 rounded-2xl shadow-2xl text-center">
        <div className="text-4xl mb-3">🛡️🔐</div>
        <h2 className="text-xl font-bold text-amber-300 mb-2">
          部位表（AES-256 加密鎖定）
        </h2>
        <p className="text-xs text-slate-400 mb-5 leading-relaxed">
          此頁面包含您的真實資金淨值、庫存部位、微台指對沖口數與操作模式歸因，所有資料皆以密碼在本地端加密儲存。請輸入與「策略實驗室」相同之金庫密碼解鎖：
        </p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleUnlock();
          }}
          className="space-y-3"
        >
          <input
            type="password"
            value={passwordInput}
            onChange={(e) => setPasswordInput(e.target.value)}
            placeholder="輸入您的金庫密碼..."
            className="w-full px-4 py-2.5 bg-slate-950 border border-slate-700 rounded-xl text-slate-100 focus:outline-none focus:border-amber-400 text-center"
          />
          {errorMsg && <div className="text-xs text-rose-400">{errorMsg}</div>}
          <button
            type="submit"
            className="w-full py-2.5 bg-gradient-to-r from-amber-500 to-orange-600 hover:from-amber-400 hover:to-orange-500 text-slate-950 font-bold rounded-xl transition"
          >
            🔓 解鎖私人部位表
          </button>
        </form>
      </div>
    );
  }

  const uniqueQuantList = Array.from(new Set(productionStrategies));

  return (
    <div className="space-y-6">
      {/* 頂部安全鎖定列與資金設定 */}
      <div className="flex flex-wrap items-center justify-between gap-3 p-4 bg-slate-900/80 border border-slate-800 rounded-2xl">
        <div className="flex items-center gap-3">
          <span className="px-2.5 py-1 text-xs font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 rounded-lg">
            🔓 AES-256 本地加密已解鎖
          </span>
          <div className="flex items-center gap-2 text-xs text-slate-300">
            <span>總資金(元):</span>
            <input
              type="number"
              step="100000"
              value={journal.totalCapital}
              onChange={(e) =>
                saveEncryptedJournal({ ...journal, totalCapital: Number(e.target.value) || 0 })
              }
              className="w-28 px-2 py-1 bg-slate-950 border border-slate-700 rounded text-amber-300 font-mono"
            />
            <span className="ml-2">已空微台避險(口):</span>
            <input
              type="number"
              min="0"
              value={journal.tmfHedgeLots}
              onChange={(e) =>
                saveEncryptedJournal({ ...journal, tmfHedgeLots: Number(e.target.value) || 0 })
              }
              className="w-16 px-2 py-1 bg-slate-950 border border-slate-700 rounded text-cyan-300 font-mono"
            />
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={handleExportEncryptedBackup}
            className="px-3 py-1.5 text-xs bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg border border-slate-700"
          >
            💾 匯出加密備份
          </button>
          <button
            onClick={() => {
              setIsUnlocked(false);
              setActivePassword('');
            }}
            className="px-3 py-1.5 text-xs bg-rose-950/60 hover:bg-rose-900/60 text-rose-300 rounded-lg border border-rose-800/50"
          >
            🔒 立即上鎖
          </button>
        </div>
      </div>

      {/* 四大核心風控與戰績 KPI 卡片 */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-4 bg-slate-900/90 border border-slate-800 rounded-2xl">
          <div className="text-xs text-slate-400">今日大盤體制與建議上限</div>
          <div className="text-2xl font-extrabold text-amber-400 mt-1">
            {regimeScore} / 16 分（上限 {maxAllowedPct}%）
          </div>
          <div className="text-xs text-slate-300 mt-1">{regimeLabel}</div>
        </div>

        <div className="p-4 bg-slate-900/90 border border-slate-800 rounded-2xl">
          <div className="text-xs text-slate-400">現貨多單水位 vs 淨曝險</div>
          <div className="text-2xl font-extrabold text-cyan-300 mt-1">
            {analytics.grossLongPct}% <span className="text-sm text-slate-400">/ 淨 {analytics.netExposurePct}%</span>
          </div>
          <div className="text-xs mt-1">
            {analytics.suggestedExtraTmf > 0 ? (
              <span className="text-rose-400 font-semibold">
                ⚠️ 超標！建議加空 {analytics.suggestedExtraTmf} 口微台指(TMF)對沖
              </span>
            ) : (
              <span className="text-emerald-400">✅ 淨曝險符合目前大盤體制風控上限</span>
            )}
          </div>
        </div>

        <div className="p-4 bg-slate-900/90 border border-slate-800 rounded-2xl">
          <div className="text-xs text-slate-400">累計實盤已實現淨損益</div>
          <div
            className={`text-2xl font-extrabold mt-1 ${
              analytics.cumPnl >= 0 ? 'text-rose-400' : 'text-emerald-400'
            }`}
          >
            {analytics.cumPnl >= 0 ? '+' : ''}
            {analytics.cumPnl.toLocaleString()} 元
          </div>
          <div className="text-xs text-slate-400 mt-1">
            累計平倉 {analytics.totalClosed} 筆交易
          </div>
        </div>

        <div className="p-4 bg-slate-900/90 border border-slate-800 rounded-2xl">
          <div className="text-xs text-slate-400">實盤勝率與平均 R 倍數</div>
          <div className="text-2xl font-extrabold text-purple-300 mt-1">
            {analytics.winRate}% <span className="text-sm text-slate-400">/ {analytics.avgR} R</span>
          </div>
          <div className="text-xs text-slate-400 mt-1">
            {analytics.avgR >= 0.4 ? '🔥 正期望值穩定推進中' : '📊 持續累積樣本與紀律覆盤'}
          </div>
        </div>
      </div>

      {/* 子分頁切換 */}
      <div className="flex gap-2 border-b border-slate-800 pb-2">
        {[
          { id: 'open', label: `📦 庫存部位 (${journal.openPositions.length})` },
          { id: 'overview', label: '📈 損益折線圖與操作模式歸因' },
          { id: 'closed', label: `🧾 歷史平倉覆盤日誌 (${journal.closedTrades.length})` }
        ].map((tab) => (
          <button
            key={tab.id}
            onClick={() => setActiveSubTab(tab.id)}
            className={`px-4 py-2 text-xs font-bold rounded-xl transition ${
              activeSubTab === tab.id
                ? 'bg-amber-500 text-slate-950'
                : 'bg-slate-900 text-slate-400 hover:text-slate-200'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* ==================================================================== */}
      {/* 分頁 A（最前面）：庫存部位與四段式風控監控表                           */}
      {/* ==================================================================== */}
      {activeSubTab === 'open' && (
        <div className="space-y-5">
          <form
            onSubmit={handleAddOpenPosition}
            className="p-4 bg-slate-900/90 border border-slate-800 rounded-2xl grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2.5 text-xs"
          >
            <input
              type="date"
              value={newPos.date}
              onChange={(e) => setNewPos({ ...newPos, date: e.target.value })}
              className="px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-slate-200"
            />
            <input
              type="text"
              placeholder="代號 (如 2330 / TMF)"
              value={newPos.code}
              onChange={(e) => setNewPos({ ...newPos, code: e.target.value.trim() })}
              className="px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-slate-200"
              required
            />
            <select
              value={newPos.direction}
              onChange={(e) => setNewPos({ ...newPos, direction: e.target.value })}
              className="px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-slate-200"
            >
              <option value="做多">做多</option>
              <option value="放空">放空</option>
            </select>
            <input
              type="number"
              step="0.5"
              placeholder="張數/口數"
              value={newPos.qty}
              onChange={(e) => setNewPos({ ...newPos, qty: e.target.value })}
              className="px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-slate-200"
              required
            />
            <input
              type="number"
              step="0.01"
              placeholder="進場均價"
              value={newPos.entryPrice}
              onChange={(e) => setNewPos({ ...newPos, entryPrice: e.target.value })}
              className="px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-slate-200"
              required
            />
            <input
              type="number"
              step="0.01"
              placeholder="停損價(空=自動-4.5%)"
              value={newPos.stopLossPrice}
              onChange={(e) => setNewPos({ ...newPos, stopLossPrice: e.target.value })}
              className="px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-slate-200"
            />
            <select
              value={newPos.strategy}
              onChange={(e) => setNewPos({ ...newPos, strategy: e.target.value })}
              className="col-span-2 px-2.5 py-2 bg-slate-950 border border-slate-700 rounded-lg text-amber-300"
            >
              <optgroup
                label={
                  uniqueQuantList.length > 0
                    ? `🏆 策略實驗室已定案主力 (${uniqueQuantList.length} 支)`
                    : '🏆 策略實驗室定案主力（請先於策略實驗室定案）'
                }
              >
                {uniqueQuantList.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </optgroup>
              <optgroup label="🧠 主觀判斷與紀律分類">
                {SUBJECTIVE_STRATEGY_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </optgroup>
            </select>
            <button
              type="submit"
              className="col-span-2 sm:col-span-4 lg:col-span-8 py-2 bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold rounded-lg transition"
            >
              ➕ 登錄庫存部位（自動紀錄當時大盤體制 {regimeScore}/16 分）
            </button>
          </form>

          <div className="overflow-x-auto bg-slate-900/90 border border-slate-800 rounded-2xl">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="p-3">進場日 / 體制</th>
                  <th className="p-3">標的 / 方向</th>
                  <th className="p-3">進場價 / 現價</th>
                  <th className="p-3">硬停損 (-4.5%)</th>
                  <th className="p-3">四段式停利目標 (+5% / +10% / +18%)</th>
                  <th className="p-3">進場操作模式（歷史快照）</th>
                  <th className="p-3 text-right">操作</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {journal.openPositions.length === 0 ? (
                  <tr>
                    <td colSpan="7" className="p-6 text-center text-slate-500">
                      目前無庫存部位
                    </td>
                  </tr>
                ) : (
                  journal.openPositions.map((p) => {
                    const levels = calcFourTierLevels(p.entryPrice, p.direction);
                    const live = stockPriceMap[p.code]?.close;
                    const isRetired =
                      p.strategy?.startsWith('🤖') && !uniqueQuantList.includes(p.strategy);
                    return (
                      <tr key={p.id} className="hover:bg-slate-800/40">
                        <td className="p-3 font-mono">
                          <div>{p.date}</div>
                          <div className="text-[11px] text-amber-400">體制 {p.regimeAtEntry}/16</div>
                        </td>
                        <td className="p-3 font-bold">
                          <span className="text-slate-100">{p.code}</span>{' '}
                          <span
                            className={`px-1.5 py-0.5 rounded text-[11px] ${
                              p.direction === '做多'
                                ? 'bg-rose-500/20 text-rose-300'
                                : 'bg-emerald-500/20 text-emerald-300'
                            }`}
                          >
                            {p.direction} {p.qty}
                          </span>
                        </td>
                        <td className="p-3 font-mono">
                          <div>成本: {p.entryPrice}</div>
                          {live && <div className="text-cyan-300">現價: {live}</div>}
                        </td>
                        <td className="p-3 font-mono text-emerald-400 font-bold">
                          {p.stopLossPrice || levels?.stopLoss}
                        </td>
                        <td className="p-3 font-mono text-rose-300">
                          {levels ? `${levels.tp1} / ${levels.tp2} / ${levels.tp3}` : '-'}
                        </td>
                        <td className="p-3 text-slate-300">
                          <span>{p.strategy}</span>
                          {isRetired && (
                            <span className="ml-1.5 px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700 text-[10px]">
                              已下線封存
                            </span>
                          )}
                        </td>
                        <td className="p-3 text-right">
                          <button
                            onClick={() => {
                              setClosingItem(p);
                              setClosePrice(live || p.entryPrice);
                            }}
                            className="px-3 py-1 bg-cyan-600 hover:bg-cyan-500 text-white font-bold rounded-lg"
                          >
                            平倉覆盤
                          </button>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ==================================================================== */}
      {/* 分頁 B：損益折線圖與操作模式歸因統計                                 */}
      {/* ==================================================================== */}
      {activeSubTab === 'overview' && (
        <div className="space-y-6">
          <div className="p-5 bg-slate-900/90 border border-slate-800 rounded-2xl">
            <h3 className="text-sm font-bold text-slate-200 mb-4">
              📈 實盤累計淨損益走勢與最大回撤水下圖（Equity & Drawdown Curve）
            </h3>
            {analytics.equityCurve.length === 0 ? (
              <div className="h-56 flex items-center justify-center text-xs text-slate-500">
                尚無已平倉交易紀錄，請至「庫存部位」新增並完成首筆平倉即可自動繪製折線圖。
              </div>
            ) : (
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={analytics.equityCurve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="date" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }}
                    />
                    <ReferenceLine y={0} stroke="#475569" />
                    <Area
                      type="monotone"
                      dataKey="drawdown"
                      name="回撤金額(元)"
                      fill="#f43f5e33"
                      stroke="#f43f5e"
                    />
                    <Line
                      type="monotone"
                      dataKey="cumPnl"
                      name="累計淨損益(元)"
                      stroke="#fbbf24"
                      strokeWidth={2.5}
                      dot={{ r: 3 }}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="p-5 bg-slate-900/90 border border-slate-800 rounded-2xl">
              <h3 className="text-sm font-bold text-amber-300 mb-3">
                🏆 進場操作模式歸因（量化策略 vs 主觀研究／消息哪種最賺？）
              </h3>
              {analytics.strategyStats.length === 0 ? (
                <p className="text-xs text-slate-500">累積平倉紀錄後自動統計各操作模式真實勝率與期望值。</p>
              ) : (
                <div className="space-y-2.5">
                  {analytics.strategyStats.map((s) => (
                    <div
                      key={s.name}
                      className="p-3 bg-slate-950/80 border border-slate-800 rounded-xl flex items-center justify-between text-xs"
                    >
                      <div>
                        <div className="font-bold text-slate-200 flex items-center gap-1.5">
                          <span>{s.name}</span>
                          {s.isRetired && (
                            <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700 text-[10px]">
                              已下線
                            </span>
                          )}
                        </div>
                        <div className="text-slate-400 mt-0.5">
                          {s.count} 筆｜勝率 {((s.wins / s.count) * 100).toFixed(0)}%｜均 R：
                          {(s.rSum / s.count).toFixed(2)}R
                        </div>
                      </div>
                      <div
                        className={`font-mono font-bold text-sm ${
                          s.pnl >= 0 ? 'text-rose-400' : 'text-emerald-400'
                        }`}
                      >
                        {s.pnl >= 0 ? '+' : ''}
                        {s.pnl.toLocaleString()}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="p-5 bg-slate-900/90 border border-slate-800 rounded-2xl">
              <h3 className="text-sm font-bold text-cyan-300 mb-3">
                🧠 出場操作模式診斷（抓出紀律執行與漏財洞）
              </h3>
              {analytics.exitStats.length === 0 ? (
                <p className="text-xs text-slate-500">平倉時標記出場原因，自動診斷賣飛或凹單影響金額。</p>
              ) : (
                <div className="space-y-2.5">
                  {analytics.exitStats.map((e) => (
                    <div
                      key={e.name}
                      className="p-3 bg-slate-950/80 border border-slate-800 rounded-xl flex items-center justify-between text-xs"
                    >
                      <div>
                        <div className="font-bold text-slate-200">{e.name}</div>
                        <div className="text-slate-400 mt-0.5">
                          觸發 {e.count} 次｜勝率 {((e.wins / e.count) * 100).toFixed(0)}%
                        </div>
                      </div>
                      <div
                        className={`font-mono font-bold text-sm ${
                          e.pnl >= 0 ? 'text-rose-400' : 'text-emerald-400'
                        }`}
                      >
                        {e.pnl >= 0 ? '+' : ''}
                        {e.pnl.toLocaleString()}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ==================================================================== */}
      {/* 分頁 C：歷史已平倉覆盤日誌（完整保留當時策略快照）                   */}
      {/* ==================================================================== */}
      {activeSubTab === 'closed' && (
        <div className="overflow-x-auto bg-slate-900/90 border border-slate-800 rounded-2xl">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
              <tr>
                <th className="p-3">平倉日</th>
                <th className="p-3">標的 / 方向</th>
                <th className="p-3">進場 ➔ 出場</th>
                <th className="p-3">淨損益 / R倍數</th>
                <th className="p-3">進場操作模式（歷史快照）</th>
                <th className="p-3">出場操作模式歸因</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {journal.closedTrades.length === 0 ? (
                <tr>
                  <td colSpan="6" className="p-6 text-center text-slate-500">
                    尚無歷史平倉覆盤紀錄
                  </td>
                </tr>
              ) : (
                journal.closedTrades.map((t) => {
                  const isRetired =
                    t.strategy?.startsWith('🤖') && !uniqueQuantList.includes(t.strategy);
                  return (
                    <tr key={t.id} className="hover:bg-slate-800/40">
                      <td className="p-3 font-mono text-slate-300">{t.closeDate}</td>
                      <td className="p-3 font-bold text-slate-100">
                        {t.code} ({t.direction} {t.qty})
                      </td>
                      <td className="p-3 font-mono text-slate-300">
                        {t.entryPrice} ➔ {t.closePrice} ({t.retPct >= 0 ? '+' : ''}
                        {t.retPct}%)
                      </td>
                      <td
                        className={`p-3 font-mono font-bold ${
                          t.netPnl >= 0 ? 'text-rose-400' : 'text-emerald-400'
                        }`}
                      >
                        {t.netPnl >= 0 ? '+' : ''}
                        {t.netPnl.toLocaleString()} 元 ({t.rMultiple >= 0 ? '+' : ''}
                        {t.rMultiple}R)
                      </td>
                      <td className="p-3 text-amber-300">
                        <span>{t.strategy}</span>
                        {isRetired && (
                          <span className="ml-1.5 px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700 text-[10px]">
                            已下線
                          </span>
                        )}
                      </td>
                      <td className="p-3 text-cyan-300">{t.exitPattern}</td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      )}

      {/* 平倉覆盤彈窗 */}
      {closingItem && (
        <div className="fixed inset-0 bg-black/75 flex items-center justify-center z-50 p-4">
          <div className="max-w-md w-full p-6 bg-slate-900 border border-cyan-500/40 rounded-2xl space-y-4">
            <h3 className="text-base font-bold text-cyan-300">
              🧾 平倉結算與操作模式歸因：{closingItem.code} ({closingItem.direction})
            </h3>
            <div className="space-y-3 text-xs">
              <div>
                <label className="text-slate-400 block mb-1">平倉日期</label>
                <input
                  type="date"
                  value={closeDate}
                  onChange={(e) => setCloseDate(e.target.value)}
                  className="w-full px-3 py-2 bg-slate-950 border border-slate-700 rounded-lg text-slate-100"
                />
              </div>
              <div>
                <label className="text-slate-400 block mb-1">
                  實際平倉成交價（進場成本：{closingItem.entryPrice}）
                </label>
                <input
                  type="number"
                  step="0.01"
                  value={closePrice}
                  onChange={(e) => setClosePrice(e.target.value)}
                  className="w-full px-3 py-2 bg-slate-950 border border-slate-700 rounded-lg text-slate-100"
                />
              </div>
              <div>
                <label className="text-slate-400 block mb-1">出場操作模式歸因（誠實紀錄紀律）</label>
                <select
                  value={exitPattern}
                  onChange={(e) => setExitPattern(e.target.value)}
                  className="w-full px-3 py-2 bg-slate-950 border border-slate-700 rounded-lg text-amber-300"
                >
                  {EXIT_PATTERN_OPTIONS.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-slate-400 block mb-1">覆盤筆記（選填）</label>
                <input
                  type="text"
                  placeholder="例如：嚴守紀律抱滿5日出場 / 盤中洗盤提早賣飛..."
                  value={closeReview}
                  onChange={(e) => setCloseReview(e.target.value)}
                  className="w-full px-3 py-2 bg-slate-950 border border-slate-700 rounded-lg text-slate-100"
                />
              </div>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                onClick={() => setClosingItem(null)}
                className="px-4 py-2 text-xs bg-slate-800 text-slate-300 rounded-lg"
              >
                取消
              </button>
              <button
                onClick={handleConfirmClose}
                className="px-4 py-2 text-xs bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold rounded-lg"
              >
                ✅ 確認平倉並寫入加密日誌
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
