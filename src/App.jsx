import React, { useState, useEffect, useMemo } from "react";
import {
  Activity,
  BarChart2,
  Briefcase,
  Calendar,
  ChevronDown,
  ChevronUp,
  Cpu,
  DollarSign,
  ExternalLink,
  Filter,
  FlaskConical,
  Layers,
  Lock,
  Search,
  ShieldCheck,
  Sparkles,
  TrendingDown,
  TrendingUp,
  Unlock,
  Award,
  Star,
} from "lucide-react";

const TABS = [
  { id: "overview", label: "首頁大盤總覽", icon: Activity },
  { id: "chip", label: "籌碼篩選", icon: Filter },
  { id: "inst", label: "法人買賣超", icon: Briefcase },
  { id: "monthly_rank", label: "當月漲跌幅排行", icon: Calendar },
  { id: "tech", label: "技術突破", icon: TrendingUp },
  { id: "revenue", label: "單月營收", icon: DollarSign },
  { id: "alpha_lab", label: "🔒 策略實驗室", icon: FlaskConical },
];

async function decryptVault(vaultObj, password) {
  const enc = new TextEncoder();
  const dec = new TextDecoder();

  const b64ToBytes = (b64) => {
    const bin = atob(b64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return arr;
  };

  const salt = b64ToBytes(vaultObj.salt);
  const iv = b64ToBytes(vaultObj.iv);
  const ciphertext = b64ToBytes(vaultObj.ciphertext);
  const iterations = vaultObj.iterations || 200000;

  const keyMaterial = await window.crypto.subtle.importKey(
    "raw",
    enc.encode(password),
    { name: "PBKDF2" },
    false,
    ["deriveKey"]
  );

  const aesKey = await window.crypto.subtle.deriveKey(
    {
      name: "PBKDF2",
      salt,
      iterations,
      hash: "SHA-256",
    },
    keyMaterial,
    { name: "AES-GCM", length: 256 },
    false,
    ["decrypt"]
  );

  const plainBuffer = await window.crypto.subtle.decrypt(
    { name: "AES-GCM", iv },
    aesKey,
    ciphertext
  );

  return JSON.parse(dec.decode(plainBuffer));
}

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [marketData, setMarketData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [searchQuery, setSearchQuery] = useState("");
  const [chipFilter, setChipFilter] = useState("all");
  const [revFilter, setRevFilter] = useState("all");

  // AES-256 策略實驗室狀態
  const [vaultEncrypted, setVaultEncrypted] = useState(null);
  const [labPassword, setLabPassword] = useState("");
  const [labUnlockedData, setLabUnlockedData] = useState(null);
  const [labError, setLabError] = useState("");
  const [labUnlocking, setLabUnlocking] = useState(false);

  // 策略實驗室篩選與排序
  const [labTab, setLabTab] = useState("production");
  const [labDirFilter, setLabDirFilter] = useState("all");
  const [labSortBy, setLabSortBy] = useState("default");
  const [labSearch, setLabSearch] = useState("");
  const [expandedCards, setExpandedCards] = useState({});

  // 網頁端自訂「正式定案主力」清單（儲存於 localStorage，可一鍵切換任何策略為正式定案）
  const [customProductionMap, setCustomProductionMap] = useState(() => {
    try {
      const saved = localStorage.getItem("alpha_lab_custom_production_v1");
      return saved ? JSON.parse(saved) : {};
    } catch {
      return {};
    }
  });

  const getItemKey = (item) =>
    `${item.family_id || ""}_${item.version || ""}_${item.name || ""}_${item.date || ""}`;

  const isItemProduction = (item) => {
    const k = getItemKey(item);
    if (Object.prototype.hasOwnProperty.call(customProductionMap, k)) {
      return Boolean(customProductionMap[k]);
    }
    return item.tier === "production";
  };

  const toggleItemProduction = (item) => {
    const k = getItemKey(item);
    const current = isItemProduction(item);
    const nextState = !current;
    const updated = { ...customProductionMap, [k]: nextState };
    setCustomProductionMap(updated);
    try {
      localStorage.setItem("alpha_lab_custom_production_v1", JSON.stringify(updated));
    } catch (e) {
      console.error("Failed to save custom production state", e);
    }
  };

  useEffect(() => {
    fetch("/chip_data.json?t=" + Date.now())
      .then((res) => res.json())
      .then((data) => {
        setMarketData(data);
        setLoading(false);
      })
      .catch(() => setLoading(false));

    fetch("/alpha_lab_vault.json?t=" + Date.now())
      .then((res) => (res.ok ? res.json() : null))
      .then((vault) => {
        if (vault && vault.ciphertext) {
          setVaultEncrypted(vault);
          const savedPwd = sessionStorage.getItem("alpha_lab_pwd");
          if (savedPwd) {
            decryptVault(vault, savedPwd)
              .then((decData) => setLabUnlockedData(decData))
              .catch(() => sessionStorage.removeItem("alpha_lab_pwd"));
          }
        }
      })
      .catch(() => {});
  }, []);

  const handleUnlockLab = async (e) => {
    e.preventDefault();
    if (!vaultEncrypted || !labPassword.trim()) return;
    setLabUnlocking(true);
    setLabError("");
    try {
      const plain = await decryptVault(vaultEncrypted, labPassword.trim());
      setLabUnlockedData(plain);
      sessionStorage.setItem("alpha_lab_pwd", labPassword.trim());
      setLabPassword("");
    } catch {
      setLabError("❌ 密碼錯誤或金庫密文驗證失敗，請重新輸入。");
    } finally {
      setLabUnlocking(false);
    }
  };

  const handleLockLab = () => {
    setLabUnlockedData(null);
    sessionStorage.removeItem("alpha_lab_pwd");
  };

  const stocks = marketData?.stocks || [];

  const filteredStocks = useMemo(() => {
    return stocks.filter((s) => {
      const matchQuery =
        !searchQuery ||
        s.c?.includes(searchQuery) ||
        s.n?.toLowerCase().includes(searchQuery.toLowerCase());
      if (!matchQuery) return false;
      if (chipFilter === "bull") return s.gs >= 3;
      if (chipFilter === "bear") return s.bs >= 1;
      if (chipFilter === "black_k") return s.bs >= 1 && s.bs <= 3;
      return true;
    });
  }, [stocks, searchQuery, chipFilter]);

  const filteredRevenueStocks = useMemo(() => {
    return stocks
      .filter((s) => s.rev && s.rev.ym)
      .filter((s) => {
        const matchQuery =
          !searchQuery ||
          s.c?.includes(searchQuery) ||
          s.n?.toLowerCase().includes(searchQuery.toLowerCase());
        if (!matchQuery) return false;
        if (revFilter === "yoy20") return (s.rev.yoy || 0) >= 20;
        if (revFilter === "double") return (s.rev.yoy || 0) > 0 && (s.rev.mom || 0) > 0;
        if (revFilter === "high") return s.rev.is_high;
        return true;
      })
      .sort((a, b) => (b.rev?.yoy || -999) - (a.rev?.yoy || -999));
  }, [stocks, searchQuery, revFilter]);

  const labExperiments = labUnlockedData?.experiments || [];
  const labLiterature = labUnlockedData?.literature_notes || [];

  const productionCount = useMemo(
    () => labExperiments.filter((x) => isItemProduction(x)).length,
    [labExperiments, customProductionMap]
  );

  const filteredLabItems = useMemo(() => {
    if (labTab === "literature") {
      return labLiterature.filter((lit) => {
        if (!labSearch) return true;
        const q = labSearch.toLowerCase();
        return (
          lit.title?.toLowerCase().includes(q) ||
          lit.core_principle?.toLowerCase().includes(q) ||
          lit.tw_application?.toLowerCase().includes(q)
        );
      });
    }

    let list = [...labExperiments];

    if (labTab === "production") {
      list = list.filter((x) => isItemProduction(x));
    } else if (labTab === "evolution") {
      list = list.filter((x) => Boolean(x.family_id));
    } else if (labTab === "passed") {
      list = list.filter((x) => isItemProduction(x) || x.tier === "passed" || x.passed === true);
    } else if (labTab === "stock") {
      list = list.filter((x) => x.type === "stock");
    } else if (labTab === "futures_swing") {
      list = list.filter((x) => x.type === "futures" && (x.hold_days || 0) >= 2);
    } else if (labTab === "futures_intraday") {
      list = list.filter((x) => x.type === "futures" && (x.hold_days || 0) <= 1);
    }

    if (labDirFilter === "long") {
      list = list.filter((x) => x.direction === "做多");
    } else if (labDirFilter === "short") {
      list = list.filter((x) => x.direction === "放空");
    }

    if (labSearch.trim()) {
      const q = labSearch.toLowerCase();
      list = list.filter(
        (x) =>
          x.name?.toLowerCase().includes(q) ||
          x.family_name?.toLowerCase().includes(q) ||
          x.condition_desc?.toLowerCase().includes(q) ||
          x.hypothesis?.toLowerCase().includes(q) ||
          x.lesson?.toLowerCase().includes(q)
      );
    }

    if (labTab === "evolution" && labSortBy === "default") {
      list.sort((a, b) => {
        const fa = a.family_id || "";
        const fb = b.family_id || "";
        if (fa !== fb) return fa.localeCompare(fb);
        return (b.version || "").localeCompare(a.version || "");
      });
    } else if (labSortBy === "sharpe") {
      list.sort((a, b) => (b.sharpe || -99) - (a.sharpe || -99));
    } else if (labSortBy === "pf") {
      list.sort((a, b) => (b.profit_factor || 0) - (a.profit_factor || 0));
    } else if (labSortBy === "win_rate") {
      list.sort((a, b) => (b.win_rate || 0) - (a.win_rate || 0));
    } else if (labSortBy === "mdd") {
      list.sort((a, b) => Math.abs(a.max_dd || 99999) - Math.abs(b.max_dd || 99999));
    } else {
      list.reverse();
    }

    return list;
  }, [labExperiments, labLiterature, labTab, labDirFilter, labSortBy, labSearch, customProductionMap]);

  const toggleCard = (idx) => {
    setExpandedCards((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-slate-950 text-slate-200 flex items-center justify-center">
        <div className="flex flex-col items-center gap-3">
          <Cpu className="w-10 h-10 text-indigo-400 animate-spin" />
          <p className="text-sm text-slate-400">正在載入台股全市場即時籌碼與量化戰情室...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 font-sans">
      {/* 頂部導覽列 */}
      <header className="sticky top-0 z-30 bg-slate-900/95 backdrop-blur border-b border-slate-800 px-4 py-3">
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-indigo-500/20 border border-indigo-500/30">
              <Layers className="w-5 h-5 text-indigo-400" />
            </div>
            <div>
              <h1 className="text-base sm:text-lg font-bold tracking-tight text-white">
                台股機構籌碼與 AI 量化戰情室
              </h1>
              <p className="text-xs text-slate-400">
                資料基準日：{marketData?.date || "載入中"} ｜ 更新時間：{marketData?.updated_at || "-"}
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1.5 overflow-x-auto pb-1 sm:pb-0">
            {TABS.map((t) => {
              const Icon = t.icon;
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => setActiveTab(t.id)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs sm:text-sm font-medium whitespace-nowrap transition-all ${
                    active
                      ? "bg-indigo-600 text-white shadow-lg shadow-indigo-500/20"
                      : "text-slate-400 hover:text-white hover:bg-slate-800"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {t.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-6 space-y-6">
        {/* 1. 首頁大盤總覽 */}
        {activeTab === "overview" && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                <p className="text-xs text-slate-400">加權指數收盤</p>
                <p className="text-2xl font-bold text-white mt-1">
                  {marketData?.taiex?.close?.toLocaleString() || "-"}
                </p>
                <p
                  className={`text-xs mt-1 font-medium ${
                    (marketData?.taiex?.chg || 0) >= 0 ? "text-rose-400" : "text-emerald-400"
                  }`}
                >
                  {(marketData?.taiex?.chg || 0) >= 0 ? "▲" : "▼"}{" "}
                  {Math.abs(marketData?.taiex?.chg || 0).toFixed(2)} 點 (
                  {marketData?.taiex?.chg_pct?.toFixed(2) || "0.00"}%)
                </p>
              </div>

              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                <p className="text-xs text-slate-400">外資現貨買賣超</p>
                <p
                  className={`text-2xl font-bold mt-1 ${
                    (marketData?.inst?.foreign || 0) >= 0 ? "text-rose-400" : "text-emerald-400"
                  }`}
                >
                  {(marketData?.inst?.foreign || 0) >= 0 ? "+" : ""}
                  {marketData?.inst?.foreign?.toFixed(1) || "0.0"} 億
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  投信：{marketData?.inst?.trust >= 0 ? "+" : ""}
                  {marketData?.inst?.trust?.toFixed(1) || "0.0"} 億
                </p>
              </div>

              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                <p className="text-xs text-slate-400">外資台指期未平倉淨額</p>
                <p
                  className={`text-2xl font-bold mt-1 ${
                    (marketData?.futures?.foreign_oi || 0) >= 0 ? "text-rose-400" : "text-emerald-400"
                  }`}
                >
                  {marketData?.futures?.foreign_oi?.toLocaleString() || "-"} 口
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  單日增減：{marketData?.futures?.foreign_oi_chg >= 0 ? "+" : ""}
                  {marketData?.futures?.foreign_oi_chg?.toLocaleString() || 0} 口
                </p>
              </div>

              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                <p className="text-xs text-slate-400">融資餘額單日變化</p>
                <p className="text-2xl font-bold text-amber-400 mt-1">
                  {(marketData?.margin?.chg || 0) >= 0 ? "+" : ""}
                  {marketData?.margin?.chg?.toFixed(1) || "0.0"} 億
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  追蹤池總檔數：{stocks.length} 檔活躍股
                </p>
              </div>
            </div>

            {marketData?.event_sniper?.length > 0 && (
              <div className="bg-rose-950/30 border border-rose-500/40 rounded-2xl p-4">
                <h2 className="text-sm font-bold text-rose-300 flex items-center gap-2 mb-3">
                  <TrendingDown className="w-4 h-4" />
                  🎯 今日盤後事件狙擊雷達觸發清單（{marketData.event_sniper.length} 檔）
                </h2>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {marketData.event_sniper.map((item, i) => (
                    <div
                      key={i}
                      className="bg-slate-900/90 border border-rose-500/30 rounded-xl p-3 text-xs space-y-1"
                    >
                      <div className="flex items-center justify-between font-bold text-white">
                        <span>
                          {item.c} {item.n}（收 {item.p} / {item.chg >= 0 ? "+" : ""}
                          {item.chg}%）
                        </span>
                        <span className="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300">
                          {item.hold_tag || "短空狙擊"}
                        </span>
                      </div>
                      <p className="text-slate-300">{item.strategy}</p>
                      <p className="text-slate-400">
                        月乖離 +{item.bias_ma20?.toFixed(1)}% ｜ 量比 {item.vr5?.toFixed(2)}x ｜ 外資{" "}
                        {item.foreign_lots?.toLocaleString()} 張
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* 2. 籌碼篩選 */}
        {activeTab === "chip" && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 bg-slate-900 border border-slate-800 p-4 rounded-2xl">
              <div className="flex flex-wrap gap-2">
                {[
                  { id: "all", label: `全部標的 (${stocks.length})` },
                  { id: "bull", label: "🔥 籌碼多頭 ≥3分" },
                  { id: "black_k", label: "📉 打黑K候選 (1~3分裂痕)" },
                  { id: "bear", label: "⚠️ 全部籌碼惡化" },
                ].map((btn) => (
                  <button
                    key={btn.id}
                    onClick={() => setChipFilter(btn.id)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                      chipFilter === btn.id
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                    }`}
                  >
                    {btn.label}
                  </button>
                ))}
              </div>
              <div className="relative w-full sm:w-64">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
                <input
                  type="text"
                  placeholder="搜尋代號或股名..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg pl-9 pr-3 py-1.5 text-xs text-white focus:outline-none focus:border-indigo-500"
                />
              </div>
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-800/70 text-slate-300 border-b border-slate-700">
                  <tr>
                    <th className="py-3 px-4">代號 / 名稱</th>
                    <th className="py-3 px-4 text-right">收盤價</th>
                    <th className="py-3 px-4 text-right">漲跌幅</th>
                    <th className="py-3 px-4 text-center">多頭分</th>
                    <th className="py-3 px-4 text-center">惡化分</th>
                    <th className="py-3 px-4 text-right">外資(張)</th>
                    <th className="py-3 px-4 text-right">投信(張)</th>
                    <th className="py-3 px-4 text-right">量比</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {filteredStocks.slice(0, 120).map((s) => (
                    <tr key={s.c} className="hover:bg-slate-800/40">
                      <td className="py-2.5 px-4 font-semibold text-white">
                        {s.c} {s.n}
                      </td>
                      <td className="py-2.5 px-4 text-right text-slate-200">{s.p}</td>
                      <td
                        className={`py-2.5 px-4 text-right font-medium ${
                          s.chg >= 0 ? "text-rose-400" : "text-emerald-400"
                        }`}
                      >
                        {s.chg >= 0 ? "+" : ""}
                        {s.chg}%
                      </td>
                      <td className="py-2.5 px-4 text-center text-rose-400 font-bold">{s.gs}</td>
                      <td className="py-2.5 px-4 text-center text-emerald-400 font-bold">{s.bs}</td>
                      <td className="py-2.5 px-4 text-right">{s.f?.toLocaleString() || 0}</td>
                      <td className="py-2.5 px-4 text-right">{s.t?.toLocaleString() || 0}</td>
                      <td className="py-2.5 px-4 text-right">{s.vr || "-"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* 3. 法人買賣超 */}
        {activeTab === "inst" && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
              <h3 className="text-sm font-bold text-rose-400 mb-3">🔥 外資買超前 25 名（張）</h3>
              <div className="space-y-2 text-xs">
                {[...stocks]
                  .sort((a, b) => (b.f || 0) - (a.f || 0))
                  .slice(0, 25)
                  .map((s, idx) => (
                    <div
                      key={s.c}
                      className="flex items-center justify-between py-1.5 border-b border-slate-800/60"
                    >
                      <span>
                        <span className="text-slate-500 mr-2">{idx + 1}.</span>
                        <strong className="text-white">
                          {s.c} {s.n}
                        </strong>
                      </span>
                      <span className="text-rose-400 font-bold">+{s.f?.toLocaleString()} 張</span>
                    </div>
                  ))}
              </div>
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
              <h3 className="text-sm font-bold text-emerald-400 mb-3">❄️ 外資賣超前 25 名（張）</h3>
              <div className="space-y-2 text-xs">
                {[...stocks]
                  .sort((a, b) => (a.f || 0) - (b.f || 0))
                  .slice(0, 25)
                  .map((s, idx) => (
                    <div
                      key={s.c}
                      className="flex items-center justify-between py-1.5 border-b border-slate-800/60"
                    >
                      <span>
                        <span className="text-slate-500 mr-2">{idx + 1}.</span>
                        <strong className="text-white">
                          {s.c} {s.n}
                        </strong>
                      </span>
                      <span className="text-emerald-400 font-bold">{s.f?.toLocaleString()} 張</span>
                    </div>
                  ))}
              </div>
            </div>
          </div>
        )}

        {/* 4. 當月漲跌幅排行 */}
        {activeTab === "monthly_rank" && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
              <h3 className="text-sm font-bold text-rose-400 mb-3">🚀 近 20 日漲幅強勢榜</h3>
              <div className="space-y-2 text-xs">
                {[...stocks]
                  .sort((a, b) => (b.r20 || -999) - (a.r20 || -999))
                  .slice(0, 25)
                  .map((s, idx) => (
                    <div
                      key={s.c}
                      className="flex items-center justify-between py-1.5 border-b border-slate-800/60"
                    >
                      <span>
                        <span className="text-slate-500 mr-2">{idx + 1}.</span>
                        <strong className="text-white">
                          {s.c} {s.n}
                        </strong>
                      </span>
                      <span className="text-rose-400 font-bold">+{s.r20?.toFixed(2)}%</span>
                    </div>
                  ))}
              </div>
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
              <h3 className="text-sm font-bold text-emerald-400 mb-3">📉 近 20 日跌幅弱勢榜</h3>
              <div className="space-y-2 text-xs">
                {[...stocks]
                  .sort((a, b) => (a.r20 || 999) - (b.r20 || 999))
                  .slice(0, 25)
                  .map((s, idx) => (
                    <div
                      key={s.c}
                      className="flex items-center justify-between py-1.5 border-b border-slate-800/60"
                    >
                      <span>
                        <span className="text-slate-500 mr-2">{idx + 1}.</span>
                        <strong className="text-white">
                          {s.c} {s.n}
                        </strong>
                      </span>
                      <span className="text-emerald-400 font-bold">{s.r20?.toFixed(2)}%</span>
                    </div>
                  ))}
              </div>
            </div>
          </div>
        )}

        {/* 5. 技術突破 */}
        {activeTab === "tech" && (
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
            <h3 className="text-sm font-bold text-indigo-400 mb-3">
              ⚡ 帶量突破 20 日高點強勢股
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
              {stocks
                .filter((s) => (s.vr || 0) >= 1.5 && (s.chg || 0) >= 2.0)
                .slice(0, 30)
                .map((s) => (
                  <div
                    key={s.c}
                    className="bg-slate-950 border border-slate-800 rounded-xl p-3 flex justify-between items-center"
                  >
                    <div>
                      <p className="font-bold text-white">
                        {s.c} {s.n}
                      </p>
                      <p className="text-slate-400 mt-0.5">量比 {s.vr}x</p>
                    </div>
                    <div className="text-right">
                      <p className="font-bold text-rose-400">+{s.chg}%</p>
                      <p className="text-slate-400 mt-0.5">收 {s.p}</p>
                    </div>
                  </div>
                ))}
            </div>
          </div>
        )}

        {/* 6. 單月營收 */}
        {activeTab === "revenue" && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 bg-slate-900 border border-slate-800 p-4 rounded-2xl">
              <div className="flex flex-wrap gap-2">
                {[
                  { id: "all", label: `全部已公告 (${filteredRevenueStocks.length})` },
                  { id: "yoy20", label: "🔥 年增 YoY ≥ 20%" },
                  { id: "double", label: "📈 營收雙成長 (YoY & MoM > 0)" },
                  { id: "high", label: "🏆 創歷史新高" },
                ].map((btn) => (
                  <button
                    key={btn.id}
                    onClick={() => setRevFilter(btn.id)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                      revFilter === btn.id
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                    }`}
                  >
                    {btn.label}
                  </button>
                ))}
              </div>
              <div className="relative w-full sm:w-64">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
                <input
                  type="text"
                  placeholder="搜尋代號或股名..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg pl-9 pr-3 py-1.5 text-xs text-white focus:outline-none focus:border-indigo-500"
                />
              </div>
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-800/70 text-slate-300 border-b border-slate-700">
                  <tr>
                    <th className="py-3 px-4">代號 / 名稱</th>
                    <th className="py-3 px-4 text-center">營收月份</th>
                    <th className="py-3 px-4 text-right">單月營收(億)</th>
                    <th className="py-3 px-4 text-right">月增 MoM</th>
                    <th className="py-3 px-4 text-right">年增 YoY</th>
                    <th className="py-3 px-4 text-center">創高標記</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {filteredRevenueStocks.slice(0, 120).map((s) => (
                    <tr key={s.c} className="hover:bg-slate-800/40">
                      <td className="py-2.5 px-4 font-semibold text-white">
                        {s.c} {s.n}
                      </td>
                      <td className="py-2.5 px-4 text-center text-slate-400">{s.rev.ym}</td>
                      <td className="py-2.5 px-4 text-right text-slate-200">{s.rev.val}</td>
                      <td
                        className={`py-2.5 px-4 text-right ${
                          (s.rev.mom || 0) >= 0 ? "text-rose-400" : "text-emerald-400"
                        }`}
                      >
                        {(s.rev.mom || 0) >= 0 ? "+" : ""}
                        {s.rev.mom?.toFixed(1)}%
                      </td>
                      <td
                        className={`py-2.5 px-4 text-right font-bold ${
                          (s.rev.yoy || 0) >= 0 ? "text-rose-400" : "text-emerald-400"
                        }`}
                      >
                        {(s.rev.yoy || 0) >= 0 ? "+" : ""}
                        {s.rev.yoy?.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-4 text-center">
                        {s.rev.is_high ? (
                          <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 font-bold">
                            🏆 歷史新高
                          </span>
                        ) : (
                          "-"
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* 7. AES-256 加密策略實驗室 */}
        {activeTab === "alpha_lab" && (
          <div className="space-y-6">
            {!labUnlockedData ? (
              <div className="max-w-md mx-auto mt-12 bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl">
                <div className="flex flex-col items-center text-center space-y-3">
                  <div className="p-3 rounded-full bg-indigo-500/20 border border-indigo-500/30">
                    <Lock className="w-7 h-7 text-indigo-400" />
                  </div>
                  <h2 className="text-lg font-bold text-white">
                    AI 量化策略研發實驗室（AES-256 加密保護）
                  </h2>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    本區儲存過去 5 年個股與台指期實測數據、核心策略演進樹與金融文獻庫。請輸入專屬密碼進行瀏覽器端本地解密。
                  </p>
                </div>

                <form onSubmit={handleUnlockLab} className="mt-5 space-y-3">
                  <input
                    type="password"
                    placeholder="請輸入實驗室解鎖密碼..."
                    value={labPassword}
                    onChange={(e) => setLabPassword(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-700 rounded-xl px-4 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-500"
                  />
                  {labError && <p className="text-xs text-rose-400">{labError}</p>}
                  <button
                    type="submit"
                    disabled={labUnlocking}
                    className="w-full bg-indigo-600 hover:bg-indigo-500 text-white font-semibold py-2.5 rounded-xl text-sm transition"
                  >
                    {labUnlocking ? "正在進行 PBKDF2-AES-256 解密..." : "🔓 解鎖策略知識庫"}
                  </button>
                </form>
              </div>
            ) : (
              <div className="space-y-6">
                {/* 頂部解鎖狀態列 */}
                <div className="bg-slate-900 border border-indigo-500/30 rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-base font-bold text-indigo-300 flex items-center gap-2">
                      <ShieldCheck className="w-5 h-5 text-emerald-400" />
                      AI 量化策略研發實驗室知識庫（AES-256 已解鎖）
                    </h2>
                    <p className="text-xs text-slate-400 mt-0.5">
                      最後更新：{labUnlockedData?.updated_at || "-"} ｜ 累計實驗：
                      {labExperiments.length} 組 ｜ 正式定案主力：{productionCount} 支 ｜ 經典論文：
                      {labLiterature.length} 篇
                    </p>
                  </div>
                  <button
                    onClick={handleLockLab}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 border border-slate-700"
                  >
                    <Lock className="w-3.5 h-3.5" />
                    立即重新上鎖
                  </button>
                </div>

                {/* 四大統計儀表板卡片 */}
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                  <div className="bg-slate-900 border border-amber-500/40 rounded-2xl p-4">
                    <p className="text-xs text-amber-300 font-medium">🏆 正式定案主力（可上線）</p>
                    <p className="text-2xl font-bold text-amber-400 mt-1">{productionCount} 支</p>
                  </div>
                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                    <p className="text-xs text-slate-400">✅ 建議上架觀察（精選池）</p>
                    <p className="text-2xl font-bold text-emerald-400 mt-1">
                      {
                        labExperiments.filter(
                          (x) => isItemProduction(x) || x.tier === "passed" || x.passed === true
                        ).length
                      }{" "}
                      組
                    </p>
                  </div>
                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                    <p className="text-xs text-slate-400">累計實驗策略總數</p>
                    <p className="text-2xl font-bold text-white mt-1">{labExperiments.length} 組</p>
                  </div>
                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
                    <p className="text-xs text-slate-400">📖 累計經典理論導讀</p>
                    <p className="text-2xl font-bold text-sky-400 mt-1">{labLiterature.length} 篇</p>
                  </div>
                </div>

                {/* 分類與篩選控制面板 */}
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 space-y-3">
                  <div className="flex flex-wrap gap-2">
                    {[
                      { id: "production", label: `🏆 正式定案主力 (${productionCount})` },
                      { id: "all", label: "全部策略" },
                      { id: "evolution", label: "🧬 核心策略演進樹" },
                      { id: "passed", label: "✅ 建議上架觀察" },
                      { id: "stock", label: "📈 個股短線/籌碼" },
                      { id: "futures_swing", label: "🌊 台指期波段" },
                      { id: "futures_intraday", label: "⚡ 台指期短線/日內" },
                      { id: "literature", label: "📖 經典理論知識庫" },
                    ].map((tab) => (
                      <button
                        key={tab.id}
                        onClick={() => setLabTab(tab.id)}
                        className={`px-3 py-1.5 rounded-xl text-xs font-semibold transition ${
                          labTab === tab.id
                            ? tab.id === "production"
                              ? "bg-amber-500 text-slate-950 shadow-lg shadow-amber-500/20"
                              : "bg-indigo-600 text-white"
                            : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                        }`}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>

                  {labTab !== "literature" && (
                    <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <span className="text-slate-400">方向：</span>
                        {[
                          { id: "all", label: "全部" },
                          { id: "long", label: "做多" },
                          { id: "short", label: "放空" },
                        ].map((d) => (
                          <button
                            key={d.id}
                            onClick={() => setLabDirFilter(d.id)}
                            className={`px-2.5 py-1 rounded-lg ${
                              labDirFilter === d.id
                                ? "bg-indigo-500/30 text-indigo-300 border border-indigo-500/40"
                                : "bg-slate-800 text-slate-400"
                            }`}
                          >
                            {d.label}
                          </button>
                        ))}

                        <span className="text-slate-400 ml-2">排序：</span>
                        <select
                          value={labSortBy}
                          onChange={(e) => setLabSortBy(e.target.value)}
                          className="bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1 text-slate-200"
                        >
                          <option value="default">預設 / 演進版本序</option>
                          <option value="sharpe">年化夏普最高</option>
                          <option value="pf">獲利因子 (PF) 最高</option>
                          <option value="win_rate">勝率最高</option>
                          <option value="mdd">MDD 最小</option>
                        </select>
                      </div>

                      <div className="relative w-full sm:w-64">
                        <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2" />
                        <input
                          type="text"
                          placeholder="搜尋假說關鍵字（如 爆量、VWAP、外資）..."
                          value={labSearch}
                          onChange={(e) => setLabSearch(e.target.value)}
                          className="w-full bg-slate-950 border border-slate-700 rounded-xl pl-9 pr-3 py-1.5 text-xs text-white focus:outline-none focus:border-indigo-500"
                        />
                      </div>
                    </div>
                  )}
                </div>

                {/* 卡片列表渲染 */}
                {labTab === "literature" ? (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {filteredLabItems.map((lit, idx) => (
                      <div
                        key={idx}
                        className="bg-slate-900 border border-slate-800 rounded-2xl p-4 space-y-2"
                      >
                        <p className="text-xs text-amber-400 font-medium">📖 {lit.date}</p>
                        <h3 className="text-sm font-bold text-white">{lit.title}</h3>
                        <p className="text-xs text-slate-300 leading-relaxed">
                          <span className="text-slate-400">核心原理：</span>
                          {lit.core_principle}
                        </p>
                        <div className="bg-sky-950/40 border border-sky-500/30 rounded-xl p-2.5 text-xs text-sky-200">
                          台股因子轉化：{lit.tw_application}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="space-y-4">
                    {filteredLabItems.length === 0 ? (
                      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 text-center text-sm text-slate-400">
                        目前篩選條件下尚無策略卡片，請切換分類或點擊卡片右上角「⭐ 設為正式定案」。
                      </div>
                    ) : (
                      filteredLabItems.map((item, idx) => {
                        const isProd = isItemProduction(item);
                        const isExpanded = Boolean(expandedCards[idx]);
                        return (
                          <div
                            key={idx}
                            className={`rounded-2xl p-5 border transition ${
                              isProd
                                ? "bg-gradient-to-br from-slate-900 via-slate-900 to-amber-950/20 border-amber-500/50 shadow-lg shadow-amber-500/5"
                                : "bg-slate-900 border-slate-800"
                            }`}
                          >
                            {/* 卡片標頭與一鍵定案切換鈕 */}
                            <div className="flex flex-wrap items-start justify-between gap-3">
                              <div className="space-y-1">
                                <div className="flex flex-wrap items-center gap-2 text-xs">
                                  <span className="px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-medium">
                                    {item.subtype || (item.type === "futures" ? "台指期策略" : "個股策略")}
                                  </span>
                                  {item.version && (
                                    <span className="px-2 py-0.5 rounded bg-purple-500/20 text-purple-300 font-bold">
                                      {item.version}
                                    </span>
                                  )}
                                  <span
                                    className={`px-2 py-0.5 rounded font-bold ${
                                      item.direction === "放空"
                                        ? "bg-emerald-500/20 text-emerald-300"
                                        : "bg-rose-500/20 text-rose-300"
                                    }`}
                                  >
                                    {item.direction}・{item.hold_label || `${item.hold_days}日`}
                                  </span>
                                  <span className="text-slate-500">{item.date}</span>
                                </div>

                                <h3 className="text-base font-bold text-white">{item.name}</h3>
                              </div>

                              <div className="flex flex-wrap items-center gap-2">
                                {/* 網頁端一鍵手動切換正式定案按鈕 */}
                                <button
                                  type="button"
                                  onClick={() => toggleItemProduction(item)}
                                  title="點擊可隨時將此策略設為「正式定案主力」或取消定案（自動記憶於本機瀏覽器）"
                                  className={`flex items-center gap-1 px-3 py-1 rounded-full text-xs font-bold transition cursor-pointer ${
                                    isProd
                                      ? "bg-amber-500 text-slate-950 hover:bg-amber-400 shadow-md shadow-amber-500/20"
                                      : "bg-slate-800 text-slate-300 hover:bg-amber-500/20 hover:text-amber-300 border border-slate-700"
                                  }`}
                                >
                                  <Award className="w-3.5 h-3.5" />
                                  {isProd ? "🏆 正式定案主力（點擊取消）" : "⭐ 設為正式定案"}
                                </button>

                                {/* 系統評分分級徽章 */}
                                {!isProd && (
                                  <>
                                    {item.tier === "passed" || item.passed ? (
                                      <span className="px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                                        ✅ 建議上架觀察 ({item.score || 4}/5)
                                      </span>
                                    ) : item.tier === "review" ? (
                                      <span className="px-2.5 py-1 rounded-full text-xs font-bold bg-sky-500/15 text-sky-300 border border-sky-500/30">
                                        🔍 待評估／可深入 ({item.score || 2}/5)
                                      </span>
                                    ) : (
                                      <span className="px-2.5 py-1 rounded-full text-xs font-bold bg-slate-700/50 text-slate-400 border border-slate-600/40">
                                        ❌ 淘汰 ({item.score || 0}/5)
                                      </span>
                                    )}
                                  </>
                                )}
                              </div>
                            </div>

                            {/* 演進改善摘要條 */}
                            {item.delta_note && (
                              <div className="mt-3 px-3 py-2 rounded-xl bg-indigo-950/40 border border-indigo-500/30 text-xs text-indigo-200">
                                📈 <strong>演進紀錄：</strong>
                                {item.delta_note}
                              </div>
                            )}

                            {/* 6 大核心量化指標網格 */}
                            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 mt-4 text-xs">
                              <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-2.5">
                                <p className="text-slate-400">實測筆數</p>
                                <p className="text-sm font-bold text-white mt-0.5">
                                  {item.trades} 筆
                                </p>
                              </div>
                              <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-2.5">
                                <p className="text-slate-400">扣成本勝率</p>
                                <p className="text-sm font-bold text-rose-400 mt-0.5">
                                  {item.win_rate}%
                                </p>
                              </div>
                              <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-2.5">
                                <p className="text-slate-400">賺賠比</p>
                                <p className="text-sm font-bold text-amber-300 mt-0.5">
                                  {item.payoff_ratio ? `${item.payoff_ratio} : 1` : "-"}
                                </p>
                              </div>
                              <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-2.5">
                                <p className="text-slate-400">單筆期望值</p>
                                <p className="text-sm font-bold text-emerald-400 mt-0.5">
                                  {item.type === "futures"
                                    ? `${(item.avg_pts || 0) >= 0 ? "+" : ""}${item.avg_pts} 點`
                                    : `${(item.avg_ret || 0) >= 0 ? "+" : ""}${item.avg_ret}%`}
                                </p>
                              </div>
                              <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-2.5">
                                <p className="text-slate-400">PF / 年化夏普</p>
                                <p className="text-sm font-bold text-sky-400 mt-0.5">
                                  {item.profit_factor} / {item.sharpe}
                                </p>
                              </div>
                              <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-2.5">
                                <p className="text-slate-400">最大回落 MDD</p>
                                <p className="text-sm font-bold text-slate-200 mt-0.5">
                                  {item.type === "futures"
                                    ? `-${Math.abs(item.max_dd || 0)} 點`
                                    : `-${Math.abs(item.max_dd || 0)}%`}
                                </p>
                              </div>
                            </div>

                            {/* 展開詳細條件與 AI 學習反思 */}
                            <div className="mt-3 pt-2 border-t border-slate-800/80 flex justify-between items-center">
                              <p className="text-xs text-slate-400 truncate max-w-2xl">
                                條件：{item.condition_desc}
                              </p>
                              <button
                                onClick={() => toggleCard(idx)}
                                className="flex items-center gap-1 text-xs text-indigo-400 hover:text-indigo-300 font-medium whitespace-nowrap"
                              >
                                {isExpanded ? (
                                  <>
                                    收合細節 <ChevronUp className="w-3.5 h-3.5" />
                                  </>
                                ) : (
                                  <>
                                    展開邏輯與反思 <ChevronDown className="w-3.5 h-3.5" />
                                  </>
                                )}
                              </button>
                            </div>

                            {isExpanded && (
                              <div className="mt-3 space-y-2 text-xs bg-slate-950/90 border border-slate-800 rounded-xl p-3.5 text-slate-300">
                                {item.cited_theory && (
                                  <p>
                                    <strong className="text-amber-300">🏛️ 理論依據：</strong>
                                    {item.cited_theory}
                                  </p>
                                )}
                                {item.hypothesis && (
                                  <p>
                                    <strong className="text-indigo-300">💡 市場微結構假說：</strong>
                                    {item.hypothesis}
                                  </p>
                                )}
                                <p>
                                  <strong className="text-slate-200">📐 完整篩選條件：</strong>
                                  {item.condition_desc}
                                </p>
                                {item.param_rationale && (
                                  <p>
                                    <strong className="text-slate-200">⚖️ 參數設定依據：</strong>
                                    {item.param_rationale}
                                  </p>
                                )}
                                {item.robustness && (
                                  <p>
                                    <strong className="text-emerald-300">🛡️ 穩健度與成本檢驗：</strong>
                                    {item.robustness}
                                  </p>
                                )}
                                {item.lesson && (
                                  <p className="text-sky-200 bg-sky-950/30 border border-sky-500/20 p-2 rounded-lg">
                                    <strong>🧠 研究員學習筆記：</strong>
                                    {item.lesson}
                                  </p>
                                )}
                              </div>
                            )}
                          </div>
                        );
                      })
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
