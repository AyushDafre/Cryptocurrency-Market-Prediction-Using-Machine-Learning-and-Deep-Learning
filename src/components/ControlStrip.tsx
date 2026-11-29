import { Download } from 'lucide-react';
import type { AssetDefinition, BacktestPoint } from '../types';
import { exportBacktestCsv, formatPct, formatPrice } from '../utils/format';

interface ControlStripProps {
  assets: AssetDefinition[];
  selectedSymbol: string;
  onSelectAsset: (asset: AssetDefinition) => void;
  days: number;
  onDaysChange: (days: number) => void;
  windowSize: number;
  onWindowSizeChange: (w: number) => void;
  contamination: number;
  onContaminationChange: (c: number) => void;
  backtestRows: BacktestPoint[];
}

const DAY_OPTIONS = [180, 365, 540, 730];
const WINDOW_OPTIONS = [7, 10, 14, 21];
const CONTAMINATION_OPTIONS = [
  { label: '2%', value: 0.02 },
  { label: '4%', value: 0.04 },
  { label: '6%', value: 0.06 },
];

export function ControlStrip({
  assets,
  selectedSymbol,
  onSelectAsset,
  days,
  onDaysChange,
  windowSize,
  onWindowSizeChange,
  contamination,
  onContaminationChange,
  backtestRows,
}: ControlStripProps) {
  return (
    <section
      aria-label="Market and model controls"
      className="border-b border-slate-800/80 bg-[#0E1525]"
    >
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-6 py-3">
        {/* Asset selector segmented buttons */}
        <div
          role="group"
          aria-label="Cryptocurrency asset selector"
          className="flex items-center gap-1 overflow-x-auto rounded-lg border border-slate-800 bg-[#0B111E] p-1"
        >
          {assets.map((asset) => {
            const active = asset.symbol === selectedSymbol;
            const change = asset.ticker24h?.priceChangePercent;
            return (
              <button
                key={asset.symbol}
                type="button"
                onClick={() => onSelectAsset(asset)}
                className={`inline-flex min-h-[36px] items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium transition-colors duration-150 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                  active
                    ? 'bg-slate-800 text-slate-50'
                    : 'text-slate-400 hover:bg-slate-800/40 hover:text-slate-200'
                }`}
              >
                <span>{asset.ticker}/USDT</span>
                {asset.ticker24h && (
                  <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                    {formatPrice(asset.ticker24h.lastPrice)}
                  </span>
                )}
                {typeof change === 'number' && Number.isFinite(change) && (
                  <span
                    className={`font-mono text-[11px] tabular-nums ${
                      change >= 0 ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {formatPct(change)}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {/* Pipeline parameters & export */}
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2">
            <label
              htmlFor="lookback-select"
              className="text-xs font-medium text-slate-400 whitespace-nowrap shrink-0"
            >
              Lookback
            </label>
            <select
              id="lookback-select"
              value={days}
              onChange={(e) => onDaysChange(Number(e.target.value))}
              className="min-h-[38px] rounded-md border border-slate-800 bg-[#0B111E] px-2.5 py-1.5 font-mono text-xs text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            >
              {DAY_OPTIONS.map((d) => (
                <option key={d} value={d}>
                  {d} days
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <label
              htmlFor="window-select"
              className="text-xs font-medium text-slate-400 whitespace-nowrap shrink-0"
            >
              Sequence
            </label>
            <select
              id="window-select"
              value={windowSize}
              onChange={(e) => onWindowSizeChange(Number(e.target.value))}
              className="min-h-[38px] rounded-md border border-slate-800 bg-[#0B111E] px-2.5 py-1.5 font-mono text-xs text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            >
              {WINDOW_OPTIONS.map((w) => (
                <option key={w} value={w}>
                  {w}d window
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <label
              htmlFor="contamination-select"
              className="text-xs font-medium text-slate-400 whitespace-nowrap shrink-0"
            >
              Anomaly Rate
            </label>
            <select
              id="contamination-select"
              value={contamination}
              onChange={(e) => onContaminationChange(Number(e.target.value))}
              className="min-h-[38px] rounded-md border border-slate-800 bg-[#0B111E] px-2.5 py-1.5 font-mono text-xs text-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            >
              {CONTAMINATION_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            disabled={backtestRows.length === 0}
            onClick={() => exportBacktestCsv(selectedSymbol, backtestRows)}
            className="inline-flex min-h-[38px] items-center gap-1.5 rounded-md border border-slate-700/80 bg-[#111827] px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-slate-600 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Export CSV</span>
          </button>
        </div>
      </div>
    </section>
  );
}
