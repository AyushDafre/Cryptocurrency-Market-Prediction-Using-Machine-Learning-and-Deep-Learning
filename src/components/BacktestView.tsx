import { useMemo, useState } from 'react';
import type { Data } from 'plotly.js-dist-min';
import type { TrainingResult } from '../types';
import { formatPrice } from '../utils/format';
import { PlotlyChart } from './PlotlyChart';

interface BacktestViewProps {
  training: TrainingResult | null;
  testRatio: number;
  onTestRatioChange: (v: number) => void;
  epochs: number;
  onEpochsChange: (v: number) => void;
  xgbTrees: number;
  onXgbTreesChange: (v: number) => void;
  isTraining: boolean;
  onRetrain: () => void;
}

export function BacktestView({
  training,
  testRatio,
  onTestRatioChange,
  epochs,
  onEpochsChange,
  xgbTrees,
  onXgbTreesChange,
  isTraining,
  onRetrain,
}: BacktestViewProps) {
  const [onlyAnomalies, setOnlyAnomalies] = useState(false);
  const [dateSearch, setDateSearch] = useState('');

  const filteredBacktest = useMemo(() => {
    if (!training) return [];
    return [...training.backtest]
      .reverse()
      .filter((row) => {
        if (onlyAnomalies && row.is_anomaly !== 1) return false;
        if (dateSearch.trim() && !row.date.includes(dateSearch.trim())) return false;
        return true;
      });
  }, [training, onlyAnomalies, dateSearch]);

  if (!training) {
    return (
      <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-8 text-center text-sm text-slate-400">
        Train models to inspect chronological backtest residuals and hyperparameters.
      </div>
    );
  }

  const { backtest, splitSummary } = training;
  const dates = backtest.map((b) => b.date);

  const residualData: Data[] = [
    {
      x: dates,
      y: backtest.map((b) => Number((b.actual - b.xgboost).toFixed(2))),
      type: 'scatter',
      mode: 'lines',
      name: 'XGBoost Residual',
      line: { color: '#38BDF8', width: 1.5 },
    },
    {
      x: dates,
      y: backtest.map((b) => Number((b.actual - b.lstm).toFixed(2))),
      type: 'scatter',
      mode: 'lines',
      name: 'LSTM Residual',
      line: { color: '#F59E0B', width: 1.5 },
    },
    {
      x: dates,
      y: backtest.map((b) => Number((b.actual - b.gru).toFixed(2))),
      type: 'scatter',
      mode: 'lines',
      name: 'GRU Residual',
      line: { color: '#22C55E', width: 1.5 },
    },
  ];

  const actualVals = backtest.map((b) => b.actual);
  const minPrice = Math.min(...actualVals);
  const maxPrice = Math.max(...actualVals);

  const parityData: Data[] = [
    {
      x: [minPrice, maxPrice],
      y: [minPrice, maxPrice],
      type: 'scatter',
      mode: 'lines',
      name: 'Perfect Fit (y = x)',
      line: { color: '#64748B', width: 1.5, dash: 'dash' },
    },
    {
      x: actualVals,
      y: backtest.map((b) => b.xgboost),
      type: 'scatter',
      mode: 'markers',
      name: 'XGBoost',
      marker: { color: '#38BDF8', size: 6, opacity: 0.75 },
    },
    {
      x: actualVals,
      y: backtest.map((b) => b.lstm),
      type: 'scatter',
      mode: 'markers',
      name: 'LSTM',
      marker: { color: '#F59E0B', size: 6, opacity: 0.75 },
    },
    {
      x: actualVals,
      y: backtest.map((b) => b.gru),
      type: 'scatter',
      mode: 'markers',
      name: 'GRU',
      marker: { color: '#22C55E', size: 6, opacity: 0.75 },
    },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-50">
          Model Backtest &amp; Hyperparameter Tuning
        </h1>
        <p className="mt-1 text-xs text-slate-400">
          Chronological train/test split with MinMaxScaler fit exclusively on training observations (zero data leakage)
        </p>
      </div>

      {/* Hyperparameter & Split Architecture Panel */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5 lg:col-span-7">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Training Hyperparameters
          </h2>
          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label
                htmlFor="test-ratio-select"
                className="block text-xs font-medium text-slate-400"
              >
                Chronological Test Split
              </label>
              <select
                id="test-ratio-select"
                value={testRatio}
                onChange={(e) => onTestRatioChange(Number(e.target.value))}
                className="mt-1.5 w-full min-h-[40px] rounded-md border border-slate-800 bg-[#0B111E] px-3 py-2 font-mono text-xs text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
              >
                <option value={0.15}>15% Test / 85% Train</option>
                <option value={0.2}>20% Test / 80% Train</option>
                <option value={0.25}>25% Test / 75% Train</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="epochs-select"
                className="block text-xs font-medium text-slate-400"
              >
                LSTM &amp; GRU Epochs
              </label>
              <select
                id="epochs-select"
                value={epochs}
                onChange={(e) => onEpochsChange(Number(e.target.value))}
                className="mt-1.5 w-full min-h-[40px] rounded-md border border-slate-800 bg-[#0B111E] px-3 py-2 font-mono text-xs text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
              >
                <option value={8}>8 Epochs (Fast)</option>
                <option value={12}>12 Epochs (Balanced)</option>
                <option value={20}>20 Epochs (Deep)</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="xgb-trees-select"
                className="block text-xs font-medium text-slate-400"
              >
                XGBoost Estimators
              </label>
              <select
                id="xgb-trees-select"
                value={xgbTrees}
                onChange={(e) => onXgbTreesChange(Number(e.target.value))}
                className="mt-1.5 w-full min-h-[40px] rounded-md border border-slate-800 bg-[#0B111E] px-3 py-2 font-mono text-xs text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
              >
                <option value={80}>80 Trees</option>
                <option value={120}>120 Trees</option>
                <option value={180}>180 Trees</option>
              </select>
            </div>
          </div>

          <div className="mt-4 flex items-center justify-between gap-4 border-t border-slate-800/80 pt-4">
            <span className="text-xs text-slate-400">
              Changes apply on the next training pass.
            </span>
            <button
              type="button"
              disabled={isTraining}
              onClick={onRetrain}
              className="min-h-[40px] rounded-lg bg-sky-600 px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-sky-500 disabled:opacity-60 whitespace-nowrap shrink-0"
            >
              {isTraining ? 'Training Pipeline...' : 'Apply & Retrain'}
            </button>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5 lg:col-span-5">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Leak-Free Split &amp; Scaler Bounds
          </h2>
          <dl className="mt-4 space-y-2.5 text-xs">
            <div className="flex items-center justify-between border-b border-slate-800/60 pb-2">
              <dt className="text-slate-400">Training Horizon ({splitSummary.trainSamples}d)</dt>
              <dd className="font-mono text-slate-200 tabular-nums">
                {splitSummary.trainDateRange[0]} → {splitSummary.trainDateRange[1]}
              </dd>
            </div>
            <div className="flex items-center justify-between border-b border-slate-800/60 pb-2">
              <dt className="text-slate-400">Out-of-Sample Test ({splitSummary.testSamples}d)</dt>
              <dd className="font-mono text-slate-200 tabular-nums">
                {splitSummary.testDateRange[0]} → {splitSummary.testDateRange[1]}
              </dd>
            </div>
            <div className="flex items-center justify-between border-b border-slate-800/60 pb-2">
              <dt className="text-slate-400">Train Close Scaler [Min, Max]</dt>
              <dd className="font-mono text-slate-200 tabular-nums">
                [{formatPrice(splitSummary.scalerBounds.closeMin)}, {formatPrice(splitSummary.scalerBounds.closeMax)}]
              </dd>
            </div>
            <div className="flex items-center justify-between">
              <dt className="text-slate-400">Last Trained Timestamp</dt>
              <dd className="font-mono text-slate-300 tabular-nums">
                {new Date(training.trainedAt).toLocaleTimeString()}
              </dd>
            </div>
          </dl>
        </div>
      </section>

      {/* Residuals + Parity Scatter */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Prediction Residual Error ($ Actual − Predicted)
          </h2>
          <p className="mt-0.5 mb-2 text-xs text-slate-400">
            Values centered near $0 indicate unbiased next-day calibration
          </p>
          <PlotlyChart
            data={residualData}
            height={340}
            layout={{
              yaxis: { title: { text: 'Error ($ USD)', font: { size: 11, color: '#94A3B8' } }, tickprefix: '$' },
              shapes: [
                {
                  type: 'line',
                  xref: 'paper',
                  x0: 0,
                  x1: 1,
                  y0: 0,
                  y1: 0,
                  line: { color: '#64748B', width: 1, dash: 'dot' },
                },
              ],
            }}
          />
        </div>

        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Predicted vs. Actual Price Parity
          </h2>
          <p className="mt-0.5 mb-2 text-xs text-slate-400">
            Alignment along the dashed identity diagonal reflects strong R² fit
          </p>
          <PlotlyChart
            data={parityData}
            height={340}
            layout={{
              hovermode: 'closest',
              xaxis: { title: { text: 'Actual Close ($)', font: { size: 11, color: '#94A3B8' } }, tickprefix: '$' },
              yaxis: { title: { text: 'Predicted Close ($)', font: { size: 11, color: '#94A3B8' } }, tickprefix: '$' },
            }}
          />
        </div>
      </section>

      {/* Backtest Ledger */}
      <section className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Out-of-Sample Test Ledger ({filteredBacktest.length} rows)
          </h2>
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="search"
              value={dateSearch}
              onChange={(e) => setDateSearch(e.target.value)}
              placeholder="Filter date (YYYY-MM)..."
              className="min-h-[36px] rounded-md border border-slate-800 bg-[#0B111E] px-3 py-1.5 font-mono text-xs text-slate-200 placeholder:text-slate-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            />
            <button
              type="button"
              onClick={() => setOnlyAnomalies((v) => !v)}
              className={`min-h-[36px] rounded-md border px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                onlyAnomalies
                  ? 'border-amber-500/50 bg-amber-500/10 text-amber-300'
                  : 'border-slate-800 bg-[#0B111E] text-slate-300 hover:border-slate-700'
              }`}
            >
              {onlyAnomalies ? 'Showing Anomalous Days' : 'Anomalous Days Only'}
            </button>
          </div>
        </div>

        <div className="max-h-[380px] overflow-auto">
          <table className="w-full border-collapse text-left text-sm">
            <thead className="sticky top-0 bg-[#111827]">
              <tr className="border-b border-slate-800 text-xs font-medium text-slate-400">
                <th className="py-2.5 pr-4">Date</th>
                <th className="py-2.5 px-3 text-right">Prev Close</th>
                <th className="py-2.5 px-3 text-right">Actual Next</th>
                <th className="py-2.5 px-3 text-right">XGBoost</th>
                <th className="py-2.5 px-3 text-right">LSTM</th>
                <th className="py-2.5 px-3 text-right">GRU</th>
                <th className="py-2.5 px-3 text-right">Ensemble</th>
                <th className="py-2.5 px-3 text-right">Ens. Error %</th>
                <th className="py-2.5 pl-3">Regime</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono text-xs tabular-nums">
              {filteredBacktest.map((row) => {
                const errPct = ((row.ensemble - row.actual) / Math.max(1e-9, row.actual)) * 100;
                return (
                  <tr key={row.date} className="hover:bg-slate-800/40">
                    <td className="py-2.5 pr-4 text-slate-200">{row.date}</td>
                    <td className="py-2.5 px-3 text-right text-slate-400">
                      {formatPrice(row.prevClose)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-medium text-slate-50">
                      {formatPrice(row.actual)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-sky-300">
                      {formatPrice(row.xgboost)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-amber-300">
                      {formatPrice(row.lstm)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-emerald-300">
                      {formatPrice(row.gru)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-violet-300">
                      {formatPrice(row.ensemble)}
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right ${
                        Math.abs(errPct) > 4 ? 'text-rose-400' : 'text-slate-300'
                      }`}
                    >
                      {errPct > 0 ? `+${errPct.toFixed(2)}%` : `${errPct.toFixed(2)}%`}
                    </td>
                    <td
                      className={`py-2.5 pl-3 font-sans text-xs ${
                        row.is_anomaly === 1 ? 'font-medium text-amber-400' : 'text-slate-400'
                      }`}
                    >
                      {row.is_anomaly === 1 ? 'Anomaly' : 'Nominal'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
