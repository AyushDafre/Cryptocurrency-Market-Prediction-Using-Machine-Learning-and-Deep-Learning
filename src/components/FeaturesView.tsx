import type { Data } from 'plotly.js-dist-min';
import type { EdaResponse, TrainingResult } from '../types';
import { formatCompactUsd, formatPrice } from '../utils/format';
import { PlotlyChart } from './PlotlyChart';

interface FeaturesViewProps {
  eda: EdaResponse | null;
  training: TrainingResult | null;
}

export function FeaturesView({ eda, training }: FeaturesViewProps) {
  if (!eda) {
    return (
      <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-8 text-center text-sm text-slate-400">
        Loading engineered feature matrix...
      </div>
    );
  }

  const { series, asset } = eda;
  const dates = series.map((r) => r.date);

  const indicatorData: Data[] = [
    {
      x: dates,
      y: series.map((r) => r.close),
      type: 'scatter',
      mode: 'lines',
      name: 'Close',
      line: { color: '#F8FAFC', width: 2 },
      xaxis: 'x',
      yaxis: 'y',
    },
    {
      x: dates,
      y: series.map((r) => r.sma_7),
      type: 'scatter',
      mode: 'lines',
      name: 'SMA (7d)',
      line: { color: '#38BDF8', width: 1.4 },
      xaxis: 'x',
      yaxis: 'y',
    },
    {
      x: dates,
      y: series.map((r) => r.sma_21),
      type: 'scatter',
      mode: 'lines',
      name: 'SMA (21d)',
      line: { color: '#F59E0B', width: 1.4 },
      xaxis: 'x',
      yaxis: 'y',
    },
    {
      x: dates,
      y: series.map((r) => r.ema_12),
      type: 'scatter',
      mode: 'lines',
      name: 'EMA (12d)',
      line: { color: '#22C55E', width: 1.2, dash: 'dot' },
      xaxis: 'x',
      yaxis: 'y',
    },
    {
      x: dates,
      y: series.map((r) => r.macd),
      type: 'scatter',
      mode: 'lines',
      name: 'MACD',
      line: { color: '#38BDF8', width: 1.6 },
      xaxis: 'x',
      yaxis: 'y2',
    },
    {
      x: dates,
      y: series.map((r) => r.macd_signal),
      type: 'scatter',
      mode: 'lines',
      name: 'MACD Signal',
      line: { color: '#F59E0B', width: 1.4 },
      xaxis: 'x',
      yaxis: 'y2',
    },
    {
      x: dates,
      y: series.map((r) => r.macd_hist),
      type: 'bar',
      name: 'MACD Histogram',
      marker: {
        color: series.map((r) =>
          r.macd_hist >= 0 ? 'rgba(34, 197, 94, 0.45)' : 'rgba(239, 68, 68, 0.45)'
        ),
      },
      xaxis: 'x',
      yaxis: 'y2',
    },
  ];

  const topFeatures = (training?.featureImportances ?? []).slice(0, 14).reverse();
  const importanceData: Data[] = [
    {
      y: topFeatures.map((f) => f.label),
      x: topFeatures.map((f) => f.importance),
      type: 'bar',
      orientation: 'h',
      name: 'Split-Gain Importance (%)',
      marker: { color: '#0EA5E9' },
    },
  ];

  const latestRows = [...series].slice(-25).reverse();

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-50">
          Feature Engineering &amp; Signal Attribution
        </h1>
        <p className="mt-1 text-xs text-slate-400">
          21 engineered market, momentum, volatility, lag, and anomaly features for {asset.symbol}
        </p>
      </div>

      {/* Moving Averages & MACD */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5 lg:col-span-7">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Trend Moving Averages &amp; MACD Oscillator
          </h2>
          <p className="mt-0.5 mb-2 text-xs text-slate-400">
            SMA-7, SMA-21, EMA-12 overlays paired with EMA(12,26,9) MACD momentum
          </p>
          <PlotlyChart
            data={indicatorData}
            height={440}
            layout={{
              margin: { t: 24, r: 20, b: 36, l: 64 },
              xaxis: { anchor: 'y2' },
              yaxis: {
                domain: [0.34, 1],
                title: { text: 'Price ($)', font: { size: 11, color: '#94A3B8' } },
                tickprefix: '$',
              },
              yaxis2: {
                domain: [0, 0.27],
                title: { text: 'MACD', font: { size: 11, color: '#94A3B8' } },
                gridcolor: 'rgba(148, 163, 184, 0.08)',
                tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: '#94A3B8' },
              },
            }}
          />
        </div>

        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5 lg:col-span-5">
          <h2 className="font-display text-base font-semibold text-slate-100">
            XGBoost Feature Importance (Split Gain %)
          </h2>
          <p className="mt-0.5 mb-2 text-xs text-slate-400">
            Relative contribution to tree-split reduction across top 14 engineered predictors
          </p>
          {topFeatures.length > 0 ? (
            <PlotlyChart
              data={importanceData}
              height={440}
              layout={{
                hovermode: 'closest',
                margin: { t: 16, r: 20, b: 40, l: 120 },
                xaxis: { title: { text: 'Gain Share (%)', font: { size: 11, color: '#94A3B8' } } },
              }}
            />
          ) : (
            <div className="flex h-[400px] items-center justify-center text-sm text-slate-400">
              Train models to compute split-gain feature importances.
            </div>
          )}
        </div>
      </section>

      {/* Latest Processed Feature Matrix Table */}
      <section className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
        <div className="mb-4">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Processed Feature Matrix (Latest 25 Days)
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Merged Binance OHLCV, CoinGecko Market Cap, and derived technical indicators prior to MinMax scaling
          </p>
        </div>

        <div className="max-h-[380px] overflow-auto">
          <table className="w-full border-collapse text-left text-sm">
            <thead className="sticky top-0 bg-[#111827]">
              <tr className="border-b border-slate-800 text-xs font-medium text-slate-400">
                <th className="py-2.5 pr-4">Date</th>
                <th className="py-2.5 px-3 text-right">Close</th>
                <th className="py-2.5 px-3 text-right">Market Cap</th>
                <th className="py-2.5 px-3 text-right">Log Ret</th>
                <th className="py-2.5 px-3 text-right">Vol (7d)</th>
                <th className="py-2.5 px-3 text-right">SMA 7</th>
                <th className="py-2.5 px-3 text-right">SMA 21</th>
                <th className="py-2.5 px-3 text-right">MACD</th>
                <th className="py-2.5 px-3 text-right">RSI 14</th>
                <th className="py-2.5 pl-3 text-right">Target Next</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono text-xs tabular-nums">
              {latestRows.map((r) => (
                <tr key={r.date} className="hover:bg-slate-800/40">
                  <td className="py-2.5 pr-4 text-slate-200">{r.date}</td>
                  <td className="py-2.5 px-3 text-right text-slate-100">
                    {formatPrice(r.close)}
                  </td>
                  <td className="py-2.5 px-3 text-right text-slate-300">
                    {formatCompactUsd(r.marketCap)}
                  </td>
                  <td
                    className={`py-2.5 px-3 text-right ${
                      r.log_return >= 0 ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {(r.log_return * 100).toFixed(2)}%
                  </td>
                  <td className="py-2.5 px-3 text-right text-slate-300">
                    {(r.volatility_7d * 100).toFixed(2)}%
                  </td>
                  <td className="py-2.5 px-3 text-right text-slate-300">
                    {formatPrice(r.sma_7)}
                  </td>
                  <td className="py-2.5 px-3 text-right text-slate-300">
                    {formatPrice(r.sma_21)}
                  </td>
                  <td className="py-2.5 px-3 text-right text-sky-300">
                    {r.macd.toFixed(2)}
                  </td>
                  <td className="py-2.5 px-3 text-right text-violet-300">
                    {r.rsi_14.toFixed(1)}
                  </td>
                  <td className="py-2.5 pl-3 text-right text-slate-200">
                    {r.target_next_close ? formatPrice(r.target_next_close) : 'Live Horizon'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
