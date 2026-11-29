import { useMemo, useState } from 'react';
import type { Data } from 'plotly.js-dist-min';
import type { EdaResponse } from '../types';
import { formatCompactNumber, formatPrice } from '../utils/format';
import { PlotlyChart } from './PlotlyChart';

interface EdaAnomaliesViewProps {
  eda: EdaResponse | null;
  isLoading: boolean;
}

const DRIVER_FILTERS = [
  'All',
  'Return Shock',
  'Volume Spike',
  'Volatility Surge',
  'RSI Extreme',
];

export function EdaAnomaliesView({ eda, isLoading }: EdaAnomaliesViewProps) {
  const [driverFilter, setDriverFilter] = useState<string>('All');

  const filteredAnomalies = useMemo(() => {
    if (!eda) return [];
    if (driverFilter === 'All') return eda.anomalies;
    return eda.anomalies.filter((a) => a.driver === driverFilter);
  }, [eda, driverFilter]);

  if (isLoading && !eda) {
    return (
      <div className="space-y-6">
        <div className="h-[100px] animate-pulse rounded-lg border border-slate-800/80 bg-[#111827]" />
        <div className="h-[520px] animate-pulse rounded-lg border border-slate-800/80 bg-[#111827]" />
      </div>
    );
  }

  if (!eda) {
    return (
      <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-8 text-center text-sm text-slate-400">
        No EDA dataset loaded yet.
      </div>
    );
  }

  const { stats, series, asset } = eda;
  const dates = series.map((r) => r.date);
  const anomalyRows = series.filter((r) => r.is_anomaly === 1);

  const candlestickData: Data[] = [
    {
      x: dates,
      open: series.map((r) => r.open),
      high: series.map((r) => r.high),
      low: series.map((r) => r.low),
      close: series.map((r) => r.close),
      type: 'candlestick',
      name: `${asset.ticker} OHLC`,
      increasing: { line: { color: '#22C55E' } },
      decreasing: { line: { color: '#EF4444' } },
      xaxis: 'x',
      yaxis: 'y',
    },
    {
      x: dates,
      y: series.map((r) => r.bb_upper),
      type: 'scatter',
      mode: 'lines',
      name: 'BB Upper (2σ)',
      line: { color: 'rgba(148, 163, 184, 0.45)', width: 1, dash: 'dot' },
      xaxis: 'x',
      yaxis: 'y',
    },
    {
      x: dates,
      y: series.map((r) => r.bb_lower),
      type: 'scatter',
      mode: 'lines',
      name: 'BB Lower (2σ)',
      line: { color: 'rgba(148, 163, 184, 0.45)', width: 1, dash: 'dot' },
      xaxis: 'x',
      yaxis: 'y',
    },
    {
      x: anomalyRows.map((r) => r.date),
      y: anomalyRows.map((r) => r.close),
      type: 'scatter',
      mode: 'markers',
      name: 'Isolation Forest Anomaly',
      marker: { color: '#F59E0B', size: 9, symbol: 'diamond' },
      text: anomalyRows.map((r) => `${r.anomaly_driver} (score ${r.anomaly_score})`),
      xaxis: 'x',
      yaxis: 'y',
    },
    {
      x: dates,
      y: series.map((r) => r.volume),
      type: 'bar',
      name: 'Volume',
      marker: {
        color: series.map((r) =>
          r.is_anomaly === 1 ? 'rgba(245, 158, 11, 0.75)' : 'rgba(56, 189, 248, 0.35)'
        ),
      },
      xaxis: 'x',
      yaxis: 'y2',
    },
    {
      x: dates,
      y: series.map((r) => r.rsi_14),
      type: 'scatter',
      mode: 'lines',
      name: 'RSI (14)',
      line: { color: '#A78BFA', width: 1.6 },
      xaxis: 'x',
      yaxis: 'y3',
    },
  ];

  const returnsPct = series.map((r) => Number((r.log_return * 100).toFixed(3)));
  const histData: Data[] = [
    {
      x: returnsPct,
      type: 'histogram',
      nbinsx: 36,
      name: 'Daily Log Return (%)',
      marker: {
        color: 'rgba(56, 189, 248, 0.7)',
        line: { color: '#0B111E', width: 1 },
      },
    },
  ];

  const corrHeatmapData: Data[] = [
    {
      z: stats.correlation_matrix.values,
      x: stats.correlation_matrix.labels,
      y: stats.correlation_matrix.labels,
      type: 'heatmap',
      colorscale: [
        [0, '#EF4444'],
        [0.5, '#1E293B'],
        [1, '#0EA5E9'],
      ],
      zmin: -1,
      zmax: 1,
      text: stats.correlation_matrix.values.map((row) =>
        row.map((v) => v.toFixed(2))
      ) as unknown as string[],
      texttemplate: '%{text}',
      hovertemplate: '%{x} × %{y}: %{z:.4f}<extra></extra>',
    },
  ];

  const statItems = [
    { label: 'Observations', value: `${stats.total_records} days` },
    { label: 'Mean / Median Close', value: `${formatPrice(stats.mean_close)} / ${formatPrice(stats.median_close)}` },
    { label: 'Price Range', value: `${formatPrice(stats.min_close)} – ${formatPrice(stats.max_close)}` },
    { label: 'Annualized Volatility', value: `${stats.annualized_volatility_pct.toFixed(2)}%` },
    { label: 'Return Skew / Kurtosis', value: `${stats.return_skewness} / ${stats.return_kurtosis}` },
    { label: 'Anomalies Flagged', value: `${stats.anomalies_detected} events` },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-50">
          Exploratory Data Analysis &amp; Isolation Forest
        </h1>
        <p className="mt-1 text-xs text-slate-400 font-mono tabular-nums">
          Window {stats.date_range[0]} to {stats.date_range[1]} · {asset.symbol} · 150-tree Isolation Forest on log return, volume, 7d volatility &amp; RSI-14
        </p>
      </div>

      {/* Summary Statistics Strip */}
      <section className="grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-6">
        {statItems.map((item) => (
          <div
            key={item.label}
            className="rounded-lg border border-slate-800/80 bg-[#111827] p-4"
          >
            <div className="text-[11px] font-medium text-slate-400">{item.label}</div>
            <div className="mt-1.5 font-mono text-sm font-semibold text-slate-100 tabular-nums">
              {item.value}
            </div>
          </div>
        ))}
      </section>

      {/* Multi-pane Candlestick + Bollinger + Volume + RSI + Isolation Forest Anomalies */}
      <section className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Price Action, Bollinger Bands, Volume &amp; RSI (14)
          </h2>
          <span className="text-xs text-slate-400">
            Amber diamonds indicate Isolation Forest structural anomalies
          </span>
        </div>
        <PlotlyChart
          data={candlestickData}
          height={540}
          layout={{
            margin: { t: 24, r: 24, b: 36, l: 64 },
            xaxis: {
              rangeslider: { visible: false },
              anchor: 'y3',
            },
            yaxis: {
              domain: [0.42, 1],
              title: { text: 'Price (USD)', font: { size: 11, color: '#94A3B8' } },
              tickprefix: '$',
            },
            yaxis2: {
              domain: [0.22, 0.37],
              title: { text: 'Volume', font: { size: 11, color: '#94A3B8' } },
              gridcolor: 'rgba(148, 163, 184, 0.08)',
              tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: '#94A3B8' },
            },
            yaxis3: {
              domain: [0, 0.17],
              title: { text: 'RSI 14', font: { size: 11, color: '#94A3B8' } },
              range: [0, 100],
              gridcolor: 'rgba(148, 163, 184, 0.08)',
              tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: '#94A3B8' },
            },
          }}
        />
      </section>

      {/* Return Distribution & Pearson Correlation Heatmap */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Daily Log-Return Distribution (%)
          </h2>
          <p className="mt-0.5 mb-2 text-xs text-slate-400">
            Empirical tail behavior (Skewness {stats.return_skewness} · Excess Kurtosis {stats.return_kurtosis})
          </p>
          <PlotlyChart
            data={histData}
            height={320}
            layout={{
              hovermode: 'closest',
              xaxis: { title: { text: 'Daily Log Return (%)', font: { size: 11, color: '#94A3B8' } } },
              yaxis: { title: { text: 'Frequency (Days)', font: { size: 11, color: '#94A3B8' } } },
            }}
          />
        </div>

        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Feature Pearson Correlation Matrix
          </h2>
          <p className="mt-0.5 mb-2 text-xs text-slate-400">
            Pairwise linear correlation across market price, volume, CoinGecko market cap &amp; momentum
          </p>
          <PlotlyChart
            data={corrHeatmapData}
            height={320}
            layout={{
              hovermode: 'closest',
              margin: { t: 20, r: 20, b: 48, l: 84 },
            }}
          />
        </div>
      </section>

      {/* Flagged Anomaly Ledger */}
      <section className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-100">
              Isolation Forest Anomaly Ledger
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Ranked chronological observations breaching the contamination threshold
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 rounded-lg border border-slate-800 bg-[#0B111E] p-1">
            {DRIVER_FILTERS.map((driver) => (
              <button
                key={driver}
                type="button"
                onClick={() => setDriverFilter(driver)}
                className={`min-h-[32px] rounded px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  driverFilter === driver
                    ? 'bg-slate-800 text-slate-50'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {driver}
              </button>
            ))}
          </div>
        </div>

        {filteredAnomalies.length === 0 ? (
          <p className="py-6 text-center text-sm text-slate-400">
            No anomalies matched the selected driver filter.
          </p>
        ) : (
          <div className="max-h-[360px] overflow-auto">
            <table className="w-full border-collapse text-left text-sm">
              <thead className="sticky top-0 bg-[#111827]">
                <tr className="border-b border-slate-800 text-xs font-medium text-slate-400">
                  <th className="py-2.5 pr-4">Date</th>
                  <th className="py-2.5 px-3 text-right">Close</th>
                  <th className="py-2.5 px-3 text-right">Spot Volume</th>
                  <th className="py-2.5 px-3 text-right">Log Return</th>
                  <th className="py-2.5 px-3 text-right">7d Volatility</th>
                  <th className="py-2.5 px-3 text-right">RSI (14)</th>
                  <th className="py-2.5 px-3 text-right">Decision Score</th>
                  <th className="py-2.5 pl-3">Primary Driver</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono text-xs tabular-nums">
                {filteredAnomalies.map((row) => (
                  <tr key={row.date} className="hover:bg-slate-800/40">
                    <td className="py-2.5 pr-4 text-slate-200">{row.date}</td>
                    <td className="py-2.5 px-3 text-right text-slate-100">
                      {formatPrice(row.close)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-300">
                      {formatCompactNumber(row.volume)}
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right ${
                        row.log_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {row.log_return_pct > 0 ? `+${row.log_return_pct}%` : `${row.log_return_pct}%`}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-300">
                      {row.volatility_7d_pct}%
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-300">
                      {row.rsi_14}
                    </td>
                    <td className="py-2.5 px-3 text-right text-amber-400">
                      {row.anomaly_score}
                    </td>
                    <td className="py-2.5 pl-3 font-sans text-xs font-medium text-amber-300">
                      {row.driver}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
