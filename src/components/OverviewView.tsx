import { useState } from 'react';
import type { Data } from 'plotly.js-dist-min';
import type { EdaResponse, TrainingResult } from '../types';
import { formatCompactUsd, formatPct, formatPrice } from '../utils/format';
import { PlotlyChart } from './PlotlyChart';

interface OverviewViewProps {
  eda: EdaResponse | null;
  training: TrainingResult | null;
  isTraining: boolean;
  onTrainModels: () => void;
}

type ModelKey = 'xgboost' | 'lstm' | 'gru' | 'ensemble';

export function OverviewView({
  eda,
  training,
  isTraining,
  onTrainModels,
}: OverviewViewProps) {
  const [visibleModels, setVisibleModels] = useState<Record<ModelKey, boolean>>({
    xgboost: true,
    lstm: true,
    gru: true,
    ensemble: true,
  });

  const toggleModel = (key: ModelKey) => {
    setVisibleModels((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  if (!training && isTraining) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {Array.from({ length: 5 }).map((_, i) => (
            <div
              key={i}
              className="h-[118px] animate-pulse rounded-lg border border-slate-800/80 bg-[#111827] p-5"
            />
          ))}
        </div>
        <div className="h-[440px] animate-pulse rounded-lg border border-slate-800/80 bg-[#111827] p-6">
          <div className="text-sm text-slate-400">
            Ingesting live Binance &amp; CoinGecko feeds and training XGBoost, TensorFlow LSTM, and GRU models...
          </div>
        </div>
      </div>
    );
  }

  if (!training) {
    return (
      <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-8 text-center">
        <h2 className="font-display text-lg font-semibold text-slate-100">
          Predictive Models Ready to Train
        </h2>
        <p className="mx-auto mt-2 max-w-xl text-sm text-slate-400">
          Run the machine learning pipeline to fit Isolation Forest, XGBoost, TensorFlow LSTM, and GRU networks on live historical market candles.
        </p>
        <button
          type="button"
          onClick={onTrainModels}
          className="mt-5 inline-flex min-h-[40px] items-center rounded-lg bg-sky-600 px-5 py-2 text-sm font-medium text-white hover:bg-sky-500 transition-colors"
        >
          Train Models
        </button>
      </div>
    );
  }

  const { nextDayForecast, metrics, backtest, trainingHistory, splitSummary, asset } = training;

  // Determine lowest RMSE model
  const modelEntries = Object.entries(metrics) as Array<[keyof typeof metrics, typeof metrics.XGBoost]>;
  const bestRmseModel = modelEntries.reduce((best, curr) =>
    curr[1].RMSE < best[1].RMSE ? curr : best
  )[0];

  const dates = backtest.map((d) => d.date);
  const anomalyDates = backtest.filter((d) => d.is_anomaly === 1);

  const comparisonData: Data[] = [
    {
      x: dates,
      y: backtest.map((d) => d.actual),
      type: 'scatter',
      mode: 'lines',
      name: 'Actual Close',
      line: { color: '#F8FAFC', width: 2.4 },
    },
  ];

  if (visibleModels.xgboost) {
    comparisonData.push({
      x: dates,
      y: backtest.map((d) => d.xgboost),
      type: 'scatter',
      mode: 'lines',
      name: 'XGBoost',
      line: { color: '#38BDF8', width: 1.75, dash: 'dot' },
    });
  }
  if (visibleModels.lstm) {
    comparisonData.push({
      x: dates,
      y: backtest.map((d) => d.lstm),
      type: 'scatter',
      mode: 'lines',
      name: 'TensorFlow LSTM',
      line: { color: '#F59E0B', width: 1.75 },
    });
  }
  if (visibleModels.gru) {
    comparisonData.push({
      x: dates,
      y: backtest.map((d) => d.gru),
      type: 'scatter',
      mode: 'lines',
      name: 'TensorFlow GRU',
      line: { color: '#22C55E', width: 1.75 },
    });
  }
  if (visibleModels.ensemble) {
    comparisonData.push({
      x: dates,
      y: backtest.map((d) => d.ensemble),
      type: 'scatter',
      mode: 'lines',
      name: 'Ensemble Consensus',
      line: { color: '#A78BFA', width: 2, dash: 'dash' },
    });
  }

  if (anomalyDates.length > 0) {
    comparisonData.push({
      x: anomalyDates.map((d) => d.date),
      y: anomalyDates.map((d) => d.actual),
      type: 'scatter',
      mode: 'markers',
      name: 'Isolation Forest Anomaly',
      marker: { color: '#EF4444', size: 8, symbol: 'x' },
    });
  }

  const epochsX = trainingHistory.lstmLoss.map((_, idx) => idx + 1);
  const convergenceData: Data[] = [
    {
      x: epochsX,
      y: trainingHistory.lstmLoss,
      type: 'scatter',
      mode: 'lines',
      name: 'LSTM Train MSE',
      line: { color: '#F59E0B', width: 2 },
    },
    {
      x: epochsX,
      y: trainingHistory.lstmValLoss,
      type: 'scatter',
      mode: 'lines',
      name: 'LSTM Val MSE',
      line: { color: '#F59E0B', width: 1.5, dash: 'dot' },
    },
    {
      x: epochsX,
      y: trainingHistory.gruLoss,
      type: 'scatter',
      mode: 'lines',
      name: 'GRU Train MSE',
      line: { color: '#22C55E', width: 2 },
    },
    {
      x: epochsX,
      y: trainingHistory.gruValLoss,
      type: 'scatter',
      mode: 'lines',
      name: 'GRU Val MSE',
      line: { color: '#22C55E', width: 1.5, dash: 'dot' },
    },
  ];

  const kpiCards = [
    {
      title: 'XGBoost Next-Day',
      price: nextDayForecast.predictions.XGBoost,
      delta: nextDayForecast.deltasPct.XGBoost,
      sub: `RMSE ${formatPrice(metrics.XGBoost.RMSE)} · Dir ${metrics.XGBoost.Directional_Accuracy_pct}%`,
      accent: false,
    },
    {
      title: 'TensorFlow LSTM',
      price: nextDayForecast.predictions.LSTM,
      delta: nextDayForecast.deltasPct.LSTM,
      sub: `RMSE ${formatPrice(metrics.LSTM.RMSE)} · Dir ${metrics.LSTM.Directional_Accuracy_pct}%`,
      accent: false,
    },
    {
      title: 'TensorFlow GRU',
      price: nextDayForecast.predictions.GRU,
      delta: nextDayForecast.deltasPct.GRU,
      sub: `RMSE ${formatPrice(metrics.GRU.RMSE)} · Dir ${metrics.GRU.Directional_Accuracy_pct}%`,
      accent: false,
    },
    {
      title: 'Ensemble Consensus',
      price: nextDayForecast.predictions.Ensemble_Average,
      delta: nextDayForecast.deltasPct.Ensemble_Average,
      sub: `Mean of XGBoost, LSTM & GRU`,
      accent: true,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Context header row — unboxed editorial metadata */}
      <div className="flex flex-wrap items-baseline justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-50 text-balance">
            {asset.name} ({asset.ticker}/USDT) Predictive Forecast
          </h1>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-400">
            <span>OHLCV via {eda?.dataSources.ohlcv ?? 'Binance Spot API'}</span>
            <span aria-hidden="true">·</span>
            <span>Market Cap via {eda?.dataSources.marketCap ?? 'CoinGecko API'}</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums">
              {splitSummary.trainSamples} train / {splitSummary.testSamples} test days
            </span>
          </div>
        </div>
        {eda?.ticker24h && (
          <div className="flex items-center gap-6 text-xs text-slate-400">
            <div>
              <span>24h High </span>
              <span className="font-mono text-slate-200 tabular-nums">
                {formatPrice(eda.ticker24h.highPrice)}
              </span>
            </div>
            <div>
              <span>24h Low </span>
              <span className="font-mono text-slate-200 tabular-nums">
                {formatPrice(eda.ticker24h.lowPrice)}
              </span>
            </div>
            <div>
              <span>24h Quote Vol </span>
              <span className="font-mono text-slate-200 tabular-nums">
                {formatCompactUsd(eda.ticker24h.quoteVolume)}
              </span>
            </div>
          </div>
        )}
      </div>

      {/* 5-Column Next-Day Forecast Strip */}
      <section
        aria-label="Next-day price forecasts"
        className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5"
      >
        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
          <div className="text-xs font-medium text-slate-400">
            Latest Close ({nextDayForecast.currentDate})
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold text-slate-50 tabular-nums">
            {formatPrice(nextDayForecast.currentClose)}
          </div>
          <div
            className={`mt-2 text-xs font-medium ${
              nextDayForecast.isCurrentAnomalous ? 'text-rose-400' : 'text-emerald-400'
            }`}
          >
            {nextDayForecast.isCurrentAnomalous
              ? `Anomaly Flagged · ${nextDayForecast.currentAnomalyDriver}`
              : 'Normal Market Regime'}
          </div>
        </div>

        {kpiCards.map((card) => (
          <div
            key={card.title}
            className={`rounded-lg border p-5 ${
              card.accent
                ? 'border-sky-500/40 bg-[#132038]'
                : 'border-slate-800/80 bg-[#111827]'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-400">{card.title}</span>
              <span
                className={`font-mono text-xs font-medium tabular-nums ${
                  card.delta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                {formatPct(card.delta)}
              </span>
            </div>
            <div className="mt-2 font-mono text-2xl font-semibold text-slate-50 tabular-nums">
              {formatPrice(card.price)}
            </div>
            <div className="mt-2 font-mono text-[11px] text-slate-400 tabular-nums">
              {card.sub}
            </div>
          </div>
        ))}
      </section>

      {/* Primary Visual Anchor: Out-of-Sample Model Comparison */}
      <section className="rounded-lg border border-slate-800/80 bg-[#111827] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-100">
              Out-of-Sample Test Set Forecast Comparison
            </h2>
            <p className="mt-0.5 text-xs text-slate-400 font-mono tabular-nums">
              Chronological test horizon: {splitSummary.testDateRange[0]} to {splitSummary.testDateRange[1]}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                { key: 'xgboost', label: 'XGBoost', color: 'text-sky-400' },
                { key: 'lstm', label: 'LSTM', color: 'text-amber-400' },
                { key: 'gru', label: 'GRU', color: 'text-emerald-400' },
                { key: 'ensemble', label: 'Ensemble', color: 'text-violet-400' },
              ] as const
            ).map((btn) => (
              <button
                key={btn.key}
                type="button"
                onClick={() => toggleModel(btn.key)}
                className={`min-h-[34px] rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  visibleModels[btn.key]
                    ? `border-slate-700 bg-slate-800/90 ${btn.color}`
                    : 'border-slate-800 bg-transparent text-slate-500 hover:text-slate-300'
                }`}
              >
                {btn.label}
              </button>
            ))}
          </div>
        </div>

        <PlotlyChart
          data={comparisonData}
          height={420}
          layout={{
            yaxis: { title: { text: 'Price (USD)', font: { size: 11, color: '#94A3B8' } }, tickprefix: '$' },
          }}
        />
      </section>

      {/* Bottom Grid: Model Evaluation Matrix (Left) + Convergence Curves (Right) */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5 lg:col-span-7">
          <div className="mb-4 flex items-baseline justify-between gap-4">
            <h2 className="font-display text-base font-semibold text-slate-100">
              Model Evaluation Matrix
            </h2>
            <span className="text-xs text-slate-400">
              Lowest RMSE: <strong className="font-medium text-sky-400">{bestRmseModel}</strong>
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-slate-800 text-xs font-medium text-slate-400">
                  <th className="py-2.5 pr-4">Model</th>
                  <th className="py-2.5 px-3 text-right">RMSE ($)</th>
                  <th className="py-2.5 px-3 text-right">MAE ($)</th>
                  <th className="py-2.5 px-3 text-right">MAPE</th>
                  <th className="py-2.5 px-3 text-right">R²</th>
                  <th className="py-2.5 px-3 text-right">Dir. Accuracy</th>
                  <th className="py-2.5 pl-3 text-right">Runtime</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono text-xs tabular-nums">
                {modelEntries.map(([name, m]) => {
                  const isBest = name === bestRmseModel;
                  return (
                    <tr
                      key={name}
                      className="transition-colors hover:bg-slate-800/40"
                    >
                      <td className="py-3 pr-4 font-sans text-sm font-medium text-slate-100">
                        {name}
                        {isBest && (
                          <span className="ml-2 text-[11px] font-normal text-sky-400">
                            Top Fit
                          </span>
                        )}
                      </td>
                      <td className="py-3 px-3 text-right text-slate-200">
                        {formatPrice(m.RMSE)}
                      </td>
                      <td className="py-3 px-3 text-right text-slate-300">
                        {formatPrice(m.MAE)}
                      </td>
                      <td className="py-3 px-3 text-right text-slate-300">
                        {m.MAPE_pct.toFixed(2)}%
                      </td>
                      <td className="py-3 px-3 text-right text-slate-300">
                        {m.R2.toFixed(4)}
                      </td>
                      <td
                        className={`py-3 px-3 text-right font-medium ${
                          m.Directional_Accuracy_pct >= 52
                            ? 'text-emerald-400'
                            : 'text-slate-300'
                        }`}
                      >
                        {m.Directional_Accuracy_pct.toFixed(2)}%
                      </td>
                      <td className="py-3 pl-3 text-right text-slate-400">
                        {(m.trainTimeMs / 1000).toFixed(2)}s
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800/80 bg-[#111827] p-5 lg:col-span-5">
          <div className="mb-3">
            <h2 className="font-display text-base font-semibold text-slate-100">
              Neural Network Training Convergence
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Scaled MSE loss across {epochsX.length} TensorFlow.js epochs (train vs. 15% val)
            </p>
          </div>
          <PlotlyChart
            data={convergenceData}
            height={265}
            layout={{
              margin: { t: 20, r: 16, b: 36, l: 52 },
              xaxis: { title: { text: 'Epoch', font: { size: 11, color: '#94A3B8' } } },
              yaxis: { title: { text: 'MSE Loss', font: { size: 11, color: '#94A3B8' } } },
            }}
          />
        </div>
      </section>
    </div>
  );
}
