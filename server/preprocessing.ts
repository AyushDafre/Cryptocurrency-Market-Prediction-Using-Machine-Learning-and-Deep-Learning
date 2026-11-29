import type { AnomalyRecord, EdaStats, EngineeredRow, RawCandle } from './types.ts';
import { runIsolationForest } from './ml/isolationForest.ts';

export const FEATURE_COLS: Array<keyof EngineeredRow> = [
  'open',
  'high',
  'low',
  'close',
  'volume',
  'marketCap',
  'log_return',
  'volatility_7d',
  'sma_7',
  'sma_21',
  'macd',
  'macd_signal',
  'rsi_14',
  'bb_upper',
  'bb_lower',
  'close_lag_1',
  'close_lag_2',
  'close_lag_3',
  'close_lag_5',
  'close_lag_7',
  'is_anomaly',
];

export const FEATURE_LABELS: Record<string, string> = {
  open: 'Open Price',
  high: 'High Price',
  low: 'Low Price',
  close: 'Close Price',
  volume: 'Spot Volume',
  marketCap: 'Market Cap',
  log_return: 'Log Return',
  volatility_7d: '7d Volatility',
  sma_7: 'SMA (7d)',
  sma_21: 'SMA (21d)',
  macd: 'MACD',
  macd_signal: 'MACD Signal',
  rsi_14: 'RSI (14d)',
  bb_upper: 'Bollinger Upper',
  bb_lower: 'Bollinger Lower',
  close_lag_1: 'Close Lag 1d',
  close_lag_2: 'Close Lag 2d',
  close_lag_3: 'Close Lag 3d',
  close_lag_5: 'Close Lag 5d',
  close_lag_7: 'Close Lag 7d',
  is_anomaly: 'Anomaly Flag',
};

function rollingMean(arr: number[], idx: number, window: number): number {
  let sum = 0;
  for (let i = idx - window + 1; i <= idx; i++) {
    sum += arr[i];
  }
  return sum / window;
}

function rollingStd(arr: number[], idx: number, window: number): number {
  const mean = rollingMean(arr, idx, window);
  let sq = 0;
  for (let i = idx - window + 1; i <= idx; i++) {
    const d = arr[i] - mean;
    sq += d * d;
  }
  return Math.sqrt(sq / Math.max(1, window - 1));
}

function computeEMA(values: number[], span: number): number[] {
  const k = 2 / (span + 1);
  const ema = new Array<number>(values.length);
  ema[0] = values[0];
  for (let i = 1; i < values.length; i++) {
    ema[i] = values[i] * k + ema[i - 1] * (1 - k);
  }
  return ema;
}

export function engineerFeatures(
  candles: RawCandle[],
  contamination = 0.04
): { allRows: EngineeredRow[]; trainableRows: EngineeredRow[] } {
  const n = candles.length;
  const closes = candles.map((c) => c.close);

  const logReturns = new Array<number>(n).fill(0);
  for (let i = 1; i < n; i++) {
    logReturns[i] = Math.log(closes[i] / Math.max(1e-9, closes[i - 1]));
  }

  const ema12 = computeEMA(closes, 12);
  const ema26 = computeEMA(closes, 26);
  const macdLine = ema12.map((v, i) => v - ema26[i]);
  const macdSignal = computeEMA(macdLine, 9);

  // RSI (14-day SMA gain/loss matching preprocessing.py)
  const rsi14 = new Array<number>(n).fill(50);
  const deltas = new Array<number>(n).fill(0);
  for (let i = 1; i < n; i++) {
    deltas[i] = closes[i] - closes[i - 1];
  }
  for (let i = 14; i < n; i++) {
    let gainSum = 0;
    let lossSum = 0;
    for (let j = i - 13; j <= i; j++) {
      if (deltas[j] > 0) gainSum += deltas[j];
      else lossSum += -deltas[j];
    }
    const avgGain = gainSum / 14;
    const avgLoss = lossSum / 14;
    const rs = avgGain / (avgLoss + 1e-9);
    rsi14[i] = 100 - 100 / (1 + rs);
  }

  // Warmup period: 21 days for rolling 21d volatility & SMA-21
  const warmup = 21;
  const engineered: EngineeredRow[] = [];

  for (let i = warmup; i < n; i++) {
    const vol7 = rollingStd(logReturns, i, 7);
    const vol21 = rollingStd(logReturns, i, 21);
    const sma7 = rollingMean(closes, i, 7);
    const sma21 = rollingMean(closes, i, 21);
    const bbMean = rollingMean(closes, i, 20);
    const bbStd = rollingStd(closes, i, 20);

    engineered.push({
      ...candles[i],
      log_return: logReturns[i],
      volatility_7d: vol7,
      volatility_21d: vol21,
      sma_7: sma7,
      sma_21: sma21,
      ema_12: ema12[i],
      ema_26: ema26[i],
      macd: macdLine[i],
      macd_signal: macdSignal[i],
      macd_hist: macdLine[i] - macdSignal[i],
      rsi_14: rsi14[i],
      bb_upper: bbMean + 2 * bbStd,
      bb_lower: bbMean - 2 * bbStd,
      close_lag_1: closes[i - 1],
      close_lag_2: closes[i - 2],
      close_lag_3: closes[i - 3],
      close_lag_5: closes[i - 5],
      close_lag_7: closes[i - 7],
      target_next_close: i + 1 < n ? closes[i + 1] : null,
      anomaly_score: 0,
      is_anomaly: 0,
      anomaly_driver: 'Nominal',
    });
  }

  // Run Isolation Forest across ["log_return", "volume", "volatility_7d", "rsi_14"]
  const isoMatrix = engineered.map((r) => [
    r.log_return,
    r.volume,
    r.volatility_7d,
    r.rsi_14,
  ]);
  const isoOutput = runIsolationForest(
    isoMatrix,
    ['Return Shock', 'Volume Spike', 'Volatility Surge', 'RSI Extreme'],
    contamination,
    150,
    42
  );

  for (let i = 0; i < engineered.length; i++) {
    engineered[i].anomaly_score = isoOutput.scores[i];
    engineered[i].is_anomaly = isoOutput.isAnomaly[i];
    engineered[i].anomaly_driver =
      isoOutput.isAnomaly[i] === 1 ? isoOutput.drivers[i] : 'Nominal';
  }

  const trainableRows = engineered.filter((r) => r.target_next_close !== null);
  return { allRows: engineered, trainableRows };
}

function pearsonCorrelation(x: number[], y: number[]): number {
  const n = x.length;
  if (n === 0) return 0;
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < n; i++) {
    sumX += x[i];
    sumY += y[i];
  }
  const meanX = sumX / n;
  const meanY = sumY / n;

  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - meanX;
    const dy = y[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  const denom = Math.sqrt(denX * denY);
  return denom === 0 ? 0 : num / denom;
}

export function computeEdaStats(rows: EngineeredRow[]): {
  stats: EdaStats;
  anomalies: AnomalyRecord[];
} {
  const closes = rows.map((r) => r.close);
  const returns = rows.map((r) => r.log_return);
  const n = closes.length;

  const sortedCloses = [...closes].sort((a, b) => a - b);
  const meanClose = closes.reduce((a, b) => a + b, 0) / n;
  const medianClose =
    n % 2 === 0
      ? (sortedCloses[n / 2 - 1] + sortedCloses[n / 2]) / 2
      : sortedCloses[Math.floor(n / 2)];
  const varianceClose =
    closes.reduce((acc, v) => acc + (v - meanClose) ** 2, 0) / Math.max(1, n - 1);
  const stdClose = Math.sqrt(varianceClose);

  const meanRet = returns.reduce((a, b) => a + b, 0) / n;
  const varRet =
    returns.reduce((acc, r) => acc + (r - meanRet) ** 2, 0) / Math.max(1, n - 1);
  const stdRet = Math.sqrt(varRet) || 1e-9;

  const skewness =
    returns.reduce((acc, r) => acc + ((r - meanRet) / stdRet) ** 3, 0) / n;
  const kurtosis =
    returns.reduce((acc, r) => acc + ((r - meanRet) / stdRet) ** 4, 0) / n - 3;

  const corrKeys: Array<{ key: keyof EngineeredRow; label: string }> = [
    { key: 'close', label: 'Close' },
    { key: 'volume', label: 'Volume' },
    { key: 'marketCap', label: 'Market Cap' },
    { key: 'rsi_14', label: 'RSI (14)' },
    { key: 'volatility_7d', label: 'Vol (7d)' },
    { key: 'macd', label: 'MACD' },
  ];

  const vectors = corrKeys.map((c) => rows.map((r) => Number(r[c.key])));
  const matrix: number[][] = corrKeys.map((_, i) =>
    corrKeys.map((__, j) => Number(pearsonCorrelation(vectors[i], vectors[j]).toFixed(4)))
  );

  const correlationsWithClose: Record<string, number> = {};
  corrKeys.forEach((c, idx) => {
    correlationsWithClose[c.label] = matrix[0][idx];
  });

  const anomalies: AnomalyRecord[] = rows
    .filter((r) => r.is_anomaly === 1)
    .map((r) => ({
      date: r.date,
      close: Number(r.close.toFixed(4)),
      volume: Number(r.volume.toFixed(2)),
      log_return_pct: Number((r.log_return * 100).toFixed(2)),
      volatility_7d_pct: Number((r.volatility_7d * 100).toFixed(2)),
      rsi_14: Number(r.rsi_14.toFixed(2)),
      anomaly_score: r.anomaly_score,
      driver: r.anomaly_driver,
    }))
    .reverse();

  return {
    stats: {
      total_records: n,
      date_range: [rows[0]?.date || '', rows[n - 1]?.date || ''],
      mean_close: Number(meanClose.toFixed(2)),
      median_close: Number(medianClose.toFixed(2)),
      std_close: Number(stdClose.toFixed(2)),
      min_close: Number(sortedCloses[0]?.toFixed(2) || 0),
      max_close: Number(sortedCloses[n - 1]?.toFixed(2) || 0),
      annualized_volatility_pct: Number((stdRet * Math.sqrt(365) * 100).toFixed(2)),
      return_skewness: Number(skewness.toFixed(3)),
      return_kurtosis: Number(kurtosis.toFixed(3)),
      anomalies_detected: anomalies.length,
      correlations_with_close: correlationsWithClose,
      correlation_matrix: {
        labels: corrKeys.map((c) => c.label),
        values: matrix,
      },
    },
    anomalies,
  };
}

export interface MinMaxScaler {
  mins: number[];
  maxs: number[];
  transformMatrix: (rows: number[][]) => number[][];
  transformVector: (vals: number[]) => number[];
  inverseVector: (scaled: number[]) => number[];
}

export function fitMinMaxScaler(rows: number[][]): MinMaxScaler {
  const numCols = rows[0].length;
  const mins = new Array<number>(numCols).fill(Infinity);
  const maxs = new Array<number>(numCols).fill(-Infinity);

  for (let i = 0; i < rows.length; i++) {
    for (let j = 0; j < numCols; j++) {
      if (rows[i][j] < mins[j]) mins[j] = rows[i][j];
      if (rows[i][j] > maxs[j]) maxs[j] = rows[i][j];
    }
  }

  const transformMatrix = (mat: number[][]) =>
    mat.map((row) =>
      row.map((v, j) => {
        const range = maxs[j] - mins[j];
        return range === 0 ? 0 : (v - mins[j]) / range;
      })
    );

  const transformVector = (vals: number[]) =>
    vals.map((v) => {
      const range = maxs[0] - mins[0];
      return range === 0 ? 0 : (v - mins[0]) / range;
    });

  const inverseVector = (scaled: number[]) =>
    scaled.map((s) => s * (maxs[0] - mins[0]) + mins[0]);

  return { mins, maxs, transformMatrix, transformVector, inverseVector };
}

export function extractFeatureMatrix(rows: EngineeredRow[]): number[][] {
  return rows.map((row) => FEATURE_COLS.map((col) => Number(row[col])));
}

export function createSequences(
  X: number[][],
  y: number[],
  windowSize: number
): { XSeq: number[][][]; ySeq: number[] } {
  const XSeq: number[][][] = [];
  const ySeq: number[] = [];
  for (let i = windowSize; i < X.length; i++) {
    XSeq.push(X.slice(i - windowSize, i));
    ySeq.push(y[i]);
  }
  return { XSeq, ySeq };
}
