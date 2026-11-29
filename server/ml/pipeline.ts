import { buildMarketDataset, resolveAsset } from '../ingestion.ts';
import {
  createSequences,
  engineerFeatures,
  extractFeatureMatrix,
  FEATURE_COLS,
  FEATURE_LABELS,
  fitMinMaxScaler,
} from '../preprocessing.ts';
import type {
  BacktestPoint,
  FeatureImportance,
  ModelMetrics,
  TrainingConfig,
  TrainingResult,
} from '../types.ts';
import { trainAndPredictRnn } from './rnnModels.ts';
import { trainXGBoostRegressor } from './xgboost.ts';

const trainingResultCache = new Map<string, TrainingResult>();

function configKey(cfg: TrainingConfig): string {
  return `${cfg.symbol.toUpperCase()}:${cfg.days}:${cfg.windowSize}:${cfg.testRatio}:${cfg.epochs}:${cfg.xgbTrees}:${cfg.contamination}`;
}

export function getCachedTrainingResult(
  cfg: TrainingConfig
): TrainingResult | null {
  return trainingResultCache.get(configKey(cfg)) ?? null;
}

function evaluatePredictions(
  yTrue: number[],
  yPred: number[],
  prevClose: number[],
  trainTimeMs: number
): ModelMetrics {
  const n = yTrue.length;
  let sqErr = 0;
  let absErr = 0;
  let absPctErr = 0;
  let dirHits = 0;

  const meanTrue = yTrue.reduce((a, b) => a + b, 0) / Math.max(1, n);
  let ssTot = 0;

  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    sqErr += err * err;
    absErr += Math.abs(err);
    absPctErr += Math.abs(err / Math.max(1e-9, yTrue[i]));
    ssTot += (yTrue[i] - meanTrue) ** 2;

    const actualDir = Math.sign(yTrue[i] - prevClose[i]);
    const predDir = Math.sign(yPred[i] - prevClose[i]);
    if (actualDir === predDir) {
      dirHits++;
    }
  }

  const rmseVal = Math.sqrt(sqErr / Math.max(1, n));
  const maeVal = absErr / Math.max(1, n);
  const mapeVal = (absPctErr / Math.max(1, n)) * 100;
  const r2Val = ssTot > 0 ? 1 - sqErr / ssTot : 0;
  const dirAcc = (dirHits / Math.max(1, n)) * 100;

  return {
    RMSE: Number(rmseVal.toFixed(2)),
    MAE: Number(maeVal.toFixed(2)),
    MAPE_pct: Number(mapeVal.toFixed(2)),
    R2: Number(r2Val.toFixed(4)),
    Directional_Accuracy_pct: Number(dirAcc.toFixed(2)),
    trainTimeMs,
  };
}

export async function runFullTrainingPipeline(
  partialConfig: Partial<TrainingConfig> = {},
  forceRetrain = false
): Promise<TrainingResult> {
  const asset = resolveAsset(
    partialConfig.symbol ?? 'BTCUSDT',
    partialConfig.coinId
  );

  const config: TrainingConfig = {
    symbol: asset.symbol,
    coinId: asset.coinId,
    days: Math.min(Math.max(partialConfig.days ?? 365, 180), 730),
    windowSize: Math.min(Math.max(partialConfig.windowSize ?? 10, 5), 30),
    testRatio: Math.min(Math.max(partialConfig.testRatio ?? 0.2, 0.1), 0.35),
    epochs: Math.min(Math.max(partialConfig.epochs ?? 12, 6), 40),
    xgbTrees: Math.min(Math.max(partialConfig.xgbTrees ?? 120, 40), 250),
    contamination: Math.min(
      Math.max(partialConfig.contamination ?? 0.04, 0.01),
      0.1
    ),
  };

  if (!forceRetrain) {
    const cached = getCachedTrainingResult(config);
    if (cached) return cached;
  }

  const dataset = await buildMarketDataset(
    config.symbol,
    config.coinId,
    config.days
  );
  const { allRows, trainableRows } = engineerFeatures(
    dataset.candles,
    config.contamination
  );

  if (trainableRows.length < config.windowSize + 40) {
    throw new Error(
      `Insufficient historical records (${trainableRows.length}) for window size ${config.windowSize}.`
    );
  }

  // Chronological train / test split (zero data leakage)
  const splitIdx = Math.floor(trainableRows.length * (1 - config.testRatio));
  const trainRows = trainableRows.slice(0, splitIdx);
  const testRows = trainableRows.slice(splitIdx);

  const XTrainRaw = extractFeatureMatrix(trainRows);
  const XTestRaw = extractFeatureMatrix(testRows);
  const XAllRaw = extractFeatureMatrix(allRows);

  const yTrainRaw = trainRows.map((r) => Number(r.target_next_close));
  const yTestRaw = testRows.map((r) => Number(r.target_next_close));

  const scalerX = fitMinMaxScaler(XTrainRaw);
  const scalerY = fitMinMaxScaler(yTrainRaw.map((v) => [v]));

  const XTrainScaled = scalerX.transformMatrix(XTrainRaw);
  const XTestScaled = scalerX.transformMatrix(XTestRaw);
  const XLatestWindowScaled = scalerX.transformMatrix(
    XAllRaw.slice(-config.windowSize)
  );

  const yTrainScaled = scalerY.transformVector(yTrainRaw);
  const yTestScaled = scalerY.transformVector(yTestRaw);

  // 1. Train XGBoost Regressor (uses tabular feature vectors)
  const xgbStart = Date.now();
  const xgbModel = trainXGBoostRegressor(
    XTrainScaled,
    yTrainScaled,
    XTestScaled,
    yTestScaled,
    {
      nEstimators: config.xgbTrees,
      learningRate: 0.05,
      maxDepth: 4,
      subsample: 0.85,
      colsampleBytree: 0.85,
      regLambda: 1.5,
      minChildWeight: 3,
      seed: 42,
    }
  );
  const xgbPredScaled = xgbModel.predict(XTestScaled);
  const xgbPred = scalerY.inverseVector(xgbPredScaled);
  const xgbNextScaled = xgbModel.predict([
    XLatestWindowScaled[XLatestWindowScaled.length - 1],
  ])[0];
  const xgbNextPrice = scalerY.inverseVector([xgbNextScaled])[0];
  const xgbTimeMs = Date.now() - xgbStart;

  // 2. Prepare 3D sequences for TensorFlow.js LSTM & GRU
  // Prepend last `windowSize` training rows to test so the first test sample has full context
  const { XSeq: XTrainSeq, ySeq: yTrainSeq } = createSequences(
    XTrainScaled,
    yTrainScaled,
    config.windowSize
  );
  const XTestCombined = [
    ...XTrainScaled.slice(-config.windowSize),
    ...XTestScaled,
  ];
  const yTestCombined = [
    ...yTrainScaled.slice(-config.windowSize),
    ...yTestScaled,
  ];
  const { XSeq: XTestSeq } = createSequences(
    XTestCombined,
    yTestCombined,
    config.windowSize
  );
  const XNextSeq = [XLatestWindowScaled];

  // Train LSTM & GRU sequentially to keep TF.js backend state crisp
  const lstmOut = await trainAndPredictRnn(
    'LSTM',
    XTrainSeq,
    yTrainSeq,
    XTestSeq,
    XNextSeq,
    config.epochs
  );
  const gruOut = await trainAndPredictRnn(
    'GRU',
    XTrainSeq,
    yTrainSeq,
    XTestSeq,
    XNextSeq,
    config.epochs
  );

  const lstmPred = scalerY.inverseVector(lstmOut.testPredictionsScaled);
  const gruPred = scalerY.inverseVector(gruOut.testPredictionsScaled);

  const lstmNextPrice = scalerY.inverseVector([
    lstmOut.nextDayPredictionScaled,
  ])[0];
  const gruNextPrice = scalerY.inverseVector([
    gruOut.nextDayPredictionScaled,
  ])[0];

  const ensemblePred = testRows.map(
    (_, i) => (xgbPred[i] + lstmPred[i] + gruPred[i]) / 3
  );
  const ensembleNextPrice = (xgbNextPrice + lstmNextPrice + gruNextPrice) / 3;

  const prevCloses = testRows.map((r) => r.close);

  const metrics = {
    XGBoost: evaluatePredictions(yTestRaw, xgbPred, prevCloses, xgbTimeMs),
    LSTM: evaluatePredictions(
      yTestRaw,
      lstmPred,
      prevCloses,
      lstmOut.trainTimeMs
    ),
    GRU: evaluatePredictions(yTestRaw, gruPred, prevCloses, gruOut.trainTimeMs),
    Ensemble: evaluatePredictions(
      yTestRaw,
      ensemblePred,
      prevCloses,
      xgbTimeMs + lstmOut.trainTimeMs + gruOut.trainTimeMs
    ),
  };

  const backtest: BacktestPoint[] = testRows.map((row, i) => ({
    date: row.date,
    actual: Number(yTestRaw[i].toFixed(4)),
    prevClose: Number(row.close.toFixed(4)),
    xgboost: Number(xgbPred[i].toFixed(4)),
    lstm: Number(lstmPred[i].toFixed(4)),
    gru: Number(gruPred[i].toFixed(4)),
    ensemble: Number(ensemblePred[i].toFixed(4)),
    is_anomaly: row.is_anomaly,
  }));

  const featureImportances: FeatureImportance[] = FEATURE_COLS.map(
    (col, idx) => ({
      feature: String(col),
      label: FEATURE_LABELS[String(col)] ?? String(col),
      importance: Number(
        ((xgbModel.featureImportances[idx] ?? 0) * 100).toFixed(2)
      ),
    })
  ).sort((a, b) => b.importance - a.importance);

  const latestRow = allRows[allRows.length - 1];
  const currentClose = latestRow.close;

  const pctDelta = (pred: number) =>
    Number((((pred - currentClose) / Math.max(1e-9, currentClose)) * 100).toFixed(2));

  // Scale close index = 3 in FEATURE_COLS
  const closeIdx = FEATURE_COLS.indexOf('close');

  const result: TrainingResult = {
    config,
    asset,
    trainedAt: new Date().toISOString(),
    splitSummary: {
      totalSamples: trainableRows.length,
      trainSamples: trainRows.length,
      testSamples: testRows.length,
      trainDateRange: [trainRows[0].date, trainRows[trainRows.length - 1].date],
      testDateRange: [testRows[0].date, testRows[testRows.length - 1].date],
      scalerBounds: {
        closeMin: Number((scalerX.mins[closeIdx] ?? 0).toFixed(2)),
        closeMax: Number((scalerX.maxs[closeIdx] ?? 0).toFixed(2)),
        targetMin: Number((scalerY.mins[0] ?? 0).toFixed(2)),
        targetMax: Number((scalerY.maxs[0] ?? 0).toFixed(2)),
      },
    },
    metrics,
    backtest,
    trainingHistory: {
      lstmLoss: lstmOut.lossHistory,
      lstmValLoss: lstmOut.valLossHistory,
      gruLoss: gruOut.lossHistory,
      gruValLoss: gruOut.valLossHistory,
      xgbTrainRmse: xgbModel.trainRmseHistory,
      xgbValRmse: xgbModel.valRmseHistory,
    },
    featureImportances,
    nextDayForecast: {
      currentDate: latestRow.date,
      currentClose: Number(currentClose.toFixed(4)),
      isCurrentAnomalous: latestRow.is_anomaly === 1,
      currentAnomalyDriver: latestRow.anomaly_driver,
      currentAnomalyScore: latestRow.anomaly_score,
      predictions: {
        XGBoost: Number(xgbNextPrice.toFixed(4)),
        LSTM: Number(lstmNextPrice.toFixed(4)),
        GRU: Number(gruNextPrice.toFixed(4)),
        Ensemble_Average: Number(ensembleNextPrice.toFixed(4)),
      },
      deltasPct: {
        XGBoost: pctDelta(xgbNextPrice),
        LSTM: pctDelta(lstmNextPrice),
        GRU: pctDelta(gruNextPrice),
        Ensemble_Average: pctDelta(ensembleNextPrice),
      },
    },
  };

  trainingResultCache.set(configKey(config), result);
  return result;
}
