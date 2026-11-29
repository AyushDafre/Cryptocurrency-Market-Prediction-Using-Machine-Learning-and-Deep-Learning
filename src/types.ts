export interface AssetDefinition {
  symbol: string;
  coinId: string;
  name: string;
  ticker: string;
  ticker24h?: {
    lastPrice: number;
    priceChangePercent: number;
    highPrice: number;
    lowPrice: number;
    quoteVolume: number;
  } | null;
}

export interface EngineeredRow {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  numTrades: number;
  marketCap: number;
  log_return: number;
  volatility_7d: number;
  volatility_21d: number;
  sma_7: number;
  sma_21: number;
  ema_12: number;
  ema_26: number;
  macd: number;
  macd_signal: number;
  macd_hist: number;
  rsi_14: number;
  bb_upper: number;
  bb_lower: number;
  close_lag_1: number;
  close_lag_2: number;
  close_lag_3: number;
  close_lag_5: number;
  close_lag_7: number;
  target_next_close: number | null;
  anomaly_score: number;
  is_anomaly: number;
  anomaly_driver: string;
}

export interface EdaStats {
  total_records: number;
  date_range: [string, string];
  mean_close: number;
  median_close: number;
  std_close: number;
  min_close: number;
  max_close: number;
  annualized_volatility_pct: number;
  return_skewness: number;
  return_kurtosis: number;
  anomalies_detected: number;
  correlations_with_close: Record<string, number>;
  correlation_matrix: {
    labels: string[];
    values: number[][];
  };
}

export interface AnomalyRecord {
  date: string;
  close: number;
  volume: number;
  log_return_pct: number;
  volatility_7d_pct: number;
  rsi_14: number;
  anomaly_score: number;
  driver: string;
}

export interface EdaResponse {
  asset: AssetDefinition;
  ticker24h: {
    lastPrice: number;
    priceChangePercent: number;
    highPrice: number;
    lowPrice: number;
    quoteVolume: number;
  };
  stats: EdaStats;
  series: EngineeredRow[];
  anomalies: AnomalyRecord[];
  dataSources: {
    ohlcv: string;
    marketCap: string;
    fetchedAt: string;
  };
}

export interface ModelMetrics {
  RMSE: number;
  MAE: number;
  MAPE_pct: number;
  R2: number;
  Directional_Accuracy_pct: number;
  trainTimeMs: number;
}

export interface BacktestPoint {
  date: string;
  actual: number;
  prevClose: number;
  xgboost: number;
  lstm: number;
  gru: number;
  ensemble: number;
  is_anomaly: number;
}

export interface FeatureImportance {
  feature: string;
  label: string;
  importance: number;
}

export interface TrainingConfig {
  symbol: string;
  coinId: string;
  days: number;
  windowSize: number;
  testRatio: number;
  epochs: number;
  xgbTrees: number;
  contamination: number;
}

export interface TrainingResult {
  config: TrainingConfig;
  asset: AssetDefinition;
  trainedAt: string;
  splitSummary: {
    totalSamples: number;
    trainSamples: number;
    testSamples: number;
    trainDateRange: [string, string];
    testDateRange: [string, string];
    scalerBounds: {
      closeMin: number;
      closeMax: number;
      targetMin: number;
      targetMax: number;
    };
  };
  metrics: {
    XGBoost: ModelMetrics;
    LSTM: ModelMetrics;
    GRU: ModelMetrics;
    Ensemble: ModelMetrics;
  };
  backtest: BacktestPoint[];
  trainingHistory: {
    lstmLoss: number[];
    lstmValLoss: number[];
    gruLoss: number[];
    gruValLoss: number[];
    xgbTrainRmse: number[];
    xgbValRmse: number[];
  };
  featureImportances: FeatureImportance[];
  nextDayForecast: {
    currentDate: string;
    currentClose: number;
    isCurrentAnomalous: boolean;
    currentAnomalyDriver: string;
    currentAnomalyScore: number;
    predictions: {
      XGBoost: number;
      LSTM: number;
      GRU: number;
      Ensemble_Average: number;
    };
    deltasPct: {
      XGBoost: number;
      LSTM: number;
      GRU: number;
      Ensemble_Average: number;
    };
  };
}

export type ActiveTab = 'overview' | 'eda' | 'backtest' | 'features';
