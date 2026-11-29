import { useCallback, useEffect, useRef, useState } from 'react';
import { BacktestView } from './components/BacktestView';
import { ControlStrip } from './components/ControlStrip';
import { EdaAnomaliesView } from './components/EdaAnomaliesView';
import { FeaturesView } from './components/FeaturesView';
import { OverviewView } from './components/OverviewView';
import { TopBar } from './components/TopBar';
import type {
  ActiveTab,
  AssetDefinition,
  EdaResponse,
  TrainingResult,
} from './types';

const DEFAULT_ASSETS: AssetDefinition[] = [
  { symbol: 'BTCUSDT', coinId: 'bitcoin', name: 'Bitcoin', ticker: 'BTC' },
  { symbol: 'ETHUSDT', coinId: 'ethereum', name: 'Ethereum', ticker: 'ETH' },
  { symbol: 'SOLUSDT', coinId: 'solana', name: 'Solana', ticker: 'SOL' },
  { symbol: 'BNBUSDT', coinId: 'binancecoin', name: 'BNB', ticker: 'BNB' },
  { symbol: 'XRPUSDT', coinId: 'ripple', name: 'XRP', ticker: 'XRP' },
  { symbol: 'ADAUSDT', coinId: 'cardano', name: 'Cardano', ticker: 'ADA' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('overview');
  const [assets, setAssets] = useState<AssetDefinition[]>(DEFAULT_ASSETS);
  const [selectedAsset, setSelectedAsset] = useState<AssetDefinition>(DEFAULT_ASSETS[0]);

  const [days, setDays] = useState<number>(365);
  const [windowSize, setWindowSize] = useState<number>(10);
  const [testRatio, setTestRatio] = useState<number>(0.2);
  const [epochs, setEpochs] = useState<number>(12);
  const [xgbTrees, setXgbTrees] = useState<number>(120);
  const [contamination, setContamination] = useState<number>(0.04);

  const [eda, setEda] = useState<EdaResponse | null>(null);
  const [training, setTraining] = useState<TrainingResult | null>(null);
  const [isLoadingEda, setIsLoadingEda] = useState<boolean>(true);
  const [isTraining, setIsTraining] = useState<boolean>(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const requestSeqRef = useRef<number>(0);

  // Load supported assets + live 24h prices
  useEffect(() => {
    fetch('/api/data/assets')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data?.assets && Array.isArray(data.assets)) {
          setAssets(data.assets);
        }
      })
      .catch(() => {
        // Keep default asset list if ticker batch fails
      });
  }, []);

  const loadPipeline = useCallback(
    async (forceRetrain = false) => {
      const seqId = ++requestSeqRef.current;
      setErrorMessage(null);
      setIsLoadingEda(true);
      setIsTraining(true);

      const edaParams = new URLSearchParams({
        symbol: selectedAsset.symbol,
        coinId: selectedAsset.coinId,
        days: String(days),
        contamination: String(contamination),
      });

      const edaPromise = fetch(`/api/data/eda?${edaParams.toString()}`).then(
        async (res) => {
          const json = await res.json();
          if (!res.ok) throw new Error(json.error || `EDA request failed (${res.status})`);
          return json as EdaResponse;
        }
      );

      const mlPromise = fetch('/api/ml/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          symbol: selectedAsset.symbol,
          coinId: selectedAsset.coinId,
          days,
          windowSize,
          testRatio,
          epochs,
          xgbTrees,
          contamination,
          force: forceRetrain,
        }),
      }).then(async (res) => {
        const json = await res.json();
        if (!res.ok) throw new Error(json.error || `ML training failed (${res.status})`);
        return json as TrainingResult;
      });

      try {
        const edaResult = await edaPromise;
        if (seqId !== requestSeqRef.current) return;
        setEda(edaResult);
      } catch (err) {
        if (seqId !== requestSeqRef.current) return;
        setErrorMessage(err instanceof Error ? err.message : String(err));
      } finally {
        if (seqId === requestSeqRef.current) {
          setIsLoadingEda(false);
        }
      }

      try {
        const mlResult = await mlPromise;
        if (seqId !== requestSeqRef.current) return;
        setTraining(mlResult);
      } catch (err) {
        if (seqId !== requestSeqRef.current) return;
        setErrorMessage(err instanceof Error ? err.message : String(err));
      } finally {
        if (seqId === requestSeqRef.current) {
          setIsTraining(false);
        }
      }
    },
    [selectedAsset, days, windowSize, testRatio, epochs, xgbTrees, contamination]
  );

  // Trigger pipeline load when primary controls change (asset, lookback, window, contamination)
  useEffect(() => {
    void loadPipeline(false);
  }, [selectedAsset.symbol, days, windowSize, contamination]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="min-h-screen flex flex-col bg-[#0B111E] text-slate-100">
      <TopBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        onTrainModels={() => void loadPipeline(true)}
        isTraining={isTraining}
      />

      <ControlStrip
        assets={assets}
        selectedSymbol={selectedAsset.symbol}
        onSelectAsset={(asset) => setSelectedAsset(asset)}
        days={days}
        onDaysChange={setDays}
        windowSize={windowSize}
        onWindowSizeChange={setWindowSize}
        contamination={contamination}
        onContaminationChange={setContamination}
        backtestRows={training?.backtest ?? []}
      />

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-6 py-6">
        {errorMessage && (
          <div
            role="alert"
            className="mb-6 flex flex-wrap items-center justify-between gap-4 rounded-lg border border-rose-500/40 bg-rose-950/30 px-4 py-3 text-sm text-rose-200"
          >
            <span>{errorMessage}</span>
            <button
              type="button"
              onClick={() => void loadPipeline(true)}
              className="min-h-[36px] rounded-md border border-rose-400/40 px-3 py-1 text-xs font-medium text-rose-100 hover:bg-rose-900/40"
            >
              Retry Pipeline
            </button>
          </div>
        )}

        {activeTab === 'overview' && (
          <OverviewView
            eda={eda}
            training={training}
            isTraining={isTraining}
            onTrainModels={() => void loadPipeline(true)}
          />
        )}

        {activeTab === 'eda' && (
          <EdaAnomaliesView eda={eda} isLoading={isLoadingEda} />
        )}

        {activeTab === 'backtest' && (
          <BacktestView
            training={training}
            testRatio={testRatio}
            onTestRatioChange={setTestRatio}
            epochs={epochs}
            onEpochsChange={setEpochs}
            xgbTrees={xgbTrees}
            onXgbTreesChange={setXgbTrees}
            isTraining={isTraining}
            onRetrain={() => void loadPipeline(true)}
          />
        )}

        {activeTab === 'features' && (
          <FeaturesView eda={eda} training={training} />
        )}
      </main>

      <footer className="border-t border-slate-800/80 bg-[#0B111E] py-4">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-6 text-xs text-slate-500">
          <span>Meridian Quant · Quantitative Market Forecasting</span>
          <span>
            Binance Spot API · CoinGecko Market Data · XGBoost, TensorFlow LSTM/GRU &amp; Isolation Forest
          </span>
        </div>
      </footer>
    </div>
  );
}
