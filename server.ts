import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildMarketDataset,
  fetchBinance24hTicker,
  resolveAsset,
  SUPPORTED_ASSETS,
} from './server/ingestion.ts';
import { runFullTrainingPipeline } from './server/ml/pipeline.ts';
import { computeEdaStats, engineerFeatures } from './server/preprocessing.ts';
import type { EdaResponse, TrainingConfig, TrainingResult } from './server/types.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === 'production';

// Deduplicate concurrent training jobs for identical parameter keys
const inflightTraining = new Map<string, Promise<TrainingResult>>();

function parseTrainingConfig(
  src: Record<string, unknown>
): Partial<TrainingConfig> {
  const num = (v: unknown, fallback: number) => {
    const parsed = Number(v);
    return Number.isFinite(parsed) ? parsed : fallback;
  };
  return {
    symbol: typeof src.symbol === 'string' ? src.symbol : 'BTCUSDT',
    coinId: typeof src.coinId === 'string' ? src.coinId : undefined,
    days: num(src.days, 365),
    windowSize: num(src.windowSize, 10),
    testRatio: num(src.testRatio, 0.2),
    epochs: num(src.epochs, 12),
    xgbTrees: num(src.xgbTrees, 120),
    contamination: num(src.contamination, 0.04),
  };
}

async function startServer() {
  const app = express();
  app.use(express.json());

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', timestamp: new Date().toISOString() });
  });

  // Supported assets with live 24h market snapshot
  app.get('/api/data/assets', async (_req, res) => {
    try {
      const enriched = await Promise.all(
        SUPPORTED_ASSETS.map(async (asset) => {
          try {
            const ticker = await fetchBinance24hTicker(asset.symbol);
            return { ...asset, ticker24h: ticker };
          } catch {
            return { ...asset, ticker24h: null };
          }
        })
      );
      res.json({ assets: enriched });
    } catch (err) {
      res.status(500).json({ error: String(err) });
    }
  });

  // Market Data & Exploratory Data Analysis (EDA) + Isolation Forest Endpoint
  app.get('/api/data/eda', async (req, res) => {
    try {
      const symbol = String(req.query.symbol || 'BTCUSDT');
      const coinId = req.query.coinId ? String(req.query.coinId) : undefined;
      const days = Math.min(Math.max(Number(req.query.days || 365), 90), 730);
      const contamination = Math.min(
        Math.max(Number(req.query.contamination || 0.04), 0.01),
        0.1
      );

      const asset = resolveAsset(symbol, coinId);
      const [dataset, ticker24h] = await Promise.all([
        buildMarketDataset(asset.symbol, asset.coinId, days),
        fetchBinance24hTicker(asset.symbol).catch(() => ({
          lastPrice: 0,
          priceChangePercent: 0,
          highPrice: 0,
          lowPrice: 0,
          quoteVolume: 0,
        })),
      ]);

      const { allRows } = engineerFeatures(dataset.candles, contamination);
      const { stats, anomalies } = computeEdaStats(allRows);

      const latest = allRows[allRows.length - 1];
      const payload: EdaResponse = {
        asset,
        ticker24h:
          ticker24h.lastPrice > 0
            ? ticker24h
            : {
                lastPrice: latest?.close ?? 0,
                priceChangePercent: latest
                  ? Number(((Math.exp(latest.log_return) - 1) * 100).toFixed(2))
                  : 0,
                highPrice: latest?.high ?? 0,
                lowPrice: latest?.low ?? 0,
                quoteVolume: (latest?.volume ?? 0) * (latest?.close ?? 0),
              },
        stats,
        series: allRows,
        anomalies,
        dataSources: {
          ohlcv: dataset.ohlcvSource,
          marketCap: dataset.marketCapSource,
          fetchedAt: new Date().toISOString(),
        },
      };

      res.json(payload);
    } catch (err) {
      console.error('EDA error:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  // ML Training & Evaluation Endpoint (XGBoost + TensorFlow.js LSTM & GRU)
  app.post('/api/ml/train', async (req, res) => {
    try {
      const cfg = parseTrainingConfig((req.body ?? {}) as Record<string, unknown>);
      const force = Boolean((req.body as Record<string, unknown>)?.force);
      const key = JSON.stringify({ ...cfg, force });

      let job = inflightTraining.get(key);
      if (!job) {
        job = runFullTrainingPipeline(cfg, force).finally(() => {
          inflightTraining.delete(key);
        });
        inflightTraining.set(key, job);
      }

      const result = await job;
      res.json(result);
    } catch (err) {
      console.error('Training error:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/api/ml/results', async (req, res) => {
    try {
      const cfg = parseTrainingConfig(req.query as Record<string, unknown>);
      const key = JSON.stringify(cfg);

      let job = inflightTraining.get(key);
      if (!job) {
        job = runFullTrainingPipeline(cfg, false).finally(() => {
          inflightTraining.delete(key);
        });
        inflightTraining.set(key, job);
      }

      const result = await job;
      res.json(result);
    } catch (err) {
      console.error('ML results error:', err);
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found. Run npm run build.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Meridian Quant server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
