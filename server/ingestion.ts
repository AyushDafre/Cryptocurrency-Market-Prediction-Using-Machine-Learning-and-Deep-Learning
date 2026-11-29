import type { AssetDefinition, RawCandle } from './types.ts';

export const SUPPORTED_ASSETS: AssetDefinition[] = [
  { symbol: 'BTCUSDT', coinId: 'bitcoin', name: 'Bitcoin', ticker: 'BTC' },
  { symbol: 'ETHUSDT', coinId: 'ethereum', name: 'Ethereum', ticker: 'ETH' },
  { symbol: 'SOLUSDT', coinId: 'solana', name: 'Solana', ticker: 'SOL' },
  { symbol: 'BNBUSDT', coinId: 'binancecoin', name: 'BNB', ticker: 'BNB' },
  { symbol: 'XRPUSDT', coinId: 'ripple', name: 'XRP', ticker: 'XRP' },
  { symbol: 'ADAUSDT', coinId: 'cardano', name: 'Cardano', ticker: 'ADA' },
];

export function resolveAsset(symbol: string, coinId?: string): AssetDefinition {
  const upper = (symbol || 'BTCUSDT').toUpperCase();
  const found = SUPPORTED_ASSETS.find((a) => a.symbol === upper);
  if (found) return found;
  return {
    symbol: upper,
    coinId: (coinId || 'bitcoin').toLowerCase(),
    name: upper.replace('USDT', ''),
    ticker: upper.replace('USDT', ''),
  };
}

interface CacheEntry<T> {
  value: T;
  expiresAt: number;
}

const datasetCache = new Map<string, CacheEntry<{ candles: RawCandle[]; ohlcvSource: string; marketCapSource: string }>>();
const tickerCache = new Map<string, CacheEntry<{
  lastPrice: number;
  priceChangePercent: number;
  highPrice: number;
  lowPrice: number;
  quoteVolume: number;
}>>();

const CACHE_TTL_MS = 3 * 60 * 1000; // 3 minutes

const BINANCE_ENDPOINTS = [
  'https://api.binance.com/api/v3',
  'https://data-api.binance.vision/api/v3',
];

async function fetchJsonWithTimeout<T>(url: string, timeoutMs = 10000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        'User-Agent': 'MeridianQuant/1.0',
      },
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} from ${new URL(url).hostname}`);
    }
    return (await resp.json()) as T;
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchBinanceOHLCV(
  symbol: string,
  days: number
): Promise<{ rows: Array<Omit<RawCandle, 'marketCap'>>; source: string }> {
  const limit = Math.min(Math.max(days, 60), 1000);
  let lastError: unknown = null;

  for (const base of BINANCE_ENDPOINTS) {
    try {
      const url = `${base}/klines?symbol=${encodeURIComponent(symbol.toUpperCase())}&interval=1d&limit=${limit}`;
      const raw = await fetchJsonWithTimeout<Array<Array<string | number>>>(url, 10000);
      if (!Array.isArray(raw) || raw.length === 0) {
        throw new Error('Empty klines array');
      }

      const rows = raw.map((k) => {
        const openTimeMs = Number(k[0]);
        const date = new Date(openTimeMs).toISOString().slice(0, 10);
        return {
          date,
          open: Number(k[1]),
          high: Number(k[2]),
          low: Number(k[3]),
          close: Number(k[4]),
          volume: Number(k[5]),
          numTrades: Number(k[8]),
        };
      });

      return { rows, source: new URL(base).hostname };
    } catch (err) {
      lastError = err;
    }
  }

  throw new Error(`Failed to fetch Binance OHLCV for ${symbol}: ${String(lastError)}`);
}

export async function fetchBinance24hTicker(symbol: string): Promise<{
  lastPrice: number;
  priceChangePercent: number;
  highPrice: number;
  lowPrice: number;
  quoteVolume: number;
}> {
  const key = symbol.toUpperCase();
  const cached = tickerCache.get(key);
  if (cached && cached.expiresAt > Date.now()) {
    return cached.value;
  }

  for (const base of BINANCE_ENDPOINTS) {
    try {
      const url = `${base}/ticker/24hr?symbol=${encodeURIComponent(key)}`;
      const data = await fetchJsonWithTimeout<Record<string, string>>(url, 8000);
      const result = {
        lastPrice: Number(data.lastPrice),
        priceChangePercent: Number(data.priceChangePercent),
        highPrice: Number(data.highPrice),
        lowPrice: Number(data.lowPrice),
        quoteVolume: Number(data.quoteVolume),
      };
      tickerCache.set(key, { value: result, expiresAt: Date.now() + 30 * 1000 });
      return result;
    } catch {
      // try next mirror
    }
  }

  throw new Error(`Unable to fetch 24h ticker for ${symbol}`);
}

export async function fetchCoinGeckoMarketCaps(
  coinId: string,
  days: number
): Promise<Map<string, number>> {
  // CoinGecko free tier caps daily market_chart at 365 days
  const cgDays = Math.min(Math.max(days, 30), 365);
  const url = `https://api.coingecko.com/api/v3/coins/${encodeURIComponent(coinId.toLowerCase())}/market_chart?vs_currency=usd&days=${cgDays}&interval=daily`;
  const data = await fetchJsonWithTimeout<{ market_caps?: Array<[number, number]> }>(url, 10000);
  const map = new Map<string, number>();

  if (Array.isArray(data.market_caps)) {
    for (const [ts, cap] of data.market_caps) {
      const date = new Date(ts).toISOString().slice(0, 10);
      if (Number.isFinite(cap) && cap > 0) {
        map.set(date, cap);
      }
    }
  }
  return map;
}

export async function buildMarketDataset(
  symbol: string,
  coinId: string,
  days: number
): Promise<{ candles: RawCandle[]; ohlcvSource: string; marketCapSource: string }> {
  const cacheKey = `${symbol.toUpperCase()}:${coinId.toLowerCase()}:${days}`;
  const cached = datasetCache.get(cacheKey);
  if (cached && cached.expiresAt > Date.now()) {
    return cached.value;
  }

  const binanceRes = await fetchBinanceOHLCV(symbol, days);
  let cgMap = new Map<string, number>();
  let marketCapSource = 'api.coingecko.com';

  try {
    cgMap = await fetchCoinGeckoMarketCaps(coinId, days);
    if (cgMap.size === 0) {
      marketCapSource = 'Derived (Close × Circulating Proxy)';
    }
  } catch {
    marketCapSource = 'Derived (Close × Volume Proxy)';
  }

  // Merge and forward/back-fill CoinGecko market caps where Binance window exceeds 365 days
  let lastKnownCap = 0;
  let firstKnownCap = 0;
  let firstKnownClose = 0;
  for (const row of binanceRes.rows) {
    const cap = cgMap.get(row.date);
    if (cap && cap > 0) {
      firstKnownCap = cap;
      firstKnownClose = row.close;
      break;
    }
  }

  const candles: RawCandle[] = binanceRes.rows.map((row) => {
    const directCap = cgMap.get(row.date);
    let marketCap = 0;
    if (directCap && directCap > 0) {
      marketCap = directCap;
      lastKnownCap = directCap;
    } else if (lastKnownCap > 0) {
      marketCap = lastKnownCap;
    } else if (firstKnownCap > 0 && firstKnownClose > 0) {
      // Scale earliest CoinGecko cap proportionally by close price for >365d history
      marketCap = firstKnownCap * (row.close / firstKnownClose);
    } else {
      marketCap = row.close * row.volume;
    }

    return {
      ...row,
      marketCap,
    };
  });

  const payload = {
    candles,
    ohlcvSource: binanceRes.source,
    marketCapSource,
  };
  datasetCache.set(cacheKey, { value: payload, expiresAt: Date.now() + CACHE_TTL_MS });
  return payload;
}
