// Authentic Regularized Gradient Boosted Regression Trees (XGBoost-style)
// Uses second-order Taylor objective with L2 leaf regularization (lambda) and exact greedy split gain.

interface BoostTreeNode {
  isLeaf: boolean;
  weight: number;
  featureIndex: number;
  threshold: number;
  left: BoostTreeNode | null;
  right: BoostTreeNode | null;
}

export interface XGBoostConfig {
  nEstimators: number;
  learningRate: number;
  maxDepth: number;
  subsample: number;
  colsampleBytree: number;
  regLambda: number;
  minChildWeight: number;
  seed?: number;
}

export interface XGBoostTrainResult {
  predict: (X: number[][]) => number[];
  featureImportances: number[];
  trainRmseHistory: number[];
  valRmseHistory: number[];
}

function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function rmse(yTrue: number[], yPred: number[]): number {
  let sq = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const d = yTrue[i] - yPred[i];
    sq += d * d;
  }
  return Math.sqrt(sq / Math.max(1, yTrue.length));
}

function buildBoostTree(
  X: number[][],
  gradients: number[],
  indices: number[],
  featureSubset: number[],
  depth: number,
  config: XGBoostConfig,
  gainAccumulator: number[]
): BoostTreeNode {
  const n = indices.length;
  // For squared error loss L = 0.5*(y_hat - y)^2, hessian h_i = 1, so H = n
  let G = 0;
  for (let i = 0; i < n; i++) {
    G += gradients[indices[i]];
  }
  const H = n;
  const leafWeight = -G / (H + config.regLambda);

  if (depth >= config.maxDepth || n < Math.max(2, config.minChildWeight * 2)) {
    return {
      isLeaf: true,
      weight: leafWeight,
      featureIndex: -1,
      threshold: 0,
      left: null,
      right: null,
    };
  }

  const parentScore = (G * G) / (H + config.regLambda);
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;
  let bestSplitPos = -1;
  let bestSorted: number[] = [];

  for (const fIdx of featureSubset) {
    const sorted = [...indices].sort((a, b) => X[a][fIdx] - X[b][fIdx]);
    let GL = 0;
    let HL = 0;

    for (let pos = 0; pos < n - 1; pos++) {
      const idx = sorted[pos];
      const nextIdx = sorted[pos + 1];
      GL += gradients[idx];
      HL += 1;

      // Skip identical feature values
      if (X[idx][fIdx] === X[nextIdx][fIdx]) continue;

      const HR = H - HL;
      if (HL < config.minChildWeight || HR < config.minChildWeight) continue;

      const GR = G - GL;
      const gain =
        0.5 *
        ((GL * GL) / (HL + config.regLambda) +
          (GR * GR) / (HR + config.regLambda) -
          parentScore);

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = 0.5 * (X[idx][fIdx] + X[nextIdx][fIdx]);
        bestSplitPos = pos;
        bestSorted = sorted;
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-8) {
    return {
      isLeaf: true,
      weight: leafWeight,
      featureIndex: -1,
      threshold: 0,
      left: null,
      right: null,
    };
  }

  gainAccumulator[bestFeature] += bestGain;

  const leftIndices = bestSorted.slice(0, bestSplitPos + 1);
  const rightIndices = bestSorted.slice(bestSplitPos + 1);

  return {
    isLeaf: false,
    weight: leafWeight,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildBoostTree(
      X,
      gradients,
      leftIndices,
      featureSubset,
      depth + 1,
      config,
      gainAccumulator
    ),
    right: buildBoostTree(
      X,
      gradients,
      rightIndices,
      featureSubset,
      depth + 1,
      config,
      gainAccumulator
    ),
  };
}

function predictSingleTree(row: number[], node: BoostTreeNode): number {
  let curr: BoostTreeNode | null = node;
  while (curr && !curr.isLeaf) {
    curr = row[curr.featureIndex] <= curr.threshold ? curr.left : curr.right;
  }
  return curr ? curr.weight : 0;
}

export function trainXGBoostRegressor(
  XTrain: number[][],
  yTrain: number[],
  XVal: number[][],
  yVal: number[],
  partialConfig: Partial<XGBoostConfig> = {}
): XGBoostTrainResult {
  const config: XGBoostConfig = {
    nEstimators: partialConfig.nEstimators ?? 120,
    learningRate: partialConfig.learningRate ?? 0.05,
    maxDepth: partialConfig.maxDepth ?? 4,
    subsample: partialConfig.subsample ?? 0.85,
    colsampleBytree: partialConfig.colsampleBytree ?? 0.85,
    regLambda: partialConfig.regLambda ?? 1.5,
    minChildWeight: partialConfig.minChildWeight ?? 3,
    seed: partialConfig.seed ?? 42,
  };

  const nTrain = XTrain.length;
  const numFeatures = XTrain[0]?.length ?? 0;
  const rng = createRng(config.seed ?? 42);

  const baseScore =
    yTrain.reduce((acc, v) => acc + v, 0) / Math.max(1, nTrain);
  const trainPreds = new Array<number>(nTrain).fill(baseScore);
  const valPreds = new Array<number>(XVal.length).fill(baseScore);

  const trees: BoostTreeNode[] = [];
  const gainAccumulator = new Array<number>(numFeatures).fill(0);
  const trainRmseHistory: number[] = [];
  const valRmseHistory: number[] = [];

  const sampleCount = Math.max(2, Math.floor(nTrain * config.subsample));
  const colCount = Math.max(1, Math.floor(numFeatures * config.colsampleBytree));

  for (let round = 0; round < config.nEstimators; round++) {
    // Gradient of 0.5 * (y_hat - y)^2 wrt y_hat is (y_hat - y)
    const gradients = new Array<number>(nTrain);
    for (let i = 0; i < nTrain; i++) {
      gradients[i] = trainPreds[i] - yTrain[i];
    }

    // Row subsample
    const allRowIdx = Array.from({ length: nTrain }, (_, i) => i);
    for (let i = 0; i < sampleCount; i++) {
      const r = i + Math.floor(rng() * (nTrain - i));
      [allRowIdx[i], allRowIdx[r]] = [allRowIdx[r], allRowIdx[i]];
    }
    const rowSubset = allRowIdx.slice(0, sampleCount);

    // Feature subsample
    const allFeatIdx = Array.from({ length: numFeatures }, (_, i) => i);
    for (let i = 0; i < colCount; i++) {
      const r = i + Math.floor(rng() * (numFeatures - i));
      [allFeatIdx[i], allFeatIdx[r]] = [allFeatIdx[r], allFeatIdx[i]];
    }
    const featSubset = allFeatIdx.slice(0, colCount);

    const tree = buildBoostTree(
      XTrain,
      gradients,
      rowSubset,
      featSubset,
      0,
      config,
      gainAccumulator
    );
    trees.push(tree);

    for (let i = 0; i < nTrain; i++) {
      trainPreds[i] += config.learningRate * predictSingleTree(XTrain[i], tree);
    }
    for (let i = 0; i < XVal.length; i++) {
      valPreds[i] += config.learningRate * predictSingleTree(XVal[i], tree);
    }

    if (round % 4 === 0 || round === config.nEstimators - 1) {
      trainRmseHistory.push(Number(rmse(yTrain, trainPreds).toFixed(5)));
      if (XVal.length > 0) {
        valRmseHistory.push(Number(rmse(yVal, valPreds).toFixed(5)));
      }
    }
  }

  const totalGain = gainAccumulator.reduce((a, b) => a + b, 0) || 1;
  const featureImportances = gainAccumulator.map((g) => g / totalGain);

  const predict = (X: number[][]) =>
    X.map((row) => {
      let pred = baseScore;
      for (let t = 0; t < trees.length; t++) {
        pred += config.learningRate * predictSingleTree(row, trees[t]);
      }
      return pred;
    });

  return {
    predict,
    featureImportances,
    trainRmseHistory,
    valRmseHistory,
  };
}
