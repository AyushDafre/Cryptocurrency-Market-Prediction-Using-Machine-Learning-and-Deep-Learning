// Authentic Isolation Forest (Liu, Ting & Zhou, 2008)

interface ITreeNode {
  isLeaf: boolean;
  size: number;
  splitFeature: number;
  splitValue: number;
  left: ITreeNode | null;
  right: ITreeNode | null;
}

function createSeededRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function harmonicNumber(n: number): number {
  if (n <= 1) return 0;
  return Math.log(n - 1) + 0.5772156649;
}

function averagePathLength(n: number): number {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  return 2 * harmonicNumber(n) - (2 * (n - 1)) / n;
}

function buildITree(
  data: number[][],
  currentDepth: number,
  maxDepth: number,
  numFeatures: number,
  rng: () => number
): ITreeNode {
  if (currentDepth >= maxDepth || data.length <= 1) {
    return {
      isLeaf: true,
      size: data.length,
      splitFeature: -1,
      splitValue: 0,
      left: null,
      right: null,
    };
  }

  // Pick a random feature that has non-zero spread
  const candidateFeatures = Array.from({ length: numFeatures }, (_, i) => i);
  for (let i = candidateFeatures.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [candidateFeatures[i], candidateFeatures[j]] = [candidateFeatures[j], candidateFeatures[i]];
  }

  for (const featIdx of candidateFeatures) {
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let r = 0; r < data.length; r++) {
      const v = data[r][featIdx];
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }

    if (maxVal > minVal) {
      const splitVal = minVal + rng() * (maxVal - minVal);
      const leftData: number[][] = [];
      const rightData: number[][] = [];
      for (let r = 0; r < data.length; r++) {
        if (data[r][featIdx] < splitVal) {
          leftData.push(data[r]);
        } else {
          rightData.push(data[r]);
        }
      }

      return {
        isLeaf: false,
        size: data.length,
        splitFeature: featIdx,
        splitValue: splitVal,
        left: buildITree(leftData, currentDepth + 1, maxDepth, numFeatures, rng),
        right: buildITree(rightData, currentDepth + 1, maxDepth, numFeatures, rng),
      };
    }
  }

  return {
    isLeaf: true,
    size: data.length,
    splitFeature: -1,
    splitValue: 0,
    left: null,
    right: null,
  };
}

function pathLength(point: number[], node: ITreeNode, currentDepth: number): number {
  if (node.isLeaf || node.left === null || node.right === null) {
    return currentDepth + averagePathLength(node.size);
  }
  if (point[node.splitFeature] < node.splitValue) {
    return pathLength(point, node.left, currentDepth + 1);
  }
  return pathLength(point, node.right, currentDepth + 1);
}

export interface IsolationForestOutput {
  scores: number[]; // decision_function style: lower/negative = more anomalous
  rawAnomalyScores: number[]; // s(x, psi) in [0, 1], higher = more anomalous
  isAnomaly: number[]; // 1 = flagged anomaly, 0 = normal
  drivers: string[];
}

export function runIsolationForest(
  matrix: number[][],
  featureLabels: string[],
  contamination = 0.04,
  nTrees = 150,
  seed = 42
): IsolationForestOutput {
  const n = matrix.length;
  if (n === 0) {
    return { scores: [], rawAnomalyScores: [], isAnomaly: [], drivers: [] };
  }

  const numFeatures = matrix[0].length;
  const sampleSize = Math.min(256, n);
  const maxDepth = Math.max(1, Math.ceil(Math.log2(sampleSize)));
  const cPsi = Math.max(1e-6, averagePathLength(sampleSize));
  const rng = createSeededRng(seed);

  // Standardize features (z-score) so distance scales don't bias feature drivers & splits
  const means = new Array<number>(numFeatures).fill(0);
  const stds = new Array<number>(numFeatures).fill(1);
  for (let j = 0; j < numFeatures; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += matrix[i][j];
    means[j] = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const d = matrix[i][j] - means[j];
      sq += d * d;
    }
    stds[j] = Math.sqrt(sq / n) || 1;
  }

  const zMatrix = matrix.map((row) => row.map((v, j) => (v - means[j]) / stds[j]));

  const trees: ITreeNode[] = [];
  for (let t = 0; t < nTrees; t++) {
    // Subsample without replacement via partial Fisher-Yates
    const indices = Array.from({ length: n }, (_, i) => i);
    const subsample: number[][] = [];
    for (let k = 0; k < sampleSize; k++) {
      const randIdx = k + Math.floor(rng() * (n - k));
      [indices[k], indices[randIdx]] = [indices[randIdx], indices[k]];
      subsample.push(zMatrix[indices[k]]);
    }
    trees.push(buildITree(subsample, 0, maxDepth, numFeatures, rng));
  }

  const rawAnomalyScores = new Array<number>(n);
  const drivers = new Array<string>(n);

  for (let i = 0; i < n; i++) {
    let totalPath = 0;
    for (let t = 0; t < nTrees; t++) {
      totalPath += pathLength(zMatrix[i], trees[t], 0);
    }
    const meanPath = totalPath / nTrees;
    rawAnomalyScores[i] = Math.pow(2, -meanPath / cPsi);

    // Determine primary z-score driver for interpretability
    let maxAbsZ = -1;
    let maxFeatIdx = 0;
    for (let j = 0; j < numFeatures; j++) {
      const absZ = Math.abs(zMatrix[i][j]);
      if (absZ > maxAbsZ) {
        maxAbsZ = absZ;
        maxFeatIdx = j;
      }
    }
    drivers[i] = featureLabels[maxFeatIdx] || 'Multivariate Shift';
  }

  // Determine threshold based on contamination quantile
  const sortedScores = [...rawAnomalyScores].sort((a, b) => b - a);
  const anomalyCount = Math.max(1, Math.round(n * contamination));
  const threshold = sortedScores[Math.min(anomalyCount - 1, sortedScores.length - 1)];

  const isAnomaly = rawAnomalyScores.map((s) => (s >= threshold ? 1 : 0));
  // Center decision score around 0 (positive = normal, negative = anomaly, matching sklearn convention)
  const scores = rawAnomalyScores.map((s) => Number((threshold - s).toFixed(4)));

  return {
    scores,
    rawAnomalyScores: rawAnomalyScores.map((s) => Number(s.toFixed(4))),
    isAnomaly,
    drivers,
  };
}
