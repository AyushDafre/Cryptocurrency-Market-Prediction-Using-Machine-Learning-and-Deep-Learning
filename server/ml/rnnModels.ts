import * as tf from '@tensorflow/tfjs';

export interface RnnTrainingOutput {
  testPredictionsScaled: number[];
  nextDayPredictionScaled: number;
  lossHistory: number[];
  valLossHistory: number[];
  trainTimeMs: number;
}

function buildRnnModel(
  cellType: 'LSTM' | 'GRU',
  windowSize: number,
  numFeatures: number
): tf.Sequential {
  const model = tf.sequential();

  if (cellType === 'LSTM') {
    model.add(
      tf.layers.lstm({
        units: 20,
        returnSequences: false,
        inputShape: [windowSize, numFeatures],
        kernelInitializer: 'glorotUniform',
      })
    );
  } else {
    model.add(
      tf.layers.gru({
        units: 20,
        returnSequences: false,
        inputShape: [windowSize, numFeatures],
        kernelInitializer: 'glorotUniform',
      })
    );
  }

  model.add(tf.layers.dropout({ rate: 0.15 }));
  model.add(tf.layers.dense({ units: 8, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 1 }));

  model.compile({
    optimizer: tf.train.adam(0.006),
    loss: 'meanSquaredError',
  });

  return model;
}

export async function trainAndPredictRnn(
  cellType: 'LSTM' | 'GRU',
  XTrainSeq: number[][][],
  yTrainSeq: number[],
  XTestSeq: number[][][],
  XNextSeq: number[][][],
  epochs = 12
): Promise<RnnTrainingOutput> {
  const start = Date.now();
  const windowSize = XTrainSeq[0].length;
  const numFeatures = XTrainSeq[0][0].length;

  const model = buildRnnModel(cellType, windowSize, numFeatures);

  // Chronological validation split (last 15% of train sequences)
  const valSplitIdx = Math.max(
    Math.floor(XTrainSeq.length * 0.85),
    XTrainSeq.length - Math.max(8, Math.floor(XTrainSeq.length * 0.15))
  );

  const xTrainTensor = tf.tensor3d(XTrainSeq.slice(0, valSplitIdx));
  const yTrainTensor = tf.tensor2d(
    yTrainSeq.slice(0, valSplitIdx).map((v) => [v])
  );
  const xValTensor = tf.tensor3d(XTrainSeq.slice(valSplitIdx));
  const yValTensor = tf.tensor2d(yTrainSeq.slice(valSplitIdx).map((v) => [v]));

  const xTestTensor = tf.tensor3d(XTestSeq);
  const xNextTensor = tf.tensor3d(XNextSeq);

  const lossHistory: number[] = [];
  const valLossHistory: number[] = [];

  try {
    await model.fit(xTrainTensor, yTrainTensor, {
      epochs,
      batchSize: 64,
      shuffle: false,
      validationData: [xValTensor, yValTensor],
      verbose: 0,
      callbacks: {
        onEpochEnd: (_epoch, logs) => {
          if (logs) {
            lossHistory.push(Number((logs.loss ?? 0).toFixed(6)));
            valLossHistory.push(
              Number((logs.val_loss ?? logs.loss ?? 0).toFixed(6))
            );
          }
        },
      },
    });

    const testPredTensor = model.predict(xTestTensor) as tf.Tensor;
    const nextPredTensor = model.predict(xNextTensor) as tf.Tensor;

    const testPredData = await testPredTensor.data();
    const nextPredData = await nextPredTensor.data();

    testPredTensor.dispose();
    nextPredTensor.dispose();

    return {
      testPredictionsScaled: Array.from(testPredData),
      nextDayPredictionScaled: nextPredData[0],
      lossHistory,
      valLossHistory,
      trainTimeMs: Date.now() - start,
    };
  } finally {
    xTrainTensor.dispose();
    yTrainTensor.dispose();
    xValTensor.dispose();
    yValTensor.dispose();
    xTestTensor.dispose();
    xNextTensor.dispose();
    model.dispose();
  }
}
