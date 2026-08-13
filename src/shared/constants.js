export const MESSAGE = Object.freeze({
  ANALYZE_IMAGE: 'proofmark/analyze-image',
  OFFSCREEN_ANALYZE: 'proofmark/offscreen-analyze',
  MODEL_STATUS: 'proofmark/model-status',
  WARM_MODEL: 'proofmark/warm-model',
  PAGE_RESULT: 'proofmark/page-result',
  GET_PAGE_STATE: 'proofmark/get-page-state',
  RESCAN_PAGE: 'proofmark/rescan-page',
  SETTINGS_CHANGED: 'proofmark/settings-changed'
});

export const DEFAULT_SETTINGS = Object.freeze({
  enabled: true,
  threshold: 0.65,
  minimumDimension: 96,
  maxImagesPerPage: 40,
  showRealScores: true,
  aiImageAction: 'blur'
});

export const MODEL = Object.freeze({
  id: 'Proofmark/proofmark-webwild-v3',
  upstreamId: 'OwensLab/commfor-model-384',
  revision: '6076002bf0d9dd37537f965ee2f06f826c333b61',
  dtype: 'fp32',
  inputSize: 384,
  resizeSize: 440,
  outputActivation: 'sigmoid',
  license: 'MIT model; head trained on attributed public datasets',
  weightFile: 'onnx/model.onnx',
  sourceWeightSha256: 'b89f36275f3bf5e2b040eee36597a8f19db051bff9a473a9cf7b2466284fb387',
  weightSha256: '8987fb30001a8d3f687c4e02957cb058e3a1ae5e7b7d570f51db1a4ad028aab4',
  calibration: Object.freeze({
    rawThreshold: 0.36712706089019775,
    displayThreshold: 0.65
  })
});

export const MIN_ANALYZABLE_AREA = 96 * 96;
