export const MODEL_ID = 'Proofmark/proofmark-webwild-v3';
export const MODEL_UPSTREAM_ID = 'OwensLab/commfor-model-384';
export const MODEL_REVISION = '6076002bf0d9dd37537f965ee2f06f826c333b61';
export const MODEL_FILES = [
  'config.json',
  'preprocessor_config.json',
  'onnx/model_quantized.onnx'
];
export const MODEL_WEIGHT_SHA256 = 'ed17ceb332bef84d0adcc2fa537eef85ed3ac6fb32c30393c326321fbbe54683';

export const MODEL_ROOT = new URL('../public/models/', import.meta.url);
export const RUNTIME_FILES = [
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm'
];
export const RUNTIME_SOURCE_ROOT = new URL('../node_modules/@huggingface/transformers/dist/', import.meta.url);
export const RUNTIME_DESTINATION_ROOT = new URL('../public/wasm/', import.meta.url);
