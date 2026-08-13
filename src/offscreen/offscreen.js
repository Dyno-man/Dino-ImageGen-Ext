import { AutoImageProcessor, AutoModelForImageClassification, env, RawImage } from '@huggingface/transformers';
import { MESSAGE, MODEL } from '../shared/constants.js';
import { calibrateDecisionScore, computePixelSignals, fuseEvidence, inspectEncodedImage } from '../analysis/forensics.js';

env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = chrome.runtime.getURL('models/');
env.backends.onnx.wasm.wasmPaths = chrome.runtime.getURL('wasm/');
env.backends.onnx.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);

let detectorPromise;
let modelState = { state: 'cold', backend: 'WebGPU', error: null };
let analysisQueue = Promise.resolve();

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === MESSAGE.OFFSCREEN_ANALYZE) {
    enqueueAnalysis(message.payload).then(sendResponse).catch((error) => {
      sendResponse({ ok: false, error: humanizeError(error) });
    });
    return true;
  }
  if (message.type === MESSAGE.WARM_MODEL) {
    getDetector().then(() => sendResponse({ ok: true, ...modelState })).catch((error) => {
      sendResponse({ ok: false, ...modelState, error: humanizeError(error) });
    });
    return true;
  }
  if (message.type === MESSAGE.MODEL_STATUS) {
    sendResponse({ ok: true, ...modelState });
  }
});

function enqueueAnalysis(payload) {
  const task = analysisQueue.then(() => analyzeImage(payload));
  analysisQueue = task.catch(() => undefined);
  return task;
}

async function getDetector() {
  if (!detectorPromise) {
    modelState = { state: 'loading', backend: 'WebGPU', error: null };
    detectorPromise = Promise.all([
      AutoImageProcessor.from_pretrained(MODEL.id),
      AutoModelForImageClassification.from_pretrained(MODEL.id, {
        dtype: MODEL.dtype,
        device: 'webgpu'
      })
    ]).then(([processor, model]) => {
      modelState = { state: 'ready', backend: 'WebGPU', error: null };
      return { processor, model };
    }).catch((error) => {
      detectorPromise = undefined;
      modelState = { state: 'error', backend: 'WebGPU', error: humanizeError(error) };
      throw error;
    });
  }
  return detectorPromise;
}

async function analyzeImage({ source, fallbackDataUrl, requestId }) {
  const startedAt = performance.now();
  const response = await fetchImage(source, fallbackDataUrl);
  const buffer = await response.arrayBuffer();
  const mimeType = response.headers?.get?.('content-type') || guessMimeType(source);
  const blob = new Blob([buffer], { type: mimeType });
  const rawImage = await RawImage.fromBlob(blob);
  const decodedAt = performance.now();
  const { processor, model } = await getDetector();
  const inputs = await processor(rawImage);
  const preprocessedAt = performance.now();
  const output = await model(inputs);
  const inferredAt = performance.now();
  const encoded = inspectEncodedImage(buffer, mimeType);
  const pixel = computePixelSignals(await toImageData(blob));
  const inspectedAt = performance.now();
  const elapsedMs = Math.round(inspectedAt - startedAt);
  const modelAiScore = sigmoid(Number(output.logits.data[0]));
  const score = calibrateDecisionScore(
    fuseEvidence(modelAiScore, encoded, pixel),
    MODEL.calibration.rawThreshold,
    MODEL.calibration.displayThreshold
  );
  return {
    ok: true,
    requestId,
    score,
    modelScore: modelAiScore,
    model: MODEL.id,
    backend: modelState.backend,
    format: encoded.format,
    dimensions: { width: rawImage.width, height: rawImage.height },
    evidence: [...encoded.evidence, ...encoded.watermarks, ...encoded.provenance, ...pixel.signals],
    watermarks: encoded.watermarks,
    provenance: encoded.provenance,
    elapsedMs,
    averageBatchMs: elapsedMs,
    batchSize: 1,
    timings: {
      fetchDecodeMs: Math.round(decodedAt - startedAt),
      preprocessMs: Math.round(preprocessedAt - decodedAt),
      modelMs: Math.round(inferredAt - preprocessedAt),
      forensicsMs: Math.round(inspectedAt - inferredAt)
    }
  };
}

async function fetchImage(source, fallbackDataUrl) {
  for (const candidate of [source, fallbackDataUrl]) {
    if (!candidate) continue;
    try {
      const response = await fetch(candidate, { credentials: 'omit', cache: 'force-cache' });
      if (response.ok) return response;
    } catch {}
  }
  throw new Error('The image could not be read. It may be protected by the website.');
}

async function toImageData(blob) {
  const bitmap = await createImageBitmap(blob);
  const scale = Math.min(1, 256 / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(8, Math.round(bitmap.width * scale));
  const height = Math.max(8, Math.round(bitmap.height * scale));
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return context.getImageData(0, 0, width, height);
}

function sigmoid(value) {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const exponential = Math.exp(value);
  return exponential / (1 + exponential);
}

function guessMimeType(source = '') {
  if (/\.png(?:$|\?)/i.test(source)) return 'image/png';
  if (/\.webp(?:$|\?)/i.test(source)) return 'image/webp';
  if (/\.avif(?:$|\?)/i.test(source)) return 'image/avif';
  return 'image/jpeg';
}

function humanizeError(error) {
  const message = error instanceof Error ? error.message : String(error);
  if (/not found|404|no available backend|failed to fetch/i.test(message)) {
    return `The local detector model could not be loaded. ${message}`;
  }
  return message;
}
