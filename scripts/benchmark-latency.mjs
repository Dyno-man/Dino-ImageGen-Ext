import { readFile } from 'node:fs/promises';
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import { AutoImageProcessor, AutoModelForImageClassification, env, RawImage } from '@huggingface/transformers';
import sharp from 'sharp';
import { computePixelSignals, inspectEncodedImage } from '../src/analysis/forensics.js';
import { MODEL } from '../src/shared/constants.js';

const input = resolve(process.argv[2] || 'tests/fixture/unmarked.svg');
const iterations = Number(process.env.PROOFMARK_LATENCY_ITERATIONS || 30);
const warmups = Number(process.env.PROOFMARK_LATENCY_WARMUPS || 5);
const batchSize = Number(process.env.PROOFMARK_LATENCY_BATCH || 1);
const encodedBytes = /\.svg$/i.test(input)
  ? await sharp(input).png().toBuffer()
  : await readFile(input);

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = resolve('public/models') + '/';

const [processor, detector] = await Promise.all([
  AutoImageProcessor.from_pretrained(MODEL.id),
  AutoModelForImageClassification.from_pretrained(MODEL.id, { dtype: MODEL.dtype, device: 'cpu' })
]);

for (let index = 0; index < warmups; index += 1) await runOnce();
const rows = [];
for (let index = 0; index < iterations; index += 1) rows.push(await runOnce());

console.log(`Proofmark latency benchmark (${iterations} measured, ${warmups} warmup, batch ${batchSize}; per-image times)`);
for (const key of ['decode', 'preprocess', 'model', 'encodedForensics', 'pixelForensics', 'total']) {
  const values = rows.map((row) => row[key]).sort((left, right) => left - right);
  console.log(`${key.padEnd(18)} mean ${mean(values).toFixed(1).padStart(6)} ms  p50 ${percentile(values, 0.5).toFixed(1).padStart(6)} ms  p95 ${percentile(values, 0.95).toFixed(1).padStart(6)} ms`);
}

async function runOnce() {
  const started = performance.now();
  const images = await Promise.all(Array.from({ length: batchSize }, () => RawImage.fromBlob(new Blob([encodedBytes], { type: 'image/png' }))));
  const decoded = performance.now();
  const inputs = await processor(images);
  const preprocessed = performance.now();
  await detector(inputs);
  const inferred = performance.now();
  inspectEncodedImage(encodedBytes.buffer.slice(encodedBytes.byteOffset, encodedBytes.byteOffset + encodedBytes.byteLength), 'image/png');
  const encodedInspected = performance.now();
  await Promise.all(images.map(async () => {
    const { data, info } = await sharp(encodedBytes)
      .resize({ width: 256, height: 256, fit: 'inside', withoutEnlargement: true })
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });
    computePixelSignals({ data, width: info.width, height: info.height });
  }));
  const finished = performance.now();
  return {
    decode: (decoded - started) / batchSize,
    preprocess: (preprocessed - decoded) / batchSize,
    model: (inferred - preprocessed) / batchSize,
    encodedForensics: (encodedInspected - inferred) / batchSize,
    pixelForensics: (finished - encodedInspected) / batchSize,
    total: (finished - started) / batchSize
  };
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function percentile(values, fraction) {
  return values[Math.min(values.length - 1, Math.floor(values.length * fraction))];
}
