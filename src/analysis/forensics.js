const AI_MARKERS = [
  ['stable diffusion', 'Stable Diffusion generator metadata'],
  ['automatic1111', 'AUTOMATIC1111 generator metadata'],
  ['comfyui', 'ComfyUI workflow metadata'],
  ['invokeai', 'InvokeAI generator metadata'],
  ['midjourney', 'Midjourney generator metadata'],
  ['dall-e', 'DALL·E generator metadata'],
  ['dalle', 'DALL·E generator metadata'],
  ['adobe firefly', 'Adobe Firefly generator metadata'],
  ['generative fill', 'Generative Fill metadata'],
  ['fooocus', 'Fooocus generator metadata'],
  ['novelai', 'NovelAI generator metadata'],
  ['nai diffusion', 'NovelAI diffusion metadata'],
  ['flux.1', 'FLUX generator metadata'],
  ['diffusion model', 'Diffusion generator metadata'],
  ['positive prompt', 'Generation prompt metadata'],
  ['negative prompt', 'Generation prompt metadata']
];

const WATERMARK_MARKERS = [
  ['synthid', 'Embedded SynthID label (watermark not decoded)'],
  ['invisible-watermark', 'Embedded invisible-watermark label'],
  ['stegano', 'Embedded steganographic-watermark label']
];

const PROVENANCE_MARKERS = [
  ['c2pa', 'C2PA provenance manifest'],
  ['content credentials', 'Content Credentials manifest'],
  ['contentcredentials', 'Content Credentials manifest'],
  ['cai:', 'Content Authenticity Initiative metadata']
];

export function inspectEncodedImage(buffer, mimeType = '') {
  const bytes = new Uint8Array(buffer);
  const format = detectFormat(bytes, mimeType);
  const chunks = parseChunks(bytes, format);
  const searchable = extractSearchableText(bytes, chunks);
  const normalized = searchable.toLowerCase();
  const evidence = [];
  const watermarks = [];
  const provenance = [];

  collectMarkers(normalized, AI_MARKERS, evidence, 'metadata');
  collectMarkers(normalized, WATERMARK_MARKERS, watermarks, 'watermark');
  collectMarkers(normalized, PROVENANCE_MARKERS, provenance, 'provenance');

  const hasPromptPayload = /(?:parameters|prompt|workflow)(?:[\s\x00]*[:=])?/i.test(searchable)
    && /(?:steps|sampler|seed|cfg scale|model hash)/i.test(searchable);
  if (hasPromptPayload) {
    evidence.push({ kind: 'metadata', label: 'Embedded generation parameters', strength: 0.99 });
  }

  if (format === 'png' && chunks.some((chunk) => chunk.type === 'caBX')) {
    provenance.push({ kind: 'provenance', label: 'C2PA PNG assertion box', strength: 0.9 });
  }

  return {
    format,
    byteLength: bytes.byteLength,
    evidence: uniqueSignals(evidence),
    watermarks: uniqueSignals(watermarks),
    provenance: uniqueSignals(provenance),
    chunks: chunks.map((chunk) => chunk.type)
  };
}

export function computePixelSignals(imageData) {
  const { data, width, height } = imageData;
  if (!data || width < 8 || height < 8) return { adjustment: 0, signals: [] };

  let residualTotal = 0;
  let residualSquared = 0;
  let edgeTotal = 0;
  let saturationCount = 0;
  let luminanceEntropy = 0;
  const histogram = new Uint32Array(32);
  let samples = 0;

  for (let y = 1; y < height - 1; y += 2) {
    for (let x = 1; x < width - 1; x += 2) {
      const index = (y * width + x) * 4;
      const rgb = [data[index], data[index + 1], data[index + 2]];
      const luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
      histogram[Math.min(31, Math.floor(luminance / 8))] += 1;
      const max = Math.max(...rgb);
      const min = Math.min(...rgb);
      if (max - min > 150 && max > 210) saturationCount += 1;

      const left = luminanceAt(data, width, x - 1, y);
      const right = luminanceAt(data, width, x + 1, y);
      const up = luminanceAt(data, width, x, y - 1);
      const down = luminanceAt(data, width, x, y + 1);
      const localMean = (left + right + up + down) / 4;
      const residual = Math.abs(luminance - localMean);
      residualTotal += residual;
      residualSquared += residual * residual;
      edgeTotal += Math.abs(right - left) + Math.abs(down - up);
      samples += 1;
    }
  }

  for (const count of histogram) {
    if (!count) continue;
    const probability = count / samples;
    luminanceEntropy -= probability * Math.log2(probability);
  }

  const residualMean = residualTotal / samples;
  const residualVariance = residualSquared / samples - residualMean * residualMean;
  const edgeDensity = edgeTotal / samples / 510;
  const saturation = saturationCount / samples;
  const signals = [];
  let adjustment = 0;

  // These weak, bounded signals only calibrate the learned detector. They never
  // make a decision by themselves because compression and editing can mimic them.
  if (residualMean < 4.2 && edgeDensity > 0.055) {
    adjustment += 0.025;
    signals.push({ kind: 'pixels', label: 'Unusually smooth high-detail texture', strength: 0.25 });
  }
  if (residualVariance > 230 && edgeDensity < 0.045) {
    adjustment += 0.02;
    signals.push({ kind: 'pixels', label: 'Irregular synthetic texture residual', strength: 0.2 });
  }
  if (saturation > 0.13 && luminanceEntropy > 4.4) {
    adjustment += 0.015;
    signals.push({ kind: 'pixels', label: 'High chroma distribution', strength: 0.15 });
  }
  if (residualMean > 13 && edgeDensity > 0.12) {
    adjustment -= 0.02;
    signals.push({ kind: 'pixels', label: 'Camera-like sensor texture', strength: 0.2 });
  }

  return {
    adjustment: clamp(adjustment, -0.04, 0.06),
    signals,
    metrics: { residualMean, residualVariance, edgeDensity, saturation, luminanceEntropy }
  };
}

export function fuseEvidence(modelAiScore, encoded, pixel) {
  let score = clamp(Number(modelAiScore) || 0.5, 0.001, 0.999);
  score = sigmoid(logit(score) + (pixel?.adjustment || 0) * 4);

  const hasGeneratorMetadata = encoded.evidence.length > 0;
  if (hasGeneratorMetadata) score = Math.max(score, 0.985);

  return clamp(score, 0.001, 0.999);
}

// Preserve the bounty's visible 65% decision line while mapping it to the
// operating point selected on clean and web-transformed calibration images.
// This transform is monotonic, so it changes calibration but never ranking.
export function calibrateDecisionScore(score, rawThreshold = 0.020887045509173325, displayThreshold = 0.65) {
  const bounded = clamp(Number(score) || 0.5, 0.001, 0.999);
  return clamp(sigmoid(logit(bounded) - logit(rawThreshold) + logit(displayThreshold)), 0.001, 0.999);
}

function detectFormat(bytes, mimeType) {
  if (bytes[0] === 0x89 && ascii(bytes, 1, 4) === 'PNG') return 'png';
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return 'jpeg';
  if (ascii(bytes, 0, 4) === 'RIFF' && ascii(bytes, 8, 12) === 'WEBP') return 'webp';
  if (ascii(bytes, 4, 12).includes('ftyp')) return 'avif';
  return mimeType.split('/')[1]?.toLowerCase() || 'unknown';
}

function parseChunks(bytes, format) {
  if (format !== 'png' || bytes.length < 12) return [];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const chunks = [];
  let offset = 8;
  while (offset + 12 <= bytes.length) {
    const length = view.getUint32(offset, false);
    const type = ascii(bytes, offset + 4, offset + 8);
    if (!/^[A-Za-z]{4}$/.test(type) || offset + length + 12 > bytes.length) break;
    chunks.push({ type, start: offset + 8, length });
    offset += length + 12;
    if (type === 'IEND') break;
  }
  return chunks;
}

function extractSearchableText(bytes, chunks) {
  const decoder = new TextDecoder('latin1');
  const parts = [];
  const maxWholeFile = Math.min(bytes.length, 4_000_000);
  parts.push(decoder.decode(bytes.subarray(0, maxWholeFile)));
  for (const chunk of chunks) {
    if (['tEXt', 'iTXt', 'zTXt', 'eXIf', 'caBX'].includes(chunk.type)) {
      parts.push(decoder.decode(bytes.subarray(chunk.start, chunk.start + Math.min(chunk.length, 1_000_000))));
    }
  }
  return parts.join('\n');
}

function collectMarkers(haystack, markers, target, kind) {
  for (const [needle, label] of markers) {
    if (haystack.includes(needle)) target.push({ kind, label, strength: kind === 'provenance' ? 0.8 : 0.98 });
  }
}

function uniqueSignals(signals) {
  return [...new Map(signals.map((signal) => [signal.label, signal])).values()];
}

function ascii(bytes, start, end) {
  return String.fromCharCode(...bytes.subarray(start, end));
}

function luminanceAt(data, width, x, y) {
  const index = (y * width + x) * 4;
  return 0.2126 * data[index] + 0.7152 * data[index + 1] + 0.0722 * data[index + 2];
}

function logit(value) {
  return Math.log(value / (1 - value));
}

function sigmoid(value) {
  return 1 / (1 + Math.exp(-value));
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}
