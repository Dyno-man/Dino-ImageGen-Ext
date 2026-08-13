import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { MODEL_FILES, MODEL_ID, MODEL_ROOT, MODEL_WEIGHT_SHA256, RUNTIME_DESTINATION_ROOT, RUNTIME_FILES } from './model-files.mjs';

const missing = [];
for (const relativePath of MODEL_FILES) {
  const url = new URL(`${MODEL_ID}/${relativePath}`, MODEL_ROOT);
  try {
    const info = await stat(fileURLToPath(url));
    if (info.size < 100) missing.push(relativePath);
  } catch {
    missing.push(relativePath);
  }
}

if (missing.length) {
  console.error(`Missing local model assets:\n${missing.map((file) => `  - ${file}`).join('\n')}`);
  console.error('\nRun `npm run model:download` once, then build again.');
  process.exit(1);
}

const modelWeight = fileURLToPath(new URL(`${MODEL_ID}/onnx/model_quantized.onnx`, MODEL_ROOT));
const digest = createHash('sha256');
for await (const chunk of createReadStream(modelWeight)) digest.update(chunk);
const actualDigest = digest.digest('hex');
if (actualDigest !== MODEL_WEIGHT_SHA256) {
  console.error(`Local model checksum mismatch. Expected ${MODEL_WEIGHT_SHA256}; received ${actualDigest}.`);
  process.exit(1);
}

for (const runtimeFile of RUNTIME_FILES) {
  try {
    const runtimeInfo = await stat(fileURLToPath(new URL(runtimeFile, RUNTIME_DESTINATION_ROOT)));
    if (runtimeInfo.size < 1_000) throw new Error('invalid runtime');
  } catch {
    console.error(`Missing local runtime ${runtimeFile}. Run \`npm run model:download\` once.`);
    process.exit(1);
  }
}

console.log(`Local model verified: ${MODEL_ID} (${actualDigest})`);
