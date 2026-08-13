import { createHash } from 'node:crypto';
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { basename, extname, resolve } from 'node:path';
import { asyncBufferFromFile, parquetReadObjects } from 'hyparquet';
import sharp from 'sharp';

const parquetPath = resolve(process.argv[2] || '/private/tmp/proofmark-validation-00003.parquet');
const manifestPath = resolve(process.argv[3] || 'benchmark-results/webwild-v3-locked-manifest.json');
const outputRoot = resolve(process.argv[4] || '/private/tmp/proofmark-webwild-v3-sealed');
const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
const file = await asyncBufferFromFile(parquetPath);
const parquetRows = await parquetReadObjects({ file, utf8: false });
const sealedRows = manifest.rows.filter((row) => row.split === 'sealed');
const rowByHash = new Map();

await rm(outputRoot, { recursive: true, force: true });
for (const row of sealedRows) {
  const source = parquetRows[Number(row.sourceRow)];
  if (!source?.image?.bytes) throw new Error(`Missing parquet source row ${row.sourceRow}`);
  const bytes = Buffer.from(source.image.bytes);
  const digest = createHash('sha256').update(bytes).digest('hex');
  if (digest !== row.sha256) throw new Error(`Hash mismatch for source row ${row.sourceRow}`);
  const destination = `${outputRoot}/original/${row.relativePath.replace(/^sealed\/original\//, '')}`;
  await mkdir(resolve(destination, '..'), { recursive: true });
  await writeFile(destination, bytes);
  rowByHash.set(row.sha256, { row, source: destination });
}

for (const variant of manifest.variants.filter((row) => row.split === 'sealed')) {
  const base = rowByHash.get(variant.baseSha256);
  if (!base) throw new Error(`Missing base image ${variant.baseSha256}`);
  const destination = `${outputRoot}/web/${variant.relativePath.replace(/^sealed\/web\//, '')}`;
  await mkdir(resolve(destination, '..'), { recursive: true });
  const image = sharp(base.source).rotate();
  if (variant.transformation === 'jpeg-q68') {
    await image.jpeg({ quality: 68, chromaSubsampling: '4:2:0' }).toFile(destination);
  } else if (variant.transformation === 'downscale-webp-q72') {
    await image.resize({ width: Math.max(96, Math.round(base.row.width * 0.62)), withoutEnlargement: true }).webp({ quality: 72 }).toFile(destination);
  } else if (variant.transformation === 'center-crop-88-jpeg-q80') {
    const width = Math.max(96, Math.floor(base.row.width * 0.88));
    const height = Math.max(96, Math.floor(base.row.height * 0.88));
    await image.extract({
      left: Math.max(0, Math.floor((base.row.width - width) / 2)),
      top: Math.max(0, Math.floor((base.row.height - height) / 2)),
      width: Math.min(base.row.width, width),
      height: Math.min(base.row.height, height)
    }).jpeg({ quality: 80 }).toFile(destination);
  } else if (variant.transformation === 'light-blur-jpeg-q74') {
    await image.blur(0.45).jpeg({ quality: 74, chromaSubsampling: '4:2:0' }).toFile(destination);
  } else {
    throw new Error(`Unknown transformation ${variant.transformation}`);
  }
}

console.log(`Reconstructed ${sealedRows.length} originals and ${manifest.variants.filter((row) => row.split === 'sealed').length} web variants in ${outputRoot}`);
