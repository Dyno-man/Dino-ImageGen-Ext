import { mkdir, rm } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';

const artifact = resolve('artifacts/proofmark-extension.zip');
await mkdir(resolve('artifacts'), { recursive: true });
await rm(artifact, { force: true });
execFileSync('zip', ['-qr', artifact, '.'], { cwd: resolve('dist'), stdio: 'inherit' });
console.log('Created artifacts/proofmark-extension.zip');
