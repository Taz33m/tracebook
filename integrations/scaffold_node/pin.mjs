// Trial-only dependency pin. The generated starter has no npm dependency.
import { createHash } from 'node:crypto';
import { lstatSync, readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const root = fileURLToPath(new URL('./node_modules/', import.meta.url));
const hash = createHash('sha256');

function visit(path) {
  const full = join(root, path);
  const info = lstatSync(full);
  if (info.isDirectory()) {
    for (const name of readdirSync(full).sort()) {
      if (!path && name === '.package-lock.json') continue;
      visit(path ? path + '/' + name : name);
    }
  } else if (info.isFile()) {
    const digest = createHash('sha256').update(readFileSync(full)).digest('hex');
    hash.update(path + '\0' + digest + '\n');
  } else {
    throw new Error(`unexpected dependency entry ${path}`);
  }
}

visit('');
const snapshot = hash.digest('hex');
if (snapshot !== '7f5080880c01272855ef5c75526e5984b998cc0ebe1a5078f66ce85aefc60700') {
  throw new Error(`dependency snapshot differs (${snapshot}), rerun npm ci --ignore-scripts`);
}

export const identity = {
  name: 'nodejs-order-book', version: '11.0.0', language: 'TypeScript',
  revision: 'npm:nodejs-order-book@11.0.0', snapshot_id: 'sha256:' + snapshot,
};
