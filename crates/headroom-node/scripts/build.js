'use strict';

// Compile the addon for this machine into prebuilds/<platform>/headroom.node.
// Arguments go to cargo: `npm run build -- --profile ci` for a quick build.

const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const { platformKey } = require('../platform.js');

const root = path.join(__dirname, '..');
const extra = process.argv.slice(2);
const profile = extra.some((arg) => /^(--profile|--release|-r$)/.test(arg)) ? [] : ['--release'];

const cargo = spawnSync(
  'cargo',
  ['build', '--package', 'headroom-node', '--message-format=json-render-diagnostics', ...profile, ...extra],
  { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], maxBuffer: 1 << 28 },
);
if (cargo.error) throw cargo.error;
if (cargo.status !== 0) process.exit(cargo.status ?? 1);

const artifact = cargo.stdout
  .split('\n')
  .filter((line) => line.startsWith('{'))
  .map((line) => JSON.parse(line))
  .find((message) => message.reason === 'compiler-artifact' && message.target.name === 'headroom_node');
const library = artifact?.filenames.find((file) => /\.(so|dylib|dll)$/.test(file));
if (!library) throw new Error('cargo did not report a headroom_node library');

const target = path.join(root, 'prebuilds', platformKey(), 'headroom.node');
fs.mkdirSync(path.dirname(target), { recursive: true });
// Replace the file, not its contents: a process may have the old one mapped.
fs.rmSync(target, { force: true });
fs.copyFileSync(library, target);
console.log(`${path.relative(process.cwd(), target)} (${(fs.statSync(target).size / 2 ** 20).toFixed(1)} MiB)`);
