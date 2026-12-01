'use strict';
// From e2e/wrap/tools after installing its locked dependencies:
// node --test --test-concurrency=1 --test-reporter=tap dependency-regression.test.cjs
const path = require('node:path');
const { createRequire } = require('node:module');
const fromTools = createRequire(path.join(process.cwd(), 'package.json'));

if (process.argv[2] === '--serve') {
  const express = fromTools('express');
  const app = express();
  app.get('/health', (_req, res) => res.json({ ok: true }));
  app.post('/text', express.text({ verify() {} }), (req, res) => res.json(req.body));
  app.use((error, _req, res, _next) => res.status(error.status || 500).json({ type: error.type }));
  const server = app.listen(0, '127.0.0.1', () => process.send({ port: server.address().port }));
  process.on('message', (message) => {
    if (message === 'stop') { server.close(() => process.exit(0)); server.closeAllConnections(); }
  });
} else {
  const fs = require('node:fs');
  const test = require('node:test');
  const assert = require('node:assert/strict');
  const http = require('node:http');
  const { fork, spawnSync } = require('node:child_process');

  // Bundled copies npm does not let overrides reach, so the npm pin itself has
  // to carry the fix. 12.2.2 is the first release that does.
  const BUNDLED_FIXES = { undici: '6.29.1', 'ip-address': '10.7.5' };
  const bundlePath = (name) => `node_modules/npm/node_modules/${name}`;
  const parse = (version) => version.split('.').map(Number);
  const atLeast = (version, floor) => {
    const [a, b] = [parse(version), parse(floor)];
    for (let i = 0; i < Math.max(a.length, b.length); i++) {
      if ((a[i] ?? 0) !== (b[i] ?? 0)) return (a[i] ?? 0) > (b[i] ?? 0);
    }
    return true;
  };

  test('the lockfile audits every installed npm bundled package', (t) => {
    const locked = JSON.parse(fs.readFileSync(path.join(process.cwd(), 'package-lock.json'), 'utf8')).packages;
    let count = 0;
    function visit(nodeModules) {
      if (!fs.existsSync(nodeModules)) return;
      function check(directory) {
        const manifest = path.join(directory, 'package.json');
        if (!fs.existsSync(manifest)) return;
        const installed = JSON.parse(fs.readFileSync(manifest, 'utf8'));
        const key = path.relative(process.cwd(), directory).split(path.sep).join('/');
        assert.ok(locked[key], `${key} is installed but absent from the audit lock`);
        assert.equal(locked[key].version, installed.version, `${key} audit/install version mismatch`);
        assert.equal(locked[key].inBundle, true, `${key} must be recorded as bundled`);
        count++;
        visit(path.join(directory, 'node_modules'));
      }
      for (const entry of fs.readdirSync(nodeModules, { withFileTypes: true })) {
        if (!entry.isDirectory() || entry.name.startsWith('.')) continue;
        const directory = path.join(nodeModules, entry.name);
        if (entry.name.startsWith('@')) {
          for (const child of fs.readdirSync(directory, { withFileTypes: true })) {
            if (child.isDirectory()) check(path.join(directory, child.name));
          }
        } else check(directory);
      }
    }
    visit(path.join(process.cwd(), 'node_modules', 'npm', 'node_modules'));
    assert.ok(count > 0, 'no bundled npm packages were inspected');
    t.diagnostic(`${count} installed bundled package entries match the audit lock`);
  });

  test('npm bundles the fixed undici and ip-address instead of excepting them', () => {
    const exceptions = JSON.parse(
      fs.readFileSync(path.join(process.cwd(), 'npm-audit-exceptions.json'), 'utf8'),
    );
    for (const [name, fixed] of Object.entries(BUNDLED_FIXES)) {
      const manifest = path.join(process.cwd(), 'node_modules', 'npm', 'node_modules', name, 'package.json');
      const { version } = JSON.parse(fs.readFileSync(manifest, 'utf8'));
      assert.ok(atLeast(version, fixed), `npm bundles ${name} ${version}, below the fixed ${fixed}`);
      const excepted = Object.keys(exceptions.advisories).filter(
        (advisory) => bundlePath(name) in exceptions.advisories[advisory],
      );
      assert.deepEqual(excepted, [], `${bundlePath(name)} ${version} carries a fix: drop its exceptions`);
    }
  });

  test('Ajv rejects a percent-encoded scheme instead of aliasing an HTTPS schema', () => {
    const Ajv = fromTools('ajv');
    const ajv = new Ajv();
    ajv.addSchema({ $id: 'https://example.invalid/defs.json', type: 'integer' });
    const valid = ajv.compile({ $ref: 'https://example.invalid/defs.json' });
    assert.equal(valid(42), true);
    assert.equal(valid('42'), false);
    assert.throws(
      () => ajv.compile({ $ref: '%68ttps://example.invalid/defs.json' }),
      { message: 'URI scheme is malformed.' },
    );
  });

  test('tar preserves the stream and entry APIs used by OpenClaw archive readers', async () => {
    const os = require('node:os');
    const { pipeline } = require('node:stream/promises');
    const fromOpenclaw = createRequire(path.join(process.cwd(), 'node_modules', 'openclaw', 'package.json'));
    const tar = fromOpenclaw('tar');
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'headroom-tar-stream-'));
    const source = path.join(directory, 'manifest.json');
    const archive = path.join(directory, 'archive.tgz');
    fs.writeFileSync(source, '{"version":1}');
    try {
      await tar.create({ cwd: directory, file: archive, gzip: true }, ['manifest.json']);
      const entries = [];
      const reader = tar.list({ onReadEntry(entry) {
        entries.push(entry.concat().then((data) => [entry.path, data.toString()]));
      } });
      // Worker archive readers pipe into list(); backup verification uses concat().
      await pipeline(fs.createReadStream(archive), reader);
      assert.deepEqual(await Promise.all(entries), [['manifest.json', '{"version":1}']]);
      // Invoke the pinned CLI's actual worker archive reader as well.
      const dist = path.join(process.cwd(), 'node_modules', 'openclaw', 'dist');
      const workerModule = fs.readdirSync(dist).find((name) => name.startsWith('worker-bundle-archive-') && name.endsWith('.mjs'));
      assert.ok(workerModule, 'installed OpenClaw worker archive module is missing');
      const { pathToFileURL } = require('node:url');
      const { n: readWorkerBundleArchiveManifest } = await import(pathToFileURL(path.join(dist, workerModule)).href);
      const manifest = await readWorkerBundleArchiveManifest(archive, { maxEntries: 10, maxExpandedBytes: 1024 });
      assert.equal(manifest.length, 1);
      assert.equal(manifest[0].path, 'manifest.json');
      assert.equal(manifest[0].size, 13);
    } finally {
      if (fs.existsSync(archive)) fs.unlinkSync(archive);
      fs.unlinkSync(source);
      fs.rmdirSync(directory);
    }
  });

  test('tar preserves the file-based extraction API used by OpenClaw', async () => {
    const os = require('node:os');
    const fromOpenclaw = createRequire(path.join(process.cwd(), 'node_modules', 'openclaw', 'package.json'));
    const tar = fromOpenclaw('tar');
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'headroom-tar-api-'));
    const packageRoot = path.join(directory, 'package');
    const extracted = path.join(directory, 'extracted');
    const archive = path.join(directory, 'package.tgz');
    fs.mkdirSync(packageRoot);
    fs.mkdirSync(extracted);
    fs.writeFileSync(path.join(packageRoot, 'index.js'), 'module.exports = 42;');
    try {
      await tar.create({ cwd: directory, file: archive, gzip: true }, ['package/index.js']);
      await tar.extract({ cwd: extracted, file: archive, preservePaths: false, strict: true, strip: 1 });
      assert.equal(fs.readFileSync(path.join(extracted, 'index.js'), 'utf8'), 'module.exports = 42;');
    } finally {
      for (const file of [path.join(extracted, 'index.js'), archive, path.join(packageRoot, 'index.js')]) {
        if (fs.existsSync(file)) fs.unlinkSync(file);
      }
      fs.rmdirSync(extracted);
      fs.rmdirSync(packageRoot);
      fs.rmdirSync(directory);
    }
  });

  test('minimatch bounds the **/.. expansion instead of comparing every pair (GHSA-g3hv-75wg-m249)', () => {
    // The copy OpenClaw resolves, which the openclaw override pins.
    const fromOpenclaw = createRequire(
      path.join(process.cwd(), 'node_modules', 'openclaw', 'package.json'),
    );
    // Exercise public behavior in a bounded child process. Patched minimatch
    // uses private methods, so instrumenting partsMatch no longer works.
    const result = spawnSync(process.execPath, ['-e', `
      const assert = require('node:assert/strict');
      const { Minimatch } = require(process.argv[1]);
      const mm = new Minimatch('**/../x/y/'.repeat(12) + 'z', { optimizationLevel: 2 });
      assert.equal(mm.match('x/y/'.repeat(12) + 'z'), true);
      assert.equal(mm.match('x/y/'.repeat(12) + 'not-z'), false);
      assert.throws(
        () => new Minimatch('**/../x/y/'.repeat(16) + 'z', { optimizationLevel: 2 }),
        { name: 'RangeError', message: /too many patterns/ },
      );
    `, fromOpenclaw.resolve('minimatch')], { encoding: 'utf8', timeout: 5000 });
    assert.equal(result.error, undefined, `glob expansion exceeded its time bound: ${result.error}`);
    assert.equal(result.status, 0, result.stderr);
  });

  test('unsupported charset with invalid gzip leaves the Express process healthy', async (t) => {
    const child = fork(__filename, ['--serve'], {
      cwd: process.cwd(), env: process.env, execArgv: [], silent: true,
    });
    let stderr = '';
    child.stdout.resume();
    child.stderr.on('data', (chunk) => { stderr += chunk; });
    t.after(async () => {
      t.diagnostic(JSON.stringify({ exitCode: child.exitCode, signal: child.signalCode, stderr }));
      if (child.exitCode !== null || child.signalCode !== null) return;
      await new Promise((resolve) => {
        const timer = setTimeout(() => { child.kill(); resolve(); }, 1000);
        child.once('exit', () => { clearTimeout(timer); resolve(); });
        if (child.connected) child.send('stop'); else child.kill();
      });
    });
    const port = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('server startup timeout')), 3000);
      child.once('message', (msg) => { clearTimeout(timer); resolve(msg.port); });
      child.once('error', (err) => { clearTimeout(timer); reject(err); });
      child.once('exit', (code) => { clearTimeout(timer); reject(new Error('server exited: ' + code + stderr)); });
    });
    function request(route, body, headers = {}, method = 'POST') {
      return new Promise((resolve, reject) => {
        const req = http.request({ hostname: '127.0.0.1', port, path: route, method, agent: false,
          headers: { ...headers, 'Content-Length': Buffer.byteLength(body) } }, (res) => {
          const chunks = [];
          res.on('data', (chunk) => chunks.push(chunk));
          res.on('error', reject);
          res.on('end', () => resolve({ status: res.statusCode, body: Buffer.concat(chunks).toString() }));
        });
        req.setTimeout(2000, () => req.destroy(new Error('localhost request timeout')));
        req.on('error', reject);
        req.end(body);
      });
    }
    const response = await request('/text', 'not-gzip', {
      'Content-Type': 'text/plain; charset=not-a-real-charset', 'Content-Encoding': 'gzip',
    });
    assert.equal(response.status, 415);
    assert.equal(JSON.parse(response.body).type, 'charset.unsupported');
    // Let a pending zlib error surface before checking the child's health.
    await new Promise((resolve) => setTimeout(resolve, 80));
    assert.equal(child.exitCode, null, stderr);
    const health = await request('/health', '', {}, 'GET');
    assert.equal(health.status, 200);
    assert.deepEqual(JSON.parse(health.body), { ok: true });
  });
}
