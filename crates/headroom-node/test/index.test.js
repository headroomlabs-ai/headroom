'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { describe, it } = require('node:test');
const { Worker } = require('node:worker_threads');

const headroom = require('..');
const { CcrStore, compress, compressSync, compressText, compressTextSync, detectContentType } = headroom;

const FORMATS = ['anthropic', 'openai-chat', 'openai-responses'];
const MARKER = /<<ccr:([0-9a-f]{24})>>/;

const rows = JSON.stringify(
  Array.from({ length: 300 }, (_, i) => ({ id: i, region: 'eu-west-1', status: 'ok', ms: 40 + (i % 3) })),
);
const log = [
  ...Array.from({ length: 400 }, (_, i) => `INFO worker step ${i} finished ok`),
  'ERROR disk full on /dev/sda1',
  ...Array.from({ length: 400 }, (_, i) => `INFO worker step ${i} finished ok`),
].join('\n');

function request(format, output, { tool = 'query_db', cached = false } = {}) {
  if (format === 'openai-chat') {
    return {
      model: 'gpt-4o',
      messages: [
        { role: 'user', content: 'go' },
        { role: 'assistant', tool_calls: [{ id: 't1', type: 'function', function: { name: tool, arguments: '{}' } }] },
        { role: 'tool', tool_call_id: 't1', content: output },
      ],
    };
  }
  if (format === 'openai-responses') {
    return {
      model: 'gpt-4o',
      input: [
        { type: 'message', role: 'user', content: 'go' },
        { type: 'function_call', call_id: 't1', name: tool, arguments: '{}' },
        { type: 'function_call_output', call_id: 't1', output },
      ],
    };
  }
  const result = { type: 'tool_result', tool_use_id: 't1', content: output };
  if (cached) result.cache_control = { type: 'ephemeral' };
  return {
    model: 'claude-sonnet-5-6',
    messages: [
      { role: 'user', content: 'go' },
      { role: 'assistant', content: [{ type: 'tool_use', id: 't1', name: tool, input: {} }] },
      { role: 'user', content: [result] },
    ],
  };
}

function outputOf(format, body) {
  if (format === 'openai-chat') return body.messages[2].content;
  if (format === 'openai-responses') return body.input[2].output;
  return body.messages[2].content[0].content;
}

describe('compress', () => {
  for (const format of FORMATS) {
    it(`shrinks tool output in a ${format} request`, async () => {
      const body = request(format, rows);
      const before = structuredClone(body);
      const result = await compress(body, { format });

      assert.equal(result.modified, true);
      assert.ok(outputOf(format, result.body).length < rows.length);
      assert.ok(result.tokensSaved > 0);
      const block = result.blocks.find((b) => b.action === 'compressed');
      assert.equal(block.originalTokens - block.compressedTokens, result.tokensSaved);
      assert.deepEqual(result.transformsApplied, [block.strategy]);
      assert.deepEqual(body, before, 'the caller keeps its request');
    });

    it(`keeps the error line of a log in a ${format} request`, async () => {
      const { body, modified } = await compress(request(format, log), { format });
      assert.equal(modified, true);
      assert.match(outputOf(format, body), /ERROR disk full on \/dev\/sda1/);
    });
  }

  it('returns the body in the type it was given', async () => {
    const json = JSON.stringify(request('anthropic', rows));
    const options = { format: 'anthropic' };
    const text = await compress(json, options);
    const bytes = await compress(new TextEncoder().encode(json), options);

    assert.equal(typeof text.body, 'string');
    assert.ok(bytes.body instanceof Uint8Array);
    assert.equal(Buffer.from(bytes.body).toString(), text.body);
    assert.deepEqual(JSON.parse(text.body), (await compress(JSON.parse(json), options)).body);
  });

  it('respects the offset of a Uint8Array view', async () => {
    const json = JSON.stringify(request('anthropic', rows));
    const padded = Buffer.from(`xxxx${json}yyyy`);
    const view = new Uint8Array(padded.buffer, padded.byteOffset + 4, padded.length - 8);
    assert.equal((await compress(view, { format: 'anthropic' })).modified, true);
  });

  it('leaves every byte outside the rewritten block alone', async () => {
    const quoted = JSON.stringify(rows);
    const prefix =
      '{ "model":"claude-sonnet-5-6",  "temperature": 1.0, "n": 12345678901234567890,\n' +
      ' "messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":';
    const suffix = '} ]}  ], "metadata" : {"user_id":"\\u00e9"} }';
    const { body, modified } = await compress(prefix + quoted + suffix, { format: 'anthropic' });

    assert.equal(modified, true);
    assert.ok(body.startsWith(prefix));
    assert.ok(body.endsWith(suffix));
  });

  it('returns the very same body when there is nothing to do', async () => {
    const body = request('anthropic', 'short');
    const result = await compress(body, { format: 'anthropic' });
    assert.equal(result.modified, false);
    assert.equal(result.body, body);
    assert.equal(result.tokensSaved, 0);
    assert.equal(result.blocks[0].action, 'below_threshold');
  });

  it('passes through a body it cannot process and says why', async () => {
    for (const [body, reason] of [
      ['{"messages": [', 'body_not_json'],
      ['{"model": "x"}', 'no_messages'],
      [new Uint8Array([0xff, 0xfe]), 'body_not_json'],
    ]) {
      const result = await compress(body, { format: 'anthropic' });
      assert.equal(result.reason, reason);
      assert.equal(result.modified, false);
      assert.equal(result.body, body);
    }
  });

  it('never touches what cache_control or frozenMessageCount freezes', async () => {
    const marked = await compress(request('anthropic', rows, { cached: true }), {
      format: 'anthropic',
      frozenMessageCount: 0,
    });
    assert.equal(marked.modified, false);
    assert.equal(marked.frozenMessageCount, 3);

    const counted = await compress(request('anthropic', rows), { format: 'anthropic', frozenMessageCount: 3 });
    assert.equal(counted.modified, false);
    assert.equal(counted.frozenMessageCount, 3);
  });

  it('gives the same result synchronously', async () => {
    for (const format of FORMATS) {
      const body = request(format, log);
      assert.deepEqual(compressSync(body, { format }), await compress(body, { format }));
    }
  });

  it('is unaffected by the caller reusing its buffer', async () => {
    const bytes = Buffer.from(JSON.stringify(request('anthropic', rows)));
    const expected = compressSync(Buffer.from(bytes), { format: 'anthropic' });
    const pending = compress(bytes, { format: 'anthropic' });
    bytes.fill(0);
    assert.deepEqual(await pending, expected);
  });

  it('handles concurrent requests that share a store', async () => {
    const ccrStore = new CcrStore();
    const logs = Array.from({ length: 24 }, (_, i) => `${log}\nrequest ${i}`);
    const results = await Promise.all(
      logs.map((output) => compress(request('anthropic', output), { format: 'anthropic', ccrStore })),
    );
    results.forEach(({ body }, i) => {
      const [, hash] = outputOf('anthropic', body).match(MARKER);
      assert.equal(ccrStore.get(hash), logs[i]);
    });
  });

  it('rejects invalid arguments', async () => {
    const body = request('anthropic', rows);
    const cases = [
      [body, undefined, /format must be one of/],
      [body, { format: 'gemini' }, /format must be one of/],
      [body, { format: 'anthropic', model: 4 }, /model must be a string/],
      [body, { format: 'anthropic', frozenMessageCount: -1 }, /frozenMessageCount must be an integer/],
      [body, { format: 'anthropic', frozenMessageCount: 1.5 }, /frozenMessageCount must be an integer/],
      [body, { format: 'anthropic', ccrStore: new Map() }, /ccrStore must be a CcrStore/],
      [body, { format: 'openai-chat', ccrStore: new CcrStore() }, /only supported for the anthropic format/],
      [body, { format: 'openai-responses', frozenMessageCount: 1 }, /only supported for the anthropic format/],
      [null, { format: 'anthropic' }, /body must be/],
      [undefined, { format: 'anthropic' }, /body must be/],
    ];
    for (const [input, options, message] of cases) {
      await assert.rejects(compress(input, options), { name: 'TypeError', message });
      assert.throws(() => compressSync(input, options), { name: 'TypeError', message });
    }
  });
});

describe('CcrStore', () => {
  it('returns the original behind a marker', async () => {
    const ccrStore = new CcrStore();
    const { body } = await compress(request('anthropic', log), { format: 'anthropic', ccrStore });
    const [, hash] = outputOf('anthropic', body).match(MARKER);
    assert.equal(ccrStore.get(hash), log);
    assert.ok(ccrStore.size > 0);
    assert.equal(ccrStore.get('0'.repeat(24)), undefined);
  });

  it('does not compress a retrieved original again', async () => {
    const ccrStore = new CcrStore();
    for (const tool of ['headroom_retrieve', 'mcp__headroom__headroom_retrieve']) {
      const result = await compress(request('anthropic', log, { tool }), { format: 'anthropic', ccrStore });
      assert.equal(result.modified, false);
      assert.equal(result.blocks[0].reason, 'retrieval_output');
    }
    assert.equal(ccrStore.size, 0);
  });

  it('adds no marker without a store', async () => {
    const { body } = await compress(request('anthropic', log), { format: 'anthropic' });
    assert.doesNotMatch(outputOf('anthropic', body), MARKER);
  });

  it('keeps originals in SQLite across instances', async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'headroom-node-'));
    t.after(() => {
      try {
        fs.rmSync(dir, { recursive: true, force: true });
      } catch {
        // Windows keeps the file locked until the stores are collected.
      }
    });
    const file = path.join(dir, 'ccr.db');
    const { text } = await compressText(log, { ccrStore: new CcrStore({ path: file }) });
    assert.equal(new CcrStore({ path: file }).get(text.match(MARKER)[1]), log);
  });

  it('evicts beyond its capacity and expires idle entries', async () => {
    const small = new CcrStore({ capacity: 1 });
    await compressText(log, { ccrStore: small });
    await compressText(`${log}\nmore`, { ccrStore: small });
    assert.equal(small.size, 1);

    const brief = new CcrStore({ ttlSeconds: 1 });
    const { text } = await compressText(log, { ccrStore: brief });
    await new Promise((resolve) => setTimeout(resolve, 2100));
    assert.equal(brief.get(text.match(MARKER)[1]), undefined);
  });

  it('rejects invalid options', () => {
    assert.throws(() => new CcrStore({ capacity: 0 }), TypeError);
    assert.throws(() => new CcrStore({ ttlSeconds: 0.5 }), TypeError);
    assert.throws(() => new CcrStore({ path: '' }), TypeError);
    assert.throws(() => new CcrStore({ path: 'x.db', capacity: 5 }), /in-memory store only/);
    assert.throws(() => new CcrStore({ path: path.join(__dirname, 'missing', 'x.db') }), /sqlite/);
    assert.throws(() => new CcrStore().get(1), TypeError);
  });
});

describe('text', () => {
  it('compresses one tool output', async () => {
    const result = await compressText(log);
    assert.equal(result.modified, true);
    assert.equal(result.strategy, 'log_compressor');
    assert.match(result.text, /ERROR disk full/);
    assert.ok(result.text.length < log.length / 2);
    assert.deepEqual(compressTextSync(log), result);
  });

  it('returns short or incompressible text unchanged', async () => {
    for (const text of ['', 'hello', 'héllo wörld 🎉']) {
      assert.deepEqual(await compressText(text), { text, modified: false, tokensSaved: 0 });
    }
    await assert.rejects(compressText(42), TypeError);
  });

  it('detects content types', () => {
    assert.equal(detectContentType(rows).contentType, 'json_array');
    assert.equal(detectContentType('hello there').contentType, 'text');
    const { contentType, confidence } = detectContentType(log);
    assert.equal(contentType, 'build');
    assert.ok(confidence > 0 && confidence <= 1);
    assert.throws(() => detectContentType(), TypeError);
  });
});

describe('module', () => {
  it('can be imported from ESM and declares every export', async () => {
    const esm = await import('../index.js');
    const types = fs.readFileSync(path.join(__dirname, '..', 'index.d.ts'), 'utf8');
    for (const name of Object.keys(headroom)) {
      assert.equal(esm[name], headroom[name]);
      assert.match(types, new RegExp(`export (function|class) ${name}\\b`));
    }
  });

  it('works in several worker threads at once', async () => {
    const source = `
      const { parentPort, workerData } = require('node:worker_threads');
      const { compressText } = require(workerData.module);
      compressText(workerData.log).then((r) => parentPort.postMessage(r.text));
    `;
    const run = () =>
      new Promise((resolve, reject) => {
        const workerData = { log, module: path.join(__dirname, '..') };
        const worker = new Worker(source, { eval: true, workerData });
        worker.once('message', resolve).once('error', reject);
      });
    const expected = compressTextSync(log).text;
    assert.deepEqual(await Promise.all([run(), run(), run()]), [expected, expected, expected]);
  });
});
