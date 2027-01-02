'use strict';

const { platformKey } = require('./platform.js');

const native = loadNative();

const FORMATS = ['anthropic', 'openai-chat', 'openai-responses'];
const MAX_U32 = 2 ** 32 - 1;

function loadNative() {
  const key = platformKey();
  try {
    return require(`./prebuilds/${key}/headroom.node`);
  } catch (cause) {
    const hint =
      cause.code === 'MODULE_NOT_FOUND'
        ? `there is no prebuilt binary for ${key}; build one with \`npm run build\` in crates/headroom-node`
        : cause.message;
    throw new Error(`headroom-ai-native could not load: ${hint}`, { cause });
  }
}

// Reads a store's private native handle without making it public API.
let storeHandle;

class CcrStore {
  #native;

  static {
    storeHandle = (store) => {
      if (store === undefined) return undefined;
      if (!(store instanceof CcrStore)) throw new TypeError('ccrStore must be a CcrStore');
      return store.#native;
    };
  }

  constructor(options = {}) {
    const { path, capacity, ttlSeconds } = options;
    if (path !== undefined && (typeof path !== 'string' || path === '')) {
      throw new TypeError('path must be a non-empty string');
    }
    if (path !== undefined && capacity !== undefined) {
      throw new TypeError('capacity applies to the in-memory store only; do not combine it with path');
    }
    checkInteger('capacity', capacity, 1);
    checkInteger('ttlSeconds', ttlSeconds, 1);
    this.#native = new native.NativeCcrStore(path, capacity, ttlSeconds);
  }

  get(hash) {
    if (typeof hash !== 'string') throw new TypeError('hash must be a string');
    return this.#native.get(hash) ?? undefined;
  }

  get size() {
    return this.#native.size;
  }
}

async function compress(body, options) {
  const request = prepare(body, options);
  return finish(body, await native.compress(...request));
}

function compressSync(body, options) {
  const request = prepare(body, options);
  return finish(body, native.compressSync(...request));
}

async function compressText(text, options) {
  return finishText(text, await compress(textRequest(text), textOptions(options)));
}

function compressTextSync(text, options) {
  return finishText(text, compressSync(textRequest(text), textOptions(options)));
}

function detectContentType(text) {
  if (typeof text !== 'string') throw new TypeError('text must be a string');
  return native.detectContentType(text);
}

/** Validate the arguments and turn them into the native call's. */
function prepare(body, options) {
  const { format, model, frozenMessageCount, ccrStore } = options ?? {};
  if (!FORMATS.includes(format)) {
    throw new TypeError(`format must be one of ${FORMATS.join(', ')}`);
  }
  if (model !== undefined && typeof model !== 'string') {
    throw new TypeError('model must be a string');
  }
  checkInteger('frozenMessageCount', frozenMessageCount, 0);
  if (format !== 'anthropic') {
    // Silently ignoring either would break a promise the caller relies on.
    for (const [name, value] of Object.entries({ frozenMessageCount, ccrStore })) {
      if (value !== undefined) throw new TypeError(`${name} is only supported for the anthropic format`);
    }
  }
  return [format, toBuffer(body), model, frozenMessageCount ?? 0, storeHandle(ccrStore)];
}

function toBuffer(body) {
  if (typeof body === 'string') return Buffer.from(body);
  if (body instanceof Uint8Array) return Buffer.from(body.buffer, body.byteOffset, body.byteLength);
  if (body !== null && typeof body === 'object') return Buffer.from(JSON.stringify(body));
  throw new TypeError('body must be a request object, a JSON string or a Uint8Array');
}

/** Hand the body back in the type it came in; the caller's own if unchanged. */
function finish(original, result) {
  const { body, reason, ...rest } = result;
  const modified = body !== undefined;
  let output = original;
  if (modified) {
    if (typeof original === 'string') output = body.toString();
    else if (original instanceof Uint8Array) output = body;
    else output = JSON.parse(body.toString());
  }
  return { body: output, modified, ...(reason === undefined ? {} : { reason }), ...rest };
}

/** A lone tool result, so text goes through the same gates as a request. */
function textRequest(text) {
  if (typeof text !== 'string') throw new TypeError('text must be a string');
  return {
    messages: [
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'text', content: text }] },
    ],
  };
}

function textOptions({ model, ccrStore } = {}) {
  return { format: 'anthropic', model, ccrStore };
}

function finishText(text, result) {
  const { modified, body, tokensSaved, transformsApplied } = result;
  return {
    text: modified ? body.messages[0].content[0].content : text,
    modified,
    tokensSaved,
    ...(modified ? { strategy: transformsApplied[0] } : {}),
  };
}

function checkInteger(name, value, min) {
  if (value === undefined) return;
  if (!Number.isInteger(value) || value < min || value > MAX_U32) {
    throw new TypeError(`${name} must be an integer of at least ${min}`);
  }
}

module.exports = { CcrStore, compress, compressSync, compressText, compressTextSync, detectContentType };
