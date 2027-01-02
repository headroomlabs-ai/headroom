/** Provider endpoint whose request shape `body` has. */
export type RequestFormat =
  /** Anthropic Messages, `/v1/messages`. */
  | 'anthropic'
  /** OpenAI Chat Completions, `/v1/chat/completions`. */
  | 'openai-chat'
  /** OpenAI Responses, `/v1/responses`. */
  | 'openai-responses';

export interface CompressOptions {
  format: RequestFormat;
  /** Model whose tokenizer decides whether a rewrite is smaller. Defaults to `body.model`. */
  model?: string;
  /**
   * Leading messages to leave untouched, because the provider has them cached.
   * `cache_control` markers in the body are always honoured; this can only
   * freeze more. Anthropic only.
   */
  frozenMessageCount?: number;
  /**
   * Keep the original of every lossy rewrite here and leave a `<<ccr:HASH>>`
   * marker in its place. Without a store, what a lossy compressor drops is
   * gone. Anthropic only.
   */
  ccrStore?: CcrStore;
}

export type BlockAction =
  | 'compressed'
  /** No compressor applies to this content. */
  | 'unchanged'
  /** A compressor ran, but its output was no smaller, so the original stays. */
  | 'not_smaller'
  | 'below_threshold'
  /** Must not change: see `reason`. */
  | 'excluded'
  /** The compressor failed, so the original stays: see `reason`. */
  | 'error';

/** What happened to one block of the request. */
export interface BlockResult {
  messageIndex: number;
  /** Absent when the message's content is a plain string. */
  blockIndex?: number;
  blockType: string;
  action: BlockAction;
  strategy?: string;
  contentType?: string;
  reason?: string;
  originalBytes?: number;
  compressedBytes?: number;
  originalTokens?: number;
  compressedTokens?: number;
}

export interface CompressResult<T> {
  /** The request to send. The `body` you passed, itself, when `modified` is false. */
  body: T;
  modified: boolean;
  /** Set when the body could not be processed and was passed through. */
  reason?: 'body_not_json' | 'no_messages' | 'internal_error';
  tokensSaved: number;
  transformsApplied: string[];
  /** Leading messages that were left alone as cached. */
  frozenMessageCount: number;
  blocks: BlockResult[];
}

/**
 * Compress the newest tool output and user text of a provider request.
 *
 * Runs on the libuv thread pool. The result's body has the type you passed:
 * object, JSON string or bytes. With a string or bytes, everything outside the
 * rewritten blocks stays byte-identical, so provider prompt caches keep
 * matching. Rejects only for invalid arguments; a body that cannot be
 * compressed comes back unchanged with a `reason`.
 */
export function compress(body: string, options: CompressOptions): Promise<CompressResult<string>>;
export function compress(body: Uint8Array, options: CompressOptions): Promise<CompressResult<Uint8Array>>;
export function compress<T extends object>(body: T, options: CompressOptions): Promise<CompressResult<T>>;

/** {@link compress} on the calling thread, blocking it until done. */
export function compressSync(body: string, options: CompressOptions): CompressResult<string>;
export function compressSync(body: Uint8Array, options: CompressOptions): CompressResult<Uint8Array>;
export function compressSync<T extends object>(body: T, options: CompressOptions): CompressResult<T>;

export type CompressTextOptions = Pick<CompressOptions, 'model' | 'ccrStore'>;

export interface CompressTextResult {
  text: string;
  modified: boolean;
  tokensSaved: number;
  /** The compressor that produced `text`, when `modified`. */
  strategy?: string;
}

/** Compress one tool output, by the same rules as a tool result in a request. */
export function compressText(text: string, options?: CompressTextOptions): Promise<CompressTextResult>;

/** {@link compressText} on the calling thread, blocking it until done. */
export function compressTextSync(text: string, options?: CompressTextOptions): CompressTextResult;

export type ContentType =
  | 'json_array'
  | 'source_code'
  | 'search'
  | 'build'
  | 'diff'
  | 'html'
  | 'tabular'
  | 'text';

export interface Detection {
  contentType: ContentType;
  /** 0 to 1. */
  confidence: number;
}

export function detectContentType(text: string): Detection;

export interface CcrStoreOptions {
  /** SQLite file, shared between processes and kept across restarts. In memory when absent. */
  path?: string;
  /** Entries kept in memory before the oldest is evicted. Default 1000. Not with `path`. */
  capacity?: number;
  /** Idle time after which an original is forgotten. Default 1800. */
  ttlSeconds?: number;
}

/** Originals of compressed blocks, looked up by the hash in `<<ccr:HASH>>`. */
export class CcrStore {
  constructor(options?: CcrStoreOptions);
  /** The original, or `undefined` if it is unknown or expired. */
  get(hash: string): string | undefined;
  readonly size: number;
}
