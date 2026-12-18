/**
 * SharedContext — compressed inter-agent context sharing.
 * Matches Python headroom.shared_context.SharedContext.
 */

import { HeadroomClient } from "./client.js";
import type { HeadroomClientOptions, CompressResult } from "./types.js";

export interface ContextEntry {
  key: string;
  original: string;
  compressed: string;
  originalTokens: number;
  compressedTokens: number;
  agent: string | null;
  timestamp: number;
  transforms: string[];
  savingsPercent: number;
}

export interface SharedContextStats {
  entries: number;
  totalOriginalTokens: number;
  totalCompressedTokens: number;
  totalTokensSaved: number;
  savingsPercent: number;
}

export interface SharedContextOptions extends HeadroomClientOptions {
  model?: string;
  ttl?: number;
  maxEntries?: number;
}

export class SharedContext {
  private entries = new Map<string, ContextEntry>();
  // The order in which entries were written. `timestamp` only has millisecond
  // resolution, and Map.set on an existing key keeps its original position, so
  // without this a rewrite in its predecessor's millisecond reads as the older
  // of the two and is evicted first.
  private writeOrder = new WeakMap<ContextEntry, number>();
  private writes = 0;
  private client: HeadroomClient;
  private model: string;
  private ttl: number;
  private maxEntries: number;

  constructor(options: SharedContextOptions = {}) {
    const { model, ttl, maxEntries, ...clientOptions } = options;
    this.client = new HeadroomClient(clientOptions);
    this.model = model ?? "claude-sonnet-4-5-20250929";
    this.ttl = ttl ?? 3600;
    this.maxEntries = maxEntries ?? 100;
    // A bound below 1 can never be met: evictIfFull would spin forever.
    if (!(this.maxEntries >= 1)) {
      throw new RangeError(
        `SharedContext maxEntries must be at least 1, got ${this.maxEntries}`,
      );
    }
  }

  /**
   * Store content with compression.
   */
  async put(
    key: string,
    content: string,
    options?: { agent?: string },
  ): Promise<ContextEntry> {
    const messages = [{ role: "user" as const, content }];
    let result: CompressResult;
    try {
      result = await this.client.compress(messages, { model: this.model });
    } catch {
      // If proxy unavailable, store uncompressed
      result = {
        messages,
        tokensBefore: content.length / 4, // rough estimate
        tokensAfter: content.length / 4,
        tokensSaved: 0,
        compressionRatio: 1.0,
        transformsApplied: [],
        ccrHashes: [],
        compressed: false,
      };
    }

    const compressed = result.compressed
      ? typeof result.messages[0]?.content === "string"
        ? result.messages[0].content
        : JSON.stringify(result.messages[0]?.content ?? content)
      : content;

    const entry: ContextEntry = {
      key,
      original: content,
      compressed,
      originalTokens: result.tokensBefore,
      compressedTokens: result.tokensAfter,
      agent: options?.agent ?? null,
      timestamp: Date.now() / 1000,
      transforms: result.transformsApplied,
      savingsPercent:
        result.tokensBefore > 0
          ? ((result.tokensBefore - result.tokensAfter) / result.tokensBefore) *
            100
          : 0,
    };

    // Evict immediately before inserting, after the await above, so the size
    // check and the insert are one synchronous step: concurrent puts cannot
    // all pass the check and then overflow the bound. An update does not grow
    // the map, so it must not evict an unrelated entry.
    this.evictIfFull(key);
    this.writeOrder.set(entry, this.writes++);
    this.entries.set(key, entry);
    return entry;
  }

  /**
   * Get content by key. Returns compressed by default, full original if full=true.
   */
  get(key: string, options?: { full?: boolean }): string | null {
    const entry = this.entries.get(key);
    if (!entry) return null;

    if (Date.now() / 1000 - entry.timestamp > this.ttl) {
      this.entries.delete(key);
      return null;
    }

    return options?.full ? entry.original : entry.compressed;
  }

  /**
   * Get full entry metadata.
   */
  getEntry(key: string): ContextEntry | null {
    const entry = this.entries.get(key);
    if (!entry) return null;

    if (Date.now() / 1000 - entry.timestamp > this.ttl) {
      this.entries.delete(key);
      return null;
    }

    return entry;
  }

  /**
   * List all stored keys (excluding expired).
   */
  keys(): string[] {
    this.evictExpired();
    return Array.from(this.entries.keys());
  }

  /**
   * Get aggregated statistics.
   */
  stats(): SharedContextStats {
    this.evictExpired();
    let totalOriginal = 0;
    let totalCompressed = 0;

    for (const entry of this.entries.values()) {
      totalOriginal += entry.originalTokens;
      totalCompressed += entry.compressedTokens;
    }

    const saved = totalOriginal - totalCompressed;
    return {
      entries: this.entries.size,
      totalOriginalTokens: totalOriginal,
      totalCompressedTokens: totalCompressed,
      totalTokensSaved: saved,
      savingsPercent: totalOriginal > 0 ? (saved / totalOriginal) * 100 : 0,
    };
  }

  /**
   * Clear all entries.
   */
  clear(): void {
    this.entries.clear();
  }

  private evictExpired(): void {
    const now = Date.now() / 1000;
    for (const [key, entry] of this.entries) {
      if (now - entry.timestamp > this.ttl) {
        this.entries.delete(key);
      }
    }
  }

  private evictIfFull(incomingKey?: string): void {
    this.evictExpired();
    if (incomingKey !== undefined && this.entries.has(incomingKey)) {
      return;
    }
    while (this.entries.size >= this.maxEntries) {
      // Evict the entry written longest ago, like the Python implementation,
      // not the first key inserted: re-writing a key keeps its Map position.
      let oldestKey: string | undefined;
      let oldestTimestamp = Infinity;
      let oldestWrite = Infinity;
      for (const [key, entry] of this.entries) {
        // Ties on `timestamp` fall back to write order: two writes can share a
        // millisecond, and the later one must not look older.
        const write = this.writeOrder.get(entry) ?? 0;
        if (
          entry.timestamp < oldestTimestamp ||
          (entry.timestamp === oldestTimestamp && write < oldestWrite)
        ) {
          oldestTimestamp = entry.timestamp;
          oldestWrite = write;
          oldestKey = key;
        }
      }
      if (oldestKey === undefined) break; // nothing left to evict
      this.entries.delete(oldestKey);
    }
  }
}
