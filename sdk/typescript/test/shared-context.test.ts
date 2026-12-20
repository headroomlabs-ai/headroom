/**
 * Tests for SharedContext — matches Python test_shared_context.py patterns.
 * Uses mocked proxy (no real server needed).
 */
import { describe, it, expect, vi, beforeEach } from "vitest";
import { HeadroomCompressError, HeadroomConnectionError } from "../src/errors.js";
import { SharedContext } from "../src/shared-context.js";
import type { ContextEntry, SharedContextStats } from "../src/shared-context.js";

// Mock fetch globally
const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

function mockCompressResponse(
  content: string,
  tokensBefore = 100,
  tokensAfter = 30,
) {
  return {
    ok: true,
    json: async () => ({
      messages: [{ role: "user", content: `[compressed] ${content.slice(0, 20)}...` }],
      tokens_before: tokensBefore,
      tokens_after: tokensAfter,
      tokens_saved: tokensBefore - tokensAfter,
      compression_ratio: tokensAfter / tokensBefore,
      transforms_applied: ["smart_crusher"],
      ccr_hashes: [],
    }),
  };
}

describe("SharedContext put/get", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("put and get compressed content", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("test data"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    const entry = await ctx.put("key1", "test data");

    expect(entry.key).toBe("key1");
    expect(entry.originalTokens).toBe(100);
    expect(entry.compressedTokens).toBe(30);
    expect(entry.savingsPercent).toBe(70);

    const result = ctx.get("key1");
    expect(result).toContain("[compressed]");
  });

  it("get with full=true returns original", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("full data"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    await ctx.put("key1", "full data");

    const full = ctx.get("key1", { full: true });
    expect(full).toBe("full data");
  });

  it("get missing key returns null", () => {
    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    expect(ctx.get("nonexistent")).toBeNull();
  });

  it("overwrite key replaces entry", async () => {
    mockFetch
      .mockResolvedValueOnce(mockCompressResponse("first"))
      .mockResolvedValueOnce(mockCompressResponse("second"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    await ctx.put("key1", "first");
    await ctx.put("key1", "second");

    const full = ctx.get("key1", { full: true });
    expect(full).toBe("second");
  });

  it("getEntry returns metadata", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("metadata test"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    await ctx.put("key1", "metadata test", { agent: "agent-A" });

    const entry = ctx.getEntry("key1");
    expect(entry).not.toBeNull();
    expect(entry!.agent).toBe("agent-A");
    expect(entry!.transforms).toEqual(["smart_crusher"]);
  });

  it("getEntry returns null for missing key", () => {
    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    expect(ctx.getEntry("missing")).toBeNull();
  });
});

describe("SharedContext expiry", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("expired entry returns null on get", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("expiring"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787", ttl: 1 });
    await ctx.put("key1", "expiring");

    // Manually expire by manipulating timestamp
    const entry = ctx.getEntry("key1")!;
    (entry as any).timestamp = Date.now() / 1000 - 10; // 10 seconds ago
    // Re-set entry with expired timestamp via internal map
    (ctx as any).entries.set("key1", entry);

    expect(ctx.get("key1")).toBeNull();
  });

  it("expired entry is cleaned from getEntry", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("expiring"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787", ttl: 1 });
    await ctx.put("key1", "expiring");

    const entry = ctx.getEntry("key1")!;
    (entry as any).timestamp = Date.now() / 1000 - 10;
    (ctx as any).entries.set("key1", entry);

    expect(ctx.getEntry("key1")).toBeNull();
  });
});

describe("SharedContext keys", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("lists active keys", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("data"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    await ctx.put("a", "data");
    await ctx.put("b", "data");

    expect(ctx.keys()).toEqual(["a", "b"]);
  });

  it("excludes expired keys", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("data"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787", ttl: 1 });
    await ctx.put("fresh", "data");
    await ctx.put("stale", "data");

    // Expire "stale"
    const entry = (ctx as any).entries.get("stale");
    entry.timestamp = Date.now() / 1000 - 10;

    expect(ctx.keys()).toEqual(["fresh"]);
  });
});

describe("SharedContext stats", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("aggregates statistics", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("data", 200, 60));

    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    await ctx.put("a", "data");
    await ctx.put("b", "data");

    const stats = ctx.stats();
    expect(stats.entries).toBe(2);
    expect(stats.totalOriginalTokens).toBe(400);
    expect(stats.totalCompressedTokens).toBe(120);
    expect(stats.totalTokensSaved).toBe(280);
    expect(stats.savingsPercent).toBe(70);
  });

  it("empty stats", () => {
    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    const stats = ctx.stats();
    expect(stats.entries).toBe(0);
    expect(stats.savingsPercent).toBe(0);
  });
});

describe("SharedContext eviction", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("evicts oldest at capacity", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("data"));

    const ctx = new SharedContext({
      baseUrl: "http://test:8787",
      maxEntries: 2,
    });
    await ctx.put("first", "data");
    await ctx.put("second", "data");
    await ctx.put("third", "data"); // should evict "first"

    expect(ctx.keys()).toEqual(["second", "third"]);
    expect(ctx.get("first")).toBeNull();
  });

  it("updating an existing key at capacity keeps the other entries", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("data"));

    const ctx = new SharedContext({
      baseUrl: "http://test:8787",
      maxEntries: 2,
    });
    await ctx.put("a", "data");
    await ctx.put("b", "data");
    await ctx.put("b", "data"); // update: the map does not grow

    expect(ctx.keys()).toEqual(["a", "b"]);
    expect(ctx.get("a")).not.toBeNull();
  });

  it("evicts the least recently written entry, not the first inserted", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("data"));

    const ctx = new SharedContext({
      baseUrl: "http://test:8787",
      maxEntries: 2,
    });
    const now = vi.spyOn(Date, "now");
    now.mockReturnValue(1_000_000);
    await ctx.put("a", "data");
    now.mockReturnValue(1_000_100);
    await ctx.put("b", "data");
    now.mockReturnValue(1_000_200);
    await ctx.put("a", "data"); // newest write, still first in Map order
    now.mockReturnValue(1_000_300);
    await ctx.put("c", "data"); // should evict "b"
    const keys = ctx.keys();
    now.mockRestore();

    expect(keys).toEqual(["a", "c"]);
  });

  it("breaks a same-millisecond tie by write order, not Map position", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("data"));

    const ctx = new SharedContext({
      baseUrl: "http://test:8787",
      maxEntries: 2,
    });
    const now = vi.spyOn(Date, "now");
    now.mockReturnValue(1_000_000);
    await ctx.put("a", "data");
    now.mockReturnValue(1_000_100);
    await ctx.put("b", "data");
    // The rewrite of "a" lands in the millisecond of "b"'s write, and Map.set
    // keeps "a" in first position: the tie must not read as "a is older".
    await ctx.put("a", "data");
    now.mockReturnValue(1_000_200);
    await ctx.put("c", "data"); // should evict "b"
    const keys = ctx.keys();
    now.mockRestore();

    expect(keys).toEqual(["a", "c"]);
  });

  it("holds the bound when puts run concurrently", async () => {
    mockFetch.mockImplementation(async () => {
      await new Promise((resolve) => setTimeout(resolve, 5));
      return mockCompressResponse("data");
    });

    const ctx = new SharedContext({
      baseUrl: "http://test:8787",
      maxEntries: 2,
    });
    await Promise.all(
      ["k1", "k2", "k3", "k4", "k5"].map((key) => ctx.put(key, "data")),
    );

    expect(ctx.stats().entries).toBeLessThanOrEqual(2);
    expect(ctx.keys().length).toBeLessThanOrEqual(2);
  });
});

describe("SharedContext maxEntries validation", () => {
  it.each([0, -1, Number.NaN])("rejects maxEntries %s", (maxEntries) => {
    expect(
      () => new SharedContext({ baseUrl: "http://test:8787", maxEntries }),
    ).toThrow(RangeError);
  });

  it("accepts maxEntries 1", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("data"));
    const ctx = new SharedContext({ baseUrl: "http://test:8787", maxEntries: 1 });
    await ctx.put("a", "data");
    await ctx.put("b", "data");
    expect(ctx.keys()).toEqual(["b"]);
  });

  it("evictIfFull returns on an empty map even if the bound is 0", () => {
    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    // Bypass the constructor check to prove the loop itself terminates.
    (ctx as unknown as { maxEntries: number }).maxEntries = 0;
    (ctx as unknown as { evictIfFull(): void }).evictIfFull();
    expect(ctx.keys()).toEqual([]);
  });
});

describe("SharedContext clear", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("removes all entries", async () => {
    mockFetch.mockResolvedValue(mockCompressResponse("data"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    await ctx.put("a", "data");
    await ctx.put("b", "data");

    ctx.clear();
    expect(ctx.keys()).toEqual([]);
    expect(ctx.stats().entries).toBe(0);
  });
});

describe("SharedContext fallback on proxy failure", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("does not evict an entry when compression fails with fallback disabled", async () => {
    const ctx = new SharedContext({ maxEntries: 1, fallback: false, retries: 0 });
    mockFetch.mockResolvedValueOnce(mockCompressResponse("saved"));
    await ctx.put("first", "saved");

    mockFetch.mockRejectedValueOnce(new Error("connection refused"));
    await expect(ctx.put("next", "lost")).rejects.toThrow(HeadroomConnectionError);
    expect(ctx.keys()).toEqual(["first"]);
    expect(ctx.get("first", { full: true })).toBe("saved");
  });

  it("preserves the previous value on a client error even with fallback enabled", async () => {
    const ctx = new SharedContext({ fallback: true });
    mockFetch.mockResolvedValueOnce(mockCompressResponse("saved"));
    await ctx.put("key", "saved");

    mockFetch.mockResolvedValueOnce({
      ok: false,
      status: 400,
      json: async () => ({ error: { type: "invalid_request", message: "Missing model" } }),
    });
    await expect(ctx.put("key", "lost")).rejects.toThrow(HeadroomCompressError);
    expect(ctx.get("key", { full: true })).toBe("saved");
  });

  it("stores uncompressed when proxy unavailable", async () => {
    mockFetch.mockRejectedValue(new Error("connection refused"));

    const ctx = new SharedContext({ baseUrl: "http://test:8787" });
    const entry = await ctx.put("key1", "fallback data");

    expect(entry.key).toBe("key1");
    expect(entry.original).toBe("fallback data");
    // Uncompressed — original equals compressed
    expect(entry.compressed).toBe("fallback data");
  });
});
