/**
 * Tests for the SSE stream parser.
 */
import { describe, it, expect } from "vitest";
import { parseSSE, collectStream } from "../../src/utils/stream.js";

/** Build a Response whose body streams the given raw string chunks verbatim. */
function sseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(stream);
}

describe("parseSSE", () => {
  it.each(["break", "sentinel"])("cancels an open response on %s", async (end) => {
    let cancelled = false;
    const response = new Response(new ReadableStream<Uint8Array>({
      start(controller) {
        const done = end === "sentinel" ? "data: [DONE]\n\n" : "";
        controller.enqueue(new TextEncoder().encode('data: {"a":1}\n\n' + done));
      },
      cancel() {
        cancelled = true;
      },
    }));
    const events = [];
    for await (const event of parseSSE(response)) {
      events.push(event);
      if (end === "break") break;
    }
    expect(events).toEqual([{ a: 1 }]);
    expect(cancelled).toBe(true);
    expect(response.body!.locked).toBe(false);
  });

  it("preserves the original read error and releases the lock", async () => {
    const failure = new Error("connection interrupted");
    const response = new Response(new ReadableStream({
      start(controller) { controller.error(failure); },
    }));
    await expect(collectStream(parseSSE(response))).rejects.toBe(failure);
    expect(response.body!.locked).toBe(false);
  });

  it("accepts JSON data fields and the completion sentinel without a space", async () => {
    const events = await collectStream(
      parseSSE(
        sseResponse(['data:{"a":1}\n\n', 'data: {"b":2}\n\n', 'data:[DONE]\n\n', 'data: {"c":3}\n\n']),
      ),
    );
    expect(events).toEqual([{ a: 1 }, { b: 2 }]);
  });

  it("yields the final event when the stream has no trailing newline", async () => {
    // Regression: the last `data:` line was held back in the buffer and dropped
    // when the read loop exited on `done`.
    const events = await collectStream(
      parseSSE(sseResponse(['data: {"a":1}\n', 'data: {"b":2}'])),
    );
    expect(events).toEqual([{ a: 1 }, { b: 2 }]);
  });

  it("parses multiple newline-terminated events", async () => {
    const events = await collectStream(
      parseSSE(sseResponse(['data: {"a":1}\n', 'data: {"b":2}\n'])),
    );
    expect(events).toEqual([{ a: 1 }, { b: 2 }]);
  });

  it("reassembles an event split across chunk boundaries", async () => {
    const events = await collectStream(
      parseSSE(sseResponse(['data: {"a"', ":1}\n"])),
    );
    expect(events).toEqual([{ a: 1 }]);
  });

  it("stops at the [DONE] sentinel and ignores anything after it", async () => {
    const events = await collectStream(
      parseSSE(sseResponse(['data: {"a":1}\n', "data: [DONE]\n", 'data: {"b":2}\n'])),
    );
    expect(events).toEqual([{ a: 1 }]);
  });

  it("skips non-JSON data lines", async () => {
    const events = await collectStream(
      parseSSE(sseResponse(["event: ping\n", "data: not-json\n", 'data: {"a":1}\n'])),
    );
    expect(events).toEqual([{ a: 1 }]);
  });

  it("decodes a multi-byte character split across chunk boundaries", async () => {
    // "é" is 0xC3 0xA9; split the two bytes across reads so the flush matters.
    const encoder = new TextEncoder();
    const bytes = encoder.encode('data: {"s":"é"}');
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const split = bytes.indexOf(0xa9);
        controller.enqueue(bytes.slice(0, split));
        controller.enqueue(bytes.slice(split));
        controller.close();
      },
    });
    const events = await collectStream(parseSSE(new Response(stream)));
    expect(events).toEqual([{ s: "é" }]);
  });
});
