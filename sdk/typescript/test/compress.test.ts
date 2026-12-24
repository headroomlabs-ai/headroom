import { describe, it, expect, vi, beforeEach } from "vitest";
import { compress } from "../src/compress.js";
import { HeadroomClient } from "../src/client.js";
import type { OpenAIMessage } from "../src/types.js";

const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

function okResponse(overrides = {}) {
  return new Response(
    JSON.stringify({
      messages: [{ role: "user", content: "hello" }],
      tokens_before: 100,
      tokens_after: 30,
      tokens_saved: 70,
      compression_ratio: 0.3,
      transforms_applied: ["smart_crusher"],
      ccr_hashes: [],
      ...overrides,
    }),
    { status: 200, headers: { "Content-Type": "application/json" } },
  );
}

describe("compress()", () => {
  beforeEach(() => {
    mockFetch.mockReset();
  });

  it("compresses messages and returns CompressResult", async () => {
    mockFetch.mockResolvedValueOnce(okResponse());

    const messages: OpenAIMessage[] = [{ role: "user", content: "hello" }];
    const result = await compress(messages, {
      model: "gpt-4o",
      baseUrl: "http://localhost:8787",
    });

    expect(result.compressed).toBe(true);
    expect(result.tokensBefore).toBe(100);
    expect(result.tokensAfter).toBe(30);
    expect(result.tokensSaved).toBe(70);
  });

  it("passes all options through to the HTTP call", async () => {
    mockFetch.mockResolvedValueOnce(okResponse());

    await compress([{ role: "user", content: "hello" }], {
      model: "claude-sonnet-4-5-20250929",
      baseUrl: "http://custom:9999",
      apiKey: "hr_mykey",
    });

    const [url, opts] = mockFetch.mock.calls[0];
    expect(url).toBe("http://custom:9999/v1/compress");
    expect(opts.headers["Authorization"]).toBe("Bearer hr_mykey");
    const body = JSON.parse(opts.body);
    expect(body.model).toBe("claude-sonnet-4-5-20250929");
  });

  it("uses provided client instance instead of creating new one", async () => {
    const mockClient = {
      compress: vi.fn().mockResolvedValue({
        messages: [],
        tokensBefore: 0,
        tokensAfter: 0,
        tokensSaved: 0,
        compressionRatio: 1.0,
        transformsApplied: [],
        ccrHashes: [],
        compressed: false,
      }),
    };

    await compress([{ role: "user", content: "hello" }], {
      client: mockClient,
      model: "gpt-4o",
    });

    expect(mockClient.compress).toHaveBeenCalledOnce();
    expect(mockFetch).not.toHaveBeenCalled(); // no HTTP call
  });

  it("handles multi-turn conversation with tool calls", async () => {
    mockFetch.mockResolvedValueOnce(okResponse());

    const messages: OpenAIMessage[] = [
      { role: "system", content: "You are a helpful assistant" },
      { role: "user", content: "Search for data" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            id: "tc_1",
            type: "function",
            function: { name: "search", arguments: '{"q":"data"}' },
          },
        ],
      },
      {
        role: "tool",
        content: '{"results": [1, 2, 3]}',
        tool_call_id: "tc_1",
      },
      { role: "user", content: "Summarize" },
    ];

    const result = await compress(messages, {
      model: "gpt-4o",
      baseUrl: "http://localhost:8787",
    });

    expect(result.compressed).toBe(true);
    // Verify all messages were sent to proxy
    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.messages).toHaveLength(5);
  });

  it("round-trips a Gemini functionCall with no args", async () => {
    const client = new HeadroomClient({ baseUrl: "http://127.0.0.1:9", fallback: true });
    const messages = [
      { role: "user", parts: [{ text: "call f" }] },
      { role: "model", parts: [{ functionCall: { name: "f" } }] },
      { role: "user", parts: [{ functionResponse: { name: "f", response: { ok: true } } }] },
    ];

    const result = await compress(messages, { client });

    expect(result.compressed).toBe(false);
    // The proxy sent an empty object for the missing args...
    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.messages[1].tool_calls[0].function.arguments).toBe("{}");
    // ...and it survives conversion back to Gemini.
    expect(result.messages[1]).toEqual({
      role: "model",
      parts: [{ functionCall: { name: "f", args: {} } }],
    });
  });

  it("leaves a non-object entry alone instead of dropping it", async () => {
    const result = await compress(["Keep this instruction", { role: "user", content: "hi" }], {
      model: "gpt-4o",
    });

    expect(result.compressed).toBe(false);
    expect(result.messages).toEqual(["Keep this instruction", { role: "user", content: "hi" }]);
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it("forwards a per-call config, overriding a provided client's config", async () => {
    mockFetch.mockResolvedValueOnce(okResponse());
    const client = new HeadroomClient({
      baseUrl: "http://localhost:8787",
      config: { mode: "lossy_inline" },
    });

    await compress([{ role: "user", content: "hello" }], {
      client,
      config: { mode: "ccr", targetRatio: 0.25 },
    });

    const [, opts] = mockFetch.mock.calls[0];
    const body = JSON.parse(opts.body);
    expect(body.config.mode).toBe("ccr");
    expect(body.config.target_ratio).toBe(0.25);
  });
});

describe("compress() autodetects Vercel media-only conversations", () => {
  beforeEach(() => {
    mockFetch.mockReset();
  });

  it("sends binary file parts as image_url data URIs and restores Vercel file parts", async () => {
    mockFetch.mockResolvedValueOnce(
      okResponse({
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "compressed" },
              { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==", part: "file" } },
            ],
          },
        ],
      }),
    );

    const result = await compress(
      [
        {
          role: "user",
          content: [
            { type: "text", text: "what is this?" },
            { type: "file", mediaType: "image/png", data: new Uint8Array([137, 80, 78, 71]) },
          ],
        },
      ],
      { baseUrl: "http://localhost:8787" },
    );

    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.messages[0].content[1]).toEqual({
      type: "image_url",
      image_url: { url: "data:image/png;base64,iVBORw==", part: "file" },
    });
    expect(JSON.stringify(body)).not.toContain('"0":137');
    expect(result.messages[0].content[1]).toEqual({ type: "file", mediaType: "image/png", data: "iVBORw==" });
  });
});

describe("compress() keeps Anthropic text documents through the public path", () => {
  beforeEach(() => {
    mockFetch.mockReset();
  });

  it("posts a document-only turn as the native document block and returns it unchanged", async () => {
    const doc = {
      type: "document",
      source: { type: "text", media_type: "text/plain", data: "Critical contract: do not delete account 123" },
      title: "Contract",
      citations: { enabled: true },
    };
    // The proxy passes non-text blocks through unchanged; echo the request's messages back.
    mockFetch.mockImplementationOnce(async (_url: string, init: any) => okResponse({ messages: JSON.parse(init.body).messages }));

    const result = await compress([{ role: "user", content: [doc] }], { baseUrl: "http://localhost:8787" });

    // Anthropic input is not converted: the document block itself reaches the proxy.
    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.messages).toEqual([{ role: "user", content: [doc] }]);
    expect(result.messages).toEqual([{ role: "user", content: [doc] }]);
  });
});

describe("compress() sends Anthropic-format input to the proxy natively", () => {
  beforeEach(() => {
    mockFetch.mockReset();
  });

  const anthropicTurn = [
    { role: "user", content: "search for X" },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "Search first.", signature: "SIG-1" },
        { type: "tool_use", id: "toolu_1", name: "search", input: { q: "X" } },
      ],
    },
    {
      role: "user",
      content: [{ type: "tool_result", tool_use_id: "toolu_1", content: "a\nb\nc" }],
    },
  ];

  it("posts the Anthropic blocks as-is and returns the proxy's messages unconverted", async () => {
    const returned = structuredClone(anthropicTurn);
    (returned[2].content as any[])[0].content = "[3 lines]";
    mockFetch.mockResolvedValueOnce(okResponse({ messages: returned }));

    const result = await compress(anthropicTurn, { baseUrl: "http://localhost:8787" });

    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.messages).toEqual(anthropicTurn);
    expect(result.messages).toEqual(returned);
  });
});

describe("compress() honors a declared input format", () => {
  beforeEach(() => {
    mockFetch.mockReset();
  });

  it("converts a text-only Vercel prompt both ways when format is declared, instead of autodetecting OpenAI", async () => {
    // Nothing in this prompt distinguishes it from OpenAI, so autodetection would hand it
    // to the proxy unconverted and return OpenAI shape (a string) to an AI SDK caller.
    const prompt = [{ role: "user", content: [{ type: "text", text: "hi" }] }];
    mockFetch.mockResolvedValueOnce(okResponse({ messages: [{ role: "user", content: "compressed" }] }));

    const result = await compress(prompt, { baseUrl: "http://localhost:8787", format: "vercel" });

    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.messages).toEqual([{ role: "user", content: "hi" }]);
    expect(result.messages).toEqual([{ role: "user", content: [{ type: "text", text: "compressed" }] }]);
  });
});

describe("compress() keeps OpenAI attachments on the autodetection path when messages carry providerOptions", () => {
  beforeEach(() => {
    mockFetch.mockReset();
  });

  it("passes an OpenAI user message with providerOptions, an image_url and a file part through unconverted", async () => {
    const messages = [
      {
        role: "user",
        providerOptions: { openai: {} },
        content: [
          { type: "text", text: "Describe this" },
          { type: "image_url", image_url: { url: "https://example.com/cat.png" } },
          { type: "file", file: { file_id: "file-abc", filename: "notes.pdf" } },
        ],
      },
    ];
    mockFetch.mockResolvedValueOnce(okResponse({ messages }));

    const result = await compress(messages, { baseUrl: "http://localhost:8787" });

    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.messages).toEqual(messages);
    expect(result.messages).toEqual(messages);
  });
});

describe("compress() restates positional config in proxy messages", () => {
  // `frozenMessageCount` and `protectRecent` count the caller's messages. A converted
  // conversation reaches the proxy as a different number of messages, so the counts have
  // to be restated or they cover the wrong messages.
  beforeEach(() => {
    mockFetch.mockReset();
  });

  // Seven Gemini turns. Turn 2 is two proxy messages (its text, then the tool message), so
  // the six cached turns are seven proxy messages and response B sits at index 5.
  const geminiTurns = [
    { role: "user", parts: [{ text: "Compare the regions." }] },
    { role: "model", parts: [{ functionCall: { id: "call_a", name: "get_metrics", args: { region: "eu" } } }] },
    {
      role: "user",
      parts: [
        { text: "EU first." },
        { functionResponse: { id: "call_a", name: "get_metrics", response: { p99: 310 } } },
        { text: "Now the US." },
      ],
    },
    { role: "model", parts: [{ functionCall: { id: "call_b", name: "get_metrics", args: { region: "us" } } }] },
    { role: "user", parts: [{ functionResponse: { id: "call_b", name: "get_metrics", response: { p99: 280 } } }] },
    { role: "model", parts: [{ text: "EU is slower." }] },
    { role: "user", parts: [{ text: "Why?" }] },
  ];

  function capturingClient() {
    const calls: Array<{ messages: any[]; config: any }> = [];
    const client = {
      compress: vi.fn(async (messages: any[], options: any) => {
        calls.push({ messages, config: options?.config });
        return {
          messages,
          tokensBefore: 100,
          tokensAfter: 80,
          tokensSaved: 20,
          compressionRatio: 0.8,
          transformsApplied: [],
          ccrHashes: [],
          compressed: true,
        };
      }),
    };
    return { client, calls };
  }

  it("freezes exactly the proxy messages of the cached turns", async () => {
    const { client, calls } = capturingClient();
    await compress(geminiTurns, { format: "gemini", client, config: { frozenMessageCount: 6 } });

    const { messages, config } = calls[0];
    const responseB = messages.findIndex((m) => m.role === "tool" && m.tool_call_id === "call_b");
    expect(responseB).toBe(5);
    expect(config.frozenMessageCount).toBe(7);
    // The first message past the prefix is the new question, the one turn not cached.
    expect(messages[config.frozenMessageCount]).toEqual({ role: "user", content: "Why?" });
    expect(messages).toHaveLength(8);
  });

  it("keeps a response behind a turn that carries an extra message inside the frozen prefix", async () => {
    // A response's attachment needs a message of its own, so the turns after it sit one slot
    // later than on main. The restated count follows. A part main cannot express (here a
    // server-side toolResponse) adds no message, so the count is the one main needs.
    const png = { inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } };
    const turns = (answerA: any, ...extra: any[]) => [
      { role: "model", parts: [{ functionCall: { id: "call_a", name: "get_metrics", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { id: "call_a", name: "get_metrics", response: { p99: 310 }, ...answerA } }, ...extra] },
      { role: "model", parts: [{ functionCall: { id: "call_b", name: "get_metrics", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { id: "call_b", name: "get_metrics", response: { p99: 280 } } }] },
      { role: "user", parts: [{ text: "Why?" }] },
    ];
    const sent = async (conversation: any[]) => {
      const { client, calls } = capturingClient();
      await compress(conversation, { format: "gemini", client, config: { frozenMessageCount: 4 } });
      const { messages, config } = calls[0];
      return {
        frozen: config.frozenMessageCount,
        responseB: messages.findIndex((m) => m.role === "tool" && m.tool_call_id === "call_b"),
      };
    };

    expect(await sent(turns({ parts: [png] }))).toEqual({ frozen: 5, responseB: 4 });
    expect(await sent(turns({}, { toolResponse: { name: "google_search", response: { results: [] } } }))).toEqual({
      frozen: 4,
      responseB: 3,
    });
  });

  it("does not count an attachment carrier in the restated protectRecent", async () => {
    // The last four turns are the source response, the render call, the render response and
    // the reply. With a PNG on the render response they are five proxy messages, one of them
    // the carrier. The proxy counts its recent window in turns of the conversation, where a
    // carrier takes no place, so the count sent is four either way.
    const turns = (answer: any) => [
      { role: "user", parts: [{ text: "Chart the handler latency." }] },
      { role: "model", parts: [{ functionCall: { id: "call_1", name: "fetch_source", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { id: "call_1", name: "fetch_source", response: { source: "def f(): pass" } } }] },
      { role: "model", parts: [{ functionCall: { id: "call_2", name: "render_chart", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { id: "call_2", name: "render_chart", response: { ok: true }, ...answer } }] },
      { role: "model", parts: [{ text: "Here is the chart." }] },
    ];
    const sent = async (conversation: any[]) => {
      const { client, calls } = capturingClient();
      await compress(conversation, { format: "gemini", client, config: { protectRecent: 4 } });
      const { messages, config } = calls[0];
      const source = messages.findIndex((m) => m.role === "tool" && m.tool_call_id === "call_1");
      const carriers = messages.slice(source).filter((m: any) => m._headroomGemini?.carrier).length;
      return { protectRecent: config.protectRecent, sourceFromEnd: messages.length - source, carriers };
    };

    expect(await sent(turns({}))).toEqual({ protectRecent: 4, sourceFromEnd: 4, carriers: 0 });
    expect(await sent(turns({ parts: [{ inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } }] }))).toEqual({
      protectRecent: 4,
      sourceFromEnd: 5,
      carriers: 1,
    });
  });

  it("does not count a carrier whose id a later call takes", async () => {
    // Turn 4's carrier is `gemini_carried_4`. The model then calls a function named
    // `carried_4` without an id, which is sent under the same id. A tool message answers a
    // call made before it, so the carrier is still one: the last five turns are six proxy
    // messages, and the count sent is five.
    const png = { inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } };
    const turns = [
      { role: "user", parts: [{ text: "Chart the handler latency." }] },
      { role: "model", parts: [{ functionCall: { id: "call_1", name: "fetch_source", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { id: "call_1", name: "fetch_source", response: { source: "def f(): pass" } } }] },
      { role: "model", parts: [{ functionCall: { id: "call_2", name: "render_chart", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { id: "call_2", name: "render_chart", response: { ok: true }, parts: [png] } }] },
      { role: "model", parts: [{ functionCall: { name: "carried_4", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { name: "carried_4", response: { ok: true } } }] },
    ];
    const { client, calls } = capturingClient();
    await compress(turns, { format: "gemini", client, config: { protectRecent: 5 } });

    const { messages, config } = calls[0];
    const source = messages.findIndex((m) => m.role === "tool" && m.tool_call_id === "call_1");
    expect(messages.filter((m: any) => m.tool_call_id === "gemini_carried_4" || m.tool_calls?.[0].id === "gemini_carried_4")).toHaveLength(3);
    expect(messages.length - source).toBe(6);
    expect(config.protectRecent).toBe(5);
  });

  it("restates protectRecent as the proxy messages of the last turns", async () => {
    const { client, calls } = capturingClient();
    // The last two turns (model call B, then its response and a note) are three proxy messages.
    const turns = [
      ...geminiTurns.slice(0, 4),
      {
        role: "user",
        parts: [
          { functionResponse: { id: "call_b", name: "get_metrics", response: { p99: 280 } } },
          { text: "Summarise both." },
        ],
      },
    ];
    await compress(turns, { format: "gemini", client, config: { protectRecent: 2 } });

    const { messages, config } = calls[0];
    expect(config.protectRecent).toBe(3);
    expect(messages.slice(-3).map((m) => m.role)).toEqual(["assistant", "user", "tool"]);
  });

  it("keeps the first response of a turn of two responses and two texts inside the recent window", async () => {
    // The POST body for protectRecent: 2 after a model turn that calls A and B. Response A is
    // second from the end, where main puts it, and the window covers both turns.
    mockFetch.mockImplementation(async (_url: string, init: any) => okResponse({ messages: JSON.parse(init.body).messages }));
    const turns = [
      { role: "user", parts: [{ text: "Compare the regions." }] },
      {
        role: "model",
        parts: [
          { functionCall: { id: "call_a", name: "get_metrics", args: { region: "eu" } } },
          { functionCall: { id: "call_b", name: "get_metrics", args: { region: "us" } } },
        ],
      },
      {
        role: "user",
        parts: [
          { functionResponse: { id: "call_a", name: "get_metrics", response: { p99: 310 } } },
          { text: "That was the EU." },
          { functionResponse: { id: "call_b", name: "get_metrics", response: { p99: 280 } } },
          { text: "And that the US." },
        ],
      },
    ];
    await compress(turns, { format: "gemini", baseUrl: "http://localhost:8787", config: { protectRecent: 2 } });

    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    const fromEnd = body.messages.length - body.messages.findIndex((m: any) => m.tool_call_id === "call_a");
    expect(body.messages.map((m: any) => m.role)).toEqual(["user", "assistant", "user", "tool", "tool"]);
    expect(fromEnd).toBe(2);
    expect(body.config.protect_recent).toBe(4);
  });

  it("restates a count set on the client, and a per-call count over it", async () => {
    const echo = async (_url: string, init: any) => okResponse({ messages: JSON.parse(init.body).messages });
    mockFetch.mockImplementation(echo);
    const client = new HeadroomClient({
      baseUrl: "http://localhost:8787",
      config: { frozenMessageCount: 6, protectRecent: 1 },
    });

    await compress(geminiTurns, { format: "gemini", client });
    expect(JSON.parse(mockFetch.mock.calls[0][1].body).config).toEqual({
      frozen_message_count: 7,
      protect_recent: 1,
    });

    await compress(geminiTurns, { format: "gemini", client, config: { frozenMessageCount: 3 } });
    expect(JSON.parse(mockFetch.mock.calls[1][1].body).config).toEqual({
      frozen_message_count: 4,
      protect_recent: 1,
    });
  });

  it("restates a count set on a client made by another copy of the package", async () => {
    // The package ships a CommonJS build and an ES-module build, each with its own
    // HeadroomClient class. A client from require() handed to the compress() of import() is
    // no instance of the class compress() knows, yet its config is the same field. Here the
    // second copy is a second evaluation of the module.
    const echo = async (_url: string, init: any) => okResponse({ messages: JSON.parse(init.body).messages });
    mockFetch.mockImplementation(echo);
    vi.resetModules();
    const other = await import("../src/client.js");
    expect(other.HeadroomClient).not.toBe(HeadroomClient);
    const client = new other.HeadroomClient({
      baseUrl: "http://localhost:8787",
      config: { frozenMessageCount: 3 },
    });
    // A question, a call, its response with a PNG, a reply. The carrier puts the response at
    // proxy index 3, so the three frozen turns are four proxy messages.
    const turns = [
      { role: "user", parts: [{ text: "Fetch the report." }] },
      { role: "model", parts: [{ functionCall: { id: "call_1", name: "fetch_report", args: {} } }] },
      {
        role: "user",
        parts: [
          {
            functionResponse: {
              id: "call_1",
              name: "fetch_report",
              response: { rows: [1, 2, 3] },
              parts: [{ inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } }],
            },
          },
        ],
      },
      { role: "model", parts: [{ text: "Here it is." }] },
    ];

    await compress(turns, { format: "gemini", client });

    const sent = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(sent.messages.findIndex((m: any) => m.tool_call_id === "call_1")).toBe(3);
    expect(sent.config).toEqual({ frozen_message_count: 4 });
  });

  it("restates the counts for a Vercel tool message that becomes several proxy messages", async () => {
    const { client, calls } = capturingClient();
    const prompt = [
      { role: "system", content: "Be brief." },
      { role: "user", content: [{ type: "text", text: "Check both regions." }] },
      {
        role: "assistant",
        content: [
          { type: "tool-call", toolCallId: "c1", toolName: "get_metrics", input: { region: "eu" } },
          { type: "tool-call", toolCallId: "c2", toolName: "get_metrics", input: { region: "us" } },
        ],
      },
      {
        role: "tool",
        content: [
          { type: "tool-result", toolCallId: "c1", toolName: "get_metrics", output: { type: "json", value: { p99: 310 } } },
          { type: "tool-result", toolCallId: "c2", toolName: "get_metrics", output: { type: "json", value: { p99: 280 } } },
        ],
      },
      { role: "user", content: [{ type: "text", text: "Why?" }] },
    ];
    await compress(prompt, { format: "vercel", client, config: { frozenMessageCount: 4, protectRecent: 2 } });

    const { messages, config } = calls[0];
    expect(messages.map((m) => m.role)).toEqual(["system", "user", "assistant", "tool", "tool", "user"]);
    expect(config).toEqual({ frozenMessageCount: 5, protectRecent: 3 });
  });

  it("leaves the counts alone when the proxy gets the caller's own messages", async () => {
    // Guard: OpenAI and Anthropic conversations are not converted, so the counts already fit.
    const { client, calls } = capturingClient();
    const config = { frozenMessageCount: 2, protectRecent: 1 };
    await compress(
      [
        { role: "user", content: "hi" },
        { role: "assistant", content: "hello" },
        { role: "user", content: "bye" },
      ],
      { format: "openai", client, config },
    );
    await compress(
      [
        { role: "user", content: [{ type: "text", text: "hi" }] },
        { role: "assistant", content: [{ type: "text", text: "hello" }] },
        { role: "user", content: [{ type: "text", text: "bye" }] },
      ],
      { format: "anthropic", client, config },
    );
    expect(calls.map((c) => c.config)).toEqual([config, config]);
  });

  it("passes a count it cannot read as a number of messages through for the proxy to reject", async () => {
    // Guard: the proxy answers a bad frozen_message_count with a 400; the SDK must not hide it.
    const { client, calls } = capturingClient();
    for (const bad of [-1, 2.5, 0]) {
      await compress(geminiTurns, { format: "gemini", client, config: { frozenMessageCount: bad, protectRecent: bad } });
    }
    expect(calls.map((c) => c.config.frozenMessageCount)).toEqual([-1, 2.5, 0]);
    expect(calls.map((c) => c.config.protectRecent)).toEqual([-1, 2.5, 0]);
  });

  it("caps a count larger than the conversation at every proxy message", async () => {
    const { client, calls } = capturingClient();
    await compress(geminiTurns, { format: "gemini", client, config: { frozenMessageCount: 50, protectRecent: 50 } });
    expect(calls[0].config).toEqual({ frozenMessageCount: 8, protectRecent: 8 });
  });
});
