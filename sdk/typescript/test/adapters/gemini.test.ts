/**
 * Tests for Gemini adapter — withHeadroom for Google Generative AI.
 */
import { describe, it, expect, vi, beforeEach } from "vitest";
import { withHeadroom } from "../../src/adapters/gemini.js";

const mockFetch = vi.fn();
vi.stubGlobal("fetch", mockFetch);

function mockCompressResponse(messages: any[]) {
  return {
    ok: true,
    json: async () => ({
      messages: [{ role: "user", content: "compressed content" }],
      tokens_before: 500,
      tokens_after: 100,
      tokens_saved: 400,
      compression_ratio: 0.2,
      transforms_applied: ["smart_crusher"],
      ccr_hashes: [],
    }),
  };
}

describe("Gemini withHeadroom", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it.each(["generateContent", "generateContentStream"] as const)(
    "forwards per-request SDK options from %s",
    async (method) => {
      mockFetch.mockResolvedValueOnce(mockCompressResponse([]));
      const model = {
        generateContent: vi.fn<(params: unknown, options?: unknown) => Promise<unknown>>(),
        generateContentStream: vi.fn<(params: unknown, options?: unknown) => Promise<unknown>>(),
      };
      const wrapped = withHeadroom(model);
      const options = { timeout: 1000, signal: new AbortController().signal };

      await wrapped[method]("input", options);

      expect(model[method].mock.calls[0][1]).toBe(options);
    },
  );

  it("wraps generateContent with compression", async () => {
    const originalResult = { response: { text: () => "Generated text" } };
    const mockModel = {
      generateContent: vi.fn().mockResolvedValue(originalResult),
    };

    mockFetch.mockResolvedValue(mockCompressResponse([]));

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });

    const result = await wrapped.generateContent({
      contents: [
        { role: "user", parts: [{ text: "Hello Gemini" }] },
      ],
    });

    // The original generateContent was called
    expect(mockModel.generateContent).toHaveBeenCalled();
    expect(result).toBe(originalResult);

    // Compression was triggered
    expect(mockFetch).toHaveBeenCalled();
  });

  it("wraps generateContentStream if available", async () => {
    const originalResult = { stream: "mock stream" };
    const mockModel = {
      generateContent: vi.fn(),
      generateContentStream: vi.fn().mockResolvedValue(originalResult),
    };

    mockFetch.mockResolvedValue(mockCompressResponse([]));

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });

    const result = await wrapped.generateContentStream({
      contents: [{ role: "user", parts: [{ text: "Stream test" }] }],
    });

    expect(mockModel.generateContentStream).toHaveBeenCalled();
    expect(result).toBe(originalResult);
  });

  it("passes through other model methods", () => {
    const mockModel = {
      generateContent: vi.fn(),
      countTokens: vi.fn().mockReturnValue(42),
    };

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    expect(wrapped.countTokens()).toBe(42);
  });

  it("uses model option for compression", async () => {
    const mockModel = {
      generateContent: vi.fn().mockResolvedValue({}),
    };

    mockFetch.mockResolvedValue(mockCompressResponse([]));

    const wrapped = withHeadroom(mockModel, {
      baseUrl: "http://test:8787",
      model: "gemini-2.0-flash",
    });

    await wrapped.generateContent({
      contents: [{ role: "user", parts: [{ text: "test" }] }],
    });

    const [, opts] = mockFetch.mock.calls[0];
    const body = JSON.parse(opts.body);
    expect(body.model).toBe("gemini-2.0-flash");
  });

  it("falls back gracefully on proxy failure", async () => {
    const originalResult = { response: { text: () => "ok" } };
    const mockModel = {
      generateContent: vi.fn().mockResolvedValue(originalResult),
    };

    // Proxy fails, fallback returns original messages uncompressed
    mockFetch.mockResolvedValue({
      ok: true,
      json: async () => ({
        messages: [{ role: "user", content: "Hello Gemini" }],
        tokens_before: 0,
        tokens_after: 0,
        tokens_saved: 0,
        compression_ratio: 1.0,
        transforms_applied: [],
        ccr_hashes: [],
      }),
    });

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    const result = await wrapped.generateContent({
      contents: [{ role: "user", parts: [{ text: "Hello Gemini" }] }],
    });

    expect(result).toBe(originalResult);
  });

  it("preserves inline image parts through compression", async () => {
    const mockModel = {
      generateContent: vi.fn().mockResolvedValue({ response: { text: () => "a cat" } }),
    };
    // The proxy keeps the image part (it only compresses text).
    mockFetch.mockResolvedValue({
      ok: true,
      json: async () => ({
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "what is this?" },
              { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
            ],
          },
        ],
        tokens_before: 500,
        tokens_after: 100,
        tokens_saved: 400,
        compression_ratio: 0.2,
        transforms_applied: ["smart_crusher"],
        ccr_hashes: [],
      }),
    });

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    await wrapped.generateContent({
      contents: [
        {
          role: "user",
          parts: [{ text: "what is this?" }, { inlineData: { mimeType: "image/png", data: "AAAA" } }],
        },
      ],
    });

    // The image must reach the proxy as an image_url part ...
    const body = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(body.messages[0].content).toEqual([
      { type: "text", text: "what is this?" },
      { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
    ]);
    // ... and come back to the model as an inlineData part.
    expect(mockModel.generateContent).toHaveBeenCalledWith({
      contents: [
        {
          role: "user",
          parts: [{ text: "what is this?" }, { inlineData: { mimeType: "image/png", data: "AAAA" } }],
        },
      ],
    });
  });

  it("keeps an image-only turn when the proxy is unreachable", async () => {
    const mockModel = { generateContent: vi.fn().mockResolvedValue({}) };
    mockFetch.mockRejectedValue(new Error("connect ECONNREFUSED"));

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    const contents = [
      { role: "user", parts: [{ inlineData: { mimeType: "image/png", data: "AAAA" } }] },
    ];
    await wrapped.generateContent({ contents });

    expect(mockModel.generateContent).toHaveBeenCalledWith({ contents });
  });

  it("accepts a plain string and a part array as a single user turn", async () => {
    const mockModel = { generateContent: vi.fn().mockResolvedValue({}) };
    mockFetch.mockResolvedValue(mockCompressResponse([]));

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });

    await wrapped.generateContent("text");
    const firstBody = JSON.parse(mockFetch.mock.calls[0][1].body);
    expect(firstBody.messages).toEqual([{ role: "user", content: "text" }]);

    // A top-level array is the parts of one turn, not several turns: media in
    // it must reach the proxy alongside the text.
    await wrapped.generateContent([
      "describe",
      { inlineData: { mimeType: "image/png", data: "AAAA" } },
    ]);
    const secondBody = JSON.parse(mockFetch.mock.calls[1][1].body);
    expect(secondBody.messages[0].content).toEqual([
      { type: "text", text: "describe" },
      { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
    ]);
  });

  it("rebuilds a request object when a string prompt is compressed", async () => {
    const mockModel = { generateContent: vi.fn().mockResolvedValue({}) };
    mockFetch.mockResolvedValue(mockCompressResponse([]));

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    await wrapped.generateContent("text");

    // The SDK would read a bare Contents array as the parts of one turn.
    expect(mockModel.generateContent).toHaveBeenCalledWith({
      contents: [{ role: "user", parts: [{ text: "compressed content" }] }],
    });
  });

  it("passes string params through when nothing was compressed", async () => {
    const mockModel = { generateContent: vi.fn().mockResolvedValue({}) };
    mockFetch.mockRejectedValue(new Error("connect ECONNREFUSED"));

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    await wrapped.generateContent("text");

    expect(mockModel.generateContent).toHaveBeenCalledWith("text");
  });

  // Issue #4770: Gemini 3 rejects a function-call turn whose functionCall lost its
  // thoughtSignature. The proxy preserves extra keys, so echoing the request back is
  // what the real service does; the adapter must still hand the model signed parts.
  it("keeps thought signatures and call ids through a proxy round trip", async () => {
    const mockModel = { generateContent: vi.fn().mockResolvedValue({}) };
    mockFetch.mockImplementation(async (_url: string, opts: any) => ({
      ok: true,
      json: async () => ({
        messages: JSON.parse(opts.body).messages,
        tokens_before: 500,
        tokens_after: 400,
        tokens_saved: 100,
        compression_ratio: 0.8,
        transforms_applied: ["smart_crusher"],
        ccr_hashes: [],
      }),
    }));

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    await wrapped.generateContent({
      contents: [
        { role: "user", parts: [{ text: "What is the weather in Paris?" }] },
        {
          role: "model",
          parts: [
            { text: "Let me look that up.", thought: true, thoughtSignature: "sig-thought-1" },
            {
              functionCall: { id: "call_abc123", name: "get_weather", args: { city: "Paris" } },
              thoughtSignature: "sig-call-1",
            },
          ],
        },
        {
          role: "user",
          parts: [{ functionResponse: { id: "call_abc123", name: "get_weather", response: { tempC: 21 } } }],
        },
      ],
    });

    expect(mockModel.generateContent).toHaveBeenCalledWith({
      contents: [
        { role: "user", parts: [{ text: "What is the weather in Paris?" }] },
        {
          role: "model",
          parts: [
            { text: "Let me look that up.", thought: true, thoughtSignature: "sig-thought-1" },
            {
              functionCall: { id: "call_abc123", name: "get_weather", args: { city: "Paris" } },
              thoughtSignature: "sig-call-1",
            },
          ],
        },
        {
          role: "user",
          parts: [{ functionResponse: { id: "call_abc123", name: "get_weather", response: { tempC: 21 } } }],
        },
      ],
    });
  });
});

describe("Gemini withHeadroom keeps untranslated parts", () => {
  it("hands code execution parts and a multimodal functionResponse back as sent", async () => {
    const mockModel = { generateContent: vi.fn().mockResolvedValue({}) };
    // The proxy copies messages and their blocks; echo them after a JSON round trip.
    mockFetch.mockImplementation(async (_url: string, opts: any) => ({
      ok: true,
      json: async () => ({
        messages: JSON.parse(opts.body).messages,
        tokens_before: 500,
        tokens_after: 400,
        tokens_saved: 100,
        compression_ratio: 0.8,
        transforms_applied: ["smart_crusher"],
        ccr_hashes: [],
      }),
    }));
    const contents = [
      { role: "user", parts: [{ text: "Plot the CPU series and tell me the peak." }] },
      {
        role: "model",
        parts: [
          { text: "Computing the peak first.", thought: true, thoughtSignature: "sig-thought-1" },
          { executableCode: { language: "PYTHON", code: "print(max(cpu))" }, thoughtSignature: "sig-code-1" },
          { codeExecutionResult: { outcome: "OUTCOME_OK", output: "97.5\n" } },
          { functionCall: { id: "call_1", name: "render_chart", args: { series: "cpu" } } },
        ],
      },
      {
        role: "user",
        parts: [
          {
            functionResponse: {
              id: "call_1",
              name: "render_chart",
              response: { status: "ok" },
              parts: [{ inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=", displayName: "cpu.png" } }],
            },
          },
        ],
      },
    ];

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    await wrapped.generateContent({ contents });

    expect(mockModel.generateContent).toHaveBeenCalledWith({ contents });
  });
});

describe("Gemini withHeadroom keeps part order", () => {
  it("hands a turn of parallel function responses and trailing parts back as one turn in order", async () => {
    const mockModel = { generateContent: vi.fn().mockResolvedValue({}) };
    // The proxy copies messages and their blocks; echo them after a JSON round trip.
    mockFetch.mockImplementation(async (_url: string, opts: any) => ({
      ok: true,
      json: async () => ({
        messages: JSON.parse(opts.body).messages,
        tokens_before: 500,
        tokens_after: 400,
        tokens_saved: 100,
        compression_ratio: 0.8,
        transforms_applied: ["smart_crusher"],
        ccr_hashes: [],
      }),
    }));
    const contents = [
      { role: "user", parts: [{ text: "Compare both regions." }] },
      {
        role: "model",
        parts: [
          { functionCall: { id: "call_a", name: "get_metrics", args: { region: "eu" } }, thoughtSignature: "sig-call-1" },
          { toolCall: { name: "google_search", args: { query: "eu-west latency" } } },
          { functionCall: { id: "call_b", name: "get_metrics", args: { region: "us" } } },
        ],
      },
      {
        role: "user",
        parts: [
          { functionResponse: { id: "call_a", name: "get_metrics", response: { p99: 310 } } },
          { toolResponse: { name: "google_search", response: { results: [] } } },
          { functionResponse: { id: "call_b", name: "get_metrics", response: { p99: 280 } } },
          { text: "Use the EU numbers as the baseline." },
        ],
      },
    ];

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    await wrapped.generateContent({ contents });

    expect(mockModel.generateContent).toHaveBeenCalledWith({ contents });
  });
});

describe("Gemini withHeadroom keeps text parts apart", () => {
  it("hands back a turn of two texts, a functionResponse and a file with all four parts", async () => {
    const mockModel = { generateContent: vi.fn().mockResolvedValue({}) };
    // The proxy copies messages and their blocks; echo them after a JSON round trip.
    mockFetch.mockImplementation(async (_url: string, opts: any) => ({
      ok: true,
      json: async () => ({
        messages: JSON.parse(opts.body).messages,
        tokens_before: 500,
        tokens_after: 400,
        tokens_saved: 100,
        compression_ratio: 0.8,
        transforms_applied: ["smart_crusher"],
        ccr_hashes: [],
      }),
    }));
    const contents = [
      { role: "user", parts: [{ text: "Render the CPU chart." }] },
      { role: "model", parts: [{ functionCall: { name: "render", args: {} } }] },
      {
        role: "user",
        parts: [
          { text: "Chart" },
          { text: "CPU utilization" },
          { functionResponse: { name: "render", response: { ok: true } } },
          { fileData: { mimeType: "image/png", fileUri: "https://example.com/chart.png" } },
        ],
      },
    ];

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787" });
    await wrapped.generateContent({ contents });

    expect(mockModel.generateContent).toHaveBeenCalledWith({ contents });
  });
});

describe("Gemini withHeadroom keeps the frozen prefix and prices attachments", () => {
  it("restates frozenMessageCount for the cached turns and sends a tool attachment in a message of its own", async () => {
    const mockModel = { generateContent: vi.fn().mockResolvedValue({}) };
    mockFetch.mockImplementation(async (_url: string, opts: any) => ({
      ok: true,
      json: async () => ({
        messages: JSON.parse(opts.body).messages,
        tokens_before: 500,
        tokens_after: 400,
        tokens_saved: 100,
        compression_ratio: 0.8,
        transforms_applied: ["smart_crusher"],
        ccr_hashes: [],
      }),
    }));
    // Five cached turns, then a new question. Turn 2 is two proxy messages and turn 4 is the
    // carrier of the chart's attachment plus the chart response, so the five turns are seven
    // proxy messages: the attachment at index 5, the chart response at index 6.
    const contents = [
      { role: "user", parts: [{ text: "Chart the EU latency." }] },
      { role: "model", parts: [{ functionCall: { id: "call_a", name: "get_metrics", args: { region: "eu" } } }] },
      {
        role: "user",
        parts: [
          { text: "EU first." },
          { functionResponse: { id: "call_a", name: "get_metrics", response: { p99: 310 } } },
          { text: "Now chart it." },
        ],
      },
      { role: "model", parts: [{ functionCall: { id: "call_b", name: "render_chart", args: {} } }] },
      {
        role: "user",
        parts: [
          {
            functionResponse: {
              id: "call_b",
              name: "render_chart",
              response: { ok: true },
              parts: [{ inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } }],
            },
          },
        ],
      },
      { role: "user", parts: [{ text: "What stands out?" }] },
    ];

    const wrapped = withHeadroom(mockModel, { baseUrl: "http://test:8787", config: { frozenMessageCount: 5 } });
    await wrapped.generateContent({ contents });

    const body = JSON.parse(mockFetch.mock.calls[mockFetch.mock.calls.length - 1][1].body);
    const chart = body.messages.findIndex((m: any) => m.role === "tool" && m.tool_call_id === "call_b");
    expect(chart).toBe(6);
    expect(body.config.frozen_message_count).toBe(7);
    expect(body.messages[chart].content).toBe('{"ok":true}');
    expect(body.messages[5].content.map((b: any) => b.type)).toEqual(["image_url"]);
    expect(mockModel.generateContent).toHaveBeenCalledWith({ contents });
  });
});
