import { describe, it, expect } from "vitest";
import {
  vercelToOpenAI,
  openAIToVercel,
  anthropicToOpenAI,
  openAIToAnthropic,
  geminiToOpenAI,
  openAIToGemini,
  fromOpenAI,
  detectFormat,
  toOpenAI,
} from "../../src/utils/format.js";
import type { OpenAIMessage } from "../../src/types.js";

describe("vercelToOpenAI", () => {
  it("converts system message (passthrough)", () => {
    const result = vercelToOpenAI([
      { role: "system", content: "You are helpful" },
    ]);
    expect(result).toEqual([{ role: "system", content: "You are helpful" }]);
  });

  it("converts user text-only message to flat string", () => {
    const result = vercelToOpenAI([
      {
        role: "user",
        content: [{ type: "text", text: "hello" }],
      },
    ]);
    expect(result).toEqual([{ role: "user", content: "hello" }]);
  });

  it("converts user message with multiple text parts", () => {
    const result = vercelToOpenAI([
      {
        role: "user",
        content: [
          { type: "text", text: "hello " },
          { type: "text", text: "world" },
        ],
      },
    ]);
    expect(result).toEqual([{ role: "user", content: "hello world" }]);
  });

  it("converts user message with image to content parts", () => {
    const result = vercelToOpenAI([
      {
        role: "user",
        content: [
          { type: "text", text: "describe this" },
          {
            type: "image",
            image: new URL("https://example.com/img.png"),
          },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "describe this" },
          {
            type: "image_url",
            image_url: { url: "https://example.com/img.png" },
          },
        ],
      },
    ]);
  });

  it("converts assistant text-only message", () => {
    const result = vercelToOpenAI([
      {
        role: "assistant",
        content: [{ type: "text", text: "Here is the answer" }],
      },
    ]);
    expect(result).toEqual([
      { role: "assistant", content: "Here is the answer" },
    ]);
  });

  it("converts assistant message with tool calls", () => {
    const result = vercelToOpenAI([
      {
        role: "assistant",
        content: [
          { type: "text", text: "Let me search" },
          {
            type: "tool-call",
            toolCallId: "tc_1",
            toolName: "search",
            args: { query: "test" },
          },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "assistant",
        content: "Let me search",
        tool_calls: [
          {
            id: "tc_1",
            type: "function",
            function: {
              name: "search",
              arguments: '{"query":"test"}',
            },
          },
        ],
      },
    ]);
  });

  it("converts assistant with only tool calls (no text)", () => {
    const result = vercelToOpenAI([
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: "tc_1",
            toolName: "search",
            args: {},
          },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            id: "tc_1",
            type: "function",
            function: { name: "search", arguments: "{}" },
          },
        ],
      },
    ]);
  });

  it("converts tool result message", () => {
    const result = vercelToOpenAI([
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "tc_1",
            toolName: "search",
            result: { data: [1, 2, 3] },
          },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "tool",
        content: '{"data":[1,2,3]}',
        tool_call_id: "tc_1",
      },
    ]);
  });

  it("converts tool result with string result", () => {
    const result = vercelToOpenAI([
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "tc_1",
            toolName: "echo",
            result: "hello world",
          },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "tool",
        content: "hello world",
        tool_call_id: "tc_1",
      },
    ]);
  });

  it("handles multiple tool results in one tool message", () => {
    const result = vercelToOpenAI([
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "tc_1",
            toolName: "a",
            result: "result_a",
          },
          {
            type: "tool-result",
            toolCallId: "tc_2",
            toolName: "b",
            result: "result_b",
          },
        ],
      },
    ]);
    expect(result).toHaveLength(2);
    expect(result[0]).toEqual({
      role: "tool",
      content: "result_a",
      tool_call_id: "tc_1",
    });
    expect(result[1]).toEqual({
      role: "tool",
      content: "result_b",
      tool_call_id: "tc_2",
    });
  });

  it("carries reasoning parts in assistant messages ahead of the text, verbatim", () => {
    const result = vercelToOpenAI([
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "thinking...", providerOptions: { anthropic: { signature: "SIG" } } },
          { type: "text", text: "answer" },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "thinking...", providerOptions: { anthropic: { signature: "SIG" } } },
          { type: "text", text: "answer" },
        ],
      },
    ]);
  });

  it("handles full multi-turn conversation", () => {
    const result = vercelToOpenAI([
      { role: "system", content: "Be helpful" },
      { role: "user", content: [{ type: "text", text: "Hi" }] },
      {
        role: "assistant",
        content: [
          { type: "text", text: "Searching..." },
          {
            type: "tool-call",
            toolCallId: "tc_1",
            toolName: "web_search",
            args: { q: "test" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "tc_1",
            toolName: "web_search",
            result: { results: ["a", "b"] },
          },
        ],
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "Found results" }],
      },
    ]);

    expect(result).toHaveLength(5);
    expect(result[0].role).toBe("system");
    expect(result[1].role).toBe("user");
    expect(result[2].role).toBe("assistant");
    expect(result[2].tool_calls).toHaveLength(1);
    expect(result[3].role).toBe("tool");
    expect(result[4].role).toBe("assistant");
  });
});

describe("anthropicToOpenAI", () => {
  it("converts image-only user message to a content-parts array (not dropped)", () => {
    const result = anthropicToOpenAI([
      {
        role: "user",
        content: [
          {
            type: "image",
            source: { type: "base64", media_type: "image/png", data: "AAAA" },
          },
        ],
      },
    ]);
    expect(result).toHaveLength(1);
    expect(result[0]).toEqual({
      role: "user",
      content: [
        {
          type: "image_url",
          image_url: { url: "data:image/png;base64,AAAA" },
        },
      ],
    });
  });

  it("converts a url-sourced image as a passthrough url", () => {
    const result = anthropicToOpenAI([
      {
        role: "user",
        content: [
          { type: "image", source: { type: "url", url: "https://example.com/cat.png" } },
        ],
      },
    ]);
    expect(result[0].content).toEqual([
      { type: "image_url", image_url: { url: "https://example.com/cat.png" } },
    ]);
  });

  it("preserves order of text + image blocks", () => {
    const result = anthropicToOpenAI([
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          {
            type: "image",
            source: { type: "base64", media_type: "image/jpeg", data: "BBBB" },
          },
        ],
      },
    ]);
    expect(result[0].content).toEqual([
      { type: "text", text: "what is this?" },
      { type: "image_url", image_url: { url: "data:image/jpeg;base64,BBBB" } },
    ]);
  });

  it("leaves text-only user messages as a flat string (backward compat)", () => {
    const result = anthropicToOpenAI([
      { role: "user", content: [{ type: "text", text: "hello" }] },
    ]);
    expect(result).toEqual([{ role: "user", content: "hello" }]);
  });

  it("emits a separate tool message alongside an image in the same user turn", () => {
    const result = anthropicToOpenAI([
      {
        role: "user",
        content: [
          {
            type: "image",
            source: { type: "base64", media_type: "image/png", data: "CCCC" },
          },
          { type: "tool_result", tool_use_id: "tu_1", content: "ok" },
        ],
      },
    ]);
    expect(result).toHaveLength(2);
    expect(result[0]).toEqual({
      role: "user",
      content: [
        { type: "image_url", image_url: { url: "data:image/png;base64,CCCC" } },
      ],
    });
    expect(result[1]).toEqual({
      role: "tool",
      content: "ok",
      tool_call_id: "tu_1",
    });
  });

  it("drops an unconvertible lone image block (no usable url) rather than pushing a broken part", () => {
    const result = anthropicToOpenAI([
      { role: "user", content: [{ type: "image", source: { type: "unknown" } }] },
    ]);
    expect(result).toEqual([]);
  });

  it("flattens array-content tool_result blocks to newline-joined text", () => {
    const result = anthropicToOpenAI([
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: "tu_1",
            content: [
              { type: "text", text: "row 1" },
              { type: "text", text: "row 2" },
            ],
          },
        ],
      },
    ]);
    expect(result).toEqual([
      { role: "tool", content: "row 1\nrow 2", tool_call_id: "tu_1" },
    ]);
  });
});

describe("openAIToAnthropic", () => {
  it("converts a base64 image_url part back to an Anthropic base64 image block", () => {
    const result = openAIToAnthropic([
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: "data:image/png;base64,ABC" } },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [
          { type: "image", source: { type: "base64", media_type: "image/png", data: "ABC" } },
        ],
      },
    ]);
  });

  it("converts an http(s) image_url part back to an Anthropic url image block", () => {
    const result = openAIToAnthropic([
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: "https://example.com/cat.png" } },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [
          { type: "image", source: { type: "url", url: "https://example.com/cat.png" } },
        ],
      },
    ]);
  });

  it("preserves order of text + image_url parts", () => {
    const result = openAIToAnthropic([
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          { type: "image_url", image_url: { url: "data:image/jpeg;base64,BBBB" } },
        ],
      },
    ]);
    expect(result[0].content).toEqual([
      { type: "text", text: "what is this?" },
      { type: "image", source: { type: "base64", media_type: "image/jpeg", data: "BBBB" } },
    ]);
  });
});

describe("round-trip: anthropicToOpenAI then openAIToAnthropic", () => {
  it("preserves an image-only turn", () => {
    const original = [
      {
        role: "user",
        content: [
          { type: "image", source: { type: "base64", media_type: "image/png", data: "AAAA" } },
        ],
      },
    ];
    const result = openAIToAnthropic(anthropicToOpenAI(original));
    expect(result).toEqual(original);
  });

  it("preserves a mixed text + image turn, in order", () => {
    const original = [
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          { type: "image", source: { type: "base64", media_type: "image/jpeg", data: "BBBB" } },
        ],
      },
    ];
    const result = openAIToAnthropic(anthropicToOpenAI(original));
    expect(result).toEqual(original);
  });
});

describe("openAIToVercel", () => {
  it("converts system message (passthrough)", () => {
    const result = openAIToVercel([
      { role: "system", content: "You are helpful" },
    ]);
    expect(result).toEqual([{ role: "system", content: "You are helpful" }]);
  });

  it("converts user string to text part array", () => {
    const result = openAIToVercel([{ role: "user", content: "hello" }]);
    expect(result).toEqual([
      { role: "user", content: [{ type: "text", text: "hello" }] },
    ]);
  });

  it("converts user content parts", () => {
    const msgs: OpenAIMessage[] = [
      {
        role: "user",
        content: [
          { type: "text", text: "look" },
          {
            type: "image_url",
            image_url: { url: "https://example.com/img.png" },
          },
        ],
      },
    ];
    const result = openAIToVercel(msgs);
    expect(result[0].content[0]).toEqual({ type: "text", text: "look" });
    expect(result[0].content[1].type).toBe("image");
    expect(result[0].content[1].image.toString()).toBe(
      "https://example.com/img.png",
    );
  });

  it("converts assistant with text and tool calls", () => {
    const msgs: OpenAIMessage[] = [
      {
        role: "assistant",
        content: "searching",
        tool_calls: [
          {
            id: "tc_1",
            type: "function",
            function: { name: "search", arguments: '{"q":"test"}' },
          },
        ],
      },
    ];
    const result = openAIToVercel(msgs);
    expect(result[0].role).toBe("assistant");
    const content = result[0].content;
    expect(content).toContainEqual({ type: "text", text: "searching" });
    expect(content).toContainEqual({
      type: "tool-call",
      toolCallId: "tc_1",
      toolName: "search",
      input: { q: "test" },
    });
  });

  it("converts assistant with null content (tool calls only)", () => {
    const msgs: OpenAIMessage[] = [
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            id: "tc_1",
            type: "function",
            function: { name: "fn", arguments: "{}" },
          },
        ],
      },
    ];
    const result = openAIToVercel(msgs);
    expect(result[0].content).toEqual([
      { type: "tool-call", toolCallId: "tc_1", toolName: "fn", input: {} },
    ]);
  });

  it("converts tool message to tool-result", () => {
    const msgs: OpenAIMessage[] = [
      { role: "tool", content: '{"data":true}', tool_call_id: "tc_1" },
    ];
    const result = openAIToVercel(msgs);
    expect(result).toEqual([
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "tc_1",
            toolName: "unknown",
            output: { type: "json", value: { data: true } },
          },
        ],
      },
    ]);
  });

  it("handles non-JSON tool content gracefully", () => {
    const msgs: OpenAIMessage[] = [
      {
        role: "tool",
        content: "plain text result",
        tool_call_id: "tc_1",
      },
    ];
    const result = openAIToVercel(msgs);
    expect(result[0].content[0].output).toEqual({ type: "text", value: "plain text result" });
  });
});

describe("round-trip conversion", () => {
  it("preserves system message through round-trip", () => {
    const original = [{ role: "system", content: "Be helpful" }];
    const roundTripped = openAIToVercel(vercelToOpenAI(original));
    expect(roundTripped).toEqual(original);
  });

  it("preserves user text through round-trip", () => {
    const vercel = [
      { role: "user", content: [{ type: "text", text: "hello" }] },
    ];
    const openai = vercelToOpenAI(vercel);
    expect(openai).toEqual([{ role: "user", content: "hello" }]);
    const back = openAIToVercel(openai);
    expect(back).toEqual(vercel);
  });

  it("preserves tool call flow through round-trip", () => {
    const vercel = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "Let me search" },
          {
            type: "tool-call",
            toolCallId: "tc_1",
            toolName: "search",
            args: { q: "test" },
          },
        ],
      },
    ];
    const openai = vercelToOpenAI(vercel);
    const back = openAIToVercel(openai);

    expect(back[0].role).toBe("assistant");
    expect(back[0].content).toContainEqual({
      type: "text",
      text: "Let me search",
    });
    expect(back[0].content).toContainEqual({
      type: "tool-call",
      toolCallId: "tc_1",
      toolName: "search",
      input: { q: "test" },
    });
  });
});

describe("geminiToOpenAI", () => {
  it("converts an inlineData part to an image_url data URI and keeps the text", () => {
    const result = geminiToOpenAI([
      {
        role: "user",
        parts: [
          { text: "what is this?" },
          { inlineData: { mimeType: "image/png", data: "AAAA" } },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
        ],
      },
    ]);
  });

  it("keeps an image-only user turn instead of dropping it", () => {
    const result = geminiToOpenAI([
      { role: "user", parts: [{ inlineData: { mimeType: "image/jpeg", data: "BBBB" } }] },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [{ type: "image_url", image_url: { url: "data:image/jpeg;base64,BBBB" } }],
      },
    ]);
  });

  it("converts a fileData part to an image_url carrying its fileUri", () => {
    const result = geminiToOpenAI([
      {
        role: "user",
        parts: [
          { text: "summarise" },
          { fileData: { mimeType: "application/pdf", fileUri: "https://generativelanguage.googleapis.com/v1beta/files/abc" } },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "summarise" },
          {
            type: "image_url",
            image_url: { url: "https://generativelanguage.googleapis.com/v1beta/files/abc", mime_type: "application/pdf" },
          },
        ],
      },
    ]);
  });

  it("leaves text-only user turns as a newline-joined string (backward compat)", () => {
    const result = geminiToOpenAI([
      { role: "user", parts: [{ text: "a" }, { text: "b" }] },
    ]);
    expect(result).toEqual([{ role: "user", content: "a\nb" }]);
  });
});

describe("openAIToGemini", () => {
  it("restores an image_url data URI as an inlineData part", () => {
    const msgs: OpenAIMessage[] = [
      {
        role: "user",
        content: [
          { type: "text", text: "hi" },
          { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
        ],
      },
    ];
    expect(openAIToGemini(msgs)).toEqual([
      { role: "user", parts: [{ text: "hi" }, { inlineData: { mimeType: "image/png", data: "AAAA" } }] },
    ]);
  });

  it("restores a non-data image_url with a carried MIME type as a complete fileData part", () => {
    const msgs = [
      {
        role: "user",
        content: [
          {
            type: "image_url",
            image_url: { url: "https://generativelanguage.googleapis.com/v1beta/files/abc", mime_type: "application/pdf" },
          },
        ],
      },
    ] as OpenAIMessage[];
    expect(openAIToGemini(msgs)).toEqual([
      {
        role: "user",
        parts: [{ fileData: { mimeType: "application/pdf", fileUri: "https://generativelanguage.googleapis.com/v1beta/files/abc" } }],
      },
    ]);
  });

  it("infers the MIME type from a common file extension when the image_url carries none", () => {
    const msgs: OpenAIMessage[] = [
      { role: "user", content: [{ type: "image_url", image_url: { url: "https://example.com/cat.png?size=large" } }] },
    ];
    expect(openAIToGemini(msgs)).toEqual([
      { role: "user", parts: [{ fileData: { mimeType: "image/png", fileUri: "https://example.com/cat.png?size=large" } }] },
    ]);
  });

  it("keeps only fileUri when no MIME type is known (documented fallback)", () => {
    const msgs: OpenAIMessage[] = [
      { role: "user", content: [{ type: "image_url", image_url: { url: "https://example.com/blob" } }] },
    ];
    expect(openAIToGemini(msgs)).toEqual([
      { role: "user", parts: [{ fileData: { fileUri: "https://example.com/blob" } }] },
    ]);
  });

  it("keeps text-only array content as a single text part (backward compat)", () => {
    const msgs: OpenAIMessage[] = [
      { role: "user", content: [{ type: "text", text: "a" }, { type: "text", text: "b" }] },
    ];
    expect(openAIToGemini(msgs)).toEqual([{ role: "user", parts: [{ text: "a\nb" }] }]);
  });
});

describe("round-trip: geminiToOpenAI then openAIToGemini", () => {
  it("reproduces a text+inlineData turn exactly", () => {
    const original = [
      {
        role: "user",
        parts: [{ text: "what is this?" }, { inlineData: { mimeType: "image/png", data: "AAAA" } }],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(original))).toEqual(original);
  });

  it("reproduces a text+fileData (application/pdf) turn exactly", () => {
    const original = [
      {
        role: "user",
        parts: [
          { text: "summarise" },
          { fileData: { mimeType: "application/pdf", fileUri: "https://generativelanguage.googleapis.com/v1beta/files/abc" } },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(original))).toEqual(original);
  });
});

// Issue #4770: the compress round trip is Gemini -> OpenAI -> proxy -> OpenAI -> Gemini, so
// every Gemini-only part field has to ride on the OpenAI shape and come back.
describe("Gemini part fields survive the compress round trip (issue #4770)", () => {
  // A thinking-enabled function-call turn exactly as Gemini 3 returns it: the thought part
  // and the functionCall part both carry a thoughtSignature, and the call carries an id.
  const contents = [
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
      parts: [
        {
          functionResponse: { id: "call_abc123", name: "get_weather", response: { tempC: 21 } },
        },
      ],
    },
  ];

  it("restores thought, thoughtSignature and functionCall.id on the model turn", () => {
    const back = openAIToGemini(geminiToOpenAI(contents));
    const model = back[1];
    expect(model.role).toBe("model");
    expect(model.parts[0]).toEqual({
      text: "Let me look that up.",
      thought: true,
      thoughtSignature: "sig-thought-1",
    });
    expect(model.parts[1]).toEqual({
      functionCall: { id: "call_abc123", name: "get_weather", args: { city: "Paris" } },
      thoughtSignature: "sig-call-1",
    });
  });

  it("restores the functionResponse id and name on the tool turn", () => {
    const back = openAIToGemini(geminiToOpenAI(contents));
    expect(back[2]).toEqual({
      role: "user",
      parts: [
        { functionResponse: { id: "call_abc123", name: "get_weather", response: { tempC: 21 } } },
      ],
    });
  });

  it("keeps the real call id so a tool result addresses the call Gemini issued", () => {
    const openai = geminiToOpenAI(contents);
    const call = openai[1].tool_calls?.[0];
    expect(call?.id).toBe("call_abc123");
    expect(openai[2].role === "tool" && openai[2].tool_call_id).toBe("call_abc123");
  });

  it("still reproduces the whole conversation exactly through detection and conversion", () => {
    expect(detectFormat(contents)).toBe("gemini");
    expect(fromOpenAI(toOpenAI(contents), "gemini")).toEqual(contents);
  });

  it("leaves a plain turn with no extras byte-identical (no private key leaks)", () => {
    const plain = [{ role: "model", parts: [{ text: "just text" }, { text: "and more" }] }];
    const openai = geminiToOpenAI(plain);
    expect(openai).toEqual([{ role: "assistant", content: "just text\nand more" }]);
    expect(openAIToGemini(openai)).toEqual([{ role: "model", parts: [{ text: "just text\nand more" }] }]);
  });

  it("keeps a signature-bearing user text part as its own part", () => {
    const signed = [
      { role: "user", parts: [{ text: "first", thoughtSignature: "sig-u1" }, { text: "second" }] },
    ];
    expect(openAIToGemini(geminiToOpenAI(signed))).toEqual([
      { role: "user", parts: [{ text: "first", thoughtSignature: "sig-u1" }, { text: "second" }] },
    ]);
  });

  it("pairs a functionResponse that omits its id with the call it answers", () => {
    const contents = [
      {
        role: "model",
        parts: [{ functionCall: { id: "call_abc123", name: "get_weather", args: { city: "Paris" } } }],
      },
      {
        // Gemini omits the id here; the response still answers "call_abc123".
        role: "user",
        parts: [{ functionResponse: { name: "get_weather", response: { tempC: 21 } } }],
      },
    ];
    const openai = geminiToOpenAI(contents);
    expect(openai[0].tool_calls?.[0].id).toBe("call_abc123");
    expect(openai[1].role === "tool" && openai[1].tool_call_id).toBe("call_abc123");

    // Two calls of the same name are answered in order.
    const twice = geminiToOpenAI([
      {
        role: "model",
        parts: [
          { functionCall: { id: "call_1", name: "read", args: { p: "a" } } },
          { functionCall: { id: "call_2", name: "read", args: { p: "b" } } },
        ],
      },
      {
        role: "user",
        parts: [
          { functionResponse: { name: "read", response: { a: 1 } } },
          { functionResponse: { name: "read", response: { b: 2 } } },
        ],
      },
    ]);
    expect(twice.filter((m) => m.role === "tool").map((m) => (m as any).tool_call_id)).toEqual([
      "call_1",
      "call_2",
    ]);

    // An explicitly answered call is not reused by a later id-less response.
    const outOfOrder = geminiToOpenAI([
      {
        role: "model",
        parts: [
          { functionCall: { id: "call_1", name: "read", args: { p: "a" } } },
          { functionCall: { id: "call_2", name: "read", args: { p: "b" } } },
        ],
      },
      {
        role: "user",
        parts: [
          { functionResponse: { id: "call_2", name: "read", response: { b: 2 } } },
          { functionResponse: { name: "read", response: { a: 1 } } },
        ],
      },
    ]);
    expect(outOfOrder.filter((m) => m.role === "tool").map((m) => (m as any).tool_call_id)).toEqual([
      "call_2",
      "call_1",
    ]);
  });

  it("restores a thoughtSignature carried on a functionResponse part", () => {
    const contents = [
      {
        role: "user",
        parts: [
          {
            functionResponse: { id: "call_abc123", name: "get_weather", response: { tempC: 21 } },
            thoughtSignature: "sig-response-1",
          },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });
});
describe("openAIToVercel tool names", () => {
  it("carries the tool name from the matching tool-call onto the tool-result part", () => {
    const msgs: OpenAIMessage[] = [
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "tc_1", type: "function", function: { name: "getWeather", arguments: '{"city":"Paris"}' } },
        ],
      },
      { role: "tool", content: '{"tempC":21}', tool_call_id: "tc_1" },
    ];
    const result = openAIToVercel(msgs);
    expect(result[1].content[0]).toEqual({
      type: "tool-result",
      toolCallId: "tc_1",
      toolName: "getWeather",
      output: { type: "json", value: { tempC: 21 } },
    });
  });

  it("preserves tool names through a Vercel -> OpenAI -> Vercel round trip", () => {
    const original = [
      { role: "user", content: [{ type: "text", text: "weather in Paris?" }] },
      {
        role: "assistant",
        content: [{ type: "tool-call", toolCallId: "call_1", toolName: "getWeather", input: { city: "Paris" } }],
      },
      {
        role: "tool",
        content: [
          { type: "tool-result", toolCallId: "call_1", toolName: "getWeather", output: { type: "json", value: { tempC: 21 } } },
        ],
      },
    ];
    const back = openAIToVercel(vercelToOpenAI(original));
    expect(back[2].content[0].toolName).toBe("getWeather");
  });
});

describe("vercelToOpenAI media parts", () => {
  it("converts a provider-prompt file part (image bytes) to an image_url data URI", () => {
    const result = vercelToOpenAI([
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          { type: "file", mediaType: "image/png", data: new Uint8Array([137, 80, 78, 71]) },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==", part: "file" } },
        ],
      },
    ]);
  });

  it("keeps a file-only turn (pdf) and carries its filename", () => {
    const result = vercelToOpenAI([
      { role: "user", content: [{ type: "file", mediaType: "application/pdf", data: "JVBERi0=", filename: "a.pdf" }] },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: "data:application/pdf;base64,JVBERi0=", part: "file", filename: "a.pdf" } },
        ],
      },
    ]);
  });

  it("encodes a Uint8Array image as a data URI instead of String(bytes)", () => {
    const result = vercelToOpenAI([
      { role: "user", content: [{ type: "image", image: new Uint8Array([137, 80, 78, 71]), mediaType: "image/png" }] },
    ]);
    expect(result).toEqual([
      { role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==" } }] },
    ]);
  });

  it("treats a bare base64 string image as data, not a URL", () => {
    const result = vercelToOpenAI([
      { role: "user", content: [{ type: "image", image: "iVBORw==", mediaType: "image/png" }] },
    ]);
    expect(result).toEqual([
      { role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==" } }] },
    ]);
  });

  it("carries the MIME type of a URL-backed file part", () => {
    const result = vercelToOpenAI([
      { role: "user", content: [{ type: "file", mediaType: "application/pdf", data: new URL("https://example.com/a.pdf") }] },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: "https://example.com/a.pdf", part: "file", mime_type: "application/pdf" } },
        ],
      },
    ]);
  });
});

describe("openAIToVercel media parts", () => {
  it("restores a data URI marked part=file as a file part with base64 data", () => {
    const msgs = [
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: "data:application/pdf;base64,JVBERi0=", part: "file", filename: "a.pdf" } },
        ],
      },
    ] as OpenAIMessage[];
    expect(openAIToVercel(msgs)).toEqual([
      { role: "user", content: [{ type: "file", mediaType: "application/pdf", data: "JVBERi0=", filename: "a.pdf" }] },
    ]);
  });

  it("restores an image data URI as an image part with base64 data and mediaType", () => {
    const msgs: OpenAIMessage[] = [
      { role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==" } }] },
    ];
    expect(openAIToVercel(msgs)).toEqual([
      { role: "user", content: [{ type: "image", image: "iVBORw==", mediaType: "image/png" }] },
    ]);
  });

  it("restores a URL-backed file part from the carried MIME type", () => {
    const msgs = [
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: "https://example.com/a.pdf", part: "file", mime_type: "application/pdf" } },
        ],
      },
    ] as OpenAIMessage[];
    const part = openAIToVercel(msgs)[0].content[0];
    expect(part.type).toBe("file");
    expect(part.mediaType).toBe("application/pdf");
    expect(part.data).toBeInstanceOf(URL);
    expect(part.data.toString()).toBe("https://example.com/a.pdf");
  });

  it("never throws on an unparseable url and keeps it as a string", () => {
    const msgs: OpenAIMessage[] = [
      { role: "user", content: [{ type: "image_url", image_url: { url: "137,80,78,71" } }] },
    ];
    expect(() => openAIToVercel(msgs)).not.toThrow();
    expect(openAIToVercel(msgs)[0].content[0]).toEqual({ type: "image", image: "137,80,78,71" });
  });
});

describe("round-trip: vercelToOpenAI then openAIToVercel (media)", () => {
  it("round-trips a provider-prompt text+file turn into a valid file part", () => {
    const original = [
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          { type: "file", mediaType: "image/png", data: new Uint8Array([137, 80, 78, 71]) },
        ],
      },
    ];
    expect(openAIToVercel(vercelToOpenAI(original))).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          { type: "file", mediaType: "image/png", data: "iVBORw==" },
        ],
      },
    ]);
  });

  it("round-trips a byte image without throwing", () => {
    const original = [
      { role: "user", content: [{ type: "image", image: new Uint8Array([137, 80, 78, 71]), mediaType: "image/png" }] },
    ];
    expect(openAIToVercel(vercelToOpenAI(original))).toEqual([
      { role: "user", content: [{ type: "image", image: "iVBORw==", mediaType: "image/png" }] },
    ]);
  });
});

describe("vercelToOpenAI / openAIToVercel assistant file parts", () => {
  it("keeps an assistant file part (generated image) alongside its text", () => {
    const result = vercelToOpenAI([
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "file", mediaType: "image/png", data: new Uint8Array([137, 80, 78, 71]), filename: "cat.png" },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==", part: "file", filename: "cat.png" } },
        ],
      },
    ]);
  });

  it("restores an assistant content array as text and file parts with the assistant role", () => {
    const msgs = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==", part: "file", filename: "cat.png" } },
        ],
      },
    ] as OpenAIMessage[];
    expect(openAIToVercel(msgs)).toEqual([
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "file", mediaType: "image/png", data: "iVBORw==", filename: "cat.png" },
        ],
      },
    ]);
  });

  it("round-trips an assistant text+file turn", () => {
    const original = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "file", mediaType: "image/png", data: new Uint8Array([137, 80, 78, 71]) },
        ],
      },
    ];
    expect(openAIToVercel(vercelToOpenAI(original))).toEqual([
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "file", mediaType: "image/png", data: "iVBORw==" },
        ],
      },
    ]);
  });

  it("leaves text-only assistant turns as a string (backward compat)", () => {
    expect(
      vercelToOpenAI([{ role: "assistant", content: [{ type: "text", text: "a" }, { type: "text", text: "b" }] }]),
    ).toEqual([{ role: "assistant", content: "ab" }]);
  });
});

describe("assistant media across formats", () => {
  it("openAIToAnthropic keeps an assistant image as an image block after the text", () => {
    const msgs = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==" } },
        ],
      },
    ] as OpenAIMessage[];
    expect(openAIToAnthropic(msgs)).toEqual([
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image", source: { type: "base64", media_type: "image/png", data: "iVBORw==" } },
        ],
      },
    ]);
  });

  it("openAIToAnthropic maps an assistant PDF to a document block (base64 and url sources)", () => {
    const msgs = [
      {
        role: "assistant",
        content: [
          { type: "image_url", image_url: { url: "data:application/pdf;base64,JVBERi0=", part: "file" } },
          { type: "image_url", image_url: { url: "https://example.com/a.pdf", part: "file", mime_type: "application/pdf" } },
        ],
      },
    ] as OpenAIMessage[];
    expect(openAIToAnthropic(msgs)).toEqual([
      {
        role: "assistant",
        content: [
          { type: "document", source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" } },
          { type: "document", source: { type: "url", url: "https://example.com/a.pdf" } },
        ],
      },
    ]);
  });

  it("openAIToAnthropic leaves a text-only assistant array as a string (backward compat)", () => {
    const msgs = [{ role: "assistant", content: [{ type: "text", text: "a" }] }] as OpenAIMessage[];
    expect(openAIToAnthropic(msgs)).toEqual([{ role: "assistant", content: "a" }]);
  });

  it("openAIToGemini keeps an assistant image as an inlineData part after the text", () => {
    const msgs = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==" } },
        ],
      },
    ] as OpenAIMessage[];
    expect(openAIToGemini(msgs)).toEqual([
      { role: "model", parts: [{ text: "generated image" }, { inlineData: { mimeType: "image/png", data: "iVBORw==" } }] },
    ]);
  });

  it("openAIToGemini maps a URL-backed assistant file to fileData with its MIME type", () => {
    const msgs = [
      {
        role: "assistant",
        content: [{ type: "image_url", image_url: { url: "https://example.com/a.pdf", part: "file", mime_type: "application/pdf" } }],
      },
    ] as OpenAIMessage[];
    expect(openAIToGemini(msgs)).toEqual([
      { role: "model", parts: [{ fileData: { mimeType: "application/pdf", fileUri: "https://example.com/a.pdf" } }] },
    ]);
  });

  it("anthropicToOpenAI keeps assistant image and document blocks as ordered parts", () => {
    const result = anthropicToOpenAI([
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image", source: { type: "base64", media_type: "image/png", data: "iVBORw==" } },
          { type: "document", source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" } },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==" } },
          { type: "image_url", image_url: { url: "data:application/pdf;base64,JVBERi0=" } },
        ],
      },
    ]);
  });

  it("geminiToOpenAI keeps model-turn inlineData as an ordered image_url part", () => {
    const result = geminiToOpenAI([
      { role: "model", parts: [{ text: "generated image" }, { inlineData: { mimeType: "image/png", data: "iVBORw==" } }] },
    ]);
    expect(result).toEqual([
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==" } },
        ],
      },
    ]);
  });

  it("round-trips an Anthropic assistant text+image turn exactly", () => {
    const original = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image", source: { type: "base64", media_type: "image/png", data: "iVBORw==" } },
        ],
      },
    ];
    expect(openAIToAnthropic(anthropicToOpenAI(original))).toEqual(original);
  });

  it("round-trips a Gemini model text+inlineData turn exactly", () => {
    const original = [
      { role: "model", parts: [{ text: "generated image" }, { inlineData: { mimeType: "image/png", data: "iVBORw==" } }] },
    ];
    expect(openAIToGemini(geminiToOpenAI(original))).toEqual(original);
  });

  it("carries a Vercel assistant file into Gemini and Anthropic media parts", () => {
    const openai = vercelToOpenAI([
      { role: "assistant", content: [{ type: "text", text: "generated image" }, { type: "file", mediaType: "image/png", data: "iVBORw==" }] },
    ]);
    expect(fromOpenAI(openai, "gemini")).toEqual([
      { role: "model", parts: [{ text: "generated image" }, { inlineData: { mimeType: "image/png", data: "iVBORw==" } }] },
    ]);
    expect(fromOpenAI(openai, "anthropic")).toEqual([
      {
        role: "assistant",
        content: [
          { type: "text", text: "generated image" },
          { type: "image", source: { type: "base64", media_type: "image/png", data: "iVBORw==" } },
        ],
      },
    ]);
  });
});

describe("Vercel V4 tagged file data", () => {
  it("carries a data-tagged file part and restores the tagged shape", () => {
    const original = [
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          { type: "file", mediaType: "image/png", data: { type: "data", data: new Uint8Array([137, 80, 78, 71]) } },
        ],
      },
    ];
    const openai = vercelToOpenAI(original);
    expect(openai[0].content[1]).toEqual({
      type: "image_url",
      image_url: { url: "data:image/png;base64,iVBORw==", part: "file", data_tag: "data" },
    });
    expect(openAIToVercel(openai)).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "what is this?" },
          { type: "file", mediaType: "image/png", data: { type: "data", data: "iVBORw==" } },
        ],
      },
    ]);
  });

  it("carries a url-tagged file part and restores a URL object inside the tag", () => {
    const original = [
      { role: "user", content: [{ type: "file", mediaType: "application/pdf", data: { type: "url", url: new URL("https://example.com/a.pdf") } }] },
    ];
    const openai = vercelToOpenAI(original);
    expect(openai[0].content[0]).toEqual({
      type: "image_url",
      image_url: { url: "https://example.com/a.pdf", part: "file", mime_type: "application/pdf", data_tag: "url" },
    });
    const part = openAIToVercel(openai)[0].content[0];
    expect(part.type).toBe("file");
    expect(part.mediaType).toBe("application/pdf");
    expect(part.data.type).toBe("url");
    expect(part.data.url).toBeInstanceOf(URL);
    expect(part.data.url.toString()).toBe("https://example.com/a.pdf");
  });

  it("round-trips a text-tagged file part", () => {
    const original = [
      { role: "user", content: [{ type: "file", mediaType: "text/plain", data: { type: "text", text: "hello, file" }, filename: "a.txt" }] },
    ];
    expect(openAIToVercel(vercelToOpenAI(original))).toEqual(original);
  });

  it("preserves a provider reference (tagged and bare) instead of dropping it", () => {
    const tagged = [
      { role: "user", content: [{ type: "file", mediaType: "application/pdf", data: { type: "reference", reference: { openai: "file-abc" } } }] },
    ];
    expect(openAIToVercel(vercelToOpenAI(tagged))).toEqual(tagged);
    const bare = [{ role: "user", content: [{ type: "file", mediaType: "application/pdf", data: { openai: "file-abc" } }] }];
    expect(openAIToVercel(vercelToOpenAI(bare))).toEqual(bare);
  });
});

describe("assistant text separators across formats", () => {
  it("openAIToAnthropic joins adjacent assistant text parts with a newline into one block", () => {
    const msgs = [
      { role: "assistant", content: [{ type: "text", text: "first" }, { type: "text", text: "second" }] },
    ] as OpenAIMessage[];
    expect(openAIToAnthropic(msgs)).toEqual([{ role: "assistant", content: "first\nsecond" }]);
  });

  it("openAIToAnthropic keeps text parts separate when the array carries media", () => {
    const msgs = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "a" },
          { type: "text", text: "b" },
          { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw==" } },
          { type: "text", text: "c" },
        ],
      },
    ] as OpenAIMessage[];
    expect(openAIToAnthropic(msgs)).toEqual([
      {
        role: "assistant",
        content: [
          { type: "text", text: "a" },
          { type: "text", text: "b" },
          { type: "image", source: { type: "base64", media_type: "image/png", data: "iVBORw==" } },
          { type: "text", text: "c" },
        ],
      },
    ]);
  });

  it("round-trips Gemini and Anthropic assistant turns with two adjacent text parts before media exactly", () => {
    const gemini = [
      { role: "model", parts: [{ text: "Hello " }, { text: "world" }, { inlineData: { mimeType: "image/png", data: "iVBORw==" } }] },
    ];
    expect(openAIToGemini(geminiToOpenAI(gemini))).toEqual(gemini);
    const anthropic = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "Hello " },
          { type: "text", text: "world" },
          { type: "image", source: { type: "base64", media_type: "image/png", data: "iVBORw==" } },
        ],
      },
    ];
    expect(openAIToAnthropic(anthropicToOpenAI(anthropic))).toEqual(anthropic);
  });

  it("openAIToGemini joins adjacent assistant text parts with a newline into one part", () => {
    const msgs = [
      { role: "assistant", content: [{ type: "text", text: "first" }, { type: "text", text: "second" }] },
    ] as OpenAIMessage[];
    expect(openAIToGemini(msgs)).toEqual([{ role: "model", parts: [{ text: "first\nsecond" }] }]);
  });
});

describe("Anthropic user document blocks", () => {
  it("keeps a user document (PDF) beside its text as an image_url data URI", () => {
    const result = anthropicToOpenAI([
      {
        role: "user",
        content: [
          { type: "text", text: "Summarize" },
          { type: "document", source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" } },
        ],
      },
    ]);
    expect(result).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "Summarize" },
          { type: "image_url", image_url: { url: "data:application/pdf;base64,JVBERi0=" } },
        ],
      },
    ]);
  });

  it("keeps a document-only user turn instead of dropping it", () => {
    const result = anthropicToOpenAI([
      { role: "user", content: [{ type: "document", source: { type: "url", url: "https://example.com/a.pdf" } }] },
    ]);
    expect(result).toEqual([
      { role: "user", content: [{ type: "image_url", image_url: { url: "https://example.com/a.pdf", mime_type: "application/pdf" } }] },
    ]);
  });

  it("round-trips a user text+document turn exactly through detection and conversion", () => {
    const original = [
      {
        role: "user",
        content: [
          { type: "text", text: "Summarize" },
          { type: "document", source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" } },
        ],
      },
    ];
    expect(detectFormat(original)).toBe("anthropic");
    expect(fromOpenAI(toOpenAI(original), "anthropic")).toEqual(original);
  });
});

describe("Anthropic document sources (text, content, file) and document fields", () => {
  it("keeps a document-only user turn with a text source, title and citations through the public path", () => {
    const input = [
      {
        role: "user",
        content: [
          {
            type: "document",
            source: { type: "text", media_type: "text/plain", data: "Critical contract: do not delete account 123" },
            title: "Contract",
            citations: { enabled: true },
          },
        ],
      },
    ];
    expect(detectFormat(input)).toBe("anthropic");
    const wire = toOpenAI(input);
    expect(wire).toHaveLength(1);
    expect((wire[0].content as any)[0].type).toBe("image_url");
    expect(fromOpenAI(wire, "anthropic")).toEqual(input);
  });

  it("round-trips a mixed text + text-document turn with context exactly", () => {
    const input = [
      {
        role: "user",
        content: [
          { type: "text", text: "Summarize" },
          { type: "document", source: { type: "text", media_type: "text/plain", data: "clause 1\nclause 2" }, context: "Contract excerpt" },
        ],
      },
    ];
    expect(fromOpenAI(toOpenAI(input), "anthropic")).toEqual(input);
  });

  it("carries content-source and file-source documents verbatim", () => {
    const input = [
      {
        role: "user",
        content: [
          { type: "document", source: { type: "content", content: [{ type: "text", text: "clause 1" }] }, title: "Doc" },
          { type: "document", source: { type: "file", file_id: "file_abc" } },
        ],
      },
    ];
    expect(fromOpenAI(toOpenAI(input), "anthropic")).toEqual(input);
  });

  it("restores a PDF document's title, context and citations", () => {
    const input = [
      {
        role: "user",
        content: [
          {
            type: "document",
            source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" },
            title: "Report",
            context: "Q3",
            citations: { enabled: true },
          },
        ],
      },
    ];
    expect(fromOpenAI(toOpenAI(input), "anthropic")).toEqual(input);
  });

  it("round-trips an assistant document with a title", () => {
    const input = [
      {
        role: "assistant",
        content: [
          { type: "text", text: "see attached" },
          { type: "document", source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" }, title: "Report" },
        ],
      },
    ];
    expect(fromOpenAI(toOpenAI(input), "anthropic")).toEqual(input);
  });
});

describe("Vercel converters carry provider reasoning state through the OpenAI round trip", () => {
  // A LanguageModelV3 prompt as the AI SDK builds it on the second step of a
  // thinking-enabled tool loop: reasoning parts carry the Anthropic signature /
  // redacted data, text and tool-call parts carry Google thought signatures,
  // messages and parts carry Anthropic cache breakpoints.
  const prompt = [
    { role: "system", content: "Be brief.", providerOptions: { anthropic: { cacheControl: { type: "ephemeral" } } } },
    {
      role: "user",
      content: [{ type: "text", text: "Read the gateway log.", providerOptions: { anthropic: { cacheControl: { type: "ephemeral" } } } }],
      providerOptions: { openai: { tag: "u1" } },
    },
    {
      role: "assistant",
      content: [
        { type: "reasoning", text: "I should read the log first.", providerOptions: { anthropic: { signature: "SIG-abc123" } } },
        { type: "reasoning", text: "", providerOptions: { anthropic: { redactedData: "REDACTED-xyz" } } },
        { type: "text", text: "Reading the log now.", providerOptions: { google: { thoughtSignature: "TS-text" } } },
        {
          type: "tool-call",
          toolCallId: "call_01",
          toolName: "fetch_gateway_metrics",
          input: { path: "/var/log/gateway.json" },
          providerOptions: { google: { thoughtSignature: "TS-999" }, openai: { itemId: "fc_1" } },
        },
      ],
      providerOptions: { anthropic: { cacheControl: { type: "ephemeral" } } },
    },
    {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: "call_01",
          toolName: "fetch_gateway_metrics",
          output: { type: "text", value: "row 1\nrow 2" },
          providerOptions: { anthropic: { cacheControl: { type: "ephemeral" } } },
        },
      ],
      providerOptions: { openai: { tag: "t1" } },
    },
  ];

  it("round-trips the whole prompt exactly", () => {
    expect(openAIToVercel(vercelToOpenAI(prompt))).toEqual(prompt);
  });

  it("keeps reasoning parts verbatim and in order inside the OpenAI content array", () => {
    const [assistant] = vercelToOpenAI([prompt[2]]);
    expect(assistant.content).toEqual([
      { type: "reasoning", text: "I should read the log first.", providerOptions: { anthropic: { signature: "SIG-abc123" } } },
      { type: "reasoning", text: "", providerOptions: { anthropic: { redactedData: "REDACTED-xyz" } } },
      { type: "text", text: "Reading the log now.", providerOptions: { google: { thoughtSignature: "TS-text" } } },
    ]);
  });

  it("carries providerOptions and providerExecuted on tool calls", () => {
    const [assistant] = vercelToOpenAI([
      {
        role: "assistant",
        content: [
          { type: "tool-call", toolCallId: "ws_1", toolName: "web_search", input: { q: "x" }, providerExecuted: true, providerOptions: { openai: { itemId: "ws_1" } } },
        ],
      },
    ]);
    expect(assistant.tool_calls).toEqual([
      {
        id: "ws_1",
        type: "function",
        function: { name: "web_search", arguments: '{"q":"x"}' },
        providerExecuted: true,
        providerOptions: { openai: { itemId: "ws_1" } },
      },
    ]);
    const [back] = openAIToVercel([assistant]);
    expect(back.content).toEqual([
      { type: "tool-call", toolCallId: "ws_1", toolName: "web_search", input: { q: "x" }, providerExecuted: true, providerOptions: { openai: { itemId: "ws_1" } } },
    ]);
  });

  it("carries a provider-executed tool-result part in assistant content verbatim", () => {
    const part = {
      type: "tool-result",
      toolCallId: "ws_1",
      toolName: "web_search",
      output: { type: "json", value: { hits: 3 } },
      providerExecuted: true,
    };
    const message = { role: "assistant", content: [{ type: "text", text: "Searching." }, part] };
    const [converted] = vercelToOpenAI([message]);
    expect(converted.content).toEqual([{ type: "text", text: "Searching." }, part]);
    expect(openAIToVercel([converted])).toEqual([message]);
  });

  it("carries a tool-approval-response part verbatim", () => {
    const approval = { type: "tool-approval-response", approvalId: "ap_1", approved: true, providerExecuted: true };
    const converted = vercelToOpenAI([
      { role: "assistant", content: [{ type: "tool-call", toolCallId: "call_1", toolName: "deploy", input: {} }] },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "call_1", toolName: "deploy", output: { type: "text", value: "done" } }, approval] },
    ]);
    const back = openAIToVercel(converted);
    expect(back.flatMap((m: any) => m.content)).toContainEqual(approval);
    expect(back.flatMap((m: any) => m.content)).toContainEqual({ type: "tool-result", toolCallId: "call_1", toolName: "deploy", output: { type: "text", value: "done" } });
  });

  it("keeps a user text part with providerOptions as a part, and a plain one as a string", () => {
    const [withOptions] = vercelToOpenAI([prompt[1]]);
    expect(withOptions.content).toEqual([{ type: "text", text: "Read the gateway log.", providerOptions: { anthropic: { cacheControl: { type: "ephemeral" } } } }]);
    const [plain] = vercelToOpenAI([{ role: "user", content: [{ type: "text", text: "hi" }] }]);
    expect(plain.content).toBe("hi");
  });

  it("still collapses a text-only assistant turn without providerOptions to a string", () => {
    expect(vercelToOpenAI([{ role: "assistant", content: [{ type: "text", text: "a" }, { type: "text", text: "b" }] }])).toEqual([
      { role: "assistant", content: "ab" },
    ]);
  });
});

describe("Vercel media parts carry providerOptions through the image_url carrier", () => {
  it("round-trips providerOptions on a file part", () => {
    const message = {
      role: "user",
      content: [
        { type: "text", text: "see attached" },
        { type: "file", mediaType: "application/pdf", data: "JVBERi0=", providerOptions: { anthropic: { citations: { enabled: true } } } },
      ],
    };
    const [converted] = vercelToOpenAI([message]);
    expect((converted.content as any[])[1].image_url.providerOptions).toEqual({ anthropic: { citations: { enabled: true } } });
    expect(openAIToVercel([converted])).toEqual([message]);
  });
});

describe("Vercel converters keep tool calls in their original place among the content parts", () => {
  it("round-trips a tool call ahead of a reasoning part (tool-call, reasoning, tool-call)", () => {
    const message = {
      role: "assistant",
      content: [
        { type: "tool-call", toolCallId: "call_a", toolName: "lookup", input: { id: 1 } },
        { type: "reasoning", text: "Now the second one.", providerOptions: { openai: { itemId: "rs_1" } } },
        { type: "tool-call", toolCallId: "call_b", toolName: "lookup", input: { id: 2 } },
      ],
    };
    expect(openAIToVercel(vercelToOpenAI([message]))).toEqual([message]);
  });

  it("round-trips a provider-executed search turn (reasoning, tool-call, tool-result, reasoning, text) exactly", () => {
    const message = {
      role: "assistant",
      content: [
        { type: "reasoning", text: "Search first.", providerOptions: { openai: { itemId: "rs_1" } } },
        { type: "tool-call", toolCallId: "ws_1", toolName: "web_search", input: { q: "headroom" }, providerExecuted: true, providerOptions: { openai: { itemId: "ws_1" } } },
        { type: "tool-result", toolCallId: "ws_1", toolName: "web_search", output: { type: "json", value: { hits: 3 } } },
        { type: "reasoning", text: "Three hits.", providerOptions: { openai: { itemId: "rs_2" } } },
        { type: "text", text: "Found three results." },
      ],
    };
    const [converted] = vercelToOpenAI([message]);
    // OpenAI keeps tool calls in a separate list, so the call carries where it sat: after one content part.
    expect(converted.content).toHaveLength(4);
    expect((converted.tool_calls as any[])[0].position).toBe(1);
    expect(openAIToVercel([converted])).toEqual([message]);
  });

  it("round-trips a tool call ahead of a text part", () => {
    const message = {
      role: "assistant",
      content: [
        { type: "tool-call", toolCallId: "call_1", toolName: "search", input: { q: "x" } },
        { type: "text", text: "Searching." },
      ],
    };
    expect(openAIToVercel(vercelToOpenAI([message]))).toEqual([message]);
  });

  it("still sends text followed by tool calls as a string plus tool_calls, with no position", () => {
    const [converted] = vercelToOpenAI([
      { role: "assistant", content: [{ type: "text", text: "Searching." }, { type: "tool-call", toolCallId: "call_1", toolName: "search", input: { q: "x" } }] },
    ]);
    expect(converted.content).toBe("Searching.");
    expect(converted.tool_calls).toEqual([{ id: "call_1", type: "function", function: { name: "search", arguments: '{"q":"x"}' } }]);
  });
});

describe("Vercel tool messages with several results carry message-level providerOptions once", () => {
  it("puts the message's providerOptions on the last of the split OpenAI tool messages only", () => {
    const message = {
      role: "tool",
      content: [
        { type: "tool-result", toolCallId: "call_1", toolName: "a", output: { type: "text", value: "A" } },
        { type: "tool-result", toolCallId: "call_2", toolName: "b", output: { type: "text", value: "B" } },
      ],
      providerOptions: { anthropic: { cacheControl: { type: "ephemeral" } } },
    };
    const converted = vercelToOpenAI([message]);
    expect((converted[0] as any).messageProviderOptions).toBeUndefined();
    expect((converted[1] as any).messageProviderOptions).toEqual({ anthropic: { cacheControl: { type: "ephemeral" } } });
    const back = openAIToVercel(converted);
    expect(back.map((m: any) => m.providerOptions)).toEqual([undefined, { anthropic: { cacheControl: { type: "ephemeral" } } }]);
  });
});

describe("Vercel tool-result output kinds survive the round trip", () => {
  // The result's value travels as the OpenAI tool message content, so the proxy still compresses
  // it; the rest of the output object rides beside it and brings the kind back on the way out.
  const turn = (output: any) => [
    { role: "assistant", content: [{ type: "tool-call", toolCallId: "call_1", toolName: "deploy", input: {} }] },
    { role: "tool", content: [{ type: "tool-result", toolCallId: "call_1", toolName: "deploy", output }] },
  ];
  const roundTrip = (output: any) => openAIToVercel(vercelToOpenAI(turn(output)))[1].content[0].output;

  it("keeps an error-text result an error", () => {
    expect(roundTrip({ type: "error-text", value: "ECONNREFUSED 10.0.0.7:443" })).toEqual({ type: "error-text", value: "ECONNREFUSED 10.0.0.7:443" });
  });

  it("keeps an error-json result an error", () => {
    expect(roundTrip({ type: "error-json", value: { code: 7 } })).toEqual({ type: "error-json", value: { code: 7 } });
  });

  it("restores an execution-denied result with its reason and no value", () => {
    expect(roundTrip({ type: "execution-denied", reason: "Not from CI." })).toEqual({ type: "execution-denied", reason: "Not from CI." });
    expect(roundTrip({ type: "execution-denied" })).toEqual({ type: "execution-denied" });
  });

  it("keeps a text result whose body parses as JSON a text result", () => {
    expect(roundTrip({ type: "text", value: "42" })).toEqual({ type: "text", value: "42" });
  });

  it("keeps a json result whose value is a string a json result", () => {
    expect(roundTrip({ type: "json", value: "ok" })).toEqual({ type: "json", value: "ok" });
  });

  it("keeps the output's own providerOptions", () => {
    const output = { type: "text", value: "ok", providerOptions: { openai: { approvalId: "apr_1" } } };
    expect(roundTrip(output)).toEqual(output);
  });

  it("keeps a content result's members: text as text, file and custom parts verbatim", () => {
    const output = {
      type: "content",
      value: [
        { type: "text", text: "Dashboard at 12:00.", providerOptions: { anthropic: { cacheControl: { type: "ephemeral" } } } },
        { type: "file", data: { type: "data", data: "iVBORw0KGgo=" }, mediaType: "image/png", filename: "shot.png", providerOptions: { openai: { imageDetail: "low" } } },
        { type: "custom", providerOptions: { anthropic: { toolReference: { type: "tool_reference", toolName: "bash" } } } },
      ],
    };
    expect(roundTrip(output)).toEqual(output);
  });

  it("carries LanguageModelV3 media members (image-data, file-url, file-id) the same way", () => {
    const output = {
      type: "content",
      value: [
        { type: "text", text: "Three attachments." },
        { type: "image-data", data: "iVBORw0KGgo=", mediaType: "image/png" },
        { type: "file-url", url: "https://example.com/report.pdf" },
        { type: "file-id", fileId: { openai: "file-abc" } },
      ],
    };
    expect(roundTrip(output)).toEqual(output);
  });

  it("sends an error-text body as the tool message content, with the kind beside it", () => {
    const [, toolMsg] = vercelToOpenAI(turn({ type: "error-text", value: "ECONNREFUSED 10.0.0.7:443" })) as any[];
    expect(toolMsg.content).toBe("ECONNREFUSED 10.0.0.7:443");
    expect(toolMsg.output).toEqual({ type: "error-text" });
  });

  it("sends a content result as the tool message's content array", () => {
    const value = [{ type: "text", text: "Dashboard at 12:00." }, { type: "file", data: { type: "data", data: "iVBORw0KGgo=" }, mediaType: "image/png" }];
    const [, toolMsg] = vercelToOpenAI(turn({ type: "content", value })) as any[];
    expect(toolMsg.content).toEqual(value);
    expect(toolMsg.output).toEqual({ type: "content" });
  });

  it("sends an execution-denied result as empty content with the reason beside it", () => {
    const [, toolMsg] = vercelToOpenAI(turn({ type: "execution-denied", reason: "Not from CI." })) as any[];
    expect(toolMsg.content).toBe("");
    expect(toolMsg.output).toEqual({ type: "execution-denied", reason: "Not from CI." });
  });

  it("keeps the error flag when a compressed error-json body no longer parses", () => {
    const converted = vercelToOpenAI(turn({ type: "error-json", value: { rows: [1, 2, 3, 4] } })) as any[];
    converted[1].content = "[rows: 4 items, 1-4]";
    expect(openAIToVercel(converted)[1].content[0].output).toEqual({ type: "error-text", value: "[rows: 4 items, 1-4]" });
  });

  it("returns a json result whose compressed body no longer parses as its text twin", () => {
    const converted = vercelToOpenAI(turn({ type: "json", value: { rows: [1, 2, 3, 4] } })) as any[];
    converted[1].content = "[rows: 4 items, 1-4]";
    expect(openAIToVercel(converted)[1].content[0].output).toEqual({ type: "text", value: "[rows: 4 items, 1-4]" });
  });
});

describe("Gemini parts the converter does not translate survive the round trip", () => {
  // The Part reference lists kinds the OpenAI shape has no slot for — executableCode and
  // codeExecutionResult (code execution), toolCall / toolResponse (server-side tools) — and
  // per-part metadata beyond `thought` / `thoughtSignature`. All of it must come back as sent.
  it("keeps a code-execution model turn exactly, including a signature on a code part", () => {
    const contents = [
      { role: "user", parts: [{ text: "What is the 50th prime?" }] },
      {
        role: "model",
        parts: [
          { text: "I'll compute it." },
          {
            executableCode: { language: "PYTHON", code: "print(primes[49])" },
            thoughtSignature: "sig-code-1",
          },
          { codeExecutionResult: { outcome: "OUTCOME_OK", output: "229\n" } },
          { text: "The 50th prime is 229." },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("keeps a multimodal functionResponse with its parts, willContinue and scheduling", () => {
    const contents = [
      {
        role: "model",
        parts: [{ functionCall: { id: "call_1", name: "render_chart", args: { series: "cpu" } } }],
      },
      {
        role: "user",
        parts: [
          {
            functionResponse: {
              id: "call_1",
              name: "render_chart",
              response: { status: "ok" },
              parts: [{ inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=", displayName: "chart.png" } }],
              willContinue: true,
              scheduling: "WHEN_IDLE",
            },
          },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("keeps video metadata, media processing and display names on media parts", () => {
    const contents = [
      {
        role: "user",
        parts: [
          { text: "What happens at the start?" },
          {
            fileData: { mimeType: "video/mp4", fileUri: "https://example.com/clip.mp4", displayName: "clip.mp4" },
            videoMetadata: { startOffset: "0s", endOffset: "15s", fps: 2 },
            mediaProcessing: "AGENTIC",
          },
          { inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=", displayName: "frame.png" } },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("keeps a server-side toolCall / toolResponse pair and part metadata", () => {
    const contents = [
      {
        role: "model",
        parts: [{ toolCall: { name: "google_search", args: { query: "headroom" } }, thoughtSignature: "sig-tool-1" }],
      },
      {
        role: "user",
        parts: [
          { toolResponse: { name: "google_search", response: { results: [] } } },
          { text: "Summarise.", partMetadata: { source: "ui" } },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("carries a media part it cannot translate instead of dropping it", () => {
    // Guard: an inlineData without data (or fileData without fileUri) is the caller's to fix;
    // the SDK hands the conversation back as built rather than silently editing it.
    const contents = [{ role: "user", parts: [{ text: "See attached." }, { inlineData: { mimeType: "image/png" } }] }];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("adds no message for an untranslated part: it rides in the private key of the turn's message", () => {
    // Wire-shape guard: the turn's own message is the string it always was and nothing is
    // sent beside it, so the proxy reads the conversation exactly as before. The part rides
    // in the private key with its index among the turn's content parts.
    const openai = geminiToOpenAI([
      { role: "model", parts: [{ text: "Running." }, { executableCode: { language: "PYTHON", code: "1+1" } }] },
    ]);
    expect(openai).toEqual([
      {
        role: "assistant",
        content: "Running.",
        _headroomGemini: {
          untranslated: [{ index: 1, part: { executableCode: { language: "PYTHON", code: "1+1" } } }],
        },
      },
    ]);
  });

  it("sends a user turn that holds only untranslated parts as a carrier, so the turn is not lost", () => {
    // main sends nothing for such a turn. There is no message of the turn's own to carry the
    // parts, so they are the blocks of a carrier: a tool message, never a user message.
    const contents = [
      { role: "model", parts: [{ text: "Searching." }] },
      { role: "user", parts: [{ toolResponse: { name: "google_search", response: { results: [] } } }] },
      { role: "model", parts: [{ text: "Done." }] },
    ];
    const openai = geminiToOpenAI(contents);
    expect(openai).toEqual([
      { role: "assistant", content: "Searching." },
      {
        role: "tool",
        content: [{ type: "gemini_part", part: { toolResponse: { name: "google_search", response: { results: [] } } } }],
        tool_call_id: "gemini_carried_1",
        _headroomGemini: { carrier: [0] },
      },
      { role: "assistant", content: "Done." },
    ]);
    expect(openAIToGemini(JSON.parse(JSON.stringify(openai)))).toEqual(contents);
  });
});

describe("Gemini turns keep their part order through the round trip", () => {
  // OpenAI splits one Gemini turn by part kind: content blocks, a separate tool_calls list,
  // one tool message per functionResponse. The round trip has to put the turn back together
  // as one turn, with every part where it was.
  it("returns a functionResponse followed by a toolResponse in that order", () => {
    const contents = [
      {
        role: "user",
        parts: [
          { functionResponse: { name: "a", response: {} } },
          { toolResponse: { name: "b", response: {} } },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("keeps a user turn that interleaves text, function responses and a carried part", () => {
    const contents = [
      {
        role: "model",
        parts: [
          { functionCall: { id: "call_a", name: "get_metrics", args: { region: "eu" } } },
          { functionCall: { id: "call_c", name: "get_status", args: {} } },
        ],
      },
      {
        role: "user",
        parts: [
          { text: "Results:" },
          { functionResponse: { id: "call_a", name: "get_metrics", response: { p99: 310 } } },
          { toolResponse: { name: "google_search", response: { results: [] } } },
          { functionResponse: { id: "call_c", name: "get_status", response: { ok: true } } },
          { text: "Go on." },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("keeps parallel function responses in the one turn that answers the calls", () => {
    // The answer to parallel calls is one turn holding every functionResponse, in the order
    // of the calls (Vertex AI thought-signature guide). One turn per response is a
    // different request.
    const contents = [
      {
        role: "model",
        parts: [
          { functionCall: { id: "call_1", name: "read", args: { p: "a" } } },
          { functionCall: { id: "call_2", name: "read", args: { p: "b" } } },
        ],
      },
      {
        role: "user",
        parts: [
          { functionResponse: { id: "call_1", name: "read", response: { a: 1 } } },
          { functionResponse: { id: "call_2", name: "read", response: { b: 2 } } },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("returns a functionCall followed by a server-side toolCall in that order", () => {
    const contents = [
      {
        role: "model",
        parts: [
          { functionCall: { id: "call_1", name: "get_metrics", args: {} }, thoughtSignature: "sig-call-1" },
          { toolCall: { name: "google_search", args: { query: "headroom" } } },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("keeps a functionCall between two text parts where it was", () => {
    const contents = [
      {
        role: "model",
        parts: [
          { text: "Checking the EU region." },
          { functionCall: { id: "call_1", name: "get_metrics", args: { region: "eu" } } },
          { text: "And the US one." },
          { functionCall: { id: "call_2", name: "get_metrics", args: { region: "us" } } },
          { executableCode: { language: "PYTHON", code: "print(1)" } },
        ],
      },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });

  it("sends a user turn's untranslated part in the private key of the turn's first message", () => {
    // Wire-shape guard: the functionResponse is the tool message it always was, carrying
    // where it sat (`position`). The toolResponse, which main drops, rides in that message's
    // private key, so the proxy is sent the one message main sends.
    const openai = geminiToOpenAI([
      {
        role: "user",
        parts: [
          { functionResponse: { name: "a", response: {} } },
          { toolResponse: { name: "b", response: {} } },
        ],
      },
    ]);
    expect(openai).toEqual([
      {
        role: "tool",
        content: "{}",
        tool_call_id: "gemini_a",
        _headroomGemini: {
          call: { name: "a" },
          position: 0,
          untranslated: [{ index: 0, part: { toolResponse: { name: "b", response: {} } } }],
        },
      },
    ]);
  });

  it("leaves a model turn whose calls trail its text exactly as it was on the wire", () => {
    // Guard: the common shape needs no position, so nothing is added to it.
    const openai = geminiToOpenAI([
      { role: "model", parts: [{ text: "Checking." }, { functionCall: { name: "f", args: {} } }] },
    ]);
    expect(openai).toEqual([
      {
        role: "assistant",
        content: "Checking.",
        tool_calls: [{ id: "gemini_f", type: "function", function: { name: "f", arguments: "{}" } }],
      },
    ]);
  });

  it("keeps two consecutive user turns apart", () => {
    // Guard: only messages that came from one turn are rejoined.
    const contents = [
      { role: "user", parts: [{ text: "first" }] },
      { role: "user", parts: [{ functionResponse: { name: "a", response: {} } }] },
      { role: "user", parts: [{ text: "second" }] },
    ];
    expect(openAIToGemini(geminiToOpenAI(contents))).toEqual(contents);
  });
});

describe("Gemini text parts stay apart in a turn that function responses split", () => {
  // A user turn holding a functionResponse goes out as several OpenAI messages. The text
  // parts of such a turn must come back as the parts they were, not joined by a newline.
  it("keeps two text parts ahead of a functionResponse and a file apart", () => {
    const contents = [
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
    // Through JSON, as the proxy round trip does.
    expect(openAIToGemini(JSON.parse(JSON.stringify(geminiToOpenAI(contents))))).toEqual(contents);
  });

  it("keeps adjacent text parts apart with no media in the turn, before and after the response", () => {
    const contents = [
      { role: "model", parts: [{ functionCall: { id: "call_1", name: "render", args: {} } }] },
      {
        role: "user",
        parts: [
          { text: "Chart" },
          { text: "CPU utilization" },
          { functionResponse: { id: "call_1", name: "render", response: { ok: true } } },
          { text: "Compare it" },
          { text: "with last week." },
        ],
      },
    ];
    expect(openAIToGemini(JSON.parse(JSON.stringify(geminiToOpenAI(contents))))).toEqual(contents);
  });

  it("sends a turn with media as one user message of separate blocks, then the tool message", () => {
    // Wire-shape guard: exactly the messages main sends for this turn (text and media blocks
    // in one user message, then the tool message), plus the private key on the tool message.
    const openai = geminiToOpenAI([
      {
        role: "user",
        parts: [
          { text: "Chart" },
          { text: "CPU utilization" },
          { functionResponse: { name: "render", response: { ok: true } } },
          { fileData: { mimeType: "image/png", fileUri: "https://example.com/chart.png" } },
        ],
      },
    ]);
    expect(openai).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "Chart" },
          { type: "text", text: "CPU utilization" },
          { type: "image_url", image_url: { url: "https://example.com/chart.png", mime_type: "image/png" } },
        ],
      },
      {
        role: "tool",
        content: '{"ok":true}',
        tool_call_id: "gemini_render",
        _headroomGemini: { call: { name: "render" }, position: 2, sameTurn: true },
      },
    ]);
  });

  it("still joins a text-block array that did not come from a split Gemini turn", () => {
    // Guard: an unmarked OpenAI user message keeps the long-standing conversion.
    expect(
      openAIToGemini([{ role: "user", content: [{ type: "text", text: "a" }, { type: "text", text: "b" }] }]),
    ).toEqual([{ role: "user", parts: [{ text: "a\nb" }] }]);
  });
});

describe("Gemini round trip returns generated conversations as sent", () => {
  // Each test above is one mix of part kinds. This walks 2,000 seeded mixes of all of them, so
  // a new way of splitting, joining or reordering a turn fails here first. The one rewrite an
  // exact round trip still makes is the long-standing join of a turn that is nothing but plain
  // text parts.
  let state = 20261123;
  const rnd = () => {
    // mulberry32: seeded, so a failing conversation can be replayed by its index.
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const chance = (p: number) => rnd() < p;
  const pick = <T,>(xs: T[]): T => xs[Math.floor(rnd() * xs.length)];
  let serial = 0;
  const signed = (part: any) => (chance(0.25) ? { ...part, thoughtSignature: `sig-${serial++}` } : part);
  const words = ["Chart", "CPU utilization", "ok", ""];
  const text = () => signed(chance(0.15) ? { text: pick(words), thought: true } : { text: pick(words) });
  const media = () => {
    // Media without its data cannot be addressed by an image_url; it is carried as it is.
    if (chance(0.1)) return { inlineData: { mimeType: "image/png" } };
    const part: any = chance(0.5)
      ? { inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } }
      : { fileData: { mimeType: pick(["image/png", "video/mp4"]), fileUri: `https://example.com/f${serial++}` } };
    if (chance(0.4)) (part.inlineData ?? part.fileData).displayName = "file.bin";
    if (chance(0.3)) part.videoMetadata = { startOffset: "0s", fps: 2 };
    return part;
  };
  const carried = (role: string) =>
    role === "user"
      ? { toolResponse: { name: "google_search", response: { results: [] } } }
      : pick([
          signed({ executableCode: { language: "PYTHON", code: "print(1)" } }),
          { codeExecutionResult: { outcome: "OUTCOME_OK", output: "1\n" } },
          { toolCall: { name: "google_search", args: { query: "q" } } },
        ]);
  const conversation = () => {
    const pending: any[] = [];
    return Array.from({ length: 1 + Math.floor(rnd() * 4) }, () => {
      const role = chance(0.5) ? "user" : "model";
      const parts = Array.from({ length: 1 + Math.floor(rnd() * 5) }, () => {
        const roll = rnd();
        if (roll < 0.4) return text();
        if (roll < 0.55) return media();
        if (roll > 0.85) return carried(role);
        if (role === "model") {
          // Now and then a name or an id that a carrier of the conversation would get too.
          const call: any = { name: pick(["render", "read", "carried_1", "carried_2"]), args: { n: serial } };
          if (chance(0.6)) call.id = chance(0.15) ? `gemini_carried_${pick([1, 2, 3])}` : `call_${serial++}`;
          pending.push(call);
          return signed({ functionCall: call });
        }
        const call = pending.length > 0 && chance(0.8) ? pending.shift() : { name: pick(["render", "read"]) };
        const answer: any = { name: call.name, response: { ok: true, n: serial++ } };
        if (call.id !== undefined && chance(0.8)) answer.id = call.id;
        if (chance(0.3)) answer.parts = [{ inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } }];
        return { functionResponse: answer };
      });
      return { role, parts };
    });
  };
  const plain = (p: any) => Object.keys(p).length === 1 && p.text !== undefined;
  const expected = (turns: any[]) =>
    turns.map((turn) =>
      turn.parts.length > 1 && turn.parts.every(plain)
        ? { role: turn.role, parts: [{ text: turn.parts.map((p: any) => p.text).join("\n") }] }
        : turn,
    );

  it("puts every part of 2,000 seeded conversations back where it was", () => {
    let carriers = 0;
    for (let i = 0; i < 2000; i++) {
      const contents = conversation();
      const openai: any[] = geminiToOpenAI(contents);
      const back = openAIToGemini(JSON.parse(JSON.stringify(openai)));
      expect(back, `conversation ${i}: ${JSON.stringify(contents)}`).toEqual(expected(contents));
      // What the proxy knows a carrier by: it answers no call made before it.
      const made = new Set<string>();
      for (const message of openai) {
        for (const call of message.tool_calls ?? []) made.add(call.id);
        if (!message._headroomGemini?.carrier) continue;
        carriers++;
        expect(made.has(message.tool_call_id), `conversation ${i}: ${JSON.stringify(contents)}`).toBe(false);
      }
    }
    expect(carriers).toBeGreaterThan(100);
  });

  it("converts every prefix of a conversation to a prefix of its conversion", () => {
    // compress() relies on this to restate `frozenMessageCount` and `protectRecent`: the
    // proxy messages of the first N caller messages are the conversion of those N alone.
    for (let i = 0; i < 500; i++) {
      const contents = conversation();
      const whole = geminiToOpenAI(contents);
      for (let n = 0; n <= contents.length; n++) {
        const prefix = geminiToOpenAI(contents.slice(0, n));
        expect(prefix, `conversation ${i}, first ${n}: ${JSON.stringify(contents)}`).toEqual(whole.slice(0, prefix.length));
      }
    }
    const prompt = [
      { role: "system", content: "Be brief." },
      { role: "user", content: [{ type: "text", text: "Check both." }] },
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "Two calls." },
          { type: "tool-call", toolCallId: "c1", toolName: "f", input: {} },
          { type: "tool-call", toolCallId: "c2", toolName: "f", input: {} },
        ],
      },
      {
        role: "tool",
        content: [
          { type: "tool-result", toolCallId: "c1", toolName: "f", output: { type: "text", value: "a" } },
          { type: "tool-result", toolCallId: "c2", toolName: "f", output: { type: "error-text", value: "b" } },
        ],
      },
      { role: "assistant", content: [{ type: "text", text: "Done." }] },
    ];
    const whole = vercelToOpenAI(prompt);
    for (let n = 0; n <= prompt.length; n++) {
      const prefix = vercelToOpenAI(prompt.slice(0, n));
      expect(prefix).toEqual(whole.slice(0, prefix.length));
    }
  });
});

describe("Gemini functionResponse attachments travel where the proxy can price them", () => {
  // `functionResponse.parts` holds a tool's image or file output. Carried in the private bag
  // it is invisible to the proxy's token estimate. Put into the tool message it would turn
  // that message into a block list, which the proxy routes past its tool-name and recent-code
  // protections. So the tool message stays the string it always was, and the attachments
  // travel as the blocks of a carrier message, priced as media like any other image. The
  // carrier is sent ahead of the turn's own messages, which so keep their distance from the
  // end of the conversation: the proxy's recent window covers them as it does on main.
  const png = { inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=", displayName: "chart.png" } };
  const turn = (answer: any) => [
    { role: "model", parts: [{ functionCall: { id: "call_1", name: "render_chart", args: {} } }] },
    { role: "user", parts: [{ functionResponse: { id: "call_1", name: "render_chart", ...answer } }] },
  ];

  it("leaves the tool message a string and sends each attachment as a block of a carrier", () => {
    const openai = geminiToOpenAI(turn({ response: { ok: true }, parts: [png], willContinue: false }));
    expect(openai.slice(1)).toEqual([
      {
        role: "tool",
        content: [
          {
            type: "image_url",
            image_url: { url: "data:image/png;base64,iVBORw0KGgo=" },
            _headroomGemini: { media: { displayName: "chart.png" } },
          },
        ],
        tool_call_id: "gemini_carried_1",
        _headroomGemini: { carrier: [{ response: 0 }] },
      },
      {
        role: "tool",
        content: '{"ok":true}',
        tool_call_id: "call_1",
        _headroomGemini: { call: { id: "call_1", name: "render_chart", willContinue: false }, sameTurn: true },
      },
    ]);
  });

  it("sends the same tool message for a response with attachments as for one without", () => {
    // The proxy protects a tool's output by the name and shape of its tool message (a
    // protected tool's string is left alone; a block list is not) and by how far it is from
    // the end (recent code is left alone). An attachment must not change any of the three:
    // the response is the last message with and without one.
    const strip = ({ _headroomGemini, ...message }: any) => message;
    const bare = geminiToOpenAI(turn({ response: { content: "def f(): pass" } }));
    const attached = geminiToOpenAI(turn({ response: { content: "def f(): pass" }, parts: [png] }));
    expect(strip(attached.at(-1))).toEqual(strip(bare.at(-1)));
    expect(typeof attached.at(-1)!.content).toBe("string");
    expect(attached).toHaveLength(bare.length + 1);
  });

  it("leaves a functionResponse without attachments as the string it always was", () => {
    // Guard: the common shape does not change.
    const openai = geminiToOpenAI(turn({ response: { ok: true } }));
    expect(openai[1]).toEqual({
      role: "tool",
      content: '{"ok":true}',
      tool_call_id: "call_1",
      _headroomGemini: { call: { id: "call_1", name: "render_chart" } },
    });
  });

  it("restores the attachments after the proxy rewrote the response body", () => {
    const contents = turn({ response: { rows: [1, 2, 3, 4] }, parts: [png, { fileData: { mimeType: "application/pdf", fileUri: "https://example.com/report.pdf" } }] });
    const openai = JSON.parse(JSON.stringify(geminiToOpenAI(contents)));
    openai.at(-1).content = '{"rows":"[4]{n:int}"}';
    const back = openAIToGemini(openai);
    expect(back[1].parts[0].functionResponse).toEqual({
      id: "call_1",
      name: "render_chart",
      response: { rows: "[4]{n:int}" },
      parts: contents[1].parts[0].functionResponse.parts,
    });
  });

  it("carries an attachment that is not media as it is, never as text the proxy could rewrite", () => {
    // The proxy compresses the text blocks of a tool message. A carrier holds none: it is
    // there to be priced and takes no part in what the proxy decides.
    const captioned = turn({ response: { ok: true }, parts: [{ text: "caption ".repeat(400) }, png] });
    const openai = geminiToOpenAI(captioned);
    expect((openai[1].content as any[]).map((b) => b.type)).toEqual(["gemini_part", "image_url"]);
    expect(openAIToGemini(JSON.parse(JSON.stringify(openai)))).toEqual(captioned);
  });

  it("keeps an attachment of a kind it cannot translate, and an empty attachment list", () => {
    const odd = turn({ response: { ok: true }, parts: [png, { futurePart: { uri: "x" } }, { inlineData: { mimeType: "image/png" } }] });
    expect(openAIToGemini(JSON.parse(JSON.stringify(geminiToOpenAI(odd))))).toEqual(odd);
    const empty = turn({ response: { ok: true }, parts: [] });
    expect(openAIToGemini(JSON.parse(JSON.stringify(geminiToOpenAI(empty))))).toEqual(empty);
  });

  it("gives a carrier an id that no call made before it has, generated or explicit", () => {
    // The proxy knows a carrier as a tool message that answers no call. A call without an id
    // is sent as `gemini_<name>`, so a function named `carried_4` takes the id turn 4's carrier
    // would have, and a call can state that id outright.
    const sourceThenChart = (...calls: any[]) => [
      { role: "user", parts: [{ text: "Chart the handler latency." }] },
      { role: "model", parts: [{ functionCall: { name: "fetch_source", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { name: "fetch_source", response: { source: "def f(): pass" } } }] },
      { role: "model", parts: calls.map((call) => ({ functionCall: { ...call, args: {} } })) },
      { role: "user", parts: calls.map((call, k) => ({ functionResponse: { ...call, response: { ok: true }, ...(k === 0 ? { parts: [png] } : {}) } })) },
      { role: "model", parts: [{ text: "Here is the chart." }] },
    ];
    const carrierId = (contents: any[]) => {
      const openai = geminiToOpenAI(contents);
      const carrier: any = openai.find((m: any) => m._headroomGemini?.carrier);
      const callIds = openai.flatMap((m: any) => (m.tool_calls ?? []).map((tc: any) => tc.id));
      expect(callIds).toContain("gemini_carried_4");
      expect(callIds).not.toContain(carrier.tool_call_id);
      expect(openAIToGemini(JSON.parse(JSON.stringify(openai)))).toEqual(contents);
      return carrier.tool_call_id;
    };

    expect(carrierId(sourceThenChart({ name: "carried_4" }))).toBe("gemini_carried_4_1");
    expect(carrierId(sourceThenChart({ id: "gemini_carried_4", name: "render" }))).toBe("gemini_carried_4_1");
    expect(carrierId(sourceThenChart({ name: "carried_4" }, { id: "gemini_carried_4_1", name: "render" }))).toBe("gemini_carried_4_2");
  });

  it("keeps a carrier's id when a later call takes it, so a prefix still converts to a prefix", () => {
    // Turn 1's carrier is sent before the model makes the call of turn 2, so its id cannot
    // depend on that call. The proxy lets a call claim only the tool messages after it.
    const contents = [
      ...turn({ response: { ok: true }, parts: [png] }),
      { role: "model", parts: [{ functionCall: { name: "carried_1", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { name: "carried_1", response: { ok: true } } }] },
    ];
    const whole = geminiToOpenAI(contents);
    expect(whole.map((m: any) => m.tool_call_id ?? m.tool_calls?.[0].id)).toEqual([
      "call_1", "gemini_carried_1", "call_1", "gemini_carried_1", "gemini_carried_1",
    ]);
    for (let n = 0; n <= contents.length; n++) {
      const prefix = geminiToOpenAI(contents.slice(0, n));
      expect(prefix).toEqual(whole.slice(0, prefix.length));
    }
    expect(openAIToGemini(JSON.parse(JSON.stringify(whole)))).toEqual(contents);
  });
});

describe("Gemini turns reach the proxy in the shape it has always seen", () => {
  // The proxy reads the conversation by message: it scans the latest user message for
  // analysis intent, counts messages for its frozen prefix and recent window, and prices
  // each one. So a turn main can already express has to arrive exactly as main sends it,
  // and everything this converter adds rides in the private key.
  const strip = (value: any): any =>
    Array.isArray(value)
      ? value.map(strip)
      : value && typeof value === "object"
        ? Object.fromEntries(Object.entries(value).filter(([k]) => k !== "_headroomGemini").map(([k, v]) => [k, strip(v)]))
        : value;

  it("keeps every text of a split user turn in the one user message the proxy scans", () => {
    const contents = [
      { role: "model", parts: [{ functionCall: { name: "read_file", args: { path: "a.py" } } }] },
      {
        role: "user",
        parts: [
          { text: "Review this code." },
          { functionResponse: { name: "read_file", response: { source: "def f(): pass" } } },
          { text: "Thanks." },
        ],
      },
    ];
    const openai = geminiToOpenAI(contents);
    const users = openai.filter((m) => m.role === "user");
    expect(users).toHaveLength(1);
    expect(users[0].content).toBe("Review this code.\nThanks.");
    expect(openAIToGemini(JSON.parse(JSON.stringify(openai)))).toEqual(contents);
  });

  it("sends turns main can express exactly as main does, apart from the private key", () => {
    const call = (name: string) => ({ functionCall: { name, args: {} } });
    const answer = (name: string) => ({ functionResponse: { name, response: { ok: true } } });
    const openai = geminiToOpenAI([
      { role: "model", parts: [{ text: "Checking both." }, call("a"), { text: "One moment." }, call("b")] },
      { role: "user", parts: [answer("a"), { text: "first" }, answer("b"), { text: "second" }] },
    ]);
    expect(strip(openai)).toEqual([
      {
        role: "assistant",
        content: "Checking both.\nOne moment.",
        tool_calls: [
          { id: "gemini_a", type: "function", function: { name: "a", arguments: "{}" } },
          { id: "gemini_b", type: "function", function: { name: "b", arguments: "{}" } },
        ],
      },
      { role: "user", content: "first\nsecond" },
      { role: "tool", content: '{"ok":true}', tool_call_id: "gemini_a" },
      { role: "tool", content: '{"ok":true}', tool_call_id: "gemini_b" },
    ]);
  });

  it("keeps the text of a part that has other fields in the string the proxy scans", () => {
    // main ignores `partMetadata` and a false `thought` and sends the text as a string. The
    // fields ride in the message's private key, not on a block that would make it a list.
    for (const fields of [{ partMetadata: { source: "ui" } }, { thought: false }]) {
      const contents = [
        { role: "model", parts: [{ functionCall: { name: "read_file", args: {} } }] },
        {
          role: "user",
          parts: [
            { functionResponse: { name: "read_file", response: { source: "def f(): pass" } } },
            { text: "Review this code.", ...fields },
          ],
        },
      ];
      const openai = geminiToOpenAI(contents);
      expect(openai.filter((m) => m.role === "user").map((m) => m.content)).toEqual(["Review this code."]);
      expect(openAIToGemini(JSON.parse(JSON.stringify(openai)))).toEqual(contents);
    }
  });

  it("sends the same messages with a server toolResponse in the turn as without it", () => {
    // The proxy looks for analysis intent in the latest user message, and only when its
    // content is a string. A part the converter does not translate must not turn that
    // message into a block list, nor add a message: the proxy is sent what main sends.
    const turns = (extra: any[]) => [
      { role: "model", parts: [{ functionCall: { name: "read_file", args: {} } }] },
      {
        role: "user",
        parts: [
          { text: "Review this code." },
          ...extra,
          { functionResponse: { name: "read_file", response: { source: "def f(): pass" } } },
        ],
      },
    ];
    const contents = turns([{ toolResponse: { name: "google_search", response: { results: [] } } }]);
    const openai = geminiToOpenAI(contents);
    expect(openai.filter((m) => m.role === "user").map((m) => m.content)).toEqual(["Review this code."]);
    expect(strip(openai)).toEqual(strip(geminiToOpenAI(turns([]))));
    expect(openAIToGemini(JSON.parse(JSON.stringify(openai)))).toEqual(contents);
  });

  it("never changes a message main sends: without the carrier and the private key it is main's", () => {
    // Everything this converter adds is the private key and, for a response's attachments,
    // one carrier message ahead of the turn. Take both away and what is left are the messages
    // main sends for the same turns, where it drops the code execution parts, the
    // toolResponse and the attachment.
    const png = { inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=", displayName: "chart.png" } };
    const openai = geminiToOpenAI([
      {
        role: "model",
        parts: [
          { text: "I'll compute it." },
          { executableCode: { language: "PYTHON", code: "print(1)" } },
          { codeExecutionResult: { outcome: "OUTCOME_OK", output: "1\n" } },
          { text: "Now the chart.", partMetadata: { step: 2 } },
          { functionCall: { name: "render", args: {} } },
        ],
      },
      {
        role: "user",
        parts: [
          { functionResponse: { name: "render", response: { ok: true }, parts: [png] } },
          { text: "Review this chart." },
          { toolResponse: { name: "google_search", response: { results: [] } } },
          png,
        ],
      },
    ]);
    const own = openai.filter((m: any) => !m._headroomGemini?.carrier);
    expect(openai.map((m: any) => (m._headroomGemini?.carrier ? "carrier" : m.role))).toEqual([
      "assistant",
      "carrier",
      "user",
      "tool",
    ]);
    expect(strip(own)).toEqual([
      {
        role: "assistant",
        content: "I'll compute it.\nNow the chart.",
        tool_calls: [{ id: "gemini_render", type: "function", function: { name: "render", arguments: "{}" } }],
      },
      {
        role: "user",
        content: [
          { type: "text", text: "Review this chart." },
          { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw0KGgo=" } },
        ],
      },
      { role: "tool", content: '{"ok":true}', tool_call_id: "gemini_render" },
    ]);
  });

  it("returns an empty text part that has other fields", () => {
    // The joined string is empty, and an OpenAI message with empty content has no text. Only
    // the recorded length says a part was there.
    const contents = [{ role: "model", parts: [{ text: "", partMetadata: { id: 1 } }] }];
    const openai = JSON.parse(JSON.stringify(geminiToOpenAI(contents)));
    expect(openai).toEqual([
      { role: "assistant", content: "", _headroomGemini: { texts: [{ length: 0, part: { partMetadata: { id: 1 } } }] } },
    ]);
    expect(openAIToGemini(openai)).toEqual(contents);
  });

  it("returns an empty text part on its own and beside a call or a part of another kind", () => {
    for (const others of [[], [{ functionCall: { name: "f", args: {} } }], [{ executableCode: { language: "PYTHON", code: "1" } }]]) {
      const contents = [{ role: "model", parts: [{ text: "" }, ...others] }];
      const openai = JSON.parse(JSON.stringify(geminiToOpenAI(contents)));
      expect(openai[0].content).toBe("");
      expect(openAIToGemini(openai), JSON.stringify(contents)).toEqual(contents);
    }
  });

  it("returns an empty text part beside media the converter cannot address", () => {
    // Such a turn goes out as a block list holding the one empty text block.
    const contents = [{ role: "model", parts: [{ inlineData: { mimeType: "image/png" } }, { text: "" }] }];
    const openai = JSON.parse(JSON.stringify(geminiToOpenAI(contents)));
    expect(openai[0].content).toEqual([{ type: "text", text: "" }]);
    expect(openAIToGemini(openai)).toEqual(contents);
  });

  it("still adds no text part for an assistant message whose empty content is not from a Gemini turn", () => {
    // Guard: an OpenAI assistant message that only calls a tool often has content "".
    const back = openAIToGemini([
      { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "f", arguments: "{}" } }] },
    ]);
    expect(back).toEqual([{ role: "model", parts: [{ functionCall: { name: "f", args: {} } }] }]);
  });

  it("returns a joined text as one part when the proxy rewrote it", () => {
    // The lengths in the private key only fit the string that was sent. A compressed user
    // text comes back whole, with the function response after it, as it does on main.
    const contents = [
      {
        role: "user",
        parts: [{ text: "first" }, { functionResponse: { name: "f", response: { ok: true } } }, { text: "second" }],
      },
    ];
    const openai = JSON.parse(JSON.stringify(geminiToOpenAI(contents)));
    openai[0].content = "first and second, shortened";
    expect(openAIToGemini(openai)).toEqual([
      {
        role: "user",
        parts: [{ text: "first and second, shortened" }, { functionResponse: { name: "f", response: { ok: true } } }],
      },
    ]);
  });
});
