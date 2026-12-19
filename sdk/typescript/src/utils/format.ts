/**
 * Universal message format detection and conversion.
 *
 * Supports 4 formats:
 *   - OpenAI:   { role, content, tool_calls?, tool_call_id? }
 *   - Anthropic: { role, content (string | ContentBlock[]) } with tool_use/tool_result blocks
 *   - Vercel AI SDK: { role, content (string | Part[]) } with tool-call/tool-result parts
 *   - Google Gemini: { role, parts[] } with functionCall/functionResponse
 *
 * Detection is structural (unique keys/values per format), not heuristic.
 * Conversion always targets OpenAI format (the proxy's lingua franca).
 */

import type {
  OpenAIMessage,
  AssistantMessage,
  ContentPart,
  ToolCall,
  ToolMessage,
} from "../types.js";

/* eslint-disable @typescript-eslint/no-explicit-any */

export type MessageFormat = "openai" | "anthropic" | "vercel" | "gemini";

/**
 * Detect which format an array of messages is in.
 *
 * Uses structural markers unique to each format:
 *   - Gemini: messages have `parts` field (not `content`)
 *   - Vercel: content parts use hyphenated types: `tool-call`, `tool-result`
 *   - Anthropic: content blocks use underscored types: `tool_use`, `tool_result`
 *   - OpenAI: assistant messages have `tool_calls` field; tool messages have `tool_call_id`;
 *     content parts of type `image_url`, `input_audio`, `refusal`, or `file` with a `file` object
 *
 * A message-level `providerOptions` key is Vercel evidence too, but the public OpenAI message
 * types allow it as well, so it only decides once no message carries a structural marker.
 */
export function detectFormat(messages: any[]): MessageFormat {
  let providerOptions = false;
  for (const msg of messages) {
    // Skip anything that isn't a message object (e.g. a bare string).
    if (!msg || typeof msg !== "object") continue;

    // Gemini: uses `parts` instead of `content`
    if ("parts" in msg && !("content" in msg)) return "gemini";

    // Gemini: role "model" instead of "assistant"
    if (msg.role === "model") return "gemini";

    // OpenAI: tool_calls on assistant messages
    if (msg.tool_calls && msg.role === "assistant") return "openai";

    // OpenAI: tool role with tool_call_id
    if (msg.role === "tool" && "tool_call_id" in msg && typeof msg.content === "string") return "openai";

    // Check content blocks/parts for format-specific markers
    if (Array.isArray(msg.content)) {
      for (const part of msg.content) {
        // OpenAI: image_url / input_audio / refusal parts
        if (part.type === "image_url" || part.type === "input_audio" || part.type === "refusal") return "openai";
        // Vercel: hyphenated types, reasoning parts (Anthropic spells its block `thinking`)
        if (part.type === "tool-call" || part.type === "tool-result") return "vercel";
        if (
          part.type === "reasoning" ||
          part.type === "reasoning-file" ||
          part.type === "custom" ||
          part.type === "tool-approval-request" ||
          part.type === "tool-approval-response"
        ) return "vercel";
        // Anthropic: underscored types
        if (part.type === "tool_use" || part.type === "tool_result") return "anthropic";
        // Anthropic: image / document with source.type
        if ((part.type === "image" || part.type === "document") && part.source?.type) return "anthropic";
        // Anthropic: thinking blocks (the Vercel AI SDK spells its equivalent part `reasoning`)
        if (part.type === "thinking" || part.type === "redacted_thinking") return "anthropic";
        // Vercel: `file` parts carry data/mediaType (OpenAI's `file` part carries a `file` object);
        // `image` parts carry `image` (Anthropic's carry `source`)
        if (part && typeof part === "object") {
          if (part.type === "file" && "file" in part) return "openai";
          if (part.type === "file" && ("data" in part || "mediaType" in part)) return "vercel";
          if (part.type === "image" && "image" in part) return "vercel";
        }
      }
    }

    if (msg && typeof msg === "object" && "providerOptions" in msg) providerOptions = true;
  }

  // Default: OpenAI (simple {role, content: string} is valid OpenAI), unless a message
  // carried providerOptions and nothing marked the conversation as another format.
  return providerOptions ? "vercel" : "openai";
}

// ============================================================
// OpenAI ↔ OpenAI (passthrough)
// ============================================================

// No conversion needed — this is the canonical format.

// ============================================================
// Anthropic → OpenAI
// ============================================================

// Anthropic image block `source` -> OpenAI image_url url string, or null if unconvertible.
function anthropicImageUrl(source: any): string | null {
  if (!source || typeof source !== "object") return null;
  if (source.type === "base64" && source.media_type && source.data) {
    return `data:${source.media_type};base64,${source.data}`;
  }
  if (source.type === "url" && typeof source.url === "string") return source.url;
  return null;
}

// OpenAI image_url url -> Anthropic image block. data: URIs become a base64 source; other urls a url source.
function openAIImageBlock(url: string): any {
  const m = /^data:([^;,]+);base64,(.*)$/s.exec(url);
  if (m) return { type: "image", source: { type: "base64", media_type: m[1], data: m[2] } };
  return { type: "image", source: { type: "url", url } };
}

type AnthropicMediaImageUrl = {
  url: string;
  mime_type?: string;
  // A plain-text document source travels as a data: URI and is tagged so it is restored as
  // text, not base64; sources the OpenAI shape cannot express (content, file) are carried
  // verbatim on `source`. The document's own fields are carried on `document`.
  source_type?: "text";
  source?: any;
  document?: Record<string, any>;
};

const ANTHROPIC_DOCUMENT_FIELDS = ["title", "context", "citations", "cache_control"] as const;

// Anthropic media block -> OpenAI image_url object, or null if unconvertible: image blocks via
// anthropicImageUrl; document blocks by source — base64 PDF as a data: URI, url with the MIME
// type carried on the private `mime_type` key, plain text as a tagged data: URI, and content /
// file sources carried verbatim — plus the document's title / context / citations / cache_control.
function anthropicMediaImageUrl(block: any): AnthropicMediaImageUrl | null {
  if (block.type === "image") {
    const url = anthropicImageUrl(block.source);
    return url ? { url } : null;
  }
  if (block.type !== "document" || !block.source || typeof block.source !== "object") return null;
  const src = block.source;
  let out: AnthropicMediaImageUrl;
  if (src.type === "base64" && src.media_type && src.data) {
    out = { url: `data:${src.media_type};base64,${src.data}` };
  } else if (src.type === "url" && typeof src.url === "string") {
    out = { url: src.url, mime_type: "application/pdf" };
  } else if (src.type === "text" && typeof src.data === "string") {
    out = {
      url: `data:${src.media_type || "text/plain"};base64,${bytesToBase64(new TextEncoder().encode(src.data))}`,
      source_type: "text",
    };
  } else {
    out = { url: "data:;base64,", source: src };
  }
  const fields: Record<string, any> = {};
  for (const k of ANTHROPIC_DOCUMENT_FIELDS) if (block[k] !== undefined) fields[k] = block[k];
  if (Object.keys(fields).length > 0) out.document = fields;
  return out;
}

// OpenAI image_url -> Anthropic media block, or null when Anthropic has no block for that media:
// a carried document source or text document is rebuilt as a document block with its fields;
// application/pdf -> document block (base64 or url source); image/* (or unknown) -> image block.
function anthropicMediaBlock(imageUrl: any): any {
  const url: string = imageUrl.url;
  const m = /^data:([^;,]*);base64,(.*)$/s.exec(url);
  const mediaType: string | undefined =
    (m && m[1]) || (typeof imageUrl.mime_type === "string" ? imageUrl.mime_type : undefined);
  const fields = imageUrl.document && typeof imageUrl.document === "object" ? imageUrl.document : {};
  if (imageUrl.source && typeof imageUrl.source === "object") {
    return { type: "document", source: imageUrl.source, ...fields };
  }
  if (imageUrl.source_type === "text" && m) {
    return { type: "document", source: { type: "text", media_type: "text/plain", data: base64ToText(m[2]) }, ...fields };
  }
  if (mediaType === "application/pdf") {
    const source = m
      ? { type: "base64", media_type: "application/pdf", data: m[2] }
      : { type: "url", url };
    return { type: "document", source, ...fields };
  }
  if (mediaType === undefined || mediaType.startsWith("image/")) return openAIImageBlock(url);
  return null;
}

export function anthropicToOpenAI(messages: any[]): OpenAIMessage[] {
  const result: OpenAIMessage[] = [];

  for (const msg of messages) {
    if (msg.role === "user") {
      if (typeof msg.content === "string") {
        result.push({ role: "user", content: msg.content });
        continue;
      }
      if (Array.isArray(msg.content)) {
        const toolResults = msg.content.filter((b: any) => b.type === "tool_result");
        const hasMedia = msg.content.some((b: any) => b.type === "image" || b.type === "document");

        if (hasMedia) {
          const parts = msg.content
            .filter((b: any) => b.type === "text" || b.type === "image" || b.type === "document")
            .map((b: any) => {
              if (b.type === "text") return { type: "text" as const, text: b.text };
              const imageUrl = anthropicMediaImageUrl(b);
              return imageUrl ? { type: "image_url" as const, image_url: imageUrl } : null;
            })
            .filter((p: any): p is NonNullable<typeof p> => p !== null);

          if (parts.length > 0) {
            result.push({ role: "user", content: parts });
          }
        } else {
          const textBlocks = msg.content.filter((b: any) => b.type === "text");
          if (textBlocks.length > 0) {
            result.push({
              role: "user",
              content: textBlocks.map((b: any) => b.text).join("\n"),
            });
          }
        }
        for (const tr of toolResults) {
          const content = typeof tr.content === "string"
            ? tr.content
            : Array.isArray(tr.content)
              ? tr.content.map((b: any) => b.text ?? JSON.stringify(b)).join("\n")
              : JSON.stringify(tr.content);
          result.push({
            role: "tool",
            content,
            tool_call_id: tr.tool_use_id,
          });
        }
      }
      continue;
    }

    if (msg.role === "assistant") {
      if (typeof msg.content === "string") {
        result.push({ role: "assistant", content: msg.content });
        continue;
      }
      if (Array.isArray(msg.content)) {
        const textBlocks = msg.content.filter((b: any) => b.type === "text");
        const toolUseBlocks = msg.content.filter((b: any) => b.type === "tool_use");
        const hasMedia = msg.content.some((b: any) => b.type === "image" || b.type === "document");

        let content: AssistantMessage["content"];
        if (hasMedia) {
          // Keep generated media as ordered parts (see AssistantMessage.content).
          content = msg.content
            .filter((b: any) => b.type === "text" || b.type === "image" || b.type === "document")
            .map((b: any) => {
              if (b.type === "text") return { type: "text" as const, text: b.text };
              const imageUrl = anthropicMediaImageUrl(b);
              return imageUrl ? { type: "image_url" as const, image_url: imageUrl } : null;
            })
            .filter((p: any): p is NonNullable<typeof p> => p !== null);
        } else {
          content = textBlocks.length > 0 ? textBlocks.map((b: any) => b.text).join("\n") : null;
        }

        const openaiMsg: AssistantMessage = { role: "assistant", content };
        if (toolUseBlocks.length > 0) {
          openaiMsg.tool_calls = toolUseBlocks.map((b: any): ToolCall => ({
            id: b.id,
            type: "function",
            function: {
              name: b.name,
              arguments: typeof b.input === "string" ? b.input : JSON.stringify(b.input),
            },
          }));
        }
        result.push(openaiMsg);
      }
      continue;
    }
  }

  return result;
}

export function openAIToAnthropic(messages: OpenAIMessage[]): any[] {
  const result: any[] = [];

  for (const msg of messages) {
    if (msg.role === "system") {
      // Anthropic system is top-level, but if it appears in messages, convert to user
      result.push({ role: "user", content: msg.content });
      continue;
    }

    if (msg.role === "user") {
      if (typeof msg.content === "string") {
        result.push({ role: "user", content: msg.content });
      } else if (Array.isArray(msg.content)) {
        result.push({
          role: "user",
          content: msg.content.map((p) => {
            if (p.type === "text") return { type: "text", text: p.text };
            if (p.type === "image_url") return anthropicMediaBlock(p.image_url) ?? { type: "text", text: "" };
            return { type: "text", text: "" };
          }),
        });
      }
      continue;
    }

    if (msg.role === "assistant") {
      const blocks: any[] = [];
      if (typeof msg.content === "string") {
        if (msg.content) blocks.push({ type: "text", text: msg.content });
      } else if (Array.isArray(msg.content)) {
        for (const g of groupAssistantParts(msg.content)) {
          if ("text" in g) blocks.push({ type: "text", text: g.text });
          else {
            const block = anthropicMediaBlock(g.image_url);
            if (block) blocks.push(block);
          }
        }
      }
      if (msg.tool_calls) {
        for (const tc of msg.tool_calls) {
          blocks.push({
            type: "tool_use",
            id: tc.id,
            name: tc.function.name,
            input: JSON.parse(tc.function.arguments),
          });
        }
      }
      result.push({
        role: "assistant",
        content: blocks.length === 1 && blocks[0].type === "text" ? blocks[0].text : blocks,
      });
      continue;
    }

    if (msg.role === "tool") {
      result.push({
        role: "user",
        content: [
          { type: "tool_result", tool_use_id: msg.tool_call_id, content: msg.content },
        ],
      });
      continue;
    }
  }

  return result;
}

// ============================================================
// Vercel AI SDK → OpenAI
// ============================================================

function bytesToBase64(bytes: Uint8Array): string {
  if (typeof Buffer !== "undefined") return Buffer.from(bytes).toString("base64");
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

function parseUrl(value: string): URL | null {
  try {
    return new URL(value);
  } catch {
    return null;
  }
}

type VercelMediaImageUrl = {
  url: string;
  mime_type?: string;
  part?: "file";
  filename?: string;
  // AI SDK 7 / LanguageModelV4 tagged file data: the tag the input used, so the reverse
  // conversion restores the same shape; absent for the bare AI SDK 6 forms.
  data_tag?: "data" | "url" | "text" | "reference";
  // A provider-managed file reference, carried verbatim (it has no bytes or url to convert).
  reference?: Record<string, string>;
  providerOptions?: Record<string, unknown>;
};

function base64ToText(b64: string): string {
  if (typeof Buffer !== "undefined") return Buffer.from(b64, "base64").toString("utf8");
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

// A bare AI SDK 6 provider reference: a plain string-valued record with no `type`.
function isProviderReference(v: any): boolean {
  return (
    !!v &&
    typeof v === "object" &&
    !Array.isArray(v) &&
    !(v instanceof Uint8Array) &&
    !(v instanceof ArrayBuffer) &&
    !(v instanceof URL) &&
    v.type === undefined &&
    Object.values(v).every((x) => typeof x === "string")
  );
}

// Vercel `image` / `file` part -> OpenAI image_url object, or null if the data is unconvertible.
// Accepts the bare AI SDK 6 forms (bytes, base64, data URL, URL, provider reference) and the
// AI SDK 7 / LanguageModelV4 tagged forms ({ type: "data" | "url" | "text" | "reference" }).
// Bytes, base64 and text travel as a data: URI, which carries the media type; URLs stay URLs
// with the media type on a private `mime_type` key; references are carried verbatim on
// `reference`. `part: "file"`, `filename` and `data_tag` are carried so the reverse conversion
// rebuilds the right part in the same shape. The proxy passes non-text parts through unchanged.
function vercelMediaImageUrl(p: any): VercelMediaImageUrl | null {
  let data = p.type === "file" ? p.data : p.image;
  const mediaType: string | undefined = typeof p.mediaType === "string" ? p.mediaType : p.mimeType;
  const out: VercelMediaImageUrl = { url: "" };
  if (p.type === "file") out.part = "file";
  if (typeof p.filename === "string") out.filename = p.filename;
  if (p.providerOptions && typeof p.providerOptions === "object") out.providerOptions = p.providerOptions;

  if (data && typeof data === "object" && typeof data.type === "string") {
    if (data.type === "data") {
      out.data_tag = "data";
      data = data.data;
    } else if (data.type === "url") {
      out.data_tag = "url";
      data = data.url;
    } else if (data.type === "text" && typeof data.text === "string") {
      out.data_tag = "text";
      out.url = `data:${mediaType ?? "text/plain"};base64,${bytesToBase64(new TextEncoder().encode(data.text))}`;
      return out;
    } else if (data.type === "reference" && data.reference && typeof data.reference === "object") {
      out.data_tag = "reference";
      out.reference = data.reference;
      out.url = `data:${mediaType ?? ""};base64,`;
      return out;
    } else {
      return null;
    }
  } else if (isProviderReference(data)) {
    out.reference = data;
    out.url = `data:${mediaType ?? ""};base64,`;
    return out;
  }

  let carryType = false;
  if (data instanceof Uint8Array || data instanceof ArrayBuffer) {
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    out.url = `data:${mediaType ?? ""};base64,${bytesToBase64(bytes)}`;
  } else if (data instanceof URL) {
    out.url = data.toString();
    carryType = true;
  } else if (typeof data === "string") {
    if (data.startsWith("data:")) out.url = data;
    else if (parseUrl(data)) {
      out.url = data;
      carryType = true;
    } else out.url = `data:${mediaType ?? ""};base64,${data}`;
  } else {
    return null;
  }
  if (carryType && mediaType) out.mime_type = mediaType;
  return out;
}

// OpenAI image_url -> Vercel `image` or `file` part, in the shape the forward conversion saw
// (bare, or LanguageModelV4-tagged when `data_tag` is carried). A data: URI yields base64 data
// plus its media type; an http(s) url yields a URL object; anything else stays a string; a
// carried provider reference comes back verbatim. Never throws.
function vercelMediaPart(imageUrl: any): any {
  const url: string = imageUrl.url;
  const tag: string | undefined = typeof imageUrl.data_tag === "string" ? imageUrl.data_tag : undefined;
  const m = /^data:([^;,]*);base64,(.*)$/s.exec(url);
  let mediaType: string | undefined = typeof imageUrl.mime_type === "string" ? imageUrl.mime_type : undefined;
  if (m && m[1]) mediaType = m[1];
  let data: any;
  if (imageUrl.reference && typeof imageUrl.reference === "object") {
    data = tag === "reference" ? { type: "reference", reference: imageUrl.reference } : imageUrl.reference;
  } else if (m) {
    data = m[2];
    if (tag === "data") data = { type: "data", data: m[2] };
    else if (tag === "text") data = { type: "text", text: base64ToText(m[2]) };
  } else {
    const parsed = parseUrl(url);
    data = parsed ?? url;
    if (tag === "url") data = { type: "url", url: parsed ?? url };
  }
  const isFile = imageUrl.part === "file" || (mediaType !== undefined && !mediaType.startsWith("image/"));
  let part: any;
  if (isFile) {
    part = { type: "file", mediaType: mediaType ?? "application/octet-stream", data };
    if (typeof imageUrl.filename === "string") part.filename = imageUrl.filename;
  } else {
    part = { type: "image", image: data };
    if (mediaType) part.mediaType = mediaType;
  }
  return withProviderOptions(part, imageUrl);
}

// Copy the AI SDK's `providerOptions` from a message or part onto its OpenAI counterpart. The
// key has no OpenAI meaning; the proxy copies messages with their extra keys and passes unknown
// content parts through, so the reverse conversion hands it back exactly as it arrived.
function withProviderOptions<T extends object>(target: T, source: any): T {
  if (source && typeof source === "object" && source.providerOptions && typeof source.providerOptions === "object") {
    (target as any).providerOptions = source.providerOptions;
  }
  return target;
}

// Assistant content parts for the Anthropic / Gemini reverse converters. A text-only array
// collapses to one text joined with "\n" (the forward converters join text-only turns the same
// way); an array carrying media keeps every part separate, because the forward converters keep
// the exact parts in that case and a round trip must not add or move characters.
function groupAssistantParts(parts: ContentPart[]): Array<{ text: string } | { image_url: any }> {
  const hasMedia = parts.some((p) => p.type === "image_url");
  if (!hasMedia) {
    const text = parts.filter((p) => p.type === "text").map((p) => (p as any).text).join("\n");
    return text ? [{ text }] : [];
  }
  const out: Array<{ text: string } | { image_url: any }> = [];
  for (const p of parts) {
    if (p.type === "text") out.push({ text: p.text });
    else if (p.type === "image_url") out.push({ image_url: p.image_url });
  }
  return out;
}

export function vercelToOpenAI(messages: any[]): OpenAIMessage[] {
  const result: OpenAIMessage[] = [];

  for (const msg of messages) {
    if (msg.role === "system") {
      result.push(withProviderOptions(
        { role: "system", content: typeof msg.content === "string" ? msg.content : String(msg.content) },
        msg,
      ));
      continue;
    }

    if (msg.role === "user") {
      if (typeof msg.content === "string") {
        result.push(withProviderOptions({ role: "user", content: msg.content }, msg));
        continue;
      }
      const parts = Array.isArray(msg.content) ? msg.content : [];
      const textParts = parts.filter((p: any) => p.type === "text");
      const mediaParts = parts.filter((p: any) => p.type === "image" || p.type === "file");
      // Text-only turns collapse to a string unless a text part carries providerOptions.
      const plainText = mediaParts.length === 0 && textParts.length > 0 && textParts.every((p: any) => !p.providerOptions);

      if (plainText) {
        result.push(withProviderOptions({ role: "user", content: textParts.map((p: any) => p.text).join("") }, msg));
      } else {
        const openaiParts = parts
          .filter((p: any) => p.type === "text" || p.type === "image" || p.type === "file")
          .map((p: any) => {
            if (p.type === "text") return withProviderOptions({ type: "text" as const, text: p.text }, p);
            const imageUrl = vercelMediaImageUrl(p);
            return imageUrl ? { type: "image_url" as const, image_url: imageUrl } : null;
          })
          .filter((p: any): p is NonNullable<typeof p> => p !== null);
        result.push(withProviderOptions({ role: "user", content: openaiParts }, msg));
      }
      continue;
    }

    if (msg.role === "assistant") {
      if (typeof msg.content === "string") {
        result.push(withProviderOptions({ role: "assistant", content: msg.content }, msg));
        continue;
      }
      const parts = Array.isArray(msg.content) ? msg.content : [];
      const textParts = parts.filter((p: any) => p.type === "text");
      // Anything other than text and tool calls keeps its place in the content array: files
      // as image_url carriers; reasoning, reasoning-file, custom and provider-executed
      // tool-result parts verbatim. So does a turn whose text follows a tool call, since a
      // string cannot say which came first. Text-only content otherwise collapses to a
      // string unless a text part carries providerOptions.
      const keepParts =
        parts.some((p: any) => p.type !== "text" && p.type !== "tool-call") ||
        textParts.some((p: any) => p.providerOptions) ||
        parts.some((p: any, i: number) => p.type === "text" && parts.slice(0, i).some((q: any) => q.type === "tool-call"));

      const content: any[] = [];
      const toolCalls: ToolCall[] = [];
      for (const p of parts) {
        if (p.type === "tool-call") {
          const tc: ToolCall = {
            id: p.toolCallId,
            type: "function",
            // AI SDK v6 uses `input`, earlier versions used `args`
            function: { name: p.toolName, arguments: JSON.stringify(p.input ?? p.args) },
          };
          if (p.providerExecuted !== undefined) tc.providerExecuted = p.providerExecuted;
          // OpenAI lists tool calls apart from the content, so each one carries how many
          // content parts preceded it; openAIToVercel puts it back there.
          if (keepParts) (tc as any).position = content.length;
          toolCalls.push(withProviderOptions(tc, p));
        } else if (p.type === "text") {
          content.push(withProviderOptions({ type: "text", text: p.text }, p));
        } else if (p.type === "file") {
          const imageUrl = vercelMediaImageUrl(p);
          if (imageUrl) content.push({ type: "image_url", image_url: imageUrl });
        } else {
          content.push(p);
        }
      }
      const openaiMsg: AssistantMessage = withProviderOptions({
        role: "assistant",
        content: keepParts ? content : textParts.length > 0 ? textParts.map((p: any) => p.text).join("") : null,
      }, msg);
      if (toolCalls.length > 0) openaiMsg.tool_calls = toolCalls;
      result.push(openaiMsg);
      continue;
    }

    if (msg.role === "tool") {
      const parts = Array.isArray(msg.content) ? msg.content : [];
      for (const part of parts) {
        let toolMsg: ToolMessage;
        if (part.type === "tool-result") {
          const output = part.output;
          if (output && typeof output === "object" && typeof output.type === "string") {
            // AI SDK v6+: `output` is { type, value?, reason?, providerOptions? }. The value goes
            // out as the tool message content so the proxy compresses it; a `content` output
            // keeps its member list (text members compress as fragments of one tool result,
            // file and custom members pass through). The rest of the output rides on `output`
            // and brings the kind, the denial reason and the output's providerOptions back.
            const { value, ...rest } = output;
            const content =
              rest.type === "content" && Array.isArray(value) ? value
              : rest.type === "json" || rest.type === "error-json" ? JSON.stringify(value ?? null)
              : typeof value === "string" ? value
              : value === undefined ? ""
              : JSON.stringify(value);
            toolMsg = withProviderOptions({ role: "tool", content, tool_call_id: part.toolCallId, output: rest }, part);
          } else {
            // A bare `output` value, or the pre-v6 `result` field.
            const raw = output !== undefined ? output : part.result;
            const contentStr = raw === undefined ? "" : typeof raw === "string" ? raw : JSON.stringify(raw);
            toolMsg = withProviderOptions({ role: "tool", content: contentStr, tool_call_id: part.toolCallId }, part);
          }
        } else {
          // tool-approval-response (or any other AI SDK tool part): no OpenAI equivalent,
          // carried verbatim on `part` and restored as-is.
          toolMsg = { role: "tool", content: "", tool_call_id: part.toolCallId ?? part.approvalId ?? "" };
          (toolMsg as any).part = part;
        }
        // One OpenAI tool message is one tool-result part, so the part's providerOptions
        // take the `providerOptions` key and the message's go under `messageProviderOptions`
        // on the last part only: the AI SDK's Anthropic provider applies message-level
        // options (a cache breakpoint) to a message's last part, and a copy on every split
        // message would multiply them.
        if (part === parts[parts.length - 1] && msg.providerOptions && typeof msg.providerOptions === "object") {
          (toolMsg as any).messageProviderOptions = msg.providerOptions;
        }
        result.push(toolMsg);
      }
      continue;
    }
  }

  return result;
}

export function openAIToVercel(messages: OpenAIMessage[]): any[] {
  const result: any[] = [];
  // tool_call id -> function name, so tool-result parts carry the name the AI SDK expects.
  const toolNames = new Map<string, string>();

  for (const msg of messages) {
    if (msg.role === "system") {
      result.push(withProviderOptions({ role: "system", content: msg.content }, msg));
      continue;
    }

    if (msg.role === "user") {
      if (typeof msg.content === "string") {
        result.push(withProviderOptions({ role: "user", content: [{ type: "text", text: msg.content }] }, msg));
      } else if (Array.isArray(msg.content)) {
        const parts = msg.content.map((p) => {
          if (p.type === "text") return withProviderOptions({ type: "text", text: p.text }, p);
          if (p.type === "image_url") return vercelMediaPart(p.image_url);
          return p;
        });
        result.push(withProviderOptions({ role: "user", content: parts }, msg));
      }
      continue;
    }

    if (msg.role === "assistant") {
      const parts: any[] = [];
      if (typeof msg.content === "string") {
        if (msg.content) parts.push({ type: "text", text: msg.content });
      } else if (Array.isArray(msg.content)) {
        for (const p of msg.content) {
          if (p.type === "text") parts.push(withProviderOptions({ type: "text", text: p.text }, p));
          else if (p.type === "image_url") parts.push(vercelMediaPart(p.image_url));
          else parts.push(p); // reasoning and other AI SDK parts, carried verbatim
        }
      }
      if (msg.tool_calls) {
        // A tool call vercelToOpenAI took out of the content array carries `position`, the
        // number of content parts that preceded it, and goes back there; others go last.
        let inserted = 0;
        for (const tc of msg.tool_calls) {
          toolNames.set(tc.id, tc.function.name);
          let input: any;
          try { input = JSON.parse(tc.function.arguments); } catch { input = tc.function.arguments ?? {}; }
          const part: any = {
            type: "tool-call",
            toolCallId: tc.id,
            toolName: tc.function.name,
            input, // AI SDK v6 uses `input`, not `args`
          };
          if (tc.providerExecuted !== undefined) part.providerExecuted = tc.providerExecuted;
          withProviderOptions(part, tc);
          const at = (tc as any).position;
          if (typeof at === "number") parts.splice(at + inserted++, 0, part);
          else parts.push(part);
        }
      }
      result.push(withProviderOptions({ role: "assistant", content: parts }, msg));
      continue;
    }

    if (msg.role === "tool") {
      const carried = (msg as any).part;
      let part: any;
      if (carried && typeof carried === "object") {
        part = carried;
      } else {
        const body: any = msg.content;
        const kind = msg.output;
        let output: any;
        if (kind && typeof kind === "object" && typeof kind.type === "string") {
          const { type, ...meta } = kind;
          if (type === "execution-denied") output = { type, ...meta };
          else if (type === "content") output = { type, value: Array.isArray(body) ? body : [{ type: "text", text: String(body ?? "") }], ...meta };
          else if (type === "json" || type === "error-json") {
            // A JSON body the proxy rewrote into prose comes back as the kind's text twin.
            try { output = { type, value: JSON.parse(body), ...meta }; }
            catch { output = { type: type === "json" ? "text" : "error-text", value: body, ...meta }; }
          } else output = { type, value: typeof body === "string" ? body : JSON.stringify(body), ...meta };
        } else {
          // No carrier (an OpenAI-native tool message): guess the kind from the body.
          const text = typeof body === "string" ? body : JSON.stringify(body);
          let parsed: any;
          try { parsed = JSON.parse(text); } catch { parsed = text; }
          output = typeof parsed === "string" ? { type: "text", value: parsed } : { type: "json", value: parsed };
        }
        part = withProviderOptions({
          type: "tool-result",
          toolCallId: msg.tool_call_id,
          toolName: toolNames.get(msg.tool_call_id) ?? "unknown",
          output,
        }, msg);
      }
      const toolMsg: any = { role: "tool", content: [part] };
      const messageOptions = (msg as any).messageProviderOptions;
      if (messageOptions && typeof messageOptions === "object") toolMsg.providerOptions = messageOptions;
      result.push(toolMsg);
      continue;
    }
  }

  return result;
}

// ============================================================
// Google Gemini → OpenAI
// ============================================================

// Gemini inlineData / fileData part -> OpenAI image_url object, or null if unconvertible.
// inlineData travels as a data: URI (MIME type included). fileData keeps its MIME type on a
// private `mime_type` key so the reverse conversion can rebuild the complete
// { mimeType, fileUri } that @google/generative-ai requires; the proxy passes non-text
// parts through unchanged, so the key survives /v1/compress.
function geminiMediaImageUrl(part: any): { url: string; mime_type?: string } | null {
  const blob = part.inlineData;
  if (blob && typeof blob === "object" && blob.mimeType && blob.data) {
    return { url: `data:${blob.mimeType};base64,${blob.data}` };
  }
  const file = part.fileData;
  if (file && typeof file === "object" && typeof file.fileUri === "string") {
    return typeof file.mimeType === "string"
      ? { url: file.fileUri, mime_type: file.mimeType }
      : { url: file.fileUri };
  }
  return null;
}

const MIME_BY_EXTENSION: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  gif: "image/gif",
  webp: "image/webp",
  pdf: "application/pdf",
};

// Private key carrying what the OpenAI shape has no slot for. It rides on the OpenAI message,
// the content block or the tool call, exactly where the part that owned it lands — the proxy
// copies messages and content blocks with their extra keys and never rewrites tool calls, so
// the values come back from /v1/compress as they went in. The bag holds:
//   part         every field of a part beside its data field (`thought`, `thoughtSignature`,
//                `videoMetadata`, `mediaProcessing`, `partMetadata`, ...)
//   media        every field of an inlineData / fileData object beside the ones its image_url
//                holds (`displayName`, ...)
//   call         every field of a functionCall / functionResponse the tool call or tool
//                message cannot hold (`id`, a response's `name`, `willContinue`, ...)
//   position     on a tool call or tool message: how many content parts preceded the
//                functionCall / functionResponse in its turn
//   sameTurn     on a message: it continues the Gemini turn of the message before it
//   texts        on a message whose content is text parts joined into one string: for each
//                part its length, or `{ length, part }` when the part had other fields
//   untranslated on the first message of a turn: the turn's content parts of a kind the
//                converter does not translate, each with its index among the content parts
//   carrier      on a carrier message (below): where each of its blocks belongs in the turn
// Gemini's own field names live only under `part`, `media`, `call` and the parts in
// `untranslated`, so they cannot collide with the keys the converter adds. Restoring all of
// it matters: Gemini 3 answers a function-call turn whose first functionCall lost its
// `thoughtSignature` with a 400 (issue #4770), and a turn has to come back as one turn with
// its parts in the order they were sent.
//
// The proxy reads a conversation by message: it scans the latest user message for intent,
// counts messages for its frozen prefix and for its recent windows, protects a tool's output
// by the name and shape of its tool message, and prices each message. So a message this
// converter has always sent is never changed, and none is added where it can be avoided. A
// turn's content is one message, its text parts joined when nothing else is in it, and each
// functionResponse is a tool message after it holding the JSON string it always held. What
// that shape loses (the order and boundaries of the parts, the parts of other kinds) rides
// in the bag. The one thing that needs a message of its own is a functionResponse's
// attachments, because the proxy has to price them: they travel in a carrier, a tool message
// of content blocks sent ahead of the turn's own messages, which therefore keep their
// distance from the end of the conversation. A user turn that would otherwise send nothing
// (it holds only parts of other kinds) sends a carrier too.
const GEMINI_EXTRAS_KEY = "_headroomGemini";

// The part kinds the converter translates. A part of any other kind — executableCode,
// codeExecutionResult, a server-side toolCall / toolResponse, media it cannot address, or one
// added after this was written — is carried verbatim as a `gemini_part` block.
const TRANSLATED_PART_KINDS = new Set(["text", "inlineData", "fileData", "functionCall", "functionResponse"]);

function definedEntries(source: any, keep: (key: string) => boolean): Record<string, any> | undefined {
  const out: Record<string, any> = {};
  for (const [key, value] of Object.entries(source)) if (keep(key) && value !== undefined) out[key] = value;
  return Object.keys(out).length > 0 ? out : undefined;
}

function geminiPartExtras(part: any): Record<string, any> | undefined {
  const rest = definedEntries(part, (key) => !TRANSLATED_PART_KINDS.has(key));
  return rest ? { part: rest } : undefined;
}

// The fields of a functionCall (beside `name` / `args`) or functionResponse (beside `response`)
// with no OpenAI slot. The response's `name` is among them: its id replaces it in `tool_call_id`.
function geminiCallExtras(call: any, translated: string[]): Record<string, any> | undefined {
  const rest = definedEntries(call, (key) => !translated.includes(key));
  return rest ? { call: rest } : undefined;
}

function withGeminiExtras<T extends object>(target: T, extras: Record<string, any> | undefined): T {
  if (extras) (target as any)[GEMINI_EXTRAS_KEY] = extras;
  return target;
}

// The carried bag, with `part`, `media` and `call` always present.
function geminiExtras(source: any): {
  part: Record<string, any>;
  media: Record<string, any>;
  call: Record<string, any>;
  position?: number;
  sameTurn?: boolean;
  texts?: unknown;
  untranslated?: unknown;
  carrier?: unknown;
} {
  const record = (value: any) => (value && typeof value === "object" ? value : {});
  const bag = record(source?.[GEMINI_EXTRAS_KEY]);
  return { ...bag, part: record(bag.part), media: record(bag.media), call: record(bag.call) };
}

// Merge the extra bags of one source part, dropping the entry entirely when empty so plain
// turns stay byte-identical to what they were before this key existed.
function mergeGeminiExtras(...parts: (Record<string, any> | undefined)[]): Record<string, any> | undefined {
  const merged = Object.assign({}, ...parts);
  return Object.keys(merged).length > 0 ? merged : undefined;
}

// One OpenAI content block for a Gemini part that is not a functionCall / functionResponse:
// a text block, an image_url block, or the part itself on a `gemini_part` block.
function geminiPartToBlock(p: any): any {
  if (p.text !== undefined) return withGeminiExtras({ type: "text" as const, text: p.text }, geminiPartExtras(p));
  const imageUrl = geminiMediaImageUrl(p);
  if (!imageUrl) return { type: "gemini_part" as const, part: p };
  // The image_url holds the media object's MIME type and its data or URI; the rest rides along.
  const media = definedEntries(
    imageUrl.url.startsWith("data:") && p.inlineData?.data ? p.inlineData : p.fileData,
    (key) => key !== "mimeType" && key !== "data" && key !== "fileUri",
  );
  return withGeminiExtras(
    { type: "image_url" as const, image_url: imageUrl },
    mergeGeminiExtras(geminiPartExtras(p), media ? { media } : undefined),
  );
}

const isPlainTextBlock = (b: any) => b.type === "text" && !(GEMINI_EXTRAS_KEY in b);

// The `texts` entry for text parts sent as one joined string: the length of each, with the
// fields a part had beside its text. `mixed` says the turn holds something else too (a
// function call or response, a carried part) whose place among the text parts has to be
// restorable. A turn that is nothing but plain text keeps no private key, as before, unless
// the string is empty: empty content on an OpenAI message also means "no text", so only the
// record says that a part was there.
function joinedTextRecord(texts: any[], mixed: boolean): Record<string, any> | undefined {
  const empty = texts.length === 1 && texts[0].text === "";
  if (texts.every(isPlainTextBlock) && !(mixed && texts.length > 1) && !empty) return undefined;
  return {
    texts: texts.map((b) =>
      isPlainTextBlock(b) ? b.text.length : { length: b.text.length, part: geminiExtras(b).part },
    ),
  };
}

// The text parts a joined string stood for. The lengths only fit the string that was sent, so
// a string the proxy rewrote comes back as the one part it is.
function splitJoinedText(text: string, texts: unknown): any[] {
  const entries: Array<{ length: number; part?: Record<string, any> }> = Array.isArray(texts)
    ? texts.map((entry) => (typeof entry === "number" ? { length: entry } : entry))
    : [];
  const whole = [{ text, ...(entries.length === 1 ? entries[0]?.part : undefined) }];
  if (entries.length === 0 || !entries.every((e) => e && Number.isInteger(e.length) && e.length >= 0)) return whole;
  const parts: any[] = [];
  let at = 0;
  for (const [i, entry] of entries.entries()) {
    if (i > 0 && text[at++] !== "\n") return whole;
    parts.push({ text: text.slice(at, at + entry.length), ...entry.part });
    at += entry.length;
  }
  return at === text.length ? parts : whole;
}

// The OpenAI blocks the reverse conversion rebuilds Gemini parts from.
function isGeminiBlock(p: ContentPart): boolean {
  return p.type === "text" || p.type === "image_url" || p.type === "gemini_part";
}

// Rebuild one Gemini part from an OpenAI block: a carried part verbatim, else the text or media
// part with its extras.
function geminiPartFromBlock(block: any): any {
  if (block.type === "gemini_part") return block.part;
  const extras = geminiExtras(block);
  if (block.type !== "image_url") return { text: block.text, ...extras.part };
  const part = geminiMediaPart(block.image_url);
  Object.assign(part.inlineData ?? part.fileData, extras.media);
  return Object.assign(part, extras.part);
}

// OpenAI image_url -> Gemini part. data: URIs become inlineData. Other urls become fileData
// with the carried MIME type, else one inferred from a common extension, else fileUri only.
function geminiMediaPart(imageUrl: { url: string; mime_type?: string }): any {
  const m = /^data:([^;,]+);base64,(.*)$/s.exec(imageUrl.url);
  if (m) return { inlineData: { mimeType: m[1], data: m[2] } };
  const ext = /\.([a-z0-9]+)(?:[?#]|$)/i.exec(imageUrl.url)?.[1]?.toLowerCase();
  const mimeType = imageUrl.mime_type ?? (ext ? MIME_BY_EXTENSION[ext] : undefined);
  return { fileData: mimeType ? { mimeType, fileUri: imageUrl.url } : { fileUri: imageUrl.url } };
}

export function geminiToOpenAI(messages: any[]): OpenAIMessage[] {
  const result: OpenAIMessage[] = [];

  // A functionResponse usually echoes its functionCall's `id`, but the field is optional.
  // When it is missing, pair the response with the call it answers by name, so the two
  // OpenAI ids still match and the turn keeps whatever per-call handling the proxy applies.
  const pendingCallIds = new Map<string, string[]>();
  // The id of every call sent so far, stated or generated. A carrier's id is none of them.
  const callIds = new Set<string>();

  for (const [turnIndex, msg] of messages.entries()) {
    const role = msg.role === "model" ? "assistant" : "user";
    const parts: any[] = msg.parts ?? [];
    const first = result.length;

    // The turn's content parts in order, which of them the converter does not translate, and
    // its asides (functionCalls in a model turn, functionResponses in a user turn), each with
    // the number of content parts before it.
    const content: any[] = [];
    const carried: number[] = [];
    const asides: Array<{ p: any; position: number }> = [];
    for (const p of parts) {
      if (role === "user" ? p.functionResponse : p.functionCall) {
        asides.push({ p, position: content.length });
      } else if (!p.functionCall && !p.functionResponse) {
        const block = geminiPartToBlock(p);
        if (block.type === "gemini_part") carried.push(content.length);
        content.push(block);
      }
    }
    // OpenAI lists a turn's calls and responses apart from its content. One that sat before a
    // content part carries its `position` so the reverse conversion puts it back there.
    const interleaved = asides.some((a) => a.position < content.length);

    // The content message exactly as this converter has always sent it: one block per part
    // when the turn holds media or a text part that is a thought or signed, else the text
    // parts joined into a string. The parts it does not translate are not in it.
    const visible = content.filter((b) => b.type !== "gemini_part");
    const texts = visible.filter((b) => b.type === "text");
    const asBlocks =
      parts.some((p) => p.inlineData || p.fileData) ||
      parts.some((p) => p.text !== undefined && (p.thought === true || p.thoughtSignature !== undefined));
    const body: string | any[] | null = asBlocks
      ? visible
      : texts.length > 0 ? texts.map((b) => b.text).join("\n") : null;
    // Blocks that are all plain text only arise beside media the converter could not address;
    // their count rides along so the reverse conversion does not take them for one text, nor
    // a single empty one for none.
    const plainTexts = visible.length > 0 && visible.every(isPlainTextBlock);
    const record = asBlocks
      ? (plainTexts && (visible.length > 1 || visible[0].text === "") ? { texts: visible.map((b) => b.text.length) } : undefined)
      : joinedTextRecord(texts, asides.length > 0 || carried.length > 0);

    // The parts the converter does not translate, for the bag of the turn's first message.
    const untranslated = carried.map((index) => ({ index, part: content[index].part }));
    const own: OpenAIMessage[] = [];
    // A carrier's blocks, and where each belongs: a content index, or the response it is an
    // attachment of.
    const extra: any[] = [];
    const destinations: Array<number | { response: number }> = [];

    if (role === "assistant") {
      const openaiMsg: AssistantMessage = withGeminiExtras({ role: "assistant", content: body }, record);
      if (asides.length > 0) {
        openaiMsg.tool_calls = asides.map(({ p, position }): ToolCall => {
          const id = p.functionCall.id ?? `gemini_${p.functionCall.name}`;
          callIds.add(id);
          const pending = pendingCallIds.get(p.functionCall.name) ?? [];
          pending.push(id);
          pendingCallIds.set(p.functionCall.name, pending);
          return withGeminiExtras({
            id,
            type: "function" as const,
            function: {
              name: p.functionCall.name,
              // `args` is optional in the Gemini API; OpenAI requires an object.
              arguments: JSON.stringify(p.functionCall.args ?? {}),
            },
          }, mergeGeminiExtras(
            geminiPartExtras(p),
            geminiCallExtras(p.functionCall, ["name", "args"]),
            interleaved ? { position } : undefined,
          ));
        });
      }
      own.push(openaiMsg);
    } else {
      if (asBlocks ? visible.length > 0 : texts.length > 0) {
        own.push(withGeminiExtras({ role: "user", content: body as string | any[] }, record));
      }
      asides.forEach(({ p, position }, k) => {
        const call = p.functionResponse;
        // The response may omit its id; fall back to the call of the same name that is
        // still unanswered, so both sides of the round trip agree on one id.
        const pending = pendingCallIds.get(call.name);
        let id = call.id;
        if (id === undefined) {
          id = pending?.shift() ?? `gemini_${call.name}`;
        } else if (pending) {
          // An explicitly answered call must not be picked later by an id-less response.
          const index = pending.indexOf(id);
          if (index >= 0) pending.splice(index, 1);
        }
        // A response's attachments (`parts`: a tool's image or file output) go to the carrier.
        const attachments: any[] = Array.isArray(call.parts) ? call.parts : [];
        // Media is sent as media, to be priced as such. Anything else is carried as it is:
        // a carrier holds no text for the proxy to rewrite.
        for (const part of attachments) {
          const block = geminiPartToBlock(part);
          extra.push(block.type === "image_url" ? block : { type: "gemini_part", part });
          destinations.push({ response: k });
        }
        own.push(withGeminiExtras({
          role: "tool",
          content: JSON.stringify(call.response),
          tool_call_id: id,
        }, mergeGeminiExtras(
          geminiPartExtras(p),
          geminiCallExtras(call, attachments.length > 0 ? ["response", "parts"] : ["response"]),
          interleaved ? { position } : undefined,
        )));
      });
    }

    if (own.length > 0 && untranslated.length > 0) {
      withGeminiExtras(own[0], { ...(own[0] as any)[GEMINI_EXTRAS_KEY], untranslated });
    } else if (untranslated.length > 0) {
      // Nothing of the turn's own to hang them on: they are the carrier's blocks.
      extra.unshift(...carried.map((i) => content[i]));
      destinations.unshift(...carried);
    }
    // The carrier goes ahead of the turn's own messages, which so keep their distance from the
    // end of the conversation. It is a tool message, never the latest user message, and holds
    // blocks only, so there is nothing in it for the proxy to rewrite. The proxy knows it as
    // a tool message that answers no call made before it, so its id is one no call so far
    // has: a function named `carried_4` is sent as `gemini_carried_4`, and a call can state
    // any id. A later call cannot be known here, and the proxy does not let it claim this.
    if (extra.length > 0) {
      let id = `gemini_carried_${turnIndex}`;
      for (let n = 1; callIds.has(id); n++) id = `gemini_carried_${turnIndex}_${n}`;
      result.push(withGeminiExtras(
        { role: "tool", content: extra, tool_call_id: id },
        { carrier: destinations },
      ));
    }
    result.push(...own);

    // Every message after the turn's first continues it.
    for (const sibling of result.slice(first + 1)) {
      withGeminiExtras(sibling, { ...(sibling as any)[GEMINI_EXTRAS_KEY], sameTurn: true });
    }
  }

  return result;
}

export function openAIToGemini(messages: OpenAIMessage[]): any[] {
  const result: any[] = [];

  // The turn being rebuilt. geminiToOpenAI sends one Gemini turn as several messages and marks
  // every one after the first `sameTurn`. Their parts are collected here and put together
  // when the turn ends: the content parts, the carried parts at their indexes among them,
  // then each functionCall / functionResponse at its `position`, or last when it has none.
  type Turn = {
    role: "user" | "model";
    content: any[];
    carried: Array<{ index: number; part: any }>;
    asides: Array<{ position?: number; part: any }>;
    attachments: Array<{ response: number; part: any }>;
  };
  let open: Turn | null = null;
  const close = () => {
    const turn = open;
    open = null;
    if (!turn) return;
    // A carrier arrives ahead of the responses its attachments belong to.
    for (const { response, part } of turn.attachments) {
      const answer = turn.asides[response]?.part.functionResponse;
      if (answer) (answer.parts ??= []).push(part);
      else turn.carried.push({ index: Infinity, part });
    }
    const parts = [...turn.content];
    for (const { index, part } of turn.carried.sort((a, b) => a.index - b.index)) {
      parts.splice(Math.min(index, parts.length), 0, part);
    }
    let placed = 0;
    for (const { position, part } of turn.asides) {
      if (typeof position === "number") parts.splice(Math.min(position + placed++, parts.length), 0, part);
      else parts.push(part);
    }
    result.push({ role: turn.role, parts });
  };
  // The turn a message belongs to: the open one when the message continues it, else a new one.
  // The parts it carries for the turn in its bag are taken along.
  const turnOf = (role: Turn["role"], msg: OpenAIMessage): Turn => {
    const { sameTurn, untranslated } = geminiExtras(msg);
    let turn: Turn | null = open;
    if (!turn || turn.role !== role || !sameTurn) {
      close();
      turn = { role, content: [], carried: [], asides: [], attachments: [] };
      open = turn;
    }
    if (Array.isArray(untranslated)) turn.carried.push(...untranslated);
    return turn;
  };
  // A carrier's blocks go where its `carrier` entries say: a number is the block's index among
  // the turn's content parts, `{ response }` the functionResponse it is an attachment of.
  const unload = (turn: Turn, msg: OpenAIMessage): boolean => {
    const { carrier } = geminiExtras(msg);
    if (!Array.isArray(carrier) || !Array.isArray(msg.content)) return false;
    msg.content.forEach((block: any, i: number) => {
      const part = geminiPartFromBlock(block);
      const to = carrier[i];
      if (to && typeof to === "object") turn.attachments.push({ response: to.response, part });
      else turn.carried.push({ index: typeof to === "number" ? to : Infinity, part });
    });
    return true;
  };

  for (const msg of messages) {
    if (msg.role === "system") {
      // Gemini system is top-level; if in messages, convert to user
      close();
      result.push({ role: "user", parts: [{ text: msg.content }] });
      continue;
    }

    if (msg.role === "user") {
      // A message keeps one part per block whenever a block is more than plain text (media,
      // extras such as a `thoughtSignature`) or the count of its text blocks was carried, so
      // nothing is merged into its neighbours. Other text-only content is one joined part, or
      // the parts it was joined from when their lengths were carried.
      const turn = turnOf("user", msg);
      const blocks = Array.isArray(msg.content) ? msg.content.filter(isGeminiBlock) : [];
      const { texts } = geminiExtras(msg);
      if (blocks.some((p) => !isPlainTextBlock(p)) || (blocks.length > 0 && Array.isArray(texts))) {
        turn.content.push(...blocks.map(geminiPartFromBlock));
        continue;
      }
      const text = typeof msg.content === "string"
        ? msg.content
        : blocks.flatMap((p) => (p.type === "text" ? [p.text] : [])).join("\n");
      turn.content.push(...splitJoinedText(text, texts));
      continue;
    }

    if (msg.role === "assistant") {
      const turn = turnOf("model", msg);
      const positioned = msg.tool_calls?.some((tc) => geminiExtras(tc).position !== undefined) ?? false;
      const { texts } = geminiExtras(msg);
      if (typeof msg.content === "string") {
        // Empty content is no text part, unless the record says an empty part was sent.
        if (msg.content || Array.isArray(texts)) turn.content.push(...splitJoinedText(msg.content, texts));
      } else if (Array.isArray(msg.content)) {
        const blocks = msg.content.filter(isGeminiBlock);
        if (positioned || Array.isArray(texts) || blocks.some((p) => p.type === "gemini_part" || GEMINI_EXTRAS_KEY in p)) {
          // Keep each block its own part so a `thought` / `thoughtSignature` on one of them,
          // or a functionCall that sat between them, keeps its neighbours.
          turn.content.push(...blocks.map(geminiPartFromBlock));
        } else {
          for (const g of groupAssistantParts(msg.content)) {
            if ("text" in g) turn.content.push({ text: g.text });
            else turn.content.push(geminiMediaPart(g.image_url));
          }
        }
      }
      for (const tc of msg.tool_calls ?? []) {
        // `arguments` may be missing or malformed; a proxy round-trip drops
        // `undefined`. Keep whatever is there rather than discarding a tool
        // input, matching the Vercel conversion.
        let args: any;
        try { args = JSON.parse(tc.function.arguments ?? "{}"); } catch { args = tc.function.arguments ?? {}; }
        const extras = geminiExtras(tc);
        turn.asides.push({
          position: extras.position,
          part: { functionCall: { ...extras.call, name: tc.function.name, args }, ...extras.part },
        });
      }
      // An assistant message completes its turn.
      close();
      continue;
    }

    if (msg.role === "tool") {
      const turn = turnOf("user", msg);
      if (unload(turn, msg)) continue;
      let response: any;
      const text = typeof msg.content === "string" ? msg.content : JSON.stringify(msg.content);
      try { response = JSON.parse(text); } catch { response = { result: text }; }
      const extras = geminiExtras(msg);
      const name = extras.call.name ?? msg.tool_call_id?.replace(/^gemini_/, "") ?? "unknown";
      // The response's id, willContinue and scheduling come back from the carried bag; a
      // signed functionResponse keeps its `thoughtSignature` on the part.
      turn.asides.push({
        position: extras.position,
        part: { functionResponse: { ...extras.call, name, response }, ...extras.part },
      });
      continue;
    }
  }
  close();

  return result;
}

// ============================================================
// Universal: any format → OpenAI, and OpenAI → original format
// ============================================================

export function toOpenAI(messages: any[], format: MessageFormat = detectFormat(messages)): OpenAIMessage[] {
  switch (format) {
    case "openai": return messages as OpenAIMessage[];
    case "anthropic": return anthropicToOpenAI(messages);
    case "vercel": return vercelToOpenAI(messages);
    case "gemini": return geminiToOpenAI(messages);
  }
}

export function fromOpenAI(messages: OpenAIMessage[], targetFormat: MessageFormat): any[] {
  switch (targetFormat) {
    case "openai": return messages;
    case "anthropic": return openAIToAnthropic(messages);
    case "vercel": return openAIToVercel(messages);
    case "gemini": return openAIToGemini(messages);
  }
}
