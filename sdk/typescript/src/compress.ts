/**
 * Universal compress function with hooks support.
 * Accepts messages in any format: OpenAI, Anthropic, Vercel AI SDK, or Google Gemini.
 */

import { HeadroomClient } from "./client.js";
import type { CompressResult, CompressOptions } from "./types.js";
import type { CompressRequestConfig } from "./types/config.js";
import { detectFormat, toOpenAI, fromOpenAI, type MessageFormat } from "./utils/format.js";
import type { CompressionHooks, CompressContext, CompressEvent } from "./hooks.js";
import { extractUserQuery, countTurns, extractToolCalls } from "./hooks.js";

/**
 * `frozenMessageCount` and `protectRecent` count the caller's messages, and the proxy counts
 * the messages it is sent. A converted conversation is a different number of messages (one
 * Gemini turn or one Vercel tool message can become several), so each count is restated as
 * the number of proxy messages the same leading or trailing caller messages became.
 * Converting a prefix of a conversation yields a prefix of its conversion, so converting the
 * prefix again gives that number exactly. The recent window leaves out attachment carriers,
 * as the proxy does when it counts from the end. `effective` is the per-call config over the
 * client's own; a count the proxy would reject is left for it to reject.
 */
function withProxyMessageCounts(
  config: CompressRequestConfig | undefined,
  effective: CompressRequestConfig,
  messages: any[],
  proxyMessages: any[],
  format: MessageFormat,
): CompressRequestConfig | undefined {
  const isCount = (n: unknown): n is number => Number.isInteger(n) && (n as number) > 0;
  const convertedBefore = (end: number) => toOpenAI(messages.slice(0, Math.max(0, end)), format).length;
  const restated: CompressRequestConfig = {};
  if (isCount(effective.frozenMessageCount)) {
    restated.frozenMessageCount = convertedBefore(effective.frozenMessageCount);
  }
  if (isCount(effective.protectRecent)) {
    // The proxy counts the recent window in turns of the conversation. A carrier takes no
    // place in it: a tool message that answers no call made before it and holds blocks, none
    // of them text.
    const made = new Set<string>();
    const isTurn = proxyMessages.map((m) => {
      for (const tc of m.tool_calls ?? []) made.add(tc.id);
      return !(
        m.role === "tool" &&
        Array.isArray(m.content) &&
        m.content.length > 0 &&
        !made.has(m.tool_call_id) &&
        !m.content.some((block: any) => block?.type === "text")
      );
    });
    const recent = isTurn.slice(convertedBefore(messages.length - effective.protectRecent));
    restated.protectRecent = recent.filter(Boolean).length;
  }
  return Object.keys(restated).length > 0 ? { ...config, ...restated } : config;
}

/**
 * Compress an array of messages using the Headroom proxy.
 *
 * Accepts messages in any format: OpenAI, Anthropic, Vercel AI SDK, or Google Gemini.
 * Detects the format automatically, compresses via the proxy, and returns
 * compressed messages in the same format as the input. Anthropic messages are
 * sent to the proxy unconverted (it compresses Anthropic blocks natively).
 */
export async function compress(
  messages: any[],
  options: CompressOptions = {},
): Promise<CompressResult> {
  const {
    client: providedClient,
    model,
    tokenBudget,
    hooks,
    config,
    format,
    ...clientOptions
  } = options;

  // Build hook context
  const ctx: CompressContext = {
    model: model ?? "gpt-4o",
    userQuery: extractUserQuery(messages),
    turnNumber: countTurns(messages),
    toolCalls: extractToolCalls(messages),
    provider: "",
  };

  // 1. Pre-compress hook
  let processedMessages = messages;
  if (hooks) {
    processedMessages = await hooks.preCompress(messages, ctx);
  }

  // 2. Input format: declared by the caller, else detected
  const inputFormat = format ?? detectFormat(processedMessages);

  // Messages that aren't objects can't be converted to OpenAI without losing
  // content, so leave the request alone rather than silently dropping it. The
  // proxy is not called, so no compression event is emitted.
  if (processedMessages.some((m) => !m || typeof m !== "object")) {
    return {
      messages: processedMessages,
      tokensBefore: 0,
      tokensAfter: 0,
      tokensSaved: 0,
      compressionRatio: 1.0,
      transformsApplied: [],
      ccrHashes: [],
      compressed: false,
    };
  }

  // 3. Shape the messages for the proxy. Anthropic messages go as-is: /v1/compress
  //    compresses Anthropic content blocks natively, and converting them would drop
  //    the thinking blocks Anthropic requires back unchanged, along with cache_control
  //    markers and server-tool blocks. Every other format is converted to OpenAI
  //    shape, the proxy's lingua franca.
  const native = inputFormat === "anthropic";
  const proxyMessages = native ? processedMessages : toOpenAI(processedMessages, inputFormat);

  // 4. Compute biases
  let biases: Record<number, number> = {};
  if (hooks) {
    biases = await hooks.computeBiases(proxyMessages, ctx);
  }

  // 5. Compress via proxy. The config's message counts are in the caller's messages; restate
  //    them when the proxy is sent converted ones. The client's own config is read off the
  //    object, not through `instanceof`: the package's CommonJS and ES-module builds each have
  //    their own HeadroomClient class, and a client made by one can reach the other's compress().
  const client = providedClient ?? new HeadroomClient(clientOptions);
  const converted = !native && inputFormat !== "openai";
  const proxyConfig = converted
    ? withProxyMessageCounts(
        config,
        { ...(client as { config?: CompressRequestConfig }).config, ...config },
        processedMessages,
        proxyMessages,
        inputFormat,
      )
    : config;
  const result = await client.compress(proxyMessages, { model, tokenBudget, config: proxyConfig });

  // 6. Convert compressed messages back to original format
  const outputMessages = native ? result.messages : fromOpenAI(result.messages, inputFormat);

  const finalResult: CompressResult = {
    ...result,
    messages: outputMessages,
  };

  // 7. Post-compress hook
  if (hooks) {
    const event: CompressEvent = {
      tokensBefore: result.tokensBefore,
      tokensAfter: result.tokensAfter,
      tokensSaved: result.tokensSaved,
      compressionRatio: result.compressionRatio,
      transformsApplied: result.transformsApplied,
      ccrHashes: result.ccrHashes,
      model: ctx.model,
      userQuery: ctx.userQuery,
      provider: ctx.provider,
    };
    await hooks.postCompress(event);
  }

  return finalResult;
}
