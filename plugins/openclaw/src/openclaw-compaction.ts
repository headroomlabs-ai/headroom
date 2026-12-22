export interface OpenClawCompactParams {
  sessionId: string;
  sessionKey?: string;
  agentId?: string;
  sessionTarget?: unknown;
  sessionFile?: string;
  tokenBudget?: number;
  force?: boolean;
  currentTokenCount?: number;
  compactionTarget?: "budget" | "threshold";
  customInstructions?: string;
  runtimeSettings?: unknown;
  runtimeContext?: unknown;
  abortSignal?: AbortSignal;
}

export interface OpenClawCompactResult {
  ok: boolean;
  compacted: boolean;
  reason?: string;
  result?: {
    summary?: string;
    firstKeptEntryId?: string;
    tokensBefore: number;
    tokensAfter?: number;
    details?: unknown;
    sessionId?: string;
    sessionTarget?: unknown;
    sessionFile?: string;
  };
}

const OPENCLAW_PLUGIN_SDK_CORE = "openclaw/plugin-sdk/core";

export interface OpenClawMemoryPromptParams {
  availableTools: Set<string>;
  citationsMode?: "auto" | "on" | "off";
  agentSessionKey?: string;
}

/** Resolve the active memory plugin through the host, without bundling OpenClaw. */
export async function buildMemorySystemPromptAddition(
  params: OpenClawMemoryPromptParams,
): Promise<string | undefined> {
  const pluginSdk = (await import(OPENCLAW_PLUGIN_SDK_CORE).catch(() => undefined)) as {
    buildMemorySystemPromptAddition?: (params: OpenClawMemoryPromptParams) => string | undefined;
  } | undefined;
  return pluginSdk?.buildMemorySystemPromptAddition?.(params);
}

/** Delegate compaction without bundling the optional OpenClaw peer dependency. */
export async function delegateCompactionToRuntime(
  params: OpenClawCompactParams,
): Promise<OpenClawCompactResult> {
  const pluginSdk = (await import(OPENCLAW_PLUGIN_SDK_CORE)) as {
    delegateCompactionToRuntime?: (
      compactParams: OpenClawCompactParams,
    ) => Promise<OpenClawCompactResult>;
  };

  if (!pluginSdk.delegateCompactionToRuntime) {
    throw new Error("OpenClaw runtime does not expose delegateCompactionToRuntime");
  }

  return pluginSdk.delegateCompactionToRuntime(params);
}
