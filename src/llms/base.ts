import type { z } from "zod";
import { ModelError } from "../exceptions.js";
import { logger } from "../logger.js";
import type { BaseTool } from "../tools/tool.js";
import type { ContextWindowInfo } from "../types/context.js";
import {
  type Message,
  type ModelInput,
  type ResponsePart,
  type ThinkingContent,
  ToolCall,
  textOf,
} from "../types/message.js";
import type { CutShortReason, ModelResponse } from "../types/response.js";
import { newCallId } from "../utils/ids.js";
import type { JsonSchema } from "../utils/schema.js";
import { errorMessage } from "../utils/text.js";
import { MODELS, type ModelInfo } from "./models.js";

export const DEFAULT_CONTEXT_SIZE = 128_000;

const LENGTH_REASONS = new Set([
  "length",
  "model_length",
  "max_tokens",
  "max_output_tokens",
  "model_context_window_exceeded",
]);
const CONTENT_FILTER_REASONS = new Set([
  "content_filter",
  "refusal",
  "safety",
  "recitation",
  "blocklist",
  "prohibited_content",
  "spii",
  "image_safety",
]);

/** Why the provider cut the answer, from its own stop reason; null when it did not. */
export function cutShortReason(reason: unknown): CutShortReason | null {
  const name = String(reason ?? "").toLowerCase();
  if (LENGTH_REASONS.has(name)) return "length";
  return CONTENT_FILTER_REASONS.has(name) ? "content_filter" : null;
}

/** `finishReason` of a whole response. */
export function finishReasonOf(parts: ResponsePart[], cutShort: CutShortReason | null): string {
  return cutShort ?? (parts.some((p) => p instanceof ToolCall) ? "tool_calls" : "stop");
}

/** The system prompt and the rest of the conversation, for the providers that take them apart. */
export function splitSystem(messages: readonly Message[]): { system: string; rest: Message[] } {
  const system = messages.filter((m) => m.role === "system").map((m) => textOf(m.content));
  return { system: system.filter(Boolean).join("\n\n"), rest: messages.filter((m) => m.role !== "system") };
}

/** `Qwen/Qwen3.6-35B-A3B` -> `qwen3.6-35b-a3b`. */
export function normalizeModelName(model: string): string {
  return model.trim().toLowerCase().split("/").at(-1)!;
}

/**
 * What is known of a model, under the names servers give it: any case, any
 * organisation prefix, any suffix after a separator. A dot is not a separator:
 * `gpt-5.7` is not `gpt-5`.
 */
export function lookupModel<T>(table: Record<string, T>, model: string): T | null {
  const name = normalizeModelName(model);
  if (Object.hasOwn(table, name)) return table[name]!;
  let best = "";
  for (const key of Object.keys(table)) {
    if (key.length > best.length && name.startsWith(key) && "-_:@".includes(name.charAt(key.length)))
      best = key;
  }
  return best ? table[best]! : null;
}

export function lookupModelInfo(model: string): ModelInfo | null {
  return lookupModel(MODELS, model);
}

/** `auto`, `required`, `none`, or a tool to call: `{ type: "function", function: { name } }`. */
export type ToolChoice = "auto" | "required" | "none" | Record<string, any>;
export type ResponseFormat = z.ZodType | JsonSchema;

export interface ChatBaseOptions {
  model?: string;
  tools?: BaseTool[];
  toolChoice?: ToolChoice;
  /** A Zod schema, a JSON Schema, or the provider's own shape (`{ type: "json_object" }`). */
  responseFormat?: ResponseFormat;
  /** The model's window in tokens. By default the catalog is used; `"auto"` asks the server first. */
  contextWindow?: number | "auto";
  /** The window to assume for a model that is not in the catalog. */
  fallbackContextWindow?: number;
}

export interface CallOptions {
  /** Drops the request when it aborts. */
  signal?: AbortSignal;
}

const warnedModels = new Set<string>();

export abstract class ChatBase {
  model: string;
  tools: BaseTool[];
  toolChoice: ToolChoice | undefined;
  responseFormat: ResponseFormat | undefined;
  contextWindow: number | "auto" | undefined;
  fallbackContextWindow: number | undefined;

  constructor(options: ChatBaseOptions & { model: string }) {
    this.model = options.model;
    this.tools = options.tools ?? [];
    this.toolChoice = options.toolChoice;
    this.responseFormat = options.responseFormat;
    this.contextWindow = options.contextWindow;
    this.fallbackContextWindow = options.fallbackContextWindow;
  }

  abstract invoke(input: ModelInput, options?: CallOptions): Promise<ModelResponse>;

  /** The answer in chunks. Tool calls come whole, in one chunk, once the model is done writing them. */
  abstract stream(input: ModelInput, options?: CallOptions): AsyncGenerator<ModelResponse, void, undefined>;

  /** A copy with its own settings (tools, format...), sharing the client. */
  clone(): this {
    return Object.assign(Object.create(Object.getPrototypeOf(this)), this);
  }

  /** Name of the tool `toolChoice` forces, if it forces one. */
  protected forcedToolName(): string | null {
    const choice = this.toolChoice;
    if (typeof choice !== "object" || choice.type !== "function") return null;
    return choice.function?.name ?? choice.name ?? null;
  }

  /** Reasoning to send back with the assistant message; null when the provider needs none. */
  thinkingPartsOf(_response: ModelResponse): ThinkingContent[] | null {
    return null;
  }

  /** Ask the server for the model's context window; null when it does not say. */
  async discoverContextWindow(): Promise<number | null> {
    return null;
  }

  async contextWindowInfo(): Promise<ContextWindowInfo> {
    if (typeof this.contextWindow === "number") {
      return { tokens: this.contextWindow, resolved: true, source: "contextWindow" };
    }
    if (this.contextWindow === "auto") {
      const tokens = await this.discoverContextWindow();
      if (tokens) {
        this.contextWindow = tokens; // ask the server once
        return { tokens, resolved: true, source: "server" };
      }
    }
    const info = lookupModelInfo(this.model);
    if (info) return { tokens: info.contextWindow, resolved: true, source: "table" };
    if (this.fallbackContextWindow) {
      return { tokens: this.fallbackContextWindow, resolved: false, source: "fallback" };
    }
    if (!warnedModels.has(this.model)) {
      warnedModels.add(this.model);
      logger.warn(
        `Unknown context window for model '${this.model}': assuming ${DEFAULT_CONTEXT_SIZE} tokens. ` +
          "Set `contextWindow` (a number, or 'auto' for a vLLM-compatible server) or `fallbackContextWindow` if that is wrong.",
      );
    }
    return { tokens: DEFAULT_CONTEXT_SIZE, resolved: false, source: "default" };
  }

  protected get isReasoningModel(): boolean {
    return lookupModelInfo(this.model)?.reasoning ?? false;
  }
}

export function requireKey(value: string | undefined, variable: string): string {
  const key = value ?? process.env[variable];
  if (key) return key;
  throw new Error(`Set \`apiKey\` or the ${variable} environment variable.`);
}

export function apiError(provider: string, error: unknown): ModelError {
  if (error instanceof ModelError) return error;
  return new ModelError(`Error in calling ${provider} API: ${errorMessage(error)}`, { cause: error });
}

/** Import a provider's SDK on first use, with an error that says what to install. */
export async function loadSdk<T>(name: string, load: () => Promise<T>): Promise<T> {
  try {
    return await load();
  } catch (error) {
    const code = (error as { code?: string }).code;
    if (code !== "ERR_MODULE_NOT_FOUND" && code !== "MODULE_NOT_FOUND") throw error;
    throw new Error(`\`${name}\` is not installed. Install it with \`npm install ${name}\`.`, {
      cause: error,
    });
  }
}

export function omitUndefined<T extends Record<string, any>>(params: T): T {
  return Object.fromEntries(Object.entries(params).filter(([, v]) => v !== undefined && v !== null)) as T;
}

export function parseArguments(args: unknown): Record<string, any> {
  if (typeof args !== "string") return (args as Record<string, any>) ?? {};
  try {
    const parsed = JSON.parse(args);
    return typeof parsed === "object" && parsed !== null && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

/**
 * Give each call an id of its own in the conversation, in place: some servers
 * send none, or the same one turn after turn, and results are matched by id.
 */
export function ensureUniqueCallIds(calls: ToolCall[], messages: readonly Message[]): void {
  const used = new Set<string>();
  for (const message of messages) {
    if (message.toolCallId) used.add(message.toolCallId);
    for (const call of message.toolCalls ?? []) if (call.id) used.add(call.id);
  }
  for (const call of calls) {
    if (!call.id || used.has(call.id)) call.id = newCallId();
    used.add(call.id);
  }
}
