import OpenAI, { APIConnectionError, InternalServerError, NotFoundError, RateLimitError } from "openai";
import type { Response as OpenAIResponse, ResponseStreamEvent } from "openai/resources/responses/responses";
import { BackgroundResponseTimeoutError } from "../exceptions.js";
import { logger } from "../logger.js";
import type { BaseTool } from "../tools/tool.js";
import {
  AudioContent,
  FileContent,
  ImageContent,
  imageUrl,
  type Message,
  type MessagePart,
  type ModelInput,
  type ResponsePart,
  TextContent,
  ThinkingContent,
  ToolCall,
  toMessages,
} from "../types/message.js";
import { type CutShortReason, ModelResponse } from "../types/response.js";
import { RequestUsage } from "../types/usage.js";
import { sleep } from "../utils/async.js";
import { parseFormatted } from "../utils/schema.js";
import { errorMessage } from "../utils/text.js";
import {
  apiError,
  type CallOptions,
  ChatBase,
  type ChatBaseOptions,
  cutShortReason,
  finishReasonOf,
  omitUndefined,
  type ResponseFormat,
  requireKey,
  splitSystem,
} from "./base.js";
import { chatResponseFormat, numbersOf } from "./openai.js";

const MINUTE = 60_000;
const DEFAULT_MAX_WAIT_MS = { soonest: 60 * MINUTE, "2h": 3 * 60 * MINUTE, "8h": 10 * 60 * MINUTE };
const PENDING: unknown[] = ["queued", "in_progress"];

export interface ResponseOpenAIOptions extends ChatBaseOptions {
  client?: OpenAI;
  apiKey?: string;
  organization?: string;
  baseUrl?: string;
  timeoutMs?: number;
  maxRetries?: number;

  temperature?: number;
  topP?: number;
  maxOutputTokens?: number;
  maxToolCalls?: number;
  topLogprobs?: number;
  promptCacheKey?: string;
  promptCacheRetention?: string;
  reasoningEffort?: string;
  reasoningSummary?: "auto" | "concise" | "detailed";
  /** Give the reasoning summaries of a stream as thinking. */
  showReasoning?: boolean;

  /** Let the server run the request on its own; `invoke` polls it until it is done. */
  background?: boolean;
  /** Accept a later answer at a lower price. Implies `background`; `2h` and `8h` cannot be streamed. */
  completionWindow?: "soonest" | "2h" | "8h";
  continuationId?: string;
  pollIntervalMs?: number;
  maxPollIntervalMs?: number;
  /** Cancel a background request that is not done by then. */
  maxWaitMs?: number;
}

/** OpenAI's Responses API. */
export class ResponseOpenAI extends ChatBase {
  readonly options: ResponseOpenAIOptions;
  private client: OpenAI | undefined;

  constructor(options: ResponseOpenAIOptions = {}) {
    super({ ...options, model: options.model ?? "gpt-6-luna" });
    if (options.background === false && (options.completionWindow || options.continuationId)) {
      throw new Error("completionWindow and continuationId need background mode: leave background unset.");
    }
    this.options = options;
    this.client = options.client;
  }

  getClient(): OpenAI {
    this.client ??= new OpenAI({
      ...omitUndefined({ timeout: this.options.timeoutMs, maxRetries: this.options.maxRetries }),
      apiKey: requireKey(this.options.apiKey, "OPENAI_API_KEY"),
      organization: this.options.organization ?? process.env.OPENAI_ORG_ID,
      baseURL: this.options.baseUrl,
    });
    return this.client;
  }

  private get isBackground(): boolean {
    const { background, completionWindow, continuationId } = this.options;
    return Boolean(background || completionWindow || continuationId);
  }

  private get isDiscounted(): boolean {
    return this.options.completionWindow === "2h" || this.options.completionWindow === "8h";
  }

  private get maxWaitMs(): number {
    return this.options.maxWaitMs ?? DEFAULT_MAX_WAIT_MS[this.options.completionWindow ?? "soonest"];
  }

  private buildRequest(messages: readonly Message[]): Record<string, any> {
    const o = this.options;
    const { system, rest } = splitSystem(messages);
    const reasoning = omitUndefined({ effort: o.reasoningEffort, summary: o.reasoningSummary });
    const forced = this.forcedToolName();
    const background = omitUndefined({
      completion_window: o.completionWindow,
      continuation_id: o.continuationId,
    });
    return omitUndefined({
      model: this.model,
      instructions: system || undefined,
      input: rest.flatMap(toInputItems),
      background: this.isBackground || o.background,
      background_options: Object.keys(background).length ? background : undefined,
      service_tier: this.isDiscounted ? "default" : undefined,
      max_output_tokens: o.maxOutputTokens,
      max_tool_calls: o.maxToolCalls,
      prompt_cache_key: o.promptCacheKey,
      prompt_cache_retention: o.promptCacheRetention,
      temperature: o.temperature,
      top_logprobs: o.topLogprobs,
      top_p: o.topP,
      reasoning: this.isReasoningModel && Object.keys(reasoning).length ? reasoning : undefined,
      text: responseTextFormat(this.responseFormat),
      ...(this.tools.length && {
        tools: this.tools.map(toResponsesTool),
        tool_choice: forced ? { type: "function", name: forced } : (this.toolChoice ?? "auto"),
      }),
    });
  }

  async invoke(input: ModelInput, options: CallOptions = {}): Promise<ModelResponse> {
    let response: OpenAIResponse;
    try {
      response = (await this.getClient().responses.create(
        this.buildRequest(toMessages(input)) as any,
        options,
      )) as OpenAIResponse;
      response = await this.poll(response, options.signal);
    } catch (error) {
      if (error instanceof BackgroundResponseTimeoutError) throw error;
      throw apiError("openai", error);
    }
    return this.parseResponse(response);
  }

  private async poll(started: OpenAIResponse, signal?: AbortSignal): Promise<OpenAIResponse> {
    let response = started;
    const { pollIntervalMs = 2000, maxPollIntervalMs = 30_000 } = this.options;
    const deadline = (response.created_at ? response.created_at * 1000 : Date.now()) + this.maxWaitMs;
    for (let delay = pollIntervalMs; PENDING.includes(response.status); ) {
      const remaining = deadline - Date.now();
      if (remaining <= 0 || signal?.aborted) {
        await this.cancel(response.id);
        signal?.throwIfAborted();
        throw new BackgroundResponseTimeoutError(
          `Background response ${response.id} still ${response.status} after ${Math.round(this.maxWaitMs / 1000)}s: cancelled`,
        );
      }
      await sleep(Math.min(delay, remaining), signal);
      if (signal?.aborted) continue;
      delay = Math.min(delay * 2, maxPollIntervalMs);
      try {
        response = await this.getClient().responses.retrieve(response.id);
      } catch (error) {
        const transient =
          error instanceof APIConnectionError ||
          error instanceof InternalServerError ||
          error instanceof RateLimitError;
        if (!transient) throw error;
        logger.warn(`Polling background response ${response.id} failed, retrying: ${errorMessage(error)}`);
      }
    }
    return response;
  }

  private async cancel(id: string): Promise<void> {
    try {
      await this.getClient().responses.cancel(id);
    } catch (error) {
      if (error instanceof NotFoundError) return;
      logger.warn(`Could not cancel background response ${id}: ${errorMessage(error)}`);
    }
  }

  private parseResponse(response: OpenAIResponse): ModelResponse {
    const cutShort = incompleteReason(response);
    if (["failed", "incomplete", "cancelled"].includes(response.status ?? "") && !cutShort) {
      throw apiError("openai", new Error(failureMessage(response)));
    }
    const parts: ResponsePart[] = [];
    for (const item of response.output ?? []) {
      if (item.type === "message") {
        for (const block of item.content) {
          if (block.type === "output_text" && block.text) parts.push(new TextContent(block.text));
        }
      } else if (item.type === "reasoning") {
        for (const block of item.summary ?? []) {
          if (block.text) parts.push(new ThinkingContent(block.text));
        }
      } else if (item.type === "function_call") {
        parts.push(
          new ToolCall({ id: item.call_id ?? item.id, name: item.name, arguments: item.arguments ?? "" }),
        );
      }
    }
    const result = new ModelResponse({
      parts,
      finishReason: finishReasonOf(parts, cutShort),
      usage: responsesUsage(response.usage),
    });
    if (this.responseFormat) result.parsed = parseFormatted(result.text, this.responseFormat);
    return result;
  }

  async *stream(
    input: ModelInput,
    options: CallOptions = {},
  ): AsyncGenerator<ModelResponse, void, undefined> {
    if (this.isDiscounted) {
      throw new Error(`completionWindow "${this.options.completionWindow}" cannot be streamed: use invoke.`);
    }
    const calls = new Map<number, ToolCall>();
    try {
      const events = (await this.getClient().responses.create(
        { ...this.buildRequest(toMessages(input)), stream: true } as any,
        options,
      )) as unknown as AsyncIterable<ResponseStreamEvent>;

      for await (const event of events) {
        switch (event.type) {
          case "response.output_text.delta":
            if (event.delta) yield new ModelResponse({ parts: [new TextContent(event.delta)] });
            break;
          case "response.reasoning_summary_text.delta":
            if (event.delta && this.options.showReasoning) {
              yield new ModelResponse({ parts: [new ThinkingContent(event.delta)] });
            }
            break;
          case "response.output_item.added":
            if (event.item.type === "function_call") {
              const { call_id, id, name } = event.item;
              calls.set(event.output_index, new ToolCall({ id: call_id ?? id, name, arguments: "" }));
            }
            break;
          case "response.function_call_arguments.delta": {
            const call = calls.get(event.output_index);
            if (call) call.arguments = `${call.arguments}${event.delta}`;
            break;
          }
          case "response.completed":
          case "response.incomplete": {
            const cutShort = incompleteReason(event.response);
            if (event.type === "response.incomplete" && !cutShort) {
              throw new Error(failureMessage(event.response));
            }
            const parts = [...calls.values()];
            yield new ModelResponse({
              parts,
              finishReason: cutShort ?? (parts.length ? "tool_calls" : null),
              usage: responsesUsage(event.response.usage),
            });
            break;
          }
          case "response.failed":
            throw new Error(failureMessage(event.response));
          case "error":
            throw new Error(`stream error (${event.code ?? "unknown"}): ${event.message}`);
        }
      }
    } catch (error) {
      throw apiError("openai", error);
    }
  }
}

/** Why a response is incomplete, when it still holds a usable partial answer. */
function incompleteReason(response: OpenAIResponse): CutShortReason | null {
  return response.status === "incomplete" ? cutShortReason(response.incomplete_details?.reason) : null;
}

function failureMessage(response: OpenAIResponse): string {
  if (response.status === "incomplete") {
    return `response incomplete (${response.incomplete_details?.reason ?? "unknown"})`;
  }
  if (response.status === "cancelled") return `response cancelled (${response.id})`;
  return `response failed (${response.error?.code ?? "unknown"}): ${response.error?.message ?? ""}`;
}

/** Tools are flat in this API: no nested `function`. */
function toResponsesTool(tool: BaseTool): Record<string, any> {
  return {
    type: "function",
    name: tool.name,
    description: tool.description,
    parameters: tool.parameters,
    strict: false,
  };
}

function responseTextFormat(format: ResponseFormat | undefined): Record<string, any> | undefined {
  const { json_schema: nested, ...rest } = chatResponseFormat(format) ?? {};
  return format ? { format: { ...rest, ...nested } } : undefined;
}

function responsesUsage(usage: OpenAIResponse["usage"]): RequestUsage | null {
  if (!usage) return null;
  const input = (usage.input_tokens_details ?? {}) as Record<string, any>;
  const inputTokens = usage.input_tokens ?? 0;
  const cacheReadTokens = input.cached_tokens ?? 0;
  return new RequestUsage({
    inputTokens,
    outputTokens: usage.output_tokens ?? 0,
    cacheReadTokens,
    cacheWriteTokens: Math.min(input.cache_write_tokens ?? 0, Math.max(inputTokens - cacheReadTokens, 0)),
    details: numbersOf(usage.output_tokens_details),
  });
}

/** Tool calls and results are items of their own in this API. */
function toInputItems(message: Message): Record<string, any>[] {
  const content = Array.isArray(message.content)
    ? message.content.map((part) => toInputPart(part, message.role === "assistant"))
    : (message.content ?? "");
  if (message.role === "tool") {
    return [{ type: "function_call_output", call_id: message.toolCallId, output: content }];
  }
  if (message.role !== "assistant" || !message.toolCalls?.length) return [{ role: message.role, content }];
  const calls = message.toolCalls.map((call) => ({
    type: "function_call",
    call_id: call.id,
    name: call.function.name,
    arguments: call.function.arguments,
  }));
  return content.length ? [{ role: "assistant", content }, ...calls] : calls;
}

function toInputPart(part: MessagePart, fromAssistant: boolean): Record<string, any> {
  if (part instanceof TextContent) {
    return { type: fromAssistant ? "output_text" : "input_text", text: part.content };
  }
  if (part instanceof ImageContent) {
    return { type: "input_image", image_url: imageUrl(part), detail: part.detail ?? "auto" };
  }
  if (part instanceof FileContent) {
    if (part.fileId) return { type: "input_file", file_id: part.fileId };
    if (part.url) return { type: "input_file", file_url: part.url };
    return {
      type: "input_file",
      file_data: `data:${part.mediaType};base64,${part.data}`,
      filename: part.filename ?? "file",
    };
  }
  if (part instanceof AudioContent) {
    return { type: "input_audio", input_audio: { data: part.data, format: part.format } };
  }
  return part;
}
