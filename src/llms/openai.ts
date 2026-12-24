import OpenAI, { type AzureOpenAI, type ClientOptions } from "openai";
import type { ChatCompletion, ChatCompletionChunk } from "openai/resources/chat/completions";
import { logger } from "../logger.js";
import type { BaseTool } from "../tools/tool.js";
import {
  AudioContent,
  type ModelInput,
  type ResponsePart,
  TextContent,
  ThinkingContent,
  ToolCall,
  toMessages,
} from "../types/message.js";
import { type CutShortReason, ModelResponse } from "../types/response.js";
import { RequestUsage } from "../types/usage.js";
import {
  isWireFormat,
  isZodSchema,
  parseFormatted,
  schemaName,
  toJsonSchema,
  toStrictSchema,
} from "../utils/schema.js";
import { errorMessage } from "../utils/text.js";
import {
  apiError,
  type CallOptions,
  ChatBase,
  type ChatBaseOptions,
  cutShortReason,
  ensureUniqueCallIds,
  finishReasonOf,
  normalizeModelName,
  omitUndefined,
  type ResponseFormat,
  requireKey,
} from "./base.js";
import { recoverToolCalls, splitThinkTags, ThinkTagExtractor } from "./text-markup.js";

// Models that OpenAI's Chat Completions serves tools to with `reasoning_effort: "none"` only.
const TOOLS_WITHOUT_REASONING =
  /^(gpt-5\.6(-sol|-terra|-luna)?|gpt-6-sol|gpt-6-luna|gpt-6\.1-terra)(-\d{4}-\d{2}-\d{2})?$/;

const CONTEXT_WINDOW_KEYS = ["max_model_len", "context_length", "context_window", "max_context_length"];

export interface OpenAIClientOptions {
  client?: OpenAI | AzureOpenAI;
  apiKey?: string;
  organization?: string;
  baseUrl?: string;
  timeoutMs?: number;
  maxRetries?: number;
  defaultHeaders?: Record<string, string>;
}

export interface ChatOpenAIOptions extends ChatBaseOptions, OpenAIClientOptions {
  temperature?: number;
  topP?: number;
  n?: number;
  stop?: string | string[];
  maxTokens?: number;
  presencePenalty?: number;
  frequencyPenalty?: number;
  logitBias?: Record<string, number>;
  seed?: number;
  logprobs?: boolean;
  topLogprobs?: number;
  promptCacheKey?: string;
  /**
   * `none`, `low`, `medium`, `high`... depending on the model. Left out with tools, it is sent as
   * `none` to the models that take tools on Chat Completions that way only: use `ResponseOpenAI`
   * to have both.
   */
  reasoningEffort?: string;
  /** Read `<think>...</think>` in the answer as reasoning (local models). */
  extractThinkTags?: boolean;
}

/** OpenAI Chat Completions, and every server that speaks it. */
export class ChatOpenAI extends ChatBase {
  readonly options: ChatOpenAIOptions;
  protected client: OpenAI | undefined;

  constructor(options: ChatOpenAIOptions = {}) {
    super({ ...options, model: options.model ?? "gpt-6-luna" });
    this.options = options;
    this.client = options.client;
  }

  getClient(): OpenAI {
    this.client ??= this.createClient();
    return this.client;
  }

  protected createClient(): OpenAI {
    return new OpenAI({
      ...this.commonClientOptions(),
      apiKey: requireKey(this.options.apiKey, "OPENAI_API_KEY"),
      organization: this.options.organization ?? process.env.OPENAI_ORG_ID,
      baseURL: this.options.baseUrl,
    });
  }

  protected commonClientOptions(): ClientOptions {
    const { timeoutMs, maxRetries, defaultHeaders } = this.options;
    return omitUndefined({ timeout: timeoutMs, maxRetries, defaultHeaders });
  }

  /** Whether requests go to OpenAI itself, not to a compatible server or a gateway. */
  protected callsOpenAIApi(): boolean {
    const url = this.client?.baseURL ?? this.options.baseUrl ?? process.env.OPENAI_BASE_URL;
    if (!url) return true;
    return URL.canParse(url) && new URL(url).hostname.endsWith("api.openai.com");
  }

  protected modelParams(): Record<string, any> {
    const o = this.options;
    const params: Record<string, any> = {
      temperature: o.temperature,
      top_p: o.topP,
      n: o.n,
      stop: o.stop,
      presence_penalty: o.presencePenalty,
      frequency_penalty: o.frequencyPenalty,
      logit_bias: o.logitBias,
      seed: o.seed,
      logprobs: o.logprobs,
      top_logprobs: o.topLogprobs,
      reasoning_effort: o.reasoningEffort,
      prompt_cache_key: o.promptCacheKey,
      response_format: chatResponseFormat(this.responseFormat),
    };
    // OpenAI's reasoning models refuse `max_tokens`.
    const limit = this.isReasoningModel && this.callsOpenAIApi() ? "max_completion_tokens" : "max_tokens";
    params[limit] = o.maxTokens;
    if (this.tools.length) {
      params.tools = this.tools.map(toOpenAITool);
      params.tool_choice = this.toolChoice ?? "auto";
      if (
        o.reasoningEffort === undefined &&
        TOOLS_WITHOUT_REASONING.test(normalizeModelName(this.model)) &&
        this.callsOpenAIApi()
      ) {
        params.reasoning_effort = "none";
      }
    }
    return omitUndefined(params);
  }

  override async discoverContextWindow(): Promise<number | null> {
    try {
      for await (const model of this.getClient().models.list()) {
        if (model.id !== this.model) continue;
        const values = CONTEXT_WINDOW_KEYS.map((key) => (model as Record<string, any>)[key]);
        return values.find((v) => Number.isInteger(v) && v > 0) ?? null;
      }
    } catch (error) {
      logger.warn(
        `Could not read the context window of '${this.model}' from the server: ${errorMessage(error)}`,
      );
    }
    return null;
  }

  async invoke(input: ModelInput, options: CallOptions = {}): Promise<ModelResponse> {
    const messages = toMessages(input);
    let completion: ChatCompletion;
    try {
      completion = await this.getClient().chat.completions.create(
        {
          model: this.model,
          messages: messages.map((m) => m.toOpenAI()) as any,
          ...this.modelParams(),
        },
        options,
      );
    } catch (error) {
      throw apiError("openai", error);
    }
    const response = this.parseCompletion(completion);
    ensureUniqueCallIds(response.toolCalls, messages);
    return response;
  }

  protected parseCompletion(completion: ChatCompletion): ModelResponse {
    const parts: ResponsePart[] = [];
    let cutShort: CutShortReason | null = null;
    for (const choice of completion.choices) {
      const message = choice.message as Record<string, any>;
      let reasoning: string | null = message.reasoning_content || message.reasoning || null;
      let content: string | null = message.content;
      if (this.options.extractThinkTags && content) {
        const split = splitThinkTags(content);
        content = split.text;
        reasoning ??= split.thinking;
      }
      if (reasoning) parts.push(new ThinkingContent(reasoning));
      if (content) parts.push(new TextContent(content));
      if (message.audio?.data) parts.push(audioPart(message.audio)!);
      for (const call of message.tool_calls ?? []) {
        if (!call.function) continue;
        parts.push(
          new ToolCall({ id: call.id, name: call.function.name, arguments: call.function.arguments }),
        );
      }
      cutShort ??= cutShortReason(choice.finish_reason);
    }
    const recovered = this.recoverCalls(parts);
    const response = new ModelResponse({
      parts: recovered,
      finishReason: finishReasonOf(recovered, cutShort),
      usage: chatUsage(completion.usage),
    });
    if (this.responseFormat) response.parsed = parseFormatted(response.text, this.responseFormat);
    return response;
  }

  /** Read the calls a local model wrote as text, when the server returned none. */
  private recoverCalls(parts: ResponsePart[]): ResponsePart[] {
    if (!this.tools.length || parts.some((p) => p instanceof ToolCall)) return parts;
    const names = new Set(this.tools.map((t) => t.name));
    return parts.flatMap((part): ResponsePart[] => {
      if (!(part instanceof TextContent)) return [part];
      const { calls, text } = recoverToolCalls(part.content, names);
      if (!calls.length) return [part];
      logger.info(`Recovered ${calls.length} tool call(s) the model wrote as text`);
      return text ? [new TextContent(text), ...calls] : calls;
    });
  }

  async *stream(
    input: ModelInput,
    options: CallOptions = {},
  ): AsyncGenerator<ModelResponse, void, undefined> {
    const messages = toMessages(input);
    const calls = new StreamedToolCalls();
    const thinkTags = this.options.extractThinkTags ? new ThinkTagExtractor() : null;
    let usage: RequestUsage | null = null;
    let cutShort: CutShortReason | null = null;
    try {
      const chunks = (await this.getClient().chat.completions.create(
        {
          model: this.model,
          messages: messages.map((m) => m.toOpenAI()) as any,
          stream: true,
          stream_options: { include_usage: true },
          ...this.modelParams(),
        } as any,
        options,
      )) as unknown as AsyncIterable<ChatCompletionChunk>;

      for await (const chunk of chunks) {
        // Usage may come on its own chunk, with the last choice, or cumulated on every chunk: keep the last.
        usage = chatUsage(chunk.usage) ?? usage;
        const choice = chunk.choices?.[0];
        if (!choice) continue;
        cutShort = cutShortReason(choice.finish_reason) ?? cutShort;
        const delta = (choice.delta ?? {}) as Record<string, any>;
        const parts: ResponsePart[] = [];
        const reasoning = delta.reasoning_content || delta.reasoning;
        if (reasoning) parts.push(new ThinkingContent(reasoning));
        if (delta.content) {
          parts.push(...(thinkTags ? thinkTags.feed(delta.content) : [new TextContent(delta.content)]));
        }
        const audio = audioPart(delta.audio);
        if (audio) parts.push(audio);
        calls.add(delta.tool_calls);
        if (parts.length) yield new ModelResponse({ parts });
      }
      const rest = thinkTags?.flush() ?? [];
      if (rest.length) yield new ModelResponse({ parts: rest });
    } catch (error) {
      throw apiError("openai", error);
    }
    // The calls, the usage and why the answer was cut come last, whatever the server ended the stream with.
    ensureUniqueCallIds(calls.calls, messages);
    if (calls.calls.length || usage || cutShort) {
      const finishReason = cutShort ?? (calls.calls.length ? "tool_calls" : null);
      yield new ModelResponse({ parts: calls.calls, usage, finishReason });
    }
  }
}

export function toOpenAITool(tool: BaseTool): Record<string, any> {
  return {
    type: "function",
    function: { name: tool.name, description: tool.description, parameters: tool.parameters },
  };
}

/** `response_format` of Chat Completions, for any `ResponseFormat`. */
export function chatResponseFormat(format: ResponseFormat | undefined): Record<string, any> | undefined {
  if (!format) return undefined;
  if (isWireFormat(format)) return format;
  const zod = isZodSchema(format);
  const schema = toJsonSchema(format);
  return {
    type: "json_schema",
    json_schema: {
      name: schemaName(format),
      strict: zod,
      schema: zod ? toStrictSchema(schema) : schema,
    },
  };
}

function chatUsage(usage: ChatCompletion["usage"] | null): RequestUsage | null {
  if (!usage) return null;
  const inputTokens = usage.prompt_tokens ?? 0;
  const prompt = (usage.prompt_tokens_details ?? {}) as Record<string, any>;
  const cacheReadTokens = prompt.cached_tokens ?? 0;
  return new RequestUsage({
    inputTokens,
    outputTokens: usage.completion_tokens ?? 0,
    cacheReadTokens,
    cacheWriteTokens: Math.min(prompt.cache_write_tokens ?? 0, Math.max(inputTokens - cacheReadTokens, 0)),
    details: numbersOf(usage.completion_tokens_details),
  });
}

export function numbersOf(details: object | null | undefined): Record<string, number> {
  return Object.fromEntries(Object.entries(details ?? {}).filter(([, v]) => typeof v === "number"));
}

function audioPart(audio: Record<string, any> | null | undefined): AudioContent | null {
  if (!audio?.data && !audio?.transcript) return null;
  return new AudioContent({
    data: audio.data ?? "",
    format: audio.format,
    transcript: audio.transcript,
    extra: omitUndefined({ id: audio.id, expires_at: audio.expires_at }),
  });
}

/** Puts together the fragments of the tool calls of a stream, whatever each server leaves out. */
export class StreamedToolCalls {
  readonly calls: ToolCall[] = [];
  private readonly byIndex = new Map<number, ToolCall>();

  add(deltas: Array<Record<string, any>> | null | undefined): void {
    for (const delta of deltas ?? []) {
      const index = delta.index ?? 0;
      let call = this.byIndex.get(index);
      // Another id on the same index: the server reused it for the next call.
      if (call?.id && delta.id && delta.id !== call.id) call = undefined;
      if (!call) {
        call = new ToolCall({ id: delta.id, name: "", arguments: "" });
        this.calls.push(call);
        this.byIndex.set(index, call);
      } else if (delta.id) {
        call.id = delta.id;
      }
      // Most servers send the name once, some repeat it on every fragment.
      const name = delta.function?.name ?? "";
      if (name !== call.name) call.name += name;
      call.arguments = `${call.arguments}${delta.function?.arguments ?? ""}`;
    }
  }
}
