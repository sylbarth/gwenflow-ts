import type Anthropic from "@anthropic-ai/sdk";
import type { BaseTool } from "../tools/tool.js";
import {
  AudioContent,
  FileContent,
  ImageContent,
  type Message,
  type MessagePart,
  type ModelInput,
  type ResponsePart,
  TextContent,
  ThinkingContent,
  ToolCall,
  type ToolCallDict,
  toMessages,
} from "../types/message.js";
import { type CutShortReason, ModelResponse } from "../types/response.js";
import { RequestUsage } from "../types/usage.js";
import { parseFormatted } from "../utils/schema.js";
import {
  apiError,
  type CallOptions,
  ChatBase,
  type ChatBaseOptions,
  cutShortReason,
  finishReasonOf,
  loadSdk,
  lookupModel,
  omitUndefined,
  parseArguments,
  requireKey,
  splitSystem,
} from "./base.js";

const MAX_OUTPUT_TOKENS: Record<string, number> = {
  "claude-fable-5": 128_000,
  "claude-mythos-5": 128_000,
  "claude-opus-5": 128_000,
  "claude-opus-4-8": 128_000,
  "claude-opus-4-7": 128_000,
  "claude-opus-4-6": 128_000,
  "claude-opus-4-5": 64_000,
  "claude-opus-4-1": 32_000,
  "claude-sonnet-5": 128_000,
  "claude-sonnet-4-6": 128_000,
  "claude-sonnet-4-5": 64_000,
  "claude-haiku-5-5": 128_000,
  "claude-haiku-4-5": 64_000,
};
const DEFAULT_MAX_OUTPUT_TOKENS = 32_000;

// The SDK refuses a larger limit without streaming: the request could outlive its timeout.
const MAX_OUTPUT_TOKENS_NON_STREAMING = 16_000;
const MAX_OUTPUT_TOKENS_NON_STREAMING_LEGACY: Record<string, number> = {
  "claude-opus-4-0": 8192,
  "claude-opus-4-1": 8192,
};

const EPHEMERAL = { cache_control: { type: "ephemeral" } };

export interface ChatAnthropicOptions extends ChatBaseOptions {
  client?: Anthropic;
  apiKey?: string;
  baseUrl?: string;
  timeoutMs?: number;
  maxRetries?: number;

  temperature?: number;
  topP?: number;
  topK?: number;
  stopSequences?: string[];
  /** Defaults to what the model allows (16 000 without streaming). */
  maxTokens?: number;
  /** Extended thinking, in the API's shape: `{ type: "enabled", budget_tokens: 1024 }`. */
  thinking?: Record<string, any>;
  /** Cache the tools and the system prompt from one request to the next. */
  cacheSystemPrompt?: boolean;
}

/** Claude, through the Messages API. Needs `@anthropic-ai/sdk`. */
export class ChatAnthropic extends ChatBase {
  readonly options: ChatAnthropicOptions;
  private client: Anthropic | undefined;

  constructor(options: ChatAnthropicOptions = {}) {
    super({ ...options, model: options.model ?? "claude-sonnet-4-6" });
    this.options = options;
    this.client = options.client;
  }

  async getClient(): Promise<Anthropic> {
    if (!this.client) {
      const { default: Client } = await loadSdk("@anthropic-ai/sdk", () => import("@anthropic-ai/sdk"));
      this.client = new Client({
        ...omitUndefined({
          baseURL: this.options.baseUrl,
          timeout: this.options.timeoutMs,
          maxRetries: this.options.maxRetries,
        }),
        apiKey: requireKey(this.options.apiKey, "ANTHROPIC_API_KEY"),
      });
    }
    return this.client;
  }

  private buildRequest(messages: readonly Message[], stream: boolean): Record<string, any> {
    const o = this.options;
    const { system, rest } = splitSystem(messages);
    const maxTokens = stream
      ? (lookupModel(MAX_OUTPUT_TOKENS, this.model) ?? DEFAULT_MAX_OUTPUT_TOKENS)
      : (lookupModel(MAX_OUTPUT_TOKENS_NON_STREAMING_LEGACY, this.model) ?? MAX_OUTPUT_TOKENS_NON_STREAMING);
    const request = omitUndefined({
      model: this.model,
      messages: formatMessages(rest),
      system: system || undefined,
      max_tokens: o.maxTokens ?? maxTokens,
      temperature: o.temperature,
      top_p: o.topP,
      top_k: o.topK,
      stop_sequences: o.stopSequences,
      thinking: o.thinking,
    }) as Record<string, any>;
    if (this.tools.length) {
      request.tools = this.tools.map(toAnthropicTool);
      request.tool_choice = this.anthropicToolChoice();
    }
    if (o.cacheSystemPrompt) {
      if (system) request.system = [{ type: "text", text: system, ...EPHEMERAL }];
      else if (request.tools) Object.assign(request.tools.at(-1), EPHEMERAL);
    }
    return request;
  }

  private anthropicToolChoice(): Record<string, any> {
    const forced = this.forcedToolName();
    if (forced) return { type: "tool", name: forced };
    if (typeof this.toolChoice === "object") return this.toolChoice;
    if (this.toolChoice === "required") return { type: "any" };
    return { type: this.toolChoice ?? "auto" };
  }

  /** One part per thinking block: a stream gives its text in pieces, then its signature. */
  override thinkingPartsOf(response: ModelResponse): ThinkingContent[] | null {
    const blocks: ThinkingContent[] = [];
    let text = "";
    for (const part of response.parts) {
      if (!(part instanceof ThinkingContent)) continue;
      text += part.content;
      if (part.extra.signature || part.extra.redacted) {
        blocks.push(new ThinkingContent(text, part.extra));
        text = "";
      }
    }
    if (text) blocks.push(new ThinkingContent(text));
    return blocks.length ? blocks : null;
  }

  async invoke(input: ModelInput, options: CallOptions = {}): Promise<ModelResponse> {
    let response: Anthropic.Message;
    try {
      const client = await this.getClient();
      response = await client.messages.create(this.buildRequest(toMessages(input), false) as any, options);
    } catch (error) {
      throw apiError("anthropic", error);
    }
    const parts: ResponsePart[] = [];
    for (const block of response.content) {
      if (block.type === "text") parts.push(new TextContent(block.text));
      else if (block.type === "thinking") {
        parts.push(new ThinkingContent(block.thinking, omitUndefined({ signature: block.signature })));
      } else if (block.type === "redacted_thinking") {
        parts.push(new ThinkingContent("", { redacted: block.data }));
      } else if (block.type === "tool_use") {
        parts.push(new ToolCall({ id: block.id, name: block.name, arguments: block.input as any }));
      }
    }
    const result = new ModelResponse({
      parts,
      finishReason: finishReasonOf(parts, cutShortReason(response.stop_reason)),
      usage: anthropicUsage(response.usage),
    });
    if (this.responseFormat) result.parsed = parseFormatted(result.text, this.responseFormat);
    return result;
  }

  async *stream(
    input: ModelInput,
    options: CallOptions = {},
  ): AsyncGenerator<ModelResponse, void, undefined> {
    const calls = new Map<number, ToolCall>();
    const signatures = new Map<number, string>();
    let usage: Record<string, any> = {};
    let cutShort: CutShortReason | null = null;
    try {
      const client = await this.getClient();
      const events = await client.messages.create(
        {
          ...this.buildRequest(toMessages(input), true),
          stream: true,
        } as Anthropic.MessageCreateParamsStreaming,
        options,
      );
      for await (const event of events) {
        if (event.type === "message_start") {
          usage = { ...event.message.usage };
        } else if (event.type === "content_block_start") {
          const block = event.content_block;
          if (block.type === "tool_use") {
            calls.set(event.index, new ToolCall({ id: block.id, name: block.name, arguments: "" }));
          } else if (block.type === "redacted_thinking") {
            yield new ModelResponse({ parts: [new ThinkingContent("", { redacted: block.data })] });
          }
        } else if (event.type === "content_block_delta") {
          const delta = event.delta;
          if (delta.type === "text_delta") {
            yield new ModelResponse({ parts: [new TextContent(delta.text)] });
          } else if (delta.type === "thinking_delta") {
            yield new ModelResponse({ parts: [new ThinkingContent(delta.thinking)] });
          } else if (delta.type === "signature_delta") {
            signatures.set(event.index, (signatures.get(event.index) ?? "") + delta.signature);
          } else if (delta.type === "input_json_delta") {
            const call = calls.get(event.index);
            if (call) call.arguments = `${call.arguments}${delta.partial_json}`;
          }
        } else if (event.type === "content_block_stop") {
          const signature = signatures.get(event.index);
          if (signature) yield new ModelResponse({ parts: [new ThinkingContent("", { signature })] });
        } else if (event.type === "message_delta") {
          cutShort = cutShortReason(event.delta.stop_reason) ?? cutShort;
          usage = { ...usage, ...omitUndefined({ ...event.usage }) }; // cumulative counts
        }
      }
    } catch (error) {
      throw apiError("anthropic", error);
    }
    const parts = [...calls.values()];
    yield new ModelResponse({
      parts,
      finishReason: cutShort ?? (parts.length ? "tool_calls" : null),
      usage: anthropicUsage(usage),
    });
  }
}

function toAnthropicTool(tool: BaseTool): Record<string, any> {
  return { name: tool.name, description: tool.description, input_schema: tool.parameters };
}

/** Anthropic counts cached tokens apart from `input_tokens`; `RequestUsage` counts them in. */
function anthropicUsage(usage: Record<string, any>): RequestUsage {
  const cacheReadTokens = usage.cache_read_input_tokens ?? 0;
  const cacheWriteTokens = usage.cache_creation_input_tokens ?? 0;
  return new RequestUsage({
    inputTokens: (usage.input_tokens ?? 0) + cacheReadTokens + cacheWriteTokens,
    outputTokens: usage.output_tokens ?? 0,
    cacheReadTokens,
    cacheWriteTokens,
  });
}

function formatMessages(messages: readonly Message[]): Record<string, any>[] {
  const formatted: Record<string, any>[] = [];
  let results: Record<string, any>[] | null = null;
  for (const message of messages) {
    if (message.role === "tool") {
      // The results of one turn go back together, in a single user message.
      if (!results) {
        results = [];
        formatted.push({ role: "user", content: results });
      }
      results.push({
        type: "tool_result",
        tool_use_id: message.toolCallId,
        content: formatContent(message.content),
      });
      continue;
    }
    results = null;
    if (message.role === "assistant" && message.toolCalls?.length) {
      formatted.push({ role: "assistant", content: toolUseTurn(message, message.toolCalls) });
    } else {
      formatted.push({ role: message.role, content: formatContent(message.content) });
    }
  }
  return formatted;
}

function toolUseTurn(message: Message, calls: ToolCallDict[]): Record<string, any>[] {
  const content = formatContent(message.content);
  return [
    // Thinking goes back as it came, signature included, before the rest of the turn.
    ...(message.thinkingParts ?? []).map(({ content: thinking, extra }) =>
      extra.redacted
        ? { type: "redacted_thinking", data: extra.redacted }
        : { type: "thinking", thinking, ...(extra.signature && { signature: extra.signature }) },
    ),
    ...(typeof content === "string" ? (content ? [{ type: "text", text: content }] : []) : content),
    ...calls.map((call) => ({
      type: "tool_use",
      id: call.id,
      name: call.function.name,
      input: parseArguments(call.function.arguments),
    })),
  ];
}

function formatContent(content: Message["content"]): string | Record<string, any>[] {
  return Array.isArray(content) ? content.map(toAnthropicPart) : (content ?? "");
}

function toAnthropicPart(part: MessagePart): Record<string, any> {
  if (part instanceof TextContent) return { type: "text", text: part.content };
  if (part instanceof ImageContent || part instanceof FileContent) {
    const type = part instanceof ImageContent ? "image" : "document";
    if (part.url) return { type, source: { type: "url", url: part.url } };
    if (part.data) return { type, source: { type: "base64", media_type: part.mediaType, data: part.data } };
    throw new TypeError(
      "Anthropic takes images and files as `data` (base64) or `url`; a Files API `fileId` is not supported.",
    );
  }
  if (part instanceof AudioContent) throw new TypeError("Anthropic does not support audio input.");
  return part;
}
