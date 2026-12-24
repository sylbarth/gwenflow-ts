import type { Mistral } from "@mistralai/mistralai";
import {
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
import { parseFormatted } from "../utils/schema.js";
import {
  apiError,
  type CallOptions,
  ChatBase,
  type ChatBaseOptions,
  cutShortReason,
  finishReasonOf,
  loadSdk,
  omitUndefined,
  requireKey,
} from "./base.js";
import { chatResponseFormat, toOpenAITool } from "./openai.js";

export interface ChatMistralOptions extends ChatBaseOptions {
  client?: Mistral;
  apiKey?: string;
  serverUrl?: string;
  timeoutMs?: number;

  temperature?: number;
  topP?: number;
  maxTokens?: number;
  stop?: string | string[];
  randomSeed?: number;
  presencePenalty?: number;
  frequencyPenalty?: number;
}

/** Mistral's chat API. Needs `@mistralai/mistralai`. */
export class ChatMistral extends ChatBase {
  readonly options: ChatMistralOptions;
  private client: Mistral | undefined;

  constructor(options: ChatMistralOptions = {}) {
    super({ ...options, model: options.model ?? "mistral-small-2603" });
    this.options = options;
    this.client = options.client;
  }

  async getClient(): Promise<Mistral> {
    if (!this.client) {
      const sdk = await loadSdk("@mistralai/mistralai", () => import("@mistralai/mistralai"));
      this.client = new sdk.Mistral({
        ...omitUndefined({ serverURL: this.options.serverUrl, timeoutMs: this.options.timeoutMs }),
        apiKey: requireKey(this.options.apiKey, "MISTRAL_API_KEY"),
      });
    }
    return this.client;
  }

  private buildRequest(messages: readonly Message[]): any {
    const o = this.options;
    const format = chatResponseFormat(this.responseFormat);
    const schema = format?.json_schema;
    return omitUndefined({
      model: this.model,
      messages: messages.map(toMistralMessage),
      temperature: o.temperature,
      topP: o.topP,
      maxTokens: o.maxTokens,
      stop: o.stop,
      randomSeed: o.randomSeed,
      presencePenalty: o.presencePenalty,
      frequencyPenalty: o.frequencyPenalty,
      responseFormat:
        format &&
        omitUndefined({
          type: format.type,
          jsonSchema: schema && { name: schema.name, strict: schema.strict, schemaDefinition: schema.schema },
        }),
      ...(this.tools.length && {
        tools: this.tools.map(toOpenAITool),
        toolChoice: this.toolChoice ?? "auto",
      }),
    });
  }

  /** Magistral picks up its reasoning from the turns before. */
  override thinkingPartsOf(response: ModelResponse): ThinkingContent[] | null {
    const text = response.parts
      .filter((p) => p instanceof ThinkingContent)
      .map((p) => p.content)
      .join("");
    return text ? [new ThinkingContent(text)] : null;
  }

  async invoke(input: ModelInput, options: CallOptions = {}): Promise<ModelResponse> {
    const parts: ResponsePart[] = [];
    let cutShort: CutShortReason | null = null;
    let usage: RequestUsage | null;
    try {
      const client = await this.getClient();
      const response = await client.chat.complete(
        this.buildRequest(toMessages(input)),
        requestOptions(options),
      );
      for (const choice of response.choices) {
        parts.push(...fromMistralContent(choice.message?.content));
        for (const call of choice.message?.toolCalls ?? []) {
          parts.push(new ToolCall({ id: call.id, name: call.function.name, arguments: argumentsText(call) }));
        }
        cutShort ??= cutShortReason(choice.finishReason);
      }
      usage = mistralUsage(response.usage);
    } catch (error) {
      throw apiError("mistral", error);
    }
    const result = new ModelResponse({ parts, finishReason: finishReasonOf(parts, cutShort), usage });
    if (this.responseFormat) result.parsed = parseFormatted(result.text, this.responseFormat);
    return result;
  }

  async *stream(
    input: ModelInput,
    options: CallOptions = {},
  ): AsyncGenerator<ModelResponse, void, undefined> {
    const calls: ToolCall[] = [];
    let cutShort: CutShortReason | null = null;
    let usage: RequestUsage | null = null;
    try {
      const client = await this.getClient();
      const events = await client.chat.stream(this.buildRequest(toMessages(input)), requestOptions(options));
      for await (const { data } of events) {
        usage = mistralUsage(data.usage) ?? usage;
        const choice = data.choices?.[0];
        if (!choice) continue;
        cutShort = cutShortReason(choice.finishReason) ?? cutShort;
        const parts = fromMistralContent(choice.delta.content);
        if (parts.length) yield new ModelResponse({ parts });
        for (const call of choice.delta.toolCalls ?? []) {
          const last = calls.at(-1);
          if (last && (!call.id || call.id === last.id)) {
            last.name += call.function.name ?? "";
            last.arguments = `${last.arguments}${argumentsText(call)}`;
          } else {
            calls.push(
              new ToolCall({ id: call.id, name: call.function.name ?? "", arguments: argumentsText(call) }),
            );
          }
        }
      }
    } catch (error) {
      throw apiError("mistral", error);
    }
    yield new ModelResponse({
      parts: calls,
      finishReason: cutShort ?? (calls.length ? "tool_calls" : null),
      usage,
    });
  }
}

const requestOptions = ({ signal }: CallOptions) => (signal ? { fetchOptions: { signal } } : undefined);

function argumentsText(call: { function: { arguments?: unknown } }): string {
  const args = call.function.arguments;
  return typeof args === "string" ? args : JSON.stringify(args ?? {});
}

function mistralUsage(usage: Record<string, any> | null | undefined): RequestUsage | null {
  if (!usage) return null;
  return new RequestUsage({
    inputTokens: usage.promptTokens ?? 0,
    outputTokens: usage.completionTokens ?? 0,
    cacheReadTokens: usage.promptTokensDetails?.cachedTokens ?? 0,
  });
}

function fromMistralContent(content: string | Array<Record<string, any>> | null | undefined): ResponsePart[] {
  if (!content) return [];
  if (typeof content === "string") return [new TextContent(content)];
  const parts: ResponsePart[] = [];
  for (const chunk of content) {
    if (chunk.type === "thinking") {
      const text = (chunk.thinking ?? []).map((item: any) => item.text ?? "").join("");
      if (text) parts.push(new ThinkingContent(text));
    } else if (chunk.type === "text" && chunk.text) {
      parts.push(new TextContent(chunk.text));
    }
  }
  return parts;
}

function toMistralMessage(message: Message): Record<string, any> {
  const content = Array.isArray(message.content)
    ? message.content.map(toMistralPart)
    : (message.content ?? "");
  if (message.role === "tool") {
    return omitUndefined({ role: "tool", content, toolCallId: message.toolCallId, name: message.name });
  }
  if (message.role !== "assistant") return { role: message.role, content };
  const thinking = (message.thinkingParts ?? []).map((part) => ({
    type: "thinking",
    thinking: [{ type: "text", text: part.content }],
    closed: true,
  }));
  const text = typeof content === "string" ? (content ? [{ type: "text", text: content }] : []) : content;
  return omitUndefined({
    role: "assistant",
    content: thinking.length ? [...thinking, ...text] : content,
    toolCalls: message.toolCalls?.map((call) => ({ id: call.id, type: "function", function: call.function })),
  });
}

function toMistralPart(part: MessagePart): Record<string, any> {
  if (part instanceof TextContent) return { type: "text", text: part.content };
  if (part instanceof ImageContent) return { type: "image_url", imageUrl: imageUrl(part) };
  if (part instanceof FileContent) {
    if (part.url) return { type: "document_url", documentUrl: part.url };
    throw new TypeError("Mistral takes documents by URL: upload the file first and pass its `url`.");
  }
  return part;
}
