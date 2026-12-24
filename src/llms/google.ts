import type { Content, GoogleGenAI, Part } from "@google/genai";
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
  toMessages,
} from "../types/message.js";
import { type CutShortReason, ModelResponse } from "../types/response.js";
import { RequestUsage } from "../types/usage.js";
import { isRecord } from "../utils/json.js";
import { isWireFormat, isZodSchema, parseFormatted, toJsonSchema, toStrictSchema } from "../utils/schema.js";
import {
  apiError,
  type CallOptions,
  ChatBase,
  type ChatBaseOptions,
  cutShortReason,
  ensureUniqueCallIds,
  finishReasonOf,
  loadSdk,
  omitUndefined,
  parseArguments,
  requireKey,
  splitSystem,
} from "./base.js";

const MODES: Record<string, string> = { required: "ANY", auto: "AUTO", none: "NONE" };

export interface ChatGoogleOptions extends ChatBaseOptions {
  client?: GoogleGenAI;
  /** Defaults to GOOGLE_API_KEY, else GEMINI_API_KEY. */
  apiKey?: string;
  vertexai?: boolean;
  project?: string;
  location?: string;
  timeoutMs?: number;

  temperature?: number;
  topP?: number;
  topK?: number;
  maxOutputTokens?: number;
  stopSequences?: string[];
  seed?: number;
  presencePenalty?: number;
  frequencyPenalty?: number;
  /** The SDK's `thinkingConfig`, e.g. `{ includeThoughts: true, thinkingBudget: 1024 }`. */
  thinking?: Record<string, any>;
}

/** Gemini, through the native API (AI Studio or Vertex AI). Needs `@google/genai`. */
export class ChatGoogle extends ChatBase {
  readonly options: ChatGoogleOptions;
  private client: GoogleGenAI | undefined;

  constructor(options: ChatGoogleOptions = {}) {
    super({ ...options, model: options.model ?? "gemini-2.5-flash" });
    this.options = options;
    this.client = options.client;
  }

  async getClient(): Promise<GoogleGenAI> {
    if (!this.client) {
      const o = this.options;
      const apiKey = o.apiKey ?? process.env.GOOGLE_API_KEY;
      const sdk = await loadSdk("@google/genai", () => import("@google/genai"));
      this.client = new sdk.GoogleGenAI(
        omitUndefined({
          apiKey: o.vertexai ? apiKey : requireKey(apiKey, "GEMINI_API_KEY"),
          vertexai: o.vertexai,
          project: o.project,
          location: o.location,
          httpOptions: o.timeoutMs === undefined ? undefined : { timeout: o.timeoutMs },
        }),
      );
    }
    return this.client;
  }

  private buildRequest(messages: readonly Message[], signal: AbortSignal | undefined): any {
    const o = this.options;
    const { system, rest } = splitSystem(messages);
    const format = this.responseFormat;
    const config: Record<string, any> = {
      abortSignal: signal,
      systemInstruction: system || undefined,
      temperature: o.temperature,
      topP: o.topP,
      topK: o.topK,
      maxOutputTokens: o.maxOutputTokens,
      stopSequences: o.stopSequences,
      seed: o.seed,
      presencePenalty: o.presencePenalty,
      frequencyPenalty: o.frequencyPenalty,
      thinkingConfig: o.thinking,
    };
    if (this.tools.length) {
      config.tools = [
        {
          functionDeclarations: this.tools.map((tool) => ({
            name: tool.name,
            description: tool.description,
            parametersJsonSchema: tool.parameters,
          })),
        },
      ];
      const forced = this.forcedToolName();
      if (forced) {
        config.toolConfig = { functionCallingConfig: { mode: "ANY", allowedFunctionNames: [forced] } };
      } else if (this.toolChoice) {
        const mode = typeof this.toolChoice === "string" ? MODES[this.toolChoice] : undefined;
        config.toolConfig = { functionCallingConfig: { mode: mode ?? "AUTO" } };
      }
    }
    if (format && !(isWireFormat(format) && format.type === "text")) {
      config.responseMimeType = "application/json";
      if (isZodSchema(format)) config.responseJsonSchema = toStrictSchema(toJsonSchema(format));
      else if (!isWireFormat(format)) config.responseJsonSchema = format;
      else if (format.json_schema) config.responseJsonSchema = format.json_schema.schema;
    }
    return { model: this.model, contents: formatMessages(rest), config: omitUndefined(config) };
  }

  override thinkingPartsOf(response: ModelResponse): ThinkingContent[] | null {
    const thinking = response.parts.filter((p) => p instanceof ThinkingContent);
    return thinking.length ? thinking : null;
  }

  async invoke(input: ModelInput, options: CallOptions = {}): Promise<ModelResponse> {
    const messages = toMessages(input);
    const parts: ResponsePart[] = [];
    let cutShort: CutShortReason | null = null;
    let usage: RequestUsage | null;
    try {
      const client = await this.getClient();
      const response = await client.models.generateContent(this.buildRequest(messages, options.signal));
      for (const candidate of response.candidates ?? []) {
        parts.push(...fromGoogleParts(candidate.content?.parts));
        cutShort ??= cutShortReason(candidate.finishReason);
      }
      usage = googleUsage(response.usageMetadata);
    } catch (error) {
      throw apiError("google", error);
    }
    const result = new ModelResponse({ parts, finishReason: finishReasonOf(parts, cutShort), usage });
    ensureUniqueCallIds(result.toolCalls, messages);
    if (this.responseFormat) result.parsed = parseFormatted(result.text, this.responseFormat);
    return result;
  }

  async *stream(
    input: ModelInput,
    options: CallOptions = {},
  ): AsyncGenerator<ModelResponse, void, undefined> {
    const messages = toMessages(input);
    const calls: ToolCall[] = [];
    let cutShort: CutShortReason | null = null;
    let usage: RequestUsage | null = null;
    try {
      const client = await this.getClient();
      const chunks = await client.models.generateContentStream(this.buildRequest(messages, options.signal));
      for await (const chunk of chunks) {
        const parts: ResponsePart[] = [];
        for (const candidate of chunk.candidates ?? []) {
          for (const part of fromGoogleParts(candidate.content?.parts)) {
            if (part instanceof ToolCall) calls.push(part);
            else parts.push(part);
          }
          cutShort = cutShortReason(candidate.finishReason) ?? cutShort;
        }
        usage = googleUsage(chunk.usageMetadata) ?? usage; // each chunk repeats the total so far
        if (parts.length) yield new ModelResponse({ parts });
      }
    } catch (error) {
      throw apiError("google", error);
    }
    ensureUniqueCallIds(calls, messages);
    yield new ModelResponse({
      parts: calls,
      finishReason: cutShort ?? (calls.length ? "tool_calls" : null),
      usage,
    });
  }
}

function googleUsage(usage: Record<string, any> | undefined): RequestUsage | null {
  if (!usage) return null;
  const thoughts = usage.thoughtsTokenCount;
  return new RequestUsage({
    inputTokens: usage.promptTokenCount ?? 0,
    outputTokens: usage.candidatesTokenCount ?? 0,
    cacheReadTokens: usage.cachedContentTokenCount ?? 0,
    details: thoughts ? { reasoning_tokens: thoughts } : {},
  });
}

function fromGoogleParts(parts: Part[] | undefined): ResponsePart[] {
  const result: ResponsePart[] = [];
  for (const part of parts ?? []) {
    const signature = part.thoughtSignature;
    if (part.thought && part.text) {
      result.push(new ThinkingContent(part.text, omitUndefined({ thought_signature: signature })));
    } else if (part.text) {
      result.push(new TextContent(part.text));
    } else if (part.functionCall) {
      const { id, name = "", args } = part.functionCall;
      result.push(
        new ToolCall({
          id,
          name,
          arguments: JSON.stringify(args ?? {}),
          extra: signature ? { google: { thought_signature: signature } } : undefined,
        }),
      );
    } else if (part.inlineData?.data) {
      const { data, mimeType = "application/octet-stream" } = part.inlineData;
      const [type, format] = mimeType.split("/");
      if (type === "image") result.push(new ImageContent({ data, mediaType: mimeType }));
      else if (type === "audio") result.push(new AudioContent({ data, format }));
      else result.push(new TextContent(`[inline ${mimeType}, ${Buffer.byteLength(data, "base64")} bytes]`));
    }
  }
  return result;
}

function formatMessages(messages: readonly Message[]): Content[] {
  const contents: Content[] = [];
  const toolNames = new Map<string | null, string>();
  let results: Part[] | null = null;
  for (const message of messages) {
    if (message.role === "tool") {
      // The results of one turn go back together, under the name of the function called.
      if (!results) {
        results = [];
        contents.push({ role: "user", parts: results });
      }
      results.push({
        functionResponse: omitUndefined({
          id: googleCallId(message.toolCallId),
          name: message.name ?? toolNames.get(message.toolCallId) ?? "",
          response: functionResponse(message.content),
        }),
      });
      continue;
    }
    results = null;
    const parts: Part[] = [];
    if (message.role === "assistant") {
      for (const { content, extra } of message.thinkingParts ?? []) {
        parts.push(
          omitUndefined({ text: content, thought: true, thoughtSignature: extra.thought_signature }),
        );
      }
    }
    if (Array.isArray(message.content)) parts.push(...message.content.map(toGooglePart));
    else if (message.content) parts.push({ text: message.content });
    for (const call of message.toolCalls ?? []) {
      toolNames.set(call.id, call.function.name);
      parts.push(
        omitUndefined({
          functionCall: omitUndefined({
            id: googleCallId(call.id),
            name: call.function.name,
            args: parseArguments(call.function.arguments),
          }),
          thoughtSignature: call.extra_content?.google?.thought_signature,
        }),
      );
    }
    if (parts.length) contents.push({ role: message.role === "assistant" ? "model" : "user", parts });
  }
  return contents;
}

/** Ids this library made up (`call_...`) mean nothing to Gemini. */
function googleCallId(id: string | null): string | undefined {
  return id && !id.startsWith("call_") ? id : undefined;
}

function functionResponse(content: Message["content"]): Record<string, any> {
  if (typeof content !== "string") return { result: content ?? "" };
  try {
    const data = JSON.parse(content);
    return isRecord(data) ? data : { result: data };
  } catch {
    return { result: content };
  }
}

function toGooglePart(part: MessagePart): Part {
  if (part instanceof TextContent) return { text: part.content };
  if (part instanceof AudioContent) {
    const mimeType = part.format === "pcm16" ? "audio/pcm" : `audio/${part.format}`;
    return { inlineData: { mimeType, data: part.data } };
  }
  if (part instanceof ImageContent || part instanceof FileContent) {
    if (part.url) return { fileData: { fileUri: part.url, mimeType: part.mediaType } };
    if (part.data) return { inlineData: { mimeType: part.mediaType, data: part.data } };
    throw new TypeError("Gemini takes images and files as a `url` (Files API URI) or base64 `data`.");
  }
  return part as Part;
}
