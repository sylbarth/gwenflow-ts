import {
  AudioContent,
  FileContent,
  ImageContent,
  Message,
  type MessageLike,
  type MessagePart,
  TextContent,
  type ThinkingContent,
} from "../types/message.js";
import { newId } from "../utils/ids.js";
import { safeStringify } from "../utils/json.js";
import { countTextTokens, type TokenizerFn } from "../utils/tokens.js";

// Rough costs of what is not text, on the high side so that the history stays within its budget.
const IMAGE_TOKENS_LOW = 85;
const IMAGE_TOKENS_HIGH = 1100;
const AUDIO_TOKENS_PER_SECOND = 50;
const AUDIO_BASE64_CHARS_PER_SECOND = 32_000;
const FILE_TOKENS = 500;
const ENVELOPE_TOKENS = 4;

export interface BaseChatMemoryOptions {
  id?: string;
  systemPrompt?: string;
  messages?: readonly MessageLike[];
  /** Counts the tokens of a text; cl100k_base by default. */
  tokenizer?: TokenizerFn;
}

interface CachedCount {
  content: Message["content"];
  toolCalls: Message["toolCalls"];
  thinkingParts: Message["thinkingParts"];
  tokens: number;
}

export class BaseChatMemory {
  id: string;
  systemPrompt: string | null;
  messages: Message[];
  readonly tokenizer: TokenizerFn;
  private readonly counts = new WeakMap<Message, CachedCount>();

  constructor(options: BaseChatMemoryOptions = {}) {
    this.id = options.id ?? newId();
    this.systemPrompt = options.systemPrompt ?? null;
    this.messages = (options.messages ?? []).map(Message.from);
    this.tokenizer = options.tokenizer ?? countTextTokens;
  }

  reset(): void {
    this.messages = [];
  }

  /** The whole history, system prompt first. */
  getAll(): Message[] {
    return [...this.systemMessages(), ...this.messages];
  }

  addMessage(message: MessageLike): void {
    this.messages.push(Message.from(message));
  }

  addMessages(messages: readonly MessageLike[]): void {
    for (const message of messages) this.addMessage(message);
  }

  protected systemMessages(): Message[] {
    return this.systemPrompt ? [new Message({ role: "system", content: this.systemPrompt })] : [];
  }

  /** Estimated tokens of a message, with everything the provider is sent. */
  protected countMessage = (message: Message): number => {
    const { content, toolCalls, thinkingParts } = message;
    const cached = this.counts.get(message);
    if (
      cached?.content === content &&
      cached.toolCalls === toolCalls &&
      cached.thinkingParts === thinkingParts
    ) {
      return cached.tokens;
    }
    const count = this.tokenizer;
    let tokens = ENVELOPE_TOKENS + count(message.name ?? "") + count(message.toolCallId ?? "");
    if (Array.isArray(content)) {
      for (const part of content) tokens += this.countPart(part);
    } else {
      tokens += count(content ?? "");
    }
    for (const call of toolCalls ?? []) tokens += count(safeStringify(call));
    for (const part of thinkingParts ?? []) tokens += this.countThinking(part);
    this.counts.set(message, { content, toolCalls, thinkingParts, tokens });
    return tokens;
  };

  protected countMessages(messages: readonly Message[]): number {
    return messages.reduce((total, message) => total + this.countMessage(message), 0);
  }

  private countPart(part: MessagePart): number {
    if (part instanceof TextContent) return this.tokenizer(part.content);
    if (part instanceof ImageContent) return part.detail === "high" ? IMAGE_TOKENS_HIGH : IMAGE_TOKENS_LOW;
    if (part instanceof AudioContent) {
      if (part.transcript) return this.tokenizer(part.transcript);
      const seconds = Math.max(1, part.data.length / AUDIO_BASE64_CHARS_PER_SECOND);
      return Math.floor(seconds * AUDIO_TOKENS_PER_SECOND);
    }
    if (part instanceof FileContent) return Math.max(FILE_TOKENS, Math.floor((part.data?.length ?? 0) / 4));
    return this.tokenizer(safeStringify(part));
  }

  /** `extra` counts: a block signature is a large blob, sent back verbatim. */
  private countThinking(part: ThinkingContent): number {
    const extra = Object.keys(part.extra).length ? this.tokenizer(safeStringify(part.extra)) : 0;
    return this.tokenizer(part.content) + extra;
  }
}
