import { GwenflowError } from "../exceptions.js";
import { logger } from "../logger.js";
import type { ContextUsage } from "../types/context.js";
import { Message, TextContent } from "../types/message.js";
import { AgentUsage } from "../types/usage.js";
import { errorMessage } from "../utils/text.js";
import { keepTokensFromText } from "../utils/tokens.js";
import { BaseChatMemory, type BaseChatMemoryOptions } from "./base.js";
import {
  type CompactionRecord,
  type CompactionStrategy,
  callsById,
  clearedResult,
  defaultStrategies,
  describeCall,
  duplicateResult,
  newCompactionContext,
  protectedIndexes,
} from "./compaction.js";

const DEFAULT_TOKEN_LIMIT = 6144;
const DEFAULT_CONTEXT_WINDOW = 128_000;
/** Share of the window that triggers the compaction of an agent's default buffer. */
export const DEFAULT_MAX_FRACTION = 0.85;
/** Where a compaction stops, as a share of the limit: the gap keeps the prompt cache valid between two. */
const DEFAULT_TARGET_RATIO = 0.7;
const MAX_COMPACTION_RECORDS = 20;
/** A message bigger than this share of the budget is cut in the window that is sent. */
const MAX_MESSAGE_SHARE = 0.5;

// Calibration of the local estimate on the provider's own count.
const MIN_TOKEN_SCALE = 0.7;
const MAX_TOKEN_SCALE = 4;
const MIN_CALIBRATION_TOKENS = 256;
const TOKEN_SCALE_DECAY = 0.8;

export interface ChatMemoryBufferOptions extends BaseChatMemoryOptions {
  /** Budget of a request in tokens, system prompt and tool schemas included. Excludes `maxFraction`. */
  tokenLimit?: number;
  /** Budget as a share of the model's context window. Excludes `tokenLimit`. */
  maxFraction?: number;
  /** Where a compaction stops, in tokens or as a share of the window. By default 70% of the limit. */
  targetTokens?: number;
  targetFraction?: number;
  contextWindow?: number;
  keepRecentToolResults?: number;
  minClearedToolResultTokens?: number;
  /** Compaction tiers, cheapest first. */
  strategies?: CompactionStrategy[];
}

/**
 * A history kept within a token budget.
 *
 * `compact()` rewrites the stored history when the next request would exceed
 * `limit()`, tier by tier (see `defaultStrategies`), down to `target()`. The
 * agent calls it before each request. `get()` is a pure read that returns the
 * messages to send: the history as is when it fits, else a window made on
 * copies that always holds the first user message, the last one and the pinned ones.
 */
export class ChatMemoryBuffer extends BaseChatMemory {
  readonly tokenLimit: number | undefined;
  readonly maxFraction: number | undefined;
  readonly targetTokens: number | undefined;
  readonly targetFraction: number | undefined;
  /** Window of the model the next request goes to; the agent keeps it up to date. */
  contextWindow: number | null;
  /** Whether that window is known or assumed. */
  contextWindowResolved = true;
  /** Tokens of the request outside the messages: the tool schemas. */
  reservedTokens = 0;
  /** The provider's token count over the local estimate, learned from each call. */
  tokenScale = 1;
  keepRecentToolResults: number;
  minClearedToolResultTokens: number;
  strategies: CompactionStrategy[] | undefined;
  /** What the last compactions did, most recent last. */
  readonly compactions: CompactionRecord[] = [];
  /** Usage of every compaction so far; `reset()` keeps it. */
  readonly usage = new AgentUsage();

  /** What the provider counted for the last request and its reply, and the number of messages this covers. */
  private anchor: { tokens: number; messages: number } | null = null;
  private pendingUsage = new AgentUsage();

  constructor(options: ChatMemoryBufferOptions = {}) {
    super(options);
    const { tokenLimit, maxFraction, targetTokens, targetFraction } = options;
    if (tokenLimit !== undefined && maxFraction !== undefined) {
      throw new Error("tokenLimit and maxFraction are exclusive: pass one of them.");
    }
    if (maxFraction !== undefined && !(maxFraction > 0 && maxFraction <= 1)) {
      throw new Error(`maxFraction must be in (0, 1], got ${maxFraction}.`);
    }
    if (targetTokens !== undefined && targetFraction !== undefined) {
      throw new Error("targetTokens and targetFraction are exclusive: pass one of them.");
    }
    this.tokenLimit = maxFraction === undefined ? (tokenLimit ?? DEFAULT_TOKEN_LIMIT) : undefined;
    this.maxFraction = maxFraction;
    this.targetTokens = targetTokens;
    this.targetFraction = targetFraction;
    this.contextWindow = options.contextWindow ?? null;
    this.keepRecentToolResults = options.keepRecentToolResults ?? 3;
    this.minClearedToolResultTokens = options.minClearedToolResultTokens ?? 200;
    this.strategies = options.strategies;
    if (this.target() >= this.limit()) {
      throw new Error(`The compaction target (${this.target()}) must be below the limit (${this.limit()}).`);
    }
  }

  private get window(): number {
    return this.contextWindow ?? DEFAULT_CONTEXT_WINDOW;
  }

  /** Budget of a request, in the provider's tokens. */
  limit(): number {
    return Math.floor(this.maxFraction === undefined ? this.tokenLimit! : this.window * this.maxFraction);
  }

  /** Where a compaction stops, in the provider's tokens. */
  target(): number {
    if (this.targetTokens !== undefined) return Math.floor(this.targetTokens);
    if (this.targetFraction !== undefined) return Math.floor(this.window * this.targetFraction);
    return Math.floor(this.limit() * DEFAULT_TARGET_RATIO);
  }

  override reset(): void {
    super.reset();
    this.anchor = null;
  }

  /** An empty buffer with the same settings. */
  fresh(): ChatMemoryBuffer {
    const Buffer = this.constructor as new (options: ChatMemoryBufferOptions) => ChatMemoryBuffer;
    const buffer = new Buffer(this.settings());
    buffer.contextWindowResolved = this.contextWindowResolved;
    return buffer;
  }

  protected settings(): ChatMemoryBufferOptions {
    return {
      tokenizer: this.tokenizer,
      tokenLimit: this.tokenLimit,
      maxFraction: this.maxFraction,
      targetTokens: this.targetTokens,
      targetFraction: this.targetFraction,
      contextWindow: this.contextWindow ?? undefined,
      keepRecentToolResults: this.keepRecentToolResults,
      minClearedToolResultTokens: this.minClearedToolResultTokens,
      strategies: this.strategies,
    };
  }

  /** Text standing for the messages summarized so far; empty in this class. */
  protected getSummary(): string {
    return "";
  }

  protected setSummary(_summary: string): void {}

  protected summaryMessage(summary: string): Message | null {
    if (!summary) return null;
    return new Message({
      role: "assistant",
      content:
        "Summary of the earlier conversation (older messages were compressed; " +
        `what follows is second-hand, verify before relying on details):\n\n${summary}`,
    });
  }

  protected defaultStrategies(): CompactionStrategy[] {
    return defaultStrategies();
  }

  /**
   * Learn from what the provider counted for the request made of `window`. Call
   * it once the reply is stored: only the messages added later are estimated.
   */
  observeUsage(window: readonly Message[], inputTokens: number, outputTokens = 0): void {
    if (inputTokens <= 0) return;
    const estimated = this.countMessages(window) + this.reservedTokens;
    if (estimated >= MIN_CALIBRATION_TOKENS) {
      const ratio = Math.min(Math.max(inputTokens / estimated, MIN_TOKEN_SCALE), MAX_TOKEN_SCALE);
      // An under-estimate is corrected at once, an over-estimate slowly.
      this.tokenScale =
        ratio > this.tokenScale
          ? ratio
          : TOKEN_SCALE_DECAY * this.tokenScale + (1 - TOKEN_SCALE_DECAY) * ratio;
    }
    this.anchor = { tokens: inputTokens + outputTokens, messages: this.messages.length };
  }

  private validAnchor() {
    return this.anchor && this.anchor.messages <= this.messages.length ? this.anchor : null;
  }

  /** Local tokens of a request made of `messages` after `summary`. */
  private estimate(messages: readonly Message[], summary: string): number {
    const summaryMessage = this.summaryMessage(summary);
    return (
      this.reservedTokens +
      this.countMessages(this.systemMessages()) +
      (summaryMessage ? this.countMessage(summaryMessage) : 0) +
      this.countMessages(messages)
    );
  }

  /** The provider's tokens the next request would hold if the history went as is. */
  usedTokens(): number {
    const anchor = this.validAnchor();
    if (anchor) {
      const added = this.countMessages(this.messages.slice(anchor.messages));
      return anchor.tokens + Math.floor(added * this.tokenScale);
    }
    return Math.floor(this.estimate(this.messages, this.getSummary()) * this.tokenScale);
  }

  contextUsage(): ContextUsage {
    const usedTokens = this.usedTokens();
    return {
      usedTokens,
      windowTokens: this.window,
      limitTokens: this.limit(),
      fraction: usedTokens / this.window,
      resolved: this.contextWindowResolved,
      anchored: this.validAnchor() !== null,
    };
  }

  /**
   * Rewrite the history so that the next request fits; null when nothing changed.
   * A tier that fails is skipped: the last one always works.
   */
  async compact(): Promise<CompactionRecord | null> {
    if (!this.messages.length) return null;
    const tokensBefore = this.usedTokens();
    const over = tokensBefore > this.limit();
    const target = Math.ceil(this.target() / this.tokenScale);
    const summaryBefore = this.getSummary();
    const context = newCompactionContext({
      count: this.countMessage,
      tokenizer: this.tokenizer,
      excess: over ? Math.ceil((tokensBefore - this.target()) / this.tokenScale) : 0,
      budget: this.budget(),
      summary: summaryBefore,
    });
    const before = [...this.messages];
    let messages = before;
    const applied: string[] = [];
    for (const tier of this.strategies ?? this.defaultStrategies()) {
      if (!tier.always && !(over && context.excess > 0)) continue;
      let candidate: Message[];
      try {
        candidate = await tier.compact(messages, context);
      } catch (error) {
        logger.warn(
          `Compaction tier '${tier.name}' failed, moving on to the next one: ${errorMessage(error)}`,
        );
        continue;
      }
      if (candidate === messages) continue;
      messages = candidate;
      applied.push(tier.name);
      if (over) context.excess = this.estimate(messages, context.summary) - target;
    }
    this.usage.add(context.usage);
    this.pendingUsage.add(context.usage);
    if (!applied.length) return null;

    if (context.summary !== summaryBefore) this.setSummary(context.summary);
    this.messages = messages;
    this.anchor = null;
    const survivors = new Set(messages);
    const record: CompactionRecord = {
      strategies: applied,
      messagesBefore: before.length,
      messagesAfter: messages.length,
      tokensBefore,
      tokensAfter: this.usedTokens(),
      notes: context.notes,
      removed: before.filter((m) => !survivors.has(m)),
    };
    this.compactions.push(record);
    this.compactions.splice(0, this.compactions.length - MAX_COMPACTION_RECORDS);
    return record;
  }

  /** The usage of the compactions since the last call; the agent adds it to its run. */
  drainUsage(): AgentUsage {
    const drained = this.pendingUsage;
    this.pendingUsage = new AgentUsage();
    return drained;
  }

  /** Local tokens left for the conversation. */
  private budget(): number {
    const limit = Math.floor(this.limit() / this.tokenScale);
    if (this.countMessages(this.systemMessages()) > limit) {
      throw new GwenflowError(`The system prompt alone exceeds the token limit (${this.limit()}).`);
    }
    const budget = limit - this.estimate([], this.getSummary());
    if (budget <= 0) {
      logger.warn(
        `System prompt, tool schemas and summary fill the whole context (${limit - budget} of ${limit} tokens): ` +
          "no room left for the conversation.",
      );
    }
    return Math.max(budget, 0);
  }

  /** The messages to send to the model. */
  get(): Message[] {
    const budget = this.budget();
    const summary = this.summaryMessage(this.getSummary());
    const before = [...this.systemMessages(), ...(summary ? [summary] : [])];
    if (!this.messages.length) return before;

    const history = this.shrink(budget);
    const { start, anchor, tokens } = this.locateWindow(history, budget);
    const pulled = protectedIndexes(history);
    if (anchor !== -1) pulled.add(anchor);
    const kept = history.filter((_, index) => index >= start || pulled.has(index));
    if (!kept.length) {
      logger.warn("Token limit exceeded: no message left to send.");
    } else if (tokens > budget) {
      logger.warn(`Token limit exceeded: sending the current turn anyway (${tokens} > ${budget} tokens).`);
    }
    return [...before, ...kept];
  }

  /** A history that does not fit, with lighter tool results and its largest messages cut. */
  private shrink(budget: number): Message[] {
    const history = [...this.messages];
    let total = this.countMessages(history);
    if (total > budget) {
      const calls = callsById(history);
      const results = history.flatMap((m, i) => (m.role === "tool" && calls.has(m.toolCallId) ? [i] : []));
      const replace = (index: number, content: string) => {
        const stub = history[index]!.with({ content });
        total += this.countMessage(stub) - this.countMessage(history[index]!);
        history[index] = stub;
      };
      // Calls made again later with the same arguments, then the oldest results until it fits.
      const seen = new Set<string>();
      for (const index of [...results].reverse()) {
        const call = calls.get(history[index]!.toolCallId)!;
        const key = describeCall(call, Number.POSITIVE_INFINITY);
        if (seen.has(key) && this.countMessage(history[index]!) >= this.minClearedToolResultTokens) {
          replace(index, duplicateResult(call));
        }
        seen.add(key);
      }
      for (const index of results.slice(0, Math.max(results.length - this.keepRecentToolResults, 0))) {
        if (total <= budget) break;
        const tokens = this.countMessage(history[index]!);
        if (tokens < this.minClearedToolResultTokens) continue;
        replace(index, clearedResult(calls.get(history[index]!.toolCallId)!, tokens));
      }
    }
    const maxTokens = Math.floor(MAX_MESSAGE_SHARE * budget);
    if (maxTokens <= 0) return history;
    return history.map((m) => (this.countMessage(m) > maxTokens ? this.cutText(m, maxTokens) : m));
  }

  /** Only free text is cut: other parts, tool calls and thinking would not survive it. */
  private cutText(message: Message, maxTokens: number): Message {
    const { content } = message;
    if (typeof content === "string") {
      return message.with({ content: keepTokensFromText(content, maxTokens, this.tokenizer) });
    }
    const texts = content?.filter((part) => part instanceof TextContent).length;
    if (!content || !texts) return message;
    const share = Math.floor(maxTokens / texts);
    return message.with({
      content: content.map((part) =>
        part instanceof TextContent
          ? new TextContent(keepTokensFromText(part.content, share, this.tokenizer))
          : part,
      ),
    });
  }

  /** The longest end of the history that fits, leaving room for the last user message. */
  private locateWindow(history: readonly Message[], budget: number) {
    const counts = history.map(this.countMessage);
    let start = history.length;
    let tokens = 0;
    while (start > 0 && tokens + counts[start - 1]! <= budget) tokens += counts[--start]!;

    // A request without its task is worse than a short one.
    const anchor = history.findLastIndex((m) => m.role === "user");
    if (anchor !== -1 && start > anchor) {
      tokens += counts[anchor]!;
      while (tokens > budget && start < history.length - 1) tokens -= counts[start++]!;
    }
    // A tool result without its call would be refused.
    while (history[start]?.role === "tool") tokens -= counts[start++]!;
    return { start, anchor, tokens };
  }
}
