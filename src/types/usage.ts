import { Serializable } from "./serializable.js";

const COUNTERS = [
  "inputTokens",
  "cacheWriteTokens",
  "cacheReadTokens",
  "outputTokens",
  "inputAudioTokens",
  "cacheAudioReadTokens",
  "outputAudioTokens",
] as const;

export type RequestUsageInit = Partial<Pick<RequestUsage, (typeof COUNTERS)[number] | "details">>;

/** Tokens of one LLM call. `inputTokens` includes the tokens read from and written to the cache. */
export class RequestUsage extends Serializable {
  inputTokens = 0;
  cacheWriteTokens = 0;
  cacheReadTokens = 0;
  outputTokens = 0;
  inputAudioTokens = 0;
  cacheAudioReadTokens = 0;
  outputAudioTokens = 0;
  /** Provider-specific counts, e.g. `reasoning_tokens`. */
  details: Record<string, number> = {};

  constructor(init: RequestUsageInit = {}) {
    super();
    for (const key of COUNTERS) this[key] = init[key] ?? 0;
    this.details = { ...init.details };
  }

  get totalTokens(): number {
    return this.inputTokens + this.outputTokens;
  }

  /** Add the tokens of `other`, e.g. the usage of the next chunk of a stream. */
  accumulate(other: RequestUsage): void {
    for (const key of COUNTERS) this[key] += other[key];
    for (const [key, value] of Object.entries(other.details)) {
      if (typeof value === "number") this.details[key] = (this.details[key] ?? 0) + value;
    }
  }
}

/** Usage of an agent run: its tokens, the LLM calls it made and the tools it ran. */
export class AgentUsage extends RequestUsage {
  requests = 0;
  toolCalls = 0;

  /** Fold one LLM call (counted as a request) or another run. */
  add(other: RequestUsage | AgentUsage | null | undefined): void {
    if (other instanceof AgentUsage) {
      this.requests += other.requests;
      this.toolCalls += other.toolCalls;
    } else {
      this.requests += 1;
    }
    if (other) this.accumulate(other);
  }
}
