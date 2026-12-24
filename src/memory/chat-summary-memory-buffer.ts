import { ChatMemoryBuffer, type ChatMemoryBufferOptions } from "./chat-memory-buffer.js";
import { type CompactionStrategy, defaultStrategies, type Summarizer } from "./compaction.js";

export interface ChatSummaryMemoryBufferOptions extends ChatMemoryBufferOptions {
  /** The model that writes the summaries, typically cheaper than the agent's. Without tools nor format. */
  llm?: Summarizer;
  summary?: string;
}

/**
 * A `ChatMemoryBuffer` that summarizes the oldest messages before it drops any.
 * `get()` sends the rolling `summary` ahead of the messages. When the
 * summarizer fails, the oldest messages are dropped for that time.
 */
export class ChatSummaryMemoryBuffer extends ChatMemoryBuffer {
  llm: Summarizer | undefined;
  summary: string;

  constructor(options: ChatSummaryMemoryBufferOptions = {}) {
    super(options);
    this.llm = options.llm;
    this.summary = options.summary ?? "";
  }

  override reset(): void {
    super.reset();
    this.summary = "";
  }

  protected override settings(): ChatSummaryMemoryBufferOptions {
    return { ...super.settings(), llm: this.llm };
  }

  protected override getSummary(): string {
    return this.summary ?? ""; // read by the base constructor's checks
  }

  protected override setSummary(summary: string): void {
    this.summary = summary;
  }

  protected override defaultStrategies(): CompactionStrategy[] {
    return defaultStrategies(this.llm);
  }
}
