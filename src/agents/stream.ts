import type { AgentEvent, AgentResponse } from "../types/response.js";

/**
 * The events of a run, as they happen. `response` fills up along the way and is
 * complete at the end. Leaving the loop early interrupts the run.
 */
export class AgentStream<T = unknown> implements AsyncIterable<AgentEvent> {
  readonly response: AgentResponse<T>;
  private readonly events: AsyncGenerator<AgentEvent, void, undefined>;
  private readonly controller: AbortController;
  private failure: { error: unknown } | null = null;

  /** @internal */
  constructor(
    events: AsyncGenerator<AgentEvent, void, undefined>,
    response: AgentResponse<T>,
    controller: AbortController,
  ) {
    this.events = events;
    this.response = response;
    this.controller = controller;
  }

  [Symbol.asyncIterator](): AsyncIterator<AgentEvent, void, undefined> {
    return {
      next: () => this.next(),
      return: async () => {
        this.abort();
        await this.events.return();
        return { done: true, value: undefined };
      },
    };
  }

  private async next(): Promise<IteratorResult<AgentEvent, void>> {
    try {
      return await this.events.next();
    } catch (error) {
      this.failure = { error };
      throw error;
    }
  }

  /** Interrupt the run: it ends with the finish reason `interrupted`. */
  abort(): void {
    this.controller.abort();
  }

  /** Run to the end, and return the response. */
  async finalResponse(): Promise<AgentResponse<T>> {
    if (this.failure) throw this.failure.error;
    while (!(await this.next()).done);
    return this.response;
  }
}
