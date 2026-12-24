/** Wait `ms`; resolves early when `signal` aborts (the caller checks the signal). */
export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve();
    const done = () => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    signal?.addEventListener("abort", done, { once: true });
  });
}

/** Bounds how many tasks run at once. */
export class Semaphore {
  private free: number;
  private readonly waiting: Array<() => void> = [];

  constructor(slots: number) {
    this.free = slots;
  }

  async acquire(): Promise<void> {
    if (this.free > 0) {
      this.free -= 1;
      return;
    }
    await new Promise<void>((resolve) => this.waiting.push(resolve));
  }

  release(): void {
    const next = this.waiting.shift();
    if (next) next();
    else this.free += 1;
  }
}

/** Items pushed by producers, awaited by one consumer. */
export class EventQueue<T> {
  private items: T[] = [];
  private wake: (() => void) | undefined;

  push(item: T): void {
    this.items.push(item);
    this.wake?.();
  }

  drain(): T[] {
    const items = this.items;
    this.items = [];
    return items;
  }

  /** Resolves when an item is available, or when `until` settles. */
  async wait(until: Promise<unknown>): Promise<void> {
    if (this.items.length) return;
    const arrived = new Promise<void>((resolve) => {
      this.wake = resolve;
    });
    const settled = until.then(
      () => undefined,
      () => undefined,
    );
    await Promise.race([arrived, settled]);
    this.wake = undefined;
  }
}

/** `promise`, or a rejection with the reason of `signal` as soon as it aborts. */
export function raceAbort<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const abort = () => reject(signal.reason);
    if (signal.aborted) abort();
    signal.addEventListener("abort", abort, { once: true });
    promise.then(resolve, reject).finally(() => signal.removeEventListener("abort", abort));
  });
}

/** The items of `source` until `signal` aborts, which throws its reason. */
export async function* untilAborted<T>(source: AsyncIterable<T>, signal: AbortSignal): AsyncGenerator<T> {
  const iterator = source[Symbol.asyncIterator]();
  let done = false;
  try {
    for (;;) {
      const item = await raceAbort(Promise.resolve(iterator.next()), signal);
      done = item.done ?? false;
      if (done) return;
      yield item.value;
    }
  } finally {
    // Not awaited: a source that ignores the signal would hold the caller here.
    if (!done) Promise.resolve(iterator.return?.()).catch(() => {});
  }
}
