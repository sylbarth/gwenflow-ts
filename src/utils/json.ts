/**
 * The JSON value a model wrote: the text itself, or the object or the array
 * inside it, whichever starts first, with fences and prose around it ignored.
 */
export function parseJson(text: string): unknown {
  const object = /\{[\s\S]*\}/.exec(text);
  const array = /\[[\s\S]*\]/.exec(text);
  const inside = [object, array].filter((match) => match !== null).sort((a, b) => a.index - b.index);
  const candidates = [text, ...inside.map((match) => match[0])];
  for (const candidate of candidates) {
    try {
      if (candidate) return JSON.parse(candidate);
    } catch {
      // Try the next one.
    }
  }
  throw new Error(`Could not find valid JSON in: ${text}`);
}

export function isRecord(value: unknown): value is Record<string, any> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** `JSON.stringify` with sorted keys: two equal argument objects give the same text. */
export function stableStringify(value: unknown): string {
  return (
    JSON.stringify(value, (_key, item) =>
      isRecord(item) && Object.getPrototypeOf(item) === Object.prototype
        ? Object.fromEntries(Object.entries(item).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)))
        : item,
    ) ?? ""
  );
}

/** `JSON.stringify` that never throws (cycles, BigInt). */
export function safeStringify(value: unknown): string {
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}
