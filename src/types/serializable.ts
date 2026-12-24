const toSnake = (name: string) => name.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`);

/**
 * Base of the objects exchanged with the Python library.
 *
 * Fields are camelCase in memory and snake_case in `toDict()` / `JSON.stringify`.
 * Only the names of the object's own fields change: what they hold for the
 * application (`extra`, `metadata`, tool arguments) keeps its keys.
 */
export abstract class Serializable {
  toDict(): Record<string, any> {
    const dict: Record<string, any> = {};
    for (const [key, value] of Object.entries(this)) {
      if (value !== undefined && typeof value !== "function") dict[toSnake(key)] = toPlain(value);
    }
    return dict;
  }

  toJSON(): Record<string, any> {
    return this.toDict();
  }
}

/** Serializable objects and dates in `value` made plain; anything else is kept by reference. */
export function toPlain(value: any): any {
  if (value instanceof Serializable) return value.toDict();
  if (value instanceof Date) return value.toISOString();
  if (Array.isArray(value)) return value.map(toPlain);
  if (value !== null && typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype) {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, toPlain(v)]));
  }
  return value;
}
