/** First `end` UTF-16 units of `text`, without leaving half a surrogate pair. */
export function head(text: string, end: number): string {
  return trimSurrogates(text.slice(0, Math.max(end, 0)));
}

export function trimSurrogates(text: string): string {
  let start = 0;
  let end = text.length;
  if (end > 0 && isLow(text.charCodeAt(0))) start = 1;
  if (end > start && isHigh(text.charCodeAt(end - 1))) end -= 1;
  return start === 0 && end === text.length ? text : text.slice(start, end);
}

const isHigh = (code: number) => code >= 0xd800 && code <= 0xdbff;
const isLow = (code: number) => code >= 0xdc00 && code <= 0xdfff;

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message || error.name;
  return String(error);
}
