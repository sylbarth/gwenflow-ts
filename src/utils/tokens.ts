import { countTokens } from "gpt-tokenizer/encoding/cl100k_base";

export type TokenizerFn = (text: string) => number;

const OPTIONS = { disallowedSpecial: new Set<string>() };

/** Tokens of `text` in cl100k_base; text that looks like a special token is plain text. */
export const countTextTokens: TokenizerFn = (text) => (text ? countTokens(text, OPTIONS) : 0);

/** The longest word-boundary prefix of `text` that fits in `limit` tokens (binary search). */
export function keepTokensFromText(text: string, limit: number, tokenizer: TokenizerFn): string {
  if (limit <= 0 || !text) return "";
  if (tokenizer(text) <= limit) return text;
  const words = text.split(" ");
  let low = 0; // always fits
  let high = words.length; // never fits
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    if (tokenizer(words.slice(0, mid).join(" ")) <= limit) low = mid;
    else high = mid;
  }
  return words.slice(0, low).join(" ");
}
