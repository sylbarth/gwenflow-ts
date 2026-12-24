/** Context window of a model; `resolved` is false when it is assumed rather than known. */
export interface ContextWindowInfo {
  tokens: number;
  resolved: boolean;
  source: "contextWindow" | "server" | "table" | "fallback" | "default";
}

/** Size of the next request, as the memory buffer sees it. */
export interface ContextUsage {
  usedTokens: number;
  /** The model's context window. */
  windowTokens: number;
  /** The budget the buffer compacts to. */
  limitTokens: number;
  /** Share of the window the next request would use. */
  fraction: number;
  /** Whether the window is known or assumed. */
  resolved: boolean;
  /** Whether `usedTokens` starts from the usage the provider last reported. */
  anchored: boolean;
}
