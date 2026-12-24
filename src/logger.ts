export type LogLevel = "debug" | "info" | "warn" | "error" | "silent";

export interface Logger {
  debug(message: string): void;
  info(message: string): void;
  warn(message: string): void;
  error(message: string): void;
}

const ORDER: Record<LogLevel, number> = { debug: 0, info: 1, warn: 2, error: 3, silent: 4 };

let level: LogLevel = "info";

// stderr for every level: stdout belongs to the application (a CLI, a stdio MCP server).
let sink: Logger = {
  debug: (m) => console.error(m),
  info: (m) => console.error(m),
  warn: (m) => console.warn(m),
  error: (m) => console.error(m),
};

const at =
  (name: Exclude<LogLevel, "silent">) =>
  (message: string): void => {
    if (ORDER[name] >= ORDER[level]) sink[name](message);
  };

export const logger: Logger = {
  debug: at("debug"),
  info: at("info"),
  warn: at("warn"),
  error: at("error"),
};

export function setLogLevel(value: LogLevel): void {
  level = value;
}

/** Send gwenflow's logs to the application's own logger (pino, winston...). */
export function setLogger(value: Logger): void {
  sink = value;
}
