import type {
  CallToolResult,
  Client,
  Tool as MCPToolDefinition,
  OAuthClientProvider,
  Transport,
} from "@modelcontextprotocol/client";
import { GwenflowError } from "../exceptions.js";
import { loadSdk } from "../llms/base.js";
import { logger } from "../logger.js";
import { isRecord, stableStringify } from "../utils/json.js";
import { errorMessage } from "../utils/text.js";
import { BaseTool, type ToolContext } from "./tool.js";

const PACKAGE = "@modelcontextprotocol/client";
/** The SDK gives up after a minute by default: a tool may take longer. */
const NO_TIMEOUT = 2 ** 31 - 1;
const SHUTDOWN_GRACE_MS = 5000;

/** An MCP server could not be reached. The message names the server and the cause. */
export class MCPConnectionError extends GwenflowError {}

/**
 * What an MCP server asks the user in the middle of a tool call: a form (`schema`,
 * the JSON Schema of the answer), or a page to open (`url`) for what must not go
 * through the model, such as a payment.
 */
export interface MCPElicitation {
  server: string;
  message: string;
  schema: Record<string, any> | null;
  url: string | null;
}

/** An object is the answer to a form, `true` accepts, `false` declines, `null` cancels. */
export type ElicitationAnswer = Record<string, any> | boolean | null | undefined;
export type ElicitationHandler = (request: MCPElicitation) => ElicitationAnswer | Promise<ElicitationAnswer>;

export interface MCPServerOptions {
  name?: string;
  /** Put before the names of the tools: `<prefix>_<tool>`. */
  toolPrefix?: string;
  /**
   * Attempts of a tool call. One by default: a call that failed may still have
   * been executed by the server.
   */
  maxRetries?: number;
  /** Answers what the server asks the user. Without it, the server is told it cannot ask. */
  elicitation?: ElicitationHandler;
  /** Time to connect. */
  timeoutMs?: number;
  /** Time to answer a request; no limit by default. */
  readTimeoutMs?: number;
}

type Headers = Record<string, string>;

export interface MCPServerHttpOptions extends MCPServerOptions {
  url: string;
  /** Headers of every request, or a function called before each of them (a token that expires). */
  headers?: Headers | (() => Headers | Promise<Headers>);
  /** An OAuth flow, or any object with a `token()` method, that answers a 401 and renews its token. */
  authProvider?: OAuthClientProvider | { token(): Promise<string | undefined> };
}

export interface MCPServerStdioOptions extends MCPServerOptions {
  command: string;
  args?: string[];
  env?: Record<string, string>;
  cwd?: string;
}

/** An MCP server whose tools an agent can use (`new Agent({ mcpServers: [...] })`). */
export abstract class MCPServer {
  readonly name: string;
  readonly toolPrefix: string | undefined;
  readonly maxRetries: number;
  protected abstract readonly protocol: "auto" | "legacy";
  protected readonly elicitation: ElicitationHandler | undefined;
  protected readonly timeoutMs: number | undefined;
  readonly readTimeoutMs: number | undefined;

  constructor(options: MCPServerOptions, defaultName: string, defaultTimeoutMs?: number) {
    this.name = options.name ?? defaultName;
    this.toolPrefix = options.toolPrefix;
    this.maxRetries = options.maxRetries ?? 1;
    this.elicitation = options.elicitation;
    this.timeoutMs = options.timeoutMs ?? defaultTimeoutMs;
    this.readTimeoutMs = options.readTimeoutMs;
  }

  protected abstract createTransport(): Promise<Transport>;

  /** Connect. An agent opens one session per run, for all of its calls; close it when done. */
  async openSession(): Promise<MCPSession> {
    const sdk = await loadSdk(PACKAGE, () => import("@modelcontextprotocol/client"));
    const client = new sdk.Client(
      { name: "gwenflow", version: "0.1.0" },
      {
        capabilities: this.elicitation ? { elicitation: { form: {}, url: {} } } : {},
        versionNegotiation: { mode: this.protocol },
      },
    );
    const { elicitation } = this;
    if (elicitation) {
      client.setRequestHandler("elicitation/create", (request) => this.elicit(elicitation, request.params));
    }
    try {
      const transport = await this.createTransport();
      await client.connect(transport, { timeout: this.timeoutMs ?? NO_TIMEOUT });
    } catch (error) {
      await client.close().catch(() => {});
      throw new MCPConnectionError(
        `MCP server ${this.name}: connection failed: ${this.describe(error, sdk)}`,
        {
          cause: error,
        },
      );
    }
    return new MCPSession(this, client);
  }

  /** The tools of the server, over a connection of their own for the listing and for each call. */
  async getTools(): Promise<BaseTool[]> {
    return this.withSession(async (session) => {
      const tools = await session.listTools();
      return tools.map((definition) => new MCPTool(this, definition));
    });
  }

  /** @internal */
  async withSession<R>(use: (session: MCPSession) => Promise<R>): Promise<R> {
    const session = await this.openSession();
    try {
      return await use(session);
    } finally {
      await session.close();
    }
  }

  private describe(error: unknown, sdk: typeof import("@modelcontextprotocol/client")): string {
    const chain = [...causes(error)];
    const http = chain.map(httpStatus).find((status) => status !== null);
    if (http) {
      const refused = http === 401 || http === 403;
      return `HTTP ${http}${refused ? " (the server refused the credentials: see `headers` and `authProvider`)" : ""}`;
    }
    if (error instanceof sdk.SdkError) {
      if (error.code === sdk.SdkErrorCode.RequestTimeout) {
        return `no answer to the handshake within ${(this.timeoutMs ?? 0) / 1000} s`;
      }
      if (error.code === sdk.SdkErrorCode.ConnectionClosed) {
        return "the server closed the connection before answering";
      }
    }
    // `fetch failed` says nothing: the cause under it does (ECONNREFUSED...).
    const root = chain.at(-1) as { code?: unknown } | undefined;
    const reasons = [errorMessage(error), errorMessage(root), root?.code].filter(
      (r) => typeof r === "string" && r,
    );
    return [...new Set(reasons)].join(": ");
  }

  private async elicit(handler: ElicitationHandler, params: Record<string, any>) {
    const url = params.url ?? null;
    let answer: ElicitationAnswer;
    try {
      answer = await handler({
        server: this.name,
        message: params.message,
        schema: params.requestedSchema ?? null,
        url,
      });
    } catch (error) {
      logger.warn(
        `MCP server ${this.name}: the elicitation handler failed, the request is cancelled: ${errorMessage(error)}`,
      );
    }
    if (answer === null || answer === undefined) return { action: "cancel" as const };
    if (answer === false) return { action: "decline" as const };
    if (answer === true)
      return url ? { action: "accept" as const } : { action: "accept" as const, content: {} };
    return { action: "accept" as const, content: answer };
  }
}

/** An open connection to an MCP server. */
export class MCPSession {
  private open = true;

  /** @internal */
  constructor(
    readonly server: MCPServer,
    private readonly client: Client,
  ) {
    client.onclose = () => {
      if (this.open) logger.warn(`MCP server ${server.name}: connection lost`);
      this.open = false;
    };
  }

  get alive(): boolean {
    return this.open;
  }

  async listTools(): Promise<MCPToolDefinition[]> {
    const { tools } = await this.client.listTools(undefined, { timeout: this.timeout });
    return tools;
  }

  async callTool(definition: MCPToolDefinition, args: Record<string, any>, signal?: AbortSignal) {
    return this.client.callTool(
      { name: definition.name, arguments: args },
      { timeout: this.timeout, signal, toolDefinition: definition },
    );
  }

  /** The tools of the server, called through this session as long as it is open. */
  async getTools(): Promise<BaseTool[]> {
    const tools = await this.listTools();
    return tools.map((definition) => new MCPTool(this.server, definition, this));
  }

  async close(): Promise<void> {
    if (!this.open) return;
    this.open = false;
    let timer: NodeJS.Timeout | undefined;
    const late = new Promise<void>((resolve) => {
      timer = setTimeout(resolve, SHUTDOWN_GRACE_MS);
    });
    await Promise.race([this.client.close().catch(() => {}), late]);
    clearTimeout(timer);
  }

  private get timeout(): number {
    return this.server.readTimeoutMs ?? NO_TIMEOUT;
  }
}

/** An error and what it comes from, the deepest last. */
function* causes(error: unknown): Generator<unknown> {
  for (let current = error, depth = 0; current && depth < 10; depth++) {
    yield current;
    const { cause, data, errors } = current as { cause?: unknown; data?: any; errors?: unknown[] };
    current = cause ?? data?.cause ?? errors?.[0];
  }
}

/** The HTTP status an error of the SDK carries: `status`, or `code` for the SSE transport. */
function httpStatus(error: unknown): number | null {
  const { status, code } = error as { status?: unknown; code?: unknown };
  const value = status ?? code;
  return typeof value === "number" && value >= 400 && value < 600 ? value : null;
}

class MCPTool extends BaseTool {
  constructor(
    private readonly server: MCPServer,
    private readonly definition: MCPToolDefinition,
    private readonly session?: MCPSession,
  ) {
    super({
      name: server.toolPrefix ? `${server.toolPrefix}_${definition.name}` : definition.name,
      description: definition.description,
      parameters: definition.inputSchema as Record<string, any>,
      maxRetries: server.maxRetries,
    });
  }

  protected async execute(args: Record<string, any>, { signal }: ToolContext): Promise<string> {
    const call = (session: MCPSession) => session.callTool(this.definition, args, signal);
    const result = this.session?.alive ? await call(this.session) : await this.server.withSession(call);
    return resultToText(result);
  }
}

/** What the server returned, said once, for the model. */
export function resultToText(result: CallToolResult): string {
  const { structuredContent, isError, content: blocks = [] } = result;
  const structured = structuredContent === undefined ? {} : { structuredContent };
  if (isError) return JSON.stringify({ isError: true, content: blocks, ...structured });
  if (structuredContent !== undefined) {
    // Servers also send structured content as text, for the clients that do not read it.
    if (blocks.every((b) => b.type === "text" && repeats(b.text, structuredContent))) {
      return JSON.stringify(structuredContent);
    }
    return JSON.stringify({ ...(blocks.length === 1 ? blocks[0] : { content: blocks }), ...structured });
  }
  if (!blocks.length) return "";
  return JSON.stringify(blocks.length === 1 ? blocks[0] : blocks);
}

/** Whether a text is the structured content again, or the bare value of a `{ result: value }`. */
function repeats(text: string, structured: unknown): boolean {
  const values = [structured];
  if (isRecord(structured) && Object.keys(structured).join() === "result") values.push(structured.result);
  if (values.includes(text)) return true;
  try {
    const parsed = stableStringify(JSON.parse(text));
    return values.some((value) => stableStringify(value) === parsed);
  } catch {
    return false;
  }
}

abstract class MCPServerHttp extends MCPServer {
  readonly url: URL;
  private readonly headers: MCPServerHttpOptions["headers"];
  protected readonly authProvider: MCPServerHttpOptions["authProvider"];

  constructor(options: MCPServerHttpOptions, kind: string, defaultTimeoutMs: number) {
    // An OAuth flow may wait for the user in a browser: it has its own limits.
    super(options, `${kind}:${options.url}`, options.authProvider ? undefined : defaultTimeoutMs);
    this.url = new URL(options.url);
    this.headers = options.headers;
    this.authProvider = options.authProvider;
  }

  /** `fetch` with the headers of this server, which an authorization server elsewhere must not get. */
  protected readonly fetch = async (url: string | URL, init?: RequestInit): Promise<Response> => {
    if (!this.headers || new URL(url).origin !== this.url.origin) return fetch(url, init);
    const headers = new globalThis.Headers(init?.headers);
    const own = typeof this.headers === "function" ? await this.headers() : this.headers;
    for (const [name, value] of Object.entries(own)) headers.set(name, value);
    return fetch(url, { ...init, headers });
  };
}

/** An MCP server over Streamable HTTP. */
export class MCPServerStreamableHttp extends MCPServerHttp {
  protected readonly protocol = "auto";

  constructor(options: MCPServerHttpOptions) {
    super(options, "streamable_http", 30_000);
  }

  protected async createTransport(): Promise<Transport> {
    const { StreamableHTTPClientTransport } = await import("@modelcontextprotocol/client");
    const transport = new StreamableHTTPClientTransport(this.url, {
      fetch: this.fetch,
      authProvider: this.authProvider,
    });
    // Tell the server the session is over, instead of leaving it to expire.
    const close = transport.close.bind(transport);
    transport.close = async () => {
      if (transport.sessionId) await transport.terminateSession().catch(() => {});
      await close();
    };
    return transport;
  }
}

/** An MCP server over the older HTTP + SSE transport. */
export class MCPServerSse extends MCPServerHttp {
  protected readonly protocol = "legacy";

  constructor(options: MCPServerHttpOptions) {
    super(options, "sse", 5000);
  }

  protected async createTransport(): Promise<Transport> {
    const { SSEClientTransport } = await import("@modelcontextprotocol/client");
    return new SSEClientTransport(this.url, { fetch: this.fetch, authProvider: this.authProvider });
  }
}

/** An MCP server run as a local command. */
export class MCPServerStdio extends MCPServer {
  protected readonly protocol = "auto";
  private readonly command: Pick<MCPServerStdioOptions, "command" | "args" | "env" | "cwd">;

  constructor({ command, args, env, cwd, ...options }: MCPServerStdioOptions) {
    super(options, `stdio:${command}`);
    this.command = { command, args, env, cwd };
  }

  protected async createTransport(): Promise<Transport> {
    const { StdioClientTransport } = await import("@modelcontextprotocol/client/stdio");
    return new StdioClientTransport(this.command);
  }
}
