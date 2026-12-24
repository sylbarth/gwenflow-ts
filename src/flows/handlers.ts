import { spawn } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { Agent } from "../agents/agent.js";
import { UserError } from "../exceptions.js";
import { DEFAULT_MODEL, makeLlm, makeTools } from "../registry.js";
import { isRecord } from "../utils/json.js";

export interface NodeContext {
  /** Aborted when the node times out, or when the flow stops. */
  signal: AbortSignal;
}

/** The results of the parents of a node, by name; null for a node without parents. */
export type NodeInput = Record<string, any> | null;
export type NodeHandler = (
  parameters: Record<string, any>,
  input: NodeInput,
  context: NodeContext,
) => unknown;

export interface NodeTypeOptions {
  /** Whether running a node twice is harmless: such nodes are retried by default. */
  idempotent?: boolean | ((parameters: Record<string, any>) => boolean);
}

const NODE_TYPES = new Map<string, NodeTypeOptions & { handler: NodeHandler }>();

/** Add a type of node, or replace one. The result has to be JSON serializable. */
export function registerNodeType(type: string, handler: NodeHandler, options: NodeTypeOptions = {}): void {
  NODE_TYPES.set(type, { handler, ...options });
}

export const getNodeType = (type: string) => NODE_TYPES.get(type);

/** Node types of the Python library that this one does not run yet. */
export const NOT_PORTED_TYPES = new Set(
  [
    "postgresQuery",
    "pdfReader",
    "csvReader",
    "excelReader",
    "websiteReader",
    "textSplitter",
    "opensearchQuery",
    "sqliteQuery",
  ].map((name) => `gwenflow.${name}`),
);

export function isIdempotent(type: string, parameters: Record<string, any>): boolean {
  const flag = NODE_TYPES.get(type)?.idempotent ?? false;
  return typeof flag === "function" ? flag(parameters) : flag;
}

function required(parameters: Record<string, any>, name: string): any {
  if (parameters[name] === undefined || parameters[name] === null) {
    throw new UserError(`parameter \`${name}\` is required`);
  }
  return parameters[name];
}

/** Fill the `{node_name}` placeholders of a task with the parents' results; add the other results after it. */
export function composeTask(task: string, input: NodeInput): string {
  const results = new Map(
    Object.entries(input ?? {}).map(([name, value]) => [
      name,
      typeof value === "string" ? value : JSON.stringify(value),
    ]),
  );
  const used = new Set<string>();
  // In one pass: braces inside a result are not placeholders.
  const filled = task.replace(/\{([^{}]+)\}/g, (placeholder, name: string) => {
    const value = results.get(name);
    if (value === undefined) return placeholder;
    used.add(name);
    return value;
  });
  const others = [...results].filter(([name]) => !used.has(name));
  if (!others.length) return filled;
  const context = others.map(([name, value]) => `Output from ${name}:\n${value}`).join("\n\n");
  return `${filled}\n\nContext from previous steps:\n${context}`;
}

registerNodeType("gwenflow.Python", (parameters, input, { signal }) => {
  const script = String(required(parameters, "file"));
  const args = (parameters.args ?? []).map(String);
  const command = parameters.python ?? (process.platform === "win32" ? "python" : "python3");
  return new Promise<string>((resolve, reject) => {
    const child = spawn(command, [script, ...args], {
      cwd: parameters.directory ?? ".",
      signal,
      killSignal: "SIGKILL",
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8").on("data", (text) => {
      stdout += text;
    });
    child.stderr.setEncoding("utf8").on("data", (text) => {
      stderr = (stderr + text).slice(-2000);
    });
    child.on("error", reject);
    child.on("close", (code, killedBy) => {
      if (code === 0) resolve(stdout.trim());
      else {
        const detail = stderr.trim() || "nothing on stderr";
        reject(new Error(`${script} exited with code ${code ?? killedBy}:\n${detail}`));
      }
    });
    child.stdin.on("error", () => {}); // a script that does not read its input
    child.stdin.end(input ? JSON.stringify(input) : "");
  });
});

const SAFE_HTTP_METHODS = new Set(["GET", "HEAD", "OPTIONS"]);
const httpMethod = (parameters: Record<string, any>) => String(parameters.method ?? "GET").toUpperCase();

registerNodeType(
  "gwenflow.httpRequest",
  async (parameters, _input, { signal }) => {
    const { body, auth, query_params: query, timeout = 30 } = parameters;
    const url = new URL(required(parameters, "url"));
    for (const [name, value] of Object.entries(query ?? {})) {
      for (const item of Array.isArray(value) ? value : [value])
        url.searchParams.append(name, String(item ?? ""));
    }
    const headers = new Headers(parameters.headers ?? {});
    if (auth?.type === "bearer") headers.set("authorization", `Bearer ${auth.token}`);
    if (auth?.type === "basic") {
      const credentials = Buffer.from(`${auth.username}:${auth.password}`).toString("base64");
      headers.set("authorization", `Basic ${credentials}`);
    }
    const hasBody = body !== undefined && body !== null;
    if (hasBody && !headers.has("content-type")) headers.set("content-type", "application/json");
    const response = await fetch(url, {
      method: httpMethod(parameters),
      headers,
      body: hasBody ? JSON.stringify(body) : undefined,
      signal: timeout ? AbortSignal.any([signal, AbortSignal.timeout(timeout * 1000)]) : signal,
    });
    const text = await response.text();
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} ${response.statusText} for ${url.origin}${url.pathname}`);
    }
    try {
      return JSON.parse(text);
    } catch {
      return text;
    }
  },
  { idempotent: (parameters) => SAFE_HTTP_METHODS.has(httpMethod(parameters)) },
);

registerNodeType("gwenflow.Agent", async (parameters, input, { signal }) => {
  if (parameters.harness) {
    throw new UserError(
      "`harness` is not available in the TypeScript library yet: write the agent's `instructions`.",
    );
  }
  const { instructions } = parameters;
  const agent = new Agent({
    name: parameters.name ?? "Flow Agent",
    instructions: typeof instructions === "string" && instructions ? [instructions] : instructions,
    llm: makeLlm(parameters.model ?? DEFAULT_MODEL),
    tools: makeTools(parameters.tools),
  });
  const response = await agent.run(composeTask(parameters.task ?? "", input), { signal });
  signal.throwIfAborted();
  return response.content;
});

registerNodeType(
  "gwenflow.jsonReader",
  async (parameters, _input, { signal }) =>
    JSON.parse(await readFile(required(parameters, "file"), { encoding: "utf8", signal })),
  { idempotent: true },
);

/** The result to write: that of the node named `source`, else of the first parent. */
function sourceOf(parameters: Record<string, any>, input: NodeInput): unknown {
  return parameters.source ? input?.[parameters.source] : Object.values(input ?? {})[0];
}

async function writeText(file: string, text: string, signal: AbortSignal): Promise<void> {
  await mkdir(dirname(file), { recursive: true });
  await writeFile(file, text, { signal });
}

registerNodeType(
  "gwenflow.jsonWriter",
  async (parameters, input, { signal }) => {
    const file = String(required(parameters, "file"));
    const data = sourceOf(parameters, input);
    if (data === undefined || data === null)
      throw new UserError("jsonWriter expects data from a parent node.");
    await writeText(file, JSON.stringify(data, null, 2), signal);
    return { file };
  },
  { idempotent: true },
);

registerNodeType(
  "gwenflow.csvWriter",
  async (parameters, input, { signal }) => {
    const file = String(required(parameters, "file"));
    const separator = parameters.sep ?? ",";
    const rows = sourceOf(parameters, input);
    if (!Array.isArray(rows) || !rows.length || !rows.every(isRecord)) {
      throw new UserError("csvWriter expects a list of objects from a parent node.");
    }
    const columns = Object.keys(rows[0]!);
    const extra = rows.flatMap((row) => Object.keys(row)).find((key) => !columns.includes(key));
    if (extra !== undefined) throw new UserError(`csvWriter: '${extra}' is not a column of the first row.`);
    const cell = (value: unknown) => {
      const text =
        value === null || value === undefined ? "" : isScalar(value) ? String(value) : JSON.stringify(value);
      return /["\r\n]/.test(text) || text.includes(separator) ? `"${text.replaceAll('"', '""')}"` : text;
    };
    const lines = [columns, ...rows.map((row) => columns.map((column) => row[column]))];
    await writeText(file, lines.map((line) => `${line.map(cell).join(separator)}\r\n`).join(""), signal);
    return { file, rows_written: rows.length };
  },
  { idempotent: true },
);

const isScalar = (value: unknown) => typeof value !== "object";
