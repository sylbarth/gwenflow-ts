import { readFile } from "node:fs/promises";
import { extname } from "node:path";
import { parse as parseYaml, stringify as stringifyYaml } from "yaml";
import { GwenflowError, UserError } from "../exceptions.js";
import { logger } from "../logger.js";
import { raceAbort, sleep } from "../utils/async.js";
import { newId } from "../utils/ids.js";
import { isRecord } from "../utils/json.js";
import { errorMessage } from "../utils/text.js";
import { getNodeType, isIdempotent, NOT_PORTED_TYPES, type NodeInput } from "./handlers.js";

const DEFAULT_IDEMPOTENT_RETRIES = 2;
const MAX_RETRY_DELAY_MS = 30_000;
/** Time a node has to stop once it timed out, before it is considered as still running. */
const STOP_GRACE_MS = 1000;
/** File errors that trying again would not change. */
const PERMANENT_CODES = new Set(["ENOENT", "EACCES", "EPERM", "EISDIR", "ENOTDIR"]);

/** A flow that cannot be built, or that failed. */
export class FlowError extends GwenflowError {}

/** A node failed; `cause` is the original error. */
export class FlowNodeError extends FlowError {
  constructor(
    readonly node: string,
    readonly reason: string,
    options?: ErrorOptions,
  ) {
    super(`Node '${node}' failed: ${reason}`, options);
  }
}

class NodeTimeoutError extends GwenflowError {
  constructor(
    seconds: number,
    readonly stillRunning: boolean,
  ) {
    super(
      `timed out after ${seconds}s` +
        (stillRunning ? ", still running in the background: not retried so that it does not run twice" : ""),
    );
  }
}

/** A node of a flow, as in the flow file. */
export interface FlowNode {
  id: string;
  type: string;
  name: string;
  version: number;
  parameters: Record<string, any>;
  /** Parameter (`a.b` for a nested one) -> environment variable that holds its value, read when the node runs. */
  credentials: Record<string, string>;
  position: number[];
  /** `timeout` in seconds, `retries` as extra attempts. */
  settings: { timeout?: number; retries?: number } & Record<string, any>;
}

export interface FlowTarget {
  /** Name of the node. */
  node: string;
  type: string;
  index: number;
}

export type NodeStatus = "running" | "done" | "failed" | "cancelled" | "skipped";

export interface FlowRunOptions {
  /** Told of each change of a node. `cancelled`: stopped by a failure elsewhere; `skipped`: never started. */
  onStatus?: (node: string, status: NodeStatus) => void;
  signal?: AbortSignal;
}

export type NodeExecutor = (node: FlowNode, input: NodeInput, signal: AbortSignal) => Promise<unknown>;

/** A graph of nodes, each run with the results of its parents. */
export class Flow {
  id: string;
  name: string;
  nodes: FlowNode[];
  /** Name of a node -> its output ports, each a list of targets. */
  connections: Record<string, FlowTarget[][]>;
  settings: { node_timeout?: number; node_retries?: number } & Record<string, any>;

  private constructor(data: Pick<Flow, "id" | "name" | "nodes" | "connections" | "settings">) {
    this.id = data.id;
    this.name = data.name;
    this.nodes = data.nodes;
    this.connections = data.connections;
    this.settings = data.settings;
  }

  /** Read a YAML or JSON flow file; the Python library uses the same ones. */
  static async fromFile(path: string): Promise<Flow> {
    const text = await readFile(path, "utf8");
    // Version 1.1, as the Python library reads it: `yes` and `on` are booleans.
    return Flow.fromDict(extname(path) === ".json" ? JSON.parse(text) : parseYaml(text, { version: "1.1" }));
  }

  static fromDict(data: Record<string, any>): Flow {
    if (!isRecord(data)) throw new FlowError("Invalid flow: expected a mapping");
    const errors: string[] = [];
    const nodes = parseNodes(data.nodes, errors);
    const connections = parseConnections(data.connections, new Set(nodes.map((n) => n.name)), errors);
    for (const key of ["id", "name"]) {
      if (isSet(data[key]) && typeof data[key] !== "string") errors.push(`\`${key}\` must be a string`);
    }
    if (isSet(data.settings) && !isRecord(data.settings)) errors.push("`settings` must be a mapping");
    const flow = new Flow({
      id: data.id || newId(),
      name: data.name || "Untitled",
      nodes,
      connections,
      settings: isRecord(data.settings) ? data.settings : {},
    });
    errors.push(...flow.problems());
    if (errors.length) throw new FlowError(listOf("Invalid flow", errors));
    return flow;
  }

  toDict(): Record<string, any> {
    const { id, name, settings, nodes, connections } = this;
    return structuredClone({ id, name, settings, nodes, connections });
  }

  toYaml(): string {
    return stringifyYaml(this.toDict(), { version: "1.1" });
  }

  /** Run the flow; the result of each node, by name. Nodes that do not depend on each other run together. */
  async run(options: FlowRunOptions = {}): Promise<Record<string, any>> {
    this.validate();
    const results = await executeFlow(
      this,
      (node, input, signal) => this.runNode(node, input, signal),
      options,
    );
    logger.info(`Flow '${this.name}' completed.`);
    return results;
  }

  /** Throws if a node has a type that cannot run here. */
  validate(): void {
    const problems = this.problems();
    for (const { name, type } of this.nodes) {
      if (getNodeType(type)) continue;
      const reason = NOT_PORTED_TYPES.has(type)
        ? `has a type that the TypeScript library does not run yet: '${type}' (see registerNodeType)`
        : `has an unknown type '${type}'`;
      problems.push(`node '${name}' ${reason}`);
    }
    if (problems.length) throw new FlowError(listOf(`Invalid flow '${this.name}'`, problems));
  }

  /** Name of each node -> names of the nodes it takes its input from. */
  parents(): Map<string, string[]> {
    const parents = new Map<string, string[]>(this.nodes.map((node) => [node.name, []]));
    for (const [source, ports] of Object.entries(this.connections)) {
      for (const { node } of ports.flat()) {
        const sources = parents.get(node);
        if (sources && !sources.includes(source)) sources.push(source);
      }
    }
    return parents;
  }

  /** Names of the nodes, parents first, otherwise in the order of the file. */
  topologicalOrder(): string[] {
    const parents = this.parents();
    const done = new Set<string>();
    let pending = [...parents.keys()];
    while (pending.length) {
      const ready = pending.filter((name) => parents.get(name)!.every((parent) => done.has(parent)));
      if (!ready.length)
        throw new FlowError(`Flow '${this.name}' has a cycle between: ${pending.join(", ")}`);
      for (const name of ready) done.add(name);
      pending = pending.filter((name) => !done.has(name));
    }
    return [...done];
  }

  /** The nodes whose result no other uses: the outputs of the flow. */
  sinks(): string[] {
    const used = new Set([...this.parents().values()].flat());
    return this.nodes.map((node) => node.name).filter((name) => !used.has(name));
  }

  private problems(): string[] {
    const problems: string[] = [];
    for (const [label, values] of [
      ["names", this.nodes.map((node) => node.name)],
      ["ids", this.nodes.map((node) => node.id)],
    ] as const) {
      const twice = new Set(values.filter((value, index) => values.indexOf(value) !== index));
      if (twice.size) problems.push(`Duplicate node ${label}: ${[...twice].sort().join(", ")}`);
    }
    for (const { name, settings } of this.nodes) {
      problems.push(...settingsProblems(settings, "timeout", "retries").map((p) => `node '${name}': ${p}`));
    }
    problems.push(
      ...settingsProblems(this.settings, "node_timeout", "node_retries").map((p) => `flow settings: ${p}`),
    );
    if (problems.length) return problems;
    try {
      this.topologicalOrder();
    } catch (error) {
      problems.push(errorMessage(error));
    }
    return problems;
  }

  private async runNode(node: FlowNode, input: NodeInput, signal: AbortSignal): Promise<unknown> {
    const parameters = resolveCredentials(node);
    const timeout = node.settings.timeout ?? this.settings.node_timeout ?? null;
    const retries =
      node.settings.retries ??
      this.settings.node_retries ??
      (isIdempotent(node.type, node.parameters) ? DEFAULT_IDEMPOTENT_RETRIES : 0);
    for (let attempt = 1; ; attempt++) {
      logger.info(`Running node: ${node.name} [${node.type}]${attempt > 1 ? ` (attempt ${attempt})` : ""}`);
      try {
        return await callHandler(node.type, parameters, input, timeout, signal);
      } catch (error) {
        if (signal.aborted || attempt > retries || !isRetryable(error)) throw error;
        const delay = Math.min(1000 * 2 ** (attempt - 1), MAX_RETRY_DELAY_MS);
        logger.warn(`Node '${node.name}' failed (${errorMessage(error)}), retrying in ${delay / 1000}s.`);
        await sleep(delay, signal);
        signal.throwIfAborted();
      }
    }
  }
}

/** Run each node as soon as its parents are done. The first failure stops the others. */
export async function executeFlow(
  flow: Flow,
  execute: NodeExecutor,
  { onStatus, signal: outer }: FlowRunOptions = {},
): Promise<Record<string, any>> {
  const failure = new AbortController();
  const signal = outer ? AbortSignal.any([failure.signal, outer]) : failure.signal;
  const parents = flow.parents();
  const nodes = new Map(flow.nodes.map((node) => [node.name, node]));
  const tasks = new Map<string, Promise<unknown>>();

  const run = async (name: string): Promise<unknown> => {
    const sources = parents.get(name)!;
    let results: unknown[];
    try {
      results = await Promise.all(sources.map((source) => tasks.get(source)));
      signal.throwIfAborted();
    } catch (error) {
      onStatus?.(name, "skipped");
      throw error;
    }
    const input = sources.length
      ? Object.fromEntries(sources.map((source, i) => [source, results[i]]))
      : null;
    onStatus?.(name, "running");
    try {
      const result = await raceAbort(execute(nodes.get(name)!, input, signal), signal);
      onStatus?.(name, "done");
      return result;
    } catch (error) {
      onStatus?.(name, signal.aborted ? "cancelled" : "failed");
      if (signal.aborted || error instanceof FlowNodeError) throw error;
      throw new FlowNodeError(name, errorMessage(error), { cause: error });
    }
  };

  let first: { error: unknown } | undefined;
  for (const name of flow.topologicalOrder()) {
    const task = run(name);
    tasks.set(name, task);
    task.catch((error) => {
      first ??= { error };
      failure.abort();
    });
  }
  await Promise.allSettled(tasks.values());
  outer?.throwIfAborted();
  if (first) throw first.error;
  return Object.fromEntries(
    await Promise.all(flow.nodes.map(async ({ name }) => [name, await tasks.get(name)])),
  );
}

async function callHandler(
  type: string,
  parameters: Record<string, any>,
  input: NodeInput,
  timeout: number | null,
  outer: AbortSignal,
): Promise<unknown> {
  const controller = new AbortController();
  const signal = AbortSignal.any([controller.signal, outer]);
  const work = (async () => getNodeType(type)!.handler(parameters, input, { signal }))();
  let timer: NodeJS.Timeout | undefined;
  if (timeout !== null) timer = setTimeout(() => controller.abort(new Error("timeout")), timeout * 1000);
  try {
    return toJson(type, await raceAbort(work, controller.signal));
  } catch (error) {
    if (!controller.signal.aborted) throw error;
    const stopped = work.then(
      () => true,
      () => true,
    );
    const grace = new AbortController();
    const late = sleep(STOP_GRACE_MS, grace.signal).then(() => false);
    const hasStopped = await Promise.race([stopped, late]);
    grace.abort();
    throw new NodeTimeoutError(timeout!, !hasStopped);
  } finally {
    clearTimeout(timer);
  }
}

/** Results are plain JSON, as they would be read back from a file. */
function toJson(type: string, value: unknown): unknown {
  let text: string | undefined;
  let reason = "";
  try {
    text = JSON.stringify(value ?? null);
  } catch (error) {
    reason = ` (${errorMessage(error)})`;
  }
  if (text === undefined) {
    throw new UserError(`node type '${type}' returned a value that is not JSON serializable${reason}`);
  }
  return JSON.parse(text);
}

function isRetryable(error: unknown): boolean {
  if (error instanceof NodeTimeoutError) return !error.stillRunning;
  if (error instanceof FlowNodeError || error instanceof UserError || error instanceof SyntaxError)
    return false;
  // `fetch` reports a network failure as a TypeError with a cause.
  if (error instanceof TypeError) return error.cause !== undefined;
  return !PERMANENT_CODES.has((error as { code?: string } | null)?.code ?? "");
}

function resolveCredentials(node: FlowNode): Record<string, any> {
  const parameters = structuredClone(node.parameters);
  for (const [path, variable] of Object.entries(node.credentials)) {
    const value = process.env[variable];
    if (value === undefined) {
      throw new FlowNodeError(node.name, `credential '${path}' needs the environment variable ${variable}`);
    }
    const keys = path.split(".");
    const leaf = keys.pop()!;
    let target = parameters;
    for (const key of keys) {
      target[key] ??= {};
      if (!isRecord(target[key])) {
        throw new FlowNodeError(node.name, `credential '${path}': '${key}' is not a mapping`);
      }
      target = target[key];
    }
    target[leaf] = value;
  }
  return parameters;
}

// --- Parsing: every problem is reported at once ---------------------------------

const isSet = (value: unknown) => value !== undefined && value !== null;
const listOf = (title: string, errors: string[]) => `${title}:\n${errors.map((e) => `  - ${e}`).join("\n")}`;

function parseNodes(raw: unknown, errors: string[]): FlowNode[] {
  if (!isSet(raw)) return [];
  if (!Array.isArray(raw)) {
    errors.push("`nodes` must be a list");
    return [];
  }
  return raw.flatMap((item, index): FlowNode[] => {
    if (!isRecord(item)) {
      errors.push(`node #${index + 1} must be a mapping`);
      return [];
    }
    const problems: string[] = [];
    const { id, name, type, version = 1, position = [0, 0] } = item;
    if (typeof name !== "string" || !name) problems.push("needs a non-empty `name`");
    if (typeof type !== "string" || !type) problems.push("needs a non-empty `type`");
    for (const key of ["parameters", "credentials", "settings"]) {
      if (isSet(item[key]) && !isRecord(item[key])) problems.push(`\`${key}\` must be a mapping`);
    }
    if (
      isRecord(item.credentials) &&
      !Object.values(item.credentials).every((v) => typeof v === "string" && v)
    ) {
      problems.push("each credential must name an environment variable");
    }
    if (isSet(id) && typeof id !== "string") problems.push("`id` must be a string");
    if (!Number.isInteger(version)) problems.push("`version` must be an integer");
    if (!Array.isArray(position)) problems.push("`position` must be a list");
    if (problems.length) {
      const label = typeof name === "string" && name ? `node '${name}'` : `node #${index + 1}`;
      errors.push(...problems.map((problem) => `${label}: ${problem}`));
      return [];
    }
    return [
      {
        id: id || newId(),
        type,
        name,
        version,
        parameters: item.parameters ?? {},
        credentials: item.credentials ?? {},
        position,
        settings: item.settings ?? {},
      },
    ];
  });
}

function parseConnections(
  raw: unknown,
  names: Set<string>,
  errors: string[],
): Record<string, FlowTarget[][]> {
  if (!isSet(raw)) return {};
  if (!isRecord(raw)) {
    errors.push("`connections` must be a mapping of source node name to output ports");
    return {};
  }
  const connections: Record<string, FlowTarget[][]> = {};
  for (const [source, ports] of Object.entries(raw)) {
    if (!names.has(source)) {
      errors.push(`Connection references unknown source node '${source}'`);
    } else if (!Array.isArray(ports) || !ports.every(Array.isArray)) {
      errors.push(`connections of '${source}' must be a list of output ports, each a list of targets`);
    } else {
      connections[source] = ports.map((port: any[]) =>
        port.flatMap((target): FlowTarget[] => {
          if (!isRecord(target) || typeof target.node !== "string") {
            errors.push(`a connection of '${source}' needs a target \`node\``);
          } else if (!names.has(target.node)) {
            errors.push(`Connection references unknown target node '${target.node}'`);
          } else {
            return [{ node: target.node, type: target.type ?? "main", index: target.index ?? 0 }];
          }
          return [];
        }),
      );
    }
  }
  return connections;
}

function settingsProblems(settings: Record<string, any>, timeoutKey: string, retriesKey: string): string[] {
  const problems: string[] = [];
  const timeout = settings[timeoutKey];
  if (isSet(timeout) && !(typeof timeout === "number" && timeout > 0)) {
    problems.push(`\`${timeoutKey}\` must be a positive number of seconds`);
  }
  const retries = settings[retriesKey];
  if (isSet(retries) && !(typeof retries === "number" && Number.isInteger(retries) && retries >= 0)) {
    problems.push(`\`${retriesKey}\` must be a whole number, 0 or more`);
  }
  return problems;
}

/** A flow from a file (or already built), ready to run. */
export class FlowRunner {
  constructor(private readonly source: string | Flow) {}

  async run(options: FlowRunOptions = {}): Promise<Record<string, any>> {
    const flow = typeof this.source === "string" ? await Flow.fromFile(this.source) : this.source;
    return flow.run(options);
  }
}
