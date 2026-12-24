import type { z } from "zod";
import { UserError } from "../exceptions.js";
import { logger } from "../logger.js";
import { sleep } from "../utils/async.js";
import { isZodSchema, type JsonSchema, parseWithSchema, toJsonSchema } from "../utils/schema.js";
import { errorMessage } from "../utils/text.js";

/**
 * A tool result that carries data for the application next to what the model reads.
 *
 * The model gets `returnValue`, cast to text like any result. `metadata` (the
 * sources a search cited, ids, scores) only reaches the application: on
 * `AgentEventToolCompleted.toolMetadata` and on the tool message.
 */
export class ToolReturn {
  readonly returnValue: unknown;
  readonly metadata: unknown;

  constructor(init: { returnValue?: unknown; metadata?: unknown }) {
    this.returnValue = init.returnValue;
    this.metadata = init.metadata;
  }
}

/** What a tool knows of the call it answers. */
export interface ToolContext {
  toolCallId: string | null;
  /** Aborted when the run stops before the tool is done. */
  signal: AbortSignal | undefined;
}

/** What a tool gives back: its text (null for nothing) and its metadata. */
export interface ToolOutput {
  content: string | null;
  metadata: unknown;
}

export interface ToolOptions {
  name?: string;
  description?: string;
  parameters?: z.ZodType | JsonSchema;
  /** Attempts a call gets before its error reaches the model. */
  maxRetries?: number;
  /** Pause the run until the user approves the call, which then runs once. */
  requiresApproval?: boolean;
}

export class ToolArgumentsError extends UserError {}

const EMPTY_PARAMETERS: JsonSchema = { type: "object", properties: {}, required: [] };

export abstract class BaseTool {
  name: string;
  description: string;
  /** JSON Schema of the arguments, as the model reads it. */
  parameters: JsonSchema;
  maxRetries: number;
  requiresApproval: boolean;
  private readonly validator: z.ZodType | undefined;

  constructor(options: ToolOptions = {}) {
    this.name = options.name ?? new.target.name;
    this.description = options.description ?? "";
    this.parameters = options.parameters ? toJsonSchema(options.parameters) : EMPTY_PARAMETERS;
    this.validator = isZodSchema(options.parameters) ? options.parameters : undefined;
    this.maxRetries = Math.max(options.maxRetries ?? 3, 1);
    this.requiresApproval = options.requiresApproval ?? false;
  }

  /** The tool itself. Return text, any JSON value, or a `ToolReturn`. */
  protected abstract execute(args: any, context: ToolContext): unknown;

  /** Validate the arguments, run the tool with its retries, and cast its result to text. */
  async run(args: Record<string, any> = {}, context?: Partial<ToolContext>): Promise<ToolOutput> {
    const { toolCallId = null, signal } = context ?? {};
    let input: unknown = args;
    if (this.validator) {
      const parsed = await parseWithSchema(this.validator, args);
      if (!parsed.ok) throw new ToolArgumentsError(`Invalid arguments:\n${parsed.error}`);
      input = parsed.value;
    }
    // An approved call runs once: retrying after the side effect would repeat a change approved a single time.
    const attempts = this.requiresApproval ? 1 : this.maxRetries;
    for (let attempt = 1; ; attempt++) {
      try {
        return castOutput(await this.execute(input, { toolCallId, signal }));
      } catch (error) {
        if (attempt >= attempts || signal?.aborted || error instanceof UserError) throw error;
        logger.debug(`Tool ${this.name} failed (attempt ${attempt}): ${errorMessage(error)}`);
        await sleep(Math.min(1000 * 2 ** (attempt - 1), 10_000), signal);
        if (signal?.aborted) throw error;
      }
    }
  }
}

function castOutput(result: unknown): ToolOutput {
  if (result instanceof ToolReturn)
    return { content: castText(result.returnValue), metadata: result.metadata };
  return { content: castText(result), metadata: undefined };
}

function castText(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value) ?? String(value);
  } catch (error) {
    logger.error(`Tool result is not JSON serializable: ${errorMessage(error)}`);
    return String(value);
  }
}

type Awaitable<T> = T | Promise<T>;

export interface FunctionToolOptions<S extends z.ZodType> extends Omit<ToolOptions, "parameters"> {
  name: string;
  parameters?: S;
  execute: (args: z.output<S>, context: ToolContext) => Awaitable<unknown>;
}

export interface JsonSchemaToolOptions extends Omit<ToolOptions, "parameters"> {
  name: string;
  /** A JSON Schema: the arguments are given to `execute` as the model wrote them, unchecked. */
  parameters: JsonSchema;
  execute: (args: Record<string, any>, context: ToolContext) => Awaitable<unknown>;
}

/** A function as a tool. */
export class Tool extends BaseTool {
  private readonly fn: (args: any, context: ToolContext) => unknown;

  constructor(
    options: ToolOptions & { name: string; execute: (args: any, context: ToolContext) => unknown },
  ) {
    super(options);
    this.fn = options.execute;
  }

  protected execute(args: any, context: ToolContext): unknown {
    return this.fn(args, context);
  }
}

/** A tool from a function. With a Zod schema, `execute` gets validated, typed arguments. */
export function tool<S extends z.ZodType>(options: FunctionToolOptions<S>): Tool;
export function tool(options: JsonSchemaToolOptions): Tool;
export function tool(options: any): Tool {
  return new Tool(options);
}
