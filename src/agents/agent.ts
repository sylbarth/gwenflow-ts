import type { z } from "zod";
import { UserError } from "../exceptions.js";
import type { CallOptions, ChatBase, ToolChoice } from "../llms/base.js";
import { ChatOpenAI } from "../llms/openai.js";
import { logger } from "../logger.js";
import { type ChatMemoryBuffer, DEFAULT_MAX_FRACTION } from "../memory/chat-memory-buffer.js";
import { ChatSummaryMemoryBuffer } from "../memory/chat-summary-memory-buffer.js";
import { pin, unpin } from "../memory/compaction.js";
import { type BaseTool, Tool, type ToolContext } from "../tools/tool.js";
import type { ContextUsage } from "../types/context.js";
import type { Retriever } from "../types/document.js";
import {
  Message,
  type ModelInput,
  type ResponsePart,
  TextContent,
  ThinkingContent,
  ToolCall,
  textOf,
  toMessages,
} from "../types/message.js";
import {
  type AgentEvent,
  AgentEventCompleted,
  AgentEventContent,
  AgentEventStarted,
  AgentEventSubagentCompleted,
  AgentEventSubagentStarted,
  AgentEventThinking,
  AgentEventToolApprovalRequired,
  AgentEventToolCompleted,
  AgentEventToolStarted,
  AgentResponse,
  type CutShortReason,
  type FinishReason,
  ModelResponse,
  TOOL_METADATA_KEY,
  ToolApprovalRequest,
  type ToolApprovals,
  ToolDenied,
  ToolResponse,
} from "../types/response.js";
import { AgentUsage, RequestUsage } from "../types/usage.js";
import { EventQueue, raceAbort, Semaphore, untilAborted } from "../utils/async.js";
import { newId } from "../utils/ids.js";
import { isRecord, parseJson } from "../utils/json.js";
import { isZodSchema, type JsonSchema, type Parsed, parseWithSchema, toJsonSchema } from "../utils/schema.js";
import { errorMessage, head } from "../utils/text.js";
import { keepTokensFromText } from "../utils/tokens.js";
import {
  buildSystemPrompt,
  cutShortCall,
  filteredCall,
  INTERRUPTED_CALL,
  invalidAnswer,
  PLANNER_INSTRUCTIONS,
  planSection,
  type RunContext,
  UNANSWERED_APPROVAL,
} from "./prompts.js";
import { AgentStream } from "./stream.js";
import {
  delegationResult,
  SPAWN_AGENT_TOOL,
  SUBAGENT_ABANDONED,
  SUBAGENT_INSTRUCTIONS,
  SUBAGENT_MODELS,
  SUBAGENT_NAME,
  spawnAgentDescription,
  spawnAgentParameters,
} from "./subagents.js";
import { callArguments, cutToolCalls, displayArguments, pendingToolCalls } from "./tool-calls.js";

const FINAL_RESULT_TOOL = "final_result";
const READ_TOOL_OUTPUT = "read_tool_output";
const MAX_STORED_TOOL_OUTPUTS = 50;
/** Times an invalid structured answer goes back to the model before `parsed` is left null. */
const MAX_VALIDATION_RETRIES = 3;
/** Turns in a row with cut tool calls before the run gives up. */
const MAX_CUT_SHORT_TURNS = 2;

/** A source of tools with a connection to open for the time of a run: an MCP server. */
export interface ToolServer {
  readonly name: string;
  openSession(): Promise<{ getTools(): Promise<BaseTool[]>; close(): Promise<void> }>;
}

export interface AgentOptions<T = unknown> {
  id?: string;
  name?: string;
  /** What the agent does, for the agents that can hand tasks to it. */
  description?: string;
  /** The whole system prompt. It replaces the one made of the instructions, the schema and the context. */
  systemPrompt?: string;
  instructions?: string | string[];
  /** The shape of the answer, given as `response.parsed`: a Zod object, or a JSON Schema (not checked). */
  responseModel?: z.ZodType<T> | JsonSchema;
  /** Defaults to `ChatOpenAI`. */
  llm?: ChatBase;
  tools?: BaseTool[];
  mcpServers?: ToolServer[];
  /** Applies until the first tool call; the model is then free to answer. */
  toolChoice?: ToolChoice;
  /** A model that plans the task before `llm` works on it. */
  reasoningModel?: ChatBase;
  /** By default, a buffer that summarizes itself at 85% of the model's window. */
  history?: ChatMemoryBuffer;
  /** Model that summarizes the default history; by default `llm`. */
  summarizer?: ChatBase;
  /** A knowledge base searched with the task, whose results go in the system prompt. */
  retriever?: Retriever;
  /** Agents offered as `ask_<name>` tools. Each task goes to a fresh copy that does not see this conversation. */
  team?: Agent<any>[];
  /** Let the model launch sub-agents with the tools it picks. */
  subagents?: boolean;
  /** Model of the sub-agents, unless they are launched with the agent's own (`strong`). */
  subagentLlm?: ChatBase;
  subagentMaxTurns?: number;
  /** Sub-agents that run at once; `Infinity` for no limit. */
  subagentMaxConcurrency?: number;
  subagentTimeoutMs?: number;
  /** LLM calls a run may make. */
  maxTurns?: number;
  /** Tell the model when it gets close to the end of its context or of its turns. */
  warnNearLimits?: boolean;
  warningThreshold?: number;
  criticalRemainingTurns?: number;
  /** Called before every request. */
  onContextUsage?: (usage: ContextUsage) => void;
  /** Cut longer tool results; the model reads the rest with a `read_tool_output` tool. */
  maxToolOutputTokens?: number;
}

export interface RunOptions {
  context?: RunContext;
  /** Decisions on the tool calls the previous run paused on. */
  approvals?: ToolApprovals;
  /** Interrupts the run, which returns with the finish reason `interrupted`. */
  signal?: AbortSignal;
}

interface PausedSubagent {
  worker: Agent;
  description: string;
  requests: ToolApprovalRequest[];
  elapsedMs: number;
}

class SubagentPausedError extends Error {}

/** What lives as long as a run. */
class Run<T> {
  readonly response: AgentResponse<T>;
  readonly controller = new AbortController();
  readonly signal: AbortSignal;
  readonly subagentEvents = new EventQueue<AgentEvent>();
  readonly subagentSlots: Semaphore;
  readonly pendingDelegationUsage = new AgentUsage();
  subagentApprovals: ToolApprovals = {};
  tools = new Map<string, BaseTool>();
  sessions: Array<{ close(): Promise<void> }> = [];
  /** Tools whose work is another agent, which stops by itself with the run. */
  delegations = new Set<string>();
  systemPrompt = "";
  /** The messages of the last request. */
  window: Message[] = [];
  /** Decided for this run only: the agent keeps its own. */
  toolChoice: ToolChoice | undefined;

  constructor(
    readonly agent: Agent<T>,
    readonly streaming: boolean,
    signal: AbortSignal | undefined,
  ) {
    this.response = new AgentResponse<T>(agent.id);
    this.signal = signal ? AbortSignal.any([this.controller.signal, signal]) : this.controller.signal;
    this.subagentSlots = new Semaphore(agent.subagentMaxConcurrency);
    this.toolChoice = agent.toolChoice;
  }

  get ids() {
    return { agentId: this.response.agentId, runId: this.response.runId };
  }

  record<E extends AgentEvent>(event: E): E {
    this.response.events.push(event);
    return event;
  }
}

type Events<R = void> = AsyncGenerator<AgentEvent, R, undefined>;

/**
 * An LLM with instructions, tools and a history, that works until it has an answer.
 *
 * The history is kept from one run to the next, so an agent does one run at a
 * time; `clone()` gives another with an empty history.
 */
export class Agent<T = unknown> {
  id: string;
  name: string | undefined;
  description: string | undefined;
  systemPrompt: string | undefined;
  instructions: string | string[] | undefined;
  responseModel: z.ZodType<T> | JsonSchema | undefined;
  llm: ChatBase;
  tools: BaseTool[];
  mcpServers: ToolServer[];
  toolChoice: ToolChoice | undefined;
  reasoningModel: ChatBase | undefined;
  history: ChatMemoryBuffer;
  retriever: Retriever | undefined;
  team: Agent<any>[];
  subagents: boolean;
  subagentLlm: ChatBase | undefined;
  subagentMaxTurns: number;
  subagentMaxConcurrency: number;
  subagentTimeoutMs: number | undefined;
  maxTurns: number;
  warnNearLimits: boolean;
  warningThreshold: number;
  criticalRemainingTurns: number;
  onContextUsage: ((usage: ContextUsage) => void) | undefined;
  maxToolOutputTokens: number | undefined;

  /** Usage of every run so far, delegated work included. */
  totalUsage = new AgentUsage();
  /** The share of `totalUsage` spent by teammates and sub-agents. */
  delegationUsage = new AgentUsage();

  private pausedSubagents = new Map<string | null, PausedSubagent>();
  /** Long tool results set aside, shared with the clones. */
  private toolOutputs = new Map<string, string>();
  private activeRuns = 0;

  constructor(options: AgentOptions<T> = {}) {
    this.id = options.id ?? newId();
    this.name = options.name;
    this.description = options.description;
    this.systemPrompt = options.systemPrompt;
    this.instructions = options.instructions;
    this.responseModel = options.responseModel;
    this.llm = options.llm ?? new ChatOpenAI();
    this.tools = [...(options.tools ?? [])];
    this.mcpServers = [...(options.mcpServers ?? [])];
    this.toolChoice = options.toolChoice;
    this.reasoningModel = options.reasoningModel;
    this.history =
      options.history ??
      new ChatSummaryMemoryBuffer({
        maxFraction: DEFAULT_MAX_FRACTION,
        llm: bareLlm(options.summarizer ?? this.llm),
      });
    this.retriever = options.retriever;
    this.team = [...(options.team ?? [])];
    this.subagents = options.subagents ?? false;
    this.subagentLlm = options.subagentLlm;
    this.subagentMaxTurns = options.subagentMaxTurns ?? 25;
    this.subagentMaxConcurrency = options.subagentMaxConcurrency ?? 4;
    this.subagentTimeoutMs = options.subagentTimeoutMs;
    this.maxTurns = options.maxTurns ?? 100;
    this.warnNearLimits = options.warnNearLimits ?? false;
    this.warningThreshold = options.warningThreshold ?? 0.7;
    this.criticalRemainingTurns = options.criticalRemainingTurns ?? 3;
    this.onContextUsage = options.onContextUsage;
    this.maxToolOutputTokens = options.maxToolOutputTokens;

    if (this.subagentMaxConcurrency < 1) {
      throw new UserError(`subagentMaxConcurrency must be at least 1 (got ${this.subagentMaxConcurrency}).`);
    }
    if (this.subagentTimeoutMs !== undefined && this.subagentTimeoutMs <= 0) {
      throw new UserError(`subagentTimeoutMs must be positive (got ${this.subagentTimeoutMs}).`);
    }
    const type = this.responseSchema()?.type;
    if (type !== undefined && type !== "object") {
      throw new UserError(
        `responseModel must be an object, not "${type}": put the value in a property of one.`,
      );
    }
  }

  /** The same agent with an empty history, that can run alongside this one. */
  clone(): Agent<T> {
    const copy: Agent<T> = Object.assign(Object.create(Object.getPrototypeOf(this)), this);
    copy.id = newId();
    copy.tools = [...this.tools];
    copy.history = this.history.fresh();
    copy.totalUsage = new AgentUsage();
    copy.delegationUsage = new AgentUsage();
    copy.pausedSubagents = new Map();
    copy.activeRuns = 0;
    return copy;
  }

  /**
   * Run until the agent has an answer (or has to stop, see `finishReason`).
   * Without `input`, resume the run that paused for approvals.
   */
  async run(input?: ModelInput | null, options: RunOptions = {}): Promise<AgentResponse<T>> {
    const run = new Run<T>(this, false, options.signal);
    for await (const _ of this.execute(run, this.runMessages(input), options));
    return run.response;
  }

  /** Same as `run`, with its events as they happen. */
  runStream(input?: ModelInput | null, options: RunOptions = {}): AgentStream<T> {
    const run = new Run<T>(this, true, options.signal);
    const events = this.execute(run, this.runMessages(input), options);
    return new AgentStream(events, run.response, run.controller);
  }

  /** The tool calls waiting for approval, read from the history. */
  getPendingApprovals(): ToolApprovalRequest[] {
    return pendingToolCalls(this.history.messages).flatMap(
      (call) => this.pausedSubagents.get(call.id)?.requests ?? [approvalRequest(call)],
    );
  }

  /** Size of the next request against the model's window. */
  async contextUsage(): Promise<ContextUsage> {
    const window = await this.llm.contextWindowInfo();
    this.history.contextWindow = window.tokens;
    this.history.contextWindowResolved = window.resolved;
    return this.history.contextUsage();
  }

  private runMessages(input: ModelInput | null | undefined): Message[] {
    if (input === undefined || input === null) {
      if (pendingToolCalls(this.history.messages).length) return [];
      throw new UserError("`input` is required: no tool call is waiting for approval.");
    }
    // Copies: the run marks its task.
    const messages = toMessages(input).map((message) => message.with({}));
    if (!messages.length) throw new UserError("`input` has no message.");
    return messages;
  }

  private responseSchema(): JsonSchema | null {
    return this.responseModel ? toJsonSchema(this.responseModel) : null;
  }

  // --- The run -------------------------------------------------------------

  private async *execute(run: Run<T>, messages: Message[], options: RunOptions): Events {
    const { response } = run;
    if (this.activeRuns > 0) {
      logger.warn("This agent is already running: both runs write in the same history. Use `agent.clone()`.");
    }
    this.activeRuns += 1;
    try {
      yield run.record(new AgentEventStarted(run.ids));
      try {
        await this.prepare(run, messages, options.context);
        yield* this.settlePending(run, options.approvals ?? {}, messages.length === 0);
        this.history.addMessages(messages);
        if (this.reasoningModel && messages.length) yield* this.plan(run, this.reasoningModel);
        this.finish(run, yield* this.loop(run));
      } catch (error) {
        if (!run.signal.aborted) throw error;
        this.finish(run, "interrupted");
      }
      yield run.record(new AgentEventCompleted(run.ids));
    } finally {
      // The consumer left, or the run failed: what it spent still counts.
      if (response.finishReason === null) this.finish(run, "interrupted");
      this.activeRuns -= 1;
      await Promise.allSettled(run.sessions.map((session) => session.close()));
    }
  }

  private finish(run: Run<T>, reason: FinishReason): void {
    const { response } = run;
    if (reason === "interrupted") response.content = null;
    this.foldDelegationUsage(run);
    response.usage.add(this.history.drainUsage());
    response.finishReason = reason;
    this.totalUsage.add(response.usage);
  }

  /** Connect the tools and set what the history needs to know before the run. */
  private async prepare(run: Run<T>, messages: Message[], context: RunContext | undefined): Promise<void> {
    const tools = [...this.tools];
    for (const server of this.mcpServers) {
      const session = await raceAbort(server.openSession(), run.signal);
      run.sessions.push(session);
      tools.push(...(await raceAbort(session.getTools(), run.signal)));
    }
    if (this.maxToolOutputTokens) tools.push(this.outputReader(this.maxToolOutputTokens));
    const delegable = tools.filter((t) => t.name !== READ_TOOL_OUTPUT);
    const delegations = this.handoffTools(run);
    if (this.subagents) delegations.push(this.spawnTool(run, delegable));
    run.delegations = new Set(delegations.map((t) => t.name));
    tools.push(...delegations);
    for (const tool of tools) {
      if (run.tools.has(tool.name)) {
        logger.warn(
          `Several tools are named '${tool.name}': only the last one is offered. ` +
            "Give an MCP server a `toolPrefix` to tell its tools apart.",
        );
      }
      run.tools.set(tool.name, tool);
    }

    const task = [...messages, ...this.history.messages.toReversed()].find((m) => m.role === "user");
    const query = textOf((messages.at(-1) ?? task)?.content ?? null) ?? "";
    run.systemPrompt = await this.buildSystemPrompt(query, context);
    this.history.systemPrompt = run.systemPrompt;
    this.history.reservedTokens = this.offeredTools(run).reduce(
      (total, { name, description, parameters }) =>
        total + this.history.tokenizer(JSON.stringify({ name, description, parameters })),
      0,
    );
    this.pinTask(messages);
  }

  private async buildSystemPrompt(query: string, context: RunContext | undefined): Promise<string> {
    if (this.systemPrompt) return this.systemPrompt.trim();
    const documents = this.retriever ? await this.retriever.search(query) : [];
    return buildSystemPrompt({
      instructions: this.instructions,
      responseSchema: this.responseSchema(),
      references: documents.map((document) => document.content),
      context,
    });
  }

  /** The task of a run survives every compaction; that of the run before no longer needs to. */
  private pinTask(messages: Message[]): void {
    const task = messages.findLast((m) => m.role === "user");
    if (!task) return;
    for (const message of this.history.messages) {
      if (message.extra.pinned_by !== "agent") continue;
      unpin(message);
      delete message.extra.pinned_by;
    }
    pin(task).extra.pinned_by = "agent";
  }

  /** The planner gets the names of the tools, not the tools: planning must not act. */
  private async *plan(run: Run<T>, model: ChatBase): Events {
    const tools = [...run.tools.values()].map((t) => `${t.name}: ${t.description.trim().split("\n")[0]}`);
    const planner = new Agent({
      name: "ReasoningAgent",
      llm: model,
      instructions: tools.length
        ? [
            ...PLANNER_INSTRUCTIONS,
            "The agent executing your plan has access to the following tools; reference them in the plan " +
              `but do not try to call them yourself: ${tools.join("; ")}`,
          ]
        : PLANNER_INSTRUCTIONS,
    });
    await this.history.compact();
    const conversation = this.history.get().filter((m) => m.role !== "system");
    const { content, reasoningContent, usage } = await planner.run(conversation, { signal: run.signal });
    run.response.usage.add(usage);
    run.signal.throwIfAborted();
    if (content?.trim()) run.systemPrompt = `${run.systemPrompt}\n\n${planSection(content.trim())}`.trim();
    if (reasoningContent) yield this.recordThinking(run, reasoningContent);
  }

  private recordThinking(run: Run<T>, content: string): AgentEvent {
    return run.record(new AgentEventThinking({ ...run.ids, content }));
  }

  private async *loop(run: Run<T>): Events<FinishReason> {
    const { response } = run;
    let validationRetries = MAX_VALIDATION_RETRIES;
    let forceAnswer = false;
    let cutTurns = 0;

    for (let turnsLeft = this.maxTurns - 1; turnsLeft >= 0; turnsLeft--) {
      if (response.pendingApprovals.length) return "approval_required"; // a resumed sub-agent paused again
      run.signal.throwIfAborted();
      const turn = yield* this.callModel(run, turnsLeft, forceAnswer);
      let cutShort = turn.finishReason as CutShortReason | null;

      const answer = await this.answerFromToolCalls(run, turn.toolCalls, cutShort);
      if (answer !== null) {
        // Recorded as text: a call without a result would be refused at the next turn.
        const rest = turn.parts.filter((p) => !(p instanceof ToolCall || p instanceof TextContent));
        turn.parts = [...rest, new TextContent(answer)];
        cutShort = null; // it is whole: another call of the turn was cut
        if (run.streaming) yield run.record(new AgentEventContent({ ...run.ids, content: answer }));
      }

      const { thinking, text, toolCalls } = turn;
      if (thinking) {
        response.reasoningContent = [response.reasoningContent, thinking].filter(Boolean).join("\n\n");
      }
      if (!run.streaming) {
        if (thinking) yield this.recordThinking(run, thinking);
        if (text) yield run.record(new AgentEventContent({ ...run.ids, content: text }));
      }

      const cut = cutShort ? cutToolCalls(toolCalls) : new Set<ToolCall>();
      const message = new Message({
        role: "assistant",
        content: text,
        // Servers that parse the arguments of past calls would refuse half-written JSON.
        toolCalls: toolCalls.map((call) => {
          const dict = call.toMessageDict();
          return cut.has(call) ? { ...dict, function: { ...dict.function, arguments: "{}" } } : dict;
        }),
        thinkingParts: this.llm.thinkingPartsOf(turn),
      });
      this.history.addMessage(message);
      if (turn.usage) this.history.observeUsage(run.window, turn.usage.inputTokens, turn.usage.outputTokens);

      if (!toolCalls.length) {
        cutTurns = 0;
        const parsed = await this.validateAnswer(text);
        if (!parsed.ok && validationRetries > 0) {
          validationRetries -= 1;
          forceAnswer = true;
          this.history.addMessage(new Message({ role: "user", content: invalidAnswer(parsed.error) }));
          continue;
        }
        if (parsed.ok) response.parsed = parsed.value;
        else
          logger.error(
            `The answer still fails validation after ${MAX_VALIDATION_RETRIES} retries: ${parsed.error}`,
          );
        response.content = text;
        response.messages.push(message);
        return cutShort ?? "stop";
      }

      yield* this.refuseCutCalls(run, [...cut], cutShort);
      cutTurns = cut.size ? cutTurns + 1 : 0;
      const calls = toolCalls.filter((call) => !cut.has(call));
      const gated = (call: ToolCall) => run.tools.get(call.name)?.requiresApproval ?? false;
      yield* this.toolRound(
        run,
        calls.filter((call) => !gated(call)),
      );
      yield* this.requestApprovals(run, calls.filter(gated).map(approvalRequest));

      if (run.toolChoice === "required" || typeof run.toolChoice === "object") run.toolChoice = "auto";
      if (response.pendingApprovals.length) {
        response.content = text || null;
        return "approval_required";
      }
      if (cutTurns >= MAX_CUT_SHORT_TURNS) {
        logger.warn(`Agent stopped: its tool calls were cut short ${cutTurns} turns in a row.`);
        return cutShort ?? "length";
      }
    }
    if (response.pendingApprovals.length) return "approval_required";
    logger.warn(`Agent stopped after maxTurns=${this.maxTurns} without a final answer.`);
    return "max_turns";
  }

  /**
   * One LLM call; the result has `finishReason` null unless the answer was cut.
   *
   * With tools, the provider is never asked for a structured answer: many
   * compatible servers would then make tool calls impossible. The schema is one
   * more tool, `final_result`, forced once an answer failed its validation.
   */
  private async *callModel(run: Run<T>, turnsLeft: number, forceAnswer: boolean): Events<ModelResponse> {
    const llm = this.llm.clone();
    llm.tools = this.offeredTools(run);
    llm.toolChoice = llm.tools.length ? run.toolChoice : undefined;
    llm.responseFormat = run.tools.size ? undefined : this.responseModel;
    if (forceAnswer && this.responseModel && run.tools.size) {
      llm.toolChoice = { type: "function", function: { name: FINAL_RESULT_TOOL } };
    }

    const contextUsage = await this.contextUsage();
    this.onContextUsage?.(contextUsage);
    const notice = this.limitNotice(contextUsage, turnsLeft);
    this.history.systemPrompt = notice ? `${run.systemPrompt}\n\n${notice}`.trim() : run.systemPrompt;
    await this.history.compact();
    const window = this.history.get();
    run.window = window;

    const options: CallOptions = { signal: run.signal };
    if (!run.streaming) {
      const turn = await raceAbort(llm.invoke(window, options), run.signal);
      run.response.usage.add(turn.usage);
      return new ModelResponse({
        parts: turn.parts,
        usage: turn.usage,
        finishReason: asCutShort(turn.finishReason),
      });
    }

    const parts: ResponsePart[] = [];
    const usage = new RequestUsage();
    let cutShort: CutShortReason | null = null;
    try {
      for await (const chunk of untilAborted(llm.stream(window, options), run.signal)) {
        if (chunk.usage) usage.accumulate(chunk.usage);
        for (const part of chunk.parts) appendPart(parts, part);
        cutShort = asCutShort(chunk.finishReason) ?? cutShort;
        if (chunk.thinking) yield this.recordThinking(run, chunk.thinking);
        if (chunk.text) yield run.record(new AgentEventContent({ ...run.ids, content: chunk.text }));
      }
    } finally {
      run.response.usage.add(usage);
    }
    return new ModelResponse({ parts, usage, finishReason: cutShort });
  }

  private offeredTools(run: Run<T>): BaseTool[] {
    const tools = [...run.tools.values()];
    const parameters = this.responseSchema();
    if (tools.length && parameters) tools.push(finalResultTool(parameters));
    return tools;
  }

  private limitNotice(usage: ContextUsage, turnsLeft: number): string | null {
    if (!this.warnNearLimits) return null;
    const lines: string[] = [];
    const used = usage.usedTokens / usage.limitTokens;
    const percent = `${Math.round(usage.fraction * 100)}%`;
    if (used >= 1) {
      lines.push(
        `[CRITICAL] The context budget is exhausted (${percent} of the window): older messages ` +
          "are being compacted. Conclude: give your final answer now.",
      );
    } else if (used >= this.warningThreshold) {
      lines.push(
        `[URGENT] ${percent} of the context window is used; older messages will be compacted ` +
          "soon. Wrap up the task and give your final answer.",
      );
    }
    if (turnsLeft <= this.criticalRemainingTurns) {
      lines.push(
        `[CRITICAL] ${turnsLeft} turn(s) left before the run stops without an answer. Give your final answer now.`,
      );
    } else if (1 - turnsLeft / this.maxTurns >= this.warningThreshold) {
      lines.push(`[URGENT] ${turnsLeft} of ${this.maxTurns} turns left. Wrap up and answer.`);
    }
    return lines.length ? `## Context notice\n\n${lines.join("\n")}` : null;
  }

  // --- Structured answers ----------------------------------------------------

  private async validateAnswer(answer: unknown): Promise<Parsed<T | null>> {
    if (!this.responseModel) return { ok: true, value: null };
    let value = answer;
    try {
      if (typeof answer !== "object") value = parseJson(String(answer ?? ""));
    } catch (error) {
      return { ok: false, error: errorMessage(error) };
    }
    if (value === null) return { ok: false, error: "The answer is empty." };
    return isZodSchema(this.responseModel)
      ? parseWithSchema(this.responseModel as z.ZodType<T>, value)
      : { ok: true, value: value as T };
  }

  /**
   * The answer as JSON when a call of the turn gives it: a call to `final_result`,
   * or to a tool that does not exist with arguments that fit the schema (some
   * models "call" the schema by its title). It ends the run: the other calls are not made.
   */
  private async answerFromToolCalls(
    run: Run<T>,
    calls: ToolCall[],
    cutShort: CutShortReason | null,
  ): Promise<string | null> {
    if (!this.responseModel) return null;
    const cut = cutShort ? cutToolCalls(calls) : new Set();
    for (const call of calls) {
      if (run.tools.has(call.name) || cut.has(call)) continue;
      let args: Record<string, any>;
      try {
        args = callArguments(call);
      } catch {
        continue;
      }
      if (!(await this.validateAnswer(args)).ok) continue;
      const skipped = calls.filter((other) => other !== call).map((other) => other.name);
      if (skipped.length) logger.warn(`Final result received: tool calls [${skipped}] not executed`);
      return JSON.stringify(args);
    }
    return null;
  }

  // --- Tool calls --------------------------------------------------------------

  private toolStarted(run: Run<T>, call: ToolCall): AgentEvent {
    return run.record(
      new AgentEventToolStarted({
        ...run.ids,
        toolCallId: call.id,
        toolName: call.name,
        toolArgs: displayArguments(call),
      }),
    );
  }

  private toolCompleted(run: Run<T>, call: ToolCall, result: Message): AgentEvent {
    this.history.addMessage(result);
    run.response.messages.push(result);
    return run.record(
      new AgentEventToolCompleted({
        ...run.ids,
        toolCallId: call.id,
        toolName: call.name,
        toolArgs: displayArguments(call),
        toolMetadata: result.extra[TOOL_METADATA_KEY] ?? null,
        content: result.content as string,
      }),
    );
  }

  private async *refuseCutCalls(run: Run<T>, calls: ToolCall[], reason: CutShortReason | null): Events {
    if (!calls.length) return;
    logger.warn(`Tool call(s) cut short (${reason}): ${calls.map((call) => call.name).join(", ")}`);
    for (const call of calls) {
      const content = reason === "length" ? cutShortCall(call.name) : filteredCall(call.name);
      yield this.toolStarted(run, call);
      yield this.toolCompleted(run, call, toolMessage(call, content, true));
    }
  }

  /** Run the calls together, and record their results in order. */
  private async *toolRound(run: Run<T>, calls: ToolCall[]): Events {
    if (!calls.length) return;
    const results = new Map<ToolCall, Message | null>();
    const recorded = new Set<ToolCall>();
    let work: Promise<unknown> | undefined;
    try {
      for (const call of calls) yield this.toolStarted(run, call);
      let working = true;
      work = Promise.allSettled(
        calls.map(async (call) => {
          results.set(call, await this.runTool(run, call));
        }),
      ).finally(() => {
        working = false;
      });
      while (working) {
        await run.subagentEvents.wait(work);
        for (const event of run.subagentEvents.drain()) yield run.record(event);
      }
      run.signal.throwIfAborted();
      for (const call of calls) {
        recorded.add(call);
        const result = results.get(call);
        if (!result) continue; // a sub-agent that waits for approvals
        run.response.usage.toolCalls += 1;
        yield this.toolCompleted(run, call, result);
      }
    } finally {
      await work; // over at once if the run was interrupted
      // Every call gets a result, or the provider would refuse the history.
      for (const call of calls) {
        if (recorded.has(call) || results.get(call) === null) continue;
        this.history.addMessage(results.get(call) ?? toolMessage(call, INTERRUPTED_CALL, true));
      }
    }
    this.foldDelegationUsage(run);
    for (const call of calls) {
      yield* this.requestApprovals(run, this.pausedSubagents.get(call.id)?.requests ?? []);
    }
  }

  /** The result of a call; a failure becomes the text the model reads. Null when a sub-agent paused. */
  private async runTool(run: Run<T>, call: ToolCall): Promise<Message | null> {
    const tool = run.tools.get(call.name);
    if (!tool) return toolMessage(call, await this.unknownTool(call), true);
    try {
      const args = callArguments(call);
      logger.info(`[Tool Call] '${call.name}'(${JSON.stringify(args)})`);
      const context: ToolContext = { toolCallId: call.id, signal: run.signal };
      const work = tool.run(args, context);
      const { content, metadata } = await (run.delegations.has(call.name)
        ? work
        : raceAbort(work, run.signal));
      return new ToolResponse({
        toolCallId: call.id,
        toolName: call.name,
        content: this.limitOutput(call.name, content ?? ""),
        metadata,
      }).toMessage();
    } catch (error) {
      if (error instanceof SubagentPausedError) return null;
      if (run.signal.aborted) throw error;
      logger.error(`Error executing tool '${call.name}': ${errorMessage(error)}`);
      return toolMessage(call, `Error executing tool '${call.name}': ${errorMessage(error)}`, true);
    }
  }

  private async unknownTool(call: ToolCall): Promise<string> {
    if (call.name === FINAL_RESULT_TOOL && this.responseModel) {
      // A valid one ended the run before it got here.
      const parsed = await this.validateAnswer(displayArguments(call));
      return invalidAnswer(parsed.ok ? "The arguments were incomplete." : parsed.error);
    }
    logger.error(`Tool ${call.name} does not exist`);
    const hint = this.responseModel
      ? `. To give your final answer, call the \`${FINAL_RESULT_TOOL}\` tool.`
      : "";
    return `Tool ${call.name} does not exist${hint}`;
  }

  private limitOutput(toolName: string, content: string): string {
    const limit = this.maxToolOutputTokens;
    if (!limit || toolName === READ_TOOL_OUTPUT) return content;
    const tokens = this.history.tokenizer(content);
    if (tokens <= limit) return content;
    const ref = `out_${newId().slice(-8)}`;
    this.toolOutputs.set(ref, content);
    if (this.toolOutputs.size > MAX_STORED_TOOL_OUTPUTS) {
      this.toolOutputs.delete(this.toolOutputs.keys().next().value!);
    }
    const start = keepTokensFromText(content, limit, this.history.tokenizer);
    return (
      `${start}\n[Output truncated: ${tokens} tokens in total, ${content.length} characters. ` +
      `Read the rest with ${READ_TOOL_OUTPUT}(ref='${ref}', offset=${start.length}).]`
    );
  }

  private outputReader(maxTokens: number): BaseTool {
    const maxLength = maxTokens * 4;
    return new Tool({
      name: READ_TOOL_OUTPUT,
      description: "Read part of a long tool result that was set aside.",
      parameters: {
        type: "object",
        properties: {
          ref: { type: "string", description: "The reference given in the truncated result." },
          offset: { type: "integer", description: "Character offset to start reading from.", default: 0 },
          length: { type: "integer", description: "Number of characters to read.", default: maxLength },
        },
        required: ["ref"],
      },
      execute: ({ ref, offset, length }) => {
        const text = this.toolOutputs.get(ref);
        if (text === undefined) return `Unknown reference '${ref}'.`;
        const start = Math.max(Math.trunc(Number(offset) || 0), 0);
        const count = Math.min(Math.max(Math.trunc(Number(length) || maxLength), 1), maxLength);
        const end = Math.min(start + count, text.length);
        const position =
          end < text.length
            ? `[${end} of ${text.length} characters read; continue with offset=${end}]`
            : `[end of output, ${text.length} characters]`;
        return `${text.slice(start, end)}\n${position}`;
      },
    });
  }

  // --- Approvals -----------------------------------------------------------------

  private async *requestApprovals(run: Run<T>, requests: ToolApprovalRequest[]): Events {
    for (const request of requests) {
      run.response.pendingApprovals.push(request);
      const { toolCallId, toolName, toolArgs, subagentCallId } = request;
      const metadata: Record<string, any> = subagentCallId ? { subagent_call_id: subagentCallId } : {};
      yield run.record(
        new AgentEventToolApprovalRequired({ ...run.ids, toolCallId, toolName, toolArgs, metadata }),
      );
    }
  }

  /**
   * Settle the calls the previous run paused on: run the approved ones, and give
   * a result to the others. A call without a decision is refused too: the user
   * moved on, and a call cannot stay without a result.
   */
  private async *settlePending(run: Run<T>, approvals: ToolApprovals, resuming: boolean): Events {
    const pending = pendingToolCalls(this.history.messages);
    const pendingIds = new Set(pending.map((call) => call.id));
    for (const id of this.pausedSubagents.keys()) if (!pendingIds.has(id)) this.pausedSubagents.delete(id);
    const subagentIds = new Set(
      [...this.pausedSubagents.values()].flatMap((paused) => paused.requests.map((r) => r.toolCallId)),
    );
    for (const [id, decision] of Object.entries(approvals)) {
      if (subagentIds.has(id)) run.subagentApprovals[id] = decision;
      else if (!pendingIds.has(id)) logger.warn(`Ignoring approval '${id}': no such tool call is pending.`);
    }

    const approved: ToolCall[] = [];
    const refused: Array<[ToolCall, string]> = [];
    for (const call of pending) {
      const decision = approvals[call.id ?? ""];
      if (this.pausedSubagents.has(call.id)) {
        if (resuming) {
          approved.push(call);
        } else {
          this.pausedSubagents.delete(call.id);
          refused.push([call, SUBAGENT_ABANDONED]);
        }
      } else if (decision === true) {
        approved.push(call);
      } else {
        const denied = decision === false ? new ToolDenied() : decision;
        const reason = denied instanceof ToolDenied ? denied.message : UNANSWERED_APPROVAL;
        logger.info(`[Tool Call] '${call.name}' denied: ${reason}`);
        refused.push([call, reason]);
      }
    }
    // Refusals first: if the approved calls are interrupted, nothing is left pending.
    for (const [call, reason] of refused) yield this.toolCompleted(run, call, toolMessage(call, reason));
    yield* this.toolRound(run, approved);
  }

  // --- Delegation ------------------------------------------------------------------

  private foldDelegationUsage(run: Run<T>): void {
    const usage = run.pendingDelegationUsage;
    run.response.usage.add(usage);
    run.response.delegationUsage.add(usage);
    this.delegationUsage.add(usage);
    Object.assign(usage, new AgentUsage());
  }

  private handoffTools(run: Run<T>): BaseTool[] {
    const names = new Set<string>();
    return this.team.map((member) => {
      const name = handoffName(member, names);
      names.add(name);
      return new Tool({
        name,
        description: member.description ?? `Delegate a task to the '${member.name ?? "agent"}' agent.`,
        parameters: {
          type: "object",
          properties: {
            task: { type: "string", description: "The full task or question to delegate to the teammate." },
          },
          required: ["task"],
        },
        maxRetries: 1,
        execute: async ({ task }, { signal }) => {
          const response = await member.clone().run(String(task), { signal });
          run.pendingDelegationUsage.add(response.usage);
          return delegationResult("handoff", member.name ?? "agent", response);
        },
      });
    });
  }

  private spawnTool(run: Run<T>, delegable: BaseTool[]): BaseTool {
    const tools = new Map(delegable.map((tool) => [tool.name, tool]));
    return new Tool({
      name: SPAWN_AGENT_TOOL,
      description: spawnAgentDescription(this.subagentLlm !== undefined),
      parameters: spawnAgentParameters([...tools.keys()], this.subagentLlm !== undefined),
      maxRetries: 1,
      execute: (args, { toolCallId }) => this.spawnSubagent(run, tools, args, toolCallId),
    });
  }

  private async spawnSubagent(
    run: Run<T>,
    tools: Map<string, BaseTool>,
    args: Record<string, any>,
    callId: string | null,
  ): Promise<string> {
    let paused = this.pausedSubagents.get(callId);
    this.pausedSubagents.delete(callId);
    let input: string | null = null;
    if (paused) {
      // The connections of the run that launched it are closed: use those of this one.
      paused.worker.tools = paused.worker.tools.map((tool) => tools.get(tool.name) ?? tool);
    } else {
      const error = subagentRequestError(args, tools);
      if (error) return `[sub-agent failed] ${error}`;
      input = String(args.prompt);
      paused = this.launchSubagent(run, tools, args, callId);
    }

    const { worker, description } = paused;
    const { response, elapsedMs, timedOut } = await this.runSubagent(run, paused, input, callId);
    if (response.finishReason === "approval_required" && callId) {
      const requests = response.pendingApprovals.map(
        (request) => new ToolApprovalRequest({ ...request, subagentCallId: callId }),
      );
      this.pausedSubagents.set(callId, { worker, description, requests, elapsedMs });
      throw new SubagentPausedError();
    }
    run.subagentEvents.push(
      new AgentEventSubagentCompleted({
        ...run.ids,
        toolCallId: callId,
        subagentId: worker.id,
        description,
        finishReason: timedOut ? "timeout" : response.finishReason,
        usage: response.usage,
        durationSeconds: Math.round(elapsedMs) / 1000,
      }),
    );
    if (timedOut) {
      return (
        `[sub-agent failed] The sub-agent did not finish within ${this.subagentTimeoutMs! / 1000}s and was stopped. ` +
        "Do the task yourself, or split it into smaller tasks."
      );
    }
    return delegationResult("sub-agent", worker.name!, response);
  }

  private launchSubagent(
    run: Run<T>,
    available: Map<string, BaseTool>,
    args: Record<string, any>,
    callId: string | null,
  ): PausedSubagent {
    const description = String(args.description ?? "");
    const label = head(description.split(/\s+/).join(" ").trim(), 60);
    const tools = [...new Set<string>(args.tools ?? [])].map((name) => available.get(name)!);
    const llm = bareLlm((args.model !== "strong" && this.subagentLlm) || this.llm);
    const worker = new Agent({
      name: label ? `${SUBAGENT_NAME}: ${label}` : SUBAGENT_NAME,
      instructions: SUBAGENT_INSTRUCTIONS,
      llm,
      tools,
      responseModel: args.output_schema ? { type: "object", ...args.output_schema } : undefined,
      maxTurns: this.subagentMaxTurns,
      maxToolOutputTokens: this.maxToolOutputTokens,
    });
    const toolNames = tools.map((tool) => tool.name);
    logger.info(`[Sub-agent] ${description} (tools: ${toolNames.join(", ") || "none"})`);
    run.subagentEvents.push(
      new AgentEventSubagentStarted({
        ...run.ids,
        toolCallId: callId,
        subagentId: worker.id,
        description,
        tools: toolNames,
        model: llm.model,
      }),
    );
    return { worker, description, requests: [], elapsedMs: 0 };
  }

  private async runSubagent(
    run: Run<T>,
    { worker, requests, elapsedMs }: PausedSubagent,
    input: string | null,
    callId: string | null,
  ): Promise<{ response: AgentResponse; elapsedMs: number; timedOut: boolean }> {
    const approvals = Object.fromEntries(
      requests
        .filter((r) => r.toolCallId in run.subagentApprovals)
        .map((r) => [r.toolCallId, run.subagentApprovals[r.toolCallId]!]),
    );
    await run.subagentSlots.acquire();
    const started = performance.now();
    const timeout = this.subagentTimeoutMs === undefined ? null : AbortSignal.timeout(this.subagentTimeoutMs);
    const signal = timeout ? AbortSignal.any([run.signal, timeout]) : run.signal;
    try {
      let response: AgentResponse;
      if (run.streaming) {
        const stream = worker.runStream(input, { approvals, signal });
        for await (const event of stream) {
          event.metadata.subagent_call_id = callId;
          run.subagentEvents.push(event);
        }
        response = stream.response;
      } else {
        response = await worker.run(input, { approvals, signal });
      }
      run.pendingDelegationUsage.add(response.usage);
      return {
        response,
        elapsedMs: elapsedMs + performance.now() - started,
        timedOut: response.finishReason === "interrupted" && (timeout?.aborted ?? false),
      };
    } finally {
      run.subagentSlots.release();
    }
  }
}

/** A copy of an LLM without the tools and format it may have been given. */
function bareLlm(llm: ChatBase): ChatBase {
  const copy = llm.clone();
  copy.tools = [];
  copy.toolChoice = undefined;
  copy.responseFormat = undefined;
  return copy;
}

function finalResultTool(parameters: JsonSchema): BaseTool {
  return new Tool({
    name: FINAL_RESULT_TOOL,
    description:
      "Return your final answer. Call this once you have gathered everything you need: " +
      "its arguments are the complete, final answer.",
    parameters,
    execute: (args) => args,
  });
}

function toolMessage(call: ToolCall, content: string, error = false): Message {
  return new ToolResponse({
    toolCallId: call.id,
    toolName: call.name,
    content,
    toolCallError: error,
  }).toMessage();
}

function approvalRequest(call: ToolCall): ToolApprovalRequest {
  return new ToolApprovalRequest({
    toolCallId: call.id ?? "",
    toolName: call.name,
    toolArgs: displayArguments(call),
  });
}

function asCutShort(reason: string | null): CutShortReason | null {
  return reason === "length" || reason === "content_filter" ? reason : null;
}

/** Add a streamed part, joined to the last one when it continues it. */
function appendPart(parts: ResponsePart[], part: ResponsePart): void {
  const last = parts.at(-1);
  if (part instanceof TextContent && last instanceof TextContent) {
    parts[parts.length - 1] = new TextContent(last.content + part.content);
  } else if (
    part instanceof ThinkingContent &&
    last instanceof ThinkingContent &&
    !Object.keys(last.extra).length
  ) {
    parts[parts.length - 1] = new ThinkingContent(last.content + part.content, part.extra);
  } else {
    parts.push(part);
  }
}

function handoffName(member: Agent<any>, taken: Set<string>): string {
  const slug = (member.name ?? "agent")
    .toLowerCase()
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .replace(/[^a-z0-9_]+/g, "_")
    .replace(/^_+|_+$/g, "");
  const name = `ask_${slug || "agent"}`;
  if (!taken.has(name)) return name;
  let n = 2;
  while (taken.has(`${name}_${n}`)) n++;
  return `${name}_${n}`;
}

function subagentRequestError(args: Record<string, any>, tools: Map<string, BaseTool>): string | null {
  const { prompt, tools: names = [], model, output_schema: schema } = args;
  if (typeof prompt !== "string" || !prompt.trim()) return "`prompt` is required: it is the whole task.";
  if (names !== null && !Array.isArray(names)) return "`tools` must be a list of tool names.";
  const unknown = (names ?? []).filter((name: string) => !tools.has(name));
  if (unknown.length) {
    const available = [...tools.keys()].join(", ") || "none";
    return `Unknown or non-delegable tools: ${unknown.join(", ")}. Delegable tools: ${available}.`;
  }
  if (model !== undefined && model !== null && !SUBAGENT_MODELS.includes(model)) {
    return `Unknown model '${model}'. Use one of: ${SUBAGENT_MODELS.join(", ")}.`;
  }
  if (schema !== undefined && schema !== null) {
    const isObject = isRecord(schema) && (schema.type === "object" || (!schema.type && schema.properties));
    if (!isObject) return "output_schema must be the JSON Schema of an object.";
  }
  return null;
}
