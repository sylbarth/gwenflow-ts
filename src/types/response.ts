import { newId } from "../utils/ids.js";
import {
  AudioContent,
  ImageContent,
  Message,
  type ResponsePart,
  TextContent,
  ThinkingContent,
  ToolCall,
} from "./message.js";
import { Serializable } from "./serializable.js";
import { AgentUsage, type RequestUsage } from "./usage.js";

/** Key of `Message.extra` holding the metadata of a tool result (see `ToolReturn`). */
export const TOOL_METADATA_KEY = "tool_metadata";

/** Why an answer was cut before its end. */
export type CutShortReason = "length" | "content_filter";

/**
 * The result of one LLM call, or one chunk of a stream.
 *
 * `parts` keeps the pieces in the order the model emitted them; `text`,
 * `thinking` and `toolCalls` are views on it.
 */
export class ModelResponse extends Serializable {
  id = newId();
  parts: ResponsePart[];
  /** The parsed JSON, when a `responseFormat` asked for some. */
  parsed: unknown;
  finishReason: string | null;
  usage: RequestUsage | null;
  createdAt = new Date();

  constructor(
    init: {
      parts?: ResponsePart[];
      parsed?: unknown;
      finishReason?: string | null;
      usage?: RequestUsage | null;
    } = {},
  ) {
    super();
    this.parts = init.parts ?? [];
    this.parsed = init.parsed;
    this.finishReason = init.finishReason ?? null;
    this.usage = init.usage ?? null;
  }

  /** The text, parts that follow each other joined, others separated by a blank line. */
  get text(): string | null {
    const texts: string[] = [];
    let previous: ResponsePart | undefined;
    for (const part of this.parts) {
      if (part instanceof TextContent) {
        if (previous instanceof TextContent) texts[texts.length - 1] += part.content;
        else texts.push(part.content);
      }
      previous = part;
    }
    return texts.length ? texts.join("\n\n") : null;
  }

  get content(): string | null {
    return this.text;
  }

  get thinking(): string | null {
    const texts = this.parts.filter((p) => p instanceof ThinkingContent).map((p) => p.content);
    return texts.length ? texts.join("\n\n") : null;
  }

  get toolCalls(): ToolCall[] {
    return this.parts.filter((p) => p instanceof ToolCall);
  }

  get images(): ImageContent[] {
    return this.parts.filter((p) => p instanceof ImageContent);
  }

  /** The audio the model produced, its chunks put together. */
  get audio(): AudioContent | null {
    const parts = this.parts.filter((p) => p instanceof AudioContent);
    if (!parts.length) return null;
    // Each chunk is base64 on its own, padding included: decode before joining.
    const bytes = Buffer.concat(parts.map((p) => Buffer.from(p.data, "base64")));
    const transcripts = parts.map((p) => p.transcript).filter(Boolean);
    return new AudioContent({
      data: bytes.toString("base64"),
      format: parts.at(-1)!.format,
      transcript: transcripts.length ? transcripts.join("") : null,
      extra: Object.assign({}, ...parts.map((p) => p.extra)),
    });
  }
}

/** The result of one tool call; `metadata` is for the application and never reaches the model. */
export class ToolResponse extends Serializable {
  toolCallId: string | null;
  toolName: string;
  toolArgs: Record<string, any> = {};
  toolCallError: boolean | null;
  content: string | null;
  metadata: unknown;
  createdAt = new Date();

  constructor(init: {
    toolCallId: string | null;
    toolName: string;
    content?: string | null;
    toolCallError?: boolean;
    metadata?: unknown;
  }) {
    super();
    this.toolCallId = init.toolCallId;
    this.toolName = init.toolName;
    this.content = init.content ?? null;
    this.toolCallError = init.toolCallError ?? null;
    this.metadata = init.metadata;
  }

  toMessage(): Message {
    const message = new Message({ role: "tool", toolCallId: this.toolCallId, content: this.content });
    if (this.metadata !== undefined && this.metadata !== null) {
      message.extra[TOOL_METADATA_KEY] = this.metadata;
    }
    return message;
  }
}

/** A tool call that waits for the user's approval (see `requiresApproval`). */
export class ToolApprovalRequest extends Serializable {
  toolCallId: string;
  toolName: string;
  toolArgs: Record<string, any>;
  /** The `spawn_agent` call of the sub-agent that asks, when it is not the agent itself. */
  subagentCallId: string | null;

  constructor(init: {
    toolCallId: string;
    toolName: string;
    toolArgs?: Record<string, any>;
    subagentCallId?: string | null;
  }) {
    super();
    this.toolCallId = init.toolCallId;
    this.toolName = init.toolName;
    this.toolArgs = init.toolArgs ?? {};
    this.subagentCallId = init.subagentCallId ?? null;
  }
}

/** A refusal of a tool call; the model reads `message` in place of the result. */
export class ToolDenied {
  constructor(readonly message = "The user denied this tool call.") {}
}

/**
 * Decisions on the tool calls a run paused on, by tool call id. `true` runs the
 * call, `false` or a `ToolDenied` refuses it. Only an explicit `true` approves.
 */
export type ToolApprovals = Record<string, boolean | ToolDenied>;

type EventInit<T extends BaseAgentEvent> = { agentId: string; runId: string } & Partial<
  Omit<T, "eventType" | "agentId" | "runId" | "toDict" | "toJSON">
>;

/** What every event carries. `agentId` and `runId` tell apart agents that run together. */
export abstract class BaseAgentEvent extends Serializable {
  abstract readonly eventType: string;
  agentId = "";
  runId = "";
  content: string | null = null;
  metadata: Record<string, any> = {};
  createdAt = new Date();
}

export class AgentEventStarted extends BaseAgentEvent {
  readonly eventType = "started" as const;
  constructor(init: EventInit<AgentEventStarted>) {
    super();
    Object.assign(this, init);
  }
}

export class AgentEventCompleted extends BaseAgentEvent {
  readonly eventType = "completed" as const;
  constructor(init: EventInit<AgentEventCompleted>) {
    super();
    Object.assign(this, init);
  }
}

export class AgentEventContent extends BaseAgentEvent {
  readonly eventType = "content" as const;
  override content = "";
  constructor(init: EventInit<AgentEventContent>) {
    super();
    Object.assign(this, init);
  }
}

export class AgentEventThinking extends BaseAgentEvent {
  readonly eventType = "thinking" as const;
  override content = "";
  constructor(init: EventInit<AgentEventThinking>) {
    super();
    Object.assign(this, init);
  }
}

export class AgentEventToolStarted extends BaseAgentEvent {
  readonly eventType = "tool_started" as const;
  toolCallId: string | null = null;
  toolName: string | null = null;
  toolArgs: Record<string, any> = {};
  constructor(init: EventInit<AgentEventToolStarted>) {
    super();
    Object.assign(this, init);
  }
}

export class AgentEventToolCompleted extends BaseAgentEvent {
  readonly eventType = "tool_completed" as const;
  toolCallId: string | null = null;
  toolName: string | null = null;
  toolArgs: Record<string, any> = {};
  /** What the tool returned for the application alone (see `ToolReturn`). */
  toolMetadata: any = null;
  constructor(init: EventInit<AgentEventToolCompleted>) {
    super();
    Object.assign(this, init);
  }
}

export class AgentEventToolApprovalRequired extends BaseAgentEvent {
  readonly eventType = "tool_approval_required" as const;
  toolCallId: string | null = null;
  toolName: string | null = null;
  toolArgs: Record<string, any> = {};
  constructor(init: EventInit<AgentEventToolApprovalRequired>) {
    super();
    Object.assign(this, init);
  }
}

export class AgentEventSubagentStarted extends BaseAgentEvent {
  readonly eventType = "subagent_started" as const;
  toolCallId: string | null = null;
  subagentId: string | null = null;
  description: string | null = null;
  tools: string[] = [];
  skills: string[] = [];
  model: string | null = null;
  constructor(init: EventInit<AgentEventSubagentStarted>) {
    super();
    Object.assign(this, init);
  }
}

export class AgentEventSubagentCompleted extends BaseAgentEvent {
  readonly eventType = "subagent_completed" as const;
  toolCallId: string | null = null;
  subagentId: string | null = null;
  description: string | null = null;
  finishReason: string | null = null;
  usage: AgentUsage | null = null;
  durationSeconds: number | null = null;
  constructor(init: EventInit<AgentEventSubagentCompleted>) {
    super();
    Object.assign(this, init);
  }
}

/** An event of a run, told apart by `eventType`. */
export type AgentEvent =
  | AgentEventStarted
  | AgentEventCompleted
  | AgentEventContent
  | AgentEventThinking
  | AgentEventToolStarted
  | AgentEventToolCompleted
  | AgentEventToolApprovalRequired
  | AgentEventSubagentStarted
  | AgentEventSubagentCompleted;

/**
 * How a run ended. `stop`: with an answer. `length` / `content_filter`: the
 * answer (or tool calls, twice in a row) was cut. `max_turns`: no answer.
 * `approval_required`: paused, see `pendingApprovals`. `interrupted`: the
 * stream was dropped or the run's signal aborted.
 */
export type FinishReason = "stop" | CutShortReason | "max_turns" | "approval_required" | "interrupted";

/** The result of `Agent.run()`. `parsed` is the validated answer when the agent has a `responseModel`. */
export class AgentResponse<T = unknown> extends Serializable {
  agentId: string;
  runId = newId();
  content: string | null = null;
  parsed: T | null = null;
  reasoningContent: string | null = null;
  /** The tool results of the run and its final answer. */
  messages: Message[] = [];
  events: AgentEvent[] = [];
  pendingApprovals: ToolApprovalRequest[] = [];
  finishReason: FinishReason | null = null;
  usage = new AgentUsage();
  /** The share of `usage` spent by teammates and sub-agents. */
  delegationUsage = new AgentUsage();
  createdAt = new Date();

  constructor(agentId: string) {
    super();
    this.agentId = agentId;
  }
}
