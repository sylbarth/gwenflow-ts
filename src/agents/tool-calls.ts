import { type Message, ToolCall } from "../types/message.js";
import { isRecord } from "../utils/json.js";

/** The arguments of a call for display; what is not a JSON object comes as `{ raw }`. */
export function displayArguments(call: ToolCall): Record<string, any> {
  try {
    return callArguments(call);
  } catch {
    return { raw: call.arguments };
  }
}

/** The arguments of a call; throws, with a message for the model, when they are not a JSON object. */
export function callArguments({ arguments: args }: ToolCall): Record<string, any> {
  if (typeof args !== "string") return args ?? {};
  if (!args.trim()) return {};
  const parsed: unknown = JSON.parse(args);
  if (!isRecord(parsed)) throw new TypeError("The arguments must be a JSON object.");
  return parsed;
}

/**
 * The calls that the end of a turn cut, when the output limit or the content
 * filter stopped it: those whose JSON is incomplete, and the last one unless
 * its arguments are text that holds a whole object (without text, nothing tells
 * a whole call from a cut one).
 */
export function cutToolCalls(calls: readonly ToolCall[]): Set<ToolCall> {
  return new Set(
    calls.filter((call, index) => {
      const hasText = typeof call.arguments === "string" && call.arguments.trim() !== "";
      return hasText ? !isWhole(call) : index === calls.length - 1;
    }),
  );
}

function isWhole(call: ToolCall): boolean {
  try {
    callArguments(call);
    return true;
  } catch {
    return false;
  }
}

/** The calls of the last turn that have no result yet: all a paused run needs to resume. */
export function pendingToolCalls(messages: readonly Message[]): ToolCall[] {
  const answered = new Set<string | null>();
  for (const message of [...messages].reverse()) {
    if (message.role === "tool") {
      answered.add(message.toolCallId);
      continue;
    }
    if (message.role !== "assistant") return [];
    return (message.toolCalls ?? [])
      .filter((call) => !answered.has(call.id))
      .map((call) => new ToolCall({ id: call.id, ...call.function, extra: call.extra_content }));
  }
  return [];
}
