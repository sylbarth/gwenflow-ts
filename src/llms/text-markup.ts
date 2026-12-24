import { type ResponsePart, TextContent, ThinkingContent, ToolCall } from "../types/message.js";
import { newCallId } from "../utils/ids.js";
import { isRecord } from "../utils/json.js";

const OPEN = "<think>";
const CLOSE = "</think>";

/** Pull the `<think>` blocks local models write inline out of a whole text. */
export function splitThinkTags(content: string): { thinking: string | null; text: string } {
  const blocks = [...content.matchAll(/<think>([\s\S]*?)<\/think>/g)].map((m) => m[1]!.trim());
  if (!blocks.length) return { thinking: null, text: content };
  return { thinking: blocks.join("\n\n"), text: content.replace(/<think>[\s\S]*?<\/think>/g, "").trim() };
}

/** Same as `splitThinkTags` on a stream; a tag may straddle two chunks. */
export class ThinkTagExtractor {
  private buffer = "";
  private thinking = false;

  feed(text: string): ResponsePart[] {
    this.buffer += text;
    const parts: ResponsePart[] = [];
    for (;;) {
      const tag = this.thinking ? CLOSE : OPEN;
      const index = this.buffer.indexOf(tag);
      if (index === -1) {
        this.emit(parts, this.buffer.length - partialTagLength(this.buffer, tag));
        return parts;
      }
      this.emit(parts, index);
      this.buffer = this.buffer.slice(tag.length);
      this.thinking = !this.thinking;
    }
  }

  /** What was held back, at the end of the stream. */
  flush(): ResponsePart[] {
    const parts: ResponsePart[] = [];
    this.emit(parts, this.buffer.length);
    return parts;
  }

  private emit(parts: ResponsePart[], length: number): void {
    const text = this.buffer.slice(0, length);
    this.buffer = this.buffer.slice(length);
    if (text) parts.push(this.thinking ? new ThinkingContent(text) : new TextContent(text));
  }
}

/** Length of the longest suffix of `text` that could be the start of `tag`. */
function partialTagLength(text: string, tag: string): number {
  for (let length = Math.min(tag.length - 1, text.length); length > 0; length--) {
    if (tag.startsWith(text.slice(-length))) return length;
  }
  return 0;
}

/**
 * Pull out the tool calls a local model wrote as text (`<tool_call>` markup its
 * server did not parse). Only calls to `toolNames` are recovered.
 */
export function recoverToolCalls(
  content: string,
  toolNames: ReadonlySet<string>,
): { calls: ToolCall[]; text: string } {
  const calls: ToolCall[] = [];
  const block = /<tool_call>([\s\S]*?)(?:<\/tool_call>|$)/g;
  for (const match of content.matchAll(block)) {
    const call = parseCall(match[1]!.trim());
    if (call && toolNames.has(call.name)) {
      calls.push(new ToolCall({ id: newCallId(), name: call.name, arguments: JSON.stringify(call.args) }));
    }
  }
  return calls.length ? { calls, text: content.replace(block, "").trim() } : { calls, text: content };
}

function parseCall(body: string): { name: string; args: Record<string, any> } | null {
  if (!body.startsWith("{")) {
    const name = /^(?:<function=)?\s*([A-Za-z0-9_.-]+)\s*>?/.exec(body)?.[1];
    if (!name) return null;
    const parameters = body.matchAll(/<parameter=([^>\s]+)>\n?([\s\S]*?)\n?<\/parameter>/g);
    return { name, args: Object.fromEntries([...parameters].map((m) => [m[1]!, m[2]!])) };
  }
  try {
    const data = JSON.parse(body);
    let args = data.arguments ?? data.parameters ?? {};
    if (typeof args === "string") args = JSON.parse(args);
    return typeof data.name === "string" && isRecord(args) ? { name: data.name, args } : null;
  } catch {
    return null;
  }
}
