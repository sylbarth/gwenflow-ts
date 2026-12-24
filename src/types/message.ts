import { readFileSync } from "node:fs";
import { basename, extname } from "node:path";
import { Serializable } from "./serializable.js";

type Bytes = Uint8Array;
const toBase64 = (bytes: Bytes) => Buffer.from(bytes).toString("base64");

const MEDIA_TYPES: Record<string, string> = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".bmp": "image/bmp",
  ".pdf": "application/pdf",
  ".txt": "text/plain",
  ".md": "text/markdown",
  ".csv": "text/csv",
  ".html": "text/html",
  ".json": "application/json",
};
const mediaTypeOf = (path: string) => MEDIA_TYPES[extname(path).toLowerCase()];

export class TextContent extends Serializable {
  readonly kind = "text" as const;
  content: string;

  constructor(content: string) {
    super();
    this.content = content;
  }
}

/** The model's reasoning. `extra` holds what a provider needs back verbatim (block signatures). */
export class ThinkingContent extends Serializable {
  readonly kind = "thinking" as const;
  content: string;
  extra: Record<string, any>;

  constructor(content: string, extra: Record<string, any> = {}) {
    super();
    this.content = content;
    this.extra = extra;
  }
}

/** An image, by `url` or as base64 `data`. */
export class ImageContent extends Serializable {
  readonly kind = "image" as const;
  url: string | null;
  data: string | null;
  mediaType: string;
  detail: "auto" | "low" | "high" | null;
  extra: Record<string, any>;

  constructor(init: {
    url?: string | null;
    data?: string | null;
    mediaType?: string;
    detail?: "auto" | "low" | "high" | null;
    extra?: Record<string, any>;
  }) {
    super();
    this.url = init.url ?? null;
    this.data = init.data ?? null;
    this.mediaType = init.mediaType ?? "image/jpeg";
    this.detail = init.detail ?? null;
    this.extra = init.extra ?? {};
  }

  static fromUrl(url: string, detail?: "auto" | "low" | "high"): ImageContent {
    return new ImageContent({ url, detail });
  }

  static fromBytes(bytes: Bytes, mediaType = "image/jpeg", detail?: "auto" | "low" | "high"): ImageContent {
    return new ImageContent({ data: toBase64(bytes), mediaType, detail });
  }

  static fromPath(path: string, detail?: "auto" | "low" | "high"): ImageContent {
    return ImageContent.fromBytes(readFileSync(path), mediaTypeOf(path) ?? "image/jpeg", detail);
  }
}

/** Base64 audio, sent to a model or produced by it. */
export class AudioContent extends Serializable {
  readonly kind = "audio" as const;
  data: string;
  format: string;
  transcript: string | null;
  extra: Record<string, any>;

  constructor(init: {
    data: string;
    format?: string;
    transcript?: string | null;
    extra?: Record<string, any>;
  }) {
    super();
    this.data = init.data;
    this.format = init.format ?? "wav";
    this.transcript = init.transcript ?? null;
    this.extra = init.extra ?? {};
  }

  static fromBytes(bytes: Bytes, format = "wav"): AudioContent {
    return new AudioContent({ data: toBase64(bytes), format });
  }

  static fromPath(path: string): AudioContent {
    return AudioContent.fromBytes(readFileSync(path), extname(path).slice(1).toLowerCase() || "wav");
  }
}

/** A file, typically a PDF: a provider `fileId`, base64 `data` or a `url`. */
export class FileContent extends Serializable {
  readonly kind = "file" as const;
  fileId: string | null;
  data: string | null;
  url: string | null;
  filename: string | null;
  mediaType: string;
  extra: Record<string, any>;

  constructor(init: {
    fileId?: string | null;
    data?: string | null;
    url?: string | null;
    filename?: string | null;
    mediaType?: string;
    extra?: Record<string, any>;
  }) {
    super();
    this.fileId = init.fileId ?? null;
    this.data = init.data ?? null;
    this.url = init.url ?? null;
    this.filename = init.filename ?? null;
    this.mediaType = init.mediaType ?? "application/pdf";
    this.extra = init.extra ?? {};
  }

  static fromFileId(fileId: string): FileContent {
    return new FileContent({ fileId });
  }

  static fromUrl(url: string, mediaType?: string): FileContent {
    return new FileContent({ url, mediaType });
  }

  static fromBytes(bytes: Bytes, mediaType?: string, filename?: string): FileContent {
    return new FileContent({ data: toBase64(bytes), mediaType, filename });
  }

  static fromPath(path: string): FileContent {
    return FileContent.fromBytes(readFileSync(path), mediaTypeOf(path), basename(path));
  }
}

/** A tool call as it is stored in a message: the OpenAI nested shape, whatever the provider. */
export interface ToolCallDict {
  id: string | null;
  type: "function";
  function: { name: string; arguments: string };
  /** Provider data to send back with the call, e.g. Gemini's thought signature. */
  extra_content?: Record<string, any>;
}

/** A tool call the model asks for. `arguments` is the JSON the model wrote, or an object. */
export class ToolCall extends Serializable {
  readonly kind = "tool-call" as const;
  id: string | null;
  name: string;
  arguments: string | Record<string, any> | null;
  extra: Record<string, any> | undefined;

  constructor(init: {
    id?: string | null;
    name: string;
    arguments?: string | Record<string, any> | null;
    extra?: Record<string, any>;
  }) {
    super();
    this.id = init.id ?? null;
    this.name = init.name;
    this.arguments = init.arguments ?? null;
    this.extra = init.extra;
  }

  toMessageDict(): ToolCallDict {
    const args = this.arguments;
    const dict: ToolCallDict = {
      id: this.id,
      type: "function",
      function: { name: this.name, arguments: typeof args === "string" ? args : JSON.stringify(args ?? {}) },
    };
    if (this.extra) dict.extra_content = this.extra;
    return dict;
  }
}

/** A part of a message, in a provider's own shape: passed through untouched. */
export type RawPart = Record<string, any> & { kind?: never };
export type MessagePart = TextContent | ImageContent | AudioContent | FileContent | RawPart;
export type ResponsePart = TextContent | ThinkingContent | ImageContent | AudioContent | ToolCall;

export type Role = "system" | "user" | "assistant" | "tool";
const ROLES: readonly string[] = ["system", "user", "assistant", "tool"];

export interface MessageInit {
  role: Role;
  content?: string | MessagePart[] | null;
  name?: string | null;
  toolCallId?: string | null;
  toolCalls?: ToolCallDict[] | null;
  thinkingParts?: ThinkingContent[] | null;
  extra?: Record<string, any>;
}

/** One turn of a conversation, provider-neutral. */
export class Message extends Serializable {
  role: Role;
  content: string | MessagePart[] | null;
  name: string | null;
  toolCallId: string | null;
  toolCalls: ToolCallDict[] | null;
  /** Reasoning to send back on the next turn (Anthropic and Gemini signatures). */
  thinkingParts: ThinkingContent[] | null;
  extra: Record<string, any>;

  constructor(init: MessageInit) {
    super();
    if (!ROLES.includes(init.role)) throw new TypeError(`${init.role} must be one of ${ROLES.join(",")}`);
    this.role = init.role;
    this.content = Array.isArray(init.content) ? init.content.map(partFromDict) : (init.content ?? null);
    this.name = init.name ?? null;
    this.toolCallId = init.toolCallId ?? null;
    this.toolCalls = init.toolCalls ?? null;
    this.thinkingParts =
      init.thinkingParts?.map((p) =>
        p instanceof ThinkingContent ? p : new ThinkingContent((p as any).content, (p as any).extra),
      ) ?? null;
    this.extra = init.extra ?? {};
  }

  /** A message from its serialized form, written by this library or by the Python one. */
  static fromDict(data: Record<string, any>): Message {
    return new Message({
      role: data.role,
      content: data.content,
      name: data.name,
      toolCallId: data.tool_call_id ?? data.toolCallId,
      toolCalls: data.tool_calls ?? data.toolCalls,
      thinkingParts: data.thinking_parts ?? data.thinkingParts,
      extra: data.extra,
    });
  }

  static from(message: MessageLike): Message {
    return message instanceof Message ? message : Message.fromDict(message);
  }

  /** A shallow copy with some fields replaced; `extra` is copied one level deep. */
  with(changes: Partial<MessageInit>): Message {
    const copy = Object.assign(Object.create(Message.prototype) as Message, this);
    copy.extra = { ...this.extra };
    return Object.assign(copy, changes);
  }

  override toDict(): Record<string, any> {
    return Object.fromEntries(
      Object.entries(super.toDict()).filter(
        ([, v]) =>
          v !== null &&
          !(Array.isArray(v) && v.length === 0) &&
          !(Object.getPrototypeOf(v) === Object.prototype && Object.keys(v).length === 0),
      ),
    );
  }

  /** The Chat Completions shape, shared by every OpenAI-compatible server. */
  toOpenAI(): Record<string, any> {
    const dict: Record<string, any> = {
      role: this.role,
      content: Array.isArray(this.content) ? this.content.map(partToOpenAI) : this.content,
    };
    if (this.name !== null) dict.name = this.name;
    if (this.toolCallId !== null) dict.tool_call_id = this.toolCallId;
    if (this.toolCalls?.length) {
      dict.tool_calls = this.toolCalls.map(({ extra_content: _, ...call }) => call);
    }
    // Only an assistant turn that calls tools may have no content.
    if (dict.content === null) {
      if (dict.tool_calls) delete dict.content;
      else dict.content = "";
    }
    return dict;
  }
}

export type MessageLike = Message | (MessageInit & Record<string, any>) | Record<string, any>;
/** What a model or an agent takes: a question, or the messages of a conversation. */
export type ModelInput = string | readonly MessageLike[];

export function toMessages(input: ModelInput): Message[] {
  if (typeof input === "string") return [new Message({ role: "user", content: input })];
  return input.map((m) => (m instanceof Message ? m : Message.fromDict(m)));
}

function partFromDict(part: any): MessagePart {
  if (part instanceof Serializable || typeof part !== "object" || part === null) return part;
  switch (part.kind) {
    case "text":
      return new TextContent(part.content);
    case "image":
      return new ImageContent({ ...part, mediaType: part.media_type ?? part.mediaType });
    case "audio":
      return new AudioContent(part);
    case "file":
      return new FileContent({
        ...part,
        fileId: part.file_id ?? part.fileId,
        mediaType: part.media_type ?? part.mediaType,
      });
    default:
      return part;
  }
}

/** The text of a message content, its other parts left out; null when it has none. */
export function textOf(content: Message["content"]): string | null {
  if (typeof content === "string") return content || null;
  const texts = content?.filter((p) => p instanceof TextContent).map((p) => p.content);
  return texts?.length ? texts.join(" ") : null;
}

function partToOpenAI(part: MessagePart): Record<string, any> {
  if (part instanceof TextContent) return { type: "text", text: part.content };
  if (part instanceof ImageContent) {
    return {
      type: "image_url",
      image_url: { url: imageUrl(part), ...(part.detail && { detail: part.detail }) },
    };
  }
  if (part instanceof AudioContent) {
    return { type: "input_audio", input_audio: { data: part.data, format: part.format } };
  }
  if (part instanceof FileContent) {
    if (part.fileId) return { type: "file", file: { file_id: part.fileId } };
    if (part.data) {
      return {
        type: "file",
        file: {
          file_data: `data:${part.mediaType};base64,${part.data}`,
          ...(part.filename && { filename: part.filename }),
        },
      };
    }
    if (part.url) {
      throw new TypeError(
        "OpenAI Chat Completions does not accept URL-only files: upload the file and use FileContent.fromFileId(...).",
      );
    }
    throw new TypeError("FileContent requires `fileId`, `data` or `url`.");
  }
  return part;
}

/** The URL of an image: its own, or a `data:` URI of its bytes. */
export function imageUrl(part: ImageContent): string {
  if (part.url) return part.url;
  if (part.data) return `data:${part.mediaType};base64,${part.data}`;
  throw new TypeError("ImageContent requires either `url` or `data`.");
}
