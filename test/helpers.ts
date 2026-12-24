import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import {
  type CallOptions,
  ChatBase,
  type Message,
  type ModelInput,
  ModelResponse,
  RequestUsage,
  type ResponsePart,
  TextContent,
  ToolCall,
  toMessages,
} from "../src/index.js";

export interface Turn {
  parts: ResponsePart[];
  finishReason?: string;
}

export interface SeenRequest {
  messages: Message[];
  tools: string[];
  toolChoice: unknown;
  responseFormat: unknown;
}

type Script = Turn | string | Error | ((request: SeenRequest) => Turn | string | Promise<Turn | string>);

/** An LLM that plays its script and records what it was sent. Each call costs 10 + 5 tokens. */
export class ScriptedLLM extends ChatBase {
  script: Script[];
  requests: SeenRequest[] = [];
  /** False for a server that does not count its tokens. */
  countsTokens = true;

  constructor(...script: Script[]) {
    super({ model: "scripted", contextWindow: 100_000 });
    this.script = script;
  }

  private async next(input: ModelInput): Promise<Turn> {
    const request = {
      messages: toMessages(input).map((m) => m.with({})),
      tools: this.tools.map((t) => t.name),
      toolChoice: this.toolChoice,
      responseFormat: this.responseFormat,
    };
    this.requests.push(request);
    const step = this.script.shift();
    if (step === undefined) throw new Error("the script is over");
    if (step instanceof Error) throw step;
    const turn = typeof step === "function" ? await step(request) : step;
    return typeof turn === "string" ? { parts: [new TextContent(turn)] } : turn;
  }

  async invoke(input: ModelInput, _options?: CallOptions): Promise<ModelResponse> {
    const { parts, finishReason = null } = await this.next(input);
    return new ModelResponse({ parts, finishReason, usage: this.countsTokens ? usage() : null });
  }

  async *stream(input: ModelInput, _options?: CallOptions): AsyncGenerator<ModelResponse, void, undefined> {
    const { parts, finishReason = null } = await this.next(input);
    for (const part of parts) {
      if (part instanceof TextContent) {
        for (const word of part.content.split(/(?<= )/)) {
          yield new ModelResponse({ parts: [new TextContent(word)] });
        }
      } else if (!(part instanceof ToolCall)) yield new ModelResponse({ parts: [part] });
    }
    yield new ModelResponse({
      parts: parts.filter((p) => p instanceof ToolCall),
      finishReason,
      usage: this.countsTokens ? usage() : null,
    });
  }
}

const usage = () => new RequestUsage({ inputTokens: 10, outputTokens: 5 });

let calls = 0;
export const call = (name: string, args: object | string = {}, id = `call_${++calls}`) =>
  new ToolCall({ id, name, arguments: typeof args === "string" ? args : JSON.stringify(args) });
export const turn = (...parts: Array<ResponsePart | string>): Turn => ({
  parts: parts.map((p) => (typeof p === "string" ? new TextContent(p) : p)),
});

export interface Exchange {
  method: string;
  url: string;
  headers: IncomingMessage["headers"];
  body: any;
}

type Reply =
  { status?: number; json: unknown } | { events: Array<{ event?: string; data: unknown }>; hang?: boolean };

/** An HTTP server that answers with the given replies, in order, and records the requests. */
export async function fakeApi(...replies: Reply[]) {
  const requests: Exchange[] = [];
  const server = createServer(async (req: IncomingMessage, res: ServerResponse) => {
    let text = "";
    for await (const chunk of req) text += chunk;
    requests.push({
      method: req.method!,
      url: req.url!,
      headers: req.headers,
      body: text ? JSON.parse(text) : null,
    });
    const reply = replies.shift() ?? { status: 400, json: { error: { message: "no reply left" } } };
    if ("json" in reply) {
      res
        .writeHead(reply.status ?? 200, { "content-type": "application/json" })
        .end(JSON.stringify(reply.json));
      return;
    }
    res.writeHead(200, { "content-type": "text/event-stream" });
    for (const { event, data } of reply.events) {
      if (event) res.write(`event: ${event}\n`);
      res.write(`data: ${typeof data === "string" ? data : JSON.stringify(data)}\n\n`);
    }
    if (!reply.hang) res.end();
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    requests,
    close: () => {
      server.closeAllConnections();
      return new Promise((resolve) => server.close(resolve));
    },
  };
}

export async function collect<T>(items: AsyncIterable<T>): Promise<T[]> {
  const all: T[] = [];
  for await (const item of items) all.push(item);
  return all;
}
