import { randomUUID } from "node:crypto";
import { createServer, type RequestListener, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { NodeStreamableHTTPServerTransport, toNodeHandler } from "@modelcontextprotocol/node";
import { createMcpHandler } from "@modelcontextprotocol/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  Agent,
  type ElicitationAnswer,
  MCPConnectionError,
  type MCPElicitation,
  type MCPServer,
  MCPServerSse,
  MCPServerStdio,
  MCPServerStreamableHttp,
} from "../src/index.js";
import { resultToText } from "../src/tools/mcp.js";
// @ts-expect-error a plain JavaScript module, also run as a script
import { createTools } from "./fixtures/mcp-tools.mjs";
import { call, ScriptedLLM, turn } from "./helpers.js";

const STDIO = fileURLToPath(new URL("./fixtures/mcp-stdio.mjs", import.meta.url));

let http: Server | undefined;
afterEach(async () => {
  http?.closeAllConnections();
  await new Promise((resolve) => (http ? http.close(resolve) : resolve(null)));
  http = undefined;
});
const listen = async (listener: RequestListener) => {
  http = createServer(listener);
  await new Promise<void>((resolve) => http!.listen(0, "127.0.0.1", resolve));
  return `http://127.0.0.1:${(http.address() as AddressInfo).port}/mcp`;
};

/** The current protocol: no session, one request at a time. */
const modern = (seen: any[] = []) => {
  const handler = toNodeHandler(createMcpHandler(createTools));
  return listen((req, res) => {
    seen.push(req.headers);
    void handler(req, res);
  });
};

/** The protocol before it: a handshake, then a session. */
const legacy = (seen: string[] = []) => {
  const sessions = new Map<string, NodeStreamableHTTPServerTransport>();
  return listen(async (req, res) => {
    const id = req.headers["mcp-session-id"] as string | undefined;
    seen.push(req.method!);
    let transport = id ? sessions.get(id) : undefined;
    if (!transport) {
      const created: NodeStreamableHTTPServerTransport = new NodeStreamableHTTPServerTransport({
        sessionIdGenerator: randomUUID,
        onsessioninitialized: (sessionId: string) => void sessions.set(sessionId, created),
      });
      transport = created;
      await createTools().connect(transport);
    }
    await transport.handleRequest(req, res);
  });
};

const runTool = async (server: MCPServer, name: string, args = {}) => {
  const agent = new Agent({ llm: new ScriptedLLM(turn(call(name, args)), "ok"), mcpServers: [server] });
  await agent.run("go");
  return agent.history.messages[2]!.content as string;
};

describe.each([
  ["Streamable HTTP", async () => new MCPServerStreamableHttp({ url: await modern() })],
  ["Streamable HTTP with sessions", async () => new MCPServerStreamableHttp({ url: await legacy() })],
  ["stdio", async () => new MCPServerStdio({ command: process.execPath, args: [STDIO] })],
])("%s", (_name, create) => {
  it("gives its tools to an agent", async () => {
    const llm = new ScriptedLLM(turn(call("add", { a: 1, b: 2 }), call("structured"), call("fail")), "ok");
    const agent = new Agent({ llm, mcpServers: [await create()] });
    await agent.run("go");
    expect(llm.requests[0]!.tools).toContain("add");
    expect(agent.history.messages.filter((m) => m.role === "tool").map((m) => m.content)).toEqual([
      '{"type":"text","text":"3"}',
      '{"n":1}',
      '{"isError":true,"content":[{"type":"text","text":"no such file"}]}',
    ]);
  });

  it("works outside of an agent, one connection per call", async () => {
    const tools = await (await create()).getTools();
    const add = tools.find((t) => t.name === "add")!;
    expect(add.parameters.required).toEqual(["a", "b"]);
    expect((await add.run({ a: 2, b: 2 })).content).toContain("4");
  });
});

describe("elicitation", () => {
  const ask = async (answer: (request: MCPElicitation) => ElicitationAnswer, url: string) => {
    const handler = vi.fn(answer);
    const server = new MCPServerStreamableHttp({ url, name: "ops", elicitation: handler });
    return { handler, result: await runTool(server, "deploy", { env: "prod" }) };
  };

  it.each([
    ["the current protocol", modern],
    ["the one before", legacy],
  ])("asks the user, with %s", async (_name, serve) => {
    const { handler, result } = await ask(() => ({ confirm: true }), await serve());
    expect(result).toContain("deployed to prod");
    expect(handler.mock.calls[0]![0]).toMatchObject({ server: "ops", message: "Deploy to prod?", url: null });
    expect(handler.mock.calls[0]![0].schema!.properties).toHaveProperty("confirm");
  });

  it("can be declined or cancelled", async () => {
    const url = await modern();
    expect((await ask(() => false, url)).result).toContain("answer: decline");
    expect((await ask(() => null, url)).result).toContain("answer: cancel");
    const broken = await ask(() => {
      throw new Error("no terminal");
    }, url);
    expect(broken.result).toContain("answer: cancel");
  });
});

it("uses one session per run, and closes it", async () => {
  const seen: string[] = [];
  const server = new MCPServerStreamableHttp({ url: await legacy(seen), toolPrefix: "math" });
  const llm = new ScriptedLLM(
    turn(call("math_add", { a: 1, b: 2 })),
    turn(call("math_add", { a: 1, b: 2 })),
    "ok",
  );
  await new Agent({ llm, mcpServers: [server] }).run("go");
  expect(seen.filter((method) => method === "DELETE")).toHaveLength(1);
});

it("calls a headers function for each request", async () => {
  const seen: any[] = [];
  let n = 0;
  const server = new MCPServerStreamableHttp({
    url: await modern(seen),
    headers: async () => ({ authorization: `t${++n}` }),
  });
  await runTool(server, "add", { a: 1, b: 2 });
  expect(seen.map((headers) => headers.authorization)).toEqual(seen.map((_, i) => `t${i + 1}`));
});

it("survives a server that dies: the next call gets a new one", async () => {
  const server = new MCPServerStdio({ command: process.execPath, args: [STDIO] });
  const llm = new ScriptedLLM(turn(call("die")), turn(call("add", { a: 1, b: 2 })), "ok");
  const agent = new Agent({ llm, mcpServers: [server] });
  await agent.run("go");
  const [died, added] = agent.history.messages.filter((m) => m.role === "tool").map((m) => m.content);
  expect(died).toContain("Error executing tool 'die'");
  expect(added).toContain("3");
});

it("stops a call with the run, or after readTimeoutMs", async () => {
  const url = await modern();
  const agent = new Agent({
    llm: new ScriptedLLM(turn(call("hang"))),
    mcpServers: [new MCPServerStreamableHttp({ url })],
  });
  expect((await agent.run("go", { signal: AbortSignal.timeout(300) })).finishReason).toBe("interrupted");
  expect(await runTool(new MCPServerStreamableHttp({ url, readTimeoutMs: 200 }), "hang")).toContain(
    "timed out",
  );
});

describe("connection errors name the server and the cause", () => {
  const failure = async (server: MCPServer) => {
    const error = await new Agent({ llm: new ScriptedLLM(), mcpServers: [server] }).run("go").catch((e) => e);
    expect(error).toBeInstanceOf(MCPConnectionError);
    return error.message as string;
  };

  it.each([MCPServerStreamableHttp, MCPServerSse])("%o", async (Server) => {
    const url = await listen((_req, res) => res.writeHead(401).end());
    expect(await failure(new Server({ url, name: "crm" }))).toMatch(/MCP server crm: .*401.*credentials/);
    expect(await failure(new Server({ url: "http://127.0.0.1:1/mcp", name: "crm" }))).toMatch(
      /crm: .*(ECONNREFUSED|bad port)/,
    );
  });

  it("no answer", async () => {
    const url = await listen(() => {});
    expect(await failure(new MCPServerStreamableHttp({ url, timeoutMs: 100 }))).toContain("within 0.1 s");
  });

  it("not a command, or one that stops", async () => {
    expect(await failure(new MCPServerStdio({ command: "no-such-command" }))).toContain("ENOENT");
    const exits = new MCPServerStdio({ command: process.execPath, args: ["-e", ""] });
    expect(await failure(exits)).toContain("closed the connection before answering");
  });
});

it("does not repeat structured content", () => {
  const block = (text: string) => ({ type: "text" as const, text });
  expect(resultToText({ content: [block("7")], structuredContent: { result: 7 } })).toBe('{"result":7}');
  expect(resultToText({ content: [block("seven")], structuredContent: { n: 7 } })).toBe(
    '{"type":"text","text":"seven","structuredContent":{"n":7}}',
  );
  expect(resultToText({ content: [] })).toBe("");
});
