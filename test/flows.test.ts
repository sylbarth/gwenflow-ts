import { mkdtemp, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { composeTask } from "../src/flows/handlers.js";
import {
  AutoFlow,
  Flow,
  FlowError,
  FlowNodeError,
  FlowRunner,
  type NodeStatus,
  registerNodeType,
  tool,
  WikipediaTool,
} from "../src/index.js";
import { sleep } from "../src/utils/async.js";
import { fakeApi, ScriptedLLM } from "./helpers.js";

let dir: string;
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "gwenflow-"));
});
afterEach(() => vi.unstubAllEnvs());

type Handler = Parameters<typeof registerNodeType>[1];
const node = (name: string, type = "test.echo", more: object = {}) => ({ name, type, ...more });
const to = (...names: string[]) => [names.map((name) => ({ node: name }))];
const flow = (nodes: object[], connections = {}, settings = {}) =>
  Flow.fromDict({ name: "t", nodes, connections, settings });
const handle = (type: string, handler: Handler, options = {}) =>
  registerNodeType(`test.${type}`, handler, options);
handle("echo", (parameters, input) => ({ ...parameters, input }));

describe("loading", () => {
  const YAML = `
name: report
nodes:
  - name: Fetch
    type: gwenflow.httpRequest
    parameters: {url: "http://x"}
    credentials: {auth.token: API_TOKEN}
    settings: {timeout: 10, retries: 0}
  - name: Write
    type: gwenflow.Agent
    parameters: {task: "Sum up {Fetch}"}
connections:
  Fetch: [[{node: Write}]]
settings: {node_timeout: 60}
`;

  it("reads YAML, and writes it back", async () => {
    await writeFile(join(dir, "flow.yaml"), YAML);
    const loaded = await Flow.fromFile(join(dir, "flow.yaml"));
    expect(loaded.nodes[0]).toMatchObject({ credentials: { "auth.token": "API_TOKEN" }, version: 1 });
    expect(loaded.connections.Fetch).toEqual([[{ node: "Write", type: "main", index: 0 }]]);
    expect(loaded.sinks()).toEqual(["Write"]);
    await writeFile(join(dir, "again.yaml"), loaded.toYaml());
    expect((await Flow.fromFile(join(dir, "again.yaml"))).toDict()).toEqual(loaded.toDict());
  });

  it("reports every problem at once", () => {
    const build = () =>
      flow([node("a"), node("a"), { type: "x" }, node("b", "x", { settings: { timeout: -1 } })], {
        a: to("zz"),
        q: [],
      });
    expect(build).toThrow(FlowError);
    for (const problem of [
      /Duplicate node names: a/,
      /node #3: needs a non-empty `name`/,
      /unknown target node 'zz'/,
      /unknown source node 'q'/,
      /`timeout` must be a positive number/,
    ]) {
      expect(build).toThrow(problem);
    }
    expect(() => flow([node("a"), node("b")], { a: to("b"), b: to("a") })).toThrow(/cycle between: a, b/);
  });

  it("refuses to run a type it does not know", async () => {
    await expect(flow([node("a", "nope")]).run()).rejects.toThrow(/unknown type 'nope'/);
    await expect(flow([node("a", "gwenflow.pdfReader")]).run()).rejects.toThrow(/does not run yet/);
  });
});

describe("running", () => {
  it("gives each node the results of its parents", async () => {
    const results = await flow([node("a", "test.echo", { parameters: { v: 1 } }), node("b"), node("c")], {
      a: to("c"),
      b: to("c"),
    }).run();
    expect(results.a).toEqual({ v: 1, input: null });
    expect(results.c.input).toEqual({ a: { v: 1, input: null }, b: { input: null } });
  });

  it("runs independent nodes together", async () => {
    let running = 0;
    let most = 0;
    handle("slow", async () => {
      most = Math.max(most, ++running);
      await sleep(10);
      running--;
    });
    const results = await flow([node("a", "test.slow"), node("b", "test.slow")]).run();
    expect(most).toBe(2);
    expect(results.a).toBeNull();
  });

  it("stops the other nodes at the first failure", async () => {
    handle("boom", async () => {
      await sleep(5);
      throw new Error("boom");
    });
    let stopped = false;
    handle("wait", (_p, _i, { signal }) => sleep(5000, signal).then(() => (stopped = signal.aborted)));
    const statuses: Record<string, NodeStatus> = {};
    const run = flow([node("a", "test.boom"), node("b", "test.wait"), node("c")], { a: to("c") }).run({
      onStatus: (name, status) => {
        statuses[name] = status;
      },
    });
    const error = await run.catch((e) => e);
    expect(error).toBeInstanceOf(FlowNodeError);
    expect(error).toMatchObject({ node: "a", message: "Node 'a' failed: boom", cause: { message: "boom" } });
    expect(statuses).toEqual({ a: "failed", b: "cancelled", c: "skipped" });
    await sleep(1);
    expect(stopped).toBe(true);
  });

  it("stops with the signal of the caller", async () => {
    handle("wait", (_p, _i, { signal }) => sleep(5000, signal));
    const run = flow([node("a", "test.wait")]).run({ signal: AbortSignal.timeout(20) });
    await expect(run).rejects.toMatchObject({ name: "TimeoutError" });
  });

  it("retries the nodes that can be, within their timeout", async () => {
    let calls = 0;
    const flaky: Handler = () => {
      if (++calls < 2) throw new Error("503");
      return "ok";
    };
    handle("flaky", flaky, { idempotent: true });
    expect(await flow([node("a", "test.flaky")]).run()).toEqual({ a: "ok" });
    calls = 0;
    handle("write", flaky);
    await expect(flow([node("a", "test.write")]).run()).rejects.toThrow("503");
    expect(calls).toBe(1);
    handle("wait", (_p, _i, { signal }) => sleep(5000, signal));
    await expect(flow([node("a", "test.wait", { settings: { timeout: 0.02 } })]).run()).rejects.toThrow(
      /timed out after 0.02s$/,
    );
  });

  it("refuses a result that is not JSON", async () => {
    handle("cyclic", () => {
      const value: any = {};
      value.self = value;
      return value;
    });
    await expect(flow([node("a", "test.cyclic")]).run()).rejects.toThrow(/not JSON serializable/);
  });

  it("fills credentials in from the environment", async () => {
    vi.stubEnv("TOKEN_X", "secret");
    const build = (variable: string) =>
      flow([
        node("a", "test.echo", {
          parameters: { auth: { type: "bearer" } },
          credentials: { "auth.token": variable },
        }),
      ]);
    const loaded = build("TOKEN_X");
    expect((await loaded.run()).a.auth).toEqual({ type: "bearer", token: "secret" });
    expect(loaded.toYaml()).not.toContain("secret");
    await expect(build("MISSING_X").run()).rejects.toThrow(/environment variable MISSING_X/);
  });
});

describe("built-in nodes", () => {
  it("runs a Python script with the results of its parents", async () => {
    await writeFile(
      join(dir, "s.py"),
      "import json, sys\nprint(json.load(sys.stdin)['a']['v'] + int(sys.argv[1]))",
    );
    await writeFile(join(dir, "bad.py"), "raise ValueError('nope')");
    const python = (file: string, args: unknown[] = []) =>
      node("p", "gwenflow.Python", { parameters: { file, args, directory: dir } });
    const a = node("a", "test.echo", { parameters: { v: 2 } });
    expect((await flow([a, python("s.py", [3])], { a: to("p") }).run()).p).toBe("5");
    await expect(flow([python("bad.py")]).run()).rejects.toThrow(/exited with code 1:[\s\S]*nope/);
  });

  it("makes HTTP requests", async () => {
    const api = await fakeApi({ json: { ok: true } }, { status: 404, json: {} });
    const request = (parameters: object) =>
      flow([node("r", "gwenflow.httpRequest", { parameters: { url: `${api.url}/x`, ...parameters } })]).run();
    const auth = { type: "bearer", token: "t" };
    expect(await request({ method: "post", body: { a: 1 }, query_params: { q: "é" }, auth })).toEqual({
      r: { ok: true },
    });
    expect(api.requests[0]).toMatchObject({
      method: "POST",
      url: "/x?q=%C3%A9",
      body: { a: 1 },
      headers: { authorization: "Bearer t" },
    });
    await expect(request({ method: "POST" })).rejects.toThrow(/HTTP 404/);
    await api.close();
  });

  it("reads and writes JSON and CSV", async () => {
    const rows = [
      { name: 'Say "hi"', n: 1 },
      { name: "a,b", n: null },
    ];
    await writeFile(join(dir, "in.json"), JSON.stringify(rows));
    const file = (name: string) => ({ parameters: { file: join(dir, name) } });
    const results = await flow(
      [
        node("in", "gwenflow.jsonReader", file("in.json")),
        node("csv", "gwenflow.csvWriter", file("sub/out.csv")),
        node("json", "gwenflow.jsonWriter", file("out.json")),
      ],
      { in: to("csv", "json") },
    ).run();
    expect(results.csv.rows_written).toBe(2);
    expect(await readFile(join(dir, "sub/out.csv"), "utf8")).toBe('name,n\r\n"Say ""hi""",1\r\n"a,b",\r\n');
    expect(JSON.parse(await readFile(join(dir, "out.json"), "utf8"))).toEqual(rows);
    await expect(flow([node("in", "gwenflow.jsonReader", file("none.json"))]).run()).rejects.toThrow(
      /ENOENT/,
    );
  });

  it("runs an agent, with the result of its parent in the task", async () => {
    const api = await fakeApi({
      json: { choices: [{ message: { content: "short" }, finish_reason: "stop" }] },
    });
    vi.stubEnv("OPENAI_API_KEY", "k");
    vi.stubEnv("OPENAI_BASE_URL", api.url);
    const parameters = { model: "openai/gpt-4o", task: "Sum up {a}", instructions: "Be brief." };
    const built = flow(
      [node("a", "test.echo", { parameters: { v: 1 } }), node("w", "gwenflow.Agent", { parameters })],
      { a: to("w") },
    );
    expect((await new FlowRunner(built).run()).w).toBe("short");
    expect(api.requests[0]!.body.messages[1].content).toBe('Sum up {"v":1,"input":null}');
    await api.close();
  });
});

it("composes a task in one pass", () => {
  expect(composeTask("{a} then {zz}", { a: "{b}", b: 1 })).toBe(
    "{b} then {zz}\n\nContext from previous steps:\nOutput from b:\n1",
  );
});

describe("AutoFlow", () => {
  const plan = [
    { name: "Search", task: "Find", tools: ["WikipediaTool", "lookup"], depends_on: [] },
    { name: "Write", task: "Write", tools: null, depends_on: ["Search", "Ghost"] },
  ];
  const answer = `<thinking>[1]</thinking>\n\`\`\`json\n${JSON.stringify(plan)}\n\`\`\``;
  const lookup = tool({ name: "lookup", parameters: z.object({}), execute: () => "x" });

  it("plans a flow, then runs its agents", async () => {
    const llm = new ScriptedLLM(answer, "facts", "the report");
    const auto = new AutoFlow({ llm, tools: [new WikipediaTool(), lookup] });
    expect(await auto.run("Report on Rome")).toBe("the report");
    expect(llm.requests[0]!.messages[0]!.content).toContain("Report on Rome");
    expect(llm.requests[1]!.tools).toEqual(["WikipediaTool", "lookup"]);
    expect(llm.requests[2]!.messages.at(-1)!.content).toContain("Output from Search:\nfacts");
  });

  it("gives a plan to review, with portable tool names", async () => {
    const planned = await new AutoFlow({
      llm: new ScriptedLLM(answer),
      tools: [new WikipediaTool(), lookup],
    }).plan("q");
    expect(planned.nodes[0]!.parameters.tools).toEqual(["wikipedia", "lookup"]);
    expect(planned.sinks()).toEqual(["Write"]);
  });

  it("says when the model did not plan", async () => {
    await expect(new AutoFlow({ llm: new ScriptedLLM("Sorry, no.") }).plan("q")).rejects.toThrow(
      /did not answer with a plan/,
    );
  });
});
