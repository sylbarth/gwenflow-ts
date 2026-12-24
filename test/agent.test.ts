import { describe, expect, expectTypeOf, it, vi } from "vitest";
import { z } from "zod";
import { Agent, ChatMemoryBuffer, Document, ToolDenied, ToolReturn, tool } from "../src/index.js";
import { validateToolPairs } from "../src/memory/compaction.js";
import { sleep } from "../src/utils/async.js";
import { countTextTokens } from "../src/utils/tokens.js";
import { call, collect, ScriptedLLM, turn } from "./helpers.js";

const add = tool({
  name: "add",
  description: "Add two numbers.",
  parameters: z.object({ a: z.number(), b: z.number() }),
  execute: ({ a, b }) => a + b,
});
const types = (events: Array<{ eventType: string }>) => events.map((e) => e.eventType);
const toolResults = (agent: Agent<any>) =>
  agent.history.messages.filter((m) => m.role === "tool").map((m) => m.content);

describe("run", () => {
  it("answers, and keeps the conversation", async () => {
    const llm = new ScriptedLLM("Hello!", "Again.");
    const agent = new Agent({ llm, instructions: "Be nice." });
    const response = await agent.run("Hi");
    expect(response.content).toBe("Hello!");
    expect(response.finishReason).toBe("stop");
    expect(response.usage).toMatchObject({ requests: 1, inputTokens: 10, outputTokens: 5 });
    expect(types(response.events)).toEqual(["started", "content", "completed"]);
    await agent.run("More");
    expect(llm.requests[1]!.messages.map((m) => m.role)).toEqual(["system", "user", "assistant", "user"]);
    expect(llm.requests[0]!.messages[0]!.content).toContain("Be nice.");
    expect(agent.totalUsage.requests).toBe(2);
  });

  it("runs the tools together and gives their results back in order", async () => {
    let running = 0;
    let most = 0;
    const slow = tool({
      name: "slow",
      parameters: z.object({ ms: z.number() }),
      execute: async ({ ms }) => {
        most = Math.max(most, ++running);
        await sleep(ms);
        running--;
        return `waited ${ms}`;
      },
    });
    const llm = new ScriptedLLM(
      turn(call("slow", { ms: 40 }), call("slow", { ms: 5 }), call("add", { a: 1, b: 2 })),
      "ok",
    );
    const agent = new Agent({ llm, tools: [slow, add] });
    const response = await agent.run("go");
    expect(most).toBe(2);
    expect(toolResults(agent)).toEqual(["waited 40", "waited 5", "3"]);
    expect(response.usage.toolCalls).toBe(3);
    expect(llm.tools).toEqual([]); // the user's model is left alone
  });

  it("tells the model about bad arguments, unknown tools and failures", async () => {
    const broken = tool({
      name: "broken",
      maxRetries: 1,
      parameters: z.object({}),
      execute: () => {
        throw new Error("boom");
      },
    });
    const llm = new ScriptedLLM(
      turn(call("add", { a: "x" }), call("add", "{oops"), call("nope"), call("broken")),
      "sorry",
    );
    const agent = new Agent({ llm, tools: [add, broken] });
    await agent.run("go");
    const [invalid, json, unknown, failure] = toolResults(agent) as string[];
    expect(invalid).toContain("Invalid arguments");
    expect(json).toContain("Error executing tool 'add'");
    expect(unknown).toBe("Tool nope does not exist");
    expect(failure).toBe("Error executing tool 'broken': boom");
  });

  it("keeps the metadata of a tool for the application", async () => {
    const search = tool({
      name: "search",
      parameters: z.object({}),
      execute: () => new ToolReturn({ returnValue: { hits: 2 }, metadata: { source: "a" } }),
    });
    const llm = new ScriptedLLM(turn(call("search")), "ok");
    const response = await new Agent({ llm, tools: [search] }).run("go");
    const done = response.events.find((e) => e.eventType === "tool_completed")!;
    expect(done.content).toBe('{"hits":2}');
    expect(done.toolMetadata).toEqual({ source: "a" });
    expect(done.toDict()).toMatchObject({ event_type: "tool_completed", tool_metadata: { source: "a" } });
  });

  it("stops at maxTurns", async () => {
    const llm = new ScriptedLLM(...Array.from({ length: 3 }, () => turn(call("add", { a: 1, b: 1 }))));
    const response = await new Agent({ llm, tools: [add], maxTurns: 3 }).run("go");
    expect(response.finishReason).toBe("max_turns");
    expect(response.content).toBeNull();
  });

  it("relaxes a forced tool choice after the first call, for the run only", async () => {
    const llm = new ScriptedLLM(
      turn(call("add", { a: 1, b: 1 })),
      "2",
      turn(call("add", { a: 1, b: 1 })),
      "2",
    );
    const agent = new Agent({ llm, tools: [add], toolChoice: "required" });
    await agent.run("go");
    await agent.run("go");
    expect(llm.requests.map((r) => r.toolChoice)).toEqual(["required", "auto", "required", "auto"]);
  });

  it("does not run tool calls that were cut, and gives up when it goes on", async () => {
    const execute = vi.fn();
    const write = tool({ name: "write", parameters: z.object({ text: z.string() }), execute });
    const cut = () => ({ ...turn(call("write", '{"text": "abc')), finishReason: "length" });
    const llm = new ScriptedLLM(cut(), cut());
    const agent = new Agent({ llm, tools: [write] });
    const response = await agent.run("go");
    expect(execute).not.toHaveBeenCalled();
    expect(response.finishReason).toBe("length");
    expect(agent.history.messages[1]!.toolCalls![0]!.function.arguments).toBe("{}");
  });

  it("reports a cut answer", async () => {
    const llm = new ScriptedLLM({ ...turn("half an ans"), finishReason: "length" });
    const response = await new Agent({ llm }).run("go");
    expect(response).toMatchObject({ content: "half an ans", finishReason: "length" });
  });

  it("lets the errors of the model through, and can go on", async () => {
    const agent = new Agent({ llm: new ScriptedLLM(new Error("503"), "back") });
    await expect(agent.run("go")).rejects.toThrow("503");
    expect((await agent.run("again")).content).toBe("back");
  });

  it("puts the documents of a retriever and the context in the prompt", async () => {
    const llm = new ScriptedLLM("ok");
    const search = vi.fn(async () => [new Document({ content: "Paris is in France." })]);
    await new Agent({ llm, retriever: { search } }).run("Where is Paris?", { context: { user: "Ada" } });
    const prompt = llm.requests[0]!.messages[0]!.content;
    expect(search).toHaveBeenCalledWith("Where is Paris?");
    expect(prompt).toContain("Paris is in France.");
    expect(prompt).toContain("Ada");
  });

  it("plans with a reasoning model that gets no tools", async () => {
    const planner = new ScriptedLLM("1. add");
    const llm = new ScriptedLLM("done");
    const response = await new Agent({ llm, reasoningModel: planner, tools: [add] }).run("go");
    expect(planner.requests[0]!.tools).toEqual([]);
    expect(llm.requests[0]!.messages[0]!.content).toContain("1. add");
    expect(llm.requests[0]!.messages.at(-1)!.role).toBe("user");
    expect(response.usage.requests).toBe(2);
  });

  it("sets long tool results aside, for the model to read", async () => {
    const long = tool({ name: "long", parameters: z.object({}), execute: () => "word ".repeat(500) });
    const llm = new ScriptedLLM(
      turn(call("long")),
      ({ messages }) => {
        const ref = /ref='(\w+)', offset=(\d+)/.exec(messages.at(-1)!.content as string)!;
        return turn(call("read_tool_output", { ref: ref[1], offset: Number(ref[2]), length: 10 }));
      },
      "ok",
    );
    const agent = new Agent({ llm, tools: [long], maxToolOutputTokens: 50 });
    await agent.run("go");
    const [cut, rest] = toolResults(agent) as string[];
    expect(cut).toContain("Output truncated");
    expect(rest).toMatch(/of 2500 characters read/);
  });

  it("compacts the history between turns without losing the task", async () => {
    const big = tool({
      name: "big",
      parameters: z.object({ n: z.number() }),
      execute: ({ n }) => `${n} `.repeat(400),
    });
    const llm = new ScriptedLLM(...[1, 2, 3, 4, 5, 6].map((n) => turn(call("big", { n }))), "end");
    llm.countsTokens = false;
    const history = new ChatMemoryBuffer({ tokenLimit: 2500 });
    await new Agent({ llm, tools: [big], history }).run("The task");
    for (const { messages } of llm.requests) {
      expect(messages.some((m) => m.content === "The task")).toBe(true);
      validateToolPairs(messages);
    }
    const sent = llm.requests
      .at(-1)!
      .messages.map((m) => m.content)
      .join("\n");
    expect(countTextTokens(sent)).toBeLessThan(2500);
    expect(history.compactions.length).toBeGreaterThan(0);
  });
});

describe("structured answers", () => {
  const City = z.object({ name: z.string(), population: z.number() });

  it("asks the provider for the schema when there is no tool", async () => {
    const llm = new ScriptedLLM('{"name": "Paris", "population": 2}');
    const agent = new Agent({ llm, responseModel: City });
    const response = await agent.run("go");
    expect(llm.requests[0]!.responseFormat).toBe(City);
    expect(response.parsed).toEqual({ name: "Paris", population: 2 });
    expectTypeOf(response.parsed).toEqualTypeOf<{ name: string; population: number } | null>();
  });

  it("offers final_result next to the tools, and forces it after an invalid answer", async () => {
    const llm = new ScriptedLLM(
      "Paris, 2 millions",
      turn(call("final_result", { name: "Paris", population: 2 })),
    );
    const agent = new Agent({ llm, responseModel: City, tools: [add] });
    const response = await agent.run("go");
    expect(llm.requests[0]).toMatchObject({ tools: ["add", "final_result"], responseFormat: undefined });
    expect(llm.requests[1]!.toolChoice).toEqual({ type: "function", function: { name: "final_result" } });
    expect(response.parsed).toEqual({ name: "Paris", population: 2 });
    validateToolPairs(agent.history.messages);
  });

  it("gives up after three corrections", async () => {
    const response = await new Agent({ llm: new ScriptedLLM("a", "b", "c", "d"), responseModel: City }).run(
      "go",
    );
    expect(response).toMatchObject({ parsed: null, content: "d", finishReason: "stop" });
  });

  it("refuses a schema that is not an object", () => {
    expect(() => new Agent({ llm: new ScriptedLLM(), responseModel: z.array(z.string()) })).toThrow(
      /must be an object/,
    );
  });
});

describe("runStream", () => {
  it("gives the events as they come, and the same response as run", async () => {
    const script = () =>
      new ScriptedLLM(turn("Let me see. ", call("add", { a: 1, b: 2 }, "c1")), "It is three.");
    const stream = new Agent({ llm: script(), tools: [add] }).runStream("go");
    const events = await collect(stream);
    const response = await new Agent({ llm: script(), tools: [add] }).run("go");
    expect(events.filter((e) => e.eventType === "content").map((e) => e.content)).toEqual([
      "Let ",
      "me ",
      "see. ",
      "It ",
      "is ",
      "three.",
    ]);
    expect(stream.response.content).toBe(response.content);
    expect(stream.response.usage).toEqual(response.usage);
    expect(types(stream.response.events)).toEqual(types(events));
  });

  it("finalResponse runs to the end", async () => {
    const response = await new Agent({ llm: new ScriptedLLM("Hi there") }).runStream("go").finalResponse();
    expect(response.content).toBe("Hi there");
  });

  it("stops the run when the loop is left, in the middle of a tool", async () => {
    let signal: AbortSignal | undefined;
    const forever = tool({
      name: "forever",
      parameters: z.object({}),
      execute: (_args, context) => {
        signal = context.signal;
        return new Promise(() => {});
      },
    });
    const agent = new Agent({
      llm: new ScriptedLLM(turn(call("forever"), call("forever")), "next"),
      tools: [forever],
    });
    const stream = agent.runStream("go");
    setTimeout(() => stream.abort(), 20);
    await collect(stream);
    expect(signal!.aborted).toBe(true);
    expect(stream.response.finishReason).toBe("interrupted");
    validateToolPairs(agent.history.messages);
    expect((await agent.run("go on")).content).toBe("next");
  });

  it("can be left with break", async () => {
    const agent = new Agent({ llm: new ScriptedLLM(turn("a b c"), "next") });
    const stream = agent.runStream("go");
    for await (const event of stream) if (event.eventType === "content") break;
    expect(stream.response.finishReason).toBe("interrupted");
    expect(agent.totalUsage.requests).toBe(1);
    expect((await agent.run("again")).content).toBe("next");
  });

  it("throws the errors of the model", async () => {
    const stream = new Agent({ llm: new ScriptedLLM(new Error("503")) }).runStream("go");
    await expect(collect(stream)).rejects.toThrow("503");
    await expect(stream.finalResponse()).rejects.toThrow("503");
  });
});

it("interrupts a run with a signal", async () => {
  const llm = new ScriptedLLM(() => new Promise<string>(() => {}));
  const response = await new Agent({ llm }).run("go", { signal: AbortSignal.timeout(20) });
  expect(response.finishReason).toBe("interrupted");
});

it("listens to the signal without a leak warning when many tools run", async () => {
  const warning = vi.fn();
  process.on("warning", warning);
  const nap = tool({ name: "nap", parameters: z.object({}), execute: () => sleep(5) });
  const llm = new ScriptedLLM(turn(...Array.from({ length: 40 }, () => call("nap"))), "ok");
  await new Agent({ llm, tools: [nap] }).run("go", { signal: new AbortController().signal });
  await sleep(5);
  process.off("warning", warning);
  expect(warning).not.toHaveBeenCalled();
});

describe("approvals", () => {
  const setup = (...after: string[]) => {
    const execute = vi.fn(({ to }: { to: string }) => `sent to ${to}`);
    const send = tool({
      name: "send",
      requiresApproval: true,
      parameters: z.object({ to: z.string() }),
      execute,
    });
    const llm = new ScriptedLLM(
      turn(call("add", { a: 1, b: 2 }), call("send", { to: "Ada" }, "s1")),
      ...after,
    );
    return { execute, llm, agent: new Agent({ llm, tools: [add, send] }) };
  };

  it("pauses, then runs the approved call", async () => {
    const { agent, execute } = setup("done");
    const paused = await agent.run("go");
    expect(paused.finishReason).toBe("approval_required");
    expect(paused.pendingApprovals).toMatchObject([
      { toolCallId: "s1", toolName: "send", toolArgs: { to: "Ada" } },
    ]);
    expect(agent.getPendingApprovals()).toHaveLength(1);
    expect(execute).not.toHaveBeenCalled();
    const response = await agent.run(null, { approvals: { s1: true } });
    expect(execute).toHaveBeenCalledOnce();
    expect(response.content).toBe("done");
    validateToolPairs(agent.history.messages);
  });

  it("gives the reason of a refusal to the model", async () => {
    const { agent, execute } = setup("ok");
    await agent.run("go");
    await agent.run(null, { approvals: { s1: new ToolDenied("Not today.") } });
    expect(execute).not.toHaveBeenCalled();
    expect(toolResults(agent)).toEqual(["3", "Not today."]);
  });

  it("refuses the call when the user sends something else", async () => {
    const { agent, execute } = setup("ok");
    await agent.run("go");
    expect((await agent.run("forget it")).content).toBe("ok");
    expect(execute).not.toHaveBeenCalled();
    validateToolPairs(agent.history.messages);
  });

  it("needs an input when nothing is pending", async () => {
    await expect(new Agent({ llm: new ScriptedLLM() }).run()).rejects.toThrow(/`input` is required/);
  });
});

describe("delegation", () => {
  it("hands a task to a teammate, on a copy", async () => {
    const memberLlm = new ScriptedLLM("Rome");
    const member = new Agent({ name: "Géo Expert", description: "Knows cities.", llm: memberLlm });
    const llm = new ScriptedLLM(turn(call("ask_geo_expert", { task: "Capital of Italy?" })), "It is Rome.");
    const agent = new Agent({ llm, team: [member] });
    const response = await agent.run("go");
    expect(toolResults(agent)).toEqual(["Rome"]);
    expect(memberLlm.requests[0]!.messages.at(-1)!.content).toBe("Capital of Italy?");
    expect(member.history.messages).toEqual([]);
    expect(response.usage.requests).toBe(3);
    expect(response.delegationUsage.requests).toBe(1);
  });

  it("launches sub-agents with the tools the model picks", async () => {
    const worker = new ScriptedLLM(turn(call("add", { a: 2, b: 2 })), "four");
    const llm = new ScriptedLLM(
      turn(call("spawn_agent", { description: "Add", prompt: "2+2?", tools: ["add"] }, "sp")),
      "4",
    );
    const agent = new Agent({ llm, tools: [add], subagents: true, subagentLlm: worker });
    const stream = agent.runStream("go");
    const events = await collect(stream);
    expect(worker.requests[0]!.tools).toEqual(["add"]);
    expect(types(events)).toContain("subagent_started");
    expect(events.find((e) => e.eventType === "subagent_completed")).toMatchObject({ finishReason: "stop" });
    const inner = events.find((e) => e.eventType === "tool_completed" && e.toolName === "add")!;
    expect(inner.metadata.subagent_call_id).toBe("sp");
    expect(toolResults(agent)).toEqual(["four"]);
    expect(stream.response.usage.requests).toBe(4);
  });

  it("asks for the approvals of a sub-agent, and resumes it", async () => {
    const execute = vi.fn(() => "deleted");
    const remove = tool({ name: "remove", requiresApproval: true, parameters: z.object({}), execute });
    const worker = new ScriptedLLM(turn(call("remove", {}, "r1")), "removed");
    const llm = new ScriptedLLM(
      turn(call("spawn_agent", { description: "Clean", prompt: "clean", tools: ["remove"] }, "sp")),
      "all clean",
    );
    const agent = new Agent({ llm, tools: [remove], subagents: true, subagentLlm: worker });
    const paused = await agent.run("go");
    expect(paused.pendingApprovals).toMatchObject([{ toolCallId: "r1", subagentCallId: "sp" }]);
    const response = await agent.run(null, { approvals: { r1: true } });
    expect(execute).toHaveBeenCalledOnce();
    expect(response.content).toBe("all clean");
    expect(toolResults(agent)).toEqual(["removed"]);
    expect(agent.totalUsage.requests).toBe(4);
  });

  it("gives a sub-agent a schema for its report, and a time limit", async () => {
    const schema = { type: "object", properties: { n: { type: "integer" } }, required: ["n"] };
    const worker = new ScriptedLLM('{"n": 3}', () => new Promise<string>(() => {}));
    const spawn = (extra: object) =>
      call("spawn_agent", { description: "x", prompt: "y", tools: [], ...extra });
    const llm = new ScriptedLLM(
      turn(spawn({ output_schema: schema })),
      turn(spawn({})),
      turn(spawn({ tools: ["zz"] })),
      "ok",
    );
    const agent = new Agent({ llm, subagents: true, subagentLlm: worker, subagentTimeoutMs: 30 });
    await agent.run("go");
    const [report, timeout, unknown] = toolResults(agent) as string[];
    expect(report).toBe('{"n":3}');
    expect(timeout).toContain("did not finish within 0.03s");
    expect(unknown).toContain("Unknown or non-delegable tools: zz");
  });
});
