import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import {
  BaseTool,
  ChatAnthropic,
  ChatOpenAI,
  Message,
  makeLlm,
  makeTools,
  modelId,
  registerTool,
  tool,
  toolKey,
  WikipediaTool,
} from "../src/index.js";
import { parseJson } from "../src/utils/json.js";
import { parseWithSchema, toStrictSchema } from "../src/utils/schema.js";
import { countTextTokens, keepTokensFromText } from "../src/utils/tokens.js";

afterEach(() => vi.unstubAllGlobals());

it("reads and writes the messages of the Python library", () => {
  // Written by gwenflow 1.7.2 (Python).
  const saved = JSON.parse(readFileSync(new URL("./fixtures/python-messages.json", import.meta.url), "utf8"));
  expect(JSON.parse(JSON.stringify(saved.map(Message.fromDict)))).toEqual(saved);
});

describe("tools", () => {
  it("validates, retries and casts", async () => {
    let calls = 0;
    const flaky = tool({
      name: "flaky",
      maxRetries: 2,
      parameters: z.object({ n: z.number().default(3) }),
      execute: ({ n }) => {
        if (++calls === 1) throw new Error("again");
        return { n };
      },
    });
    expect(flaky.parameters).toMatchObject({ type: "object", properties: { n: { default: 3 } } });
    expect((await flaky.run({})).content).toBe('{"n":3}');
    expect(calls).toBe(2);
    await expect(flaky.run({ n: "x" })).rejects.toThrow(/Invalid arguments/);
  });

  it("runs a call that needed an approval only once", async () => {
    const execute = vi.fn(() => Promise.reject(new Error("no")));
    const pay = tool({ name: "pay", requiresApproval: true, parameters: z.object({}), execute });
    await expect(pay.run({})).rejects.toThrow("no");
    expect(execute).toHaveBeenCalledOnce();
  });

  it("searches Wikipedia", async () => {
    const page = (index: number, extract: string) => ({ index, title: `T${index}`, extract });
    const fetch = vi.fn(async (_url: URL) =>
      Response.json({ query: { pages: [page(2, "b"), page(1, "a"), page(3, "c".repeat(5000))] } }),
    );
    vi.stubGlobal("fetch", fetch);
    const wikipedia = new WikipediaTool({ lang: "fr" });
    expect(JSON.parse((await wikipedia.run({ query: "Rome" })).content!)).toEqual([
      { title: "T1", summary: "a" },
      { title: "T2", summary: "b" },
    ]);
    expect(fetch.mock.calls[0]![0].host).toBe("fr.wikipedia.org");
    fetch.mockResolvedValue(Response.json({}));
    wikipedia.maxRetries = 1;
    await expect(wikipedia.run({ query: "zz" })).rejects.toThrow(/No Wikipedia results/);
  });
});

describe("registry", () => {
  it("makes models from their name, and back", () => {
    const llm = makeLlm("anthropic/claude-sonnet-4-6", { apiKey: "k" });
    expect(llm).toBeInstanceOf(ChatAnthropic);
    expect(modelId(llm)).toBe("anthropic/claude-sonnet-4-6");
    expect(makeLlm("gpt-4o")).toBeInstanceOf(ChatOpenAI);
    expect(makeLlm("gwenlake/org/model").model).toBe("org/model");
    expect(() => makeLlm("nope/x")).toThrow(/Unknown provider 'nope'/);
  });

  it("makes tools from their name, and back", () => {
    class Clock extends BaseTool {
      protected execute() {
        return "noon";
      }
    }
    registerTool("clock", Clock);
    const tools = makeTools(["Wikipedia", "clock"]);
    expect(tools.map(toolKey)).toEqual(["wikipedia", "clock"]);
    expect(() => makeTools(["tavily"])).toThrow(/not available in the TypeScript library yet/);
    expect(() => makeTools(["zz"])).toThrow(/Unknown tool 'zz'/);
  });
});

describe("utils", () => {
  it("finds JSON in an answer", () => {
    expect(parseJson('Here: ```json\n[{"a":1},{"a":2}]\n```')).toEqual([{ a: 1 }, { a: 2 }]);
    expect(parseJson('Sure! {"a":[1]} Done.')).toEqual({ a: [1] });
    expect(() => parseJson("none")).toThrow();
  });

  it("makes strict schemas whose optional properties accept null", async () => {
    const schema = z.object({ a: z.string(), b: z.object({ c: z.number().optional() }).optional() });
    const strict = toStrictSchema(z.toJSONSchema(schema));
    expect(strict.required).toEqual(["a", "b"]);
    expect(strict.additionalProperties).toBe(false);
    expect(await parseWithSchema(schema, { a: "x", b: { c: null } })).toEqual({
      ok: true,
      value: { a: "x", b: {} },
    });
  });

  it("cuts a text to a number of tokens", () => {
    const text = "Une phrase accentuée, répétée. 😀 ".repeat(100);
    const cut = keepTokensFromText(text, 50, countTextTokens);
    expect(text.startsWith(cut)).toBe(true);
    expect(countTextTokens(cut)).toBeLessThanOrEqual(50);
    expect(cut.isWellFormed()).toBe(true);
  });
});
