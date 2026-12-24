import { describe, expect, it, vi } from "vitest";
import {
  ChatMemoryBuffer,
  ChatSummaryMemoryBuffer,
  ImageContent,
  Message,
  TextContent,
} from "../src/index.js";
import {
  ClampOversized,
  ClearToolResults,
  DeduplicateReads,
  newCompactionContext,
  pin,
  SlidingWindow,
  validateToolPairs,
} from "../src/memory/compaction.js";
import { ScriptedLLM } from "./helpers.js";

/** One token per word: easy to reason about. */
const words = (text: string) => text.split(/\s+/).filter(Boolean).length;
const say = (role: "user" | "assistant", content: string) => new Message({ role, content });
const toolTurn = (id: string, name: string, args: object, result: string) => [
  new Message({
    role: "assistant",
    toolCalls: [{ id, type: "function", function: { name, arguments: JSON.stringify(args) } }],
  }),
  new Message({ role: "tool", toolCallId: id, content: result }),
];
const context = (excess = 1000, budget = 1000) =>
  newCompactionContext({ count: (m) => words(String(m.content ?? "")), tokenizer: words, excess, budget });
const long = (n: number, word = "w") => Array(n).fill(word).join(" ");

describe("strategies", () => {
  it("DeduplicateReads keeps the last read of a file", async () => {
    const messages = [
      say("user", "go"),
      ...toolTurn("1", "read_file", { path: "a.md" }, long(300)),
      ...toolTurn("2", "read_file", { path: "a.md" }, long(300, "new")),
    ];
    const result = await new DeduplicateReads().compact(messages, context());
    expect(words(result[2]!.content as string)).toBeLessThan(60);
    expect(result[4]).toBe(messages[4]);
    expect(messages[2]!.content).toBe(long(300)); // originals are left alone
  });

  it("ClearToolResults keeps the most recent ones", async () => {
    const messages = [
      say("user", "go"),
      ...[1, 2, 3, 4, 5].flatMap((n) => toolTurn(`${n}`, "get", { n }, long(300))),
    ];
    const result = await new ClearToolResults().compact(messages, context(100_000));
    const kept = result.filter((m) => m.role === "tool" && words(m.content as string) === 300);
    expect(kept.length).toBeGreaterThan(0);
    expect(kept.length).toBeLessThan(5);
    expect(result.at(-1)).toBe(messages.at(-1));
    validateToolPairs(result);
  });

  it("SlidingWindow drops whole groups, never the task nor what is pinned", async () => {
    const pinned = pin(say("user", `rule ${long(50)}`));
    const messages = [
      say("user", "first"),
      pinned,
      ...[1, 2, 3].flatMap((n) => toolTurn(`${n}`, "get", { n }, long(300))),
      say("user", "last"),
    ];
    const result = await new SlidingWindow().compact(messages, context(500));
    expect(result).toContain(pinned);
    expect(result.at(-1)!.content).toBe("last");
    expect(result.length).toBeLessThan(messages.length);
    validateToolPairs(result);
  });

  it("gives the same list back when there is nothing to do", async () => {
    const messages = [say("user", "go"), say("assistant", "ok")];
    for (const tier of [new DeduplicateReads(), new ClampOversized(), new ClearToolResults()]) {
      expect(await tier.compact(messages, context(0))).toBe(messages);
    }
  });
});

describe("ChatMemoryBuffer", () => {
  it("leaves a history that fits alone", async () => {
    const memory = new ChatMemoryBuffer({ tokenLimit: 1000, tokenizer: words, systemPrompt: "Be nice." });
    memory.addMessages([say("user", "hi"), say("assistant", "hello")]);
    expect(await memory.compact()).toBeNull();
    expect(memory.get().map((m) => m.role)).toEqual(["system", "user", "assistant"]);
  });

  it("compacts down to its target", async () => {
    const memory = new ChatMemoryBuffer({ tokenLimit: 1000, tokenizer: words });
    memory.addMessage(say("user", "go"));
    for (let n = 0; n < 10; n++) memory.addMessages(toolTurn(`${n}`, "get", { n }, long(250)));
    const record = (await memory.compact())!;
    expect(record.tokensBefore).toBeGreaterThan(1000);
    expect(record.tokensAfter).toBeLessThanOrEqual(memory.target());
    expect(record.removed.length).toBeGreaterThan(0);
    validateToolPairs(memory.messages);
    expect(memory.messages[0]!.content).toBe("go");
  });

  it("goes by the count of the provider when it has one", () => {
    const memory = new ChatMemoryBuffer({ tokenLimit: 10_000, tokenizer: words });
    memory.addMessage(say("user", long(300)));
    const window = memory.get();
    expect(memory.contextUsage().anchored).toBe(false);
    memory.addMessage(say("assistant", "ok"));
    memory.observeUsage(window, 912, 5);
    expect(memory.usedTokens()).toBe(917);
    expect(memory.tokenScale).toBeGreaterThan(2);
    memory.addMessage(say("user", long(100)));
    expect(memory.usedTokens()).toBeGreaterThan(917 + 250);
    expect(memory.contextUsage().anchored).toBe(true);
  });

  it("cuts a message that is too big for the window, text only", () => {
    const memory = new ChatMemoryBuffer({ tokenLimit: 2000 });
    const image = new ImageContent({ data: "aGk=", mediaType: "image/png" });
    memory.addMessage(new Message({ role: "user", content: [new TextContent(long(5000, "word")), image] }));
    const [text, kept] = memory.get()[0]!.content as [TextContent, ImageContent];
    expect(text.content.length).toBeLessThan(6000);
    expect(kept).toEqual(image);
    expect((memory.messages[0]!.content as TextContent[])[0]!.content).toBe(long(5000, "word"));
  });

  it("refuses settings that contradict each other", () => {
    expect(() => new ChatMemoryBuffer({ tokenLimit: 100, maxFraction: 0.5 })).toThrow(/exclusive/);
    expect(() => new ChatMemoryBuffer({ tokenLimit: 100, targetTokens: 200 })).toThrow(/below the limit/);
  });

  it("counts special tokens as text", () => {
    const memory = new ChatMemoryBuffer();
    memory.addMessage(say("user", "a <|endoftext|> b"));
    expect(memory.usedTokens()).toBeGreaterThan(5);
  });
});

describe("ChatSummaryMemoryBuffer", () => {
  const fill = (memory: ChatMemoryBuffer) => {
    for (let n = 0; n < 10; n++)
      memory.addMessages([say("user", `${n} ${long(60)}`), say("assistant", long(60))]);
  };

  it("summarizes the oldest messages, and sends the summary", async () => {
    const llm = new ScriptedLLM("They counted.");
    const memory = new ChatSummaryMemoryBuffer({ tokenLimit: 1000, tokenizer: words, llm });
    fill(memory);
    await memory.compact();
    expect(memory.summary).toBe("They counted.");
    expect(memory.get()[0]!.content).toContain("They counted.");
    expect(memory.drainUsage()).toMatchObject({ requests: 1, inputTokens: 10 });
    expect(memory.drainUsage().requests).toBe(0);
    const copy = memory.fresh() as ChatSummaryMemoryBuffer;
    expect([copy.messages.length, copy.summary, copy.limit()]).toEqual([0, "", 1000]);
  });

  it("drops messages when the summarizer fails", async () => {
    const invoke = vi.fn(async () => {
      throw new Error("503");
    });
    const memory = new ChatSummaryMemoryBuffer({ tokenLimit: 1000, tokenizer: words, llm: { invoke } });
    fill(memory);
    const record = (await memory.compact())!;
    expect(record.strategies).toEqual(["sliding_window"]);
    expect(record.tokensAfter).toBeLessThanOrEqual(memory.target());
  });
});
