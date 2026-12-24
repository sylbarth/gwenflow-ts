import { afterEach, describe, expect, it } from "vitest";
import { z } from "zod";
import {
  Agent,
  BackgroundResponseTimeoutError,
  ChatAnthropic,
  ChatAzureOpenAI,
  type ChatBase,
  ChatGoogle,
  ChatMistral,
  ChatOllama,
  ChatOpenAI,
  ImageContent,
  ModelError,
  ResponseOpenAI,
  TextContent,
  tool,
} from "../src/index.js";
import { collect, fakeApi } from "./helpers.js";

// The real SDKs, against a local server that speaks each provider's format.
type Api = Awaited<ReturnType<typeof fakeApi>>;
let api: Api;
const serve = async (...replies: Parameters<typeof fakeApi>) => {
  api = await fakeApi(...replies);
  return api;
};
afterEach(() => api?.close());

const weather = tool({
  name: "weather",
  description: "Weather of a city.",
  parameters: z.object({ city: z.string() }),
  execute: ({ city }) => ({ city, sky: "blue" }),
});
const PNG = new ImageContent({ data: "aGk=", mediaType: "image/png" });

/** Two turns of an agent, a tool call then the answer, streamed or not. */
async function toolTurn(llm: ChatBase, streaming: boolean) {
  const agent = new Agent({ llm, tools: [weather], instructions: "Be brief." });
  const response = streaming ? await agent.runStream("Paris?").finalResponse() : await agent.run("Paris?");
  return { agent, response, first: api.requests[0]!, second: api.requests[1]! };
}

describe("ChatOpenAI", () => {
  const completion = (message: object, finish_reason = "stop") => ({
    json: {
      id: "x",
      object: "chat.completion",
      choices: [{ index: 0, message: { role: "assistant", content: null, ...message }, finish_reason }],
      usage: { prompt_tokens: 20, completion_tokens: 3, prompt_tokens_details: { cached_tokens: 8 } },
    },
  });
  const chunks = (...deltas: object[]) => ({
    events: [
      ...deltas.map((delta) => ({ data: { choices: [{ index: 0, delta, finish_reason: null }] } })),
      { data: { choices: [], usage: { prompt_tokens: 20, completion_tokens: 3 } } },
      { data: "[DONE]" },
    ],
  });
  const llm = (options = {}) =>
    new ChatOpenAI({ model: "gpt-4o", apiKey: "k", baseUrl: api.url, maxRetries: 0, ...options });
  const toolCall = {
    index: 0,
    id: "c1",
    type: "function",
    function: { name: "weather", arguments: '{"city":"Paris"}' },
  };

  it("runs a tool", async () => {
    await serve(completion({ tool_calls: [toolCall] }, "tool_calls"), completion({ content: "Blue." }));
    const { response, first, second } = await toolTurn(llm(), false);
    expect(response.content).toBe("Blue.");
    expect(response.usage).toMatchObject({
      inputTokens: 40,
      outputTokens: 6,
      cacheReadTokens: 16,
      requests: 2,
    });
    expect(first.url).toBe("/chat/completions");
    expect(first.headers.authorization).toBe("Bearer k");
    expect(first.body.tools[0].function).toMatchObject({
      name: "weather",
      description: "Weather of a city.",
    });
    expect(second.body.messages.slice(1)).toEqual([
      { role: "user", content: "Paris?" },
      { role: "assistant", tool_calls: [{ id: "c1", type: "function", function: toolCall.function }] },
      { role: "tool", tool_call_id: "c1", content: '{"city":"Paris","sky":"blue"}' },
    ]);
  });

  it("puts the fragments of a streamed call together", async () => {
    await serve(
      chunks(
        { content: "Let me " },
        { content: "look." },
        { tool_calls: [{ index: 0, id: "c1", function: { name: "weather", arguments: "" } }] },
        { tool_calls: [{ index: 0, function: { arguments: '{"city":' } }] },
        { tool_calls: [{ index: 0, function: { arguments: '"Paris"}' } }] },
      ),
      chunks({ content: "Blue." }),
    );
    const { response, second } = await toolTurn(llm(), true);
    expect(response.content).toBe("Blue.");
    expect(response.usage).toMatchObject({ inputTokens: 40, requests: 2 });
    expect(second.body.messages[2]).toMatchObject({
      content: "Let me look.",
      tool_calls: [{ function: { arguments: '{"city":"Paris"}' } }],
    });
  });

  it("asks for a strict schema and parses the answer", async () => {
    await serve(completion({ content: '{"name":"Paris","nickname":null}' }));
    const City = z.object({ name: z.string(), nickname: z.string().optional() }).meta({ title: "City" });
    const response = await new Agent({ llm: llm(), responseModel: City }).run("go");
    expect(response.parsed).toEqual({ name: "Paris" });
    expect(api.requests[0]!.body.response_format).toMatchObject({
      type: "json_schema",
      json_schema: {
        name: "City",
        strict: true,
        schema: { required: ["name", "nickname"], additionalProperties: false },
      },
    });
  });

  it("reports a cut answer, and API errors with their provider", async () => {
    await serve(completion({ content: "half" }, "length"), {
      status: 401,
      json: { error: { message: "bad key" } },
    });
    expect((await llm().invoke("go")).finishReason).toBe("length");
    const failure = llm().invoke("go");
    await expect(failure).rejects.toThrow(ModelError);
    await expect(failure).rejects.toThrow(/openai API: 401 bad key/);
  });

  it("sends images", async () => {
    await serve(completion({ content: "a cat" }));
    await llm().invoke([{ role: "user", content: [new TextContent("What is it?"), PNG] }]);
    expect(api.requests[0]!.body.messages[0].content).toEqual([
      { type: "text", text: "What is it?" },
      { type: "image_url", image_url: { url: "data:image/png;base64,aGk=" } },
    ]);
  });

  it("drops the request when the stream is aborted", async () => {
    await serve({ events: [{ data: { choices: [{ index: 0, delta: { content: "one" } }] } }], hang: true });
    const stream = new Agent({ llm: llm() }).runStream("go");
    for await (const event of stream) if (event.eventType === "content") break;
    expect(stream.response.finishReason).toBe("interrupted");
  });

  it("reads the reasoning and the calls that local models write as text", async () => {
    await serve(
      completion({
        content: '<think>hm</think><tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>',
      }),
      chunks({ content: "<thi" }, { content: "nk>ok</thi" }, { content: "nk>Blue." }),
    );
    const local = new ChatOllama({ model: "qwen3", baseUrl: api.url });
    local.tools = [weather];
    const response = await local.invoke("go");
    expect(response.thinking).toBe("hm");
    expect(response.toolCalls).toMatchObject([{ name: "weather", arguments: '{"city":"Paris"}' }]);
    const streamed = await collect(local.stream("go"));
    expect(streamed.map((c) => c.thinking ?? "").join("")).toBe("ok");
    expect(streamed.map((c) => c.text ?? "").join("")).toBe("Blue.");
  });

  it("asks the server for the context window", async () => {
    await serve({ json: { object: "list", data: [{ id: "local", max_model_len: 32_768 }] } });
    const local = new ChatOllama({ model: "local", baseUrl: api.url, contextWindow: "auto" });
    expect(await local.contextWindowInfo()).toEqual({ tokens: 32_768, resolved: true, source: "server" });
  });

  it("calls an Azure deployment", async () => {
    await serve(completion({ content: "ok" }));
    const azure = new ChatAzureOpenAI({
      model: "m",
      apiKey: "k",
      azureEndpoint: api.url,
      azureDeployment: "d",
      apiVersion: "v1",
    });
    await azure.invoke("go");
    expect(api.requests[0]!.url).toBe("/openai/deployments/d/chat/completions?api-version=v1");
    expect(api.requests[0]!.headers["api-key"]).toBe("k");
  });
});

describe("ResponseOpenAI", () => {
  const usage = { input_tokens: 20, output_tokens: 3, input_tokens_details: { cached_tokens: 5 } };
  const text = (value: string) => ({ type: "message", content: [{ type: "output_text", text: value }] });
  const reply = (output: object[], more = {}) => ({
    json: { id: "r1", status: "completed", output, usage, ...more },
  });
  const callItem = {
    type: "function_call",
    id: "f1",
    call_id: "c1",
    name: "weather",
    arguments: '{"city":"Paris"}',
  };
  const llm = (options = {}) =>
    new ResponseOpenAI({ model: "gpt-4o", apiKey: "k", baseUrl: api.url, maxRetries: 0, ...options });

  it("runs a tool", async () => {
    await serve(reply([callItem]), reply([text("Blue.")]));
    const { response, first, second } = await toolTurn(llm(), false);
    expect(response.content).toBe("Blue.");
    expect(first.body).toMatchObject({ tools: [{ type: "function", name: "weather" }] });
    expect(first.body.instructions).toContain("Be brief.");
    expect(second.body.input.slice(1)).toEqual([
      { type: "function_call", call_id: "c1", name: "weather", arguments: '{"city":"Paris"}' },
      { type: "function_call_output", call_id: "c1", output: '{"city":"Paris","sky":"blue"}' },
    ]);
  });

  it("streams", async () => {
    const done = { data: { type: "response.completed", response: { id: "r", status: "completed", usage } } };
    await serve(
      {
        events: [
          {
            data: {
              type: "response.output_item.added",
              output_index: 0,
              item: { ...callItem, arguments: "" },
            },
          },
          {
            data: {
              type: "response.function_call_arguments.delta",
              output_index: 0,
              delta: '{"city":"Paris"}',
            },
          },
          done,
        ],
      },
      { events: [{ data: { type: "response.output_text.delta", delta: "Blue." } }, done] },
    );
    const { response } = await toolTurn(llm(), true);
    expect(response.content).toBe("Blue.");
    expect(response.usage).toMatchObject({ inputTokens: 40, cacheReadTokens: 10, toolCalls: 1 });
  });

  it("polls a background response, and cancels one that lasts", async () => {
    const queued = { json: { id: "r1", status: "queued", output: [] } };
    await serve(queued, queued, reply([text("late")]), queued, { json: { id: "r1", status: "cancelled" } });
    expect((await llm({ background: true, pollIntervalMs: 1 }).invoke("go")).text).toBe("late");
    expect(api.requests[0]!.body.background).toBe(true);
    await expect(llm({ background: true, maxWaitMs: 0 }).invoke("go")).rejects.toThrow(
      BackgroundResponseTimeoutError,
    );
    expect(api.requests.at(-1)!.url).toBe("/responses/r1/cancel");
  });

  it("sends images, and the schema of the answer", async () => {
    await serve(reply([text('{"a":1}')]));
    const model = llm({ responseFormat: z.object({ a: z.number() }) });
    const response = await model.invoke([{ role: "user", content: [new TextContent("What?"), PNG] }]);
    expect(response.parsed).toEqual({ a: 1 });
    const { body } = api.requests[0]!;
    expect(body.input[0].content[1]).toEqual({
      type: "input_image",
      image_url: "data:image/png;base64,aGk=",
      detail: "auto",
    });
    expect(body.text.format).toMatchObject({ type: "json_schema", strict: true });
  });
});

describe("ChatAnthropic", () => {
  const usage = { input_tokens: 10, output_tokens: 3, cache_read_input_tokens: 5 };
  const reply = (content: object[], stop_reason = "end_turn") => ({
    json: { id: "m", type: "message", role: "assistant", content, stop_reason, usage },
  });
  const llm = (options = {}) =>
    new ChatAnthropic({
      model: "claude-sonnet-4-6",
      apiKey: "k",
      baseUrl: api.url,
      maxRetries: 0,
      ...options,
    });
  const uses = ["t1", "t2"].map((id) => ({
    type: "tool_use",
    id,
    name: "weather",
    input: { city: "Paris" },
  }));

  it("runs tools, and sends the thinking back with its signature", async () => {
    const thinking = { type: "thinking", thinking: "hm", signature: "sig" };
    await serve(reply([thinking, ...uses], "tool_use"), reply([{ type: "text", text: "Blue." }]));
    const { response, first, second } = await toolTurn(llm(), false);
    expect(response).toMatchObject({ content: "Blue.", reasoningContent: "hm" });
    expect(response.usage).toMatchObject({ inputTokens: 30, cacheReadTokens: 10 });
    expect(first.url).toBe("/v1/messages");
    expect(first.body).toMatchObject({ max_tokens: 16_000, tool_choice: { type: "auto" } });
    expect(first.body.tools[0].input_schema.required).toEqual(["city"]);
    const [, assistant, results] = second.body.messages;
    expect(assistant.content).toEqual([thinking, ...uses]);
    expect(results.role).toBe("user");
    expect(results.content.map((r: any) => r.tool_use_id)).toEqual(["t1", "t2"]);
  });

  it("streams", async () => {
    const event = (type: string, data: object = {}) => ({ event: type, data: { type, ...data } });
    const start = event("message_start", { message: { usage: { input_tokens: 10, output_tokens: 1 } } });
    const end = (stop_reason: string) => [
      event("message_delta", { delta: { stop_reason }, usage: { output_tokens: 7 } }),
      event("message_stop"),
    ];
    const delta = (index: number, value: object) => event("content_block_delta", { index, delta: value });
    await serve(
      {
        events: [
          start,
          event("content_block_start", { index: 0, content_block: { type: "thinking", thinking: "" } }),
          delta(0, { type: "thinking_delta", thinking: "h" }),
          delta(0, { type: "thinking_delta", thinking: "m" }),
          delta(0, { type: "signature_delta", signature: "sig" }),
          event("content_block_stop", { index: 0 }),
          event("content_block_start", { index: 1, content_block: { ...uses[0], input: {} } }),
          delta(1, { type: "input_json_delta", partial_json: '{"city":' }),
          delta(1, { type: "input_json_delta", partial_json: '"Paris"}' }),
          event("content_block_stop", { index: 1 }),
          ...end("tool_use"),
        ],
      },
      { events: [start, delta(0, { type: "text_delta", text: "Blue" }), ...end("max_tokens")] },
    );
    const { response, first, second } = await toolTurn(llm(), true);
    expect(first.body).toMatchObject({ stream: true, max_tokens: 128_000 });
    expect(second.body.messages[1].content).toEqual([
      { type: "thinking", thinking: "hm", signature: "sig" },
      uses[0],
    ]);
    expect(response).toMatchObject({ content: "Blue", finishReason: "length" });
    expect(response.usage).toMatchObject({ inputTokens: 20, outputTokens: 14 });
  });

  it("caches the system prompt, and forces a tool", async () => {
    await serve(reply([{ type: "text", text: "ok" }]));
    const model = llm({
      cacheSystemPrompt: true,
      tools: [weather],
      toolChoice: { type: "function", function: { name: "weather" } },
    });
    await model.invoke([
      { role: "system", content: "S" },
      { role: "user", content: [new TextContent("What?"), PNG] },
    ]);
    const { body } = api.requests[0]!;
    expect(body.system).toEqual([{ type: "text", text: "S", cache_control: { type: "ephemeral" } }]);
    expect(body.tool_choice).toEqual({ type: "tool", name: "weather" });
    expect(body.messages[0].content[1].source).toEqual({
      type: "base64",
      media_type: "image/png",
      data: "aGk=",
    });
  });
});

describe("ChatGoogle", () => {
  const usageMetadata = { promptTokenCount: 20, candidatesTokenCount: 3 };
  const reply = (parts: object[], finishReason = "STOP") => ({
    candidates: [{ content: { role: "model", parts }, finishReason }],
    usageMetadata,
  });
  const functionCall = {
    functionCall: { name: "weather", args: { city: "Paris" } },
    thoughtSignature: "c2ln",
  };
  const llm = async (options = {}) => {
    const { GoogleGenAI } = await import("@google/genai");
    const client = new GoogleGenAI({ apiKey: "k", httpOptions: { baseUrl: api.url } });
    return new ChatGoogle({ model: "gemini-2.5-flash", client, ...options });
  };

  const checkSecond = (body: any) => {
    expect(body.contents[1]).toEqual({ role: "model", parts: [functionCall] });
    expect(body.contents[2].parts).toEqual([
      { functionResponse: { name: "weather", response: { city: "Paris", sky: "blue" } } },
    ]);
  };

  it("runs a tool, and sends the thought signature back", async () => {
    await serve({ json: reply([functionCall]) }, { json: reply([{ text: "Blue." }]) });
    const { response, first, second } = await toolTurn(await llm(), false);
    expect(response.content).toBe("Blue.");
    expect(first.url).toContain("gemini-2.5-flash:generateContent");
    expect(first.body.tools[0].functionDeclarations[0]).toMatchObject({ name: "weather" });
    expect(first.body.systemInstruction.parts[0].text).toContain("Be brief.");
    checkSecond(second.body);
  });

  it("streams, and counts the usage once", async () => {
    await serve(
      { events: [{ data: reply([{ text: "Hm. " }]) }, { data: reply([functionCall]) }] },
      { events: [{ data: reply([{ text: "Bl" }]) }, { data: reply([{ text: "ue." }]) }] },
    );
    const { response, second } = await toolTurn(await llm(), true);
    expect(response.content).toBe("Blue.");
    expect(response.usage).toMatchObject({ inputTokens: 40, outputTokens: 6, requests: 2 });
    expect(second.body.contents[1].parts).toEqual([{ text: "Hm. " }, functionCall]);
  });

  it("asks for a schema", async () => {
    await serve({ json: reply([{ text: '{"a":1}' }], "MAX_TOKENS") });
    const model = await llm({ responseFormat: z.object({ a: z.number() }) });
    const response = await model.invoke("go");
    expect(response).toMatchObject({ parsed: { a: 1 }, finishReason: "length" });
    expect(api.requests[0]!.body.generationConfig).toMatchObject({
      responseMimeType: "application/json",
      responseJsonSchema: { properties: { a: { type: "number" } } },
    });
  });
});

describe("ChatMistral", () => {
  const usage = { prompt_tokens: 20, completion_tokens: 3, total_tokens: 23 };
  const base = { id: "x", object: "chat.completion", model: "m", created: 1 };
  const reply = (message: object, finish_reason = "stop") => ({
    json: {
      ...base,
      usage,
      choices: [{ index: 0, message: { role: "assistant", ...message }, finish_reason }],
    },
  });
  const calls = [
    { id: "c1", type: "function", index: 0, function: { name: "weather", arguments: '{"city":"Paris"}' } },
  ];
  const llm = (options = {}) => new ChatMistral({ apiKey: "k", serverUrl: api.url, ...options });

  it("runs a tool", async () => {
    await serve(reply({ content: "", tool_calls: calls }, "tool_calls"), reply({ content: "Blue." }));
    const { response, second } = await toolTurn(llm(), false);
    expect(response.content).toBe("Blue.");
    expect(response.usage).toMatchObject({ inputTokens: 40, outputTokens: 6 });
    expect(second.body.messages[2].tool_calls[0]).toMatchObject({ id: "c1", function: calls[0]!.function });
    expect(second.body.messages[3]).toMatchObject({ role: "tool", tool_call_id: "c1" });
  });

  it("streams, reasoning included", async () => {
    const chunk = (delta: object, finish_reason: string | null = null) => ({
      data: { ...base, choices: [{ index: 0, delta, finish_reason }], ...(finish_reason && { usage }) },
    });
    const thinking = { type: "thinking", thinking: [{ type: "text", text: "hm" }] };
    await serve(
      {
        events: [
          chunk({ content: [thinking] }),
          chunk({ tool_calls: calls }, "tool_calls"),
          { data: "[DONE]" },
        ],
      },
      { events: [chunk({ content: "Bl" }), chunk({ content: "ue." }, "stop"), { data: "[DONE]" }] },
    );
    const { response, second } = await toolTurn(llm(), true);
    expect(response).toMatchObject({ content: "Blue.", reasoningContent: "hm" });
    expect(second.body.messages[2].content[0]).toMatchObject(thinking);
  });

  it("asks for a schema", async () => {
    await serve(reply({ content: '{"a":1}' }));
    const response = await llm({ responseFormat: z.object({ a: z.number() }) }).invoke("go");
    expect(response.parsed).toEqual({ a: 1 });
    expect(api.requests[0]!.body.response_format.json_schema.schema.properties.a.type).toBe("number");
  });
});
