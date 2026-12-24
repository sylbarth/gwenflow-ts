# Gwenflow for TypeScript

A framework for orchestrating applications powered by autonomous AI agents and LLMs. This is the TypeScript
version of [gwenflow](https://github.com/gwenlake/gwenflow): the same concepts and class names, with an API that is
async throughout, camelCase, and typed with [Zod](https://zod.dev).

## Installation

```bash
npm install gwenflow zod
```

Needs Node.js 22 or later; the package is ESM only. OpenAI, Azure, DeepSeek, Ollama and Gwenlake work as is.
Install the SDK of the others when you use them:

| For             | Install                        |
| --------------- | ------------------------------ |
| `ChatAnthropic` | `@anthropic-ai/sdk`            |
| `ChatGoogle`    | `@google/genai`                |
| `ChatMistral`   | `@mistralai/mistralai`         |
| MCP servers     | `@modelcontextprotocol/client` |

## Quick start

```ts
import { ChatOpenAI } from "gwenflow";

const llm = new ChatOpenAI({ model: "gpt-6-luna" });
const response = await llm.invoke("Describe Argentina in one sentence.");
console.log(response.text);
```

Every LLM has `invoke()` and `stream()`. `response.thinking` holds the reasoning of the models that show it.
`ResponseOpenAI` speaks OpenAI's Responses API, which some models need to both reason and call tools.

## Agents

```ts
import { Agent, ChatAnthropic, tool } from "gwenflow";
import { z } from "zod";

const getWeather = tool({
  name: "get_weather",
  description: "Current weather of a city.",
  parameters: z.object({ city: z.string() }),
  execute: async ({ city }) => ({ city, sky: "clear", celsius: 21 }),
});

const agent = new Agent({
  instructions: "Answer in one sentence.",
  llm: new ChatAnthropic({ model: "claude-sonnet-4-6" }),
  tools: [getWeather],
});

const response = await agent.run("What should I wear in Paris?");
console.log(response.content, response.finishReason, response.usage.totalTokens);
```

The agent keeps its history from one `run()` to the next. It does one run at a time: `agent.clone()` gives
another with an empty history.

### Streaming

```ts
const stream = agent.runStream("And in Rome?");
for await (const event of stream) {
  if (event.eventType === "content") process.stdout.write(event.content);
}
console.log(stream.response.usage);
```

Leaving the loop, `stream.abort()` and an aborted `signal` (`agent.run(task, { signal })`) all interrupt the run,
tools included. The history stays valid, so the conversation can go on.

### Structured output

```ts
const agent = new Agent({ responseModel: z.object({ name: z.string(), population: z.number() }) });
const { parsed } = await agent.run("The capital of France?"); // { name: string; population: number } | null
```

An answer that does not fit the schema goes back to the model, up to three times.

### Approvals

A tool with `requiresApproval: true` pauses the run, which returns with the finish reason `approval_required`:

```ts
let response = await agent.run("Send the report to Ada.");
const approvals = Object.fromEntries(response.pendingApprovals.map((request) => [request.toolCallId, true]));
response = await agent.run(null, { approvals }); // or `false`, or `new ToolDenied("why")`
```

### Several agents

- `team: [other]` gives the model an `ask_<name>` tool for each teammate.
- `subagents: true` lets the model launch sub-agents, with the tools it picks for them.
- `reasoningModel` is a model that plans the task first.

### History

By default the history is summarized when it reaches 85% of the model's context window. Pass a `history` to decide:

```ts
new Agent({ history: new ChatMemoryBuffer({ tokenLimit: 20_000 }) });
```

## MCP

```ts
import { Agent, MCPServerStdio, MCPServerStreamableHttp } from "gwenflow";

const agent = new Agent({
  mcpServers: [
    new MCPServerStreamableHttp({
      url: "https://mcp.example.com/mcp",
      headers: { authorization: `Bearer ${token}` },
    }),
    new MCPServerStdio({ command: "npx", args: ["-y", "some-mcp-server"], toolPrefix: "local" }),
  ],
});
```

`headers` can be a function, called for every request. `authProvider` runs an OAuth flow. `elicitation` answers the
questions a server asks the user during a call.

## Flows

A flow is a graph of nodes. Each runs as soon as its parents are done, with their results.

```yaml
name: release-notes
nodes:
  - name: Commits
    type: gwenflow.httpRequest
    parameters: { url: https://api.github.com/repos/gwenlake/gwenflow/commits }
  - name: Notes
    type: gwenflow.Agent
    parameters: { model: openai/gpt-6-luna, task: "Write release notes from: {Commits}" }
connections:
  Commits: [[{ node: Notes }]]
```

```ts
import { Flow, registerNodeType } from "gwenflow";

const flow = await Flow.fromFile("flow.yaml");
const results = await flow.run(); // { Commits: ..., Notes: ... }
```

Node types: `gwenflow.Agent`, `gwenflow.Python`, `gwenflow.httpRequest`, `gwenflow.jsonReader`,
`gwenflow.jsonWriter`, `gwenflow.csvWriter`. Add yours with `registerNodeType(type, handler)`, and the tools flows
can name with `registerTool(name, ToolClass)`. `AutoFlow` has a model plan the flow.

## Coming from Python

| Python                                      | TypeScript                                       |
| ------------------------------------------- | ------------------------------------------------ |
| `agent.run()`, `await agent.arun()`         | `await agent.run()`                              |
| `agent.run_stream()`, `agent.arun_stream()` | `agent.runStream()`                              |
| `response_model=MyPydanticModel`            | `responseModel: z.object({...})`                 |
| `@agent.tool`                               | `tool({ name, parameters, execute })` in `tools` |
| `timeout=30` (seconds)                      | `timeoutMs: 30_000`                              |

Messages, events and flows are serialized in the same format (snake_case) in both. In flow files, timeouts stay in
seconds.

Some behaviors differ on purpose:

- A `toolChoice` that forces a tool applies until the first tool call of each run, not of the agent's life.
- The plan of a `reasoningModel` goes in the system prompt, not in a last assistant message.
- An interrupted run gives each pending tool call a result, so the history can always be sent again.

Not available yet: long-term memory, readers, stores and vector stores (an agent takes any `retriever` with a
`search()` method), harness files, skills, telemetry, durable execution with Temporal, and the tools other than
Wikipedia.

## Development

```bash
npm install
npm test
npm run lint
npm run typecheck
npm run build
```

`src/llms/models.ts` is generated from the Python library by `scripts/import_models.py`.
