import { UserError } from "./exceptions.js";
import { ChatAnthropic } from "./llms/anthropic.js";
import type { ChatBase, ChatBaseOptions } from "./llms/base.js";
import { ChatGoogle } from "./llms/google.js";
import { ChatMistral } from "./llms/mistral.js";
import { ChatOpenAI } from "./llms/openai.js";
import { ChatAzureOpenAI, ChatDeepSeek, ChatGwenlake, ChatOllama } from "./llms/openai-compatible.js";
import type { BaseTool } from "./tools/tool.js";
import { WikipediaTool } from "./tools/wikipedia.js";

type LlmClass = new (options: ChatBaseOptions & { model: string }) => ChatBase;

const PROVIDERS = new Map<string, LlmClass>([
  ["openai", ChatOpenAI],
  ["anthropic", ChatAnthropic],
  ["azure", ChatAzureOpenAI],
  ["google", ChatGoogle],
  ["gemini", ChatGoogle],
  ["mistral", ChatMistral],
  ["ollama", ChatOllama],
  ["deepseek", ChatDeepSeek],
  ["gwenlake", ChatGwenlake],
]);

const TOOLS = new Map<string, new () => BaseTool>([["wikipedia", WikipediaTool]]);

/** Tools the Python library has under these names, that this one does not have yet. */
const NOT_PORTED = new Set([
  "duckduckgo",
  "duckduckgo-news",
  "tavily",
  "python",
  "shell",
  "website",
  "pdf",
  "yahoo-stock",
  "yahoo-news",
  "yahoo-screen",
]);

export const DEFAULT_MODEL = "openai/gpt-6-luna";

/** An LLM from `provider/model-name`, or from the bare name of an OpenAI model. */
export function makeLlm(
  model: string = DEFAULT_MODEL,
  options: ChatBaseOptions & Record<string, any> = {},
): ChatBase {
  const slash = model.indexOf("/");
  const provider = slash === -1 ? "openai" : model.slice(0, slash).toLowerCase();
  const Llm = PROVIDERS.get(provider);
  if (!Llm) {
    throw new UserError(`Unknown provider '${provider}'. Choose from: ${[...PROVIDERS.keys()].join(", ")}`);
  }
  return new Llm({ ...options, model: model.slice(slash + 1) });
}

/** The tools registered under these names, the way a flow refers to them. */
export function makeTools(names: readonly string[] | null | undefined): BaseTool[] {
  return (names ?? []).map((name) => {
    const key = String(name).toLowerCase();
    const ToolClass = TOOLS.get(key);
    if (ToolClass) return new ToolClass();
    const reason = NOT_PORTED.has(key)
      ? `Tool '${name}' is not available in the TypeScript library yet: add yours with registerTool().`
      : `Unknown tool '${name}'.`;
    throw new UserError(`${reason} Available: ${[...TOOLS.keys()].join(", ")}`);
  });
}

/** Give a tool class a name that flows can use. */
export function registerTool(name: string, ToolClass: new () => BaseTool): void {
  TOOLS.set(name.toLowerCase(), ToolClass);
}

/** The `provider/model-name` of an LLM; null for a class that is not built in. */
export function modelId(llm: ChatBase): string | null {
  for (const [provider, Llm] of PROVIDERS) if (llm.constructor === Llm) return `${provider}/${llm.model}`;
  return null;
}

/** The name a tool is registered under; null when it is not. */
export function toolKey(tool: BaseTool): string | null {
  for (const [name, ToolClass] of TOOLS) if (tool.constructor === ToolClass) return name;
  return null;
}
