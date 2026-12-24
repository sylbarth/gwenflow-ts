import OpenAI, { type AzureClientOptions, AzureOpenAI } from "openai";
import { omitUndefined, requireKey } from "./base.js";
import { ChatOpenAI, type ChatOpenAIOptions } from "./openai.js";

export interface ChatAzureOpenAIOptions extends ChatOpenAIOptions {
  apiVersion?: string;
  azureEndpoint?: string;
  azureDeployment?: string;
}

export class ChatAzureOpenAI extends ChatOpenAI {
  declare readonly options: ChatAzureOpenAIOptions;

  constructor(options: ChatAzureOpenAIOptions = {}) {
    super(options);
  }

  protected override createClient(): OpenAI {
    const { apiKey, apiVersion, azureEndpoint, azureDeployment } = this.options;
    return new AzureOpenAI({
      ...(this.commonClientOptions() as AzureClientOptions),
      ...omitUndefined({
        apiVersion: apiVersion ?? process.env.AZURE_OPENAI_API_VERSION,
        endpoint: azureEndpoint ?? process.env.AZURE_OPENAI_ENDPOINT,
        deployment: azureDeployment ?? process.env.AZURE_OPENAI_DEPLOYMENT,
      }),
      apiKey: requireKey(apiKey, "AZURE_OPENAI_API_KEY"),
    });
  }

  protected override callsOpenAIApi(): boolean {
    return false;
  }
}

export class ChatDeepSeek extends ChatOpenAI {
  constructor(options: ChatOpenAIOptions = {}) {
    super({ baseUrl: "https://api.deepseek.com", ...options, model: options.model ?? "deepseek-chat" });
  }

  protected override createClient(): OpenAI {
    return new OpenAI({
      ...this.commonClientOptions(),
      apiKey: requireKey(this.options.apiKey, "DEEPSEEK_API_KEY"),
      baseURL: this.options.baseUrl,
    });
  }
}

/** A local model served by Ollama, or by any OpenAI-compatible server without a key. */
export class ChatOllama extends ChatOpenAI {
  constructor(options: ChatOpenAIOptions & { model: string }) {
    super({ baseUrl: "http://localhost:11434/v1", extractThinkTags: true, ...options });
  }

  protected override createClient(): OpenAI {
    return new OpenAI({
      ...this.commonClientOptions(),
      apiKey: this.options.apiKey ?? "ollama", // the SDK wants one, Ollama ignores it
      baseURL: this.options.baseUrl,
    });
  }
}

export class ChatGwenlake extends ChatOpenAI {
  constructor(options: ChatOpenAIOptions & { model: string }) {
    super({ baseUrl: "https://api.gwenlake.com/v1", ...options });
  }

  protected override createClient(): OpenAI {
    return new OpenAI({
      ...this.commonClientOptions(),
      apiKey: requireKey(this.options.apiKey, "GWENLAKE_API_KEY"),
      organization: this.options.organization ?? process.env.GWENLAKE_ORGANIZATION,
      baseURL: this.options.baseUrl,
    });
  }
}
