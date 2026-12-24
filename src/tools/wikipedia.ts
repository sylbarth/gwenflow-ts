import { z } from "zod";
import { BaseTool, type ToolContext } from "./tool.js";

const MAX_QUERY_LENGTH = 300;

export interface WikipediaToolOptions {
  lang?: string;
  topKResults?: number;
  maxContentChars?: number;
}

/** Search Wikipedia, and get the introductions of the pages found. */
export class WikipediaTool extends BaseTool {
  readonly options: WikipediaToolOptions;

  constructor(options: WikipediaToolOptions = {}) {
    super({
      name: "WikipediaTool",
      description:
        "A wrapper around Wikipedia. Useful for when you need to answer general questions about " +
        "people, places, companies, facts, historical events, or other subjects. Input should be a search query.",
      parameters: z.object({ query: z.string().describe("query to look up on wikipedia") }),
    });
    this.options = options;
  }

  protected async execute({ query }: { query: string }, { signal }: ToolContext) {
    const { lang = "en", topKResults = 5, maxContentChars = 4000 } = this.options;
    const url = new URL(`https://${lang}.wikipedia.org/w/api.php`);
    url.search = new URLSearchParams({
      action: "query",
      format: "json",
      formatversion: "2",
      generator: "search",
      gsrsearch: query.slice(0, MAX_QUERY_LENGTH),
      gsrlimit: String(topKResults),
      prop: "extracts",
      exintro: "1",
      explaintext: "1",
      exlimit: "max",
    }).toString();
    const response = await fetch(url, { signal, headers: { "user-agent": "gwenflow (npm library)" } });
    if (!response.ok) throw new Error(`Wikipedia answered HTTP ${response.status}`);
    const data = (await response.json()) as { query?: { pages?: Array<Record<string, any>> } };

    const pages = (data.query?.pages ?? []).sort((a, b) => a.index - b.index);
    const documents: Array<{ title: string; summary: string }> = [];
    let size = 0;
    for (const { title, extract } of pages) {
      const length = title.length + (extract?.length ?? 0) + 20;
      if (!extract || size + length >= maxContentChars) continue;
      documents.push({ title, summary: extract });
      size += length;
    }
    if (!documents.length) throw new Error(`No Wikipedia results found for query: '${query}'`);
    return documents;
  }
}
