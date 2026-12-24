import { createHash } from "node:crypto";
import { Serializable } from "./serializable.js";

/** A piece of text with its metadata, as readers produce it and retrievers find it. */
export class Document extends Serializable {
  /** Defaults to the MD5 of the content: the same text keeps the same id. */
  id: string;
  content: string;
  metadata: Record<string, any>;
  score: number | undefined;

  constructor(init: { content: string; id?: string; metadata?: Record<string, any>; score?: number }) {
    super();
    this.id = init.id ?? createHash("md5").update(init.content).digest("hex");
    this.content = init.content;
    this.metadata = init.metadata ?? {};
    this.score = init.score;
  }
}

/** What an agent asks of a knowledge base. */
export interface Retriever {
  search(query: string): Promise<Array<{ content: string }>> | Array<{ content: string }>;
}
