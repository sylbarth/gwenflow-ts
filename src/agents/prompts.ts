import type { JsonSchema } from "../utils/schema.js";

/** Context given to a run: text, or named sections. */
export type RunContext = string | Record<string, string>;

export function buildSystemPrompt(parts: {
  instructions: string | string[] | undefined;
  responseSchema: JsonSchema | null;
  references: string[];
  context: RunContext | undefined;
}): string {
  const { instructions, responseSchema, references, context } = parts;
  const sections: string[] = [];
  if (instructions?.length) {
    const text = Array.isArray(instructions)
      ? instructions.map((line) => `- ${line}`).join("\n")
      : instructions.trim();
    sections.push(`## Instructions:\n\n${text}`);
  }
  if (responseSchema) {
    sections.push(
      "## Provide your output using the following JSON schema:\n\n" +
        `<json_schema>\n${JSON.stringify(responseSchema, null, 4)}\n</json_schema>`,
    );
  }
  if (references.length) {
    sections.push(
      "## Use the following references from the knowledge base if it helps:\n\n" +
        `<references>\n${references.join("\n\n")}\n</references>`,
    );
  }
  if (context !== undefined) {
    sections.push(
      `## Use the following context if it helps:\n\n<context>\n${formatContext(context)}\n</context>`,
    );
  }
  return sections.join("\n\n").trim();
}

function formatContext(context: RunContext): string {
  if (typeof context === "string") return context;
  return Object.entries(context)
    .map(([key, value]) => `<${key}>\n${value}\n</${key}>`)
    .join("\n\n");
}

export const PLANNER_INSTRUCTIONS = [
  "You are a meticulous and thoughtful assistant that solves a problem by thinking through it step-by-step.",
  "Carefully analyze the task by spelling it out loud.",
  "Then break down the problem by thinking through it step by step and develop multiple strategies to solve the problem.",
  "Your task is to provide a step-by-step plan, not to solve the problem yourself.",
];

export const planSection = (plan: string) =>
  "## Plan:\n\nThe problem was worked through in depth beforehand. Follow this plan where it helps:\n\n" +
  `<plan>\n${plan}\n</plan>`;

export const invalidAnswer = (error: string) =>
  "Your final response failed validation against the required schema. " +
  `Error details:\n${error}\nPlease correct the errors and return ONLY the valid JSON.`;

export const cutShortCall = (name: string) =>
  `The call to \`${name}\` was cut off by the output token limit before its arguments were complete, ` +
  "so it was not run. Make the call again with shorter arguments, or split the work into several calls.";

export const filteredCall = (name: string) =>
  `The call to \`${name}\` was stopped by the provider's content filter before its arguments were complete, ` +
  "so it was not run.";

export const UNANSWERED_APPROVAL =
  "The user did not answer this approval request and sent a new message instead.";
export const INTERRUPTED_CALL = "The run was interrupted before this call finished: its outcome is unknown.";
