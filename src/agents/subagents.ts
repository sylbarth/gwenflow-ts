import type { AgentResponse } from "../types/response.js";
import type { JsonSchema } from "../utils/schema.js";

export const SPAWN_AGENT_TOOL = "spawn_agent";
export const SUBAGENT_NAME = "sub-agent";
export const SUBAGENT_MODELS = ["fast", "strong"] as const;

export const SUBAGENT_ABANDONED =
  "[sub-agent failed] The sub-agent was waiting for the user's approval, " +
  "and the user sent a new message instead: it was stopped.";

export const SUBAGENT_INSTRUCTIONS = [
  "You are a sub-agent launched by an orchestrator agent to complete one self-contained task.",
  "Work autonomously with your tools: nobody can answer a question from you during the task.",
  "Your final message is returned to the orchestrator, not to the user. Make it a concise report " +
    "with what the orchestrator needs (findings, figures, sources, file paths, conclusions), " +
    "not the raw data you went through.",
  "If you cannot complete the task, say what is missing and what you found so far.",
];

const MODEL_HINT =
  " Pick the model too: 'fast' (default) is cheaper and quicker, enough for searches, " +
  "lookups and extraction; 'strong' is your own model, for tasks that need careful reasoning.";

export function spawnAgentDescription(withModel: boolean): string {
  return `Launch a sub-agent that completes a self-contained task on its own and returns its final report.

The sub-agent starts with an empty context: it does not see this conversation. The prompt must hold everything it needs: the goal, the inputs, the constraints and the expected shape of the report. Only its final report comes back to you, so use it for tasks that need many tool calls whose intermediate results you do not need to keep (searches, reading many documents, independent sub-questions).

Give it, by name, only the tools the task needs: it gets no other tool, and the fewer tools it has, the cheaper and more focused it is.${withModel ? MODEL_HINT : ""}

To get the report as JSON with a fixed shape (figures to compare, lists to merge), pass an output_schema: a JSON Schema the final report must follow.

To run several sub-agents in parallel, call this tool several times in the same turn. Do not use it for a task you can do yourself in one or two tool calls. Sub-agents cannot launch other sub-agents. When a sub-agent calls a tool that needs the user's approval, the run pauses until the user answers, then the sub-agent resumes.`;
}

export function spawnAgentParameters(toolNames: string[], withModel: boolean): JsonSchema {
  const properties: JsonSchema = {
    description: { type: "string", description: "A short (3-5 words) description of the task." },
    prompt: { type: "string", description: "The complete, self-contained task for the sub-agent." },
  };
  const required = ["description", "prompt"];
  if (toolNames.length) {
    properties.tools = {
      type: "array",
      items: { type: "string", enum: toolNames },
      description: "Names of the tools the sub-agent may use: only those the task needs, [] for none.",
    };
    required.push("tools");
  }
  properties.output_schema = {
    type: "object",
    description:
      "Optional JSON Schema of an object the final report must follow; the report then comes back as JSON.",
  };
  if (withModel) {
    properties.model = {
      type: "string",
      enum: [...SUBAGENT_MODELS],
      description: "The model of the sub-agent. Defaults to 'fast'.",
    };
  }
  return { type: "object", properties, required };
}

/** What the calling model reads of the run of another agent. */
export function delegationResult(
  kind: "handoff" | "sub-agent",
  name: string,
  response: AgentResponse,
): string {
  const failed = (reason: string) => `[${kind} failed] The '${name}' agent ${reason}`;
  const { finishReason, parsed } = response;
  const content = response.content ?? "";
  switch (finishReason) {
    case "max_turns":
      return failed("stopped after reaching its maxTurns limit without a final answer.");
    case "interrupted":
      return failed("was interrupted before its final answer.");
    case "approval_required": {
      const tools = response.pendingApprovals.map((request) => request.toolName).join(", ");
      return failed(`needs the user's approval to run ${tools}, which a delegated task cannot ask for.`);
    }
  }
  if (parsed !== null && typeof parsed === "object") return JSON.stringify(parsed);
  if (finishReason === "length") {
    if (!content) return failed("was stopped by the output token limit without a final answer.");
    return `${content}\n\n[The '${name}' agent's answer was cut off by the output token limit: it is incomplete.]`;
  }
  if (finishReason === "content_filter") {
    if (!content) return failed("was stopped by the provider's content filter without a final answer.");
    return `${content}\n\n[The '${name}' agent's answer was stopped by the provider's content filter.]`;
  }
  return content;
}
