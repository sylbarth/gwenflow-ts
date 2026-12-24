import { Agent } from "../agents/agent.js";
import type { ChatBase } from "../llms/base.js";
import { logger } from "../logger.js";
import { modelId, toolKey } from "../registry.js";
import type { BaseTool } from "../tools/tool.js";
import { isRecord, parseJson } from "../utils/json.js";
import { executeFlow, Flow, FlowError, type FlowRunOptions, type FlowTarget } from "./flow.js";
import { composeTask } from "./handlers.js";

const EXAMPLE = [
  {
    name: "Biographer",
    task: "Write two paragraphs of max 500 words each",
    tools: ["wikipedia"],
    depends_on: [],
  },
  { name: "Summarizer", task: "List of 10 bullet points", tools: null, depends_on: ["Biographer"] },
  {
    name: "RelatedTopics",
    task: "Generate a list of 5 related topics",
    tools: null,
    depends_on: ["Summarizer"],
  },
  {
    name: "Final Report",
    task: "Produce a final report in a Powerpoint file (pptx format)",
    tools: ["wikipedia", "python"],
    depends_on: ["Biographer", "Summarizer", "RelatedTopics"],
  },
];

const plannerPrompt = (
  tasks: string,
  tools: string,
) => `You are an AI Agent creator tasked with generating a list of AI Agents based on a given set of tasks.
Your goal is to create a JSON array of Agent objects, each designed to accomplish a specific task within a larger objective.

Available Tools:
<tools>
${tools}
</tools>

Tasks to Accomplish:
<tasks>
${tasks}
</tasks>

Instructions for creating AI Agents:

1. Analyze the given tasks and break them down into discrete steps that can be assigned to individual AI Agents.

2. For each task, create an Agent with the following properties:
   - name: A descriptive name for the Agent
   - task: A detailed description of what the Agent needs to accomplish
   - depends_on: An array of Agent names whose results this Agent depends on (can be empty)
   - tools: An array of tools the Agent can use to complete its task (can be empty)

3. Adhere to these guidelines:
   - Create Agents based on the tasks provided
   - Do not call any tool provided in this prompt. Just create the list of AI Agents
   - Limit Agents to those that can be completed with the available tools listed above
   - Ensure all tasks are detailed and specific
   - When multiple searches are required, use the tools multiple times
   - Do not use the same tool with the same arguments multiple times
   - Make sure all tasks are in chronological order
   - Validate the output of other Agents and reassign tasks if necessary

4. Wrap the following process in <agent_creation_process> tags for each Agent:
   a. List out all tasks and number them for organization
   b. Identify the specific task the Agent needs to accomplish
   c. Determine a suitable name for the Agent
   d. Write a detailed task description
   e. Consider and list potential dependencies on other tasks/Agents
   f. Identify any dependencies on other Agents (context)
   g. Select appropriate tools from the available options
   h. Formulate the task description as a question for the user

5. After creating all Agents, review the entire list to ensure:
   - All tasks are covered
   - Agents are in the correct chronological order
   - Dependencies (context) are correctly specified
   - Tool usage is appropriate and necessary

6. Generate the final JSON array of Agent objects.

Output Format:
The output should be a JSON array of Agent objects. Here's a generic example of the structure:

\`\`\`json
${JSON.stringify(EXAMPLE, null, 4)}
\`\`\`

Remember to replace the generic content with actual Agent data based on the given tasks.

Now, please create the list of AI Agents based on the provided tasks.`;

/** The JSON of the last fenced block of an answer, else of the answer itself. */
function parsePlan(answer: string): Record<string, any>[] {
  const fenced = [...answer.matchAll(/```(?:json)?\s*\n([\s\S]*?)```/g)].at(-1)?.[1];
  let plan: unknown;
  try {
    plan = parseJson(fenced ?? answer);
  } catch (error) {
    throw new FlowError("The model did not answer with a plan.", { cause: error });
  }
  const entries = Array.isArray(plan) ? plan : [plan];
  if (!entries.length || !entries.every((entry) => isRecord(entry) && typeof entry.name === "string")) {
    throw new FlowError("The model did not answer with a list of agents.");
  }
  return entries;
}

/** Built-in tools go by their registry name, which flow files can use; the others by their own. */
const toolReference = (tool: BaseTool) => toolKey(tool) ?? tool.name;

/**
 * Has an LLM plan a team of agents for a query, then runs it as a `Flow`.
 * `plan()` gives the flow without running it, to review it or save it as YAML.
 */
export class AutoFlow {
  readonly llm: ChatBase;
  readonly tools: BaseTool[];

  constructor(options: { llm: ChatBase; tools?: BaseTool[] }) {
    this.llm = options.llm;
    this.tools = options.tools ?? [];
  }

  async plan(query: string, options: { signal?: AbortSignal } = {}): Promise<Flow> {
    const prompt = plannerPrompt(query, this.tools.map((tool) => tool.name).join(", "));
    const { content } = await this.llm.invoke(prompt, options);
    const plan = parsePlan(content ?? "");
    const names = new Set(plan.map((entry) => entry.name));
    const model = modelId(this.llm);
    const connections: Record<string, Partial<FlowTarget>[][]> = {};
    for (const { name, depends_on: dependencies } of plan) {
      for (const dependency of dependencies ?? []) {
        if (!names.has(dependency)) continue;
        connections[dependency] ??= [[]];
        connections[dependency][0]!.push({ node: name });
      }
    }
    const nodes = plan.map(({ name, task = "", tools }) => ({
      name,
      type: "gwenflow.Agent",
      parameters: {
        name,
        ...(model && { model }),
        task,
        tools: this.tools.filter((tool) => tools?.includes(tool.name)).map(toolReference),
      },
    }));
    logger.info(`AutoFlow planned ${nodes.length} agent(s).`);
    return Flow.fromDict({ name: `AutoFlow: ${query.slice(0, 60)}`, nodes, connections });
  }

  /** Plan, run the agents with the LLM and tools of this object, and return the last one's answer. */
  async run(query: string, options: FlowRunOptions = {}): Promise<string | null> {
    const flow = await this.plan(query, { signal: options.signal });
    const tools = new Map(this.tools.map((tool) => [toolReference(tool), tool]));
    const results = await executeFlow(
      flow,
      async ({ name, parameters }, input, signal) => {
        logger.info(`Running agent: ${name}`);
        const agent = new Agent({
          name,
          llm: this.llm,
          tools: parameters.tools.map((reference: string) => tools.get(reference)!),
        });
        const response = await agent.run(composeTask(parameters.task, input), { signal });
        return response.content;
      },
      options,
    );
    return results[flow.topologicalOrder().at(-1)!];
  }
}
