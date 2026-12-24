// OPENAI_API_KEY=... npx tsx examples/approvals.ts
import { createInterface } from "node:readline/promises";
import { Agent, type ToolApprovals, ToolDenied, tool } from "gwenflow";
import { z } from "zod";

const sendEmail = tool({
  name: "send_email",
  description: "Send an email.",
  parameters: z.object({ to: z.string(), body: z.string() }),
  requiresApproval: true,
  execute: async ({ to }) => `Sent to ${to}.`,
});

const agent = new Agent({ tools: [sendEmail] });
const terminal = createInterface({ input: process.stdin, output: process.stdout });

let response = await agent.run("Write to ada@example.com that the meeting is moved to 3pm.");
while (response.finishReason === "approval_required") {
  const approvals: ToolApprovals = {};
  for (const { toolCallId, toolName, toolArgs } of response.pendingApprovals) {
    const answer = await terminal.question(`${toolName} ${JSON.stringify(toolArgs)}? [y/N] `);
    approvals[toolCallId] = answer === "y" || new ToolDenied("The user refused.");
  }
  response = await agent.run(null, { approvals });
}
terminal.close();
console.log(response.content);
