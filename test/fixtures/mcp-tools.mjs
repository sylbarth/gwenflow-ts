import { acceptedContent, inputRequired, McpServer } from "@modelcontextprotocol/server";
import { z } from "zod";

const Confirmation = z.object({ confirm: z.boolean() });
const text = (value) => ({ content: [{ type: "text", text: value }] });

/** A server with one tool per case the client has to handle. */
export function createTools() {
  const server = new McpServer({ name: "test", version: "1.0.0" });
  server.registerTool(
    "add",
    { description: "Add.", inputSchema: z.object({ a: z.number(), b: z.number() }) },
    ({ a, b }) => text(String(a + b)),
  );
  server.registerTool("structured", { outputSchema: z.object({ n: z.number() }) }, () => ({
    ...text('{"n": 1}'),
    structuredContent: { n: 1 },
  }));
  server.registerTool("fail", {}, () => ({ ...text("no such file"), isError: true }));
  server.registerTool("die", {}, () => process.exit(1));
  server.registerTool("hang", {}, () => new Promise(() => {}));
  server.registerTool("deploy", { inputSchema: z.object({ env: z.string() }) }, async ({ env }, ctx) => {
    const answer = acceptedContent(ctx.mcpReq.inputResponses, "confirm", Confirmation);
    if (answer) return text(answer.confirm ? `deployed to ${env}` : "not deployed");
    if (ctx.mcpReq.inputResponses?.confirm)
      return text(`answer: ${ctx.mcpReq.inputResponses.confirm.action}`);
    const request = inputRequired.elicit({ message: `Deploy to ${env}?`, requestedSchema: Confirmation });
    return inputRequired({ inputRequests: { confirm: request } });
  });
  return server;
}
