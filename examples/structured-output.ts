// OPENAI_API_KEY=... npx tsx examples/structured-output.ts
import { Agent } from "gwenflow";
import { z } from "zod";

const agent = new Agent({
  instructions: "Extract the invoice.",
  responseModel: z.object({
    supplier: z.string(),
    total: z.number(),
    currency: z.string().describe("ISO code"),
    dueDate: z.string().optional(),
  }),
});

const { parsed } = await agent.run("ACME Corp - amount due: 1 250,00 EUR, before March 31st 2026");
console.log(parsed?.supplier, parsed?.total, parsed?.currency);
