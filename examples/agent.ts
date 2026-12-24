// OPENAI_API_KEY=... npx tsx examples/agent.ts
import { Agent, ChatOpenAI, tool } from "gwenflow";
import { z } from "zod";

const getWeather = tool({
  name: "get_weather",
  description: "Current weather of a city.",
  parameters: z.object({ city: z.string() }),
  execute: async ({ city }) => ({ city, sky: "clear", celsius: 21 }),
});

const agent = new Agent({
  name: "Assistant",
  instructions: "Answer in one sentence.",
  llm: new ChatOpenAI({ model: "gpt-6-luna" }),
  tools: [getWeather],
});

const stream = agent.runStream("What should I wear in Paris today?");
for await (const event of stream) {
  if (event.eventType === "content") process.stdout.write(event.content);
  if (event.eventType === "tool_started") console.log(`[${event.toolName}]`, event.toolArgs);
}
console.log("\n", stream.response.usage.totalTokens, "tokens");
