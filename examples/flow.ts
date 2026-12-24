// OPENAI_API_KEY=... npx tsx examples/flow.ts
import { fileURLToPath } from "node:url";
import { Flow } from "gwenflow";

const flow = await Flow.fromFile(fileURLToPath(new URL("./flow.yaml", import.meta.url)));
const results = await flow.run({ onStatus: (node, status) => console.log(node, status) });
console.log(results.Notes);
