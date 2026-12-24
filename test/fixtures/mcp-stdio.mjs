import { serveStdio } from "@modelcontextprotocol/server/stdio";
import { createTools } from "./mcp-tools.mjs";

serveStdio(createTools);
