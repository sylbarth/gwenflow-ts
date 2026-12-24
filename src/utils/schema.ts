import { z } from "zod";
import { isRecord, parseJson } from "./json.js";

export type JsonSchema = Record<string, any>;

export function isZodSchema(value: unknown): value is z.ZodType {
  return isRecord(value) && "_zod" in value;
}

/** What the model has to produce for `schema`, as JSON Schema. */
export function toJsonSchema(schema: z.ZodType | JsonSchema): JsonSchema {
  if (!isZodSchema(schema)) return schema;
  let { $schema: _, ...json } = z.toJSONSchema(schema, { io: "input" }) as JsonSchema;
  // A schema registered with an `id` is a reference to itself: providers want an object at the root.
  const root = typeof json.$ref === "string" && /^#\/\$defs\/(.+)$/.exec(json.$ref);
  if (root && json.$defs?.[root[1]!]) {
    const { $ref: _ref, ...rest } = json;
    json = { ...rest, ...json.$defs[root[1]!] };
  }
  return json;
}

/** Name of a schema on the wire: its `title` or `id`, else `response`. */
export function schemaName(schema: z.ZodType | JsonSchema): string {
  const meta: JsonSchema = isZodSchema(schema) ? ((schema.meta() as JsonSchema) ?? {}) : schema;
  const name = String(meta.title ?? meta.id ?? "")
    .replace(/[^a-zA-Z0-9_-]+/g, "_")
    .slice(0, 64);
  return name || "response";
}

/**
 * The strict form providers ask for: no additional property, every property required.
 * A property that was optional becomes nullable; `parseWithSchema` reads that null as absent.
 */
export function toStrictSchema(schema: any): any {
  if (Array.isArray(schema)) return schema.map(toStrictSchema);
  if (!isRecord(schema)) return schema;
  const strict: JsonSchema = {};
  for (const [key, value] of Object.entries(schema)) {
    if ((key === "properties" || key === "$defs" || key === "definitions") && isRecord(value)) {
      strict[key] = Object.fromEntries(Object.entries(value).map(([k, v]) => [k, toStrictSchema(v)]));
    } else if (key === "enum" || key === "const" || key === "default" || key === "required") {
      strict[key] = value;
    } else {
      strict[key] = toStrictSchema(value);
    }
  }
  if (schema.type === "object" || isRecord(schema.properties)) strict.additionalProperties = false;
  if (isRecord(strict.properties)) {
    const required = new Set<string>(schema.required ?? []);
    for (const [name, property] of Object.entries(strict.properties)) {
      if (!required.has(name)) strict.properties[name] = nullable(property as JsonSchema);
    }
    strict.required = Object.keys(strict.properties);
  }
  return strict;
}

function nullable(schema: JsonSchema): JsonSchema {
  const { default: _, ...property } = schema;
  if (property.type === "null" || property.anyOf?.some((s: JsonSchema) => s.type === "null")) return property;
  return { anyOf: [property, { type: "null" }] };
}

function dropNulls(value: any): any {
  if (Array.isArray(value)) return value.map(dropNulls);
  if (!isRecord(value)) return value;
  return Object.fromEntries(
    Object.entries(value)
      .filter(([, v]) => v !== null)
      .map(([k, v]) => [k, dropNulls(v)]),
  );
}

export type Parsed<T> = { ok: true; value: T } | { ok: false; error: string };

/** Validate `value` with a Zod schema; a null sent for an optional property counts as absent. */
export async function parseWithSchema<T>(schema: z.ZodType<T>, value: unknown): Promise<Parsed<T>> {
  const result = await schema.safeParseAsync(value);
  if (result.success) return { ok: true, value: result.data };
  const retry = await schema.safeParseAsync(dropNulls(value));
  if (retry.success) return { ok: true, value: retry.data };
  return { ok: false, error: z.prettifyError(result.error) };
}

const WIRE_FORMATS = new Set(["json_object", "json_schema", "text"]);

/** Whether a response format is already in the provider's shape rather than a JSON Schema. */
export function isWireFormat(format: unknown): format is JsonSchema {
  return isRecord(format) && !isZodSchema(format) && WIRE_FORMATS.has(format.type);
}

/** `text` parsed when `format` asks for JSON; the text itself when it does not parse. */
export function parseFormatted(text: string | null, format: z.ZodType | JsonSchema | undefined): unknown {
  if (text === null || !format || (isWireFormat(format) && format.type === "text")) return text;
  try {
    return parseJson(text);
  } catch {
    return text;
  }
}
