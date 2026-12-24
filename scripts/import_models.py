"""Regenerate src/llms/models.ts from the Python catalog.

    python3 scripts/import_models.py ../gwenflow > src/llms/models.ts
"""

import json
import runpy
import sys

MODELS = runpy.run_path(f"{sys.argv[1]}/gwenflow/llms/models.py")["MODELS"]
NAMES = {"context_window": "contextWindow", "cache_read": "cacheRead", "cache_write": "cacheWrite"}


def camel(value):
    if isinstance(value, dict):
        return {NAMES.get(key, key): camel(item) for key, item in value.items()}
    return value


print("""// Generated from the Python catalog by scripts/import_models.py: do not edit by hand.

/** US dollars per MILLION tokens. */
export interface ModelPricing {
  input: number;
  output: number;
  cacheRead?: number;
  cacheWrite?: number;
}

export interface ModelInfo {
  contextWindow: number;
  reasoning: boolean;
  /** Missing when the model has no public rate. */
  pricing?: ModelPricing;
}

export const MODELS: Record<string, ModelInfo> = {""")
for name, info in MODELS.items():
    print(f"  {json.dumps(name)}: {json.dumps(camel(info))},")
print("};")
