// The format the frozen contract samples are captured for, read when asked. `sample-inputs.ts` reads it into a constant at module
// load, which a place that holds no fixtures (the importer image) cannot do; this module only reads the manifest's `format_id`
// on a call, so the package barrel can export it.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const MANIFEST = fileURLToPath(new URL("../../../fixtures/contracts/sample-inputs/manifest.json", import.meta.url));

export const sampleFormat = (): string => (JSON.parse(readFileSync(MANIFEST, "utf8")) as { format_id: string }).format_id;
