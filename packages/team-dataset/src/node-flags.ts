// The flags every Node process gets that plays games for training or measures them: `config/node/flags.json`, with the reason and when they can go.
// The training loop reads the same file (`ml/areneon_ml/node_flags.py`), and so does vitest.
import { readFileSync } from "node:fs";

export const NODE_FLAGS: readonly string[] = (JSON.parse(readFileSync(new URL("../../../config/node/flags.json", import.meta.url), "utf8")) as { flags: string[] }).flags;
