// A stand-in for the tensor audit's digest service (`ml/areneon_ml/loop/digest_service.py`): says `ready`, then answers each request line with the SHA-256 of the
// query's log (a pure function of the seat's own channel, so a test can recompute it). MODE (an environment variable): `ok`; `refuse` answers every line with a rule;
// `die` exits with a code after `ready`; `noready` exits at once; `garbage` answers with a line that is not JSON; `wrongid` answers with another id;
// `nodigest` answers with neither a digest nor an error; `mute` never says ready; `hang` never answers (both write their process id to PID). SEEN (a file path) collects the request lines as received.
import { createHash } from "node:crypto";
import { appendFileSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";

const mode = process.env.MODE ?? "ok";
const say = (value: unknown): void => void process.stdout.write(`${typeof value === "string" ? value : JSON.stringify(value)}\n`);
if (mode === "noready") process.exit(4);
if (mode === "mute" || mode === "hang") writeFileSync(process.env.PID as string, String(process.pid));
if (mode === "mute") await new Promise(() => setInterval(() => undefined, 1000));
say({ kind: "ready", encoder_version: "fake" });
for await (const line of createInterface({ input: process.stdin })) {
  if (process.env.SEEN !== undefined) appendFileSync(process.env.SEEN, `${line}\n`);
  const frame = JSON.parse(line) as { id: number; query: { observation: { log: string[] } } };
  if (mode === "hang") continue;
  if (mode === "die") process.exit(3);
  if (mode === "garbage") say("not json");
  else if (mode === "refuse") say({ id: frame.id, error: "the audit query holds only the observation and the candidates" });
  else if (mode === "wrongid") say({ id: frame.id + 1, digest: "0".repeat(64) });
  else if (mode === "nodigest") say({ id: frame.id });
  else say({ id: frame.id, digest: createHash("sha256").update(JSON.stringify(frame.query.observation.log)).digest("hex") });
}
