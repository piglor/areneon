// The one output file of a run: a line per finished unit. A line cut short by a kill is dropped before anything is appended.

import { appendFileSync, closeSync, existsSync, openSync, readFileSync, truncateSync } from "node:fs";
import { digest, type PracticeDesign, PracticeError } from "./design.ts";

/** The finished lines of `file`, which must be of this design; a new file starts with the design's hash. */
export function openOutput(file: string, design: PracticeDesign): { finished: string[]; append(text: string): void } {
  const head = JSON.stringify({ id: "design", design_sha256: digest(design) });
  if (!existsSync(file)) closeSync(openSync(file, "a"));
  const bytes = readFileSync(file);
  const whole = bytes.lastIndexOf(10) + 1;
  if (whole !== bytes.length) truncateSync(file, whole);
  const [first, ...finished] = bytes.subarray(0, whole).toString("utf8").split("\n").slice(0, -1);
  if (first === undefined) appendFileSync(file, `${head}\n`);
  else if (first !== head) throw new PracticeError("the output file is of another design");
  return { finished, append: (text) => appendFileSync(file, `${text}\n`) };
}
