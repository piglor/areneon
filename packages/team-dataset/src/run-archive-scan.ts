// Nothing that leaves the machine may name somebody: every file of an archive is
// searched for a home directory and for this machine's user before the first
// object of its generation is stored.
//
// The text is searched as it is and with its JSON escapes taken away, again and
// again until none is left (a record can hold another one as a string). That
// finds everything a parser's decoded strings and keys would show, and also what
// a parser drops: the first of two equal keys, a line that is not whole.
//
// One thing is left out: the numbers of the tensors in a `.safetensors` file.
// They are no text, and chance would find a short name in them. The file's
// header, with the tensors' names and any metadata, is searched.

import { closeSync, fstatSync, openSync, readSync } from "node:fs";
import { userInfo } from "node:os";
import { RunArchiveError } from "./run-archive.ts";

const HOME = /[/\\](?:home|Users)[/\\]+[^/\\\s"']/i;
/** Accounts that name nobody: those of the images machines are rented with, and of the CI. */
const NOBODY = new Set(["root", "ubuntu", "debian", "admin", "user", "runner"]);
const ESCAPE = /\\(?:u([0-9a-fA-F]{4})|([\s\S]))/g;
const CONTROL: Readonly<Record<string, string>> = { b: "\b", f: "\f", n: "\n", r: "\r", t: "\t" };
/** Far more than one string is ever wrapped. */
const MAX_LAYERS = 8;
/** A line is searched whole; no file of a run has one near this. */
const MAX_LINE_BYTES = 256 * 1024 * 1024;
const CHUNK_BYTES = 4 * 1024 * 1024;

/** One layer of escapes taken away; the short way when only quotes, backslashes and slashes are escaped, as in most of a run's files. */
const unescaped = (text: string): string => (!/\\[^"\\/]/.test(text) ? text.replace(/\\(["\\/])/g, "$1") : text.replace(ESCAPE, (_, code: string | undefined, other: string) => (code === undefined ? (CONTROL[other] ?? other) : String.fromCharCode(parseInt(code, 16)))));

/** The user's name as a word of its own, in any case; null for an account that names nobody. */
function nameOf(user: string): RegExp | null {
  if (NOBODY.has(user)) return null;
  return new RegExp(`(?<![\\p{L}\\p{N}])${user.normalize("NFC").replace(/[\\^$.*+?()[\]{}|/]/g, "\\$&")}(?![\\p{L}\\p{N}]|\\\\u[0-9a-f]{4})`, "iu"); // before an escape the next layer decides
}

/** Refuse a text that names somebody's home directory or this machine's user. */
export function checkText(text: string, user = userInfo().username): void {
  const name = nameOf(user);
  let layer = text;
  for (let count = 0; ; count += 1) {
    if (HOME.test(layer) || name?.test(layer.normalize("NFC")) === true) throw new RunArchiveError("record_personal");
    const next = layer.includes("\\") ? unescaped(layer) : layer;
    if (next === layer) return;
    if (count === MAX_LAYERS) throw new RunArchiveError("record_personal"); // what it says cannot be told
    layer = next;
  }
}

/** Where the text of a file ends: a tensor file's is its header, any other file is text to its end. */
function textRange(fd: number, path: string): { start: number; end: number } {
  const { size } = fstatSync(fd);
  const length = Buffer.alloc(8);
  if (path.endsWith(".safetensors") && readSync(fd, length, 0, 8, 0) === 8) {
    const header = length.readBigUInt64LE();
    if (header <= BigInt(size - 8)) return { start: 8, end: 8 + Number(header) };
  }
  return { start: 0, end: size }; // also a tensor file without a sound header
}

/** `checkText` for a file of any size, a piece at a time, cut at the ends of lines (no JSON string goes over one). */
export function checkFile(file: string, user?: string, chunkBytes = CHUNK_BYTES, maxLine = MAX_LINE_BYTES): void {
  const fd = openSync(file, "r");
  try {
    const { start, end } = textRange(fd, file);
    let rest: Buffer[] = [];
    let held = 0;
    for (let at = start; at < end; ) {
      const chunk = Buffer.allocUnsafe(Math.min(chunkBytes, end - at));
      const read = readSync(fd, chunk, 0, chunk.byteLength, at);
      if (read === 0) break;
      at += read;
      const cut = chunk.subarray(0, read).lastIndexOf(10) + 1;
      if (cut > 0) {
        checkText(Buffer.concat([...rest, chunk.subarray(0, cut)]).toString("utf8"), user);
        [rest, held] = [[], 0];
      }
      rest.push(chunk.subarray(cut, read));
      held += read - cut;
      if (held > maxLine) throw new RunArchiveError("record_too_large");
    }
    checkText(Buffer.concat(rest).toString("utf8"), user);
  } finally {
    closeSync(fd);
  }
}
