import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { RunArchiveError } from "../src/run-archive.ts";
import { checkFile, checkText } from "../src/run-archive-scan.ts";
import { put, removeDir, scratchDir } from "./run-archive-support.ts";

const code = (action: () => void): string => {
  try {
    action();
  } catch (error) {
    return (error as RunArchiveError).code;
  }
  return "none";
};
const says = (text: string, user = "ada"): string => code(() => checkText(text, user));
/** As Python's `json.dumps` writes it: every letter outside ASCII as an escape. */
const ascii = (value: unknown): string => JSON.stringify(value).replace(/[^\x20-\x7e]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);

describe("searching a text for names", () => {
  it.each(['{"p":"/home/bob/x"}', '{"p":"/mnt/c/Users/Bob/x"}', '{"p":"C:\\\\Users\\\\someone"}', '{"p":"/HOME/bob"}', '{"p":"c:\\\\users\\\\bob"}', '{"by":"ada"}', '{"p":"~/ADA-run"}', '{"ada":1}', '{"p":"ada_run"}'])("refuses %s", (text) => {
    expect(says(text)).toBe("record_personal");
  });

  it.each(['{"p":"\\u002fhome\\u002fbob"}', '{"p":"\\/home\\/bob"}', '{"by":"a\\u0064a"}', '{"a\\u0064a":1}', '{"by":"\\u0041DA"}'])("refuses %s, written with escapes", (text) => {
    expect(says(text)).toBe("record_personal");
  });

  it("refuses a name with letters outside ASCII, however it is written", () => {
    for (const text of ['{"by":"Zoë"}', ascii({ by: "zoë" }), ascii({ ["zoë"]: 1 }), ascii({ by: "zoë".normalize("NFD") }), ascii({ inner: ascii({ by: "zoë" }) })]) expect(says(text, "zoë"), text).toBe("record_personal");
    expect(says(ascii({ by: "zoëtrope" }), "zoë")).toBe("none");
    expect(says(ascii({ by: "zoé" }), "zo")).toBe("none"); // the letter after it is a letter
  });

  it("looks into a record held as a string, and at what a parser would drop", () => {
    const inner = JSON.stringify({ p: "\u002fhome/bob" }).replace("/home", "\\u002fhome");
    expect(says(JSON.stringify({ inner: JSON.stringify({ inner }) }))).toBe("record_personal");
    expect(says('{"p":"\\u002fhome/bob","p":"x"}')).toBe("record_personal");
    expect(says('{"p":"\\u002fhome/bob')).toBe("record_personal");
    let deep = "x\\";
    for (let count = 0; count < 10; count += 1) deep = JSON.stringify(deep);
    expect(says(deep)).toBe("record_personal"); // nobody can tell what it says
  });

  it("lets everything else through", () => {
    for (const text of ['{"p":"~/areneon/x"}', '{"ability":"adaptability"}', '{"home":"/homestead"}', '{"p":"/home/"}', '{"t":"a\\n\\tb\\u00e9\\\\c"}', '{"torn":"x\\', ""]) expect(says(text), text).toBe("none");
    for (const user of ["root", "ubuntu", "runner"]) expect(says(`{"by":"${user}"}`, user)).toBe("none");
    expect(says('{"p":"axb"}', "a.b")).toBe("none");
    expect(says('{"p":"a.b"}', "a.b")).toBe("record_personal");
  });
});

describe("searching a file", () => {
  let root = "";
  beforeEach(() => {
    root = scratchDir();
  });
  afterEach(() => removeDir(root));
  const file = (name: string, content: string | Uint8Array, chunk?: number, maxLine?: number): string => {
    put(root, name, content);
    return code(() => checkFile(join(root, name), "ada", chunk, maxLine));
  };

  it("finds a name wherever a piece is cut", () => {
    const text = `${'{"x":1}\n'.repeat(5)}{"p":"\\u002fhome/bob"}\n${'{"x":1}\n'.repeat(5)}`;
    for (let chunk = 1; chunk < 30; chunk += 1) expect(file("a.jsonl", text, chunk), String(chunk)).toBe("record_personal");
    expect(file("a.jsonl", '{"x":1}\n'.repeat(5), 3)).toBe("none");
    expect(file("a.json", '{"by":"ada"}', 4)).toBe("record_personal"); // no line end at all
    expect(file("empty.txt", "")).toBe("none");
  });

  it("refuses a line too long to be searched", () => {
    expect(file("a.json", "x".repeat(20), 4, 10)).toBe("record_too_large");
  });

  it("searches a tensor file's header and leaves its numbers out", () => {
    const tensors = (header: string, numbers: string): Uint8Array => {
      const length = Buffer.alloc(8);
      length.writeBigUInt64LE(BigInt(Buffer.byteLength(header)));
      return Buffer.concat([length, Buffer.from(header), Buffer.from(numbers)]);
    };
    expect(file("a.safetensors", tensors('{"__metadata__":{"by":"ada"}}', ""))).toBe("record_personal");
    expect(file("a.safetensors", tensors('{"w":{}}', " ada "))).toBe("none");
    expect(file("a.safetensors", "not one, by ada")).toBe("record_personal");
    expect(file("a.safetensors", "ada")).toBe("record_personal");
  });
});
