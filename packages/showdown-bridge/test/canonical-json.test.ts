import { readdirSync, readFileSync, statSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { canonicalJson, type Json, jcs } from "../src/canonical-json.ts";
import * as requestIdentity from "../src/request-identity.ts";
import * as rules from "../src/rules.ts";

const SOURCE = new URL("../src/canonical-json.ts", import.meta.url);
type Vectors = { vectors: { name: string; json: string; jcs: string | null }[] };
const readVectors = (path: string): Vectors => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8")) as Vectors;
// The shared contract vectors plus the native observation writer's extras (ADR-033 section 7).
const VECTORS = {
  vectors: [
    ...readVectors("../../../fixtures/contracts/jcs-vectors.json").vectors,
    ...readVectors("../../../fixtures/native-observation/jcs-vectors.json").vectors,
  ],
};

describe("canonical-json", () => {
  it("imports nothing, so the bundled builder and archived rules-hash can depend on it", () => {
    const source = readFileSync(SOURCE, "utf8");
    // `export … from` loads a module as surely as `import` does. The file has
    // no string literals, so any `from "…"` is a module specifier.
    expect(source).not.toMatch(/^\s*import\b/m);
    expect(source).not.toMatch(/\bfrom\s*["']/);
    expect(source).not.toMatch(/\brequire\s*\(|\bimport\s*\(|\bimport\.meta\b/);
  });

  it("is the one implementation that request-identity.ts and rules.ts re-export", () => {
    expect(requestIdentity.canonicalJson).toBe(canonicalJson);
    expect(rules.jcs).toBe(jcs);
  });

  it.each(VECTORS.vectors)("reproduces the shared JCS vector $name", ({ json, jcs: expected }) => {
    const value = JSON.parse(json) as Parameters<typeof jcs>[0];
    if (expected === null) expect(() => jcs(value)).toThrow(RangeError);
    else expect(jcs(value)).toBe(expected);
  });

  it("keeps its bytes: sorted keys, no whitespace, I-JSON checks only in jcs", () => {
    expect(canonicalJson({ b: [1, "x"], a: null })).toBe('{"a":null,"b":[1,"x"]}');
    expect(canonicalJson("\uD800")).toBe('"\\ud800"');
    expect(() => jcs("\uD800")).toThrow(/lone surrogate/);
    expect(() => jcs({ ["\uDC00"]: 1 })).toThrow(/lone surrogate/);
    expect(() => canonicalJson(Number.NaN)).toThrow(/non-finite/);
    // Large doubles keep the ECMAScript form RFC 8785 specifies.
    expect(jcs(2 ** 60)).toBe("1152921504606847000");
  });

  // The reference: the straightforward recursive form this file had before the single-pass writer (#1686). The fast form must print the same bytes.
  const reference = (value: Json): string => {
    if (typeof value === "number" && !Number.isFinite(value)) throw new RangeError(`canonicalJson: non-finite number ${value}`);
    if (value === null || typeof value !== "object") return JSON.stringify(value);
    if (Array.isArray(value)) return `[${value.map(reference).join(",")}]`;
    const keys = Object.keys(value).sort();
    return `{${keys.map((k) => `${JSON.stringify(k)}:${reference(value[k] as Json)}`).join(",")}}`;
  };

  it("prints the reference bytes for seeded random documents (sorted and unsorted keys, escapes, astral text, numbers)", () => {
    let state = 0x2545f491;
    const next = (): number => {
      state ^= state << 13;
      state >>>= 0;
      state ^= state >>> 17;
      state ^= state << 5;
      state >>>= 0;
      return state;
    };
    const TEXT = ["\uE000", "\uFFFF", "\uFF5E", "\u{1F600}x", "x\u{10FFFF}", "\uD800", "a\uDC00b", "", "a", "Z", "key", "\u00e9", "\u{1F600}", "quote\"", "back\\", "line\n", "\u2028", "\u0000", "|request|{}", "10", "9", "b", "_"];
    const make = (depth: number): Json => {
      const pick = next() % (depth > 3 ? 5 : 8);
      if (pick === 0) return null;
      if (pick === 1) return next() % 2 === 0;
      if (pick === 2) return (next() % 2000) - 1000;
      if (pick === 3) return [0.5, -0.25, 1e21, 1e-7, 2 ** 60, -0][next() % 6] as number;
      if (pick === 4) return TEXT[next() % TEXT.length] as string;
      if (pick < 7) return Array.from({ length: next() % 5 }, () => make(depth + 1));
      const out: { [key: string]: Json } = {};
      for (let i = next() % 6; i > 0; i--) out[(TEXT[next() % TEXT.length] as string) + (next() % 3 === 0 ? String(next() % 12) : "")] = make(depth + 1);
      return out;
    };
    for (let i = 0; i < 600; i++) {
      const value = make(0);
      expect(canonicalJson(value)).toBe(reference(value));
      let expected: string | undefined;
      try {
        expected = reference(value);
        // jcs adds the I-JSON check: it throws exactly when a lone surrogate is anywhere in the document.
        expect(jcs(value)).toBe(expected);
      } catch (error) {
        expect((error as Error).message).toMatch(/lone surrogate/);
        expect(JSON.stringify(value)).toMatch(/\\ud[89ab]|\\ud[c-f]/i);
      }
    }
  });

  it("refuses what the reference refuses, with the same message, whichever fault comes first", () => {
    expect(() => canonicalJson([1, { a: Number.POSITIVE_INFINITY }])).toThrow(/non-finite number Infinity/);
    expect(() => jcs({ a: Number.NaN })).toThrow(/non-finite number NaN/);
    // A lone surrogate later in the document wins over an earlier non-finite number, as the separate I-JSON pass made it.
    expect(() => jcs({ a: Number.NaN, b: "\uD800" })).toThrow(/lone surrogate/);
    expect(() => jcs(["\uDC00", Number.NaN])).toThrow(/lone surrogate/);
    expect(() => jcs({ ["x\uD800"]: Number.NaN })).toThrow(/lone surrogate/);
  });

  it("prints the reference bytes for every committed JSON fixture under 300 kB (shared fixtures, corpora, contracts)", () => {
    const root = new URL("../../../fixtures/", import.meta.url);
    const walk = (dir: URL, out: URL[]): URL[] => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const url = new URL(entry.name + (entry.isDirectory() ? "/" : ""), dir);
        if (entry.isDirectory()) walk(url, out);
        else if (entry.name.endsWith(".json") && statSync(url).size < 300_000) out.push(url);
      }
      return out;
    };
    const files = walk(root, []);
    expect(files.length).toBeGreaterThan(100);
    let checked = 0;
    for (const file of files) {
      let value: Json;
      try {
        value = JSON.parse(readFileSync(file, "utf8")) as Json;
      } catch {
        continue; // not a JSON document (a template or fragment)
      }
      expect(canonicalJson(value)).toBe(reference(value));
      checked++;
    }
    expect(checked).toBeGreaterThan(100);
  });

  it("orders keys by UTF-16 code unit and keeps empty and astral keys, as the reference does", () => {
    const value = JSON.parse('{"\u{1F600}":1,"\uE000":2,"\uFFFF":3,"\uFF5E":4,"":5,"a":6}') as Json;
    expect(canonicalJson(value)).toBe(reference(value));
    expect(Object.keys(JSON.parse(canonicalJson(value)) as object)).toBeDefined();
    const withEmpty = { "\u{1F600}": 1, "": 2 } as Json;
    expect(canonicalJson(withEmpty)).toBe(reference(withEmpty));
  });

  it("prints an undefined, a function or a hole in an array as nothing, as join did", () => {
    const holes: unknown[] = [1, undefined, () => 1, 0, 2];
    delete holes[3]; // a hole
    const printed = holes as unknown as Json;
    expect(canonicalJson(printed)).toBe(reference(printed));
    expect(canonicalJson(printed)).toBe("[1,,,,2]");
    expect(jcs(printed)).toBe("[1,,,,2]");
  });

  it("remembers short keys only up to its limit and never a key over 40 characters, with the same bytes", () => {
    const long = "k".repeat(41);
    const many: { [key: string]: Json } = { [long]: 1 };
    for (let i = 0; i < 4200; i++) many[`key-${String(i).padStart(5, "0")}`] = i;
    expect(canonicalJson(many)).toBe(reference(many));
    expect(jcs(many)).toBe(reference(many));
    expect(jcs({ [long]: [1], z: 2 })).toBe(reference({ [long]: [1], z: 2 }));
    expect(() => jcs({ ["\uD800"]: 1 })).toThrow(/lone surrogate/);
  });
});
