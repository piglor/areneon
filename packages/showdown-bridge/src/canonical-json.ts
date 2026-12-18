// Canonical JSON and RFC 8785 (JCS), with no imports at all (ADR-008 §5):
// the engine-free ObservationBuilder and `scripts/rules-hash.ts` (rerun
// from bare archives of old commits) can both depend on it. A test keeps it
// import-free.

/** A JSON value as found in a Showdown `|request|` payload. */
export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

/**
 * Serialise `value` deterministically: object keys sorted, no whitespace.
 * Two requests with the same content always produce the same string,
 * whichever path (in-process sim or server connection) observed them.
 */
export function canonicalJson(value: Json): string {
  return write(value, false, value);
}

/**
 * One pass, appending to one string: no intermediate array per level, and a key list that is already in order (the usual
 * case for data built in key order) is not sorted again. `strict` adds the I-JSON check of `jcs` to the same pass.
 */
function write(value: Json, strict: boolean, root: Json): string {
  switch (typeof value) {
    case "string":
      if (strict && !value.isWellFormed()) throw new RangeError("jcs: lone surrogate in string");
      return JSON.stringify(value);
    case "number":
      // JSON.stringify would turn NaN/Infinity into null and collide with it.
      if (!Number.isFinite(value)) {
        // The I-JSON pass used to run first: a lone surrogate anywhere is reported before a non-finite number.
        if (strict) assertIJson(root);
        throw new RangeError(`canonicalJson: non-finite number ${value}`);
      }
      return JSON.stringify(value);
    case "object":
      break;
    default:
      return JSON.stringify(value);
  }
  if (value === null) return "null";
  if (Array.isArray(value)) {
    let out = "[";
    for (let i = 0; i < value.length; i++) out += (i === 0 ? "" : ",") + (write(value[i] as Json, strict, root) ?? ""); // an undefined, a function or a hole prints nothing, as join did
    return `${out}]`;
  }
  const keys = Object.keys(value);
  for (let i = 1; i < keys.length; i++) {
    if ((keys[i - 1] as string) > (keys[i] as string)) {
      keys.sort();
      break;
    }
  }
  let out = "{";
  for (let i = 0; i < keys.length; i++) {
    const key = keys[i] as string;
    out += `${i === 0 ? "" : ","}${quotedKey(key, strict)}:${write(value[key] as Json, strict, root)}`;
  }
  return `${out}}`;
}

/** The printed form of recently seen short keys (the same few names recur in every record); only well-formed keys are kept, so a hit needs no I-JSON check. */
const KEYS = new Map<string, string>();
const KEY_MEMO_LIMIT = 4096;

function quotedKey(key: string, strict: boolean): string {
  const known = KEYS.get(key);
  if (known !== undefined) return known;
  const wellFormed = key.isWellFormed();
  if (strict && !wellFormed) throw new RangeError("jcs: lone surrogate in string");
  const quoted = JSON.stringify(key);
  if (wellFormed && key.length <= 40 && KEYS.size < KEY_MEMO_LIMIT) KEYS.set(key, quoted);
  return quoted;
}

const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

function assertIJson(value: Json): void {
  if (typeof value === "string") {
    if (LONE_SURROGATE.test(value)) throw new RangeError("jcs: lone surrogate in string");
  } else if (Array.isArray(value)) {
    value.forEach(assertIJson);
  } else if (value !== null && typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      assertIJson(key);
      assertIJson(item);
    }
  }
}

/**
 * RFC 8785 (JCS) canonical form. `canonicalJson` already sorts keys by UTF-16
 * code units and prints numbers the ECMAScript way; this adds the I-JSON
 * check it lacks: no lone surrogate, in keys or values. Every language
 * reproduces fixtures/contracts/jcs-vectors.json. An integer literal beyond
 * ±(2^53−1) cannot be held exactly by a JS number at all; contract schemas
 * bound every integer inside that range and only validated data is hashed.
 * `canonicalJson` is left unchanged so `request_hash` and `ruleset_hash`
 * keep their bytes.
 */
export function jcs(value: Json): string {
  return write(value, true, value);
}

const FAST_KEYS = new Map<string, string>();

/**
 * A leaf `JSON.stringify` and `jcs` print alike: a finite number (both use the ECMAScript number form, so -0, floats and integers beyond
 * 2^53 agree), a boolean, null, or a well-formed string (both escape the quote, the backslash and the control characters the same way and
 * leave every other character, non-ASCII included, as it is; only a lone surrogate differs, and `jcs` refuses it).
 */
function leafOk(value: unknown): boolean {
  switch (typeof value) {
    case "string":
      return value.isWellFormed();
    case "number":
      return Number.isFinite(value);
    case "boolean":
      return true;
    default:
      return value === null;
  }
}

/** The printed form of `value`, or undefined when it holds anything this writer does not prove to print as `jcs` does. */
function fast(value: unknown): string | undefined {
  if (typeof value !== "object" || value === null) return leafOk(value) ? JSON.stringify(value) : undefined;
  if (Array.isArray(value)) {
    let flat = true;
    for (let i = 0; i < value.length; i++) {
      if (!leafOk(value[i])) {
        flat = false;
        break;
      }
    }
    if (flat) return JSON.stringify(value); // the common case: a log or a list of numbers, printed by the engine in one call
    let out = "[";
    for (let i = 0; i < value.length; i++) {
      const item = fast(value[i]);
      if (item === undefined) return undefined;
      out += i === 0 ? item : `,${item}`;
    }
    return `${out}]`;
  }
  const proto = Object.getPrototypeOf(value) as unknown;
  if (proto !== Object.prototype && proto !== null) return undefined;
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record);
  for (let i = 1; i < keys.length; i++) {
    if ((keys[i - 1] as string) > (keys[i] as string)) {
      keys.sort();
      break;
    }
  }
  let out = "{";
  for (let i = 0; i < keys.length; i++) {
    const key = keys[i] as string;
    let quoted = FAST_KEYS.get(key);
    if (quoted === undefined) {
      if (!key.isWellFormed()) return undefined;
      quoted = JSON.stringify(key);
      if (key.length <= 40 && FAST_KEYS.size < 4096) FAST_KEYS.set(key, quoted);
    }
    const item = fast(record[key]);
    if (item === undefined) return undefined;
    out += i === 0 ? `${quoted}:${item}` : `,${quoted}:${item}`;
  }
  return `${out}}`;
}

/**
 * `jcs` for the values a training example is made of: when every number is finite, every string and key is well-formed (a log line names
 * "Pokémon", so non-ASCII is the rule) and every object is plain, the form is the same bytes (RFC 8785 and `JSON.stringify` agree on those,
 * and keys are sorted here), printed with the engine's own stringifier for each flat array; anything else is handed to `jcs`, so the
 * result, or the error, is always `jcs`'s own.
 */
export function jcsFast(value: Json): string {
  return fast(value) ?? jcs(value);
}

/** Whether `jcsFast` prints `value` on its own fast path (true) or hands it to `jcs` (false); the bytes are the same either way. */
export function jcsFastCovers(value: Json): boolean {
  return fast(value) !== undefined;
}
