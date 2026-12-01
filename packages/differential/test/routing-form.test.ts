// The routing form of a ledger (ADR-031 erratum E31-1, item 6): what a run under `routing_format` 2 needs of the full ledger, small
// enough to commit, bound to the full ledger by its `admission_hash`.
import { describe, expect, it } from "vitest";
import { AdmissionError, admissionHash, buildLedger, checkRouting } from "../src/admission.ts";
import { checkRoutingForm, readRoutingForm, type RoutingForm, routingForm, routingFormLines, routingView } from "../src/routing-form.ts";
import { BACKEND, FRESH, PIN, tallyOf } from "./support.ts";

const AUDITS = ["1".repeat(64), "2".repeat(64), "3".repeat(64)];
const groups = [
  { count: 22, entities: ["move:p", "move:q"], reads: ["move:p"] },
  { count: 60, entities: ["move:p"] },
  { count: 60, entities: ["move:q"] },
  { count: 10, entities: ["move:thin"] },
];
const ledger = () => buildLedger({ level: "battle-step", backend: BACKEND, showdown_commit: PIN, tier: "provisional", audits: AUDITS, tallies: [tallyOf({ ...FRESH, battles: 20_000, actor_mix: ["policy:" + "a".repeat(64), "uniform-all"] }, groups)] });
const read = (text: string) => readRoutingForm(text, { showdown_commit: PIN });

describe("the routing form", () => {
  it("holds the entity rows and the unadmitted listed pairs, and names the full ledger by its hash", () => {
    const full = ledger();
    const form = routingForm(full);
    expect(form.admission_hash).toBe(admissionHash(full));
    expect(form.tier).toBe("provisional");
    expect(form.entities.map((e) => e.id)).toEqual(full.entities.map((e) => e.id));
    expect(form.entities.find((e) => e.id === "move:p")).toEqual({ id: "move:p", admitted: true, exercised: 82 });
    expect(form.entities.find((e) => e.id === "move:thin")?.exercised).toBe(10);
    expect(form.unadmitted_pairs).toEqual([["move:p", "move:q"]]);
    expect(full.pairs.some((p) => !p.admitted)).toBe(true);
  });
  it("is a fraction of the ledger's size: no counts, no kinds, no admitted pair", () => {
    const text = routingFormLines(routingForm(ledger()));
    expect(text.endsWith("\n")).toBe(true);
    expect(text).not.toContain("co_present");
    expect(text.split("\n").filter(Boolean)).toHaveLength(1 + routingForm(ledger()).entities.length + 1);
  });
  it("reads back to the same form and the same bytes", () => {
    const form = routingForm(ledger());
    const text = routingFormLines(form);
    expect(read(text)).toEqual(form);
    expect(routingFormLines(read(text))).toBe(text);
  });
  it("is checked against the full ledger it names: any other ledger is refused", () => {
    const full = ledger();
    const form = routingForm(full);
    checkRoutingForm(form, full);
    const other = buildLedger({ level: "battle-step", backend: BACKEND, showdown_commit: PIN, tier: "provisional", audits: AUDITS, tallies: [tallyOf({ ...FRESH, battles: 20_001 }, groups)] });
    expect(() => checkRoutingForm(form, other)).toThrow("admission_hash");
    const doctored = { ...form, entities: form.entities.map((e) => (e.id === "move:thin" ? { ...e, admitted: true } : e)) };
    expect(() => checkRoutingForm(doctored, full)).toThrow(AdmissionError);
    expect(() => checkRoutingForm({ ...form, unadmitted_pairs: [] }, full)).toThrow(AdmissionError);
  });
  it.each([
    ["not ending with a newline", (t: string) => t.slice(0, -1), "end with a newline"],
    ["not JSON", (t: string) => `nope\n${t}`, "not JSON"],
    ["not canonical", (t: string) => t.replace('"id"', ' "id"'), "not canonical"],
    ["no header", (t: string) => t.split("\n").slice(1).join("\n"), "header"],
    ["pairs before entities", (t: string) => { const l = t.split("\n"); return [l[0], l.at(-2), ...l.slice(1, -2), ""].join("\n"); }, "entities, then pairs"],
    ["another pin", (t: string) => t.replace(PIN, "0".repeat(40)), "another pinned engine"],
    ["an unknown version", (t: string) => t.replace('"form":"routing/1"', '"form":"routing/2"'), "unknown form version"],
    ["a line that is not an object", (t: string) => `[]\n${t}`, "one kind of value"],
    ["a flag that is not a boolean", (t: string) => t.replace('"admitted":true', '"admitted":1'), "an entity row"],
    ["a negative count", (t: string) => t.replace('"exercised":10', '"exercised":-1'), "an entity row"],
    ["an empty pairs line", (t: string) => t.replace(/\{"pairs":\[(\d+),\[[^\]]*\]\]\}/, '{"pairs":[$1,[]]}'), "at least one second"],
    ["unknown line", (t: string) => t.replace('{"entity"', '{"other"'), "one kind of value"],
  ])("refuses a form %s", (_name, damage, message) => {
    expect(() => read(damage(routingFormLines(routingForm(ledger()))))).toThrow(message);
  });
  it.each([
    ["unsorted entities", (f: ReturnType<typeof routingForm>) => ({ ...f, entities: [...f.entities].reverse() }), "sorted"],
    ["a pair out of order", (f: ReturnType<typeof routingForm>) => ({ ...f, unadmitted_pairs: [["move:q", "move:p"]] }), "a below b"],
    ["a pair of an entity not in the form", (f: ReturnType<typeof routingForm>) => ({ ...f, unadmitted_pairs: [["move:p", "move:z"]] }), "admitted entities of the form"],
    ["a pair of an unadmitted entity", (f: ReturnType<typeof routingForm>) => ({ ...f, unadmitted_pairs: [["move:p", "move:thin"]] }), "admitted entities of the form"],
    ["a repeated pair", (f: ReturnType<typeof routingForm>) => ({ ...f, unadmitted_pairs: [["move:p", "move:q"], ["move:p", "move:q"]] }), "sorted and unique"],
  ])("refuses %s", (_name, make, message) => {
    expect(() => read(routingFormLines(make(routingForm(ledger())) as RoutingForm))).toThrow(message);
  });
  it("serves routing alone: the view has the admitted set, the fresh exercised counts and the pair adjacency", () => {
    const view = routingView(routingForm(ledger()));
    expect(view.tier).toBe("provisional");
    expect(view.admitted.has("move:p")).toBe(true);
    expect(view.admitted.has("move:thin")).toBe(false);
    expect(view.exercised.get("move:thin")).toBe(10);
    expect([...view.pairs]).toEqual([["move:p", ["move:q"]]]);
  });
  it("carries the corpus actor_mix so checkRouting is the same on the form and on the ledger", () => {
    const full = ledger();
    const form = routingForm(full);
    expect(form.corpora).toEqual(full.corpora.map((c) => ({ id: c.id, kind: c.kind, battles: c.battles, actor_mix: c.actor_mix })));
    const outcome = (run: () => void): string => {
      try {
        run();
        return "ok";
      } catch (error) {
        return (error as Error).message;
      }
    };
    for (const policy of [
      { routing_format: 2 as const, tier: "provisional" as const, experiment_arm: false },
      { routing_format: 2 as const, tier: "provisional" as const, experiment_arm: true },
      { routing_format: 1 as const, tier: "full" as const, experiment_arm: false },
    ]) {
      expect(outcome(() => checkRouting(form, policy))).toBe(outcome(() => checkRouting(full, policy)));
    }
    expect(outcome(() => checkRouting(form, { routing_format: 2, tier: "provisional", experiment_arm: false }))).toContain("experiment arm");
  });
});
