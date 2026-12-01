// The routing form of a ledger (ADR-031 erratum E31-1, item 6): what a run under `routing_format` 2 needs of the full ledger, small
// enough to commit. The full ledger (every entity and listed pair with its counts, about 70 MB) is published as a Release asset and
// named by its `admission_hash`; the repository holds this form (one row per entity with its admission flag and fresh exercising
// items, the listed pairs that are not admitted, the corpora's tier facts) and `checkRoutingForm` holds it to the full ledger when a
// reader that needs the counts downloads that. Lines are JCS after a header line, like `admissionLines`: one per entity, then one
// `pairs` line per first member, `{"pairs":[i,[j,...]]}`, naming entities by their position in the entity rows (the unadmitted listed
// pairs are most of a ledger's pairs; by position they take about a tenth of the bytes).
import { AdmissionError, admissionHash, type BackendAdmission, type BackendIdentity, freshExercisedOf } from "./admission.ts";
import { type Json, jcs } from "./canonical.ts";

export interface RoutingEntity {
  id: string;
  admitted: boolean;
  /** Exercising items of the fresh corpus (0 when the entity is in no fresh item): what the shadow weight's thin-entity term reads. */
  exercised: number;
}

export interface RoutingCorpus {
  id: string;
  kind: "fresh" | "regression" | "shadow";
  battles?: number;
  actor_mix?: string[];
}

export interface RoutingForm {
  schema_version: 1;
  form: "routing/1";
  admission_hash: string;
  level: BackendAdmission["level"];
  tier?: NonNullable<BackendAdmission["tier"]>;
  backend: BackendIdentity;
  showdown_commit: string;
  corpora: RoutingCorpus[];
  entities: RoutingEntity[];
  /** The listed pairs that are not admitted, each with a below b, sorted and unique. */
  unadmitted_pairs: [string, string][];
}

/** The routing form of a ledger. */
export function routingForm(ledger: BackendAdmission): RoutingForm {
  const exercised = freshExercisedOf(ledger);
  return {
    schema_version: 1,
    form: "routing/1",
    admission_hash: admissionHash(ledger),
    level: ledger.level,
    ...(ledger.tier === undefined ? {} : { tier: ledger.tier }),
    backend: { ...ledger.backend },
    showdown_commit: ledger.showdown_commit,
    corpora: ledger.corpora.map((c) => ({ id: c.id, kind: c.kind, ...(c.battles === undefined ? {} : { battles: c.battles }), ...(c.actor_mix === undefined ? {} : { actor_mix: [...c.actor_mix] }) })),
    entities: ledger.entities.map((e) => ({ id: e.id, admitted: e.admitted, exercised: exercised.get(e.id) ?? 0 })),
    unadmitted_pairs: ledger.pairs.filter((p) => !p.admitted).map((p) => [p.a, p.b]),
  };
}

/** The lines of a form (each ends with a newline): the header, an `entity` line each, then a `pairs` line per run of pairs with one first member. */
export function routingFormLines(form: RoutingForm): string {
  const { entities, unadmitted_pairs: pairs, ...header } = form;
  const at = new Map(entities.map((e, i) => [e.id, i]));
  const runs: [number, number[]][] = [];
  for (const [a, b] of pairs) {
    const first = at.get(a) ?? -1;
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === first) last[1].push(at.get(b) ?? -1);
    else runs.push([first, [at.get(b) ?? -1]]);
  }
  const lines = [jcs({ header } as unknown as Json), ...entities.map((e) => jcs({ entity: e } as unknown as Json)), ...runs.map((r) => jcs({ pairs: r } as unknown as Json))];
  return `${lines.join("\n")}\n`;
}

const sortedUnique = (values: readonly string[]): boolean => values.every((v, i) => i === 0 || (values[i - 1] as string) < v);

/** Read the lines back: canonical, in order, with every rule the lines can show, for the pin of the reading checkout. */
export function readRoutingForm(text: string, expected: { showdown_commit: string }): RoutingForm {
  const fail = (message: string): never => {
    throw new AdmissionError(`routing form: ${message}`);
  };
  if (!text.endsWith("\n")) fail("the lines end with a newline");
  const parsed = text
    .slice(0, -1)
    .split("\n")
    .map((line) => {
      let value: unknown;
      try {
        value = JSON.parse(line);
      } catch {
        return fail("a line is not JSON");
      }
      if (value === null || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length !== 1) fail("a line holds one kind of value");
      if (jcs(value as Json) !== line) fail("a line is not canonical (RFC 8785)");
      return value as Record<string, unknown>;
    });
  const first = parsed[0];
  if (first === undefined || !("header" in first)) return fail("the lines start with the header");
  const form = { ...(first.header as object), entities: [] as RoutingEntity[], unadmitted_pairs: [] as [string, string][] } as RoutingForm;
  const runs: [number, number[]][] = [];
  for (const line of parsed.slice(1)) {
    const kind = Object.keys(line)[0] as string;
    if (kind !== "entity" && kind !== "pairs") fail("a line holds one kind of value: entity or pairs after the header");
    if (kind === "pairs") runs.push(line.pairs as [number, number[]]);
    else if (runs.length > 0) fail("the lines hold entities, then pairs");
    else form.entities.push(line.entity as RoutingEntity);
  }
  if (form.schema_version !== 1 || form.form !== "routing/1") fail("an unknown form version");
  if (form.showdown_commit !== expected.showdown_commit) fail("the form is for another pinned engine");
  if (!sortedUnique(form.entities.map((e) => e.id))) fail("entities must be sorted by id and unique");
  if (form.entities.some((e) => typeof e.admitted !== "boolean" || !Number.isSafeInteger(e.exercised) || e.exercised < 0)) fail("an entity row is its id, a flag and a count");
  let previous: [number, number] = [-1, -1];
  for (const run of runs) {
    const [a, bs] = run;
    if (!Array.isArray(bs) || bs.length === 0) fail("a pairs line names a first member and at least one second");
    for (const b of bs) {
      const first = form.entities[a];
      const second = form.entities[b];
      if (first === undefined || second === undefined || !first.admitted || !second.admitted) fail("a pair lists two admitted entities of the form");
      if (!(a < b)) fail("pairs must have a below b");
      if (previous[0] > a || (previous[0] === a && previous[1] >= b)) fail("pairs must be sorted and unique");
      previous = [a, b];
      form.unadmitted_pairs.push([(first as RoutingEntity).id, (second as RoutingEntity).id]);
    }
  }
  return form;
}

/** The form must be exactly what the full ledger gives: its hash is the ledger's and nothing in it differs. */
export function checkRoutingForm(form: RoutingForm, ledger: BackendAdmission): void {
  if (form.admission_hash !== admissionHash(ledger)) throw new AdmissionError("routing form: its admission_hash is not the ledger's");
  if (jcs(form as unknown as Json) !== jcs(routingForm(ledger) as unknown as Json)) throw new AdmissionError("routing form: it is not the one the ledger gives");
}

/** What routing and the shadow weight read of a form. */
export interface RoutingView {
  tier: RoutingForm["tier"];
  admitted: ReadonlySet<string>;
  exercised: ReadonlyMap<string, number>;
  /** `a` to the `b`s after it, for the unadmitted listed pairs. */
  pairs: ReadonlyMap<string, readonly string[]>;
}

export function routingView(form: RoutingForm): RoutingView {
  const pairs = new Map<string, string[]>();
  for (const [a, b] of form.unadmitted_pairs) pairs.set(a, [...(pairs.get(a) ?? []), b]);
  return { tier: form.tier, admitted: new Set(form.entities.filter((e) => e.admitted).map((e) => e.id)), exercised: new Map(form.entities.map((e) => [e.id, e.exercised])), pairs };
}
