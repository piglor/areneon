// Identity and determinism (ADR-025 section 5). `BELIEF_FORMAT` names how the filter and the sampler
// compute a value; `beliefIdentityHash` binds a belief to everything it is a function of:
//
//   SHA-256 of the JCS of {prior_hash, belief_config_hash, belief_format, vocabulary_hash,
//                          reader_sha256, version_manifest}
//
// Through `prior_hash` it binds the source and the truncation limits of the usage prior, through
// `vocabulary_hash` the Item Clause and team-size values, through `reader_sha256` the shared reader's file,
// through `belief_format` this package's arithmetic. A new prior month, filter version, belief config,
// reader change or pin bump is a new identity; nothing is edited in place.
//
// `beliefDigest` and `worldsDigest` are the SHA-256 of the canonical JSON of a belief and of a list of
// sampled worlds. The belief holds big integers with a per-slot scale, so its canonical encoding writes
// each bigint as its decimal string; the golden fixture pins both digests.

import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import type { VersionManifest } from "@areneon/schema/types/v1/version-manifest.ts";
import { shownAs } from "./belief.ts";
import { digest } from "./canonical.ts";
import type { SampledWorlds } from "./sampler.ts";
import { BELIEF_FORMAT, type OpponentBelief } from "./types.ts";

export interface BeliefIdentityParts {
  /** SHA-256 of the JCS of the usage prior record. */
  readonly prior_hash: string;
  /** SHA-256 of the JCS of the `BeliefConfig`. */
  readonly belief_config_hash: string;
  /** The team vocabulary's hash. */
  readonly vocabulary_hash: string;
  /** SHA-256 of the shared reader's file (`readerSha256()` of `@areneon/public-state`). */
  readonly reader_sha256: string;
  readonly version_manifest: VersionManifest;
  /**
   * The bridge's `DAMAGE_CHECK_FORMAT`, given only when the belief config enables `damage_evidence` (the belief then reads the
   * engine-backed damage check). Absent keeps today's preimage and every pinned identity.
   */
  readonly damage_check_format?: number;
  /**
   * The bridge's `SPEED_CHECK_FORMAT`, given only when the belief config enables `speed_evidence` (ticket #1133). Absent keeps
   * today's preimage and every pinned identity.
   */
  readonly speed_check_format?: number;
  /**
   * `shownSpeciesHash(prior, shown_species)`: the part of the engine's shown-species table the belief reads for this prior (its
   * hidden formes, #1757), given only when there is one (`shownSpeciesPart`). Absent keeps today's preimage and every pinned
   * identity of a prior that holds no hidden forme.
   */
  readonly shown_species_hash?: string;
}

/**
 * The entries of the shown-species table that change what the belief reads for `prior`: the prior species the engine shows as
 * another species. Their SHA-256 (canonical JSON), or null when the prior holds none (the belief then reads no table entry).
 */
export function shownSpeciesHash(prior: Pick<UsagePrior, "species">, shown: Readonly<Record<string, string>>): string | null {
  const read = Object.fromEntries(prior.species.flatMap((s) => {
    const as = shownAs(shown, s.id);
    return as === undefined || as === s.id ? [] : [[s.id, as]];
  }));
  return Object.keys(read).length === 0 ? null : digest(read);
}

/** The identity part of the shown-species table for `prior`: `{ shown_species_hash }`, or nothing when the prior holds no hidden forme. */
export function shownSpeciesPart(prior: Pick<UsagePrior, "species">, shown: Readonly<Record<string, string>>): { shown_species_hash?: string } {
  const hash = shownSpeciesHash(prior, shown);
  return hash === null ? {} : { shown_species_hash: hash };
}

const HEX64 = /^[0-9a-f]{64}$/;

export function beliefIdentityHash(parts: BeliefIdentityParts): string {
  for (const key of ["prior_hash", "belief_config_hash", "vocabulary_hash", "reader_sha256"] as const) {
    if (!HEX64.test(parts[key])) throw new RangeError(`${key} is a SHA-256 in lower-case hexadecimal`);
  }
  if (parts.shown_species_hash !== undefined && !HEX64.test(parts.shown_species_hash)) throw new RangeError("shown_species_hash is a SHA-256 in lower-case hexadecimal");
  return digest({
    prior_hash: parts.prior_hash,
    belief_config_hash: parts.belief_config_hash,
    belief_format: BELIEF_FORMAT,
    vocabulary_hash: parts.vocabulary_hash,
    reader_sha256: parts.reader_sha256,
    version_manifest: parts.version_manifest,
    ...(parts.damage_check_format === undefined ? {} : { damage_check_format: parts.damage_check_format }),
    ...(parts.speed_check_format === undefined ? {} : { speed_check_format: parts.speed_check_format }),
    ...(parts.shown_species_hash === undefined ? {} : { shown_species_hash: parts.shown_species_hash }),
  });
}

/** SHA-256 of the canonical JSON of a belief (bigints as decimal strings). */
export const beliefDigest = (belief: OpponentBelief): string => digest(belief);

/** SHA-256 of the canonical JSON of the sampled worlds (index, weight, redraws, world). */
export const worldsDigest = (sampled: SampledWorlds): string => digest(sampled);
