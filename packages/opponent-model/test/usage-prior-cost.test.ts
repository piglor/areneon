// The belief under the committed Smogon usage prior (#1241). Under it the lists are long and the residuals cover the whole
// vocabulary, so the numbers the belief multiplies are thousands of bits long, and the cost was dominated by gcds of such
// numbers (a belief took 9 to 35 s on the four requests below; now about a second). The digests were taken from the computation
// BEFORE the change (Euclid gcd, a reduction per cell): the cost work may not move a byte of a belief. The time gate is
// loose (a shared CI machine) and only catches a return to the old cost.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import { describe, expect, it } from "vitest";
import { beliefDigest } from "../src/index.ts";
import { beliefAt, games, points } from "./corpus-mc.ts";
import { ROOT, realVocabulary } from "./real-mc.ts";

const prior = JSON.parse(readFileSync(join(ROOT, "config", "opponent-model", realVocabulary.format_id, "usage-prior.2026-09-1630.v2.27c735b6.json"), "utf8")) as UsagePrior;

/**
 * game, seat, request, belief digest. The digests of the cost change were taken before it; belief/5 (#1132) and belief/6 (#1133) moved them by the
 * format string and the new `damage` and `speed` blocks alone: the belief with those put back (`format` belief/4, no `damage`, no `speed`) digests to the
 * old values (d025959a..., 9fe9ac4f..., 53533000..., b4038298...). belief/7 (the held facts) moved the last three by the format string alone; in the
 * first, a Mega form's ability that a reflected move showed now counts as shown (belief/6 read it from the `-ability` line alone). belief/8 (held-facts/2) moved all four by the format string alone.
 */
const CASES: readonly (readonly [string, "p1" | "p2", number, string])[] = [
  ["random/b00", "p1", 18, "0686a2b823bb44f8a4baa740fc171e7b828a02f4990cbc96bfb5282df5198062"],
  ["baton-pass-volatiles", "p2", 14, "5c2ac39a86497058fc8da6b96893845ff4ab969c22cf3c7d1281bedfda8d1552"],
  ["transform", "p2", 23, "2f0cdd83366bfc96f2e2e17fcf877202185fb7e43a544cc6526d58ab65a8062d"],
  ["revival", "p1", 18, "45216e50c2e671929eec862cfd95970b9f4112696bef8118f3d6711d080e7b3a"],
];

describe("the belief under the usage prior on its slowest committed requests", () => {
  it.each(CASES)("%s %s request %i keeps its digest and stays fast", { timeout: 120_000 }, (game, seat, request, digest) => {
    const point = points(games().find((g) => g.id === game)!).find((p) => p.seat === seat && p.request === request)!;
    const t0 = performance.now();
    const b = beliefAt(point, prior);
    const ms = performance.now() - t0;
    expect(beliefDigest(b)).toBe(digest);
    // 8 s: the old cost was 9 to 35 s on this machine and the new one is about 1 s.
    expect(ms).toBeLessThan(8000);
  });
});
