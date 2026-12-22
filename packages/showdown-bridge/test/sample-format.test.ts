import { describe, expect, it } from "vitest";
import { sampleFormat } from "../src/sample-format.ts";
import { SAMPLE_FORMAT } from "../src/sample-inputs.ts";

describe("sampleFormat", () => {
  it("is the format of the frozen sample manifest, the one the constant holds", () => {
    expect(sampleFormat()).toBe(SAMPLE_FORMAT);
  });
});
