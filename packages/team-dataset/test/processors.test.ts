import { describe, expect, it } from "vitest";
import { allowedProcessors, processorList, siblingsOf, splitProcessors } from "../src/processors.ts";

describe("the processors of a machine", () => {
  it("are read as the system lists them", () => {
    expect(processorList("0-3,8,10-11\n")).toEqual([0, 1, 2, 3, 8, 10, 11]);
    expect(processorList("\n")).toEqual([]);
    expect(allowedProcessors().length).toBeGreaterThan(0);
    expect(allowedProcessors("/nonexistent")).toEqual([]);
    expect(allowedProcessors("/dev/null")).toEqual([]);
    expect(siblingsOf(allowedProcessors()[0] as number)).toContain(allowedProcessors()[0]);
    expect(siblingsOf(3, "/nonexistent")).toEqual([3]);
  });

  it("are divided evenly, and a core stays whole", () => {
    const pairs = (processor: number): number[] => [processor % 4, (processor % 4) + 4];
    expect(splitProcessors([0, 1, 2, 3, 4, 5, 6, 7], 2, pairs)).toEqual([[0, 1, 4, 5], [2, 3, 6, 7]]);
    expect(splitProcessors([7, 5, 6], 3, (one) => [one])).toEqual([[5], [6], [7]]);
    expect(splitProcessors([0, 1, 2, 3, 4], 2, (one) => [one])).toEqual([[0, 1], [2, 3]]);
    expect(splitProcessors([0], 2)).toBeUndefined();
  });
});
