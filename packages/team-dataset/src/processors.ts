// The processors of a machine, divided between processes that run beside each other.
import { readFileSync } from "node:fs";

/** The numbers of a processor list as Linux writes it: `0-3,8`. */
export const processorList = (text: string): number[] =>
  text.trim().split(",").filter((part) => part !== "").flatMap((part) => {
    const [first, last = first] = part.split("-").map(Number) as [number, number?];
    return Array.from({ length: last - first + 1 }, (_, at) => first + at);
  });

/** The processors this process may run on; none where the system does not say. */
export function allowedProcessors(status = "/proc/self/status"): number[] {
  try {
    return processorList(/^Cpus_allowed_list:\s*(.+)$/m.exec(readFileSync(status, "utf8"))?.[1] ?? "");
  } catch {
    return [];
  }
}

/** The processors that share a core with this one, itself included. */
export function siblingsOf(processor: number, root = "/sys/devices/system/cpu"): number[] {
  try {
    return processorList(readFileSync(`${root}/cpu${processor}/topology/thread_siblings_list`, "utf8"));
  } catch {
    return [processor];
  }
}

/** As many processors for each part, never two parts on one core when the cores can be divided; undefined when there is less than one for each. */
export function splitProcessors(allowed: readonly number[], parts: number, siblings: (processor: number) => number[] = siblingsOf): number[][] | undefined {
  const each = Math.floor(allowed.length / parts);
  if (each === 0) return undefined;
  const cores = new Map<number, number[]>();
  for (const processor of [...allowed].sort((a, b) => a - b)) {
    const core = Math.min(processor, ...siblings(processor));
    cores.set(core, [...(cores.get(core) ?? []), processor]);
  }
  const line = [...cores.values()].flat();
  return Array.from({ length: parts }, (_, part) => line.slice(part * each, (part + 1) * each).sort((a, b) => a - b));
}
