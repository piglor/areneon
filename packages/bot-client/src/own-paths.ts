import { existsSync, readdirSync, readlinkSync } from "node:fs";
import { basename, dirname, isAbsolute, join, resolve, sep } from "node:path";

/** The folder that holds what is the person's alone: teams, runs that learned on them, records. */
const PRIVATE_FOLDER = "private-data";
/** Whether `path` has the private folder in it, in any spelling: some drives ignore upper and lower case. */
const isPrivate = (path: string): boolean => path.toLowerCase().split(sep).includes(PRIVATE_FOLDER);
/** How many links one path may lead through, as on Linux. */
const LINKS_MAX = 40;

/** What the link at `path` says, or undefined when there is no link. */
function linkAt(path: string): string | undefined {
  try {
    return readlinkSync(path);
  } catch {
    return undefined;
  }
}

/**
 * Where `path` leads, part by part as the system opens it: a link is followed before the `..` after it, which `realpathSync` does the
 * other way round. The path need not exist. Undefined when it leads through too many links.
 */
function leadsTo(path: string): string | undefined {
  const parts = (isAbsolute(path) ? path : join(process.cwd(), sep) + path).split(sep);
  let at: string = sep;
  let links = 0;
  for (let part = parts.shift(); part !== undefined; part = parts.shift()) {
    if (part === "..") at = dirname(at);
    else if (part !== "" && part !== ".") {
      const next = join(at, part);
      const target = linkAt(next);
      if (target === undefined) at = next;
      else {
        links += 1;
        if (links > LINKS_MAX) return undefined;
        if (isAbsolute(target)) at = sep;
        parts.unshift(...target.split(sep));
      }
    }
  }
  return at;
}

/**
 * Refuses paths below any `private-data` folder outside the person's own session, before anything of them is read. `paths` names each
 * path by its option. A path counts by how it is written and by where it leads. The message names the rule and the option, never the path.
 */
export function assertOwnPaths(paths: Readonly<Record<string, string | undefined>>, ownSession: boolean): void {
  if (ownSession) return;
  for (const [option, path] of Object.entries(paths)) {
    if (path === undefined) continue;
    const full = resolve(path);
    for (const place of [full, leadsTo(path), leadsTo(full)]) {
      if (place === undefined) throw new Error(`--${option} is a link that cannot be followed`);
      if (isPrivate(place)) throw new Error(`--${option} leads into ${PRIVATE_FOLDER}/, which is for your own terminal only`);
    }
  }
}

/** What stands in a run's own folders. A link is listed and never followed: `readdirSync` alone would search the folder it leads to. */
function* entriesOf(folder: string): Generator<{ place: string; link: boolean }> {
  for (const entry of readdirSync(folder, { withFileTypes: true })) {
    const place = join(folder, entry.name);
    yield { place, link: entry.isSymbolicLink() };
    if (entry.isDirectory()) yield* entriesOf(place);
  }
}

/**
 * Refuses a training run that holds anything leading into a `private-data` folder, outside the person's own session: its files are read
 * by name, so a link among them would be followed. A folder without a `run-config.json` is no run and is not searched. A link to another
 * folder counts by where it leads; that folder is not searched.
 */
export function assertOwnRun(option: string, run: string | undefined, ownSession: boolean): void {
  if (ownSession || run === undefined) return;
  // A link and then its parent mean one folder as text and another one for the system, and a run is read both ways.
  for (const folder of new Set([resolve(run), leadsTo(run)])) {
    if (folder === undefined) throw new Error(`--${option} is a link that cannot be followed`);
    if (!existsSync(join(folder, "run-config.json"))) continue;
    let entries: { place: string; link: boolean }[];
    try {
      entries = [...entriesOf(folder)];
    } catch {
      throw new Error(`--${option} cannot be looked through for links into ${PRIVATE_FOLDER}/`);
    }
    for (const { place, link } of entries) {
      const leads = link ? leadsTo(place) : basename(place);
      if (leads === undefined) throw new Error(`--${option} holds a link that cannot be followed`);
      if (isPrivate(leads)) throw new Error(`--${option} holds something that leads into ${PRIVATE_FOLDER}/, which is for your own terminal only`);
    }
  }
}
