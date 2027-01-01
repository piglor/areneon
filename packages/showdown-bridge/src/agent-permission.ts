// The owner's recorded permission for AI agents. `private-data/agent-permission.json` of this checkout names what the owner has allowed, one word
// each. A guard that is asked with one of these words lets an agent's session pass; every other one refuses it as before. Only
// `ml/areneon_ml/private/allow_agents.py` writes the file: in the owner's own terminal, or for an agent that the owner has told to. The owner
// deletes it to take the permission back.
// It counts only as a private file of the invoking user and in exactly the form that is written; anything else is no permission.
// The Python twin is `ml/areneon_ml/private/agent_permission.py`; `fixtures/private-guard/agent-permission.json` holds the cases both are tested on.
// Node built-ins only.

import { closeSync, constants, fstatSync, lstatSync, openSync, readFileSync, type Stats } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

export const AGENT_PERMISSION_FILE = "agent-permission.json";
export const AGENT_PERMISSION_DIR = fileURLToPath(new URL("../../../private-data", import.meta.url));
/** Read the owner's own teams and start commands and runs on them, on this computer. */
export const OWN_TEAMS = "own_teams";

const FORM = /^\{"allows":\[("[a-z_]+"(?:,"[a-z_]+")*)\],"format":"agent-permission\/1"\}\n$/;
const MOST = 1024;
/** Set by the tests, for every process they start: the checkout's own file then counts for nothing. It can only take a permission away. */
export const IGNORE_AGENT_PERMISSION = "ARENEON_IGNORE_AGENT_PERMISSION";

/** Whether the owner's permission is there and names `word`. `directory` and `uid` are seams for tests. */
export function agentPermits(word: string, directory?: string, uid = process.getuid?.()): boolean {
  if (directory === undefined && process.env[IGNORE_AGENT_PERMISSION]) return false;
  const place = directory ?? AGENT_PERMISSION_DIR;
  const isPrivate = (info: Stats): boolean => info.uid === uid && (info.mode & 0o077) === 0;
  let fd: number | undefined;
  try {
    const about = lstatSync(place);
    if (!about.isDirectory() || !isPrivate(about)) return false;
    fd = openSync(join(place, AGENT_PERMISSION_FILE), constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
    const info = fstatSync(fd);
    if (!info.isFile() || !isPrivate(info) || info.size > MOST) return false;
    return FORM.exec(readFileSync(fd, "utf8"))?.[1]?.split(",").includes(`"${word}"`) ?? false;
  } catch {
    return false;
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
}
