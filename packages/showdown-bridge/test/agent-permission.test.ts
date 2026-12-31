import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, expect, it } from "vitest";
import { AGENT_PERMISSION_DIR, AGENT_PERMISSION_FILE, agentPermits, IGNORE_AGENT_PERMISSION, OWN_TEAMS } from "../src/agent-permission.ts";
import { assertGuardedChild, assertOwnerSession, type OwnerSession, OwnerSessionError } from "../src/owner-session.ts";

interface Case {
  name: string;
  text: string;
  word: string;
  permits: boolean;
  mode?: string;
  directory_mode?: string;
  link?: "file" | "directory";
}
const REPO = fileURLToPath(new URL("../../..", import.meta.url));
const { cases } = JSON.parse(readFileSync(join(REPO, "fixtures/private-guard/agent-permission.json"), "utf8")) as { cases: Case[] };
const scratch = mkdtempSync(join(tmpdir(), "agent-permission-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

let made = 0;
/** The case on disk; the directory to look in. */
function place({ text, mode = "600", directory_mode = "700", link }: Case): string {
  const base = join(scratch, String(made++));
  const directory = join(base, "private-data");
  mkdirSync(directory, { recursive: true });
  const file = join(directory, AGENT_PERMISSION_FILE);
  const target = link === "file" ? join(base, "elsewhere") : file;
  writeFileSync(target, text);
  chmodSync(target, Number.parseInt(mode, 8));
  if (target !== file) symlinkSync(target, file);
  chmodSync(directory, Number.parseInt(directory_mode, 8));
  if (link !== "directory") return directory;
  symlinkSync(directory, join(base, "link"));
  return join(base, "link");
}
const AGENT = { CLAUDECODE: "1" };
/** An agent's session without a terminal, whose owner has allowed these words. */
const agent = (...words: string[]): OwnerSession => ({
  env: AGENT,
  isTerminal: { stdin: false, stdout: false, stderr: false },
  openTerminal: () => {
    throw new OwnerSessionError("no_controlling_terminal");
  },
  permits: (word) => words.includes(word),
});

describe("the owner's permission file", () => {
  it.each(cases)("$name: $permits", (one) => {
    expect(agentPermits(one.word, place(one))).toBe(one.permits);
  });

  it("is no permission when it is not there, is no file or belongs to another user", () => {
    expect(agentPermits(OWN_TEAMS, join(scratch, "none"))).toBe(false);
    const directory = join(scratch, "empty");
    mkdirSync(directory, { mode: 0o700 });
    expect(agentPermits(OWN_TEAMS, directory)).toBe(false);
    mkdirSync(join(directory, AGENT_PERMISSION_FILE), { mode: 0o700 });
    expect(agentPermits(OWN_TEAMS, directory)).toBe(false);
    expect(agentPermits(OWN_TEAMS, place(cases[0] as Case), -1)).toBe(false);
  });

  it("counts for the checkout it lies in, which no test looks at", () => {
    expect(process.env[IGNORE_AGENT_PERMISSION]).toBe("1");
    expect(agentPermits(OWN_TEAMS)).toBe(false);
    expect(AGENT_PERMISSION_DIR).toBe(join(REPO, "private-data"));
  });
});

describe("the guards", () => {
  it("let an agent pass only where the command accepts a word that was allowed", () => {
    expect(() => assertOwnerSession(agent(OWN_TEAMS), OWN_TEAMS)).not.toThrow();
    expect(() => assertOwnerSession(agent(OWN_TEAMS))).toThrow(OwnerSessionError);
    expect(() => assertOwnerSession(agent("another_word"), OWN_TEAMS)).toThrow(OwnerSessionError);
    expect(() => assertOwnerSession(agent(), OWN_TEAMS)).toThrow(OwnerSessionError);
  });

  it("still ask everybody else for a terminal", () => {
    expect(() => assertOwnerSession({ ...agent(OWN_TEAMS), env: {} }, OWN_TEAMS)).toThrow(/must all be a terminal/);
  });

  it("ask the same of a child", () => {
    const yes = () => true;
    expect(() => assertGuardedChild(AGENT, OWN_TEAMS, yes)).not.toThrow();
    expect(() => assertGuardedChild(AGENT, undefined, yes)).toThrow(OwnerSessionError);
    expect(() => assertGuardedChild(AGENT, OWN_TEAMS, () => false)).toThrow(OwnerSessionError);
  });
});
