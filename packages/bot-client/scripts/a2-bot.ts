// The A2 sparring bot on the pinned local server (ADR-005): see `runCli` in src/cli.ts.
//   pnpm play [--challenger NAME] [--team PASTE] [--run-dir DIR]
// Pure wiring: the real engine, launcher, bot, signals and files.
import { randomBytes } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { createRuntimeCopy, launch } from "@areneon/local-server";
import { ACTIVE_FORMAT, agentRefusalCode, assertOwnerSession, loadEngine, loadRulesSnapshot } from "@areneon/showdown-bridge";
import { runCli } from "../src/cli.ts";
import { newestRun } from "../src/newest-run.ts";
import { openPolicyStep } from "../src/policy-step.ts";
import { runA2Bot } from "../src/session.ts";
import { mainCheckout, madeUpTeams, teamInput } from "../src/team-menu.ts";

const REPO = fileURLToPath(new URL("../../../", import.meta.url));
const engine = loadEngine();
const atTerminal = process.stdin.isTTY && process.stdout.isTTY;
/** The owner's own team files, for the owner's own terminal only. */
let folder: string | undefined;
try {
  assertOwnerSession();
  folder = join(mainCheckout(REPO), "private-data", "bot-teams");
} catch {
  // An agent's session, or no terminal: the menu, if there is one, has the made-up teams only.
}
const code = await runCli(process.argv.slice(2), {
  engine,
  snapshot: loadRulesSnapshot(engine.commit),
  readFile: (path) => readFileSync(path, "utf8"),
  createRuntimeCopy,
  launch,
  runBot: runA2Bot,
  openPolicy: (options) => openPolicyStep({ ...options, python: join(REPO, ".venv", "bin", "python") }),
  newestRun: (format, privateRun) => newestRun(REPO, format, privateRun),
  agentSession: agentRefusalCode(process.env) !== null,
  menu: atTerminal ? (format) => ({ input: teamInput(process.stdin), madeUp: madeUpTeams(engine, format), ...(folder === undefined ? {} : { folder }) }) : undefined,
  defaultTeam: join(REPO, "fixtures", "teams", ACTIVE_FORMAT, "legal-synthetic.txt"),
  sessionKey: () => randomBytes(16).toString("hex"),
  onSignal(handler) {
    const signals = ["SIGINT", "SIGTERM"] as const;
    for (const name of signals) process.on(name, handler);
    return () => {
      for (const name of signals) process.off(name, handler);
    };
  },
  makeDir: (dir, mode) => void mkdirSync(dir, { recursive: true, mode }),
  writeFile: (path, data, mode) => writeFileSync(path, data, { mode, flag: "wx" }),
  repoRoot: REPO,
  privateDataDir: join(REPO, "private-data"),
  defaultOutDir: join(REPO, "private-data", "a2"),
  now: () => Date.now(),
  stdout: (line) => process.stdout.write(`${line}\n`),
  stderr: (line) => process.stderr.write(`${line}\n`),
});
process.exit(code);
