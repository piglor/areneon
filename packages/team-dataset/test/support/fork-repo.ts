// A stand-in fork checkout for the campaign tests: a git repository of the files a test wrote.
import { execFileSync } from "node:child_process";

/**
 * Make `dir` a git repository with one commit of all its files, and give the commit. The campaign draws its battles from the fork's
 * commit, so the commit must be the same in every run: author, message, time and signing are fixed, and only the files decide it.
 */
export function commitFork(dir: string): string {
  const when = "2026-01-01T00:00:00Z";
  const env = { ...process.env, GIT_AUTHOR_DATE: when, GIT_COMMITTER_DATE: when };
  const git = (...args: string[]): string => execFileSync("git", ["-C", dir, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", ...args], { encoding: "utf8", env }).trim();
  git("init", "-q");
  git("add", ".");
  git("commit", "-q", "-m", "x");
  return git("rev-parse", "HEAD");
}
