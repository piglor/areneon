import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, teamFixtures } from "@areneon/showdown-bridge";

const ROOT = fileURLToPath(new URL("../../../..", import.meta.url));
export const FORMAT_ID = ACTIVE_FORMAT;
export const CONFIG_DIR = join(ROOT, "config/teams", FORMAT_ID);
export const DATASET_DIR = teamFixtures(FORMAT_ID).datasetDir("fixtures-v1");
export const REPO = ROOT;
