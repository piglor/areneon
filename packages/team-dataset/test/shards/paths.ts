import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";

const ROOT = fileURLToPath(new URL("../../../..", import.meta.url));
export const FORMAT_ID = ACTIVE_FORMAT;
export const CONFIG_DIR = join(ROOT, "config/teams", FORMAT_ID);
export const DATASET_DIR = join(ROOT, "fixtures/teams", FORMAT_ID, "datasets/fixtures-v1");
export const REPO = ROOT;
