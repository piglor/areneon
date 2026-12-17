// The fresh battles of the native observation sweeps (ADR-033 section 3, #1591):
//   node packages/team-dataset/scripts/native-observation-fresh.ts --commit <40 hex> --battles N --out DIR --regressions DIR
// Plays N seeded battles on the fixtures' dev teams (seeds from the commit) and replays every recipe of the regression corpus,
// writing one battle file per battle to DIR (`<seed hex>.json`) and its recipe to DIR/recipes/. Exit 0 when every battle was
// played, 1 when a battle itself failed (its recipe is still written, and recipes/_failures.json names it), 2 on a usage error.
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadEngine } from "@areneon/showdown-bridge";
import { armPool } from "../src/native-engine-arm-cli.ts";
import { FreshUsageError, freshRecipes, parseFreshArgs, playRecipe, type Recipe, seedHex } from "../src/native-observation-fresh.ts";

const FORMAT = ACTIVE_FORMAT;

let args;
try {
  args = parseFreshArgs(process.argv.slice(2));
} catch (error) {
  if (!(error instanceof FreshUsageError)) throw error;
  console.error(`native-observation-fresh: ${error.message}`);
  process.exit(2);
}
const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const recipes: Recipe[] = freshRecipes(armPool(engine), args.commit, args.battles);
const committed = existsSync(args.regressions)
  ? readdirSync(args.regressions, { withFileTypes: true })
      .filter((entry) => entry.isFile() && entry.name.endsWith(".json"))
      .map((entry) => entry.name)
      .sort()
  : [];
for (const name of committed) recipes.push(JSON.parse(readFileSync(join(args.regressions, name), "utf8")) as Recipe);
mkdirSync(join(args.out, "recipes"), { recursive: true });
const failures: { seed: string; kind: string; message: string }[] = [];
for (const recipe of recipes) {
  const id = seedHex(recipe);
  const played = await playRecipe(engine, FORMAT, recipe);
  writeFileSync(join(args.out, "recipes", `${id}.json`), `${JSON.stringify(recipe, null, 2)}\n`);
  if (played.kind === "played") {
    writeFileSync(join(args.out, `${id}.json`), `${JSON.stringify(played.file)}\n`);
  } else {
    failures.push({ seed: recipe.seed, ...played.failure });
    console.error(`native-observation-fresh: ${id} ${played.failure.kind}: ${played.failure.message}`);
  }
}
writeFileSync(join(args.out, "recipes", "_failures.json"), `${JSON.stringify(failures, null, 2)}\n`);
console.log(`native-observation-fresh: ${recipes.length - failures.length} of ${recipes.length} battles played (${committed.length} from the regression corpus)`);
process.exit(failures.length === 0 ? 0 : 1);
