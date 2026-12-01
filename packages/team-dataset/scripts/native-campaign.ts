// The native battle campaign (#1533 part d, ADR-031 milestone M-A): see `src/native-campaign-cli.ts` and docs/architecture/native-battle.md.
import { fileURLToPath } from "node:url";
import { CampaignUsageError, runCampaign } from "../src/native-campaign-cli.ts";

try {
  const out = await runCampaign(process.argv.slice(2), fileURLToPath(new URL("../../..", import.meta.url)), (line) => console.error(line));
  console.log(JSON.stringify(out));
} catch (error) {
  console.error(`native-campaign: ${(error as Error).message}`);
  process.exit(error instanceof CampaignUsageError ? 2 : 1);
}
