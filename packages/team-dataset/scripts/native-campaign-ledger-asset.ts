// Moves the full native-battle ledger between the repository and a Release asset: see `src/native-campaign-ledger-asset-cli.ts`.
import { PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { LedgerAssetUsageError, runLedgerAsset } from "../src/native-campaign-ledger-asset-cli.ts";

try {
  console.log(JSON.stringify(await runLedgerAsset(process.argv.slice(2), { showdown_commit: PINNED_SHOWDOWN_COMMIT })));
} catch (error) {
  console.error(`native-campaign-ledger-asset: ${(error as Error).message}`);
  process.exit(error instanceof LedgerAssetUsageError ? 2 : 1);
}
