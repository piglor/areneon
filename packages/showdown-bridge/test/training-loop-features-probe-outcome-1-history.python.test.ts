// The training loop with the candidate feature set probe-outcome/1 with history_facts (ADR-022 slice D3), tiny and on CPU: see support/training-loop-features.ts.
import { trainingLoopFeaturesCase } from "./support/training-loop-features.ts";

trainingLoopFeaturesCase("probe-outcome/1 with history_facts", "probe-outcome/1", true);
