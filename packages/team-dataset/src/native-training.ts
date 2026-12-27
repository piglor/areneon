// What the owner's own commands need of the native engine, in an entry point of its own (`@areneon/team-dataset/native-training`): whatever imports
// the package's index does not reach the engine. The isolation tests of the native engine's package name every file that imports this one.
export { comparisonMain, type ComparisonPorts } from "./engine-comparison-command.ts";
export { nativeGenerationRunner } from "./native-run.ts";
