// A process whose close never ends: only the backstop of `closeOnSignals` can end it. Not a test.
import { closeOnSignals } from "../src/generation-cli.ts";

closeOnSignals(() => new Promise<void>(() => undefined), 300);
process.stdout.write("ready\n");
setInterval(() => undefined, 1000);
