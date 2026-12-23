// Shared pieces of the gap study (pairs of effects no comparison has held). Local study only.
import { fileURLToPath } from "node:url"; const ROOT=fileURLToPath(new URL("..",import.meta.url)); export const P=ROOT+"packages/"; export const NEW=process.env.FORK_COMMIT;
export const S=await import(P+"showdown-bridge/src/index.ts"), D=await import(P+"differential/src/index.ts"), N=await import(P+"team-dataset/src/differential-native.ts"), FR=await import(P+"team-dataset/src/differential-native-fresh.ts"), K=await import(P+"team-dataset/src/native-probe-classes.ts"), KE=await import(P+"team-dataset/src/differential-kernel.ts"); const DB=await import(P+"team-dataset/src/differential-battle.ts");
export const engine=S.loadEngine(), F=S.ACTIVE_FORMAT, facts=S.queryFacts(engine);
export const harness=(root,commit)=>N.nativeHarness(engine,commit,{bin:root+"/target/release/ninjask-probe",dex:`${root}/data/format/${F}.json`});
export const MOD=ROOT+".tmp/ninjask";
export const isEffect=x=>!x.startsWith("species:")&&!x.startsWith("kind:");
/** Pairs without a species and without the query kind, of a sorted entity list. */
export const pairsOf=(e)=>{const f=[...new Set(e)].filter(isEffect).sort(),o=[]; for(let i=0;i<f.length;i++)for(let j=i+1;j<f.length;j++)o.push(f[i]+"|"+f[j]); return o};
export const typeOf=k=>k.split("|").map(x=>x.split(":")[0]).sort().join(" x ");
