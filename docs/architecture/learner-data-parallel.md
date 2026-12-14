# Data-parallel learner on a rented multi-GPU box (design note, no implementation)

Status: design only. It answers one question: how does the PPO learner (`ml/areneon_ml/learner/trainer.py`, ADR-010 section 1, 4 and 5) use K GPUs of one rented box without giving up the determinism and identity rules (ADR-010, ADR-032, `docs/agents/invariants.md`)? Nothing here is built; section 7 lists the proof the build must pass before any of it runs on a rented machine.

## 1. What is parallelised, and what is not

One generation's learner work is, in order:

1. read and encode the stream (the load phase, CPU worker processes, `loop/driver.py`; not part of `Learner.train`);
2. `_table`: per role, the frozen no-gradient passes (old log-probabilities and values, the anchor's log-probabilities, the uniform-KL pass, the teacher draw's cross-entropy);
3. `_epochs` or `_train_joint`: `ppo.epochs` epochs of shuffled minibatches, each an optimiser step (forward, loss, backward, clip, Adam);
4. the report, the checkpoint and the learner-state write, and the seal.

Data parallelism applies to 2 and 3. It does not apply to 1 (CPU bound; its own `--load-processes` knob), to the optimiser arithmetic (replicated, see 4) or to 4 (rank 0 writes; the others verify, see 5). Play (the native wave, ADR-032) is a separate pipeline and is untouched: the learner's K GPUs are idle during play, which is a throughput cost of the generation loop, not of this design (see 6).

## 2. Scheme: a K-independent gradient

The minibatch index (256 decisions in the l1 config) is cut into chunks of `C` decisions, `C` being the existing micro-batch (`--learner-micro-batch`, 64 on the l1 run), so a minibatch has `n = ceil(256 / C)` chunks in minibatch order. `_accumulate` already computes, per chunk, the gradient of the chunk's loss scaled by its share of the minibatch (each mean term scaled by the chunk's share of its own set: decisions, label steps, teacher steps, move-reveal targets, zero-avoiding decisions, opponent-head targets). Their sum is the minibatch gradient.

Data parallelism assigns chunk `j` of every minibatch to rank `j mod K`. Each rank runs `_minibatch_loss` and the backward of its chunks exactly as `_accumulate` does, but keeps each chunk's gradient in its own flat fp32 buffer instead of adding it into `.grad`. The reduction is then a gather of the `n` chunk buffers and a left fold in chunk order `0, 1, ..., n-1`, the order `_accumulate`'s sequential `.grad +=` uses on one device:

    g = (((g_0 + g_1) + g_2) + ... ) + g_{n-1}

Every rank performs the same fold on the same gathered buffers, so every rank holds the identical bits and runs the identical clip and Adam step. The result does not depend on K (nor on the fabric, the NCCL algorithm, the ring order or the rank that owned a chunk): it is the single-device micro-batched step with `C`, and `K` is operational exactly as `--learner-micro-batch` already is. This is the rule that makes the all-reduce order deterministic: not a property of the collective, but a fold order fixed by the chunk index, with the collective used only to move bytes (`all_gather` or, equivalently, point-to-point copies).

Why not a plain `all_reduce(SUM)`: the sum's association is then the library's (ring or tree, per message size and topology), different for different K, and not promised stable across NCCL versions. Using it would make the weights a function of K and of the box, so a 4-GPU run could not be replayed on 8, nor on one GPU. Two weaker tiers exist and are named so the owner can choose:

| Tier | Reduction | Bit-identical to | Cost |
| --- | --- | --- | --- |
| A (reference, recommended) | gather chunk buffers, fold in chunk order | the one-device micro-batched step, for every K | `n` x gradient bytes moved per step |
| B (fast) | NCCL `all_reduce` per rank-local sum, `NCCL_ALGO` and `NCCL_PROTO` pinned | itself on the same box, same K, same NCCL (checked by a twice-run test); not across K | 1 x gradient bytes, ring |

Tier B changes the weights relative to a one-GPU run and therefore needs K and the NCCL build in the run record; tier A needs nothing new. The first implementation builds A and only adds B if the measured step shows the gather is the limit (section 6).

Parameter and gradient size: the l1 learner state is 199 MB of fp32 tensors (about 50 M parameters over both roles). With `C = 64`, `n = 4`: a step moves up to 4 x 100 MB per role on the Battle trunk. Over NVLink that is well below a millisecond per GB-scale transfer budget; over PCIe 4.0 x16 (about 25 GB/s) it is on the order of 20 to 30 ms per step, which is small beside a step that takes about 0.3 s (section 6). Boxes without NVLink should use `C` such that `n` stays at 4 or 8.

Under `shared_trunk` (the l1 config) the joint step sums the Battle and Preview chunk gradients into one `.grad` of the union and clips over the union (`_train_joint`). The fold order is extended with the role order of `_train_joint` (Battle chunks `0..n-1`, then Preview chunks), the same order its sequential accumulation uses.

## 3. The no-gradient passes

`_score`, `_anchor_scores`, `_uniform_frozen`, `_imitation_eval` and `_label_kl` are embarrassingly parallel and have no reduction order problem if their outputs are concatenated rather than summed: rank `r` scores the pass chunks `r, r + K, ...` (a pass chunk is `min(minibatch, C)` decisions, as today), the ranks `all_gather` the per-chunk log-probabilities and values, and every rank concatenates them in chunk order. The result is the tensor the single device builds (a forward pass of a batch is computed per chunk independently of the other chunks). The scalar sums these passes also produce (`_imitation_eval`'s cross-entropy total, `_label_kl`, `_uniform_frozen`'s counters) are summed per chunk in chunk order on every rank after the gather, never by a collective. The first-generation setting (a run with `preview_bootstrap_micro`) takes its Battle values the same way.

## 4. What every rank holds and does

- Every rank holds the whole generation's trajectories (CPU), the networks, the anchors, one Adam per role and the learner generator. Adam is replicated: the update is a few element-wise passes, cheaper than the gather it would take to shard it, and replication keeps every rank's state identical so the checkpoint can come from any rank. (Sharding the optimiser state, ZeRO style, is not needed at 50 M parameters.)
- The minibatch permutation is drawn from the learner generator (`torch.randperm(..., generator=self.generator)`), once per epoch per role, on every rank from the same state: the ranks never exchange a permutation, they each compute it. The same holds for `DrawStream` (the teacher draw, seeded by `learner_seed` and the generation) and `_label_chunks` and `_teacher_chunks`: all are pure functions of the config and the generation counter. The generator state is part of the learner state and is restored on a resume as today.
- The device-resident store of #1689 (`--learner-resident-mb`, `ResidentQueries`) is the natural data path: each rank holds the whole role's decisions on its own GPU (9.5 k decisions are a few hundred MB), so no rank needs rows from another and the permutation needs no data movement.
- `target_kl` is checked per complete epoch on the epoch's mean `approx_kl`. The per-chunk `approx_kl` terms are gathered and summed in chunk order (they are already share-weighted in `_accumulate`), so every rank takes the same stop decision on the same float. A rank that disagreed would hang the next collective; the check is therefore a collective-free pure function of gathered values.

## 5. Identity, determinism and privacy rules

- **ADR-010 and the learner state.** `learner_state_hash` is the SHA-256 of `JCS({tensors_sha256, sidecar})` (`learner/state.py`); the checkpoint id is the hash of the checkpoint bytes. With tier A none of these definitions changes and no `*_FORMAT` constant is bumped: the same inputs give the same bytes whatever K, so a data-parallel run is a faster way to produce the run the single GPU would have produced. K, C and the budget stay operational flags, recorded in `metrics/g*.json` (a new optional integer `learner_world_size`, "absent keeps every byte", as `learner_micro_batch` is). Tier B would add `learner_world_size` and the NCCL version to the learner-state sidecar as optional integers (a minor change within the contract, ADR-008 profile) and is the only tier that moves an identity, so it is a new record version, never an edit of a record a run has used.
- **ADR-010 determinism.** The learner already enables deterministic algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8` (`configure_learner`); each rank does the same, and sets the same seed for any torch generator it owns. No wall clock, no `Math.random` equivalent. ADR-032 section 4 records the basis: cuBLAS is bit-reproducible run to run for one toolkit version on GPUs of the same architecture and SM count when the workspace is fixed and a stream is not shared, so the K GPUs of the box must be one model (a mixed box is refused at start) and each rank uses one compute stream (NCCL copies run on their own stream and move bytes only, never sum in tier A). A CUDA run is not claimed bit-reproducible across machines, drivers or torch builds (`ml/gpu-env/README.md`); the claim here is narrower and testable: the data-parallel step equals the one-device micro-batched step on the same box and software (section 7), and on the CPU twin it equals it exactly.
- **ADR-032.** The native play path (wave, batched inference, ring) and its policy-id and checkpoint identity are untouched: a data-parallel generation hands the next play phase the same checkpoint bytes. The learner's K processes never touch the engine; the engine stays the only legality and mechanics authority.
- **Player perspective and privacy.** Every rank reads the same player-perspective trajectories the single learner reads: nothing omniscient, no opponent hidden state and no battle seed ever enters a rank's input. No tensor of one rank's decisions is sent anywhere except to the other ranks of the same box, over the box's interconnect, and the gather carries gradients and log-probabilities only. A private-team run (ADR-015) does not use a rented box at all: the existing rule that private teams never reach a cloud worker holds; data parallelism does not relax it. The rented box receives only the public generation inputs and returns checkpoints under the local-weights rule (`no-publishing-trained-model`).
- **Fail closed.** A rank count that does not match the plan, a rank whose post-step weight hash differs from rank 0's, a missing chunk buffer or a changed chunk order raise a typed learner error and stop the run. The check is cheap: after each epoch every rank hashes its networks' state and the ranks compare the 32-byte digests; a mismatch means a non-deterministic kernel or a lost update and is the data-parallel canary.

## 6. What has to change in the learner

| Area | Change |
| --- | --- |
| `Learner.__init__` | optional `rank`, `world_size` and a process group handle (operational, like `micro_batch`); rank 0 is the writer |
| `_accumulate` and `_minibatch_loss` | run only the chunks of this rank, return per-chunk flat gradients (the `shares` machinery is reused unchanged) instead of accumulating into `.grad`; a `_fold` writes the folded gradient into `.grad` on every rank before `clip_grad_norm_` |
| `_epochs`, `_train_joint` | the loop over minibatches is unchanged (every rank walks the same index); the per-minibatch scalars (`approx_kl`, the loss tallies) are gathered per chunk and summed in chunk order |
| `_score`, `_anchor_scores`, `_uniform_frozen`, `_imitation_eval`, `_label_kl` | each rank computes its pass chunks, `all_gather`, concatenate in chunk order (section 3) |
| `loop/driver.py` | after the load phase, fork the K rank processes (the encoded trajectories are inherited copy-on-write, no serialisation); the checkpoint, learner-state and train-report writes and the seal run on rank 0; the other ranks check their weight hash against it |
| `ResidentQueries` | already per device; each rank builds its own from the same trajectories |
| `metrics` | `learner_world_size` and the gather time as an optional phase field |
| Tests | the proofs of section 7 |

Process model: one process per GPU, `torch.distributed` with NCCL on the box and Gloo for the CPU twin, launched by the driver (not `torchrun`, so the generation loop keeps one parent). The collective used is `all_gather` on flat fp32 buffers; `all_reduce` is not used in tier A.

### Expected scaling

Basis: the measured split of the l1 g300 train phase (section 8), after the two operational cuts of #1689 (teacher draw fetched by 4 workers, 37.6 s). Of that:

| part | s | scales with K |
| --- | --- | --- |
| minibatch backward 9.4, forward 4.0, loss and glue 3.8, collate and copy 4.3 | 21.5 | up to `n` (chunks per minibatch) |
| frozen scoring passes (policy, anchor) and the teacher's CE pass | about 10 | K (hundreds of pass chunks) |
| teacher fetch (4 workers per rank) | about 4.6 | K (each rank fetches its chunks' steps) |
| report, optimiser step, clip, Python between steps (replicated) | about 1.2 | does not |
| gradient gather, 68 steps | 0.1 (NVLink) to 1.6 (PCIe 4.0 x16) at `K = 4`, `C = 64`, 200 MB of gradient | grows with the remote chunks |

The speed-up of the minibatch part is `n / ceil(n / K)` (4 chunks at `C = 64`, 8 at `C = 32`), not `K`. Estimate, to be replaced by the measurement of section 7 item 6 and not a claim:

| K | train phase | speed-up of the phase |
| --- | --- | --- |
| 1 | 37.6 s | 1.0 |
| 2 | about 20 s | 1.9 |
| 4 (`C = 64`) | about 11.5 s (PCIe) to 10 s (NVLink) | 3.3 to 3.7 |
| 8 (`C = 32`) | about 8.5 s | 4.4, with each chunk's kernels half as wide (lower GPU efficiency not modelled) |

The replicated 1.2 s and the gather bound the phase near a 20x speed-up in theory; the chunk count bounds it first.

What it buys a generation is smaller than it looks. The l1 g300 generation took about 450 s (play 313, load 48, train 78, write 6.2, seal 0.8). Train is 17% of it; a 3.5x faster train phase makes the generation about 1.14x faster, and the load phase (48 s, CPU, outside the learner) is then the larger part. Data parallelism pays when the learner is the bottleneck, that is when play is fast enough (the native wave, ADR-032) or the model is larger than the l1 one; the order of work for a rented box is therefore (1) the cuts of #1689 on one GPU, (2) the load phase, (3) this design.

## 7. Proof the build must pass (before any rented run)

1. **CPU twin, Gloo, K in {2, 3, 4}.** For every learner option of `tests/ml/learner/test_micro_batch.py`'s `CASES`: the K-rank step's gradients, report and weights equal the single-process micro-batched run's bit for bit (`torch.equal`), with deterministic algorithms on. This is the same suite `test_resident.py` (#1689) runs for the device-resident store.
2. **Negative control.** The same test with the fold order reversed, or with `all_reduce(SUM)` at K = 3, must fail: it shows the test can see an association change.
3. **K-independence.** K = 1, 2, 4 give the same checkpoint id.
4. **GPU, same box.** One generation twice with K = 4: identical checkpoint ids; K = 4 against K = 1 reported (equal if the kernels are, else the measured difference, never claimed).
5. **Fail closed.** A rank started with another chunk plan, and a rank whose weights are perturbed by one ulp, both stop the run with the typed error.
6. **Throughput gate.** The step time against the one-device resident path on the target box, per K; the ticket that builds this states the measured scaling and does not claim more than it measured.

## 8. Measured basis

Profile of `Learner.train` on the l1 g300 inputs (the run config of `public-l1-lineage-001`: d_model 256, 6 layers, shared trunk, anchor, teacher imitation, minibatch 256, micro-batch 64, 2 epochs), one RTX 5070 Ti shared with other jobs, wrapper timers with `cuda.synchronize` around each call, exclusive times, 9,474 Battle decisions, 68 optimiser steps (the run's own train phase took 78 s; the machine was busier then and the run took 136 steps):

| | default | resident store | teacher fetch by 4 | both |
| --- | --- | --- | --- | --- |
| `Learner.train` | 48.3 s | 43.9 s | 37.6 s | 34.8 s |
| teacher draw | 15.2 | 14.8 | 6.4 | 5.8 |
| backward | 10.0 | 9.4 | 9.4 | 9.4 |
| policy and anchor scoring | 9.1 | 8.1 | 8.4 | 8.1 |
| minibatch forward, loss and glue | 8.2 | 7.7 | 7.8 | 7.6 |
| collate and host-to-device copy | 4.3 | 1.3 + store build 1.2 | 4.3 | 1.3 + 1.2 |
| peak device memory | 4.3 GB | 8.0 GB | 4.3 GB | 8.0 GB |

The resident store holds a role's decisions padded to the widest query of the set (about 3.7 GB for 9,474 decisions), so it is a memory-for-time trade; `--learner-resident-mb` is its budget and a role that does not fit keeps the default path.
