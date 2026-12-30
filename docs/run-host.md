# Setting up a training run host

`scripts/setup-run-host.sh` turns a fresh Linux machine into a machine that can run training at one exact commit. It
installs only what the lockfiles and `config/run-host/requirements.json` pin, reads no credential, uses no container
image and never uses root. It does not start a run, and it does not copy a run's teams or config. The whole way from
renting a machine to giving it back is in `docs/rented-run.md`.

## What the machine needs

- Linux on x86-64 with glibc 2.35 or newer (Ubuntu 22.04 or later).
- An NVIDIA GPU whose driver is already installed (`nvidia-smi` works; on Google Cloud you install it yourself, see below) and runs CUDA 13.0: driver 580 or newer. The script
  looks at this first, before it downloads anything, and says in one line to give the machine back if it is too old.
- `git`, `curl`, `make`, `tar` and `xz` (Ubuntu: `sudo apt-get update && sudo apt-get install -y ca-certificates git curl make xz-utils`).
- For one run: 12 vCPUs, 20 GiB of memory and a 16 GB GPU, plus free disk for the plan (below). `config/run-host/requirements.json` holds the numbers.

Only the first GPU is used. A machine with two or four GPUs costs more and is not faster.

### On Google Cloud

The type `g2-standard-12` (one L4, 12 vCPUs, 48 GB) fits one run. Nobody has tried it yet. Set these when you make the machine:

| Setting | Value |
| --- | --- |
| Image | Plain Ubuntu 24.04 LTS. Google does not support its Deep Learning images, nor its "Accelerated" ones, [on G2](https://docs.cloud.google.com/compute/docs/images/os-details) |
| Driver | Not in that image. Install it with [Google's installer](https://docs.cloud.google.com/compute/docs/gpus/install-drivers-gpu) before the setup script, until `nvidia-smi` shows CUDA 13.0 or newer |
| Disk | Balanced persistent disk, in the size of your plan (below), deleted with the machine. No backups: they outlive it |
| Login | OS Login off, and your public ssh key added by hand with `ubuntu` as its last word. OS Login and the browser's SSH button make an account with your own name |
| Service account | None: the machine needs no access to your Google account |
| Time limit | [By date, with "Delete" at the end](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime). A limit in hours starts again after each stop, and a stopped machine has no limit. What is not in the results bucket by then is lost |

A budget alert only sends a mail, and late: it stops nothing.

## Set it up

The commit needs a published native module Release (`docs/colab-native-profile.md`, "One-time per commit"). Any checkout
at that commit, on any computer, says whether everything is there. It needs Python 3.11 or newer and installs nothing:

```bash
python3 -m scripts.run_host --ready --ledger <first 12 digits of the ledger's hash>
```

`"ready": true` means that the module's Release, the battle ledger's Release and the committed probe ledger are there, all
three for the engine commits of this checkout. Under it stands the first block of the trial (`docs/rented-run.md`) for that commit.

```bash
COMMIT=<full commit hash>
curl -fsSLO --retry 5 --retry-all-errors --retry-delay 10 "https://raw.githubusercontent.com/piglor/areneon/$COMMIT/scripts/setup-run-host.sh"
bash setup-run-host.sh --commit "$COMMIT" --dir ~/areneon \
  --generations 200 --games 2304 --ledger <first 12 digits of the ledger's hash>
```

| Option | Meaning |
| --- | --- |
| `--generations`, `--games` | The plan of each run: how many generations, and all games of one generation (self-play and baselines) |
| `--runs K` | Runs side by side on this machine (default 1) |
| `--prune-keep N` | Only for a run that is started with this option: it needs less disk (below) |
| `--ledger HEX12` | The battle ledger, by the end of the name of its routing form in `config/backends/` |
| `--without-native` | Install no native engine |
| `--without-gpu` | A host for Showdown-only runs with a CPU learner; needs `--without-native` |
| `--check-only` | Check the machine and the Release, install nothing |
| `--ready` | Check the commit alone, on any computer (above) |

Downloads that fail are tried again, and so is each install command. Running it again on the same directory and commit is safe, also after an interruption. Another commit needs another
directory. A directory with changed files or Python files the commit does not have is refused.

The free disk it asks for is 30 GiB for the install plus 1.1 MB for each game of the plan, times 1.5. With `--prune-keep N`, for a run
that is started with the same option, only the newest N generations count whole, and 12 more that may wait to be stored or for a strength
check; each other generation counts 100 MiB. 435 generations of 2,304 games then need about 145 GiB instead of 1.6 TB.

## What it checks

All rules about the machine are checked before anything is installed, and every broken one is listed.

| Code | Rule |
| --- | --- |
| `glibc_old`, `tool_missing`, `platform` | The system can run the published binaries and has the tools |
| `vcpus_low`, `ram_low`, `disk_low` | Cores, memory and disk are enough for the plan. In a container its own limits count, not the host's |
| `gpu_missing`, `driver_old`, `gpu_memory_low` | There is a CUDA GPU, its driver runs the CUDA version of the locked torch, and it has enough memory |
| `cuda_in_root_lock`, `cuda_in_shipped` | No CUDA package is in the shipped environment |
| `module_release_missing`, `ledger_release_missing` | The commit has a native module Release, and the battle ledger one (`--ready` only) |
| `release_unreachable`, `fetch_failed`, `download_failed`, `install_failed` | A site did not answer or a command failed, also after several tries. This says nothing about the machine: run it again |
| `probe_ledger_missing`, `probe_ledger_other` | The commit holds the probe ledger of the battle ledger's engine commits |
| `ledger_other_engine`, `showdown_mismatch` | The ledger, the native module and the checkout are for the same engine commits |
| `gpu_torch_mismatch`, `cuda_unavailable` | `ml/gpu-env` holds the locked CUDA torch and it can use the GPU |
| `gpu_architecture`, `gpu_wrong_result` | That torch has code for the GPU, and a small calculation on it is right |
| `hash_mismatch`, `native_incomplete` | Every download matches its pinned hash and nothing is missing |

A torch build lists the GPU versions it was compiled for. Code for one version also runs on a later minor version of
the same major version, so an L4 (8.9) is accepted by a build that lists 8.6.

At the end it prints what is installed, with the hashes of the native files and the ledger's tier, and writes the same
to `.tmp/run-host/installed.json`. `node_bin` there is the directory of the pinned Node: put it on `PATH`, or pass
`--node <node_bin>/node`, when you run a command by hand. `scripts/start_run.py` finds it by itself (`docs/run-watchdog.md`).
