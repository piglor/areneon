# Keeping the results of a rented run

A rented machine can disappear, so every committed generation of a run is copied to a private results bucket as soon as
it exists. Public runs only: a run with a private pool or a `private-` lineage is refused.

## The machine's credential

The owner makes it; it goes into the environment of the push command only. The run is another process, started without
it. It should be a temporary R2 credential limited to

- the results bucket and the prefix `results/<run_key>/`;
- the actions `PutObject`, `GetObject`, `HeadObject` and `ListObjectsV2`.

Every command below asks the bucket to delete a key that never exists, and refuses to go on unless that is refused
(`delete_allowed`). A bucket lock on `results/` is a second barrier.

The variables are `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_ENDPOINT_URL` and
`AWS_DEFAULT_REGION=auto`. One on a command line is refused.

## On the machine

Check the credential before the run starts, once the run directory exists:

```bash
node packages/team-dataset/scripts/run-archive.ts check --run-dir .tmp/runs/my-run --bucket <results bucket>
```

Then push beside the run, in a second terminal:

```bash
node packages/team-dataset/scripts/run-archive.ts push --run-dir .tmp/runs/my-run --bucket <results bucket> \
  --follow --until-generation 200
```

It ends when that generation is in the bucket, or when the watchdog has stopped the run and everything committed is
there. A failed upload is reported and tried again; it never touches the run. Without `--follow` it pushes what is
committed now and ends. It can be stopped and started at any time.

`<run-dir>.push/state.json` says how far the bucket goes (`confirmed_generation`): that generation and every one before
it were read back from the bucket with the right hashes. If a confirmed index later is gone from the bucket or is
another one, the push says `confirmed_lost`, removes the file and ends: nothing counts as confirmed any more.

## What is stored

Under `results/<run_key>/`, every object written once:

- `generations/g000012.json`, the index of a generation, written last. It lists every file with its size and SHA-256,
  the parts, and the hash of the index before it.
- `parts/<sha256>`: the generation's files joined in path order, cut every 128 MiB and compressed with zstd.

An archive holds the generation's directory, the checkpoints it names, the run config, the generation's metrics and
native summary, the native event log up to it, the record of the run's native host, and the records of a warm start. A
run directory with any other file (an imported teacher set, for example) is refused as `run_file_unknown`, because a
rebuilt run would lack it. A generation of 2,304 games takes about 270 MB in the bucket and
2.4 GB on disk; nearly all of the 270 MB is weights.

## Getting a run back

At home, or on a new machine that goes on with the run, with a credential that may only read:

```bash
node packages/team-dataset/scripts/run-archive.ts pull --run-key <run_key> --out runs/my-run --bucket <results bucket>
```

It rebuilds every generation in a fresh directory and checks everything: the chain of indexes, every part, every file,
and at the end the loop's own `provenance` export (`--python` names the Python that has `areneon_ml`, default
`.venv/bin/python`). The directory appears only when all of it passed. Beside it, `<out>.pull/` holds the provenance
export and `receipt.json`, which names every object that was checked.

To go on with the run on a new machine, set the machine up at the same commit (`docs/run-host.md`), fetch the inputs,
pull, and start the run again with the same options. `push` then goes on from the next generation.

## Deleting the results from the bucket

Only after a pull, from the pulled directory, with the owner's own credential (never on the rented machine):

```bash
node packages/team-dataset/scripts/run-archive-delete.ts --run-dir runs/my-run --bucket <results bucket>
```

This is a dry run: it checks everything and says how many objects would go. Add `--delete` to delete them. It refuses
when there is no receipt, when the bucket holds an object the receipt does not name (pull again, into a new
directory), or when the local copy has lost or changed a file since the pull, so delete from the bucket before
pruning the local copy. Objects a bucket lock still protects are counted as `kept`; run it again once the lock has
ended. An interrupted delete can be run again.
