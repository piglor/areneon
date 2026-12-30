# Human sparring guide

Play a Pokémon Doubles battle against the Areneon bot on your own computer. Areneon trains a neural network to play Pokémon VGC (Doubles, bring six, choose four). This program starts a private copy of the Pokémon Showdown battle server on your computer and a bot on it, and you play against the bot in your browser.

Everything runs on `127.0.0.1`, which only your own computer can reach. **The bot never connects to any public Showdown server**: it refuses every address that is not local, and the server listens on `127.0.0.1` only.

The format is `[Gen 9 Champions] VGC 2026 Reg M-D` (id `gen9championsvgc2026regmd`), Bo1, Closed Team Sheet.

## Quick start

1. Install what the project needs, once: run `make setup` in the repository's folder.
2. Start the server and the bot:

   ```bash
   pnpm play
   ```

   The bot plays the newest trained network it finds in `.tmp/runs`, with the team you choose. You play under the name `Areneon-human`. To change that: `pnpm play --challenger Ana --run-dir <folder of a training run>`. Take a name nobody has registered on Pokémon Showdown: for a registered one the client asks for its password. Do not take the name of your real account.

   If there is no trained network, the program says so, and the bot always plays the first legal choice. That is enough to try the setup.
   Then it asks which team the bot should play with (see "The bot's team" below). Enter takes the first one.
3. When it is ready, it prints what to do:

   ```text
   Open http://localhost:8000 in your browser, take the name Areneon-human, and challenge Areneon-bot-78be5a to [Gen 9 Champions] VGC 2026 Reg M-D, not to the entry that ends in (Bo3). Ctrl-C stops everything.
   ```

   Open exactly that address. If the browser asks whether the page may connect to your local network or to this device, allow it (section 2).
4. In the client:
   1. **Name.** Press "Choose name" and enter the name from the printed line. A popup then says that your IP is locked "due to being a proxy". That is normal here: press "OK".
   2. **Team.** Open "Teambuilder", "New Team", "Import from text or URL", paste a team, "Save", and select the format `[Champions] VGC 2026 Reg M-D`. The menus leave out "Gen 9". `fixtures/teams/gen9championsvgc2026regmd/legal-opponent.txt` is a team you can use.
   3. **Challenge.** On "Home", press "Find a user", enter the bot's name, press "Open", then "Challenge". Choose `[Champions] VGC 2026 Reg M-D`, **not** the entry that ends in `(Bo3)`, and leave the box "Best-of-" unticked.

   If the client says that the bot "rejected the challenge", it was one of those two, or your name is not the one from the printed line. The terminal says which. The format goes back to "Random Battle" after a refusal, so choose it again.
5. Press Ctrl-C in the terminal when you are done.

If something is missing, the program says what in one line (`a2-bot failed: ...`) and stops.

## 1. Start the server and the bot

One command starts the pinned Showdown server and the bot together. From the repository root, after `make setup` (it builds the pinned Showdown):

```bash
pnpm play --challenger <YourName> --team <bot-team.txt> --run-dir <training-run>
```

| Option | Meaning | Default |
|---|---|---|
| `--challenger NAME` | The name you play under: the only user whose challenge the bot accepts. | `Areneon-human` |
| `--team PASTE` | The bot's team, a PokePaste file in the engine's canonical form. It must be valid for the format, or nothing starts. | at a terminal the program asks; otherwise a synthetic team |
| `--run-dir DIR` | A training run's directory. The bot plays its trained network; the directory is only read. | the run in `.tmp/runs` that finished a generation last |
| `--no-network` | The bot plays the first legal choice every time. | |
| `--private-run` | Also take a run that learned on real teams (see "A private run" below). | such a run is refused |
| `--generation N` | Which generation of that run. An older one still works after the run has deleted its games. | the newest finished one |
| `--member ID` | Which network of a run that trains several; such a run needs it. | none |
| `--likeliest` | Take the network's likeliest move every time instead of drawing from its probabilities, as training does. | draw |
| `--format ID` | The format id. | the active regulation's |
| `--port N` | The server's port, 1 to 65535. | `8000` |
| `--runtime-root DIR` | Where the verified runtime copy of the server is made. | `<repo>/.local-server/runtime` |
| `--out DIR` | Where battle records go (see section 7). | `private-data/a2` |

The program has no `--help`: an unknown or impossible option prints the usage text and exits with code 2. Other exit codes: 0 stopped, 1 failed (a failed start, a fatal session error, or a record that could not be stored).

When the server is up, the program prints the line for you (see the quick start) and then one JSON line:

```json
{"event":"ready","client":"http://localhost:8000","url":"ws://127.0.0.1:8000/showdown/websocket","bot":"Areneon-bot-78be5a","challenger":"<YourName>","format":"gen9championsvgc2026regmd","server_pid":12345,"policy_id":"policy:...","generation":40,"sampling":"sample","session_key":"..."}
```

`policy_id` and `generation` say which network plays. `session_key` is the random key of this session's draws.

The bot's name is `Areneon-bot-` plus six random hex characters, new for each start. The lines after it (`connected`, `logged_in`, one per battle event) are the operator log. They show what the bot did, not what the server sent: a line the bot's channel did not keep appears as its kind only.

### The bot's team

At a terminal the program shows a numbered list and takes a number or a letter, then Enter:

- **A number:** a made-up team, or one of your own files.
- **`p`:** paste a team as Showdown exports it, then press Enter on an empty line. If the bot can play with it, you may type a name to keep it for next time. Enter alone does not keep it.
- **`r`:** a random made-up team. You see which one only in the battle.

If a team is not allowed, the program gives the game's reason and asks again.

**To change the team between battles,** type `t` and press Enter. You need no restart. A battle that is running keeps its team; the new one counts from the next battle you start. After each battle the program says which team the bot has.

**Your own team files** are the `.txt` files in `private-data/bot-teams/` of the main checkout, also when you start the program from another worktree. Kept teams go there too, readable for you alone. The list shows only the files' names, and a coding agent's session sees none of them. Teams the bot plays with are in the battle's record as well, which goes to `private-data/a2`, or to the folder that `--out` names (section 7).

The bot learns nothing about your own team from this. At a terminal the log leaves out the bot's choices, because you play against it; the battle's record has them.

### The network

The network must have been trained for the format, by a version of the project whose inputs are still the same; the program checks this at the start and refuses another one. It runs on the processor, without a graphics card, and stays loaded between battles. On a desktop computer a network of the usual size took less than a fifth of a second for each choice, far below the game's clock. It gets the same inputs as in training, made only from what the bot's own player sees.

If the network is late, fails or names a move that is not possible, the bot plays the first legal choice instead. Each such move is marked in the log (`watchdog` or `policy_fallback`) and in the battle's record (`policy.outcome`), and after each battle the program says how many of the bot's choices were the network's.

A Pokémon the network has no data for is named at the start if it is in the bot's team. Formes that only look different, such as Florges-Blue, are played as their base species. If yours has one the network cannot read, the log says so and the bot plays first legal choices.

### A private run

A run that learned on real teams is marked private, and so are its networks: they must not be published. The program refuses such a run unless you add `--private-run`:

```bash
chmod 700 private-data/runs/<run>
pnpm play --private-run
```

This takes the newest run in `private-data/runs`; name another with `--run-dir`.

- The run's folder must be below `private-data/` of this repository. It must be the folder itself, not a link to it, and only you may be able to open it (mode 0700).
- Start it yourself in a terminal. A session of a coding agent is refused. It is also refused a `--team` or a `--run-dir` that leads into any `private-data/`, in any spelling, directly or through a link, and a run with such a link inside. A folder that a link inside the run leads to is not searched further, and hard links are not found.
- Nothing else changes: the server stays on `127.0.0.1`, and the battles' records stay private (section 7).
- Messages about the network show `(hash)` in place of any hash.

## 2. Connect

Point a Showdown client at the local server. There are two ways to get one (ADR-005 §4):

- **The official web client through `localhost`.** Open `http://localhost:<port>`, the address from the first line. The server's page sends you on to `https://localhost.psim.us`, and the client served there connects to your local server. Do not open `http://127.0.0.1:<port>`: that leads to a page without `https`, which newer browsers do not let connect.
- **A self-built, unmodified client.** Build the upstream Showdown client yourself, outside this repo (it is AGPL: Areneon does not copy or ship it, and CI does not run it), serve its folder on `localhost`, and open `testclient-new.html?~~localhost:<port>` there. This removes the dependency on Smogon's hosting, and it is the way out if your browser blocks the first way.

### The browser's local network permission

Chrome asks before a public web page may connect to your own computer or network. According to Chrome's documentation, this started with Chrome 142 and covers WebSockets, which the Showdown client uses, since [Chrome 147](https://developer.chrome.com/release-notes/147). `localhost.psim.us` is such a page. Other browsers based on Chrome may do the same.

- When the browser asks, choose **Allow**.
- If you refused, or the client stays at "connecting": click the icon to the left of the address, open **Site settings**, and set **Local network** and **Loopback network** (the names differ between versions) to **Allow**. Then reload the page.
- Only `https` pages can ask. A page without `https` is [refused without a question](https://developer.chrome.com/docs/modern-web-guidance/guides/security/local-network-access).
- A page that itself comes from `localhost` needs no permission. That is why the self-built client is the way out.

The part about the permission is from Chrome's documentation. The official client was tried with this program in Chrome with the permission already given, so what Chrome's question looks like was not seen.

The battle traffic stays on `127.0.0.1`. With the official client the page itself is fetched from Smogon's static hosting, so Smogon sees your IP address; the self-built client avoids that. The local server itself makes no outbound requests (its `noNetRequests` setting is on).

The server runs without login security, so any unregistered name works: pick a throwaway name, which you also give as `--challenger`. Do not use a name or password you use elsewhere.

The server sets `forcetimer`, `autosavereplays` off and `logchallenges` off, so there is no replay upload and no challenge log.

### The proxy-lock popup

The local server marks every `127.0.0.1` connection as a proxy and locks it. After you choose your name, a popup says "Your IP (127.0.0.1) is currently locked due to being a proxy", and your user card and the bot's say "Locked". Press "OK"; the popup can come back if you leave it open. Challenges, choices and the refusal of the team sheets still work. The bot gets the same popup, and its operator log shows it as a `server_message` line.

## 3. Challenge the bot

1. Challenge the bot by its name (from the `ready` line).
2. Choose `[Gen 9 Champions] VGC 2026 Reg M-D`, with your own team. The client's menu calls it `[Champions] VGC 2026 Reg M-D`.
3. **Play a single game.** Do not take the entry that ends in `(Bo3)`, and leave the box "Best-of-" below "Don't allow spectators" unticked, as it is at first. The bot refuses both. The client then says only that the bot rejected the challenge; the reason is in the terminal.
4. The name you challenge from must be the one in `--challenger` (compared by Showdown user id: case, spaces and punctuation do not matter). A challenge from any other user is rejected.

The bot rejects, and says why in the operator log (`challenge_rejected`), any challenge that is not a plain battle challenge, comes from another user, or whose format id is not the plain `gen9championsvgc2026regmd` id. It plays one battle at a time: a challenge made during a battle is rejected as `busy`.

## 4. Open team sheets

Closed Team Sheet is the point of this format: Areneon plays it with the sheets declined (ADR-003, ADR-005 §2). The bot sends `/rejectopenteamsheets` on its first Team Preview request and never `/acceptopenteamsheets`. It sends its preview choice only after the server has confirmed its rejection. The bot does this within about two seconds, and the battle's chat then says that it "rejected open team sheets". You need to do nothing. In a narrow window the chat is behind a "Chat" button.

- If you decline, or do not answer: neither side's sheet is shown.
- If you accept: the bot's rejection still stands and the server does not show the sheets, because it shows them only when every player accepted. The battle plays on without sheets. This follows the server code; it has not been tried with a human client.
- If the bot cannot confirm its own rejection, or a team sheet is shown anyway, the bot forfeits the battle and records why (`ots_failure`: `not_confirmed`, `refused` or `showteam`).

This is so for every network, also one that has no input for a team sheet. Such a network could play on and ignore your sheet, but you would then see the bot's sets while it does not use yours, and the battle would no longer be the closed one it is meant to be. The same goes for the format whose sheets are always open, `(Bo3)`: the bot refuses the challenge, and the terminal says so.

## 5. The timer

The server runs with `forcetimer` on and the format's VGC Timer, and the bot also sends `/timer on` when it joins a battle room. You cannot switch it off for the bot: the timer stays on while the bot asks for it, even if you stop yours.

The bot reads its own timer state after every request and gives each decision a time budget (60 s at most for Team Preview, 20 s at most for a battle decision, with a 3 s safety margin; `A2_BUDGET_CONFIG` in `src/deadline.ts`). The network has that long for a decision; when the time is up the first legal choice goes out, and a later answer is dropped. After a move that turns out to be impossible, the new request keeps the first one's deadline. A request with no timer state (for example one re-sent after a reconnect) gets a zero budget and is answered at once with the first legal choice; a request whose snapshot does not come within a second is answered by the deadline watchdog (see section 9 for the Open Team Sheets decline).

## 6. Windows client with the server in WSL2

The server listens on `127.0.0.1` inside WSL2 and the launcher cannot bind another address. WSL2 normally forwards `localhost` from Windows into the distribution, so `http://127.0.0.1:<port>` in a Windows client may just work. ADR-005 records that WSL2 in NAT mode works through localhost forwarding; that is spike evidence from the owner's human-versus-bot match (spike #677, with the spike bot, the official client, the timer on and Open Team Sheets declined, gate 1 Met 2026-10-18). It predates this runtime and its launcher, and has not been repeated with the current CLI and a Windows client. What was checked here: from inside WSL2, `curl http://127.0.0.1:<port>/` answers 200 and the port is listening on `127.0.0.1` only. If a Windows client cannot reach it, run the client inside WSL2 too. Do not work around it by exposing the server on another interface: that is outside this setup and unsupported.

## 7. What the bot records

Each battle, finished or not, is stored as one JSON record: the bot's own player channel (what it was allowed to see) and its decisions with their deadlines. Records go to `private-data/a2` (directory mode 0700, files 0600, named `<battle-room>-<epoch ms>.json`). `private-data/` is gitignored.

**A sparring record is private.** It holds your play and your challenger name, and, after an `ots_failure`, possibly your accepted team sheet. Never commit one or paste it into an issue. The program refuses an `--out` inside the checkout (a record's class is derived from team hashes, never given: the human's team is unknown to the bot, and the known-synthetic set is empty here, so every sparring record is private), and a record with an `ots_failure`, a forfeited decline (`ots: forfeited`) or a fatal end (`fatal` set) is only ever written under `private-data/`, whatever `--out` says. The record itself is not stripped of a `|showteam|` line: the channel is kept as received, and this routing is the guard.

A battle that finished cleanly (the Open Team Sheets decline confirmed, no defect, no server auto-choose, a timer snapshot for every decision) is also stored as the bot's own **Episode** (ADR-008, ADR-009 slice f) as `<battle-room>-<epoch ms>.episode.json`, with a `sparring` collection record and the session id. A sparring Episode is always `private` / `owner-private`, so it goes to `private-data/a2` whatever `--out` says. A battle that spanned a reconnect is one Episode like any other: the session joins each connection's channel to the ones before it (`continueChannel`, ADR-008 §3-5), so the bot observes, decides and numbers its requests on the battle's one continuous channel, and `a2Episode` stores that channel. A rejoin that does not continue the earlier channel (it does not replay the earlier room log, a re-sent request has another `rqid`, a request is for the other seat) ends the run as a fatal error, and the record is not an Episode. A decision first made on a rejoin whose timer snapshot went to the old connection has no deadline record to carry (see the reconnect notes below), so such a battle is stored as a record only (section 9, "Unanswered request at a reconnect"). A battle that cannot be an Episode is reported on stderr (`no Episode: <reason>`) and skipped; its record is stored all the same. `a2Episode` (`src/a2-episode.ts`) is the writer: the bot never sees the opponent's full team, so an Episode of a bot-versus-bot league or evaluation battle is `private` unless the harness passes the opponent's stamped team; the opponent's class is recorded in its collection record and the opponent's team itself never is. The server removes nicknames, so the Episode's team carries the names the channel shows, so a stored synthetic A2 Episode reads back only if the reader's `known_synthetic` holds the hash of the team under those names (when they differ from the paste's).

## 8. Stopping, and leftovers

Press Ctrl-C (or send SIGTERM) in the terminal running `a2-bot`. It stops the bot, then the server's whole process group, stores any open battle's record and prints `{"event":"stopped","battles":N}`. Stopping mid-battle closes the bot's connection without a forfeit: the battle is left to the server's timer, and its unfinished record is stored.

The server also stops itself two hours after it started.

If a run was killed hard (for example with SIGKILL) and left a server behind:

1. A later start refuses with `runtime copy ... is in use by pid N`, naming the lock file `<runtime-root>/<pinned commit>.lock`. Check pid N.
2. The `in use by pid N` message names the first live process of the lock, which may be the launcher or the supervisor, not the server. The server's pid is `server_pid` in the `ready` line, or `pid` in `<runtime-root>/<pinned commit>/areneon-session.json`. Stop its group with `kill -- -<that pid>`, not N.
3. A lock whose processes no longer exist is stale and is replaced by the next start. If a start reports another process taking over the stale lock, wait; if it names a `.break` file and nothing is running, remove that file. Remove the lock file by hand only if no launcher, supervisor or server of yours is running.
4. A port already held on `127.0.0.1` makes the start fail; pick another with `--port`.

## 9. Known limits

- One battle at a time; one challenger per run.
- Reconnect: the server replays the room log to the new connection and re-sends the stored request, and the session joins the new connection's channel to the earlier ones (a rejoin that is not this battle's continuation, or is for the other seat, fails the run closed). If the bot's connection to the server closes, it reconnects at once, then every 200 ms, up to 5 times in a row without a login in between, and the server puts it back in its battle. If it never gets back, the run fails with `no connection after 5 attempts`. The server does not put a user back into a battle that ended while it was away, so after every login the bot sends `/join` for each battle it still holds as unfinished (a no-op for a room it is in already): a battle that ended meanwhile is replayed with its `|win|` or `|tie|` and no request, the session records the result from that replay, keeps the joined channel (the earlier one continued by the replay, so the end is in it), leaves the room and counts the battle as ended. If the server refuses that join (`|noinit|`, the room is gone), the battle cannot be finished and the run fails closed. The server is expected to outlive the bot's connection; it is not restarted.
- Rejoin during Team Preview. If the connection drops after the Team Preview request but before its timer snapshot, the server does not send the snapshot again, so the re-sent request has no timer state and a decision budget of 0. The Open Team Sheets decline does not take that budget: it waits for the bot's own confirmation line for `declineWaitMs` (default 5 s) from the moment it is sent, here the receipt of the re-sent request, and the battle goes on once the line arrives. The same window applies when the watchdog answers a preview whose snapshot never came. The preview choice is still held until the confirmation line, and if the line does not come within the window the bot forfeits (`ots_failure: not_confirmed`). With a snapshot nothing changes: the window is the preview `policy_budget_ms` from the request's receipt. The 5 s is not read from the timer, which is unknown without a snapshot: it is one server tick, and the turn timer keeps running during it.
- Unanswered request at a reconnect. If the connection drops while the network is deciding, it goes on under the same deadline and its choice is sent once the server has sent the request again. If the connection drops before the request's timer snapshot has come, the rejoin re-sends it but the server does not replay its `|inactive|` timer line, so the decision is first made on the rejoin with no timer snapshot (a budget of 0, answered at once). The battle plays on and its record is kept, but the decision is marked `rejoin_without_snapshot`, the session logs an `incident` event (`rejoin_without_timer_snapshot`) and no Episode is written: `a2Episode` refuses it with an `A2EpisodeError` whose `code` is `rejoin_without_timer_snapshot` (the CLI prints `no Episode: ...`). This is deliberate (ADR-008 Errata E1b): a deadline record cannot be invented, the earlier connection's snapshot would be stale, and the Episode contract is not changed for it. The battle is for sparring and analysis only, never training data. A drop after the bot has chosen, or while the opponent is choosing, is not affected: the Episode is written as for any battle.
- A fatal error (a refused choice it cannot classify, an enumerator defect, no connection after 5 attempts) forfeits the open battles, hands each unfinished battle to `onBattle` and then ends the run with exit code 1. Every such battle is stored by the usual rules (private-data only for an `ots_failure`, modes 0700/0600, room-name check). Its record has `fatal` set to the error's class name (never its message). A record can be incomplete: before the bot's first request it has no `player` and no channel, and if the channel of the connection that was open cannot be built, `fatal.channel_complete` is false and `channels` lacks that last connection.
- Without a trained network the bot always plays the first legal choice: a check of the setup, not a strong player.
- The bot has no network for older regulations: a network trained before the inputs changed is refused at the start.

### Earlier evidence (spike, predates this runtime)

ADR-005 gate 1 (Met, 2026-10-18) and its evidence S11 record the owner's human-versus-bot match in the official client against the spike bot (#677): a Bo1 Reg M-C battle with the timer on and Open Team Sheets declined, 5 turns, the human won, 8 bot decisions with no fallback. That bot was not this runtime, and the proxy-lock popup was not recorded then.

### Not verified

A person has not played against this program yet. An automated run of the official web client in Chrome has: the name, the popup, making a team, the challenge, both refusals, Team Preview, a few turns and a forfeit went as described above, and a trained network made all of the bot's choices. Not seen: Chrome's own question about the local network (the permission was given beforehand), a client on Windows with the server in WSL2, and what happens if you accept the team sheets.
