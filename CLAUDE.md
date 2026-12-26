# AIDos

A small layer on macOS/Linux that gets more correct AI work done per minute, using only methods that won a measurement. Formerly "AIOS".

`aidos/`: the tool itself. `aidos.py run` lets Claude Opus (through the `claude` command) fix one Python or Rust file on a copy until the tests pass, then asks before it changes the real file. `--local` uses the bench's model instead. Interrupted work is kept in `~/.aidos`. It shares `bench/step.py` and `bench/bench.py`, so run both test files after changing those. From `aidos/`:

- `python3 test_aidos.py` checks it with a fake model, a fake `claude` and real `cargo test` runs

For `cargo test` the sandbox also allows child processes, reading `~/.cargo` and `~/.rustup`, and writing `target` and `Cargo.lock` in the copy. There is still no network. Tests inside the Rust file are put back if the model changes them.

`kernel-rs/`: a bare-metal ARM64 kernel (Rust, `no_std`) that runs in QEMU and polices one AI task at a time: step limit, timeout, checkpoints. The model and its tools run on the host.

`bench/`: a local model (`qwen2.5-coder:7b`, downloaded with Ollama, run by llama.cpp with speculative decoding by `qwen2.5-coder:0.5b`) fixes the bugs in `bench/tasks/`, in three ways: `plain` starts over after a crash, `host` has checkpoints on disk, `kernel` has the same checkpoints but the kernel counts steps and time.

Run from `bench/`:

- `python3 bench.py --runs 2 --crash-at 4 --task inventory` runs the real benchmark and kills everything once, during step 4. All options can be left out. Never run two at once: they share the GPU and spoil the timings
- `python3 test_bench.py` checks the bench and its sandbox with a fake model

The biggest gain is the model: on one Python bug with hidden tests, the local 7B model was right 0 of 13 times, Claude Haiku 5.5 and Opus 5.6 both 10 of 10. On three assembly functions, twice each: 0, 5 and 6 of 6. Asking for the smallest change did not help.

Tried and left out: `aidos check`, which asks Opus for tests that expose bugs the current tests miss. On 16 real Python bugs fixed in November and December 2026 it found 9, plain Claude Code 8 (a tie). It cost 35% less and took 11% less time, but in a blind check by Opus only 30 of 60 sampled other reports were worth fixing, against 33 of 39.

`bench/check/` repeats that race. From there: `python3 bugs.py` downloads the 16 bugs to `/tmp/aidos-bugs` (free), `python3 race.py` runs them (about $29 of Claude usage) and `python3 judge.py` judges the other findings (about $2). `results.json` has our scores. The tests that Claude wrote are left out, because many show bugs in other projects that nobody has reported yet.

What made the local model faster, measured on an M4 with the 7B model (keep only what wins a measurement):

- Works, in use: speculative decoding (1.6 to 2.9 times), llama.cpp's `--cache-ram` for jobs that share a long context (2.1 times on 6 jobs), checkpoints after a crash (about 30%), a test output without noise (about 23%, 28 paired runs). Rows in `results.jsonl` before 2026-12-25 18:00 used the long test output
- Did not help: our own kernel (a tie with checkpoints on the host), sorting the queue by context (`--cache-ram` does the same), 4 answers at once and replies with only the changed lines (both slower, one run each), asking for the cause first (no clear difference)

`asm-llm/`: a demo, separate from the bench. ARM64 assembly that boots without an OS and runs a 15M-parameter story model with 8-bit weights. From `asm-llm/`:

- `python3 run.py` to chat, `python3 run.py --check` for a regression check of whole stories
- `python3 test_math.py` after every change to `math.s`: right answers, registers restored, no writes out of bounds
- `python3 test_math.py --speed` before tuning: how far `qmatvec` is from the memory's speed limit

Run from `kernel-rs/`:

- `cargo run` boots it with the serial port on your terminal (stop it with `pkill qemu-system-aarch64`)
- `python3 test_kernel.py` boots real VMs and runs all tests
- `cargo clippy -- -D warnings && cargo fmt --check`

## Serial contract (NDJSON, 4096 bytes per line)

The kernel sends `{"event":"ready"}` after boot. Then each line in gets one line out:

| Send | Reply `event` |
|---|---|
| `{"task_id":"t1","event":"start","budget":{"max_steps":10,"timeout_ms":60000}}` | `started` |
| `{"task_id":"t1","event":"step","payload":...}` | `checkpoint`, or `stopped` with reason `max_steps` |
| `{"task_id":"t1","event":"finish"}` | `finished` |

- Task replies carry `task_id`, `checkpoint_id` (steps allowed so far) and `elapsed_ms`.
- `stopped` with reason `timeout` arrives on its own, without a request.
- `error` reasons: `bad_message`, `line_too_long`, `busy`, `no_budget`, `unknown_task`.
- Send `step` before doing the step. Then exactly `max_steps` steps run, and a step that crashes still counts.
- `payload` is ignored: the host stores the task's data under the `checkpoint_id`.
- To resume after a crash, send `start` with the last `checkpoint_id`. The clock restarts, so the host must subtract the time already used from `timeout_ms`.
- `task_id` is at most 64 bytes (about 21 Thai characters).
- The kernel only announces `stopped`. The host must kill the agent.
