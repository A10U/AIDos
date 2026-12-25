# AIOS lab

`kernel-rs/`: a bare-metal ARM64 kernel (Rust, `no_std`) that runs in QEMU and polices one AI task at a time: step limit, timeout, checkpoints. The model and its tools run on the host.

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

- Task replies carry `task_id`, `checkpoint_id` (steps done so far) and `elapsed_ms`.
- `stopped` with reason `timeout` arrives on its own, without a request.
- `error` reasons: `bad_message`, `line_too_long`, `busy`, `no_budget`, `unknown_task`.
- `payload` is ignored: the host stores the task's data under the `checkpoint_id`.
- To resume after a crash, send `start` with the last `checkpoint_id`. The clock restarts, so the host must subtract the time already used from `timeout_ms`.
- `task_id` is at most 64 bytes (about 21 Thai characters).
- The kernel only announces `stopped`. The host must kill the agent.
