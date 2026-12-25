# AIDos

An AI fixes one Python or Rust file until your tests pass. It works on a copy, runs the tests in a sandbox, and changes your file only after you have seen the difference and typed `y`.

```
cd your-project
python3 /path/to/aidos/aidos.py run --file cart.py --test "python3 -m unittest"
python3 /path/to/aidos/aidos.py run --file src/cart.rs --test "cargo test"
```

Needs macOS, Python 3 and [Claude Code](https://claude.com/claude-code), logged in. Works with unittest, pytest and `cargo test` (run `cargo fetch` once first: the tests have no network). Messages are in Thai.

- **Your code leaves your computer**: the file and its failing tests are sent to Anthropic, and each round uses your plan or credit.
- `--local` sends nothing. It needs `llama.cpp` and Ollama with `qwen2.5-coder:7b` and `qwen2.5-coder:0.5b`, and is wrong far more often.
- Passing tests do not prove the fix is right. Read the difference before you type `y`.

## Why it looks like this

The project began as an "OS for AI". We measured every idea and kept what won. Our own kernel boots and works, but gave no gain over checkpoints on the host. The choice of model mattered most:

| Really right (checked by hidden tests) | Python bug | ARM64 assembly |
|---|---|---|
| Qwen 2.5 Coder 7B, local | 0 of 13 | 0 of 6 |
| Claude Haiku 5.5 | 10 of 10 | 5 of 6 |
| Claude Opus 5.6 | 10 of 10 | 6 of 6 |

A small sample: one Python bug and three assembly functions, on an M4 in December 2026.

The kernel (`kernel-rs/`), the benchmark (`bench/`) and a story model in bare-metal assembly (`asm-llm/`) are still here. See [CLAUDE.md](CLAUDE.md) for how to run them.

Three real Rust bugs, as the crates were just before people fixed them in November and December 2026. Opus passed the tests in one round each time, and each fix also held against the human one:

| Crate | Time | Checked against the human fix |
|---|---|---|
| `imagesize` | 69 s | same logic |
| `image-webp` | 49 s | same result on all 4.3 billion inputs of a color channel |
| `divsufsort-rs` | 136 s | same change; 6,000 random inputs all right (1,053 wrong before) |

## Credit

Created by Barbatos, written with Claude. [MIT license](LICENSE): use it freely, keep the copyright notice.
