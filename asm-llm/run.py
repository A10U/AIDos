"""A story-writing AI with no operating system: ARM64 assembly that boots straight into a language model.

python3 run.py                       type the start of a story, press Enter
python3 run.py "Once upon a time"    write one story
python3 run.py --check               still writes the same stories as when it was verified

The model runs with 8-bit weights. Its stories differ from those of llama2.c's 8-bit runq.c, but so do
the stories of two builds of runq.c: 8-bit rounding amplifies the last digit. So test_math.py checks
each function, and the scores were compared once: as close to the full model as runq.c.

Needs QEMU, clang and Rust's linker. The first run downloads the 61 MB TinyStories model.
"""

import ctypes
import math
import shutil
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
MODEL = HERE / "model"
BUILD = HERE / "build"
SOURCES = {
    "stories15M.bin": "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
    "tokenizer.bin": "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin",
}
END = b"\x04"
FUNCTIONS = ["qmatvec", "quantize", "embed", "rmsnorm", "rope", "attention", "swiglu", "exp", "argmax"]


def download():
    MODEL.mkdir(exist_ok=True)
    for name, url in SOURCES.items():
        if not (MODEL / name).exists():
            print(f"downloading {name}...", file=sys.stderr)
            part = MODEL / f"{name}.part"
            urllib.request.urlretrieve(url, part)
            part.rename(MODEL / name)


class Config:
    def __init__(self, header):
        values = struct.unpack("<7i", header)
        self.dim, self.hidden, self.layers, self.heads, self.kv_heads, self.vocab, self.seq = values
        self.head = self.dim // self.heads


def config():
    with open(MODEL / "stories15M.bin", "rb") as file:
        return Config(file.read(28))


def read_tokens(vocab_size):
    data = (MODEL / "tokenizer.bin").read_bytes()
    tokens, at = [], 4
    for _ in range(vocab_size):
        score, length = struct.unpack_from("<fi", data, at)
        tokens.append((data[at + 8 : at + 8 + length], score))
        at += 8 + length
    return tokens


def library():
    """Builds math.s for macOS, to test it and to use its quantize()."""
    download()
    c = config()
    # the assembly handles 16 or 32 numbers at a time and has no leftovers loop
    assert c.kv_heads == c.heads and c.vocab > 0
    assert c.dim % 32 == c.hidden % 32 == c.head % 16 == c.vocab % 16 == 0 and c.hidden >= c.dim
    BUILD.mkdir(exist_ok=True)
    inv_sqrt = struct.unpack("<I", struct.pack("<f", 1 / math.sqrt(c.head)))[0]
    names = dict(
        DIM=c.dim, HID=c.hidden, LAYERS=c.layers, HEADS=c.heads, HS=c.head, VOCAB=c.vocab, SEQ=c.seq,
        INV_SQRT_HS=inv_sqrt,
    )
    (BUILD / "config.inc").write_text("".join(f".equ {name}, {value}\n" for name, value in names.items()))
    path = BUILD / "libmath.dylib"
    aliases = [f"-Wl,-alias,{name},_{name}" for name in ("probe", "read_memory", "exp_constants", *FUNCTIONS)]
    command = ["clang", "-arch", "arm64", "-dynamiclib", "../probe.s", "-o", path, *aliases]
    subprocess.run(command, cwd=BUILD, check=True)
    lib = ctypes.CDLL(str(path))
    lib.probe.restype = ctypes.c_uint64
    lib.probe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return lib


def quantized(lib):
    """Yields every tensor of the model as (name, columns, numbers, scales).

    32 neighbours share one scale. The norms stay floats and have no scales.
    """
    c = config()
    data = (MODEL / "stories15M.bin").read_bytes()
    at = 28
    square = [(name, c.layers * c.dim, c.dim) for name in ("wq", "wk", "wv", "wo")]
    for name, rows, columns in (
        ("embedding", c.vocab, c.dim),
        ("rms_att", c.layers, c.dim),
        *square,
        ("rms_ffn", c.layers, c.dim),
        ("w1", c.layers * c.hidden, c.dim),
        ("w2", c.layers * c.dim, c.hidden),
        ("w3", c.layers * c.hidden, c.dim),
        ("rms_final", 1, c.dim),
    ):
        count = rows * columns
        raw = data[at : at + count * 4]
        at += count * 4
        if name.startswith("rms"):
            yield name, columns, raw, None
            continue
        numbers = ctypes.create_string_buffer(count)
        scales = ctypes.create_string_buffer(count // 32 * 4)
        lib.quantize(numbers, scales, raw, ctypes.c_uint64(count))
        yield name, columns, numbers.raw, scales.raw


def pack(numbers, scales, columns):
    """Reorders a matrix into the order qmatvec reads it: 32 numbers of 4 rows, then their 4 scales."""
    out = []
    for row in range(0, len(numbers), 4 * columns):
        for group in range(0, columns, 32):
            starts = [row + r * columns + group for r in range(4)]
            out += [numbers[at : at + 32] for at in starts]
            out += [scales[at // 8 : at // 8 + 4] for at in starts]
    return b"".join(out)


def build():
    """Writes the files that boot.s includes and links it. Returns the tokens."""
    lib = library()
    c = config()
    weights, names = b"", ""
    for name, columns, numbers, scales in quantized(lib):
        names += f".equ {name}, weights + {len(weights)}\n"
        weights += pack(numbers, scales, columns) if scales else numbers
    (BUILD / "weights.bin").write_bytes(weights)
    (BUILD / "weights.inc").write_text(names)

    rope = b""
    for pos in range(c.seq):
        angles = [pos / 10000 ** (i / c.head) for i in range(0, c.head, 2)]
        values = [math.cos(a) for a in angles] + [math.sin(a) for a in angles]
        rope += struct.pack(f"<{c.head}f", *values)
    (BUILD / "rope.bin").write_bytes(rope)

    tokens = read_tokens(c.vocab)
    text, offsets = b"", [0]
    for piece, _ in tokens:
        if len(piece) == 6 and piece.startswith(b"<0x"):  # a raw byte, "<0x0A>"
            piece = bytes([int(piece[3:5], 16)])
        text += piece
        offsets.append(len(text))
    (BUILD / "token_text.bin").write_bytes(text)
    (BUILD / "token_offsets.bin").write_bytes(struct.pack(f"<{len(offsets)}I", *offsets))

    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    linker = next(Path(sysroot).rglob("rust-lld"))
    compile_command = ["clang", "-target", "aarch64-none-elf", "-c", "../boot.s", "-o", "boot.o"]
    subprocess.run(compile_command, cwd=BUILD, check=True)
    link_command = [linker, "-flavor", "gnu", "-Ttext=0x40080000", "boot.o", "-o", "boot.elf"]
    subprocess.run(link_command, cwd=BUILD, check=True)
    return tokens


def encode(text, tokens):
    """Text to token ids, the way llama2.c does it."""
    ids = {piece: i for i, (piece, _) in reversed(list(enumerate(tokens)))}
    out = [ids[b" "]] if text else []
    for char in text:
        raw = char.encode()
        out += [ids[raw]] if raw in ids else [byte + 3 for byte in raw]
    while True:
        pairs = [(tokens[a][0] + tokens[b][0], i) for i, (a, b) in enumerate(zip(out, out[1:]))]
        known = [(tokens[ids[p]][1], -i, ids[p]) for p, i in pairs if p in ids]
        if not known:
            return [1] + out
        _, i, merged = max(known)
        out[-i : -i + 2] = [merged]


class Machine:
    def __init__(self, tokens):
        self.tokens = tokens
        self.proc = subprocess.Popen(
            ["qemu-system-aarch64", "-M", "virt", "-accel", "hvf", "-cpu", "host", "-m", "256M",
             "-display", "none", "-monitor", "none", "-serial", "stdio",
             "-kernel", BUILD / "boot.elf"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
        )
        if self.proc.stdout.readline() != b">\n":
            raise RuntimeError("the machine did not boot")

    def tell(self, start, show=lambda data: None):
        """Returns (story, tokens per second)."""
        ids = encode(start, self.tokens)
        self.proc.stdin.write((" ".join(map(str, ids)) + "\n").encode())
        story = b""
        while END not in story:
            data = self.proc.stdout.read(4096)
            if not data:
                raise RuntimeError("the machine crashed")
            story += data
            show(data.split(END)[0])
        story, stats = story.split(END)
        while not stats.endswith(b"\n"):
            stats += self.proc.stdout.read(4096)
        ticks, per_second, count = map(int, stats.split())
        return story.decode(errors="replace"), count * per_second / ticks

    def off(self):
        self.proc.kill()
        self.proc.wait()


def show(data):
    """Prints the story as it arrives."""
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def main():
    for tool in ("qemu-system-aarch64", "clang", "rustc"):
        if not shutil.which(tool):
            sys.exit(f"{tool} is not installed (or not in PATH)")
    machine = Machine(build())
    try:
        if sys.argv[1:] == ["--check"]:
            for path in sorted((HERE / "expected").glob("*.txt")):
                expected = path.read_text()
                story, speed = machine.tell(path.stem)
                if story.strip() != expected.strip():
                    sys.exit(f"DIFFERENT for {path.stem!r}\n got: {story}\nwant: {expected}")
                print(f"same story: {path.stem!r} ({speed:.0f} tokens/s)")
        elif len(sys.argv) > 1:
            _, speed = machine.tell(" ".join(sys.argv[1:]), show)
            print(f"\n\n[{speed:.0f} tokens/s, no OS]")
        else:
            while start := input("\nStart of the story> ").strip():
                _, speed = machine.tell(start, show)
                print(f"\n\n[{speed:.0f} tokens/s, no OS]")
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        machine.off()


if __name__ == "__main__":
    main()
