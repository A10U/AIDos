"""Tests every function of math.s on its own, outside the bare-metal machine.

python3 test_math.py            right answers, registers restored, nothing written out of bounds
python3 test_math.py --speed    how close each function gets to the speed limit of the memory
"""

import ctypes
import math
import random
import struct
import sys
import time
import unittest

import run

GUARD = 64  # bytes checked on both sides of every array


class Array:
    def __init__(self, kind, values):
        self.kind, self.count = kind, len(values)
        self.bytes = struct.calcsize(f"<{len(values)}{kind}")
        self.raw = ctypes.create_string_buffer(self.bytes + 2 * GUARD)
        self.raw.raw = b"\xa5" * GUARD + struct.pack(f"<{len(values)}{kind}", *values) + b"\xa5" * GUARD
        self.address = ctypes.addressof(self.raw) + GUARD

    def values(self):
        return struct.unpack_from(f"<{self.count}{self.kind}", self.raw, GUARD)

    def overrun(self):
        raw = self.raw.raw
        return raw[:GUARD] != b"\xa5" * GUARD or raw[GUARD + self.bytes :] != b"\xa5" * GUARD


def floats(count, size=1.0):
    return Array("f", [random.uniform(-size, size) for _ in range(count)])


def zeros(count):
    return Array("f", [0.0] * count)


def call(name, *args, v0=(0.0,) * 4):
    """Calls a function and fails if it breaks a register or writes outside its arrays."""
    constants = ctypes.string_at(ctypes.addressof(ctypes.c_char.in_dll(LIB, "exp_constants")), 80)
    others = bytes(range(1, 49)) + b"".join(struct.pack("<Q", 0x1111 * n) for n in range(19, 29))
    keep = constants + others
    state = ctypes.create_string_buffer(struct.pack("<4f", *v0) + keep, 16 + len(keep))
    numbers = [a.address if isinstance(a, Array) else a for a in args]
    numbers = (ctypes.c_uint64 * 8)(*numbers)
    result = LIB.probe(ctypes.cast(getattr(LIB, name), ctypes.c_void_p), numbers, state)
    for i in range(18):
        at, size, register = (i * 16, 16, f"v{i + 8}") if i < 8 else (128 + (i - 8) * 8, 8, f"x{i + 11}")
        if state.raw[16 + at : 16 + at + size] != keep[at : at + size]:
            raise AssertionError(f"{name} did not restore {register}")
    for i, array in enumerate(args):
        if isinstance(array, Array) and array.overrun():
            raise AssertionError(f"{name} wrote outside the array in argument {i}")
    return result, struct.unpack_from("<4f", state)


class MathTest(unittest.TestCase):
    def setUp(self):
        random.seed(1)

    def assertClose(self, got, want, tolerance=1e-5):
        self.assertEqual(len(got), len(want))
        for i, (g, w) in enumerate(zip(got, want)):
            if not abs(g - w) <= tolerance * max(1, abs(w)):
                self.fail(f"number {i}: got {g}, want {w}")

    def test_quantize(self):
        x = floats(64, 3)
        numbers, scales = Array("b", [0] * 64), zeros(2)
        call("quantize", numbers, scales, x, 64)
        for g in range(2):
            group = x.values()[g * 32 : g * 32 + 32]
            scale = scales.values()[g]
            self.assertClose([scale], [max(map(abs, group)) / 127], 1e-6)
            for value, number in zip(group, numbers.values()[g * 32 :]):
                self.assertLessEqual(abs(value / scale - number), 0.5001)
            self.assertEqual(max(map(abs, numbers.values()[g * 32 : g * 32 + 32])), 127)

    def test_quantize_zeros(self):
        numbers = Array("b", [9] * 32)
        call("quantize", numbers, zeros(1), zeros(32), 32)
        self.assertEqual(numbers.values(), (0,) * 32)

    def random_matrix(self, rows, columns):
        """Returns the plain numbers and scales, and the same matrix in the packed layout."""
        # the extremes would overflow 16-bit sums
        numbers = [random.choice((-127, 127, random.randint(-127, 127))) for _ in range(rows * columns)]
        scales = [random.uniform(0.001, 0.01) for _ in range(rows * columns // 32)]
        packed = run.pack(struct.pack(f"{len(numbers)}b", *numbers), struct.pack(f"{len(scales)}f", *scales), columns)
        return numbers, struct.unpack(f"{len(scales)}f", struct.pack(f"{len(scales)}f", *scales)), Array("b", struct.unpack(f"{len(packed)}b", packed))

    def test_qmatvec(self):
        for rows, columns in ((4, 32), (8, C.dim), (4, C.hidden)):
            numbers, scales, matrix = self.random_matrix(rows, columns)
            x = Array("b", [random.choice((-127, 127, 5)) for _ in range(columns)])
            x_scales, out = floats(columns // 32), zeros(rows)
            call("qmatvec", out, matrix, x, x_scales, rows, columns)
            want = [
                sum(
                    numbers[r * columns + c] * scales[(r * columns + c) // 32] * x.values()[c] * x_scales.values()[c // 32]
                    for c in range(columns)
                )
                for r in range(rows)
            ]
            self.assertClose(out.values(), want, 1e-4)

    def test_embed(self):
        numbers, scales, matrix = self.random_matrix(8, C.dim)
        for row in range(8):
            out = zeros(C.dim)
            call("embed", out, matrix, row, C.dim)
            at = range(row * C.dim, (row + 1) * C.dim)
            self.assertClose(out.values(), [numbers[i] * scales[i // 32] for i in at])

    def test_rmsnorm(self):
        x, weights, out = floats(C.dim, 5), floats(C.dim), zeros(C.dim)
        call("rmsnorm", out, x, weights)
        rms = math.sqrt(sum(v * v for v in x.values()) / C.dim + 1e-5)
        self.assertClose(out.values(), [v / rms * w for v, w in zip(x.values(), weights.values())])

    def test_rope(self):
        x, half = floats(C.dim), C.head // 2
        angles = [random.uniform(0, 6) for _ in range(half)]
        before = x.values()
        call("rope", x, Array("f", [math.cos(a) for a in angles] + [math.sin(a) for a in angles]))
        want = []
        for i in range(0, C.dim, 2):
            a = angles[i // 2 % half]
            want.append(before[i] * math.cos(a) - before[i + 1] * math.sin(a))
            want.append(before[i] * math.sin(a) + before[i + 1] * math.cos(a))
        self.assertClose(x.values(), want)

    def test_attention(self):
        for count in (1, 2, 4, 7):  # full and partly filled vectors
            q, k, v = floats(C.dim, 3), floats(C.dim * count, 3), floats(C.dim * count)
            out, scores = zeros(C.dim), zeros(count + 3)
            call("attention", out, q, k, v, count, scores)
            want = []
            for h in range(0, C.dim, C.head):
                at = range(h, h + C.head)
                rows = [t * C.dim for t in range(count)]
                s = [sum(q.values()[i] * k.values()[r + i] for i in at) / math.sqrt(C.head) for r in rows]
                e = [math.exp(x - max(s)) for x in s]
                want += [sum(x / sum(e) * v.values()[r + i] for x, r in zip(e, rows)) for i in at]
            self.assertClose(out.values(), want)

    def test_swiglu(self):
        x, gate = floats(C.hidden, 20), floats(C.hidden)
        before = x.values()
        call("swiglu", x, gate)
        want = [v / (1 + math.exp(-v)) * g for v, g in zip(before, gate.values())]
        self.assertClose(x.values(), want)

    def test_exp(self):
        for x in [0, 1, -1, 0.34, 0.35, -40, 40, 85.9, -85.9] + [random.uniform(-80, 80) for _ in range(200)]:
            got = call("exp", v0=(x, 0, 0, 0))[1][0]
            self.assertLess(abs(got / math.exp(struct.unpack("f", struct.pack("f", x))[0]) - 1), 1e-5, x)
        self.assertLess(call("exp", v0=(-1e30,) * 4)[1][0], 1e-37)

    def test_argmax(self):
        for best in (0, 1, 30, 31):
            values = [random.uniform(-9, -1) for _ in range(32)]
            values[best] = -0.5
            self.assertEqual(call("argmax", Array("f", values), 32)[0], best)
        self.assertEqual(call("argmax", Array("f", [1.0] * 32), 32)[0], 0)


def best_time(name, *args):
    numbers = [ctypes.c_uint64(a.address if isinstance(a, Array) else a) for a in args]
    function, best = getattr(LIB, name), math.inf
    end = time.perf_counter() + 0.4
    while time.perf_counter() < end:
        start = time.perf_counter()
        function(*numbers)
        best = min(best, time.perf_counter() - start)
    return best


def speed():
    print(f"{'':28}{'GB/s':>6}  of the limit")
    for label, rows in (("in the CPU cache", C.dim), ("in RAM", C.vocab)):
        matrix = Array("b", [1] * (rows * C.dim // 32 * 36))
        limit = matrix.bytes / best_time("read_memory", matrix, matrix.bytes) / 1e9
        x = Array("b", [1] * C.dim), floats(C.dim // 32)
        got = matrix.bytes / best_time("qmatvec", zeros(rows), matrix, *x, rows, C.dim) / 1e9
        print(f"qmatvec, {label:19}{got:6.0f}  {got / limit:.0%}")


LIB = run.library()
C = run.config()

if __name__ == "__main__":
    speed() if sys.argv[1:] == ["--speed"] else unittest.main()
