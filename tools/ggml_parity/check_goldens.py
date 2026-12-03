# /// script
# requires-python = ">=3.10"
# dependencies = ["onnx==1.23.2"]
# ///
"""The regenerated per-op goldens against the committed ones: run gen_op_goldens.py, then

    uv run tools/ggml_parity/check_goldens.py

Everything must be identical (the set of files, the graphs, the inputs, the outputs), with one exception: an output of a graph that
contains Softmax may differ in its last digits. ONNX Runtime picks its Softmax kernel by the CPU (AVX-512 or AVX2) and the two round
differently, so the committed bits can only be reproduced on one kind of machine, and CI runners are of both kinds. The band is far below
the one test_ggml_ops.cpp holds the engine to.
"""
import io
import math
import os
import struct
import subprocess
import sys
import tarfile

import onnx

DIR = "test/fixtures/ggml_ops"
ABS, REL = 5e-7, 1e-6


def same_softmax(old, new):
    """Output lines of two goldens: same name, type and shape, every f32 value within the band (NaN and infinities exactly)."""
    old, new = old.split(" "), new.split(" ")
    if len(old) != len(new) or old[:4] != new[:4] or old[0] != "out" or old[2] != "f32":
        return False
    for a, b in zip(old[4:], new[4:]):
        if a == b:
            continue
        x, y = (struct.unpack("<f", struct.pack("<I", int(h, 16)))[0] for h in (a, b))
        if not (math.isfinite(x) and math.isfinite(y)) or abs(x - y) > ABS + REL * abs(x):
            return False
    return True


def same_golden(old, new):
    old, new = old.decode().splitlines(), new.decode().splitlines()
    return len(old) == len(new) and all(a == b or same_softmax(a, b) for a, b in zip(old, new))


def main():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    archive = subprocess.run(["git", "archive", "HEAD", DIR], cwd=root, check=True, stdout=subprocess.PIPE).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        committed = {os.path.basename(m.name): tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    generated = {}
    for name in os.listdir(os.path.join(root, DIR)):
        with open(os.path.join(root, DIR, name), "rb") as f:
            generated[name] = f.read()

    problems = [f"{n}: committed, but no longer generated" for n in sorted(committed.keys() - generated.keys())]
    problems += [f"{n}: generated, but not committed" for n in sorted(generated.keys() - committed.keys())]
    rounded = 0
    for name in sorted(committed.keys() & generated.keys()):
        if committed[name] == generated[name]:
            continue
        stem, ext = os.path.splitext(name)
        graph = committed.get(stem + ".onnx")
        has_softmax = ext == ".golden" and graph is not None and any(n.op_type == "Softmax" for n in onnx.load_from_string(graph).graph.node)
        if has_softmax and same_golden(committed[name], generated[name]):
            rounded += 1
        else:
            problems.append(f"{name}: differs from the committed file")
    print("\n".join(problems) or f"{len(committed)} files as committed ({rounded} differ only in Softmax's last digits)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
