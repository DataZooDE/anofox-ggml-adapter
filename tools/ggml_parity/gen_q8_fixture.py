# /// script
# requires-python = ">=3.10"
# dependencies = ["onnx==1.23.2", "numpy==2.5.5"]
# ///
"""Small encoder for q8/f32 parity (not an ONNX op golden)."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

rng = np.random.default_rng(42)
inits = [nh.from_array(rng.standard_normal(shape).astype(np.float32) * scale, name)
         for name, shape, scale in [("embedding", (128, 64), 1), ("projection", (64, 64), .125), ("output", (64, 64), .125)]]
for name, data in {"gamma": np.ones(64, np.float32), "beta": np.zeros(64, np.float32),
                   "heads": np.array([1, 1, 4, 64], np.int64), "flat": np.array([1, 4, 64], np.int64),
                   "scale": np.array(.125, np.float32), "sqrt2": np.array(np.sqrt(2), np.float32),
                   "one": np.array(1, np.float32), "half": np.array(.5, np.float32)}.items():
    inits.append(nh.from_array(data, name))
nodes = []
def node(op, inputs, output, **attrs):
    nodes.append(h.make_node(op, inputs.split(), [output], name=output, **attrs))
node("Gather", "embedding ids", "embedded", axis=0)
node("MatMul", "embedded projection", "projected")
node("LayerNormalization", "projected gamma beta", "normalized", axis=-1, epsilon=1e-5)
node("Reshape", "normalized heads", "q")
node("Transpose", "q", "kt", perm=[0, 1, 3, 2])
node("MatMul", "q kt", "scores")
node("Mul", "scores scale", "scaled")
node("Softmax", "scaled", "prob", axis=-1)
node("MatMul", "prob q", "attended")
node("Reshape", "attended flat", "x")
node("Div", "x sqrt2", "div")
node("Erf", "div", "erf")
node("Add", "erf one", "add")
node("Mul", "x add", "mul")
node("Mul", "mul half", "gelu")
node("MatMul", "gelu output", "y")
graph = h.make_graph(nodes, "q8_encoder", [h.make_tensor_value_info("ids", T.INT64, [1, 4])],
                     [h.make_tensor_value_info("y", T.FLOAT, [1, 4, 64])], initializer=inits)
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
onnx.checker.check_model(model)
path = Path(__file__).resolve().parents[2] / "test/fixtures/q8/encoder.onnx"
path.parent.mkdir(exist_ok=True)
onnx.save(model, path)
