"""`anofox.GatedDeltaRule`: the recurrence of Gated DeltaNet linear attention as an ONNX model-local function.

    y = GatedDeltaRule(q, k, v, g, beta)          q, k, v [B, T, H, D] (q and k L2-normalised), g, beta [B, T, H, 1], y [B, T, H, D]

Per sequence and head, with a state S [D, D] that starts at zero, for every token t in order:

    S = exp(g_t) * S;   S = S + k_t (beta_t * (v_t - k_t^T S));   y_t = q_t^T S / sqrt(D)

ONNX has no such op, and a T-step loop in standard ops would be 24 nodes per token. The function's body is a Scan, so ONNX Runtime
(the oracle) and onnx.reference run the graph as it is; the engine recognises the op by name and uses ggml_gated_delta_net.
An exporter emits the node with domain "anofox" and adds `function()` to ModelProto.functions and (DOMAIN, 1) to the opset imports."""
import numpy as np
from onnx import TensorProto, helper, numpy_helper

DOMAIN, NAME = "anofox", "GatedDeltaRule"


def function(opset=18):
    n = helper.make_node

    def c(name, value):
        return n("Constant", [], [name], value=numpy_helper.from_array(value, name))

    f32 = TensorProto.FLOAT
    body = helper.make_graph(
        [
            c("last", np.array([-1], np.int64)), c("row", np.array([-2], np.int64)),
            n("Unsqueeze", ["q_t", "row"], ["q_r"]), n("Unsqueeze", ["k_t", "row"], ["k_r"]), n("Unsqueeze", ["k_t", "last"], ["k_c"]),
            n("Unsqueeze", ["v_t", "row"], ["v_r"]), n("Unsqueeze", ["g_t", "last"], ["g_1"]), n("Unsqueeze", ["b_t", "last"], ["b_1"]),
            n("Exp", ["g_1"], ["decay"]), n("Mul", ["S", "decay"], ["S_d"]), n("MatMul", ["k_r", "S_d"], ["recalled"]),
            n("Sub", ["v_r", "recalled"], ["error"]), n("Mul", ["error", "b_1"], ["delta"]), n("MatMul", ["k_c", "delta"], ["update"]),
            n("Add", ["S_d", "update"], ["S_out"]), n("MatMul", ["q_r", "S_out"], ["y_r"]), n("Squeeze", ["y_r", "row"], ["y_t"]),
        ],
        "gated_delta_step",
        [helper.make_tensor_value_info(x, f32, None) for x in ("S", "q_t", "k_t", "v_t", "g_t", "b_t")],
        [helper.make_tensor_value_info(x, f32, None) for x in ("S_out", "y_t")],
    )
    nodes = [
        n("Shape", ["v"], ["dims"]), c("i_b", np.array([0], np.int64)), c("i_hd", np.array([2, 3], np.int64)), c("i_d", np.array([3], np.int64)),
        n("Gather", ["dims", "i_b"], ["B"]), n("Gather", ["dims", "i_hd"], ["HD"]), n("Gather", ["dims", "i_d"], ["D"]),
        n("Concat", ["B", "HD", "D"], ["state_shape"], axis=0),
        n("ConstantOfShape", ["state_shape"], ["S0"], value=numpy_helper.from_array(np.zeros(1, np.float32), "zero")),
        n("Scan", ["S0", "q", "k", "v", "g", "beta"], ["S_final", "y_raw"], body=body, num_scan_inputs=5, scan_input_axes=[1] * 5,
          scan_output_axes=[1]),
        n("Cast", ["D"], ["D_f"], to=f32), n("Sqrt", ["D_f"], ["root"]), n("Div", ["y_raw", "root"], ["y"]),
    ]
    return helper.make_function(DOMAIN, NAME, ["q", "k", "v", "g", "beta"], ["y"], nodes, [helper.make_opsetid("", opset)])
