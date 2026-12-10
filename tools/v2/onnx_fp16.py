"""Convert a LeafTrace U-Net ONNX to fp16 (fp32 input/output kept) and compare it on CPU.

onnxconverter-common leaves the exporter's internal ``Cast(to=float)`` nodes (the
"same"-padding arithmetic in the stem) pointing at float, which breaks loading.
They are retargeted to float16; only casts that feed a graph output stay float.

Needs ``onnx``, ``onnxconverter-common`` and ``onnxruntime`` (kept out of the
project dependencies; use a separate venv).

Usage: python tools/v2/onnx_fp16.py <fp32.onnx> <fp16.onnx> [input.bin ...]
Each input.bin is a raw float32 tensor of shape (1, 3, 256, 256).
"""

from __future__ import annotations

import hashlib
import sys
import warnings
from pathlib import Path


def convert(src: Path, dst: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    m16 = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True, disable_shape_infer=True)
    outputs = {o.name for o in m16.graph.output}
    for node in m16.graph.node:
        if node.op_type != "Cast" or node.output[0] in outputs:
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT:
                attr.i = onnx.TensorProto.FLOAT16
    del m16.graph.value_info[:]
    onnx.save(m16, str(dst))


def compare(src: Path, dst: Path, inputs: list[Path]) -> None:
    import numpy as np
    import onnxruntime as ort

    s32 = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    s16 = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    name = s32.get_inputs()[0].name
    for p in inputs:
        x = np.fromfile(p, np.float32).reshape(1, 3, 256, 256)
        a = s32.run(None, {name: x})[0][0]
        b = s16.run(None, {s16.get_inputs()[0].name: x})[0][0]
        ca, cb = a.argmax(0), b.argmax(0)

        def ratio(c: np.ndarray) -> float:
            return float(100.0 * (c == 2).sum() / max(1, int((c >= 1).sum())))

        inter = int(((ca == 2) & (cb == 2)).sum())
        union = int(((ca == 2) | (cb == 2)).sum())
        iou = inter / union if union else 1.0
        print(f"{p.name}: ratio {ratio(ca):.4f} -> {ratio(cb):.4f}, lesion IoU {iou:.5f}, "
              f"max |logit diff| {float(np.abs(a - b).max()):.4f}")


def main() -> None:
    warnings.filterwarnings("ignore")
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    convert(src, dst)
    print("fp16 sha256", hashlib.sha256(dst.read_bytes()).hexdigest(), dst.stat().st_size, "bytes")
    compare(src, dst, [Path(p) for p in sys.argv[3:]])


if __name__ == "__main__":
    main()
