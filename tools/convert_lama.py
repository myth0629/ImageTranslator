"""만화용 LaMa ONNX를 DirectML(GPU)에서도 돌아가게 변환한다. (배포용 모델을 만들 때만 사용)

  pip install onnx onnxruntime
  python tools/convert_lama.py lama-manga.onnx lama-manga-dml.onnx

원본: https://huggingface.co/mayocream/lama-manga-onnx (Apache-2.0)
      ← https://huggingface.co/dreMaz/AnimeMangaInpainting (MIT)

DirectML은 (M,N) @ (1,C,H,N,1) 꼴의 5차원 MatMul을 처리하지 못한다. 같은 계산인
(1,C,H,N) @ (N,M)으로 바꾸고, 배치를 1로 고정해 상수를 미리 계산해 둔다. 결과는 같다.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def convert(src: str, dst: str) -> int:
    with tempfile.TemporaryDirectory() as td:
        folded = str(Path(td) / "folded.onnx")
        so = ort.SessionOptions()
        so.add_free_dimension_override_by_name("batch", 1)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = folded
        ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
        model = onnx.load(folded)
    for i in model.graph.input:
        i.type.tensor_type.shape.dim[0].dim_value = 1
    model = onnx.shape_inference.infer_shapes(model)
    g = model.graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*g.value_info, *g.input, *g.output]}
    consts = {t.name: t for t in g.initializer}
    g.initializer.append(numpy_helper.from_array(np.array([-1], np.int64), "last_axis"))
    nodes, count = [], 0
    for n in g.node:
        a, b = (n.input[0], n.input[1]) if n.op_type == "MatMul" else ("", "")
        shape = shapes.get(b, [])
        if a in consts and len(consts[a].dims) == 2 and len(shape) == 5 and shape[-1] == 1:
            t = a + "_T"
            if t not in consts:
                consts[t] = numpy_helper.from_array(numpy_helper.to_array(consts[a]).T.copy(), t)
                g.initializer.append(consts[t])
            p = f"mm4d_{count}"
            count += 1
            nodes += [
                helper.make_node("Squeeze", [b, "last_axis"], [p + "_s"]),
                helper.make_node("MatMul", [p + "_s", t], [p + "_m"]),
                helper.make_node("Unsqueeze", [p + "_m", "last_axis"], [n.output[0]]),
            ]
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    del g.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return count


if __name__ == "__main__":
    print(f"MatMul {convert(sys.argv[1], sys.argv[2])}개 변환 → {sys.argv[2]}")
