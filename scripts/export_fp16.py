# -*- coding: utf-8 -*-
# =================================================
#  ⠀
#   Author: Nuoyan <https://github.com/charminglee>
#   Email : 1279735247@qq.com
#   Date  : 2026-12-17
#  ⠀
# =================================================


"""从现有静态 ONNX 导出 DirectML 半精度副本，保留原始输入输出类型、尺寸和 FP32 权重文件。"""


import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def export_half(source: Path, pose: bool):
    """
    转换 YOLO26x-Pose 主干或完整的 ConvNeXt，检测头保留单精度以兼容 DirectML。
    """
    model = onnx.load(source)
    graph = model.graph
    if pose and not any(n.name.startswith("/model.23/") for n in graph.node):
        raise ValueError("未找到 YOLO26x-Pose 检测头，无法确定精度边界")

    # 仅转换参与半精度运算的权重和常量，Resize 的缩放比例必须保留原类型。
    scales = {n.input[2] for n in graph.node if n.op_type == "Resize"}
    for tensor in graph.initializer:
        if pose and tensor.name.startswith("model.23."):
            continue
        if tensor.data_type == TensorProto.FLOAT:
            values = numpy_helper.to_array(tensor).astype(np.float16)
            tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))

    # 在输入端、检测头入口和分类器输出端插入类型转换，共享同一特征图的转换结果。
    nodes = []
    converted = {}
    features = set()
    input_name = graph.input[0].name
    output_name = graph.output[0].name
    for node in graph.node:
        head = pose and node.name.startswith("/model.23/")
        if not head and node.output[0] not in scales:
            for attr in node.attribute:
                if attr.t.data_type == TensorProto.FLOAT:
                    values = numpy_helper.to_array(attr.t).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(values))
            if node.op_type != "Constant":
                features.update(node.output)

        for index, name in enumerate(node.input):
            if name != input_name and not (head and name in features):
                continue
            if name not in converted:
                target = TensorProto.FLOAT if head else TensorProto.FLOAT16
                converted[name] = name + "_converted"
                nodes.append(helper.make_node("Cast", [name], [converted[name]], to=target))
            node.input[index] = converted[name]

        nodes.append(node)
        if not pose and output_name in node.output:
            node.output[0] = output_name + "_half"
            nodes.append(helper.make_node("Cast", [node.output[0]], [output_name], to=TensorProto.FLOAT))

    # 检查所有算子的类型和形状后输出独立副本。
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    destination = source.with_suffix(".fp16.onnx")
    onnx.save(model, destination)
    print(f"已导出 {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parents[1] / "release")
    directory = parser.parse_args().models_dir
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    export_half(directory / manifest['pose']['file'], True)
    if manifest.get('orientation'):
        export_half(directory / manifest['orientation']['file'], False)
