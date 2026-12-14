# -*- coding: utf-8 -*-
"""将生产用 YOLO26x-Pose 与 ConvNeXt-Tiny 朝向权重离线导出为静态输入 ONNX 模型与清单。"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import onnx
import torch
from torchvision import models
from ultralytics import YOLO


def export_pose_model(
    source_pt: Path,
    output_onnx: Path,
    imgsz: int,
    opset: int,
) -> dict[str, object]:
    model = YOLO(str(source_pt))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            dynamic=False,
            simplify=False,
        )
    )
    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != output_onnx.resolve():
        shutil.move(str(exported), str(output_onnx))

    proto = onnx.load(str(output_onnx))
    inputs = [
        {
            "name": item.name,
            "shape": [
                dim.dim_value if dim.HasField("dim_value") else -1
                for dim in item.type.tensor_type.shape.dim
            ],
        }
        for item in proto.graph.input
    ]
    outputs = [
        {
            "name": item.name,
            "shape": [
                dim.dim_value if dim.HasField("dim_value") else -1
                for dim in item.type.tensor_type.shape.dim
            ],
        }
        for item in proto.graph.output
    ]
    return {
        "file": output_onnx.name,
        "input_size": imgsz,
        "inputs": inputs,
        "outputs": outputs,
    }


def export_orientation_model(
    checkpoint_pt: Path,
    output_onnx: Path,
    opset: int,
) -> dict[str, object]:
    checkpoint = torch.load(checkpoint_pt, map_location="cpu")
    class_names = list(checkpoint["class_names"])
    image_size = int(checkpoint["image_size"])

    model = models.convnext_tiny(weights=None)
    classifier = model.classifier[2]
    model.classifier[2] = torch.nn.Linear(classifier.in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(output_onnx),
        input_names=["images"],
        output_names=["logits"],
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    proto = onnx.load(str(output_onnx))
    outputs = [
        {
            "name": item.name,
            "shape": [
                dim.dim_value if dim.HasField("dim_value") else -1
                for dim in item.type.tensor_type.shape.dim
            ],
        }
        for item in proto.graph.output
    ]
    return {
        "file": output_onnx.name,
        "image_size": image_size,
        "class_names": class_names,
        "outputs": outputs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="导出 SmartBackground 所需静态 ONNX 模型")
    parser.add_argument(
        "--pose-pt",
        type=Path,
        default=Path(r"E:\Projects\ModManager\python\model-cache\yolo26x-pose.pt"),
        help="YOLO 姿态模型 .pt 路径",
    )
    parser.add_argument(
        "--orientation-pt",
        type=Path,
        default=Path(r"E:\Projects\ModManager\python\orientation-model\best.pt"),
        help="ConvNeXt-Tiny 朝向模型 .pt 路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / ".smart-background" / "models",
        help="导出目录（默认写入 ~/.smart-background/models）",
    )
    parser.add_argument("--pose-imgsz", type=int, default=640, help="姿态模型静态输入边长")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset 版本")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pose_meta = export_pose_model(
        args.pose_pt,
        args.output_dir / "yolo26x-pose.onnx",
        args.pose_imgsz,
        args.opset,
    )
    print("姿态模型导出完成：", json.dumps(pose_meta, ensure_ascii=False))

    orientation_meta = None
    if args.orientation_pt.is_file():
        orientation_meta = export_orientation_model(
            args.orientation_pt,
            args.output_dir / "orientation-best.onnx",
            args.opset,
        )
        print("朝向模型导出完成：", json.dumps(orientation_meta, ensure_ascii=False))

    manifest = {
        "version": 1,
        "pose": pose_meta,
        "orientation": orientation_meta,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"清单已写入：{manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
