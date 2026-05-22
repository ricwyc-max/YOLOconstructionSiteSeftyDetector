"""
训练脚本 - 多版本YOLOv8对比训练
基于Ultralytics YOLOv8 的安全帽识别系统
支持多模型版本（n/s/m/l）对比训练，自动保存训练结果和指标对比
"""

import os
import sys
import csv
import time
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ======================== 配置参数 ========================
# 数据集配置
DATA_YAML = "data.yaml"  # 数据集配置文件路径
EPOCHS = 50              # 训练轮数（原始模型使用了100轮，为加快对比可减少）
IMG_SIZE = 640           # 输入图片尺寸
BATCH_SIZE = 16          # 批次大小（根据GPU显存调整）
PATIENCE = 10            # 早停 patience
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 自动选择设备
WORKERS = 4              # 数据加载线程数

# 要训练的模型版本列表
# 版本说明: n=nano(最小/快), s=small, m=medium, l=large(最大/准)
MODEL_VERSIONS = ["yolov8n", "yolov8s", "yolov8m", "yolov8l"]

# 输出目录
RESULTS_DIR = "archive/comparison_results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def train_model(version_name: str, epochs: int = EPOCHS) -> dict:
    """
    训练单个YOLOv8模型并返回训练结果指标

    Args:
        version_name: 模型版本名 (e.g., "yolov8n")
        epochs: 训练轮数

    Returns:
        包含训练指标的字典
    """
    print(f"\n{'='*60}")
    print(f"开始训练模型: {version_name}")
    print(f"设备: {DEVICE}")
    print(f"{'='*60}\n")

    # 初始化模型（使用预训练权重）
    model_path = f"{version_name}.pt"
    model = YOLO(model_path)

    # 开始训练
    start_time = time.time()
    results = model.train(
        data=DATA_YAML,
        epochs=epochs,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        device=DEVICE,
        workers=WORKERS,
        project=RESULTS_DIR,
        name=f"{version_name}_train",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",           # 使用AdamW优化器（比SGD收敛更快）
        lr0=0.001,                   # 初始学习率
        warmup_epochs=3,             # 预热轮数
        cos_lr=True,                 # 余弦学习率衰减
        close_mosaic=10,             # 最后10轮关闭mosaic增强
        verbose=True,
    )
    train_time = time.time() - start_time

    # 获取最佳指标
    # 从results.csv中读取
    metrics_path = os.path.join(RESULTS_DIR, f"{version_name}_train", "results.csv")
    best_metrics = extract_best_metrics(metrics_path)

    best_metrics["version"] = version_name
    best_metrics["train_time_min"] = round(train_time / 60, 2)
    best_metrics["model_size"] = get_model_size(version_name)

    # 验证集评估
    print(f"\n在验证集上评估 {version_name}...")
    val_results = model.val(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=RESULTS_DIR,
        name=f"{version_name}_val",
        exist_ok=True,
    )

    # 提取验证指标
    best_metrics["val_map50"] = round(val_results.box.map50, 4)
    best_metrics["val_map50_95"] = round(val_results.box.map, 4)
    best_metrics["val_precision"] = round(val_results.box.p, 4)
    best_metrics["val_recall"] = round(val_results.box.r, 4)

    print(f"\n{version_name} 训练完成!")
    print(f"  训练耗时: {best_metrics['train_time_min']:.2f} 分钟")
    print(f"  mAP50: {best_metrics['val_map50']:.4f}")
    print(f"  mAP50-95: {best_metrics['val_map50_95']:.4f}")
    print(f"  精确率: {best_metrics['val_precision']:.4f}")
    print(f"  召回率: {best_metrics['val_recall']:.4f}")

    return best_metrics


def extract_best_metrics(csv_path: str) -> dict:
    """
    从训练结果的CSV文件中提取最佳指标（基于mAP50）

    Args:
        csv_path: results.csv 文件路径

    Returns:
        包含最佳指标的字典
    """
    if not os.path.exists(csv_path):
        print(f"警告: 未找到 {csv_path}，返回空指标")
        return {
            "best_epoch": 0,
            "best_mAP50": 0.0,
            "best_mAP50_95": 0.0,
            "best_precision": 0.0,
            "best_recall": 0.0,
        }

    with open(csv_path, "r") as f:
        content = f.read()

    lines = content.strip().split("\n")
    if len(lines) < 2:
        return {
            "best_epoch": 0,
            "best_mAP50": 0.0,
            "best_mAP50_95": 0.0,
            "best_precision": 0.0,
            "best_recall": 0.0,
        }

    headers = [h.strip() for h in lines[0].split(",")]
    best = None
    best_epoch = 0

    for line in lines[1:]:
        vals = [v.strip() for v in line.split(",")]
        if len(vals) != len(headers):
            continue
        row = dict(zip(headers, vals))
        try:
            mAP50 = float(row["metrics/mAP50(B)"])
            epoch = int(row["epoch"])
            if best is None or mAP50 > best:
                best = mAP50
                best_epoch = epoch
                best_metrics = {
                    "best_epoch": epoch,
                    "best_mAP50": round(mAP50, 4),
                    "best_mAP50_95": round(float(row["metrics/mAP50-95(B)"]), 4),
                    "best_precision": round(float(row["metrics/precision(B)"]), 4),
                    "best_recall": round(float(row["metrics/recall(B)"]), 4),
                }
        except (ValueError, KeyError):
            continue

    return best_metrics if best_metrics else {
        "best_epoch": 0,
        "best_mAP50": 0.0,
        "best_mAP50_95": 0.0,
        "best_precision": 0.0,
        "best_recall": 0.0,
    }


def get_model_size(version_name: str) -> str:
    """
    返回模型的参数量级描述
    """
    sizes = {
        "yolov8n": "nano (3.2M params)",
        "yolov8s": "small (11.2M params)",
        "yolov8m": "medium (25.9M params)",
        "yolov8l": "large (43.7M params)",
    }
    return sizes.get(version_name, "unknown")


def save_comparison_results(all_results: list):
    """
    保存所有模型的对比结果到CSV文件
    """
    csv_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    fieldnames = [
        "version", "model_size", "best_epoch", "best_mAP50", "best_mAP50_95",
        "best_precision", "best_recall", "val_map50", "val_map50_95",
        "val_precision", "val_recall", "train_time_min"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in all_results:
            writer.writerow(result)

    print(f"\n对比结果已保存到: {csv_path}")


def print_comparison_table(all_results: list):
    """
    打印格式化的对比表格
    """
    print("\n" + "=" * 90)
    print("YOLOv8 多版本对比结果")
    print("=" * 90)
    print(f"{'版本':<12} {'参数量':<22} {'mAP50':<10} {'mAP50-95':<12} {'精确率':<10} {'召回率':<10} {'耗时(min)':<12}")
    print("-" * 90)
    for r in all_results:
        print(f"{r['version']:<12} {r['model_size']:<22} {r['val_map50']:<10} {r['val_map50_95']:<12} {r['val_precision']:<10} {r['val_recall']:<10} {r['train_time_min']:<12}")
    print("=" * 90)


def main():
    """主函数：依次训练所有模型版本并对比"""
    print("YOLOv8 多版本对比训练")
    print(f"数据集: {DATA_YAML}")
    print(f"训练轮数: {EPOCHS}")
    print(f"批次大小: {BATCH_SIZE}")
    print(f"设备: {DEVICE}")
    print(f"模型版本: {', '.join(MODEL_VERSIONS)}")
    print(f"结果保存目录: {RESULTS_DIR}")
    print("\n开始训练...")

    all_results = []

    for version in MODEL_VERSIONS:
        try:
            metrics = train_model(version)
            all_results.append(metrics)
        except Exception as e:
            print(f"训练 {version} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue

    if all_results:
        # 保存对比结果
        save_comparison_results(all_results)
        # 打印对比表格
        print_comparison_table(all_results)

        # 找出最佳模型
        best = max(all_results, key=lambda x: x["val_map50"])
        print(f"\n最佳模型: {best['version']} (mAP50={best['val_map50']:.4f})")
    else:
        print("\n没有模型成功完成训练。")

    print("\n训练完成！")


if __name__ == "__main__":
    main()
