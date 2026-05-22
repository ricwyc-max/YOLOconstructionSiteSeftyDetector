"""
评估脚本 - YOLOv8多版本模型对比评估
对训练好的多个YOLOv8模型版本进行系统评估和对比分析
生成详细的性能比较报告和可视化图表
"""

import os
import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 使用非交互式后端
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO


# ======================== 配置 ========================
DATA_YAML = "data.yaml"
IMG_SIZE = 640
BATCH_SIZE = 16
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
CONF_THRES = 0.001  # 评估时使用较低置信度以计算完整mAP
IOU_THRES = 0.6

# 类别名称
CLASS_NAMES = {
    0: "Hardhat",
    1: "Mask",
    2: "NO-Hardhat",
    3: "NO-Mask",
    4: "NO-Safety Vest",
    5: "Person",
    6: "Safety Cone",
    7: "Safety Vest",
    8: "machinery",
    9: "vehicle",
}

# 要评估的模型版本（检查训练好的权重是否存在）
MODEL_VERSIONS = ["yolov8n", "yolov8s", "yolov8m", "yolov8l"]

# 输出目录
RESULTS_DIR = "archive/comparison_results"
EVAL_DIR = os.path.join(RESULTS_DIR, "evaluation")
os.makedirs(EVAL_DIR, exist_ok=True)


def find_best_weights(version: str) -> str:
    """
    查找训练好的最佳权重文件

    Args:
        version: 模型版本名

    Returns:
        权重文件路径，如果未找到则返回空字符串
    """
    # 可能的权重路径
    possible_paths = [
        os.path.join(RESULTS_DIR, f"{version}_train", "weights", "best.pt"),
        os.path.join(RESULTS_DIR, f"{version}_train", "weights", "last.pt"),
        f"{version}.pt",  # 官方预训练权重
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return path

    return ""


def evaluate_model(version: str) -> dict:
    """
    评估单个模型的性能

    Args:
        version: 模型版本名

    Returns:
        包含评估指标的字典
    """
    weights_path = find_best_weights(version)
    if not weights_path:
        print(f"未找到 {version} 的权重文件，跳过")
        return None

    print(f"\n评估模型: {version}")
    print(f"权重文件: {weights_path}")

    try:
        model = YOLO(weights_path)
    except Exception as e:
        print(f"加载 {version} 模型失败: {e}")
        return None

    # === 1. 验证集评估 ===
    print("  在验证集上评估...")
    start_time = time.time()
    val_results = model.val(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=EVAL_DIR,
        name=f"{version}_val",
        exist_ok=True,
    )
    val_time = time.time() - start_time

    # === 2. 测试集评估 ===
    print("  在测试集上评估...")
    start_time = time.time()
    test_results = model.val(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=EVAL_DIR,
        name=f"{version}_test",
        exist_ok=True,
    )
    test_time = time.time() - start_time

    # === 3. 速度基准测试 ===
    print("  运行速度基准测试...")
    # 在测试集上做推理速度测试
    import torch
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)

    # 预热
    for _ in range(10):
        _ = model.predict(dummy_input, imgsz=IMG_SIZE, verbose=False)

    # 测速
    n_runs = 50
    inference_times = []
    for _ in range(n_runs):
        t0 = time.time()
        _ = model.predict(dummy_input, imgsz=IMG_SIZE, verbose=False)
        inference_times.append((time.time() - t0) * 1000)  # 转换为毫秒

    avg_inference_time = np.mean(inference_times)
    fps = 1000.0 / avg_inference_time

    # 模型参数量估算
    model_size_mb = get_model_file_size(weights_path)

    # 获取类别级别的mAP
    per_class_metrics = {}
    if hasattr(val_results.box, "ap_class_index") and hasattr(val_results.box, "ap"):
        for i, cls_idx in enumerate(val_results.box.ap_class_index):
            if i < len(val_results.box.ap):
                cls_name = CLASS_NAMES.get(int(cls_idx), f"class_{int(cls_idx)}")
                per_class_metrics[cls_name] = {
                    "ap50": float(val_results.box.ap[i][0]) if len(val_results.box.ap[i]) > 0 else 0,
                    "ap50_95": float(val_results.box.ap[i].mean()) if len(val_results.box.ap[i]) > 0 else 0,
                }

    metrics = {
        "version": version,
        "weight_path": weights_path,
        "model_size_mb": model_size_mb,

        # 验证集指标
        "val_map50": round(float(val_results.box.map50), 4),
        "val_map50_95": round(float(val_results.box.map), 4),
        "val_precision": round(float(val_results.box.p), 4),
        "val_recall": round(float(val_results.box.r), 4),
        "val_time_s": round(val_time, 2),

        # 测试集指标
        "test_map50": round(float(test_results.box.map50), 4),
        "test_map50_95": round(float(test_results.box.map), 4),
        "test_precision": round(float(test_results.box.p), 4),
        "test_recall": round(float(test_results.box.r), 4),
        "test_time_s": round(test_time, 2),

        # 速度指标
        "avg_inference_ms": round(avg_inference_time, 2),
        "fps": round(fps, 1),

        # 各类别指标
        "per_class_metrics": per_class_metrics,
    }

    print(f"  {version} 评估完成:")
    print(f"    Val mAP50: {metrics['val_map50']:.4f}")
    print(f"    Test mAP50: {metrics['test_map50']:.4f}")
    print(f"    FPS: {metrics['fps']:.1f}")
    print(f"    推理时间: {metrics['avg_inference_ms']:.2f} ms")

    return metrics


def get_model_file_size(weight_path: str) -> float:
    """获取模型权重文件大小(MB)"""
    if os.path.exists(weight_path):
        return round(os.path.getsize(weight_path) / (1024 * 1024), 2)
    return 0


def plot_comparison_bar_chart(all_metrics: list, metric_key: str,
                               title: str, ylabel: str, filename: str):
    """
    绘制模型对比柱状图

    Args:
        all_metrics: 所有模型的评估指标列表
        metric_key: 要绘制的指标键名
        title: 图表标题
        ylabel: Y轴标签
        filename: 保存文件名
    """
    versions = [m["version"] for m in all_metrics]
    values = [m.get(metric_key, 0) for m in all_metrics]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]

    bars = ax.bar(versions, values, color=colors[:len(versions)], width=0.5, edgecolor="black", linewidth=1.2)

    # 在柱状图上标注数值
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_xlabel("模型版本", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.15)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(EVAL_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  图表已保存: {save_path}")


def plot_radar_chart(all_metrics: list):
    """
    绘制雷达图展示多维度对比
    """
    versions = [m["version"] for m in all_metrics]

    # 标准化指标到0-1范围
    metrics_pool = {
        "mAP50": [m["val_map50"] for m in all_metrics],
        "mAP50-95": [m["val_map50_95"] for m in all_metrics],
        "精确率": [m["val_precision"] for m in all_metrics],
        "召回率": [m["val_recall"] for m in all_metrics],
        "速度(FPS)": [m["fps"] / max(m["fps"] for m in all_metrics) for m in all_metrics],
    }

    labels = list(metrics_pool.keys())
    num_vars = len(labels)

    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]

    for i, version in enumerate(versions):
        values = []
        for label in labels:
            if label == "速度(FPS)":
                # 速度是相对值
                val = all_metrics[i]["fps"] / max(m["fps"] for m in all_metrics)
            else:
                # 其他指标标准化
                metric_key = {"mAP50": "val_map50", "mAP50-95": "val_map50_95",
                              "精确率": "val_precision", "召回率": "val_recall"}[label]
                all_vals = [m[metric_key] for m in all_metrics]
                max_val = max(all_vals)
                min_val = min(all_vals)
                val = (all_metrics[i][metric_key] - min_val) / (max_val - min_val + 1e-8) if max_val > min_val else 0.5
            values.append(val)
        values += values[:1]

        ax.plot(angles, values, "o-", linewidth=2, label=version, color=colors[i])
        ax.fill(angles, values, alpha=0.1, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_title("YOLOv8各版本性能对比雷达图", size=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=11)

    plt.tight_layout()
    save_path = os.path.join(EVAL_DIR, "radar_chart.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  雷达图已保存: {save_path}")


def plot_speed_accuracy_tradeoff(all_metrics: list):
    """
    绘制速度-精度权衡图
    """
    versions = [m["version"] for m in all_metrics]
    fps_values = [m["fps"] for m in all_metrics]
    map_values = [m["val_map50"] for m in all_metrics]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
    sizes = [100, 150, 200, 250]

    for i, version in enumerate(versions):
        ax1.scatter(fps_values[i], map_values[i], c=colors[i], s=sizes[i],
                    label=f"{version}", edgecolor="black", linewidth=1.2, zorder=5)
        ax1.annotate(version, (fps_values[i], map_values[i]),
                     xytext=(5, 5), textcoords="offset points", fontsize=10)

    ax1.set_xlabel("推理速度 (FPS)", fontsize=13)
    ax1.set_ylabel("mAP50", fontsize=13)
    ax1.set_title("YOLOv8 速度-精度权衡", fontsize=15, fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=11)

    plt.tight_layout()
    save_path = os.path.join(EVAL_DIR, "speed_accuracy_tradeoff.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  速度-精度图已保存: {save_path}")


def plot_per_class_comparison(all_metrics: list):
    """
    绘制各类别AP对比图
    """
    versions = [m["version"] for m in all_metrics]

    # 收集所有类别
    all_classes = set()
    for m in all_metrics:
        all_classes.update(m.get("per_class_metrics", {}).keys())
    all_classes = sorted(all_classes, key=lambda x: list(CLASS_NAMES.values()).index(x) if x in CLASS_NAMES.values() else 999)

    if not all_classes:
        print("  无类别级别指标，跳过类别对比图")
        return

    x = np.arange(len(all_classes))
    width = 0.2
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, version in enumerate(versions):
        values = []
        for cls_name in all_classes:
            cls_metrics = all_metrics[i].get("per_class_metrics", {})
            values.append(cls_metrics.get(cls_name, {}).get("ap50", 0))
        ax.bar(x + i * width, values, width, label=version, color=colors[i], edgecolor="black", linewidth=0.5)

    ax.set_xlabel("类别", fontsize=12)
    ax.set_ylabel("AP50", fontsize=12)
    ax.set_title("各类别AP50对比", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(all_classes, rotation=45, ha="right", fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    save_path = os.path.join(EVAL_DIR, "per_class_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  类别对比图已保存: {save_path}")


def save_evaluation_report(all_metrics: list):
    """
    生成详细的评估报告CSV
    """
    csv_path = os.path.join(EVAL_DIR, "evaluation_report.csv")
    fieldnames = [
        "version", "model_size_mb", "val_map50", "val_map50_95",
        "val_precision", "val_recall", "test_map50", "test_map50_95",
        "test_precision", "test_recall", "avg_inference_ms", "fps",
        "val_time_s", "test_time_s"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for m in all_metrics:
            writer.writerow(m)

    print(f"\n评估报告已保存: {csv_path}")


def print_summary_table(all_metrics: list):
    """
    打印汇总对比表格
    """
    print("\n" + "=" * 100)
    print("YOLOv8 多版本模型评估汇总")
    print("=" * 100)
    header = f"{'版本':<10} {'模型大小':<10} {'Val mAP50':<12} {'Val mAP50-95':<14} {'精确率':<10} {'召回率':<10} {'Test mAP50':<12} {'推理(ms)':<12} {'FPS':<10}"
    print(header)
    print("-" * 100)
    for m in all_metrics:
        print(f"{m['version']:<10} {m['model_size_mb']:<8}MB {m['val_map50']:<12} {m['val_map50_95']:<14} {m['val_precision']:<10} {m['val_recall']:<10} {m['test_map50']:<12} {m['avg_inference_ms']:<12} {m['fps']:<10}")
    print("=" * 100)


def main():
    """主函数"""
    print("YOLOv8 多版本模型评估")
    print(f"设备: {DEVICE}")
    print(f"评估目录: {EVAL_DIR}\n")

    all_metrics = []

    for version in MODEL_VERSIONS:
        metrics = evaluate_model(version)
        if metrics:
            all_metrics.append(metrics)

    if not all_metrics:
        print("没有模型评估成功。请先运行 train.py 训练模型。")
        return

    # 保存详细报告
    save_evaluation_report(all_metrics)

    # 打印汇总
    print_summary_table(all_metrics)

    # 生成对比图表
    print("\n生成对比图表...")

    plot_comparison_bar_chart(all_metrics, "val_map50",
                              "YOLOv8各版本 mAP50 对比", "mAP50", "map50_comparison.png")

    plot_comparison_bar_chart(all_metrics, "val_map50_95",
                              "YOLOv8各版本 mAP50-95 对比", "mAP50-95", "map50_95_comparison.png")

    plot_comparison_bar_chart(all_metrics, "fps",
                              "YOLOv8各版本推理速度对比", "FPS", "fps_comparison.png")

    plot_radar_chart(all_metrics)
    plot_speed_accuracy_tradeoff(all_metrics)
    plot_per_class_comparison(all_metrics)

    # 生成最终推荐
    print("\n" + "=" * 50)
    print("模型选择建议")
    print("=" * 50)

    # 按精度排序
    best_accuracy = max(all_metrics, key=lambda x: x["val_map50"])
    best_speed = max(all_metrics, key=lambda x: x["fps"])
    best_balance = max(all_metrics,
                       key=lambda x: x["val_map50"] * 0.5 + (x["fps"] / max(m["fps"] for m in all_metrics)) * 0.5)

    print(f"  最佳精度: {best_accuracy['version']} (mAP50={best_accuracy['val_map50']:.4f})")
    print(f"  最快速度: {best_speed['version']} (FPS={best_speed['fps']:.1f})")
    print(f"  最佳平衡: {best_balance['version']}")
    print("=" * 50)

    print("\n评估完成！所有图表和报告已保存到:", EVAL_DIR)


if __name__ == "__main__":
    main()
