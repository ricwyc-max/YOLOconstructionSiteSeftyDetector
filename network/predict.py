"""
预测脚本 - 使用训练好的YOLOv8模型进行安全帽识别推理
支持图片、视频等多种输入源，输出可视化检测结果
"""

import os
import argparse
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


# ======================== 类别名称与颜色 ========================
CLASS_NAMES = {
    0: "Hardhat",        # 安全帽
    1: "Mask",           # 口罩
    2: "NO-Hardhat",     # 未戴安全帽
    3: "NO-Mask",        # 未戴口罩
    4: "NO-Safety Vest", # 未穿安全背心
    5: "Person",         # 人员
    6: "Safety Cone",    # 安全锥
    7: "Safety Vest",    # 安全背心
    8: "machinery",      # 机械
    9: "vehicle",        # 车辆
}

# 为每个类别分配BGR颜色
CLASS_COLORS = {
    0: (0, 255, 0),      # Hardhat - 绿色（安全）
    1: (255, 255, 0),    # Mask - 浅蓝
    2: (0, 0, 255),      # NO-Hardhat - 红色（危险）
    3: (0, 165, 255),    # NO-Mask - 橙色
    4: (255, 0, 255),    # NO-Safety Vest - 紫色
    5: (255, 255, 255),  # Person - 白色
    6: (0, 255, 255),    # Safety Cone - 黄色
    7: (255, 128, 0),    # Safety Vest - 蓝色
    8: (128, 128, 128),  # machinery - 灰色
    9: (128, 0, 128),    # vehicle - 深紫
}

# 默认配置
DEFAULT_MODEL = "archive/comparison_results/yolov8m_train/weights/best.pt"
DEFAULT_CONF = 0.25      # 置信度阈值
DEFAULT_IOU = 0.45       # IOU阈值
DEFAULT_INPUT = "archive/css-data/test/images"
DEFAULT_OUTPUT = "archive/predictions"


def load_model(model_path: str) -> YOLO:
    """
    加载训练好的YOLOv8模型

    Args:
        model_path: 模型权重文件路径

    Returns:
        YOLO模型实例
    """
    if not os.path.exists(model_path):
        # 尝试使用官方预训练模型
        model_path = model_path.split("/")[-1]  # 提取文件名
        print(f"未找到权重文件，使用预训练模型: {model_path}")
    else:
        print(f"加载模型: {model_path}")

    return YOLO(model_path)


def predict_image(model: YOLO, image_path: str, conf_thres: float,
                  iou_thres: float, save_dir: str, show: bool = False):
    """
    对单张图片进行预测

    Args:
        model: YOLO模型
        image_path: 输入图片路径
        conf_thres: 置信度阈值
        iou_thres: IOU阈值
        save_dir: 结果保存目录
        show: 是否显示结果

    Returns:
        检测结果对象
    """
    results = model.predict(
        source=image_path,
        conf=conf_thres,
        iou=iou_thres,
        imgsz=640,
        save=True,
        project=save_dir,
        name="predictions",
        exist_ok=True,
    )

    # 统计检测结果
    if results and len(results) > 0:
        result = results[0]
        num_detections = len(result.boxes) if result.boxes else 0

        # 统计各类别数量
        class_counts = {}
        if result.boxes:
            for cls_id in result.boxes.cls:
                cls_name = CLASS_NAMES.get(int(cls_id), f"class_{int(cls_id)}")
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

        filename = os.path.basename(image_path)
        print(f"  [{filename}] 检测到 {num_detections} 个目标: {class_counts}")

    return results


def predict_image_folder(model: YOLO, folder_path: str, conf_thres: float,
                         iou_thres: float, save_dir: str):
    """
    对文件夹中所有图片进行预测

    Args:
        model: YOLO模型
        folder_path: 输入图片文件夹路径
        conf_thres: 置信度阈值
        iou_thres: IOU阈值
        save_dir: 结果保存目录
    """
    # 支持的图片格式
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    image_files = [
        f for f in os.listdir(folder_path)
        if Path(f).suffix.lower() in image_exts
    ]

    if not image_files:
        print(f"未在 {folder_path} 中找到图片文件")
        return

    print(f"\n在 {len(image_files)} 张图片上进行预测...")

    results_list = model.predict(
        source=folder_path,
        conf=conf_thres,
        iou=iou_thres,
        imgsz=640,
        save=True,
        project=save_dir,
        name="predictions",
        exist_ok=True,
    )

    # 统计总体检测结果
    total_detections = 0
    overall_class_counts = {}

    for result in results_list:
        if result.boxes:
            n = len(result.boxes)
            total_detections += n
            for cls_id in result.boxes.cls:
                cls_name = CLASS_NAMES.get(int(cls_id), f"class_{int(cls_id)}")
                overall_class_counts[cls_name] = overall_class_counts.get(cls_name, 0) + 1

    print(f"\n预测完成！共处理 {len(results_list)} 张图片")
    print(f"总检测目标数: {total_detections}")
    print("各类别检测统计:")
    for cls_name, count in sorted(overall_class_counts.items()):
        print(f"  {cls_name}: {count}")
    print(f"结果已保存到: {os.path.join(save_dir, 'predictions')}")


def predict_video(model: YOLO, video_path: str, conf_thres: float,
                  iou_thres: float, save_dir: str):
    """
    对视频进行预测

    Args:
        model: YOLO模型
        video_path: 输入视频路径
        conf_thres: 置信度阈值
        iou_thres: IOU阈值
        save_dir: 结果保存目录
    """
    if not os.path.exists(video_path):
        print(f"错误: 视频文件不存在: {video_path}")
        return

    print(f"\n处理视频: {video_path}")
    results = model.predict(
        source=video_path,
        conf=conf_thres,
        iou=iou_thres,
        imgsz=640,
        save=True,
        project=save_dir,
        name="video_predictions",
        exist_ok=True,
        stream=True,
    )

    frame_count = 0
    for _ in results:
        frame_count += 1

    print(f"视频处理完成！共处理 {frame_count} 帧")
    print(f"结果已保存到: {os.path.join(save_dir, 'video_predictions')}")


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 安全帽识别预测工具")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"模型权重路径 (默认: {DEFAULT_MODEL})")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT,
                        help=f"输入源: 图片路径/文件夹路径/视频路径 (默认: {DEFAULT_INPUT})")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT,
                        help=f"输出目录 (默认: {DEFAULT_OUTPUT})")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF,
                        help=f"置信度阈值 (默认: {DEFAULT_CONF})")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU,
                        help=f"IOU阈值 (默认: {DEFAULT_IOU})")
    parser.add_argument("--show", action="store_true",
                        help="是否显示检测结果")

    args = parser.parse_args()

    # 加载模型
    model = load_model(args.model)

    # 确保输出目录存在
    os.makedirs(args.output, exist_ok=True)

    # 判断输入源类型
    if os.path.isfile(args.input):
        ext = Path(args.input).suffix.lower()
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

        if ext in video_exts:
            predict_video(model, args.input, args.conf, args.iou, args.output)
        elif ext in image_exts:
            predict_image(model, args.input, args.conf, args.iou, args.output, args.show)
        else:
            print(f"不支持的文件格式: {ext}")
    elif os.path.isdir(args.input):
        # 检查目录中是否有图片
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
        has_images = any(
            Path(f).suffix.lower() in image_exts
            for f in os.listdir(args.input)
        )
        if has_images:
            predict_image_folder(model, args.input, args.conf, args.iou, args.output)
        else:
            print(f"目录 {args.input} 中没有找到图片文件")
    else:
        print(f"输入路径不存在: {args.input}")


if __name__ == "__main__":
    main()
