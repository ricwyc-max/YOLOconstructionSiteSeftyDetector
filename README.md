# YOLO Construction Site Safety Detector

基于 **YOLOv8** 的施工现场安全帽识别系统，使用 Ultralytics 框架实现多版本模型对比训练与评估。

---

## 项目结构

```
├── report.md                              # 完整报告（Markdown格式）
├── README.md                              # 项目说明文件
├── network/                               # 核心代码和数据目录
│   ├── train.py                           # 多版本对比训练脚本（YOLOv8n/s/m/l）
│   ├── predict.py                         # 预测推理脚本
│   ├── evaluate.py                        # 多版本对比评估脚本
│   ├── data.yaml                          # 数据集配置文件
│   ├── generate_report.py                 # DOC报告生成脚本
│   ├── 人工智能大作业报告.doc              # 原始报告文档
│   ├── 人工智能大作业报告_complete.doc     # 完善后的报告文档
│   └── archive/                           # 数据集与训练结果
│       ├── css-data/                      # Construction Site Safety 数据集
│       │   ├── train/                     # 训练集（2605张图片）
│       │   ├── valid/                     # 验证集（114张图片）
│       │   └── test/                      # 测试集（82张图片）
│       ├── results_yolov8n_100e/          # YOLOv8n 100轮训练结果
│       └── comparison_results/            # 多版本对比训练结果（运行train.py后生成）
│           └── evaluation/                # 评估图表和报告（运行evaluate.py后生成）
```

## 数据集

本项目使用 **Construction Site Safety** 数据集，来源于 [Roboflow](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety) 平台。

| 数据集 | 图片数量 | 用途 |
|--------|----------|------|
| 训练集 | 2,605张 | 模型训练 |
| 验证集 | 114张 | 模型调优与早停 |
| 测试集 | 82张 | 模型最终评估 |

**检测类别（10类）：**

| 类别ID | 名称 | 说明 |
|--------|------|------|
| 0 | Hardhat | 已佩戴安全帽 |
| 1 | Mask | 口罩 |
| 2 | NO-Hardhat | 未佩戴安全帽 |
| 3 | NO-Mask | 未戴口罩 |
| 4 | NO-Safety Vest | 未穿安全背心 |
| 5 | Person | 人员 |
| 6 | Safety Cone | 安全锥 |
| 7 | Safety Vest | 安全背心 |
| 8 | machinery | 机械 |
| 9 | vehicle | 车辆 |

## 环境要求

| 软件 | 版本 |
|------|------|
| Python | 3.8+ |
| PyTorch | 1.8+ |
| Ultralytics | 8.0+ |
| OpenCV | 4.x |

## 快速开始

### 1. 环境搭建

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 安装依赖
pip install ultralytics opencv-python numpy matplotlib pyyaml
```

### 2. 数据准备

数据集已放置在 `network/archive/css-data/` 目录下，数据配置文件为 `network/data.yaml`，无需额外下载。

### 3. 模型训练

训练所有YOLOv8版本（n/s/m/l）并进行对比：

```bash
cd network
python train.py
```

训练结果将保存在 `archive/comparison_results/` 目录下。

### 4. 模型评估

对已训练模型进行系统评估，生成对比图表和报告：

```bash
cd network
python evaluate.py
```

### 5. 目标检测

使用训练好的模型进行图片/视频检测：

```bash
# 单张图片检测
python predict.py --input path/to/image.jpg

# 批量检测文件夹
python predict.py --input archive/css-data/test/images

# 使用指定模型和参数
python predict.py --model archive/comparison_results/yolov8m_train/weights/best.pt --conf 0.3
```

## 多版本对比

系统支持对 YOLOv8 四个版本进行对比训练和评估：

| 模型版本 | 参数量 | 特点 | 适用场景 |
|----------|--------|------|----------|
| YOLOv8n | 3.2M | 体积小、速度快 | 移动端/嵌入式设备 |
| YOLOv8s | 11.2M | 速度快、精度适中 | 边缘计算设备 |
| YOLOv8m | 25.9M | 精度与速度平衡 | 服务器端实时检测 |
| YOLOv8l | 43.7M | 精度最高 | 高精度离线检测 |

### 已有训练结果

**YOLOv8n（100轮训练）：**

| 指标 | 数值 |
|------|------|
| 最佳轮数 | 第87轮 |
| mAP50 | 0.8092 |
| mAP50-95 | 0.5021 |
| 精确率 (Precision) | 0.8857 |
| 召回率 (Recall) | 0.7345 |

## 模型选择建议

- **追求速度**（实时视频流）：选择 YOLOv8n 或 YOLOv8s
- **追求精度**（离线/高精度检测）：选择 YOLOv8l
- **追求平衡**（服务器端部署）：选择 YOLOv8m

## 相关资源

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Roboflow Construction Site Safety Dataset](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)
- [YOLO: You Only Look Once](https://arxiv.org/abs/1506.02640)

## 许可证

本项目基于 Apache 许可证，数据集遵循相应的使用条款。
