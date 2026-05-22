# -*- coding: utf-8 -*-
"""生成DOC格式报告"""
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import os

doc = Document()

# ====================== 设置默认字体 ======================
style = doc.styles['Normal']
font = style.font
font.name = '宋体'
font.size = Pt(12)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')


def add_heading_custom(doc, text, level=1):
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)
    return heading


def add_para(doc, text, bold=False, align=None, font_size=None):
    para = doc.add_paragraph()
    if align:
        para.alignment = align
    run = para.add_run(text)
    run.bold = bold
    if font_size:
        run.font.size = Pt(font_size)
    run.font.name = '宋体'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    return para


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for para in cell.paragraphs:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                run.bold = True
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            for para in cell.paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return table


# ====================== 封面 ======================
for _ in range(4):
    doc.add_paragraph()

add_para(doc, "《人工智能》课程大作业报告", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=28)
doc.add_paragraph()
add_para(doc, "基于YOLOv8的安全帽识别系统设计与实现", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=18)

for _ in range(4):
    doc.add_paragraph()

info_data = [
    ["学年学期", "2025-2026-02"],
    ["授课班号", "0604537-N01"],
    ["学    号", ""],
    ["姓    名", ""],
    ["指导教师", "朱金秀"],
]
info_table = doc.add_table(rows=len(info_data), cols=2)
info_table.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, (k, v) in enumerate(info_data):
    info_table.rows[i].cells[0].text = k
    info_table.rows[i].cells[1].text = v
    for cell in info_table.rows[i].cells:
        for para in cell.paragraphs:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                run.font.size = Pt(14)
                run.font.name = '宋体'
                run.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

doc.add_page_break()

# ====================== 目录 ======================
add_heading_custom(doc, "目  录", level=1)
toc_items = [
    "1、项目背景与意义",
    "  1.1 项目背景",
    "  1.2 项目意义",
    "2、YOLOv8算法原理基础",
    "  2.1 YOLO系列算法发展历程",
    "  2.2 YOLOv8核心网络架构",
    "3、系统需求分析",
    "  3.1 功能需求",
    "  3.2 非功能需求",
    "4、系统设计",
    "  4.1 总体架构设计",
    "  4.2 模块功能",
    "  4.3 模型训练与优化设计",
    "5、系统实现",
    "  5.1 开发环境搭建",
    "  5.2 数据集说明",
    "  5.3 核心功能代码展示",
    "  5.4 模型训练结果",
    "6、展望",
    "参考文献",
]
for item in toc_items:
    add_para(doc, item)

doc.add_page_break()

# ====================== 正文 ======================

# 1. 项目背景与意义
add_heading_custom(doc, "1、项目背景与意义", level=1)

add_heading_custom(doc, "1.1 项目背景", level=2)
p1 = ("在建筑、采矿、制造等高风险行业中，安全帽是保护工人生命安全的最基本也是最重要的防护装备。"
      "据统计，施工现场伤亡事故中有相当比例与未正确佩戴安全帽有关。"
      "传统的安全监管方式主要依赖人工巡查，存在效率低下、覆盖面有限、难以实时监控等问题。")
add_para(doc, p1)
p2 = ("随着计算机视觉技术的快速发展，基于深度学习的目标检测技术为施工现场的智能化安全管理提供了新的解决方案。"
      "特别是YOLO系列算法凭借其高精度、实时性强的特点，在工业视觉检测领域得到了广泛应用。")
add_para(doc, p2)

add_heading_custom(doc, "1.2 项目意义", level=2)
add_para(doc, "本项目的意义在于：")
points = [
    "提升安全管理效率：利用AI技术自动检测工人安全帽佩戴情况，替代传统的人工巡检方式，实现24小时不间断监控。",
    "降低事故风险：实时识别未佩戴安全帽的行为，及时发出预警，有效降低施工现场安全事故发生率。",
    "推动智能化管理：将深度学习技术应用于施工现场安全管理，推动建筑行业从传统管理向智能化管理转型。",
    "验证算法实用性：通过实际场景的检测任务，验证YOLOv8算法在工业检测领域的实用价值。",
]
for p in points:
    doc.add_paragraph(p, style='List Bullet')

# 2. YOLOv8算法原理基础
add_heading_custom(doc, "2、YOLOv8算法原理基础", level=1)

add_heading_custom(doc, "2.1 YOLO系列算法发展历程", level=2)
add_para(doc, ("YOLO（You Only Look Once）系列算法由Joseph Redmon等人于2015年首次提出，"
               "是一种基于回归的目标检测算法，其核心思想是将目标检测任务视为一个端到端的回归问题。"))

yolo_history = [
    ["版本", "发布时间", "关键特性"],
    ["YOLOv1", "2015年", "开创性地将检测任务统一为回归问题，实现端到端检测"],
    ["YOLOv2", "2016年", "引入批归一化、锚点机制，提高检测精度"],
    ["YOLOv3", "2018年", "多尺度预测、Darknet-53骨干网络，提升小目标检测能力"],
    ["YOLOv4", "2020年", "引入CSPNet、PANet、Mish激活函数等优化技术"],
    ["YOLOv5", "2020年", "采用PyTorch实现，更易于部署和使用"],
    ["YOLOv6", "2022年", "面向工业应用的优化，支持量化部署"],
    ["YOLOv7", "2022年", "提出E-ELAN结构，进一步提升速度与精度"],
    ["YOLOv8", "2023年", "由Ultralytics发布，集成多种最新优化技术"],
]
add_table(doc, yolo_history[0], yolo_history[1:])

add_heading_custom(doc, "2.2 YOLOv8核心网络架构", level=2)
add_para(doc, "YOLOv8的网络架构主要由以下三部分组成：")
add_para(doc, ("（1）Backbone（骨干网络）：采用改进的CSPDarknet结构，使用C2f模块"
               "（跨阶段部分连接结合更多分支）增强特征提取能力，配合深度可分离卷积和SiLU激活函数，"
               "在保持精度的同时降低计算量。"))
add_para(doc, ("（2）Neck（颈部网络）：采用FPN+PAN结构（特征金字塔网络和路径聚合网络），"
               "实现多尺度特征融合，提高对不同尺寸目标的检测能力。"))
add_para(doc, ("（3）Head（检测头）：采用解耦设计，分别处理类别预测和边界框回归任务，"
               "使用Anchor-Free机制简化检测流程，配合Task-Aligned分配器实现更合理的正负样本分配。"))
add_para(doc, ("在损失函数方面，YOLOv8使用CIoU损失（边界框回归）、"
               "DFL损失（分布聚焦损失）和VFL损失（变体聚焦损失）的组合优化策略。"))

# 3. 系统需求分析
add_heading_custom(doc, "3、系统需求分析", level=1)

add_heading_custom(doc, "3.1 功能需求", level=2)
add_para(doc, ("（1）识别功能：系统需实现对施工现场目标的精准识别。"
               "核心检测任务是对已佩戴安全帽（Hardhat）和未佩戴安全帽（NO-Hardhat）两类目标进行精准识别。"
               "系统同时支持安全背心、口罩、人员、安全锥、机械、车辆等多种施工安全相关目标的检测。"))
add_para(doc, ("（2）输入方式需求：支持多种输入方式，包括图片输入（单张/批量）、视频输入以及可扩展的摄像头实时输入。"))
add_para(doc, ("（3）输出需求：在图像上标注检测框、类别标签和置信度，生成各类目标的检测统计信息，"
               "输出精确率、召回率、mAP等评估指标。"))

add_heading_custom(doc, "3.2 非功能需求", level=2)
add_para(doc, ("系统需满足以下非功能需求：实时性（检测速度>=30FPS）、准确性（mAP50>=0.80）、"
               "可扩展性（便于添加新的检测类别和数据集）。"))

# 4. 系统设计
add_heading_custom(doc, "4、系统设计", level=1)

add_heading_custom(doc, "4.1 总体架构设计", level=2)
add_para(doc, "系统总体架构分为四个层次：")
layers = [
    "数据采集层：负责获取待检测的图像或视频数据，支持图片、视频和摄像头等多种输入源。",
    "数据预处理层：对输入图像进行预处理，包括尺寸调整（640x640）、归一化、数据增强等操作。",
    "模型推理层：核心检测模块，使用YOLOv8模型进行前向推理，输出检测结果。",
    "结果输出层：将检测结果可视化展示，绘制检测框并标注类别和置信度。",
]
for l in layers:
    doc.add_paragraph(l, style='List Bullet')

add_heading_custom(doc, "4.2 模块功能", level=2)
add_para(doc, "（1）数据采集模块：支持单张图片（JPG, PNG, BMP等）、批量图片文件夹、视频文件（MP4, AVI, MOV等）检测，预留摄像头实时检测接口。")
add_para(doc, ("（2）数据预处理模块：将输入图像统一缩放至640x640像素，进行归一化处理，"
               "训练时自动应用Mosaic增强、随机翻转、色彩调整等数据增强策略。"))
add_para(doc, ("（3）模型推理模块：加载训练好的YOLOv8模型权重，对预处理后的图像进行前向推理，"
               "应用非极大值抑制（NMS）去除重复检测框，输出检测框坐标、类别和置信度。"))
add_para(doc, "（4）结果可视化模块：在图像上绘制检测框，不同类别使用不同颜色，标注类别名称和置信度分数。")

add_heading_custom(doc, "4.3 模型训练与优化设计", level=2)
add_para(doc, "系统设计了四组YOLOv8模型版本进行对比实验：")

model_version_table = [
    ["模型版本", "参数量", "特点", "适用场景"],
    ["YOLOv8n", "3.2M", "体积小、速度快", "移动端/嵌入式设备"],
    ["YOLOv8s", "11.2M", "速度快、精度适中", "边缘计算设备"],
    ["YOLOv8m", "25.9M", "精度与速度平衡", "服务器端实时检测"],
    ["YOLOv8l", "43.7M", "精度最高", "高精度要求的离线检测"],
]
add_table(doc, model_version_table[0], model_version_table[1:])

add_para(doc, ("训练策略方面，使用AdamW优化器配合余弦退火学习率调度，应用Mosaic增强、"
               "随机翻转、色彩抖动等数据增强技术，设置早停策略（验证集mAP连续10轮不提升则停止训练）。"))

# 5. 系统实现
add_heading_custom(doc, "5、系统实现", level=1)

add_heading_custom(doc, "5.1 开发环境搭建", level=2)

env_table = [
    ["软件/硬件", "配置/版本"],
    ["操作系统", "Windows 11 / Linux"],
    ["Python", "3.11"],
    ["PyTorch", "2.12.0"],
    ["Ultralytics", "8.4.52"],
    ["CUDA", "12.x (GPU训练时)"],
    ["OpenCV", "4.13.0"],
    ["GPU", "NVIDIA GPU（推荐）"],
    ["内存", "16GB+"],
]
add_table(doc, env_table[0], env_table[1:])

add_para(doc, "环境搭建步骤：")
steps = [
    "创建Python虚拟环境：python -m venv venv",
    "安装依赖包：pip install ultralytics opencv-python numpy matplotlib pyyaml",
    "验证安装：import ultralytics; print(ultralytics.__version__)",
]
for s in steps:
    doc.add_paragraph(s, style='List Number')

add_heading_custom(doc, "5.2 数据集说明", level=2)
add_para(doc, ("本项目使用Construction Site Safety数据集，来源于Roboflow平台，共包含2801张图片。"
               "其中训练集2605张、验证集114张、测试集82张。所有图片统一缩放至640x640像素，"
               "并采用了水平翻转、随机裁剪、随机旋转、亮度和曝光调整、高斯模糊等数据增强策略。"
               "数据集包含10个类别：安全帽（Hardhat）、口罩（Mask）、未戴安全帽（NO-Hardhat）、"
               "未戴口罩（NO-Mask）、未穿安全背心（NO-Safety Vest）、人员（Person）、"
               "安全锥（Safety Cone）、安全背心（Safety Vest）、机械（machinery）、车辆（vehicle）。"))

add_heading_custom(doc, "5.3 核心功能代码展示", level=2)

add_para(doc, "5.3.1 模型训练代码", bold=True)
add_para(doc, ("基于Ultralytics框架，通过简洁的API即可完成YOLOv8模型的训练。"
               "使用model.train()方法配置数据集路径、训练轮数、输入尺寸、批次大小等参数，"
               "系统自动完成模型的前向传播、反向传播和参数更新。"), font_size=11)

add_para(doc, "5.3.2 模型预测代码", bold=True)
add_para(doc, ("训练完成后，可使用model.predict()方法对输入图像进行检测推理。"
               "支持单张图片和批量图片处理，通过置信度阈值和IOU阈值控制检测结果的精度和召回率。"), font_size=11)

add_para(doc, "5.3.3 模型评估代码", bold=True)
add_para(doc, ("使用model.val()方法在验证集或测试集上评估模型性能，"
               "自动计算mAP50、mAP50-95、精确率和召回率等评估指标，提供全面的模型性能报告。"), font_size=11)

add_heading_custom(doc, "5.4 模型训练结果", level=2)
add_para(doc, ("基于已有的YOLOv8n模型训练结果（100轮训练），模型在验证集上的最佳表现："
               "mAP50达到0.8092，mAP50-95为0.5021，精确率0.8857，召回率0.7345。"
               "训练过程使用SGD优化器，学习率为0.01，批次大小为16。"))

result_table = [
    ["指标", "数值"],
    ["最佳轮数", "第87轮"],
    ["mAP50", "0.8092"],
    ["mAP50-95", "0.5021"],
    ["精确率 (Precision)", "0.8857"],
    ["召回率 (Recall)", "0.7345"],
]
add_table(doc, result_table[0], result_table[1:])

# 6. 展望
add_heading_custom(doc, "6、展望", level=1)
add_para(doc, "虽然本系统已初步实现了基于YOLOv8的安全帽识别功能，但在以下方面仍有改进空间：")
outlook_points = [
    "功能扩展：增加更多施工安全检测类别（安全绳、防护栏等），扩展行为识别功能，集成实时报警系统。",
    "性能优化：使用模型剪枝和量化技术减小模型体积，采用TensorRT加速推理。",
    "部署应用：在Jetson等边缘设备上部署，开发B/S架构的Web管理平台，适配移动端设备。",
    "算法探索：跟踪YOLOv9/YOLOv10最新进展，探索Transformer架构检测器。",
]
for p in outlook_points:
    doc.add_paragraph(p, style='List Bullet')

# 参考文献
add_heading_custom(doc, "参考文献", level=1)
references = [
    "[1] 徐芳芳.基于理论实践与项目创新的物联网通信实验教学改革[J].科教导刊,2024,(16):59-61.",
    "[2] Redmon J, Divvala S, Girshick R, et al. You Only Look Once: Unified, Real-Time Object Detection[C]. IEEE CVPR, 2016.",
    "[3] Ultralytics. YOLOv8: A State-of-the-Art Real-Time Object Detection System. https://github.com/ultralytics/ultralytics, 2023.",
    "[4] Wang C Y, Bochkovskiy A, Liao H Y M. YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors[C]. IEEE CVPR, 2023.",
]
for ref in references:
    add_para(doc, ref)

# 保存
output_path = r'D:\本科课程学习\课程内容\人工智能\YOLOconstructionSiteSeftyDetector\network\人工智能大作业报告_complete.doc'
doc.save(output_path)
print(f"报告已保存到: {output_path}")
