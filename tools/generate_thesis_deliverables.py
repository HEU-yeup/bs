from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / ".third_party"
if str(THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches as PptInches
from pptx.util import Pt as PptPt


SOURCE_DOC = ROOT / "source_thesis.docx"
OUTPUT_DOC = ROOT / "0523修改版论文.docx"
OUTPUT_PPT = ROOT / "0523答辩PPT.pptx"
ASSET_DIR = ROOT / "deliverables_assets"

CHART_DATA = {
    "methods": ["单模态基线", "单模态蒸馏", "多模态基线", "多模态蒸馏"],
    "ade": [15.35, 17.97, 19.99, 13.07],
    "fde": [22.59, 26.56, 27.81, 19.83],
    "success": [100.00, 98.96, 96.61, 99.31],
    "map5095": [0.8442, 0.8454, 0.8693, 0.8765],
}


CHINESE_REFERENCES = [
    "[15] 罗艳, 张重阳, 田永鸿, 等. 深度学习行人检测方法综述[J]. 中国图象图形学报, 2022, 27(7): 2094-2111. DOI:10.11834/jig.200831.",
    "[16] 别倩, 王晓, 徐新, 等. 红外-可见光跨模态的行人检测综述[J]. 中国图象图形学报, 2023, 28(5): 1287-1307. DOI:10.11834/jig.220670.",
    "[17] 张婷婷, 章坚武, 郭春生, 等. 基于深度学习的图像目标检测算法综述[J]. 电信科学, 2020, 36(7): 92-106. DOI:10.11959/j.issn.1000-0801.2020199.",
    "[18] 潘海为, 于丰铭, 张可佳, 等. 面向视觉算法的知识蒸馏研究综述[J]. 计算机研究与发展, 2026, 63(1): 90-122. DOI:10.7544/issn1000-1239.202440694.",
    "[19] 梁彦鹏, 马忠贵, 王宗杰, 等. 目标检测模型的类别语义和全局关系蒸馏[J]. 工程科学学报, 2025, 47(4): 850-861. DOI:10.13374/j.issn2095-9389.2024.04.25.001.",
    "[20] 李琳辉, 周彬, 任威威, 连静. 行人轨迹预测方法综述[J]. 智能科学与技术学报, 2021, 3(4): 399-411. DOI:10.11959/j.issn.2096-6652.202140.",
    "[21] 杜泉成, 王晓, 李灵犀, 宁焕生. 行人轨迹预测方法关键问题研究:现状及展望[J]. 智能科学与技术学报, 2023, 5(2): 143-162. DOI:10.11959/j.issn.2096-6652.202315.",
    "[22] 王瑞平, 宋晓, 陈凯, 等. 基于行人姿态的轨迹预测方法[J]. 北京航空航天大学学报, 2023, 49(7): 1743-1754. DOI:10.13700/j.bh.1001-5965.2021.0557.",
]


SUMMARY_PLAN = [
    (
        "第2章 相关理论基础",
        "1.5 本章小结",
        "本章从课题背景、研究意义、国内外研究现状以及本文的研究内容与组织结构等方面，对全文研究目标进行了总体说明。综合分析可见，复杂环境下行人感知的核心难点在于检测鲁棒性不足和误差向轨迹预测链路的持续传播，因此将多模态融合、知识蒸馏与轨迹预测统一研究具有明确的理论意义和工程价值。",
    ),
    (
        "第3章 多模态行人检测模型设计",
        "2.6 本章小结",
        "本章围绕目标检测基础、多模态融合方法、知识蒸馏理论、轨迹预测方法以及KAIST数据集等内容进行了系统梳理。上述理论与数据基础表明，若要在复杂光照场景中实现稳定的行人检测与轨迹预测，就需要同时关注跨模态信息互补、监督信号质量以及时序位置序列的可用性，这为后续模型设计提供了理论依据。",
    ),
    (
        "第4章 轨迹预测模块设计",
        "3.7 本章小结",
        "本章从整体流程、YOLO11s基础结构、图像级融合策略、教师伪标签构建以及训练机制等方面，给出了多模态行人检测模块的完整设计方案。所提出的方法在不显著增加推理复杂度的前提下，将热红外信息和教师引导监督统一到可复现的数据构建与训练流程中，为后续获得更稳定的检测框中心点序列奠定了基础。",
    ),
    (
        "第五章 实验与结果分析",
        "4.5 本章小结",
        "本章完成了轨迹预测模块的结构设计与端到端流程说明，明确了从检测框到时序位置序列的组织方式，并给出了ADE、FDE和成功率等评价标准。通过保持后端预测器结构一致，本文能够将性能差异主要归因于前端检测质量，为第五章的对比实验和消融分析提供统一、可信的评测基础。",
    ),
    (
        "结    论",
        "5.7 本章小结",
        "本章通过四组对比实验、消融实验与结果讨论，验证了多模态蒸馏方案在检测精度和轨迹预测稳定性上的综合优势。实验表明，仅增加热红外模态并不能天然带来端到端收益，真正有效的关键在于利用教师模型对多模态训练标签进行纠偏与增强，从而实现“检测更稳、轨迹更准”的链式提升。",
    ),
]


TEXT_REPLACEMENTS = [
    (
        "第一章为绪论，介绍课题背景、研究意义、国内外研究现状以及本文的研究内容与主要贡献；第二章为相关理论基础，系统阐述目标检测、多模态融合、知识蒸馏、轨迹预测以及KAIST数据集的相关理论与关键技术；第三章为多模态行人检测模型设计，重点介绍YOLO11s基础结构、图像级多模态融合、教师伪标签蒸馏数据构建以及训练策略；第四章为轨迹预测模块设计，说明检测结果向轨迹数据的转换过程、Social-LSTM模型结构及端到端流程；第五章为实验与结果分析，给出实验环境、参数配置、对比实验结果、消融实验分析以及可视化讨论；第六章对全文工作进行总结，并结合当前不足提出未来研究展望。",
        "第一章为绪论，介绍课题背景、研究意义、国内外研究现状以及本文的研究内容与主要贡献；第二章为相关理论基础，系统阐述目标检测、多模态融合、知识蒸馏、轨迹预测以及KAIST数据集的相关理论与关键技术；第三章为多模态行人检测模型设计，重点介绍YOLO11s基础结构、图像级多模态融合、教师伪标签蒸馏数据构建以及训练策略；第四章为轨迹预测模块设计，说明检测结果向轨迹数据的转换过程、Social-LSTM模型结构及端到端流程；第五章为实验与结果分析，给出实验环境、参数配置、对比实验结果、消融实验分析以及可视化讨论；最后对全文工作进行总结，并结合当前不足提出未来研究展望。",
    ),
]


CITATION_REPLACEMENTS = [
    ("[1，13]", "[1,13,15,20]"),
    ("[2-5]", "[2-5,16]"),
    ("[10-13]", "[10-13,20,21]"),
    ("[6-9]", "[6-9,18,19]"),
    ("[1，14]", "[1,14,15,17]"),
    ("[3-5]", "[3-5,16]"),
    ("[6，7]", "[6,7,18]"),
    ("[7-9]", "[7-9,18,19]"),
    ("[10，11，13]", "[10,11,13,20,22]"),
    ("[11-13]", "[11-13,20-22]"),
    ("[14]", "[14,17]"),
]


NAVY = RGBColor(15, 23, 42)
TEAL = RGBColor(13, 148, 136)
ORANGE = RGBColor(245, 158, 11)
RED = RGBColor(239, 68, 68)
GREEN = RGBColor(16, 185, 129)
LIGHT = RGBColor(248, 250, 252)
MID = RGBColor(226, 232, 240)
DARK_TEXT = RGBColor(30, 41, 59)


def ensure_asset_dir() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)


def normalize_citation_punctuation(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        inner = inner.replace("，", ",")
        inner = re.sub(r"\s+", "", inner)
        return f"[{inner}]"

    return re.sub(r"\[([^\]]+)\]", repl, text)


def apply_text_replacements(doc: Document) -> None:
    in_references = False
    for para in doc.paragraphs:
        raw = para.text
        if not raw.strip():
            continue
        stripped = raw.strip()
        if stripped == "参考文献":
            in_references = True
        elif stripped == "致    谢":
            in_references = False
        new_text = raw
        for old, new in TEXT_REPLACEMENTS:
            if old in new_text:
                new_text = new_text.replace(old, new)
        if not in_references:
            for old, new in CITATION_REPLACEMENTS:
                if old in new_text:
                    new_text = new_text.replace(old, new)
            new_text = normalize_citation_punctuation(new_text)
        if new_text != raw:
            para.text = new_text


def paragraph_by_text(doc: Document, text: str):
    for para in doc.paragraphs:
        if para.text.strip() == text:
            return para
    raise ValueError(f"Paragraph not found: {text}")


def insert_chapter_summaries(doc: Document) -> None:
    for anchor_text, heading, summary in SUMMARY_PLAN:
        anchor = paragraph_by_text(doc, anchor_text)
        body = anchor.insert_paragraph_before(summary)
        body.style = doc.styles["Normal"]
        title = body.insert_paragraph_before(heading)
        title.style = doc.styles["Heading 2"]


def append_chinese_references(doc: Document) -> None:
    anchor = paragraph_by_text(doc, "致    谢")
    for ref in CHINESE_REFERENCES:
        para = anchor.insert_paragraph_before(ref)
        para.style = doc.styles["Normal"]


def generate_updated_thesis() -> None:
    doc = Document(str(SOURCE_DOC))
    apply_text_replacements(doc)
    insert_chapter_summaries(doc)
    append_chinese_references(doc)
    doc.save(str(OUTPUT_DOC))


def set_text_frame(frame, text, font_name="Microsoft YaHei", size=20, bold=False, color=DARK_TEXT, align=PP_ALIGN.LEFT):
    frame.clear()
    p = frame.paragraphs[0]
    p.text = text
    p.alignment = align
    for run in p.runs:
        run.font.name = font_name
        run.font.size = PptPt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP


def add_textbox(slide, left, top, width, height, text, size=18, bold=False, color=DARK_TEXT, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(PptInches(left), PptInches(top), PptInches(width), PptInches(height))
    set_text_frame(box.text_frame, text, size=size, bold=bold, color=color, align=align)
    return box


def add_bullet_box(slide, left, top, width, height, title, bullets, fill_rgb=(255, 255, 255), accent=TEAL):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        PptInches(left),
        PptInches(top),
        PptInches(width),
        PptInches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(*fill_rgb)
    shape.line.color.rgb = MID
    shape.line.width = PptPt(1.2)

    title_box = slide.shapes.add_textbox(PptInches(left + 0.2), PptInches(top + 0.12), PptInches(width - 0.4), PptInches(0.4))
    set_text_frame(title_box.text_frame, title, size=19, bold=True, color=accent)

    text_box = slide.shapes.add_textbox(PptInches(left + 0.22), PptInches(top + 0.56), PptInches(width - 0.44), PptInches(height - 0.72))
    frame = text_box.text_frame
    frame.clear()
    for i, bullet in enumerate(bullets):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = bullet
        p.level = 0
        p.font.name = "Microsoft YaHei"
        p.font.size = PptPt(14)
        p.font.color.rgb = DARK_TEXT
        p.bullet = True
    return shape


def add_slide_base(prs: Presentation, title: str, subtitle: str | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = LIGHT
    bg.line.fill.background()

    band = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, 0, 0, prs.slide_width, PptInches(0.85))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()

    add_textbox(slide, 0.55, 0.18, 7.8, 0.42, title, size=28, bold=True, color=LIGHT)
    if subtitle:
        add_textbox(slide, 8.0, 0.2, 4.8, 0.32, subtitle, size=11, color=MID, align=PP_ALIGN.RIGHT)

    footer = slide.shapes.add_textbox(PptInches(10.1), PptInches(6.85), PptInches(2.8), PptInches(0.25))
    set_text_frame(footer.text_frame, "哈尔滨工程大学本科毕业答辩", size=9, color=RGBColor(100, 116, 139), align=PP_ALIGN.RIGHT)
    return slide


def add_cover_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    overlay = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(0.55), PptInches(0.78), PptInches(5.9), PptInches(5.65))
    overlay.fill.solid()
    overlay.fill.fore_color.rgb = RGBColor(255, 255, 255)
    overlay.fill.transparency = 0.06
    overlay.line.fill.background()

    pill = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(0.82), PptInches(1.0), PptInches(2.1), PptInches(0.42))
    pill.fill.solid()
    pill.fill.fore_color.rgb = TEAL
    pill.line.fill.background()
    add_textbox(slide, 0.95, 1.08, 1.8, 0.2, "本科毕业论文答辩", size=13, bold=True, color=LIGHT, align=PP_ALIGN.CENTER)

    add_textbox(slide, 0.82, 1.7, 5.05, 1.45, "基于知识蒸馏的多模态\n行人轨迹预测方法研究", size=26, bold=True, color=NAVY)
    add_textbox(slide, 0.86, 3.32, 5.05, 0.76, "YOLO11检测、多模态图像级融合、教师伪标签蒸馏与 Social-LSTM 端到端评估", size=14, color=RGBColor(51, 65, 85))

    info = [
        "答辩人：艾文博",
        "专业：计算机科学与技术",
        "指导教师：李思照 副教授",
        "学校：哈尔滨工程大学",
        "时间：2026年6月",
    ]
    add_bullet_box(slide, 0.82, 4.22, 4.85, 1.65, "答辩信息", info, fill_rgb=(241, 245, 249), accent=ORANGE)

    accent = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, PptInches(6.78), PptInches(0.58), PptInches(0.18), PptInches(6.2))
    accent.fill.solid()
    accent.fill.fore_color.rgb = ORANGE
    accent.line.fill.background()
    add_bullet_box(
        slide,
        7.25,
        1.0,
        5.0,
        4.85,
        "研究主线",
        [
            "复杂光照条件下，单模态 RGB 行人检测鲁棒性不足。",
            "采用 RGB+热红外图像级融合，提升目标显著性表达。",
            "利用教师伪标签蒸馏稳定监督信号，减轻融合训练抖动。",
            "将检测结果接入 Social-LSTM，评估端到端轨迹预测收益。",
        ],
        fill_rgb=(255, 255, 255),
        accent=TEAL,
    )


def add_research_background(prs: Presentation):
    slide = add_slide_base(prs, "研究背景与问题提出", "Background & Motivation")
    add_bullet_box(
        slide,
        0.55,
        1.1,
        5.6,
        2.15,
        "应用场景",
        [
            "自动驾驶、智慧交通与智能监控对夜间行人感知提出更高鲁棒性要求。",
            "轨迹预测依赖前端检测结果，检测框抖动会直接放大后端 ADE/FDE。",
            "复杂场景下“看得见”已不够，系统更需要“看得稳、看得准、看得懂”。",
        ],
    )
    add_bullet_box(
        slide,
        0.55,
        3.45,
        5.6,
        2.35,
        "核心挑战",
        [
            "RGB 单模态受夜间、逆光、弱光、遮挡影响大，漏检与定位漂移明显。",
            "直接多模态融合容易引入分布不一致、模态竞争和训练不稳定。",
            "如何在轻量化框架下兼顾检测精度、时序稳定性与部署成本，是本文关键问题。",
        ],
        fill_rgb=(255, 255, 255),
        accent=RED,
    )

    add_bullet_box(
        slide,
        6.55,
        1.2,
        5.45,
        2.1,
        "本文聚焦的问题链路",
        [
            "检测框定位偏移会在时间维上不断积累，最终放大轨迹误差。",
            "因此本文不是孤立地优化检测或预测，而是关注从检测到预测的误差传播。",
        ],
        fill_rgb=(255, 255, 255),
        accent=NAVY,
    )
    add_bullet_box(
        slide,
        6.55,
        3.65,
        5.45,
        2.1,
        "解决思路",
        [
            "用热红外补充弱光场景信息，用蒸馏纠正多模态训练中的不稳定监督。",
            "用统一的 Social-LSTM 后端验证前端检测质量提升能否真正转化为轨迹收益。",
        ],
        fill_rgb=(255, 255, 255),
        accent=GREEN,
    )


def add_overview_slide(prs: Presentation):
    slide = add_slide_base(prs, "研究目标与技术路线", "Research Roadmap")
    add_bullet_box(
        slide,
        0.62,
        1.18,
        3.1,
        1.32,
        "研究目标",
        [
            "提升复杂光照条件下的行人检测鲁棒性。",
            "把检测结果稳定传递给后端轨迹预测模块。",
        ],
        fill_rgb=(255, 255, 255),
        accent=TEAL,
    )
    add_bullet_box(
        slide,
        0.62,
        2.72,
        3.1,
        1.55,
        "方法定位",
        [
            "不额外堆叠重型预测器，而是优先优化前端输入质量。",
            "强调“轻量可复现”的工程闭环。",
        ],
        fill_rgb=(255, 255, 255),
        accent=ORANGE,
    )

    boxes = [
        (4.15, 1.45, 1.85, 0.9, "KAIST\n多模态数据", TEAL),
        (6.2, 1.45, 1.9, 0.9, "图像级融合\nYOLO11s", ORANGE),
        (8.3, 1.45, 1.95, 0.9, "教师伪标签\n蒸馏训练", RED),
        (10.45, 1.45, 1.85, 0.9, "轨迹构建\nSocial-LSTM", GREEN),
    ]
    for left, top, width, height, text, color in boxes:
        shape = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
            PptInches(left),
            PptInches(top),
            PptInches(width),
            PptInches(height),
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.line.fill.background()
        add_textbox(slide, left + 0.08, top + 0.12, width - 0.16, height - 0.16, text, size=16, bold=True, color=LIGHT, align=PP_ALIGN.CENTER)
    for start in [5.98, 8.1, 10.26]:
        connector = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, PptInches(start), PptInches(1.73), PptInches(0.38), PptInches(0.35))
        connector.fill.solid()
        connector.fill.fore_color.rgb = RGBColor(148, 163, 184)
        connector.line.fill.background()

    add_bullet_box(
        slide,
        4.05,
        3.1,
        8.25,
        2.45,
        "四组对比实验",
        [
            "单模态基线：YOLO11s，仅 RGB 输入。",
            "单模态蒸馏：RGB 输入 + 教师伪标签监督。",
            "多模态基线：RGB 与热红外融合输入，不做蒸馏。",
            "多模态蒸馏：融合输入 + 标签修正/合并 + 变化样本过采样。",
        ],
        fill_rgb=(241, 245, 249),
        accent=NAVY,
    )


def add_detection_slide(prs: Presentation):
    slide = add_slide_base(prs, "多模态检测模型设计", "Detection Module")
    add_bullet_box(
        slide,
        0.6,
        1.12,
        4.05,
        2.45,
        "YOLO11s 作为统一检测骨干",
        [
            "轻量级结构，参数量约 9.46M，计算量约 21.7 GFLOPs。",
            "保持 Backbone-Neck-Head 主体不变，保证四组实验可比性。",
            "重点优化输入组织方式和训练监督质量，而非改写检测器主体。",
        ],
        fill_rgb=(255, 255, 255),
        accent=TEAL,
    )
    add_bullet_box(
        slide,
        0.6,
        3.88,
        4.05,
        2.0,
        "图像级融合策略",
        [
            "热红外灰度图先做伪彩映射，再与 RGB 以 alpha=0.7 加权叠加。",
            "优点是无需修改网络输入接口，能够直接复用 Ultralytics 训练/推理流程。",
        ],
        fill_rgb=(255, 255, 255),
        accent=ORANGE,
    )

    card = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(5.05), PptInches(1.15), PptInches(7.0), PptInches(4.75))
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(255, 255, 255)
    card.line.color.rgb = MID
    card.line.width = PptPt(1.2)
    add_textbox(slide, 5.3, 1.35, 6.55, 0.35, "教师引导的标签空间蒸馏流程", size=20, bold=True, color=NAVY)

    nodes = [
        (5.35, 2.0, 1.45, 0.65, "教师模型", NAVY),
        (7.1, 2.0, 1.75, 0.65, "伪标签生成", TEAL),
        (9.1, 2.0, 1.75, 0.65, "框修正/标签合并", ORANGE),
        (7.1, 3.35, 1.75, 0.65, "变化样本过采样", RED),
        (9.1, 3.35, 1.75, 0.65, "学生模型训练", GREEN),
    ]
    for left, top, width, height, text, color in nodes:
        shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(left), PptInches(top), PptInches(width), PptInches(height))
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.line.fill.background()
        add_textbox(slide, left + 0.05, top + 0.17, width - 0.1, height - 0.1, text, size=14, bold=True, color=LIGHT, align=PP_ALIGN.CENTER)

    for left, top in [(6.82, 2.18), (8.87, 2.18), (8.0, 3.05), (10.87, 3.05)]:
        chevron = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, PptInches(left), PptInches(top), PptInches(0.32), PptInches(0.24))
        chevron.fill.solid()
        chevron.fill.fore_color.rgb = RGBColor(148, 163, 184)
        chevron.line.fill.background()
    add_textbox(slide, 5.3, 4.45, 6.35, 0.8, "蒸馏关键不在于额外损失项越多越好，而在于让教师标签稳定纠偏，从而减少多模态输入带来的定位抖动。", size=13, color=RGBColor(51, 65, 85))


def add_trajectory_slide(prs: Presentation):
    slide = add_slide_base(prs, "轨迹预测模块设计", "Trajectory Module")
    add_bullet_box(
        slide,
        0.62,
        1.12,
        3.55,
        2.2,
        "输入构建",
        [
            "将检测框转换为中心点坐标序列。",
            "对漏检、短时缺失和局部抖动做清洗、插值与对齐。",
            "对坐标做宽高归一化，提升跨场景稳定性。",
        ],
        fill_rgb=(255, 255, 255),
        accent=TEAL,
    )
    add_bullet_box(
        slide,
        0.62,
        3.58,
        3.55,
        2.18,
        "预测模型",
        [
            "采用带社会池化机制的 Social-LSTM 作为统一后端。",
            "四组实验共享同一预测器，确保比较只来自前端检测差异。",
        ],
        fill_rgb=(255, 255, 255),
        accent=ORANGE,
    )

    flow_card = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(4.55), PptInches(1.12), PptInches(7.45), PptInches(2.05))
    flow_card.fill.solid()
    flow_card.fill.fore_color.rgb = RGBColor(255, 255, 255)
    flow_card.line.color.rgb = MID
    flow_card.line.width = PptPt(1.2)
    add_textbox(slide, 4.8, 1.3, 6.9, 0.3, "端到端流程", size=20, bold=True, color=NAVY)
    stages = [
        (4.86, 1.95, 1.4, 0.62, "多模态数据准备", TEAL),
        (6.55, 1.95, 1.35, 0.62, "YOLO11检测", ORANGE),
        (8.16, 1.95, 1.5, 0.62, "轨迹构建", RED),
        (9.95, 1.95, 1.55, 0.62, "未来位置预测", GREEN),
    ]
    for left, top, width, height, text, color in stages:
        shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(left), PptInches(top), PptInches(width), PptInches(height))
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.line.fill.background()
        add_textbox(slide, left + 0.05, top + 0.16, width - 0.1, height - 0.1, text, size=13, bold=True, color=LIGHT, align=PP_ALIGN.CENTER)
    for start in [6.28, 7.95, 9.73]:
        chevron = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, PptInches(start), PptInches(2.13), PptInches(0.25), PptInches(0.2))
        chevron.fill.solid()
        chevron.fill.fore_color.rgb = RGBColor(148, 163, 184)
        chevron.line.fill.background()

    add_bullet_box(
        slide,
        4.55,
        3.52,
        3.5,
        2.25,
        "评价指标",
        [
            "ADE：整个预测时间窗内的平均位移误差。",
            "FDE：最终时刻的终点偏差。",
            "成功率：能否形成有效连续轨迹输入。",
        ],
        fill_rgb=(241, 245, 249),
        accent=RED,
    )
    add_bullet_box(
        slide,
        8.3,
        3.52,
        3.7,
        2.25,
        "设计要点",
        [
            "本文重点不在于最复杂的时序模型，而在于验证前端检测稳定性对后端轨迹误差的影响。",
            "因此 ADE/FDE 的下降更能说明检测质量提升带来的链式收益。",
        ],
        fill_rgb=(241, 245, 249),
        accent=NAVY,
    )


def add_experiment_slide(prs: Presentation):
    slide = add_slide_base(prs, "实验设置与评价体系", "Experimental Setup")
    add_bullet_box(
        slide,
        0.58,
        1.12,
        3.45,
        2.4,
        "数据与环境",
        [
            "数据集：KAIST 多模态行人数据集。",
            "检测框架：Ultralytics YOLO11 / PyTorch。",
            "轨迹模块：坐标归一化 Social-LSTM。",
        ],
        fill_rgb=(255, 255, 255),
        accent=TEAL,
    )
    add_bullet_box(
        slide,
        0.58,
        3.8,
        3.45,
        2.1,
        "统一配置",
        [
            "输入分辨率 640×640，训练 200 epochs，batch size=40。",
            "蒸馏阈值：conf=0.25，IoU=0.7；变化样本过采样 3 倍。",
        ],
        fill_rgb=(255, 255, 255),
        accent=ORANGE,
    )

    add_bullet_box(
        slide,
        4.35,
        1.12,
        3.55,
        4.78,
        "四组实验方案",
        [
            "单模态基线：仅 RGB 输入。",
            "单模态蒸馏：RGB 输入 + 教师伪标签。",
            "多模态基线：RGB+热红外融合输入。",
            "多模态蒸馏：融合输入 + 教师引导标签修正。",
            "后端轨迹预测器完全一致，保证实验公平性。",
        ],
        fill_rgb=(255, 255, 255),
        accent=NAVY,
    )

    add_bullet_box(
        slide,
        8.2,
        1.12,
        3.7,
        4.78,
        "评价维度",
        [
            "检测层：mAP@0.5 与 mAP@0.5:0.95。",
            "轨迹层：ADE、FDE 与成功率。",
            "分析方式：主结果对比 + 消融分析 + 定性可视化。",
            "研究重点：检测结果是否足够稳定，能否为预测器提供更平滑的历史序列。",
        ],
        fill_rgb=(255, 255, 255),
        accent=RED,
    )


def add_results_slide(prs: Presentation):
    slide = add_slide_base(prs, "主要实验结果", "Main Results")

    methods = CHART_DATA["methods"]
    ade = CHART_DATA["ade"]
    fde = CHART_DATA["fde"]
    success = CHART_DATA["success"]
    map5095 = CHART_DATA["map5095"]

    add_bullet_box(
        slide,
        0.62,
        1.2,
        7.0,
        1.45,
        "检测层与轨迹层结论",
        [
            "多模态蒸馏在 mAP@0.5:0.95、ADE、FDE 和成功率上取得最佳综合表现。",
            "说明教师标签纠偏不仅改善了单帧定位质量，也提升了连续帧中心点的时序稳定性。",
        ],
        fill_rgb=(255, 255, 255),
        accent=GREEN,
    )
    add_bullet_box(
        slide,
        0.62,
        2.95,
        7.0,
        2.95,
        "关键指标卡片",
        [
            "最佳方法：多模态蒸馏。",
            "ADE = 13.07px，较单模态基线下降 14.82%。",
            "FDE = 19.83px，较单模态基线下降 12.22%。",
            "成功率 = 99.31%，mAP@0.5:0.95 = 0.8765。",
        ],
        fill_rgb=(241, 245, 249),
        accent=NAVY,
    )

    table_box = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(7.95), PptInches(1.18), PptInches(4.25), PptInches(3.72))
    table_box.fill.solid()
    table_box.fill.fore_color.rgb = RGBColor(255, 255, 255)
    table_box.line.color.rgb = MID
    table_box.line.width = PptPt(1.2)
    add_textbox(slide, 8.18, 1.35, 3.8, 0.3, "端到端轨迹指标（来自论文表5-2）", size=18, bold=True, color=NAVY)

    rows = list(zip(methods, [f"{v:.2f}" for v in ade], [f"{v:.2f}" for v in fde], [f"{v:.2f}%" for v in success]))
    y = 1.82
    add_textbox(slide, 8.18, y, 0.95, 0.25, "方法", size=13, bold=True, color=RGBColor(71, 85, 105))
    add_textbox(slide, 9.38, y, 0.55, 0.25, "ADE", size=13, bold=True, color=RGBColor(71, 85, 105), align=PP_ALIGN.CENTER)
    add_textbox(slide, 10.08, y, 0.55, 0.25, "FDE", size=13, bold=True, color=RGBColor(71, 85, 105), align=PP_ALIGN.CENTER)
    add_textbox(slide, 10.85, y, 1.0, 0.25, "成功率", size=13, bold=True, color=RGBColor(71, 85, 105), align=PP_ALIGN.CENTER)
    y += 0.38
    for idx, row in enumerate(rows):
        fill = RGBColor(241, 245, 249) if idx % 2 == 0 else RGBColor(255, 255, 255)
        if idx == 3:
            fill = RGBColor(220, 252, 231)
        rect = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(8.1), PptInches(y - 0.05), PptInches(3.8), PptInches(0.42))
        rect.fill.solid()
        rect.fill.fore_color.rgb = fill
        rect.line.fill.background()
        color = GREEN if idx == 3 else DARK_TEXT
        bold = idx == 3
        add_textbox(slide, 8.18, y, 0.95, 0.2, row[0], size=12, bold=bold, color=color)
        add_textbox(slide, 9.38, y, 0.55, 0.2, row[1], size=12, bold=bold, color=color, align=PP_ALIGN.CENTER)
        add_textbox(slide, 10.08, y, 0.55, 0.2, row[2], size=12, bold=bold, color=color, align=PP_ALIGN.CENTER)
        add_textbox(slide, 10.85, y, 1.0, 0.2, row[3], size=12, bold=bold, color=color, align=PP_ALIGN.CENTER)
        y += 0.48

    right_bottom = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(8.0), PptInches(5.12), PptInches(4.2), PptInches(1.45))
    right_bottom.fill.solid()
    right_bottom.fill.fore_color.rgb = RGBColor(255, 255, 255)
    right_bottom.line.color.rgb = MID
    right_bottom.line.width = PptPt(1.0)
    add_textbox(slide, 8.2, 5.28, 1.45, 0.25, "mAP@0.5:0.95", size=12, bold=True, color=RGBColor(71, 85, 105))
    add_textbox(slide, 9.75, 5.28, 1.95, 0.25, f"多模态蒸馏最高：{map5095[-1]:.4f}", size=12, bold=True, color=GREEN)
    add_textbox(slide, 8.2, 5.78, 3.7, 0.3, "多模态基线在 mAP@0.5 上达到 0.9905，说明融合输入提升了宽松阈值下的检出能力。", size=11, color=DARK_TEXT)

    add_bullet_box(
        slide,
        0.6,
        5.1,
        11.6,
        1.45,
        "结果解读",
        ["与单模态基线相比，多模态蒸馏的 ADE 下降 14.82%，FDE 下降 12.22%，同时保持 99.31% 的高成功率。"],
        fill_rgb=(255, 255, 255),
        accent=GREEN,
    )


def add_ablation_slide(prs: Presentation):
    slide = add_slide_base(prs, "消融分析与机制解释", "Ablation Study")
    ablation_rows = [
        ("单模态基线→多模态基线", "+4.64", "+5.22", "仅做图像级融合仍可能引入噪声", RED),
        ("多模态基线→多模态蒸馏", "-6.91", "-7.98", "教师伪标签蒸馏显著提升定位稳定性", GREEN),
        ("单模态基线→单模态蒸馏", "+2.62", "+3.97", "当前单模态蒸馏未转化为轨迹收益", ORANGE),
    ]
    panel = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(0.62), PptInches(1.2), PptInches(6.55), PptInches(3.8))
    panel.fill.solid()
    panel.fill.fore_color.rgb = RGBColor(255, 255, 255)
    panel.line.color.rgb = MID
    panel.line.width = PptPt(1.2)
    add_textbox(slide, 0.85, 1.37, 5.9, 0.3, "关键增量结果（相对变化 / px）", size=20, bold=True, color=NAVY)
    add_textbox(slide, 0.88, 1.85, 2.6, 0.2, "对比项", size=13, bold=True, color=RGBColor(71, 85, 105))
    add_textbox(slide, 3.55, 1.85, 0.7, 0.2, "ADE", size=13, bold=True, color=RGBColor(71, 85, 105), align=PP_ALIGN.CENTER)
    add_textbox(slide, 4.35, 1.85, 0.7, 0.2, "FDE", size=13, bold=True, color=RGBColor(71, 85, 105), align=PP_ALIGN.CENTER)
    add_textbox(slide, 5.15, 1.85, 1.6, 0.2, "结论", size=13, bold=True, color=RGBColor(71, 85, 105), align=PP_ALIGN.CENTER)

    y = 2.25
    for idx, (label, ade_delta, fde_delta, conclusion, color) in enumerate(ablation_rows):
        fill = RGBColor(241, 245, 249) if idx % 2 == 0 else RGBColor(255, 255, 255)
        row_box = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, PptInches(0.82), PptInches(y - 0.06), PptInches(5.95), PptInches(0.68))
        row_box.fill.solid()
        row_box.fill.fore_color.rgb = fill
        row_box.line.fill.background()
        add_textbox(slide, 0.95, y, 2.4, 0.22, label, size=11, color=DARK_TEXT)
        add_textbox(slide, 3.55, y, 0.7, 0.22, ade_delta, size=12, bold=True, color=color, align=PP_ALIGN.CENTER)
        add_textbox(slide, 4.35, y, 0.7, 0.22, fde_delta, size=12, bold=True, color=color, align=PP_ALIGN.CENTER)
        add_textbox(slide, 5.05, y - 0.02, 1.55, 0.42, conclusion, size=10, color=DARK_TEXT, align=PP_ALIGN.CENTER)
        y += 0.86
    add_bullet_box(
        slide,
        7.45,
        1.2,
        4.55,
        2.3,
        "关键发现",
        [
            "仅做图像级融合时，ADE/FDE 反而上升，说明热红外信息并不会自动转化为轨迹收益。",
            "多模态基线接入教师蒸馏后，ADE 从 19.99px 降到 13.07px，FDE 从 27.81px 降到 19.83px。",
        ],
        fill_rgb=(255, 255, 255),
        accent=RED,
    )
    add_bullet_box(
        slide,
        7.45,
        3.88,
        4.55,
        1.12,
        "机制解释",
        [
            "真正有效的提升不是“多加一个模态”，而是“在多模态条件下把融合信息学稳、学准”。",
        ],
        fill_rgb=(241, 245, 249),
        accent=NAVY,
    )
    add_bullet_box(
        slide,
        0.62,
        5.18,
        11.38,
        1.35,
        "核心结论",
        [
            "教师模型提供了更稳定的监督信号，因此最终收益体现在连续帧中心点更平滑、轨迹更准确；这也是本文方法优于简单多模态基线的本质原因。",
        ],
        fill_rgb=(255, 255, 255),
        accent=GREEN,
    )


def add_discussion_slide(prs: Presentation):
    slide = add_slide_base(prs, "结果讨论与工程启示", "Discussion")
    add_bullet_box(
        slide,
        0.62,
        1.2,
        5.45,
        2.05,
        "为什么多模态基线不一定更好？",
        [
            "热红外虽然补充了弱光显著性，但图像级融合也会改变颜色分布和边界响应。",
            "若缺乏教师约束，学生模型可能学到不稳定的定位模式，导致轨迹输入抖动增加。",
        ],
        fill_rgb=(255, 255, 255),
        accent=RED,
    )
    add_bullet_box(
        slide,
        0.62,
        3.58,
        5.45,
        2.05,
        "为什么多模态蒸馏有效？",
        [
            "教师伪标签帮助修正原始标注与融合输入之间的偏差，缓解定位抖动。",
            "在统一检测器和统一预测器条件下，性能提升更能归因于监督质量改善。",
        ],
        fill_rgb=(255, 255, 255),
        accent=GREEN,
    )
    add_bullet_box(
        slide,
        6.35,
        1.2,
        5.55,
        2.15,
        "工程价值",
        [
            "不需要改写复杂双流网络即可引入多模态信息，便于复现与部署。",
            "适合边缘设备或实时系统中“前端轻量、后端稳定”的设计思路。",
        ],
        fill_rgb=(255, 255, 255),
        accent=TEAL,
    )
    add_bullet_box(
        slide,
        6.35,
        3.72,
        5.55,
        1.92,
        "局限性",
        [
            "当前实验主要基于 KAIST，尚未在更大规模公开轨迹基准上联合验证。",
            "后端轨迹模型仍偏轻量，对复杂社交交互与长时依赖建模能力有限。",
        ],
        fill_rgb=(255, 255, 255),
        accent=ORANGE,
    )


def add_conclusion_slide(prs: Presentation):
    slide = add_slide_base(prs, "结论、创新点与展望", "Conclusion & Future Work")
    add_bullet_box(
        slide,
        0.6,
        1.15,
        3.75,
        4.8,
        "主要结论",
        [
            "本文构建了 YOLO11 + 多模态融合 + 知识蒸馏 + Social-LSTM 的端到端行人感知流程。",
            "多模态蒸馏在复杂光照条件下显著提升了检测定位质量和轨迹预测精度。",
            "检测框中心点的平滑性与时序一致性，是影响轨迹误差的关键因素之一。",
        ],
        fill_rgb=(255, 255, 255),
        accent=GREEN,
    )
    add_bullet_box(
        slide,
        4.62,
        1.15,
        3.75,
        4.8,
        "创新点",
        [
            "将 YOLO11 检测、多模态图像级融合与教师引导蒸馏统一到同一工程流程。",
            "从“检测—轨迹预测”一体化角度评估方法价值，而不仅停留在单帧 mAP。",
            "证明多模态收益需要配合稳定监督信号才能真正转化为轨迹精度提升。",
        ],
        fill_rgb=(255, 255, 255),
        accent=TEAL,
    )
    add_bullet_box(
        slide,
        8.65,
        1.15,
        3.45,
        4.8,
        "未来工作",
        [
            "引入 Transformer / 图神经网络等更强时序建模结构。",
            "探索关系蒸馏、对比蒸馏、跨模态互蒸馏等更精细方案。",
            "结合压缩、量化与部署优化，面向真实系统落地。",
        ],
        fill_rgb=(255, 255, 255),
        accent=ORANGE,
    )
    add_textbox(slide, 0.7, 6.22, 11.2, 0.36, "谢谢各位老师批评指正", size=22, bold=True, color=NAVY, align=PP_ALIGN.CENTER)


def generate_presentation() -> None:
    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)

    add_cover_slide(prs)
    add_research_background(prs)
    add_overview_slide(prs)
    add_detection_slide(prs)
    add_trajectory_slide(prs)
    add_experiment_slide(prs)
    add_results_slide(prs)
    add_ablation_slide(prs)
    add_discussion_slide(prs)
    add_conclusion_slide(prs)

    prs.save(str(OUTPUT_PPT))


def main() -> None:
    ensure_asset_dir()
    generate_updated_thesis()
    generate_presentation()
    print(f"Generated: {OUTPUT_DOC}")
    print(f"Generated: {OUTPUT_PPT}")


if __name__ == "__main__":
    main()
