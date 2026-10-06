# -*- coding: utf-8 -*-
# 绘制 Enhanced NanoDet 与 NanoDet-Text 架构图(输出到 images/)。
# 用法: python tools/draw_architecture.py [--out-dir images]

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch, Polygon, Circle

# 中文支持:优先文泉驿微米黑(wqy-microhei,apt install fonts-wqy-microhei),
# 退回 DejaVu。新装字体后 matplotlib 缓存可能过期,检测不到 CJK 时强制重建。
def _cjk_fonts():
    names = [f.name for f in matplotlib.font_manager.fontManager.ttflist
             if "WenQuanYi" in f.name or "Noto Sans CJK" in f.name]
    return sorted(set(names))


_cjk = _cjk_fonts()
if not _cjk:
    cache = matplotlib.get_cachedir()
    for fn in os.listdir(cache):
        if fn.startswith("fontlist"):
            os.remove(os.path.join(cache, fn))
    matplotlib.font_manager.fontManager = \
        matplotlib.font_manager.FontManager()
    _cjk = _cjk_fonts()

matplotlib.rcParams["font.sans-serif"] = (_cjk or []) + ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 语义配色:浅填充 + 深描边,按流水线阶段区分
C_INPUT = ("#EFEFEF", "#6B6B6B")
C_BACKBONE = ("#DCE9F7", "#3A6EA5")
C_NECK = ("#D8EEE3", "#2E8B6F")
C_HEAD = ("#FDE8D8", "#D97B29")
C_AUX = ("#FFF6EC", "#D97B29")
C_LOSS = ("#FADCE0", "#C0392B")
C_TEXT = ("#E9E1F5", "#7D5BA6")
C_FUSION = ("#FFF6CC", "#B8860B")
C_OUTPUT = ("#FBF3D0", "#8A6D00")

TXT = "#1F1F1F"


def box(ax, x, y, w, h, title, lines=(), color=C_HEAD, dashed=False,
        title_fs=10.5, body_fs=8.6, title_color=None, lw=1.4):
    """圆角框:x,y 为左下角,w/h 为宽高;title 加粗置顶,lines 为正文行。"""
    fc, ec = color
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.6,rounding_size=1.6",
        fc=fc, ec=ec, lw=lw,
        linestyle=(0, (4, 2.4)) if dashed else "solid",
        mutation_scale=1.0, zorder=3,
    )
    ax.add_patch(p)
    cx = x + w / 2.0
    if not lines:
        if title:
            ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold",
                    color=title_color or ec, zorder=4)
        return
    ax.text(cx, y + h - 2.6, title, ha="center", va="top",
            fontsize=title_fs, fontweight="bold", color=title_color or ec, zorder=4)
    ax.text(cx, y + h - 6.4 - (0.8 if len(lines) > 2 else 0.0),
            "\n".join(lines), ha="center", va="top",
            fontsize=body_fs, color=TXT, linespacing=1.55, zorder=4)


def chip(ax, x, y, w, h, text, color, fs=8.2, bold=False):
    """小标签块(无标题/正文之分)。"""
    fc, ec = color
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.4,rounding_size=1.2",
        fc=fc, ec=ec, lw=1.1, mutation_scale=1.0, zorder=3,
    )
    ax.add_patch(p)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center",
            fontsize=fs, color=TXT, fontweight="bold" if bold else "normal",
            linespacing=1.4, zorder=4)


def arrow(ax, p0, p1, color="#555555", lw=1.6, label=None, label_off=(0, 1.2),
          label_fs=7.6, shrink=3):
    """p0 -> p1 箭头,可选中点标签。"""
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=lw,
        shrinkA=shrink, shrinkB=shrink, mutation_scale=14), zorder=2)
    if label:
        mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
        ax.text(mx + label_off[0], my + label_off[1], label, ha="center",
                va="center", fontsize=label_fs, color="#444444", style="italic",
                zorder=4, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85))


def elbow(ax, pts, color="#555555", lw=1.6):
    """折线箭头:pts 为拐点序列,末端带箭头。"""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw,
                solid_capstyle="round", zorder=2)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, shrink=0)


def tag(ax, x, y, text, fs=7.4):
    """白底小注释(折线标签)。"""
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            color="#444444", style="italic", zorder=4,
            bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.9))


def new_canvas(w_in, h_in, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=200)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------------------
# 图 1:Enhanced NanoDet 整体架构(NanoDetPlus = MobileNeXt + GhostPAN + 双头)
# 主干列 x 6..58(中心 32);辅助列 x 64..98(中心 81)
# ---------------------------------------------------------------------------
def draw_enhanced_nanodet(out_path):
    fig, ax = new_canvas(10.5, 13.2, 100, 134)
    ax.text(50, 131.5, "Enhanced NanoDet 整体架构(NanoDetPlus)",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#222222")
    ax.text(50, 128.2, "MobileNeXt 骨干 + ghost2former 颈部 + 双 FPN/双头(KR 核精炼)",
            ha="center", va="center", fontsize=9, color="#666666")

    box(ax, 18, 119.5, 28, 5.5, "输入图像  3×416×416", color=C_INPUT, title_fs=9.5)
    arrow(ax, (32, 119.5), (32, 115.5))

    box(ax, 6, 100, 52, 15, "Backbone:MobileNeXt", [
        "SGBlock 堆叠 + KR 核精炼(DepthWiseAugmentation)",
        "out_stages [5, 8, 12] 抽取三尺度:",
        "C3: 192ch /8    C4: 288ch /16    C5: 384ch /32",
    ], color=C_BACKBONE)
    arrow(ax, (32, 100), (32, 96))

    box(ax, 6, 79, 52, 17, "Neck:GhostPAN(ghost2former)", [
        "FPN 自顶向下 + PAN 自底向上",
        "num_extra_level=1 新增 P6(额外卷积,非下采样)",
        "→ P3 / P4 / P5 / P6 均 96ch,stride 8/16/32/64",
    ], color=C_NECK)
    arrow(ax, (32, 79), (32, 74.5))

    # 辅助路:骨干 -> aux FPN(输入 detach)
    elbow(ax, [(58.6, 107.5), (81, 107.5), (81, 64.1)])
    tag(ax, 81, 86, "aux 输入 detach\n(ep ≥ detach_epoch)")

    box(ax, 64, 56.5, 34, 7.5, "aux FPN = deepcopy(GhostPAN)", color=C_AUX,
        title_fs=8.8, dashed=True)
    arrow(ax, (81, 56.5), (81, 53))
    box(ax, 64, 43, 34, 10, "SimpleConvHead 辅助头(仅训练)", [
        "4×DWConv,输入 = 主/aux 特征",
        "cat(96+96=192ch)",
    ], color=C_AUX, dashed=True, title_fs=9)

    # 主头(内含 cls/reg 双分支)
    box(ax, 6, 42.5, 52, 32, "", [], color=C_HEAD)
    ax.text(32, 71.4, "Head:NanoDetPlusHead(4 尺度共享)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=C_HEAD[1])
    chip(ax, 9.5, 63.5, 45, 5.5,
         "每级 cls_convs / reg_convs:2× DWConv(5×5)+BN+HardSwish", C_HEAD, fs=8.0)
    chip(ax, 9.5, 55.5, 45, 5.5, "AsymmetricDecoupleConv(非对称解耦卷积)",
         C_HEAD, fs=8.4)
    chip(ax, 9.5, 45, 21.5, 9, "cls 分支\n80 类 logits",
         ("#FBEBDD", "#C46A1B"), fs=8.4)
    chip(ax, 33, 45, 21.5, 9, "reg 分支\n4×(reg_max+1)=32(DFL)",
         ("#FBEBDD", "#C46A1B"), fs=8.4)
    arrow(ax, (32, 63.5), (32, 61), lw=1.2, shrink=0)
    arrow(ax, (20, 55.5), (20, 54.2), lw=1.2, shrink=0)
    arrow(ax, (44, 55.5), (44, 54.2), lw=1.2, shrink=0)
    arrow(ax, (32, 42.5), (32, 36.5))  # 主头 -> 标签分配器

    # 辅助头输出 -> 分配器右侧
    elbow(ax, [(81, 43), (81, 32.25), (59.2, 32.25)])
    tag(ax, 70, 34.2, "辅助引导")

    box(ax, 6, 28, 52, 8.5, "DynamicSoftLabelAssigner 动态软标签分配", [
        "按 cls/reg 联合质量(gt 分数 × IoU)动态匹配正样本",
    ], color=C_LOSS, title_fs=9.5)
    arrow(ax, (32, 28), (32, 25))

    box(ax, 6, 14.5, 52, 10.5, "训练损失", [
        "L = 1.0·QFL(β=2)  +  0.25·DFL  +  2.0·GIoU",
        "QFL: 分类-质量联合焦点损失   DFL: 框分布焦点损失",
    ], color=C_LOSS, title_fs=9.5)
    arrow(ax, (32, 14.5), (32, 11))

    box(ax, 6, 2, 52, 9, "推理输出", [
        "距离 → bbox 解码(Integral)+ 多类别 NMS",
        "→ (类别, 置信度, 边界框)",
    ], color=C_OUTPUT, title_fs=9.5)

    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 图 2:NanoDet-Text(Chinese-CLIP 文本条件开放词汇检测)
# 图像列 x 4..52(中心 28);文本列 x 68..116(中心 92);
# 融合框置于右列下方偏上,F 横向汇入、T 纵向汇入,避免超长跨接箭头
# ---------------------------------------------------------------------------
def draw_nanodet_text(out_path):
    fig, ax = new_canvas(11.5, 13.6, 120, 136)
    ax.text(60, 133.5, "NanoDet-Text:Chinese-CLIP 文本条件开放词汇检测",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#222222")
    ax.text(60, 130.2, "分类权重 = 区域嵌入 @ 文本嵌入的相似度 —— 换词表即换分类器,无需重训",
            ha="center", va="center", fontsize=9, color="#666666")

    # ---------------- 图像侧(左)----------------
    box(ax, 13, 120.5, 30, 5.5, "输入图像  3×416×416", color=C_INPUT, title_fs=9.5)
    arrow(ax, (28, 120.5), (28, 117))
    box(ax, 4, 105, 48, 12, "Backbone:MobileNeXt", [
        "SGBlock + KR 核精炼(与基线完全一致)",
    ], color=C_BACKBONE)
    arrow(ax, (28, 105), (28, 101.5))
    box(ax, 4, 87, 48, 14.5, "Neck:GhostPAN(ghost2former)", [
        "P3–P6 均 96ch;aux FPN + SimpleConvTextHead",
        "辅助头(共享同一词表嵌入,仅训练)",
    ], color=C_NECK)
    arrow(ax, (28, 87), (28, 84.5))

    # 文本相似度主头(内含双分支)
    box(ax, 4, 46.5, 48, 38, "", [], color=C_HEAD)
    ax.text(28, 81.4, "NanoDetTextHead(文本相似度头)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=C_HEAD[1])
    chip(ax, 7, 72.5, 42, 5, "cls_convs:2× DWConv(5×5)+BN+HardSwish",
         C_HEAD, fs=8.0)
    chip(ax, 7, 64.5, 42, 5.5, "AsymmetricDecoupleConv → 512 维对齐嵌入",
         C_HEAD, fs=8.0)
    chip(ax, 7, 53, 42, 9,
         "区域嵌入 F [B,512,H,W]\nL2 归一化(每位置 512 维视觉-语言特征)",
         ("#FBEBDD", "#C46A1B"), fs=8.0)
    chip(ax, 7, 48, 42, 3.5, "reg 分支:4×(reg_max+1)=32(DFL,与基线一致)",
         C_HEAD, fs=7.6)
    arrow(ax, (28, 72.5), (28, 70), lw=1.2, shrink=0)
    arrow(ax, (28, 64.5), (28, 62), lw=1.2, shrink=0)
    arrow(ax, (28, 53), (28, 51.5), lw=1.2, shrink=0)

    # ---------------- 文本侧(右)----------------
    box(ax, 68, 114, 48, 12, "文本输入(开放,可任意更换)", [
        "词表:「狗, 猫, 遥控器, …」任意中文",
        "或 RefCOCO 每样本一句指称 / 图例参考图",
    ], color=C_TEXT, title_fs=9.2)
    arrow(ax, (92, 114), (92, 110.5))
    box(ax, 68, 104, 48, 6.5, "prompt 模板:「一张{}的照片」",
        color=C_TEXT, title_fs=9.2)
    arrow(ax, (92, 104), (92, 100.5))
    box(ax, 68, 84.5, 48, 16, "Chinese-CLIP 文本塔(冻结)", [
        "RoBERTa-wwm-ext-base-chinese,512 维",
        "离线一次性编码,训练零 CLIP 开销",
    ], color=C_TEXT, title_fs=9.5)
    arrow(ax, (92, 84.5), (92, 81))
    box(ax, 68, 70, 48, 11, "text_emb T [K,512]", [
        "L2 归一化,随 checkpoint 保存(buffer)",
        "推理时 K 可任意(set_vocabulary)",
    ], color=C_TEXT, title_fs=9.5)

    # ---------------- 融合(右侧中部,F 横入 / T 直下)----------------
    arrow(ax, (52.6, 57.5), (60, 57.5), label="F", label_off=(0, 1.4))
    arrow(ax, (92, 70), (92, 64.5), label="T", label_off=(1.6, 0))
    box(ax, 60, 46.5, 56, 18, "相似度分类(融合)", [
        "logits = exp(logit_scale) · T @ F  →  [B, K, H, W]",
        "logit_scale 可学习:init ln(1/0.07),clamp ≤ ln(100)",
        "K = 词表行数(推理可任意);QFL 背景类下标 = K",
    ], color=C_FUSION, title_fs=10)

    # ---------------- 损失与推理(全宽)----------------
    arrow(ax, (28, 46.5), (28, 43))
    arrow(ax, (88, 46.5), (88, 43))
    box(ax, 4, 25, 112, 18, "训练损失(QFL 背景类宽度动态 = K)", [
        "L = 1.0·QFL(软标签:目标 = IoU × CLIP 置信度) + 0.25·DFL + 2.0·GIoU",
        "DynamicSoftLabelAssigner(aux 文本头共享词表引导);回归支路与基线完全一致",
    ], color=C_LOSS, title_fs=9.5)
    arrow(ax, (60, 25), (60, 21))
    box(ax, 4, 3, 112, 18, "开放词汇推理", [
        "① set_vocabulary(新词表) = 换分类权重,免重训(文本查图)",
        "② 图例查图:Chinese-CLIP 视觉塔参考图嵌入(同一 512 维空间)",
        "③ RefCOCO 逐样本句:meta[\"text_emb\"] [B,1,512] 训练时注入双头",
    ], color=C_OUTPUT, title_fs=9.5)

    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# YOLO 风格网络结构图:3D 特征图板块(宽 ∝ 空间分辨率)+
# Backbone → FPN(自顶向下)→ PAN(自底向上)→ Head
# ---------------------------------------------------------------------------
N_BACKBONE = ("#A8CBEA", "#3A6EA5")   # 骨干特征图
N_FPN = ("#A9DCC6", "#2E8B6F")        # FPN 自顶向下
N_PAN = ("#F8CBA0", "#C46A1B")        # PAN 自底向上
N_HEAD = ("#F5B8BB", "#C0392B")       # 检测头
N_TEXT = ("#CDB9EA", "#7D5BA6")       # 文本分支
N_INPUT = ("#D9D9D9", "#6B6B6B")
ARROW_C = "#4A4A4A"


def _shade(hexcolor, f):
    r, g, b = to_rgb(hexcolor)
    return (min(1, r * f), min(1, g * f), min(1, b * f))


def slab(ax, x, y, w, h, color, depth=(2.4, 1.9), lw=1.1):
    """等距 3D 特征图板块:x,y 为正面左下角。"""
    fc, ec = color
    dx, dy = depth
    ax.add_patch(Polygon([[x + dx, y + h + dy], [x + w + dx, y + h + dy],
                          [x + w, y + h], [x, y + h]],
                         fc=_shade(fc, 1.22), ec=ec, lw=0.8, zorder=3))
    ax.add_patch(Polygon([[x + w, y], [x + w + dx, y + dy],
                          [x + w + dx, y + h + dy], [x + w, y + h]],
                         fc=_shade(fc, 0.70), ec=ec, lw=0.8, zorder=3))
    ax.add_patch(Polygon([[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                         fc=fc, ec=ec, lw=lw, zorder=4))


def node(ax, x, y, text, r=1.9):
    """算子节点圆(Concat / Add)。"""
    ax.add_patch(Circle((x, y), r, fc="white", ec=ARROW_C, lw=1.2, zorder=5))
    ax.text(x, y, text, ha="center", va="center", fontsize=6.8,
            color="#222222", zorder=6)


def oplab(ax, x, y, s, fs=6.2, rot=0, ha="center"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color="#555555",
            rotation=rot, zorder=6,
            bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))


def flabel(ax, x, y, name, shape, color_ec, fs=7.0):
    """特征图标签:名字(彩色加粗)+ 尺寸。"""
    ax.text(x, y, name, ha="center", va="center", fontsize=fs,
            fontweight="bold", color=color_ec, zorder=6)
    ax.text(x, y - 2.3, shape, ha="center", va="center", fontsize=fs - 0.8,
            color="#333333", zorder=6)


def n_arrow(ax, p0, p1, lw=1.3):
    arrow(ax, p0, p1, color=ARROW_C, lw=lw, shrink=1)


# ---------------------------------------------------------------------------
# YOLO 风格网络结构图:3D 特征图板块(宽 ∝ 空间分辨率)
# 网格布局:FPN 行(顶,y=100)→ Backbone 行(中,y=60)→ PAN 行(底,y=28),
# 所有标签固定在板块正下/正上,旁路一律对角线/直角布线,坐标已逐一核对无重叠
# ---------------------------------------------------------------------------
N_BACKBONE = ("#A8CBEA", "#3A6EA5")   # 骨干特征图
N_FPN = ("#A9DCC6", "#2E8B6F")        # FPN 自顶向下
N_PAN = ("#F8CBA0", "#C46A1B")        # PAN 自底向上
N_HEAD = ("#F5B8BB", "#C0392B")       # 检测头
N_TEXT = ("#CDB9EA", "#7D5BA6")       # 文本分支
N_INPUT = ("#D9D9D9", "#6B6B6B")
ARROW_C = "#4A4A4A"


def _shade(hexcolor, f):
    r, g, b = to_rgb(hexcolor)
    return (min(1, r * f), min(1, g * f), min(1, b * f))


def slab(ax, x, y, w, h, color, depth=(2.4, 1.9), lw=1.1):
    """等距 3D 特征图板块:x,y 为正面左下角。"""
    fc, ec = color
    dx, dy = depth
    ax.add_patch(Polygon([[x + dx, y + h + dy], [x + w + dx, y + h + dy],
                          [x + w, y + h], [x, y + h]],
                         fc=_shade(fc, 1.22), ec=ec, lw=0.8, zorder=3))
    ax.add_patch(Polygon([[x + w, y], [x + w + dx, y + dy],
                          [x + w + dx, y + h + dy], [x + w, y + h]],
                         fc=_shade(fc, 0.70), ec=ec, lw=0.8, zorder=3))
    ax.add_patch(Polygon([[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                         fc=fc, ec=ec, lw=lw, zorder=4))


def node(ax, x, y, text, r=1.9):
    """算子圆节点(C = Concat,+ = 逐元素相加)。"""
    ax.add_patch(Circle((x, y), r, fc="white", ec=ARROW_C, lw=1.2, zorder=5))
    ax.text(x, y, text, ha="center", va="center", fontsize=6.8,
            color="#222222", zorder=6)


def oplab(ax, x, y, s, fs=6.2, rot=0, ha="center"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color="#555555",
            rotation=rot, zorder=6,
            bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))


def n_arrow(ax, p0, p1, lw=1.3):
    arrow(ax, p0, p1, color=ARROW_C, lw=lw, shrink=1)


def slab_lab(ax, cx, y_name, y_dims, name, dims, ec,
             fs1=6.2, fs2=5.6):
    """特征图两行标签:彩色加粗名字 + 深灰尺寸,水平居中于 cx。"""
    ax.text(cx, y_name, name, ha="center", va="center", fontsize=fs1,
            fontweight="bold", color=ec, zorder=6)
    ax.text(cx, y_dims, dims, ha="center", va="center", fontsize=fs2,
            color="#333333", zorder=6)


def row_title(ax, x, y, s, sub, ec):
    ax.text(x, y, s, ha="left", va="center", fontsize=7.2,
            fontweight="bold", color=ec, zorder=6)
    ax.text(x, y - 3.2, sub, ha="left", va="center", fontsize=5.8,
            color="#777777", zorder=6)


def junction(ax, x, y, r=0.6):
    ax.add_patch(Circle((x, y), r, fc=ARROW_C, ec=ARROW_C, zorder=5))


def upbox(ax, x, y, w, h, s="Up ×2"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                                fc="white", ec=ARROW_C, lw=1.0, zorder=5))
    ax.text(x + w / 2, y + h / 2, s, ha="center", va="center",
            fontsize=6.2, zorder=6)


def _draw_image_pathway(ax):
    """骨干 + GhostPAN(FPN/PAN/P6)+ 四路汇出 Head(两变体共用)。"""
    # ============ Backbone 行:y=60..76,标签在板块正下方 ============
    slab(ax, 4, 60, 18, 16, N_INPUT, lw=1.3)
    slab_lab(ax, 13, 56.2, 53.6, "输入图像", "416×416×3", N_INPUT[1])
    slab(ax, 32, 60, 13, 13, N_BACKBONE)
    slab_lab(ax, 38.5, 56.2, 53.6, "Conv 3×3 s2", "208×208×32", N_BACKBONE[1])
    slab(ax, 55, 60, 11, 13, N_BACKBONE)
    slab_lab(ax, 60.5, 56.2, 53.6, "SGBlock ×2 s2", "104×104×144", N_BACKBONE[1])
    slab(ax, 84, 60, 9, 13, N_BACKBONE)
    slab_lab(ax, 88.5, 56.2, 53.6, "C3 · SG×3 s2", "52×52×192", N_BACKBONE[1])
    slab(ax, 112, 60, 7, 13, N_BACKBONE)
    slab_lab(ax, 115.5, 56.2, 53.6, "C4 · SG×3 s2", "26×26×288", N_BACKBONE[1])
    slab(ax, 140, 60, 5.5, 13, N_BACKBONE)
    slab_lab(ax, 142.75, 56.2, 53.6, "C5 · SG×4 s2", "13×13×384", N_BACKBONE[1])
    for p0, p1 in [((22, 68), (32, 68)), ((45, 68), (55, 68)),
                   ((66, 68), (84, 68)), ((93, 68), (112, 68)),
                   ((119, 68), (140, 68))]:
        n_arrow(ax, p0, p1)
    ax.text(4, 82, "Backbone:MobileNeXt(SGBlock + KR 核精炼)",
            ha="left", va="center", fontsize=7.2, fontweight="bold",
            color=N_BACKBONE[1], zorder=6)

    # ============ FPN 行(自顶向下,右→左):y=100..111,标签在正上方 ========
    row_title(ax, 4, 105.5, "FPN 自顶向下", "Up ×2 → Concat → ghost2former",
              N_FPN[1])
    slab(ax, 68, 100, 8, 11, N_FPN)
    slab_lab(ax, 72, 116.6, 113.9, "N3", "52×52×96", N_FPN[1])
    slab(ax, 106, 100, 6, 11, N_FPN)
    slab_lab(ax, 109, 116.6, 113.9, "N4", "26×26×96", N_FPN[1])
    slab(ax, 140, 100, 5.5, 11, N_FPN)
    slab_lab(ax, 142.75, 116.6, 113.9, "C5′", "13×13×96", N_FPN[1])
    # C5 → C5′(1×1 降维,竖直)
    n_arrow(ax, (142.75, 73.4), (142.75, 99.6))
    oplab(ax, 148.5, 86.5, "1×1 Conv", fs=5.8)
    # 侧路:C4 / C3 经 1×1 对角汇入 Concat
    n_arrow(ax, (115.5, 73.4), (117.6, 103.4))
    oplab(ax, 112.6, 90, "1×1 Conv", fs=5.8)
    n_arrow(ax, (88.5, 73.4), (83.9, 103.4))
    oplab(ax, 82.2, 90, "1×1 Conv", fs=5.8)
    # C5′ → Up → C → N4
    upbox(ax, 124, 102.5, 12, 6)
    for p0, p1 in [((140, 105.5), (136.4, 105.5)),
                   ((124, 105.5), (120.1, 105.5)),
                   ((116.1, 105.5), (112.4, 105.5))]:
        n_arrow(ax, p0, p1)
    node(ax, 118, 105.5, "C")
    # N4 → Up → C → N3
    upbox(ax, 90, 102.5, 12, 6)
    for p0, p1 in [((106, 105.5), (102.4, 105.5)),
                   ((90, 105.5), (86.1, 105.5)),
                   ((82.1, 105.5), (76.4, 105.5))]:
        n_arrow(ax, p0, p1)
    node(ax, 84, 105.5, "C")

    # ============ PAN 行(自底向上,左→右):y=28..39,标签在正下方 ========
    row_title(ax, 4, 33.5, "PAN 自底向上", "DW 5×5 s2 → Concat → ghost2former",
              N_PAN[1])
    n_arrow(ax, (72, 99.6), (72, 39.4))              # N3 直落 P3
    slab(ax, 68, 28, 8, 11, N_PAN)
    slab_lab(ax, 72, 24.6, 21.9, "P3 · s8", "52×52×96", N_PAN[1])
    slab(ax, 106, 28, 6, 11, N_PAN)
    slab_lab(ax, 109, 24.6, 21.9, "P4 · s16", "26×26×96", N_PAN[1])
    slab(ax, 140, 28, 6, 11, N_PAN)
    slab_lab(ax, 143, 24.6, 21.9, "P5 · s32", "13×13×96", N_PAN[1])
    slab(ax, 172, 28, 6, 11, N_PAN)
    slab_lab(ax, 175, 24.6, 21.9, "P6 · s64", "7×7×96", N_PAN[1])
    # P3 → DW → C(N4 侧路对角汇入)→ P4
    upbox(ax, 84, 30.5, 12, 7, "DW 5×5 s2")
    for p0, p1 in [((76, 33.5), (84, 33.5)),
                   ((96, 33.5), (100.1, 33.5)),
                   ((103.9, 33.5), (106, 33.5))]:
        n_arrow(ax, p0, p1)
    node(ax, 102, 33.5, "C")
    n_arrow(ax, (109, 99.6), (102.7, 35.7))          # N4 侧路
    # P4 → DW → C(C5′ 侧路)→ P5
    upbox(ax, 118, 30.5, 12, 7, "DW 5×5 s2")
    for p0, p1 in [((112, 33.5), (118, 33.5)),
                   ((130, 33.5), (134.1, 33.5)),
                   ((137.9, 33.5), (140, 33.5))]:
        n_arrow(ax, p0, p1)
    node(ax, 136, 33.5, "C")
    # C5′ 分两路(extra_in:→ P5 Concat、→ P6 残差),干路 DW 下采样
    ax.plot([145.5, 155], [105.5, 105.5], color=ARROW_C, lw=1.3, zorder=2)
    ax.plot([155, 155], [105.5, 48], color=ARROW_C, lw=1.3, zorder=2)
    junction(ax, 155, 48)
    ax.plot([155, 136], [48, 48], color=ARROW_C, lw=1.3, zorder=2)
    ax.plot([155, 167], [48, 48], color=ARROW_C, lw=1.3, zorder=2)
    n_arrow(ax, (136, 48), (136, 35.7))
    n_arrow(ax, (167, 48), (167, 35.7))
    oplab(ax, 158.5, 78, "DW 5×5 s2", fs=5.8, rot=90)
    # P5 → DW → + ← C5′ 支路 → P6(extra_out + extra_in 残差)
    upbox(ax, 150, 30.5, 10, 7, "DW 5×5 s2")
    for p0, p1 in [((146, 33.5), (150, 33.5)),
                   ((160, 33.5), (165.1, 33.5)),
                   ((168.9, 33.5), (172, 33.5))]:
        n_arrow(ax, p0, p1)
    node(ax, 167, 33.5, "+")

    # ============ 四路汇出 Head(P3–P6 总线,零交叉)============
    elbow(ax, [(178, 33.5), (190, 33.5), (190, 39.4)], lw=1.3)   # P6
    elbow(ax, [(149, 30), (149, 17), (196, 17), (196, 39.4)], lw=1.3)   # P5
    elbow(ax, [(115, 30), (115, 13), (202, 13), (202, 39.4)], lw=1.3)   # P4
    elbow(ax, [(64, 30), (64, 9), (208, 9), (208, 39.4)], lw=1.3)       # P3
    # 上述短横线从板块侧面引出
    ax.plot([146, 149], [30, 30], color=ARROW_C, lw=1.3, zorder=2)
    ax.plot([112, 115], [30, 30], color=ARROW_C, lw=1.3, zorder=2)
    ax.plot([68, 64], [30, 30], color=ARROW_C, lw=1.3, zorder=2)


def _draw_legend(ax, extra_note=None):
    lines = [
        "Conv = Conv2d + BN + 激活      DW 5×5 = 深度可分离卷积(stride 2 下采样)"
        "      SGBlock = MobileNeXt 倒残差块(含 KR 核精炼)"
        "      ghost2former = GhostBlocks(plus) 精炼块",
        "C = Concat 通道拼接      + = 逐元素相加      Up ×2 = 双线性上采样"
        "      板块宽度 ∝ 空间分辨率      尺寸标注 H×W×C(416×416 输入,s 配置)"
        + (("      " + extra_note) if extra_note else ""),
    ]
    box(ax, 4, 0, 222, 6.8, "", [], color=("#FFFFFF", "#BBBBBB"), lw=1.0)
    ax.text(115, 4.5, lines[0], ha="center", va="center", fontsize=5.9,
            color="#444444", zorder=6)
    ax.text(115, 1.7, lines[1], ha="center", va="center", fontsize=5.9,
            color="#444444", zorder=6)


def draw_enhanced_nanodet_network(out_path):
    fig, ax = new_canvas(16.5, 10.0, 230, 140)
    ax.text(115, 136.5, "Enhanced NanoDet 网络结构(416×416 输入 · s 配置)",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#222222")
    ax.text(115, 132.3,
            "MobileNeXt(SGBlock + KR 核精炼)→ GhostPAN(FPN + PAN + P6 残差)"
            "→ NanoDetPlusHead(P3–P6 四尺度共享)",
            ha="center", va="center", fontsize=8.2, color="#666666")

    _draw_image_pathway(ax)

    # 仅训练说明(右上,虚线)
    box(ax, 162, 96, 64, 22, "仅训练(推理不含)", [
        "aux FPN = deepcopy(GhostPAN)",
        "+ SimpleConvHead(cat 主/aux 特征)",
        "辅助引导标签分配;ep ≥ 10 起输入 detach",
    ], color=("#FFF6EC", "#C46A1B"), title_fs=7.0, body_fs=6.0, dashed=True)

    # 检测头
    box(ax, 184, 40, 34, 44, "NanoDetPlusHead", [
        "(4 尺度共享)",
        "cls_convs: 2×DWConv(5×5)",
        "reg_convs: 2×DWConv(5×5)",
        "AsymmetricDecoupleConv",
        "cls 80 类 + reg 32 (DFL)",
        "Integral 解码 + 多类 NMS",
        "→ (类别, 置信度, 边界框)",
    ], color=N_HEAD, title_fs=7.6, body_fs=6.0)

    _draw_legend(ax)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_nanodet_text_network(out_path):
    fig, ax = new_canvas(16.5, 10.0, 230, 140)
    ax.text(115, 136.5, "NanoDet-Text 网络结构(文本条件开放词汇 · 416×416 输入)",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#222222")
    ax.text(115, 132.3,
            "图像路与基线一致;分类 logits = exp(logit_scale) · T @ F"
            "(K = 词表行数,推理可任意换词表)",
            ha="center", va="center", fontsize=8.2, color="#666666")

    _draw_image_pathway(ax)

    # 文本分支(右上)
    box(ax, 162, 110, 64, 8, "文本输入(开放,可任意更换)", [
        "固定词表 / RefCOCO 逐样本指称句 / 图例参考图",
    ], color=N_TEXT, title_fs=6.8, body_fs=5.8)
    n_arrow(ax, (194, 110), (194, 107.6))
    box(ax, 162, 99, 64, 8.4, "Chinese-CLIP 文本塔(冻结)", [
        "prompt「一张{}的照片」· 离线预编码",
    ], color=N_TEXT, title_fs=6.8, body_fs=5.8)
    n_arrow(ax, (194, 99), (194, 98))
    slab(ax, 176, 92, 36, 5.5, N_TEXT, depth=(1.8, 1.4))
    ax.text(194, 94.75, "text_emb T [K,512]", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=N_TEXT[1], zorder=6)
    n_arrow(ax, (194, 92), (194, 84.8))
    oplab(ax, 199, 88.4, "(冻结,不参与训练)", fs=5.6)

    # 文本相似度头
    box(ax, 184, 40, 34, 44, "NanoDetTextHead", [
        "(开放词汇)",
        "cls_convs → ADC",
        "→ 区域嵌入 F [B,512,L2]",
        "logits = exp(s) · T @ F",
        "reg: 4×(reg_max+1)=32 (DFL)",
        "QFL 背景类下标 = K",
        "推理: set_vocabulary 换词表",
    ], color=N_HEAD, title_fs=7.6, body_fs=6.0)

    _draw_legend(ax, extra_note="(冻结) = 不参与训练")
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="绘制架构图到 images/")
    parser.add_argument("--out-dir", default="images")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    p1 = os.path.join(args.out_dir, "enhanced_nanodet_architecture.png")
    p2 = os.path.join(args.out_dir, "nanodet_text_architecture.png")
    p3 = os.path.join(args.out_dir, "enhanced_nanodet_network.png")
    p4 = os.path.join(args.out_dir, "nanodet_text_network.png")
    draw_enhanced_nanodet(p1)
    draw_nanodet_text(p2)
    draw_enhanced_nanodet_network(p3)
    draw_nanodet_text_network(p4)
    for p in (p1, p2, p3, p4):
        print("saved:", p)


if __name__ == "__main__":
    main()
