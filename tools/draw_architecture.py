# -*- coding: utf-8 -*-
"""Generate the five README architecture figures (English).

Canonical filenames (as embedded in README.md):
    enhanced_nanodet_architecture.png   detector block diagram
    enhanced_nanodet_network.png        detector dataflow (640x640, g)
    nanodet_text_architecture.png       NanoDet-Text block diagram
    nanodet_text_network.png            NanoDet-Text dataflow (640x640, g)
    rerank_pipeline.png                 two-stage rerank pipeline (82.66, V4 + stage-2)

Each figure below is a self-contained renderer; free names (ax, fig, helpers)
resolve as closures, so output is identical to the standalone scripts these
were generated from.

Usage (repo root):
    python tools/draw_architecture.py                    # all five -> images/
    python tools/draw_architecture.py --out-dir images --only fig1,fig5
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_KEYS = ("fig1", "fig2", "fig3", "fig4", "fig5")

def fig1_enhanced_arch(out_dir):
    """Detector block diagram: Enhanced NanoDet g @ 640 (MobileNeXt + GhostPAN + head)."""
    #!/usr/bin/env python3
    """Figure 1/5 — Enhanced NanoDet overall architecture (block diagram)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

    PNG = os.path.join(out_dir, 'enhanced_nanodet_architecture.png')

    W, H = 13.5, 10.5
    fig = plt.figure(figsize=(W, H), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    INK = '#20262B'
    ARROW = '#46555F'
    SEC = '#5A6B76'

    PAL = {
        'gray':  dict(fill='#F1F3F5', edge='#6B7280', title='#3D4650'),
        'blue':  dict(fill='#E7F0FB', edge='#2C6BAA', title='#1D4F86'),
        'teal':  dict(fill='#E3F4F1', edge='#1F8A7D', title='#136B60'),
        'rose':  dict(fill='#FBE9EC', edge='#C25062', title='#96303F'),
        'olive': dict(fill='#EEF2E3', edge='#6E7F3C', title='#53642A'),
    }
    MONO = 'DejaVu Sans Mono'
    DASH = (0, (5, 3))


    def rbox(x, y, w, h, fc, ec, lw=1.5, r=0.10, z=2, ls='-'):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle='round,pad=0,rounding_size=%s' % r,
                                    fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls,
                                    mutation_aspect=1))


    def arrow(x0, y0, x1, y1, color=ARROW, lw=2.0, ms=15, ls='-'):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>',
                                     mutation_scale=ms, lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, zorder=3.5,
                                     linestyle=ls))


    def elbow(pts, color=ARROW, lw=1.7, ms=13, dashed=False):
        """Polyline through pts; arrowhead on the final segment."""
        ls = DASH if dashed else '-'
        for i in range(len(pts) - 2):
            ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                    color=color, lw=lw, linestyle=ls, solid_capstyle='round',
                    zorder=3.5)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>',
                                     mutation_scale=ms, lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, zorder=3.5,
                                     linestyle=ls))


    def pill(x, y, label, color, r=0.115, fs=9.5):
        ax.add_patch(Circle((x, y), r, fc=color, ec='none', zorder=5))
        ax.text(x, y, label, ha='center', va='center', fontsize=fs,
                fontweight='bold', color='white', zorder=6)


    def measure(t):
        fig.canvas.draw()
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        inv = ax.transData.inverted()
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return x0, y0, x1, y1


    def chip(xc, yc, text, fc, ec, tc='white', fs=8.5, mono=True, padx=0.10,
             pady=0.045, weight='bold'):
        t = ax.text(xc, yc, text, ha='center', va='center', fontsize=fs,
                    fontfamily=MONO if mono else 'DejaVu Sans', fontweight=weight,
                    color=tc, zorder=6)
        x0, y0, x1, y1 = measure(t)
        w = (x1 - x0) + 2 * padx
        h = (y1 - y0) + 2 * pady
        ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                                    boxstyle='round,pad=0,rounding_size=0.07',
                                    fc=fc, ec=ec, lw=1.2, zorder=5))
        return xc - w / 2, xc + w / 2, yc - h / 2, yc + h / 2


    def title_text(x, y, s, color, fs=12):
        ax.text(x, y, s, ha='left', va='center', fontsize=fs, fontweight='bold',
                color=color, zorder=4)


    def body(x, y, s, fs=9.8, color=INK, mono=False, weight='normal'):
        fam = MONO if mono else 'DejaVu Sans'
        ax.text(x, y, s, ha='left', va='center', fontsize=fs, fontfamily=fam,
                fontweight=weight, color=color, zorder=4)


    # ---------------- title ----------------
    ax.text(W / 2, 10.12, 'Enhanced NanoDet — Overall Architecture',
            ha='center', va='center', fontsize=18, fontweight='bold', color=INK)
    ax.text(W / 2, 9.77, 'MobileNeXt-2.0 backbone · GhostPAN (ghost2former) neck · '
            'NanoDetPlusHead with DFL — trained with QFL + DFL + GIoU',
            ha='center', va='center', fontsize=10.5, color=SEC)

    # ---------------- main vertical flow ----------------
    LX, LW = 0.55, 5.60
    lcx = LX + LW / 2                      # 3.35
    TX = LX + 0.54                         # 1.09 text left edge

    # 1 — input
    rbox(LX, 8.80, LW, 0.66, PAL['gray']['fill'], PAL['gray']['edge'])
    pill(0.85, 9.23, '1', PAL['gray']['edge'])
    title_text(TX, 9.23, 'Input image', PAL['gray']['title'])
    body(TX, 8.99, '3 × 640 × 640', mono=True, fs=9.5)
    arrow(lcx, 8.80, lcx, 8.55, PAL['gray']['edge'])

    # 2 — backbone
    rbox(LX, 7.59, LW, 0.96, PAL['blue']['fill'], PAL['blue']['edge'])
    pill(0.85, 8.32, '2', PAL['blue']['edge'])
    title_text(TX, 8.32, 'Backbone: MobileNeXt-2.0', PAL['blue']['title'])
    body(TX, 8.06, 'SGBlocks with KR kernel refine (+ SPP)')
    body(TX, 7.815, 'C3 384 ch /8 · C4 768 ch /16 · C5 1152 ch /32',
         mono=True, fs=9.4)
    arrow(lcx, 7.59, lcx, 7.34, PAL['blue']['edge'])

    # 3 — neck
    rbox(LX, 6.38, LW, 0.96, PAL['teal']['fill'], PAL['teal']['edge'])
    pill(0.85, 7.11, '3', PAL['teal']['edge'])
    title_text(TX, 7.11, 'Neck: GhostPAN (ghost2former)', PAL['teal']['title'])
    body(TX, 6.85, 'FPN top-down + PAN bottom-up + extra P6')
    body(TX, 6.60, 'P3–P6 · 256 ch · strides 8/16/32/64', mono=True, fs=9.4)
    arrow(lcx, 6.38, lcx, 6.13, PAL['teal']['edge'])

    # 4 — head group
    rbox(LX, 3.93, LW, 2.20, PAL['teal']['fill'], PAL['teal']['edge'], lw=1.7)
    pill(0.85, 5.94, '4', PAL['teal']['edge'])
    title_text(TX, 5.94, 'NanoDetPlusHead (4 scales shared)', PAL['teal']['title'])
    ROW_F, ROW_E = '#FFFFFF', '#9CCFC7'
    rows = [(5.28, 'cls: 2× DWConv(5×5) → AsymmetricDecoupleConv'),
            (4.72, 'cls: 80 classes'),
            (4.16, 'reg: 4×(reg_max+1) = 32 (DFL)')]
    for ry, rt in rows:
        rbox(0.80, ry, 5.10, 0.44, ROW_F, ROW_E, lw=1.0, r=0.07, z=3)
        ax.text(3.35, ry + 0.22, rt, ha='center', va='center', fontsize=9.8,
                color=INK, zorder=4)
    arrow(lcx, 3.93, lcx, 3.68, PAL['rose']['edge'])

    # 5 — label assigner
    rbox(LX, 2.82, LW, 0.86, PAL['rose']['fill'], PAL['rose']['edge'])
    pill(0.85, 3.44, '5', PAL['rose']['edge'])
    title_text(TX, 3.44, 'DynamicSoftLabelAssigner', PAL['rose']['title'])
    body(TX, 3.14, 'positives matched by joint cls-quality × IoU')
    arrow(lcx, 2.82, lcx, 2.57, PAL['rose']['edge'])

    # 6 — training loss
    rbox(LX, 1.63, LW, 0.94, PAL['rose']['fill'], PAL['rose']['edge'])
    pill(0.85, 2.33, '6', PAL['rose']['edge'])
    title_text(TX, 2.33, 'Training loss', PAL['rose']['title'])
    body(TX, 2.00, 'L = 1.0·QFL(beta=2) + 0.25·DFL + 2.0·GIoU',
         mono=True, fs=9.8, weight='bold')
    arrow(lcx, 1.63, lcx, 1.38, PAL['olive']['edge'])

    # 7 — inference
    rbox(LX, 0.52, LW, 0.86, PAL['olive']['fill'], PAL['olive']['edge'])
    pill(0.85, 1.14, '7', PAL['olive']['edge'])
    title_text(TX, 1.14, 'Inference', PAL['olive']['title'])
    body(TX, 0.845, 'Integral decode → multi-class NMS → (class, score, box)',
         mono=True, fs=9.4)

    # ---------------- training-only side column ----------------
    RX, RW = 8.35, 4.60
    rcx = RX + RW / 2                      # 10.65
    AUX = PAL['gray']['edge']

    rbox(RX, 5.84, RW, 3.26, '#F8F9FB', AUX, lw=1.5, ls=DASH)
    rbox(8.41, 8.62, 4.48, 0.42, AUX, AUX, lw=0.0, r=0.08, z=3)
    ax.text(10.65, 8.83, 'TRAINING ONLY — REMOVED AT INFERENCE', ha='center',
            va='center', fontsize=9.8, fontweight='bold', color='white', zorder=4)

    # aux FPN card
    rbox(8.63, 7.50, 4.04, 0.90, '#FFFFFF', AUX, lw=1.5, ls=DASH)
    title_text(8.85, 8.13, 'Aux FPN = deepcopy(GhostPAN)', PAL['gray']['title'],
               fs=11.5)
    body(8.85, 7.83, 'separate weights · same FPN+PAN structure')

    # arrow aux FPN -> SimpleConvHead
    elbow([(10.65, 7.50), (10.65, 6.94)], color=AUX, lw=1.6, dashed=True)
    chip(11.70, 7.22, '256 ch · 4 scales', AUX, '#4B5563', fs=8.5)

    # SimpleConvHead card
    rbox(8.63, 6.06, 4.04, 0.88, '#FFFFFF', AUX, lw=1.5, ls=DASH)
    title_text(8.85, 6.68, 'SimpleConvHead', PAL['gray']['title'], fs=11.5)
    body(8.85, 6.37, 'cat(main 256 + aux 256 = 512 ch) · 4× DWConv',
         mono=True, fs=9.0)

    # backbone -> aux FPN (detached input)
    elbow([(6.15, 8.07), (7.55, 8.07), (7.55, 7.95), (8.63, 7.95)],
          color=AUX, lw=1.6, dashed=True)
    ax.text(7.23, 8.31, 'input detached (epoch ≥ 10)', ha='center', va='center',
            fontsize=8.8, fontfamily=MONO, color=SEC, zorder=4)

    # SimpleConvHead -> assigner (aux guidance)
    elbow([(10.65, 6.06), (10.65, 3.25), (6.15, 3.25)], color=AUX, lw=1.6,
          dashed=True)
    ax.text(7.75, 3.47, 'aux guidance', ha='center', va='center', fontsize=9.0,
            color=SEC, zorder=4)

    # ---------------- result chip ----------------
    rbox(8.35, 0.62, 4.60, 0.66, '#53642A', '#3E4C20', lw=1.5, r=0.12)
    ax.text(10.65, 1.10, 'COCO val mAP', ha='center', va='center', fontsize=9.2,
            color='#DCE6C3', zorder=4)
    ax.text(10.65, 0.82, '45.1 @ 640 (g) · 31.2 @ 416 (s)', ha='center',
            va='center', fontsize=10.4, fontweight='bold', color='white',
            zorder=4)

    fig.savefig(PNG, dpi=200, facecolor='white', bbox_inches='tight',
                pad_inches=0.12)
    print('saved', PNG)

    plt.close(fig)
    return os.path.join(out_dir, 'enhanced_nanodet_architecture.png')

def fig2_enhanced_net(out_dir):
    """Detector slab dataflow 640x640 g: backbone -> FPN -> PAN -> NanoDetPlusHead."""
    # Figure 2: Enhanced NanoDet network architecture (YOLO-style 3D slab diagram)
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon

    W, H = 16.5, 10.0
    DPI = 200
    DX, DY = 0.15, 0.15          # isometric depth offset (inches)

    # palette
    GRAY_F, GRAY_E, GRAY_T = "#F1F3F5", "#6B7280", "#3D4650"
    BLUE_F, BLUE_E, BLUE_T = "#E7F0FB", "#2C6BAA", "#1D4F86"
    TEAL_F, TEAL_E, TEAL_T = "#E3F4F1", "#1F8A7D", "#136B60"
    AMB_F,  AMB_E,  AMB_T  = "#FDF3DF", "#C4871A", "#8F6208"
    BODY, ARROW, SEC = "#20262B", "#46555F", "#5A6B76"

    def lighten(hexc, f):
        """blend color toward white by factor f (0..1)"""
        r, g, b = int(hexc[1:3], 16), int(hexc[3:5], 16), int(hexc[5:7], 16)
        r = int(r + (255 - r) * f); g = int(g + (255 - g) * f); b = int(b + (255 - b) * f)
        return "#%02X%02X%02X" % (r, g, b)

    def darken(hexc, f):
        """blend color toward black by factor f"""
        r, g, b = int(hexc[1:3], 16), int(hexc[3:5], 16), int(hexc[5:7], 16)
        r = int(r * (1 - f)); g = int(g * (1 - f)); b = int(b * (1 - f))
        return "#%02X%02X%02X" % (r, g, b)

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.invert_yaxis()               # y grows downward = screen convention
    ax.axis("off")

    def slab(x, y, w, h, fam, dx=DX, dy=DY):
        """isometric 3D slab. (x,y)=front-face top-left. Returns (cx, right, top_y, bot_y)."""
        fill, edge = fam[0], fam[1]
        top = darken(fill, 0.06)
        side = darken(fill, 0.22)
        # top face
        ax.add_patch(Polygon([(x, y), (x + dx, y - dy), (x + w + dx, y - dy), (x + w, y)],
                             closed=True, fc=top, ec=edge, lw=1.1, joinstyle="round", zorder=2))
        # side face
        ax.add_patch(Polygon([(x + w, y), (x + w + dx, y - dy), (x + w + dx, y + h - dy), (x + w, y + h)],
                             closed=True, fc=side, ec=edge, lw=1.1, joinstyle="round", zorder=2))
        # front face
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fill, ec=edge, lw=1.1, zorder=3))
        return x + w / 2, x + w, y - dy, y + h

    def chip(x, y, txt, fs=8.6, pad=0.05):
        """small white rounded op-chip centered at (x,y)"""
        t = ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=BODY,
                    family="DejaVu Sans", zorder=6)
        tw = t.get_window_extent(fig.canvas.get_renderer())
        inv = ax.transData.inverted()
        p0 = inv.transform((tw.x0, tw.y0)); p1 = inv.transform((tw.x1, tw.y1))
        w = (p1[0] - p0[0]) + 2 * pad + 0.06
        h = (p0[1] - p1[1]) + 2 * pad + 0.03
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=BODY, zorder=7)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                     boxstyle="round,pad=0.02,rounding_size=0.06",
                     fc="white", ec="#9AA6AE", lw=0.9, zorder=5))
        return w, h

    def node(x, y, sym):
        ax.add_patch(Circle((x, y), 0.09, fc="white", ec="#9AA6AE", lw=0.9, zorder=5))
        ax.text(x, y, sym, ha="center", va="center", fontsize=9.5, color=BODY,
                family="DejaVu Sans", weight="bold", zorder=7)

    def arrow(p0, p1, pts=None, lw=1.4):
        a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                            lw=lw, color=ARROW, shrinkA=0, shrinkB=0, zorder=4,
                            connectionstyle="angle,angleA=0,angleB=90,rad=0" if pts else "arc3,rad=0")
        ax.add_patch(a)

    def poly(pts, lw=1.4):
        for i in range(len(pts) - 1):
            ax.plot([pts[i][0], pts[i+1][0]], [pts[i][1], pts[i+1][1]],
                    color=ARROW, lw=lw, solid_capstyle="round", zorder=4)

    def elbow(pts, lw=1.4):
        """polyline path with arrowhead on last segment"""
        for i in range(len(pts) - 2):
            ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                    color=ARROW, lw=lw, solid_capstyle="round", zorder=4)
        arrow(pts[-2], pts[-1], lw=lw)

    def label(cx, ytop, ybot, name, dims, tcol, above=False, dofs=0.36):
        if above:
            ax.text(cx, ytop - 0.10, name, ha="center", va="bottom", fontsize=10,
                    weight="bold", color=tcol, family="DejaVu Sans", zorder=6)
            ax.text(cx, ytop - 0.34, dims, ha="center", va="bottom", fontsize=8.5,
                    color=SEC, family="DejaVu Sans Mono", zorder=6)
        else:
            ax.text(cx, ybot + 0.10, name, ha="center", va="top", fontsize=10,
                    weight="bold", color=tcol, family="DejaVu Sans",
                    linespacing=1.15, zorder=6)
            ax.text(cx, ybot + dofs, dims, ha="center", va="top", fontsize=8.5,
                    color=SEC, family="DejaVu Sans Mono", zorder=6)

    # ---------------- layout constants ----------------
    L_X = 0.35                 # far-left caption x
    SLAB_H = 0.46
    ROW1_Y, ROW2_Y, ROW3_Y = 2.55, 5.30, 7.60
    X0, X1 = 1.85, 11.30

    def bw(res):
        return min(1.70, max(0.40, 0.072 * math.sqrt(res)))

    # ---------------- title ----------------
    ax.text(W/2, 0.34, "Enhanced NanoDet — Network Architecture (640 × 640, g)",
            ha="center", va="center", fontsize=17.5, weight="bold", color=BODY,
            family="DejaVu Sans", zorder=8)
    ax.text(W/2, 0.72, "MobileNeXt-2.0 → GhostPAN (FPN top-down + PAN bottom-up + extra P6) → NanoDetPlusHead (P3–P6, 4 scales shared)",
            ha="center", va="center", fontsize=10.5, color=SEC, family="DejaVu Sans", zorder=8)

    # ---------------- Row 2: backbone ----------------
    BB = [("Input",  "640×640×3",   640, "Conv 3×3 s2"),
          ("Conv 3×3 s2", "320×320×64",  320, None),
          ("SG ×1 s2", "160×160×192", 160, None),
          ("SG ×1",    "160×160×288", 160, None),
          ("SG ×3 s2\n· C3", "80×80×384",  80, None),
          ("SG ×3 s2", "40×40×576",   40, None),
          ("SG ×4\n· C4", "40×40×768", 40, None),
          ("SG ×4 s2\n+ SPP · C5", "20×20×1152", 20, None)]

    total = sum(bw(r[2]) for r in BB)
    gap = (X1 - X0 - total) / (len(BB) - 1)
    bb = []
    x = X0
    for i, (nm, dims, res, _) in enumerate(BB):
        w = bw(res)
        fam = (GRAY_F, GRAY_E, GRAY_T) if i == 0 else (BLUE_F, BLUE_E, BLUE_T)
        cx, right, ytop, ybot = slab(x, ROW2_Y, w, SLAB_H, fam)
        label(cx, ytop, ybot, nm, dims, fam[2], above=False, dofs=0.52)
        bb.append(dict(cx=cx, x=x, w=w, right=right, ytop=ytop, ybot=ybot))
        x += w + gap
    ay = ROW2_Y + SLAB_H/2
    for i in range(len(bb) - 1):
        arrow((bb[i]["right"], ay), (bb[i+1]["x"], ay), lw=1.5)
    ax.text(L_X, ay, "Backbone:\nMobileNeXt-2.0\n(SGBlock +\nKR kernel\nrefine)", ha="left", va="center",
            fontsize=8.6, weight="bold", color=BLUE_T, family="DejaVu Sans", zorder=6)

    # ---------------- Row 1: FPN (right -> left), labels ABOVE ----------------
    w20, w40, w80, w10 = bw(20), bw(40), bw(80), bw(10)
    c5x = bb[7]["cx"]; c5pL = bb[7]["x"]; c5pR = bb[7]["right"]
    node1x, node2x = 10.18, 8.552                 # concat nodes (above C4 / C3 cols)
    n4cx = node1x - 0.32 - w40/2
    n3cx = node2x - 0.32 - w80/2
    fay = ROW1_Y + SLAB_H/2

    def fpn_slab(cx, w):
        return slab(cx - w/2, ROW1_Y, w, SLAB_H, (TEAL_F, TEAL_E, TEAL_T))

    c5p = fpn_slab(c5x, w20)
    n4s = fpn_slab(n4cx, w40)
    n3s = fpn_slab(n3cx, w80)
    label(n3cx, n3s[2], n3s[3], "N3", "80×80×256", TEAL_T, above=True)
    label(n4cx, n4s[2], n4s[3], "N4", "40×40×256", TEAL_T, above=True)
    label(c5x, c5p[2], c5p[3], "C5′", "20×20×256", TEAL_T, above=True)
    ax.text(L_X, fay, "FPN\ntop-down", ha="left", va="center", fontsize=8.6,
            weight="bold", color=TEAL_T, family="DejaVu Sans", zorder=6)

    # vertical: C5 -> [1x1 Conv] -> C5'
    v1x = c5x
    cw, chh = chip(v1x, 3.90, "1×1 Conv")
    arrow((v1x, bb[7]["ytop"]), (v1x, 3.90 + chh/2))
    arrow((v1x, 3.90 - chh/2), (v1x, ROW1_Y + SLAB_H))

    # chain C5' -> [Up x2] -> (C) -> N4
    u1x = (c5pL + node1x) / 2
    u1w, u1h = chip(u1x, fay, "Up ×2")
    arrow((c5pL, fay), (u1x + u1w/2, fay))
    node(node1x, fay, "C")
    arrow((u1x - u1w/2, fay), (node1x + 0.09, fay))
    arrow((node1x - 0.09, fay), (n4cx + w40/2 + DX, fay))

    # chain N4 -> [Up x2] -> (C) -> N3
    u2x = (n4cx - w40/2 + node2x) / 2
    u2w, u2h = chip(u2x, fay, "Up ×2")
    arrow((n4cx - w40/2, fay), (u2x + u2w/2, fay))
    node(node2x, fay, "C")
    arrow((u2x - u2w/2, fay), (node2x + 0.09, fay))
    arrow((node2x - 0.09, fay), (n3cx + w80/2 + DX, fay))

    # side inputs: C4 -> node1, C3 -> node2
    sc1 = chip(node1x, 4.35, "1×1 Conv")
    sc2 = chip(node2x, 4.35, "1×1 Conv")
    arrow((node1x, bb[6]["ytop"]), (node1x, 4.35 + sc1[1]/2))
    arrow((node1x, 4.35 - sc1[1]/2), (node1x, fay + 0.09))
    arrow((node2x, bb[4]["ytop"]), (node2x, 4.35 + sc2[1]/2))
    arrow((node2x, 4.35 - sc2[1]/2), (node2x, fay + 0.09))

    # ---------------- Row 3: PAN (left -> right), labels BELOW ----------------
    paY = ROW3_Y
    pay = paY + SLAB_H/2
    p3 = slab(n3cx - w80/2, paY, w80, SLAB_H, (AMB_F, AMB_E, AMB_T))
    arrow((n3cx, ROW1_Y + SLAB_H), (n3cx, paY - DY))
    p3R = p3[1]
    p4cx = p3R + 1.25 + w40/2
    p5cx = p4cx + w40/2 + 1.40 + w20/2
    anode = p5cx + w20/2 + 1.08
    p6cx = p5cx + w20/2 + 1.28 + w10/2
    p4 = slab(p4cx - w40/2, paY, w40, SLAB_H, (AMB_F, AMB_E, AMB_T))
    p5 = slab(p5cx - w20/2, paY, w20, SLAB_H, (AMB_F, AMB_E, AMB_T))
    p6 = slab(p6cx - w10/2, paY, w10, SLAB_H, (AMB_F, AMB_E, AMB_T))
    label(p3[0], p3[2], p3[3], "P3 · s8",  "80×80×256", AMB_T, above=False)
    label(p4[0], p4[2], p4[3], "P4 · s16", "40×40×256", AMB_T, above=False)
    label(p5[0], p5[2], p5[3], "P5 · s32", "20×20×256", AMB_T, above=False)
    label(p6[0], p6[2], p6[3], "P6 · s64", "10×10×256", AMB_T, above=False)
    ax.text(L_X, pay, "PAN\nbottom-up", ha="left", va="center", fontsize=8.6,
            weight="bold", color=AMB_T, family="DejaVu Sans", zorder=6)

    cnode1 = p3R + 0.90
    cnode2 = p4[1] + 1.15

    def hstep(xa, xb, y, txt, fs=8.6):
        cxx = (xa + xb) / 2
        cwd, chd = chip(cxx, y, txt, fs=fs)
        arrow((xa, y), (cxx + cwd/2, y))
        arrow((cxx - cwd/2, y), (xb, y))

    hstep(p3R, cnode1 - 0.09, pay, "DW 5×5 s2", fs=8.5)
    node(cnode1, pay, "C")
    arrow((cnode1 + 0.09, pay), (p4cx - w40/2, pay))
    hstep(p4[1], cnode2 - 0.09, pay, "DW 5×5 s2", fs=8.5)
    node(cnode2, pay, "C")
    arrow((cnode2 + 0.09, pay), (p5cx - w20/2, pay))
    hstep(p5[1], anode - 0.09, pay, "DW 5×5 s2", fs=8.5)
    node(anode, pay, "+")
    arrow((anode + 0.09, pay), (p6cx - w10/2, pay))

    # --- PAN side input 1: N4 -> (C) before P4 (pure concat feed, NO 1x1 conv) ---
    cnode1 = p3[1] + 0.85
    arrow((n4cx, ROW1_Y + SLAB_H), (n4cx, 3.30))
    poly([(n4cx, 3.30), (cnode1, 3.30)])
    arrow((cnode1, 3.30), (cnode1, pay - 0.09))

    # --- PAN side input 2: C5' -> (C) before P5 (pure concat feed, NO 1x1 conv;
    #     residual branch right to '+' via extra_lvl_in DW 5x5 s2) ---
    col2 = 10.70
    ex2 = c5x - 0.10
    arrow((ex2, ROW1_Y + SLAB_H), (ex2, 3.30))
    poly([(ex2, 3.30), (col2, 3.30)])
    arrow((col2, 3.30), (col2, 6.97))
    poly([(col2, 6.97), (anode, 6.97)])          # residual branch right
    arrow((anode, 6.97), (anode, pay - 0.09))
    poly([(col2, 6.97), (cnode2, 6.97)])         # tee to main concat feed
    poly([(cnode2, 6.97), (cnode2, 7.20)])
    arrow((cnode2, 7.20), (cnode2, pay - 0.09))

    # ---------------- head card (right side) ----------------
    HC_X0, HC_X1, HC_Y0, HC_Y1 = 13.90, 16.30, 4.30, 8.95
    ax.add_patch(FancyBboxPatch((HC_X0, HC_Y0), HC_X1 - HC_X0, HC_Y1 - HC_Y0,
                 boxstyle="round,pad=0.02,rounding_size=0.10",
                 fc="white", ec=TEAL_E, lw=1.5, zorder=5))
    def hline(y, txt, bold=False, col=BODY, fs=8.8):
        ax.text((HC_X0 + HC_X1)/2, y, txt, ha="center", va="center", fontsize=fs,
                color=col, weight="bold" if bold else "normal",
                family="DejaVu Sans", zorder=7)
    hline(4.75, "NanoDetPlusHead", bold=True, col=TEAL_T, fs=10.5)
    hline(5.08, "(4 scales shared)", col=SEC, fs=8.8)
    hline(5.75, "cls: 2× DWConv(5×5)", fs=8.8)
    hline(6.03, "→ AsymmetricDecoupleConv", fs=8.8)
    hline(6.55, "cls: 80 classes", fs=8.8)
    hline(7.05, "reg: 4×(7+1) = 32 (DFL)", fs=8.8)
    hline(7.70, "Integral decode", fs=8.8)
    hline(7.98, "+ multi-class NMS", fs=8.8)

    # ---------------- training-only card (top right, dashed) ----------------
    TC_X0, TC_X1, TC_Y0, TC_Y1 = 12.55, 16.30, 1.30, 2.90
    ax.add_patch(FancyBboxPatch((TC_X0, TC_Y0), TC_X1 - TC_X0, TC_Y1 - TC_Y0,
                 boxstyle="round,pad=0.02,rounding_size=0.10",
                 fc="white", ec=GRAY_E, lw=1.5, ls=(0, (5, 3)), zorder=5))
    def tline(y, txt, bold=False, col=BODY, fs=8.8):
        ax.text((TC_X0 + TC_X1)/2, y, txt, ha="center", va="center", fontsize=fs,
                color=col, weight="bold" if bold else "normal",
                family="DejaVu Sans", zorder=7)
    tline(1.62, "TRAINING ONLY — removed at inference", bold=True, col=GRAY_T, fs=9.2)
    tline(2.06, "aux FPN = deepcopy(GhostPAN) + SimpleConvHead")
    tline(2.42, "aux guidance for label assignment · detached at epoch ≥ 10")
    # --- four arrows P3/P4/P5/P6 -> head card left edge (no crossings) ---
    # P6: direct from its top face up, then right into the card at the top entry.
    p6tx = p6cx
    poly([(p6tx, paY - DY), (p6tx, 7.25)])
    arrow((p6tx, 7.25), (HC_X0, 7.25))
    # P5/P4/P3: exit bottom-right corner, jog right, drop to a nested bus,
    # rise at a dedicated column, then into the card left edge.
    psl = {3: p3, 4: p4, 5: p5, 6: p6}
    NEST = [(5, 9.28, 13.70, 7.70), (4, 9.41, 13.79, 8.15), (3, 9.54, 13.88, 8.60)]
    for k, busy, colx, enty in NEST:
        sl = psl[k]
        jx = sl[1] + 0.16
        poly([(sl[1], paY + SLAB_H), (jx, paY + SLAB_H), (jx, busy), (colx, busy)])
        poly([(colx, busy), (colx, enty)])
        arrow((colx, enty), (HC_X0, enty))

    # ---------------- legend ----------------
    LG_Y0, LG_Y1 = 9.66, 9.94
    ax.add_patch(FancyBboxPatch((0.30, LG_Y0), W - 0.60, LG_Y1 - LG_Y0,
                 boxstyle="round,pad=0.02,rounding_size=0.06",
                 fc="white", ec="#B7C0C6", lw=1.0, zorder=5))
    ax.text(W/2, (LG_Y0 + LG_Y1)/2 - 0.085,
            "Conv = Conv2d + BN + ReLU6 · DW 5×5 = depthwise conv, stride 2 · SGBlock = MobileNeXt inverted residual with KR kernel refine · ghost2former = GhostBlocks (plus) refine",
            ha="center", va="center", fontsize=8.6, color=SEC, family="DejaVu Sans", zorder=7)
    ax.text(W/2, (LG_Y0 + LG_Y1)/2 + 0.085,
            "C = channel concat · + = elementwise add · Up ×2 = bilinear upscale · slab width ∝ spatial resolution · dims H×W×C",
            ha="center", va="center", fontsize=8.6, color=SEC, family="DejaVu Sans", zorder=7)

    fig.savefig(os.path.join(out_dir, "enhanced_nanodet_network.png"), dpi=DPI, facecolor="white")
    print("saved")

    plt.close(fig)
    return os.path.join(out_dir, 'enhanced_nanodet_network.png')

def fig3_text_arch(out_dir):
    """NanoDet-Text block diagram: text-similarity head + frozen RBT3 tower."""
    #!/usr/bin/env python3
    """Figure 3/5 — NanoDet-Text overall architecture (fixed winning probe).

    Fixes vs /tmp/figdrafts/variant_b.py:
      (a) tensor chips F / T appear ONLY on the two arrows feeding the similarity
          classifier; in-card duplicates removed (head row is plain text, T3 shape
          folded into the card title).
      (b) right column rhythm equalized to the left column: same inter-card gap
          (0.28 in) and same height-by-content rules (0.62 title+1 line,
          0.88 title+2 lines); row tops aligned across columns.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

    PNG = os.path.join(out_dir, 'nanodet_text_architecture.png')

    W, H = 13.5, 10.8
    fig = plt.figure(figsize=(W, H), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    INK = '#20262B'
    ARROW = '#46555F'
    SEC = '#5A6B76'

    PAL = {
        'blue':   dict(fill='#E7F0FB', edge='#2C6BAA', title='#1D4F86'),
        'teal':   dict(fill='#E3F4F1', edge='#1F8A7D', title='#136B60'),
        'violet': dict(fill='#F0EAFB', edge='#6B4FB3', title='#4F3791'),
        'amber':  dict(fill='#FDF3DF', edge='#C4871A', title='#8F6208'),
        'rose':   dict(fill='#FBE9EC', edge='#C25062', title='#96303F'),
        'olive':  dict(fill='#EEF2E3', edge='#6E7F3C', title='#53642A'),
    }
    MONO = 'DejaVu Sans Mono'
    DASH = (0, (5, 3))


    def rbox(x, y, w, h, fc, ec, lw=1.5, r=0.10, z=2, ls='-'):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle='round,pad=0,rounding_size=%s' % r,
                                    fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls,
                                    mutation_aspect=1))


    def arrow(x0, y0, x1, y1, color=ARROW, lw=1.7, ms=14):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>',
                                     mutation_scale=ms, lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, zorder=3.5))


    def pill(x, y, label, color, r=0.115, fs=9.5):
        ax.add_patch(Circle((x, y), r, fc=color, ec='none', zorder=5))
        ax.text(x, y, label, ha='center', va='center', fontsize=fs,
                fontweight='bold', color='white', zorder=6)


    def measure(t):
        fig.canvas.draw()
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        inv = ax.transData.inverted()
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return x0, y0, x1, y1


    def chip(xc, yc, text, fc, ec, tc='white', fs=8.5, mono=True, padx=0.10,
             pady=0.045, weight='bold'):
        """Centered chip; returns (x0, x1, y0, y1)."""
        t = ax.text(xc, yc, text, ha='center', va='center', fontsize=fs,
                    fontfamily=MONO if mono else 'DejaVu Sans', fontweight=weight,
                    color=tc, zorder=6)
        x0, y0, x1, y1 = measure(t)
        w = (x1 - x0) + 2 * padx
        h = (y1 - y0) + 2 * pady
        ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                                    boxstyle='round,pad=0,rounding_size=0.07',
                                    fc=fc, ec=ec, lw=1.2, zorder=5))
        return xc - w / 2, xc + w / 2, yc - h / 2, yc + h / 2


    def title_text(x, y, s, color, fs=12):
        ax.text(x, y, s, ha='left', va='center', fontsize=fs, fontweight='bold',
                color=color, zorder=4)


    def body(x, y, s, fs=9.8, color=INK, mono=False, weight='normal'):
        fam = MONO if mono else 'DejaVu Sans'
        ax.text(x, y, s, ha='left', va='center', fontsize=fs, fontfamily=fam,
                fontweight=weight, color=color, zorder=4)


    # ---------------- title ----------------
    t_title = ax.text(W / 2, 10.32, 'NanoDet-Text: Text-Conditioned Open-Vocabulary '
                      'Detection', ha='center', va='center', fontsize=18,
                      fontweight='bold', color=INK)
    t_sub = ax.text(W / 2, 9.95, 'Classification weights = similarity between region '
                    'and text embeddings — swap the vocabulary without retraining',
                    ha='center', va='center', fontsize=10.5, color=SEC)

    # ---------------- left column (image pathway) ----------------
    LX, LW = 0.60, 5.50
    LCX = LX + LW / 2            # 3.35
    LPX, LTX = 0.90, 1.16        # pill x / text x
    TOP = 9.58                   # shared top line of row 1
    GAP = 0.28                   # uniform inter-card gap

    # 1 — input image   (title + 1 line -> h 0.62)
    rbox(LX, 8.96, LW, 0.62, PAL['blue']['fill'], PAL['blue']['edge'])
    pill(LPX, 9.37, '1', PAL['blue']['edge'])
    title_text(LTX, 9.37, 'Input image', PAL['blue']['title'])
    body(LTX, 9.11, '3 × 640 × 640', mono=True, fs=9.5)
    arrow(LCX, 8.96, LCX, 8.68, PAL['blue']['edge'])

    # 2 — backbone   (title + 1 line -> h 0.62)
    rbox(LX, 8.06, LW, 0.62, PAL['blue']['fill'], PAL['blue']['edge'])
    pill(LPX, 8.47, '2', PAL['blue']['edge'])
    title_text(LTX, 8.47, 'Backbone: MobileNeXt-2.0', PAL['blue']['title'])
    body(LTX, 8.21, 'SGBlocks + KR kernel refine (+ SPP)')
    arrow(LCX, 8.06, LCX, 7.78, PAL['blue']['edge'])

    # 3 — neck   (title + 2 lines -> h 0.88)
    rbox(LX, 6.90, LW, 0.88, PAL['teal']['fill'], PAL['teal']['edge'])
    pill(LPX, 7.57, '3', PAL['teal']['edge'])
    title_text(LTX, 7.57, 'Neck: GhostPAN (ghost2former)', PAL['teal']['title'])
    body(LTX, 7.27, 'FPN top-down + PAN bottom-up · P3–P6 · 256 ch')
    body(LTX, 7.04, 'strides 8/16/32/64', mono=True, fs=9.5)
    arrow(LCX, 6.90, LCX, 6.62, PAL['teal']['edge'])

    # 4 — head group   (title + 3 sub-rows -> h 2.02)
    rbox(LX, 4.60, LW, 2.02, PAL['teal']['fill'], PAL['teal']['edge'], lw=1.7)
    pill(LPX, 6.40, '4', PAL['teal']['edge'])
    title_text(LTX, 6.40, 'NanoDetTextHead (text-similarity head)',
               PAL['teal']['title'])
    ROW_F, ROW_E = '#CDEAE4', '#8FCFC5'
    rows = [(5.70, 'cls: 2× DWConv(5×5) → AsymmetricDecoupleConv'),
            (5.195, 'Region embedding · 1024-d · L2-normalized'),
            (4.69, 'reg: 4×(reg_max+1) = 32 (DFL)')]
    for ry, rt in rows:
        rbox(0.85, ry, 5.00, 0.44, ROW_F, ROW_E, lw=1.0, r=0.07, z=3)
        ax.text(3.35, ry + 0.22, rt, ha='center', va='center', fontsize=9.8,
                color=INK, zorder=4)
    arrow(LCX, 4.60, LCX, 4.10, PAL['teal']['edge'], lw=2.0)

    # ---------------- right column (text pathway) ----------------
    RX, RW = 7.40, 5.50
    RCX = RX + RW / 2            # 10.15
    RPX, RTX = 7.70, 7.98        # pill x / text x

    # T1 — text input   (title + 1 line -> h 0.62, row 1 aligned with card 1)
    rbox(RX, 8.96, RW, 0.62, PAL['violet']['fill'], PAL['violet']['edge'])
    pill(RPX, 9.37, 'T1', PAL['violet']['edge'], r=0.135, fs=8.0)
    title_text(RTX, 9.37, 'Text input (open vocabulary)', PAL['violet']['title'])
    body(RTX, 9.11, 'vocabulary list, or per-sample referring sentence (RefCOCO)')
    arrow(RCX, 8.96, RCX, 8.68, PAL['violet']['edge'])

    # T2 — CLIP tower   (title + 2 lines -> h 0.88; frozen -> dashed outline)
    rbox(RX, 7.80, RW, 0.88, PAL['violet']['fill'], PAL['violet']['edge'],
         ls=DASH)
    pill(RPX, 8.47, 'T2', PAL['violet']['edge'], r=0.135, fs=8.0)
    title_text(RTX, 8.47, 'Chinese-CLIP RBT3 text tower (38.7M)',
               PAL['violet']['title'])
    body(RTX, 8.17, '3 transformer layers · 1024-d output · frozen')
    body(RTX, 7.94, '(FT variant: last 2 layers + projection trainable)')
    arrow(RCX, 7.80, RCX, 7.52, PAL['violet']['edge'])

    # T3 — text embeddings   (title + 1 line -> h 0.62; shape folded into title)
    rbox(RX, 6.90, RW, 0.62, PAL['violet']['fill'], PAL['violet']['edge'])
    pill(RPX, 7.31, 'T3', PAL['violet']['edge'], r=0.135, fs=8.0)
    t_t3 = ax.text(RTX, 7.31, 'Text embeddings ', ha='left', va='center',
                   fontsize=12, fontweight='bold', color=PAL['violet']['title'],
                   zorder=4)
    _, _, t3x1, _ = measure(t_t3)
    ax.text(t3x1, 7.31, 'T [K, 1024]', ha='left', va='center', fontsize=12,
            fontfamily=MONO, fontweight='bold', color=PAL['violet']['title'],
            zorder=4)
    body(RTX, 7.05, 'L2-normalized')
    arrow(RCX, 6.90, RCX, 4.10, PAL['violet']['edge'], lw=2.0)

    # arrow chips — the ONLY tensor chips in the figure
    chip(LCX, 4.35, 'F [B, 1024, H, W]', PAL['teal']['edge'], PAL['teal']['title'])
    chip(RCX, 5.50, 'T [K, 1024]', PAL['violet']['edge'], PAL['violet']['title'])

    # ---------------- fusion ----------------
    rbox(2.60, 2.76, 8.30, 1.34, PAL['amber']['fill'], PAL['amber']['edge'],
         lw=1.7)
    pill(2.90, 3.86, '5', PAL['amber']['edge'])
    title_text(3.16, 3.86, 'Similarity classifier', PAL['amber']['title'], fs=12.5)
    body(3.16, 3.52, 'logits = exp(logit_scale) · T @ F  →  [B, K, H, W]',
         mono=True, fs=10.3, weight='bold')
    body(3.16, 3.25, 'logit_scale learnable, init ln(1/0.07) · background index = K')
    body(3.16, 3.00, 'K arbitrary at inference (set_vocabulary)')

    # ---------------- training (full width) ----------------
    arrow(W / 2, 2.76, W / 2, 2.44, ARROW)
    rbox(0.60, 1.54, 12.30, 0.90, PAL['rose']['fill'], PAL['rose']['edge'])
    title_text(0.92, 2.20, 'Training loss (QFL background width = K)',
               PAL['rose']['title'], fs=12.5)
    body(0.92, 1.92, 'L = 1.0·QFL (soft target = IoU × CLIP confidence) '
         '+ 0.25·DFL + 2.0·GIoU', mono=True, fs=9.8)
    body(0.92, 1.68, 'DynamicSoftLabelAssigner guided by the aux text head · '
         'in-batch negatives K = 30')

    # ---------------- inference (left) + result chip (right) ----------------
    arrow(W / 2, 1.54, W / 2, 1.22, ARROW)
    rbox(0.60, 0.30, 7.85, 0.92, PAL['olive']['fill'], PAL['olive']['edge'])
    pill(0.90, 1.00, '6', PAL['olive']['edge'])
    title_text(1.16, 1.00, 'Open-vocabulary inference — single forward pass, '
               'zero VLM calls', PAL['olive']['title'])
    body(1.16, 0.73, 'set_vocabulary(new list) = swap class weights, no retraining',
         mono=True, fs=9.5)
    body(1.16, 0.49, 'per-sample sentence conditioning · 1.55M deployable params')

    # result chip
    rbox(8.75, 0.44, 4.15, 0.64, '#1F6F5C', '#14503F', lw=1.5, r=0.12)
    ax.text(10.825, 0.92, 'RefCOCO val Acc@0.5:', ha='center', va='center',
            fontsize=9.3, color='#D9EFE8', zorder=4)
    ax.text(10.825, 0.64, '67.87 detector  →  82.66 with two-stage rerank',
            ha='center', va='center', fontsize=10.2, fontweight='bold',
            color='white', zorder=4)

    # ---------------- dashed-key legend (frozen) ----------------
    ax.plot([11.62, 12.12], [9.95, 9.95], color=PAL['violet']['edge'], lw=1.5,
            linestyle=DASH, solid_capstyle='butt', zorder=4)
    ax.text(12.20, 9.95, 'frozen', ha='left', va='center', fontsize=9.8,
            color=SEC, zorder=4)

    # ---------------- numeric overflow audit ----------------
    # limits = card right edge minus 0.18 inner padding (canvas edges for header)
    fig.canvas.draw()
    ok = True


    def audit_one(name, t, limit):
        global ok
        x0, _, x1, _ = measure(t)
        flag = '' if x1 <= limit else '  !! OVERFLOW'
        if flag:
            ok = False
        print('%-12s x1=%6.2f  limit=%6.2f%s' % (name, x1, limit, flag))


    audit_one('title', t_title, 13.35)
    audit_one('subtitle', t_sub, 11.30)   # must clear the frozen-key legend

    # re-locate left-aligned card texts by their known positions
    by_pos = {}
    for t in ax.texts:
        xa, ya = t.get_position()
        by_pos[(round(xa, 2), round(ya, 2))] = t

    checks = [
        ('c2.body',  by_pos[(1.16, 8.21)], 5.92),
        ('c3.body1', by_pos[(1.16, 7.27)], 5.92),
        ('c4.title', by_pos[(1.16, 6.40)], 5.92),
        ('T1.body',  by_pos[(7.98, 9.11)], 12.72),
        ('T2.title', by_pos[(7.98, 8.47)], 12.72),
        ('T2.body2', by_pos[(7.98, 7.94)], 12.72),
        ('T3.title', by_pos[(7.98, 7.31)], 12.72),
        ('fus.form', by_pos[(3.16, 3.52)], 10.72),
        ('fus.body', by_pos[(3.16, 3.25)], 10.72),
        ('trn.form', by_pos[(0.92, 1.92)], 12.72),
        ('trn.body', by_pos[(0.92, 1.68)], 12.72),
        ('inf.title', by_pos[(1.16, 1.00)], 8.27),
    ]
    for nm, t, lim in checks:
        audit_one(nm, t, lim)

    print('audit_ok=%s' % ok)

    fig.savefig(PNG, dpi=200, facecolor='white', bbox_inches='tight',
                pad_inches=0.15)
    print('saved', PNG, 'audit_ok=%s' % ok)

    plt.close(fig)
    return os.path.join(out_dir, 'nanodet_text_architecture.png')

def fig4_text_net(out_dir):
    """NanoDet-Text slab dataflow 640x640 g: + violet text branch, NanoDetTextHead."""
    # Figure 4: NanoDet-Text network architecture (YOLO-style 3D slab diagram)
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon

    W, H = 16.5, 10.3
    DPI = 200
    DX, DY = 0.15, 0.15          # isometric depth offset (inches)

    # palette
    GRAY_F, GRAY_E, GRAY_T = "#F1F3F5", "#6B7280", "#3D4650"
    BLUE_F, BLUE_E, BLUE_T = "#E7F0FB", "#2C6BAA", "#1D4F86"
    TEAL_F, TEAL_E, TEAL_T = "#E3F4F1", "#1F8A7D", "#136B60"
    AMB_F,  AMB_E,  AMB_T  = "#FDF3DF", "#C4871A", "#8F6208"
    BODY, ARROW, SEC = "#20262B", "#46555F", "#5A6B76"
    VIOLET_F, VIOLET_E, VIOLET_T = "#F0EAFB", "#6B4FB3", "#4F3791"

    def lighten(hexc, f):
        """blend color toward white by factor f (0..1)"""
        r, g, b = int(hexc[1:3], 16), int(hexc[3:5], 16), int(hexc[5:7], 16)
        r = int(r + (255 - r) * f); g = int(g + (255 - g) * f); b = int(b + (255 - b) * f)
        return "#%02X%02X%02X" % (r, g, b)

    def darken(hexc, f):
        """blend color toward black by factor f"""
        r, g, b = int(hexc[1:3], 16), int(hexc[3:5], 16), int(hexc[5:7], 16)
        r = int(r * (1 - f)); g = int(g * (1 - f)); b = int(b * (1 - f))
        return "#%02X%02X%02X" % (r, g, b)

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.invert_yaxis()               # y grows downward = screen convention
    ax.axis("off")

    def slab(x, y, w, h, fam, dx=DX, dy=DY):
        """isometric 3D slab. (x,y)=front-face top-left. Returns (cx, right, top_y, bot_y)."""
        fill, edge = fam[0], fam[1]
        top = darken(fill, 0.06)
        side = darken(fill, 0.22)
        # top face
        ax.add_patch(Polygon([(x, y), (x + dx, y - dy), (x + w + dx, y - dy), (x + w, y)],
                             closed=True, fc=top, ec=edge, lw=1.1, joinstyle="round", zorder=2))
        # side face
        ax.add_patch(Polygon([(x + w, y), (x + w + dx, y - dy), (x + w + dx, y + h - dy), (x + w, y + h)],
                             closed=True, fc=side, ec=edge, lw=1.1, joinstyle="round", zorder=2))
        # front face
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fill, ec=edge, lw=1.1, zorder=3))
        return x + w / 2, x + w, y - dy, y + h

    def chip(x, y, txt, fs=8.6, pad=0.05):
        """small white rounded op-chip centered at (x,y)"""
        t = ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=BODY,
                    family="DejaVu Sans", zorder=6)
        tw = t.get_window_extent(fig.canvas.get_renderer())
        inv = ax.transData.inverted()
        p0 = inv.transform((tw.x0, tw.y0)); p1 = inv.transform((tw.x1, tw.y1))
        w = (p1[0] - p0[0]) + 2 * pad + 0.06
        h = (p0[1] - p1[1]) + 2 * pad + 0.03
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=BODY, zorder=7)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                     boxstyle="round,pad=0.02,rounding_size=0.06",
                     fc="white", ec="#9AA6AE", lw=0.9, zorder=5))
        return w, h

    def node(x, y, sym):
        ax.add_patch(Circle((x, y), 0.09, fc="white", ec="#9AA6AE", lw=0.9, zorder=5))
        ax.text(x, y, sym, ha="center", va="center", fontsize=9.5, color=BODY,
                family="DejaVu Sans", weight="bold", zorder=7)

    def arrow(p0, p1, pts=None, lw=1.4, col=ARROW):
        a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                            lw=lw, color=col, shrinkA=0, shrinkB=0, zorder=4,
                            connectionstyle="angle,angleA=0,angleB=90,rad=0" if pts else "arc3,rad=0")
        ax.add_patch(a)

    def poly(pts, lw=1.4):
        for i in range(len(pts) - 1):
            ax.plot([pts[i][0], pts[i+1][0]], [pts[i][1], pts[i+1][1]],
                    color=ARROW, lw=lw, solid_capstyle="round", zorder=4)

    def elbow(pts, lw=1.4):
        """polyline path with arrowhead on last segment"""
        for i in range(len(pts) - 2):
            ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                    color=ARROW, lw=lw, solid_capstyle="round", zorder=4)
        arrow(pts[-2], pts[-1], lw=lw)

    def label(cx, ytop, ybot, name, dims, tcol, above=False, dofs=0.36):
        if above:
            ax.text(cx, ytop - 0.10, name, ha="center", va="bottom", fontsize=10,
                    weight="bold", color=tcol, family="DejaVu Sans", zorder=6)
            ax.text(cx, ytop - 0.34, dims, ha="center", va="bottom", fontsize=8.5,
                    color=SEC, family="DejaVu Sans Mono", zorder=6)
        else:
            ax.text(cx, ybot + 0.10, name, ha="center", va="top", fontsize=10,
                    weight="bold", color=tcol, family="DejaVu Sans",
                    linespacing=1.15, zorder=6)
            ax.text(cx, ybot + dofs, dims, ha="center", va="top", fontsize=8.5,
                    color=SEC, family="DejaVu Sans Mono", zorder=6)

    # ---------------- layout constants ----------------
    L_X = 0.35                 # far-left caption x
    SLAB_H = 0.46
    ROW1_Y, ROW2_Y, ROW3_Y = 2.55, 5.30, 7.60
    X0, X1 = 1.85, 11.30

    def bw(res):
        return min(1.70, max(0.40, 0.072 * math.sqrt(res)))

    # ---------------- title ----------------
    ax.text(W/2, 0.34, "NanoDet-Text — Network Architecture (640 × 640, g)",
            ha="center", va="center", fontsize=17.5, weight="bold", color=BODY,
            family="DejaVu Sans", zorder=8)
    ax.text(W/2, 0.72, "MobileNeXt-2.0 → GhostPAN → NanoDetTextHead (text-similarity head) · frozen RBT3 text tower (38.7M, 1024-d)",
            ha="center", va="center", fontsize=10.5, color=SEC, family="DejaVu Sans", zorder=8)

    # ---------------- Row 2: backbone ----------------
    BB = [("Input",  "640×640×3",   640, "Conv 3×3 s2"),
          ("Conv 3×3 s2", "320×320×64",  320, None),
          ("SG ×1 s2", "160×160×192", 160, None),
          ("SG ×1",    "160×160×288", 160, None),
          ("SG ×3 s2\n· C3", "80×80×384",  80, None),
          ("SG ×3 s2", "40×40×576",   40, None),
          ("SG ×4\n· C4", "40×40×768", 40, None),
          ("SG ×4 s2\n+ SPP · C5", "20×20×1152", 20, None)]

    total = sum(bw(r[2]) for r in BB)
    gap = (X1 - X0 - total) / (len(BB) - 1)
    bb = []
    x = X0
    for i, (nm, dims, res, _) in enumerate(BB):
        w = bw(res)
        fam = (GRAY_F, GRAY_E, GRAY_T) if i == 0 else (BLUE_F, BLUE_E, BLUE_T)
        cx, right, ytop, ybot = slab(x, ROW2_Y, w, SLAB_H, fam)
        label(cx, ytop, ybot, nm, dims, fam[2], above=False, dofs=0.52)
        bb.append(dict(cx=cx, x=x, w=w, right=right, ytop=ytop, ybot=ybot))
        x += w + gap
    ay = ROW2_Y + SLAB_H/2
    for i in range(len(bb) - 1):
        arrow((bb[i]["right"], ay), (bb[i+1]["x"], ay), lw=1.5)
    ax.text(L_X, ay, "Backbone:\nMobileNeXt-2.0\n(SGBlock +\nKR kernel\nrefine)", ha="left", va="center",
            fontsize=8.6, weight="bold", color=BLUE_T, family="DejaVu Sans", zorder=6)

    # ---------------- Row 1: FPN (right -> left), labels ABOVE ----------------
    w20, w40, w80, w10 = bw(20), bw(40), bw(80), bw(10)
    c5x = bb[7]["cx"]; c5pL = bb[7]["x"]; c5pR = bb[7]["right"]
    node1x, node2x = 10.18, 8.552                 # concat nodes (above C4 / C3 cols)
    n4cx = node1x - 0.32 - w40/2
    n3cx = node2x - 0.32 - w80/2
    fay = ROW1_Y + SLAB_H/2

    def fpn_slab(cx, w):
        return slab(cx - w/2, ROW1_Y, w, SLAB_H, (TEAL_F, TEAL_E, TEAL_T))

    c5p = fpn_slab(c5x, w20)
    n4s = fpn_slab(n4cx, w40)
    n3s = fpn_slab(n3cx, w80)
    label(n3cx, n3s[2], n3s[3], "N3", "80×80×256", TEAL_T, above=True)
    label(n4cx, n4s[2], n4s[3], "N4", "40×40×256", TEAL_T, above=True)
    label(c5x, c5p[2], c5p[3], "C5′", "20×20×256", TEAL_T, above=True)
    ax.text(L_X, fay, "FPN\ntop-down", ha="left", va="center", fontsize=8.6,
            weight="bold", color=TEAL_T, family="DejaVu Sans", zorder=6)

    # vertical: C5 -> [1x1 Conv] -> C5'
    v1x = c5x
    cw, chh = chip(v1x, 3.90, "1×1 Conv")
    arrow((v1x, bb[7]["ytop"]), (v1x, 3.90 + chh/2))
    arrow((v1x, 3.90 - chh/2), (v1x, ROW1_Y + SLAB_H))

    # chain C5' -> [Up x2] -> (C) -> N4
    u1x = (c5pL + node1x) / 2
    u1w, u1h = chip(u1x, fay, "Up ×2")
    arrow((c5pL, fay), (u1x + u1w/2, fay))
    node(node1x, fay, "C")
    arrow((u1x - u1w/2, fay), (node1x + 0.09, fay))
    arrow((node1x - 0.09, fay), (n4cx + w40/2 + DX, fay))

    # chain N4 -> [Up x2] -> (C) -> N3
    u2x = (n4cx - w40/2 + node2x) / 2
    u2w, u2h = chip(u2x, fay, "Up ×2")
    arrow((n4cx - w40/2, fay), (u2x + u2w/2, fay))
    node(node2x, fay, "C")
    arrow((u2x - u2w/2, fay), (node2x + 0.09, fay))
    arrow((node2x - 0.09, fay), (n3cx + w80/2 + DX, fay))

    # side inputs: C4 -> node1, C3 -> node2
    sc1 = chip(node1x, 4.35, "1×1 Conv")
    sc2 = chip(node2x, 4.35, "1×1 Conv")
    arrow((node1x, bb[6]["ytop"]), (node1x, 4.35 + sc1[1]/2))
    arrow((node1x, 4.35 - sc1[1]/2), (node1x, fay + 0.09))
    arrow((node2x, bb[4]["ytop"]), (node2x, 4.35 + sc2[1]/2))
    arrow((node2x, 4.35 - sc2[1]/2), (node2x, fay + 0.09))

    # ---------------- Row 3: PAN (left -> right), labels BELOW ----------------
    paY = ROW3_Y
    pay = paY + SLAB_H/2
    p3 = slab(n3cx - w80/2, paY, w80, SLAB_H, (AMB_F, AMB_E, AMB_T))
    arrow((n3cx, ROW1_Y + SLAB_H), (n3cx, paY - DY))
    p3R = p3[1]
    p4cx = p3R + 1.25 + w40/2
    p5cx = p4cx + w40/2 + 1.40 + w20/2
    anode = p5cx + w20/2 + 1.08
    p6cx = p5cx + w20/2 + 1.28 + w10/2
    p4 = slab(p4cx - w40/2, paY, w40, SLAB_H, (AMB_F, AMB_E, AMB_T))
    p5 = slab(p5cx - w20/2, paY, w20, SLAB_H, (AMB_F, AMB_E, AMB_T))
    p6 = slab(p6cx - w10/2, paY, w10, SLAB_H, (AMB_F, AMB_E, AMB_T))
    label(p3[0], p3[2], p3[3], "P3 · s8",  "80×80×256", AMB_T, above=False)
    label(p4[0], p4[2], p4[3], "P4 · s16", "40×40×256", AMB_T, above=False)
    label(p5[0], p5[2], p5[3], "P5 · s32", "20×20×256", AMB_T, above=False)
    label(p6[0], p6[2], p6[3], "P6 · s64", "10×10×256", AMB_T, above=False)
    ax.text(L_X, pay, "PAN\nbottom-up", ha="left", va="center", fontsize=8.6,
            weight="bold", color=AMB_T, family="DejaVu Sans", zorder=6)

    cnode1 = p3R + 0.90
    cnode2 = p4[1] + 1.15

    def hstep(xa, xb, y, txt, fs=8.6):
        cxx = (xa + xb) / 2
        cwd, chd = chip(cxx, y, txt, fs=fs)
        arrow((xa, y), (cxx + cwd/2, y))
        arrow((cxx - cwd/2, y), (xb, y))

    hstep(p3R, cnode1 - 0.09, pay, "DW 5×5 s2", fs=8.5)
    node(cnode1, pay, "C")
    arrow((cnode1 + 0.09, pay), (p4cx - w40/2, pay))
    hstep(p4[1], cnode2 - 0.09, pay, "DW 5×5 s2", fs=8.5)
    node(cnode2, pay, "C")
    arrow((cnode2 + 0.09, pay), (p5cx - w20/2, pay))
    hstep(p5[1], anode - 0.09, pay, "DW 5×5 s2", fs=8.5)
    node(anode, pay, "+")
    arrow((anode + 0.09, pay), (p6cx - w10/2, pay))

    # --- PAN side input 1: N4 -> (C) before P4 (pure concat feed, NO 1x1 conv) ---
    cnode1 = p3[1] + 0.85
    arrow((n4cx, ROW1_Y + SLAB_H), (n4cx, 3.30))
    poly([(n4cx, 3.30), (cnode1, 3.30)])
    arrow((cnode1, 3.30), (cnode1, pay - 0.09))

    # --- PAN side input 2: C5' -> (C) before P5 (pure concat feed, NO 1x1 conv;
    #     residual branch right to '+' via extra_lvl_in DW 5x5 s2) ---
    col2 = 10.70
    ex2 = c5x - 0.10
    arrow((ex2, ROW1_Y + SLAB_H), (ex2, 3.30))
    poly([(ex2, 3.30), (col2, 3.30)])
    arrow((col2, 3.30), (col2, 6.97))
    poly([(col2, 6.97), (anode, 6.97)])          # residual branch right
    arrow((anode, 6.97), (anode, pay - 0.09))
    poly([(col2, 6.97), (cnode2, 6.97)])         # tee to main concat feed
    poly([(cnode2, 6.97), (cnode2, 7.20)])
    arrow((cnode2, 7.20), (cnode2, pay - 0.09))

    # ---------------- head card (right side) ----------------
    HC_X0, HC_X1, HC_Y0, HC_Y1 = 13.90, 16.30, 4.30, 8.95
    ax.add_patch(FancyBboxPatch((HC_X0, HC_Y0), HC_X1 - HC_X0, HC_Y1 - HC_Y0,
                 boxstyle="round,pad=0.02,rounding_size=0.10",
                 fc="white", ec=TEAL_E, lw=1.5, zorder=5))
    def hline(y, txt, bold=False, col=BODY, fs=8.8):
        ax.text((HC_X0 + HC_X1)/2, y, txt, ha="center", va="center", fontsize=fs,
                color=col, weight="bold" if bold else "normal",
                family="DejaVu Sans", zorder=7)
    hline(4.72, "NanoDetTextHead", bold=True, col=TEAL_T, fs=10.5)
    hline(5.04, "(4 scales shared)", col=SEC, fs=8.8)
    hline(5.62, "cls: 2× DWConv(5×5)", fs=8.8)
    hline(5.90, "→ AsymmetricDecoupleConv", fs=8.8)
    hline(6.40, "Region embedding F [B, 1024, H, W]", fs=8.5)
    hline(6.90, "reg: 4×(7+1) = 32 (DFL)", fs=8.8)
    hline(7.40, "logits = exp(logit_scale) · T @ F", fs=8.5)
    hline(7.70, "bg = index K · 80 classes → any K", fs=8.5)
    hline(8.22, "Integral decode", fs=8.8)
    hline(8.50, "+ multi-class NMS", fs=8.8)

    # ---------------- training-only card (top left, dashed) ----------------
    TC_X0, TC_X1, TC_Y0, TC_Y1 = 0.40, 4.80, 1.05, 2.25
    ax.add_patch(FancyBboxPatch((TC_X0, TC_Y0), TC_X1 - TC_X0, TC_Y1 - TC_Y0,
                 boxstyle="round,pad=0.02,rounding_size=0.10",
                 fc="white", ec=GRAY_E, lw=1.5, ls=(0, (5, 3)), zorder=5))
    def tline(y, txt, bold=False, col=BODY, fs=8.8):
        ax.text((TC_X0 + TC_X1)/2, y, txt, ha="center", va="center", fontsize=fs,
                color=col, weight="bold" if bold else "normal",
                family="DejaVu Sans", zorder=7)
    tline(1.35, "TRAINING ONLY — removed at inference", bold=True, col=GRAY_T, fs=9.2)
    tline(1.68, "aux FPN = deepcopy(GhostPAN) + SimpleConvTextHead")
    tline(1.97, "aux guidance for label assignment · detached at epoch ≥ 1")

    # ---------------- violet text branch (above head card) ----------------
    TB_X0, TB_X1 = 13.90, 16.30
    TB_CX = (TB_X0 + TB_X1) / 2
    # (a) text input card
    TA_Y0, TA_Y1 = 1.32, 2.12
    ax.add_patch(FancyBboxPatch((TB_X0, TA_Y0), TB_X1 - TB_X0, TA_Y1 - TA_Y0,
                 boxstyle="round,pad=0.02,rounding_size=0.10",
                 fc=VIOLET_F, ec=VIOLET_E, lw=1.5, zorder=5))
    def vline(y, txt, bold=False, col=BODY, fs=8.8, fam="DejaVu Sans"):
        ax.text(TB_CX, y, txt, ha="center", va="center", fontsize=fs,
                color=col, weight="bold" if bold else "normal",
                family=fam, zorder=7)
    vline(1.56, "Text input", bold=True, col=VIOLET_T, fs=9.2)
    vline(1.81, "referring sentence /", fs=8.5)
    vline(1.98, "vocabulary list", fs=8.5)
    arrow((TB_CX, TA_Y1), (TB_CX, 2.40), col=VIOLET_E)
    # (b) frozen Chinese-CLIP RBT3 text tower card (dashed edge = frozen weights)
    TB_Y0, TB_Y1 = 2.40, 3.32
    ax.add_patch(FancyBboxPatch((TB_X0, TB_Y0), TB_X1 - TB_X0, TB_Y1 - TB_Y0,
                 boxstyle="round,pad=0.02,rounding_size=0.10",
                 fc=VIOLET_F, ec=VIOLET_E, lw=1.5, ls=(0, (5, 3)), zorder=5))
    vline(2.63, "Chinese-CLIP RBT3 text tower", bold=True, col=VIOLET_T, fs=9.2)
    vline(2.87, "3 layers · 38.7M · 1024-d", fs=8.5)
    chip(TB_CX, 3.11, "frozen", fs=8.5)
    arrow((TB_CX, TB_Y1), (TB_CX, 3.54), col=VIOLET_E)
    # (c) text embedding slab T [K×1024]
    tslab = slab(TB_CX - 1.05/2, 3.54, 1.05, SLAB_H, (VIOLET_F, VIOLET_E, VIOLET_T))
    ax.text(TB_CX, 3.72, "T", ha="center", va="center", fontsize=10.5,
            weight="bold", color=VIOLET_T, family="DejaVu Sans", zorder=7)
    ax.text(TB_CX, 3.90, "K×1024", ha="center", va="center", fontsize=8.5,
            color=SEC, family="DejaVu Sans Mono", zorder=7)
    arrow((TB_CX, tslab[3]), (TB_CX, HC_Y0), col=VIOLET_E)

    # --- four arrows P3/P4/P5/P6 -> head card left edge (no crossings) ---
    # P6: direct from its top face up, then right into the card at the top entry.
    p6tx = p6cx
    poly([(p6tx, paY - DY), (p6tx, 7.25)])
    arrow((p6tx, 7.25), (HC_X0, 7.25))
    # P5/P4/P3: exit bottom-right corner, jog right, drop to a nested bus,
    # rise at a dedicated column, then into the card left edge.
    psl = {3: p3, 4: p4, 5: p5, 6: p6}
    NEST = [(5, 9.28, 13.70, 7.70), (4, 9.41, 13.79, 8.15), (3, 9.54, 13.88, 8.60)]
    for k, busy, colx, enty in NEST:
        sl = psl[k]
        jx = sl[1] + 0.16
        poly([(sl[1], paY + SLAB_H), (jx, paY + SLAB_H), (jx, busy), (colx, busy)])
        poly([(colx, busy), (colx, enty)])
        arrow((colx, enty), (HC_X0, enty))

    # ---------------- legend ----------------
    LG_Y0, LG_Y1 = 9.62, 10.14
    ax.add_patch(FancyBboxPatch((0.30, LG_Y0), W - 0.60, LG_Y1 - LG_Y0,
                 boxstyle="round,pad=0.02,rounding_size=0.06",
                 fc="white", ec="#B7C0C6", lw=1.0, zorder=5))
    ax.text(W/2, (LG_Y0 + LG_Y1)/2 - 0.155,
            "Conv = Conv2d + BN + ReLU6 · DW 5×5 = depthwise conv, stride 2 · SGBlock = MobileNeXt inverted residual with KR kernel refine · ghost2former = GhostBlocks (plus) refine",
            ha="center", va="center", fontsize=8.6, color=SEC, family="DejaVu Sans", zorder=7)
    ax.text(W/2, (LG_Y0 + LG_Y1)/2,
            "C = channel concat · + = elementwise add · Up ×2 = bilinear upscale · slab width ∝ spatial resolution · dims H×W×C",
            ha="center", va="center", fontsize=8.6, color=SEC, family="DejaVu Sans", zorder=7)
    ax.text(W/2, (LG_Y0 + LG_Y1)/2 + 0.155,
            "(frozen) = excluded from training · FT variant trains last 2 layers + text_projection (lr × 0.1)",
            ha="center", va="center", fontsize=8.6, color=SEC, family="DejaVu Sans", zorder=7)

    fig.savefig(os.path.join(out_dir, "nanodet_text_network.png"), dpi=DPI, facecolor="white")
    print("saved")

    plt.close(fig)
    return os.path.join(out_dir, 'nanodet_text_network.png')

def fig5_rerank(out_dir):
    """Two-stage rerank pipeline: detector -> V4 set verifier -> box-reg + V6 spatial stage-2 (67.87/82.36/82.59/82.66)."""
    #!/usr/bin/env python3
    """Figure 5/5 — Two-stage candidate reranking pipeline (horizontal, NEW figure).

    Family helpers reused from /tmp/figdrafts/variant_b.py via /tmp/figfinal/fig3_text_arch.py.
    Canvas exactly 15 x 7.2 in (drawn full-bleed, no tight crop); stack vertically
    balanced (equal top/bottom margins).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

    PNG = os.path.join(out_dir, 'rerank_pipeline.png')

    W, H = 15.0, 7.2
    fig = plt.figure(figsize=(W, H), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    INK = '#20262B'
    ARROW = '#46555F'
    SEC = '#5A6B76'

    PAL = {
        'blue':   dict(fill='#E7F0FB', edge='#2C6BAA', title='#1D4F86'),
        'teal':   dict(fill='#E3F4F1', edge='#1F8A7D', title='#136B60'),
        'violet': dict(fill='#F0EAFB', edge='#6B4FB3', title='#4F3791'),
        'amber':  dict(fill='#FDF3DF', edge='#C4871A', title='#8F6208'),
        'rose':   dict(fill='#FBE9EC', edge='#C25062', title='#96303F'),
        'olive':  dict(fill='#EEF2E3', edge='#6E7F3C', title='#53642A'),
    }
    SANS = 'DejaVu Sans'
    MONO = 'DejaVu Sans Mono'
    DASH = (0, (5, 3))


    def rbox(x, y, w, h, fc, ec, lw=1.5, r=0.10, z=2, ls='-'):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle='round,pad=0,rounding_size=%s' % r,
                                    fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls,
                                    mutation_aspect=1))


    def arrow(x0, y0, x1, y1, color=ARROW, lw=2.2, ms=16):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>',
                                     mutation_scale=ms, lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, zorder=3.5))


    def pill(x, y, label, color, r=0.115, fs=9.5):
        ax.add_patch(Circle((x, y), r, fc=color, ec='none', zorder=5))
        ax.text(x, y, label, ha='center', va='center', fontsize=fs,
                fontweight='bold', color='white', zorder=6)


    def measure(t):
        fig.canvas.draw()
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        inv = ax.transData.inverted()
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return x0, y0, x1, y1


    def chip(xc, yc, text, fc, ec, tc='white', fs=9.5, mono=True, padx=0.11,
             pady=0.055, lw=1.3):
        """Centered chip; returns (x0, x1, y0, y1)."""
        t = ax.text(xc, yc, text, ha='center', va='center', fontsize=fs,
                    fontfamily=MONO if mono else SANS, fontweight='bold',
                    color=tc, zorder=6)
        x0, y0, x1, y1 = measure(t)
        w = (x1 - x0) + 2 * padx
        h = (y1 - y0) + 2 * pady
        ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                                    boxstyle='round,pad=0,rounding_size=0.07',
                                    fc=fc, ec=ec, lw=lw, zorder=5))
        return xc - w / 2, xc + w / 2, yc - h / 2, yc + h / 2


    def title_text(x, y, s, color, fs=12.2):
        ax.text(x, y, s, ha='left', va='center', fontsize=fs, fontweight='bold',
                color=color, zorder=4)


    def bodyc(cx, y, s, fs=9.9, color=INK, mono=False, weight='normal'):
        """Card body line, centered on the card axis."""
        fam = MONO if mono else SANS
        return ax.text(cx, y, s, ha='center', va='center', fontsize=fs,
                       fontfamily=fam, fontweight=weight, color=color, zorder=4)


    def segline(parts, xc, y):
        """One visual line made of alternating sans/mono bold runs, centered."""
        ts = []
        for s, mono, col, fs in parts:
            ts.append(ax.text(0, y, s, ha='left', va='center', fontsize=fs,
                              fontfamily=MONO if mono else SANS, fontweight='bold',
                              color=col, zorder=4))
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        inv = ax.transData.inverted()
        widths = []
        for t in ts:
            bb = t.get_window_extent(renderer=rend)
            (a, _), (b, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
            widths.append(b - a)
        x = xc - sum(widths) / 2.0
        for t, w in zip(ts, widths):
            t.set_position((x, y))
            x += w
        return sum(widths)


    # ---------------- header ----------------
    t_title = ax.text(W / 2, 6.20, 'Two-Stage Candidate Reranking — 82.66 '
                      'Acc@0.5 on RefCOCO val', ha='center', va='center',
                      fontsize=17.5, fontweight='bold', color=INK)
    t_sub = ax.text(W / 2, 5.87, 'A 0.53M set verifier, box regressor and spatial '
                    'stage-2 rescore the frozen detector’s top-20 — '
                    '+14.79 pp, zero VLM calls',
                    ha='center', va='center', fontsize=10.5, color=SEC)

    # dashed-key legend (top right, on the subtitle line)
    ax.plot([12.55, 13.05], [5.87, 5.87], color=PAL['blue']['edge'], lw=1.5,
            linestyle=DASH, solid_capstyle='butt', zorder=4)
    t_leg = ax.text(13.13, 5.87, 'frozen', ha='left', va='center', fontsize=9.8,
                    color=SEC, zorder=4)

    # ---------------- geometry ----------------
    CT, CB = 5.54, 2.74            # card top / bottom (equal heights, h = 2.80)
    CW = 2.79                      # card width
    YMID = (CT + CB) / 2           # 4.14 — arrow axis
    TITLE_Y = CT - 0.42            # 5.12 pill/title line
    BODY_C = (CB + 0.30 + CT - 0.88) / 2.0     # body block center = 3.85
    STEP = 0.36

    CARDS = [
        dict(x=0.51, key='blue', num='1', title='Frozen detector', dash=True,
             lines=[('NanoDet-Text 640_g + RBT3', False, 'normal'),
                    ('(ep10–12 weight soup)', False, 'normal'),
                    ('top-20 candidates per sentence', False, 'normal'),
                    ('321k train sentences mined', False, 'normal')]),
        dict(x=4.24, key='violet', num='2', title='Candidate features', dash=False,
             lines=[('1288-d = 256+1024+6+1+1', True, 'bold', 9.9),
                    ('FPN RoI 256 | text embedding 1024', False, 'normal', 9.5),
                    ('geometry 6 | det score 1', False, 'normal', 9.9),
                    ('CLIP crop cosine 1', False, 'normal', 9.9)]),
        dict(x=7.97, key='amber', num='3', title='Set verifier V4 (0.53M)', dash=False,
             lines=[('listwise softmax CE + 0.3·BCE', False, 'normal'),
                    ('V4: text cross-attn + candidate', False, 'normal'),
                    ('self-attn + per-head geometry bias', False, 'normal'),
                    ('labels mined at IoU ≥ 0.5', False, 'normal'),
                    ('prediction = argmax (α = 0)', False, 'normal')]),
        dict(x=11.70, key='teal', num='4', title='Box reg + stage-2', dash=False,
             lines=[('SmoothL1 Δx, Δy, Δw, Δh', True, 'normal'),
                    ('on the selected box', False, 'normal'),
                    ('V6 spatial re-ranks V4 top-5', False, 'normal'),
                    ('(82.66 = authorized diagnostic)', False, 'normal')]),
    ]

    audit_objs = []          # (name, text_artist, kind, x0card)
    for c in CARDS:
        x0 = c['x']
        p = PAL[c['key']]
        cx = x0 + CW / 2
        rbox(x0, CB, CW, CT - CB, p['fill'], p['edge'], ls=DASH if c['dash'] else '-')
        pill(x0 + 0.28, TITLE_Y, c['num'], p['edge'])
        title_text(x0 + 0.54, TITLE_Y, c['title'], p['title'])
        n = len(c['lines'])
        y_first = BODY_C + (n - 1) * STEP / 2.0
        for i, ln in enumerate(c['lines']):
            s, mono, w = ln[0], ln[1], ln[2]
            fs = ln[3] if len(ln) > 3 else 9.9
            yy = y_first - i * STEP
            t = bodyc(cx, yy, s, fs=fs, mono=mono,
                      weight='bold' if w == 'bold' else 'normal')
            audit_objs.append(('c%s.line%d' % (c['num'], i + 1), t, 'card', x0))

    # ---------------- arrows + score chips ----------------
    G1L, G1R = 0.51 + CW, 4.24          # 3.30 / 4.24
    G2L, G2R = 7.03, 7.97
    G3L, G3R = 10.76, 11.70

    arrow(G1L, YMID, G1R, YMID)
    arrow(G2L, YMID, G2R, YMID)
    arrow(G3L, YMID, G3R, YMID)

    cb1 = chip((G1L + G1R) / 2, YMID, '67.87', 'white', PAL['blue']['edge'],
               tc=PAL['blue']['title'])
    t_cap1 = ax.text((G1L + G1R) / 2, 3.80, 'detector', ha='center', va='center',
                     fontsize=9.8, color=SEC, zorder=4)
    cb3 = chip((G3L + G3R) / 2, YMID, '82.36', 'white', PAL['amber']['edge'],
               tc=PAL['amber']['title'])
    t_cap3 = ax.text((G3L + G3R) / 2, 3.80, '+ V4 verifier', ha='center', va='center',
                     fontsize=9.4, color=SEC, zorder=4)
    cb4 = chip(13.94, CT, '82.66', 'white', PAL['teal']['edge'],
               tc=PAL['teal']['title'])

    # final stage -> evaluation band
    arrow(11.70 + CW / 2, CB, 11.70 + CW / 2, 2.40, PAL['teal']['edge'])

    # ---------------- results band (full width, olive) ----------------
    rbox(0.51, 1.40, 13.98, 1.00, PAL['olive']['fill'], PAL['olive']['edge'])
    band_w = segline(
        [('RefCOCO val —  detector ', False, PAL['olive']['title'], 13.0),
         ('67.87', True, PAL['olive']['title'], 13.0),
         ('  →  + V4 verifier ', False, PAL['olive']['title'], 13.0),
         ('82.36', True, PAL['olive']['title'], 13.0),
         ('  →  + box reg ', False, PAL['olive']['title'], 13.0),
         ('82.59', True, PAL['olive']['title'], 13.0),
         ('  →  + spatial ', False, PAL['olive']['title'], 13.0),
         ('82.66', True, PAL['olive']['title'], 13.0),
         ('   (+14.79 pp)', False, PAL['olive']['title'], 13.0)],
        W / 2, 1.90)

    # ---------------- eval command ----------------
    t_cmd = ax.text(W / 2, 0.94, 'Official eval:  tools/test_refcoco.py --rerank '
                    'verifier_set_v4.pt --rerank-alpha 0 --rerank-stage2 a_ep4.pt '
                    '[--rerank-boxreg boxreg.pt]',
                    ha='center', va='center', fontsize=9.5, fontfamily=MONO,
                    color=SEC, zorder=4)

    # ---------------- numeric audit ----------------
    fig.canvas.draw()
    ok = True


    def flag(name, cond):
        global ok
        if not cond:
            ok = False
            print('  !! %s FAILED' % name)


    x0t, _, x1t, _ = measure(t_title)
    flag('title_in', x0t > 0.30 and x1t < W - 0.30)
    print('%-12s x [%6.2f, %6.2f]' % ('title', x0t, x1t))

    xs0, _, xs1, _ = measure(t_sub)
    flag('subtitle_vs_legend', xs1 < 12.45)
    print('%-12s x [%6.2f, %6.2f]  (legend starts 12.55)' % ('subtitle', xs0, xs1))

    xl0, _, xl1, _ = measure(t_leg)
    flag('legend_in', xl1 < W - 0.30)

    for nm, t, kind, xc0 in audit_objs:
        a0, _, a1, _ = measure(t)
        lo, hi = xc0 + 0.18, xc0 + CW - 0.18
        flag(nm, a0 >= lo and a1 <= hi)
        print('%-12s x [%6.2f, %6.2f]  lim [%6.2f, %6.2f]%s'
              % (nm, a0, a1, lo, hi, '' if (a0 >= lo and a1 <= hi) else '  !!'))

    for nm, bx, bl, br in [('chip67.87', cb1, G1L, G1R), ('chip82.36', cb3, G3L, G3R)]:
        flag(nm, bx[0] >= bl + 0.05 and bx[1] <= br - 0.05)
        print('%-12s x [%6.2f, %6.2f]  gap [%6.2f, %6.2f]' % (nm, bx[0], bx[1], bl, br))
    flag('chip82.66', cb4[0] >= 11.70 + 0.10 and cb4[1] <= 14.49 - 0.10
         and cb4[2] < CT < cb4[3])
    print('%-12s x [%6.2f, %6.2f] y [%6.2f, %6.2f] straddles top %4.2f'
          % ('chip82.66', cb4[0], cb4[1], cb4[2], cb4[3], CT))

    for nm, t, lo, hi in [('cap-detector', t_cap1, G1L + 0.05, G1R - 0.05),
                          ('cap-verifier', t_cap3, G3L + 0.05, G3R - 0.05)]:
        a0, _, a1, _ = measure(t)
        flag(nm, a0 >= lo and a1 <= hi)
        print('%-12s x [%6.2f, %6.2f]' % (nm, a0, a1))

    flag('band_line', band_w < 13.30)
    print('%-12s width %.2f (band inner 13.58)' % ('band', band_w))

    xc0, _, xc1, _ = measure(t_cmd)
    flag('cmd', xc0 > 0.40 and xc1 < W - 0.40)
    print('%-12s x [%6.2f, %6.2f]' % ('cmd', xc0, xc1))

    print('audit_ok=%s' % ok)
    fig.savefig(PNG, dpi=200, facecolor='white')
    print('saved', PNG, 'audit_ok=%s' % ok)

    plt.close(fig)
    return os.path.join(out_dir, 'rerank_pipeline.png')



FN = {
    "fig1": "fig1_enhanced_arch",
    "fig2": "fig2_enhanced_net",
    "fig3": "fig3_text_arch",
    "fig4": "fig4_text_net",
    "fig5": "fig5_rerank",
}


def main():
    parser = argparse.ArgumentParser(
        description="Generate README architecture figures (English).")
    parser.add_argument("--out-dir", default="images")
    parser.add_argument("--only", default=None,
                        help="comma list from: %s" % ",".join(FIG_KEYS))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fns = {k: v for k, v in globals().items()
           if k.startswith("fig") and callable(v)}
    keys = args.only.split(",") if args.only else FIG_KEYS
    for k in keys:
        path = fns[FN[k]](args.out_dir)
        print("saved:", path)


if __name__ == "__main__":
    main()
