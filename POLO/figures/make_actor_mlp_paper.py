"""Hình 2 (paper): MLP actor của policy (một MLP dùng chung chấm quan hệ rồi thực thể), cùng phong cách
Notebook/baseline/figures/relation_mlp_*. python make_actor_mlp_paper.py -> actor_mlp_{en,vi}.{pdf,svg,png}
Kích thước theo log của policy hiện tại: LN-LSTM 1024 -> 512; action MLP 2048 -> 1024 -> 512 -> 1 (ReLU);
Overlap MLP 3 -> 256 (GELU) -> 512. Ví dụ quan hệ = các quan hệ thật của topic câu #5503 (B-cell neoplasm);
xác suất ở panel 4 chỉ để minh hoạ."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = Path(__file__).parent
plt.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'stixsans', 'svg.fonttype': 'none',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
INK, INK2, MUTED, HAIR = '#0b0b0b', '#52514e', '#898781', '#c3c2b7'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
BLUE_F, ORANGE_F, AQUA_F, GRAY_F = '#eaf2fc', '#fdeee6', '#e5f6ef', '#f3f2ef'

PROBS = [('indication', 0.74), ('associated with', 0.17), ('parent-child', 0.05), ('off-label use', 0.02), ('STOP', 0.02)]
TAU = 0.95

TEXT = {
    'en': dict(
        p1='1  Path state', p2='2  Scorer input (one row per candidate)', p3='3  Shared action MLP', p4='4  Softmax & selection',
        cur='current\nentity', prev='previous\nrelation',
        lstm=r'LN-LSTMCell 1024 → 512  →  $\mathbf{h}_t$',
        align=r'$\hat{\mathbf{h}}_t=\sqrt{D}\,\mathbf{h}_t/\Vert\mathbf{h}_t\Vert$   ($D$ = 512)',
        align_note='all four row inputs share the norm $\\sqrt{D}$',
        ov='Overlap MLP  $\\phi_c \\rightarrow \\mathbf{o}_c$', ov_eq='3 → 256 (GELU) → 512,  × $\\sqrt{D}$',
        ov_rel='relation: Σ idf of matched words, coverage',
        ov_ent='entity: BM25(name), BM25(full text), coverage',
        ques='question $\\mathbf{q}$ (512, frozen) is shared by every row',
        cand=r'candidates $c\in\mathcal{R}(e_t)\cup\{$STOP$\}$  (relation step)',
        seg=[r'$\hat{\mathbf{h}}_t$', r'$\mathbf{q}$', r'$\mathbf{c}$', r'$\mathbf{o}_c$'],
        concat=r'each row $[\hat{\mathbf{h}}_t;\,\mathbf{q};\,\mathbf{c};\,\mathbf{o}_c]\in\mathbb{R}^{2048}$  →  logit $z_c$',
        cdef=r'$\mathbf{c}$ = frozen relation-name vector (entity step: $\mathbf{x}_v$)',
        odef=r'$\mathbf{o}_c$ = Overlap MLP($\phi_c$) of panel 1',
        layers=['Linear 2048 → 1024', 'ReLU', 'Linear 1024 → 512', 'ReLU', 'Linear 512 → 1'],
        mlp_note='same weights for relations\nand entities (no step flag)',
        logit='logit $z_c$',
        softmax=r'$\pi_\theta(c\mid\mathbf{s}_t)=\mathrm{softmax}(z_c)$ over valid $c$',
        kept='kept', dropped='dropped', illus='(probabilities illustrative)',
        keep=f'keep the most probable relations until\n$\\Sigma\\pi\\geq{TAU}$ (3–8 kept); STOP is always kept',
        next='→ entity step: rerun the LSTM cell with the\n    chosen $r^*_t$, score the neighbours via $r^*_t$\n    with the same MLP; keep until $\\Sigma\\pi\\geq0.95$\n    (50–100 per relation)',
        train=r'training:  BC  $-\log\pi_\theta(a^{*}_t\mid\mathbf{s}_t)$   ·   A2C  $-A_t\log\pi_\theta(a_t\mid\mathbf{s}_t)-\beta\,\mathcal{H}(\pi_\theta)$'),
    'vi': dict(
        p1='1  Trạng thái đường đi', p2='2  Đầu vào bộ chấm (mỗi ứng viên một hàng)', p3='3  MLP dùng chung', p4='4  Softmax & chọn',
        cur='thực thể\nhiện tại', prev='quan hệ\ntrước đó',
        lstm=r'LN-LSTMCell 1024 → 512  →  $\mathbf{h}_t$',
        align=r'$\hat{\mathbf{h}}_t=\sqrt{D}\,\mathbf{h}_t/\Vert\mathbf{h}_t\Vert$   ($D$ = 512)',
        align_note='bốn đầu vào của mỗi hàng cùng chuẩn $\\sqrt{D}$',
        ov='Overlap MLP  $\\phi_c \\rightarrow \\mathbf{o}_c$', ov_eq='3 → 256 (GELU) → 512,  × $\\sqrt{D}$',
        ov_rel='quan hệ: Σ idf từ trùng, độ phủ IDF',
        ov_ent='thực thể: BM25(tên), BM25(toàn văn), độ phủ',
        ques='câu hỏi $\\mathbf{q}$ (512, đóng băng) dùng chung cho mọi hàng',
        cand=r'ứng viên $c\in\mathcal{R}(e_t)\cup\{$STOP$\}$  (bước chọn quan hệ)',
        seg=[r'$\hat{\mathbf{h}}_t$', r'$\mathbf{q}$', r'$\mathbf{c}$', r'$\mathbf{o}_c$'],
        concat=r'mỗi hàng $[\hat{\mathbf{h}}_t;\,\mathbf{q};\,\mathbf{c};\,\mathbf{o}_c]\in\mathbb{R}^{2048}$  →  logit $z_c$',
        cdef=r'$\mathbf{c}$ = vector tên quan hệ (bước thực thể: $\mathbf{x}_v$)',
        odef=r'$\mathbf{o}_c$ = Overlap MLP($\phi_c$) ở panel 1',
        layers=['Linear 2048 → 1024', 'ReLU', 'Linear 1024 → 512', 'ReLU', 'Linear 512 → 1'],
        mlp_note='cùng trọng số cho quan hệ\nvà thực thể (không cần cờ)',
        logit='logit $z_c$',
        softmax=r'$\pi_\theta(c\mid\mathbf{s}_t)=\mathrm{softmax}(z_c)$ trên $c$ hợp lệ',
        kept='giữ', dropped='bỏ', illus='(xác suất minh hoạ)',
        keep=f'giữ các quan hệ xác suất cao nhất tới khi\n$\\Sigma\\pi\\geq{TAU}$ (giữ 3–8); STOP luôn được giữ',
        next='→ bước thực thể: chạy lại LSTM với $r^*_t$,\n    chấm hàng xóm qua $r^*_t$ bằng cùng MLP;\n    giữ tới khi $\\Sigma\\pi\\geq0.95$\n    (50–100 mỗi quan hệ)',
        train=r'huấn luyện:  BC  $-\log\pi_\theta(a^{*}_t\mid\mathbf{s}_t)$   ·   A2C  $-A_t\log\pi_\theta(a_t\mid\mathbf{s}_t)-\beta\,\mathcal{H}(\pi_\theta)$'),
}
W, H = 144, 62


def draw(lang):
    T = TEXT[lang]
    LS = 1.1 if lang == 'en' else 1.26
    fig = plt.figure(figsize=(7.2, 7.2 * H / W))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

    def rbox(x, y, w, h, edge, face, lw=0.8, r=1.0, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', linewidth=lw,
                                    edgecolor=edge, facecolor=face, linestyle=(0, (3, 2)) if dashed else '-'))

    def rect(x, y, w, h, edge, face, lw=0.6):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw))

    def arrow(p, q, color=INK2, lw=0.8, rad=0.0, dashed=False):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=6.5, linewidth=lw, color=color,
                                     connectionstyle=f'arc3,rad={rad}', shrinkA=0.4, shrinkB=0.4,
                                     linestyle=(0, (3, 2)) if dashed else '-'))

    def text(x, y, s, size=6.3, color=INK2, **kw):
        kw.setdefault('va', 'center'); kw.setdefault('ha', 'left')
        ax.text(x, y, s, fontsize=size, color=color, linespacing=LS, **kw)

    def title(x, s):
        text(x, 61, s, size=7.2, color=INK, fontweight='bold', va='top')

    # ── 1. trạng thái đường đi ──
    bx = 48.0
    title(1, T['p1'])
    for i, (label, sym) in enumerate([(T['cur'], r'$\mathbf{e}_t$  512'), (T['prev'], r'$\mathbf{r}_{t-1}$  512')]):
        x = 3 + i * 15.6
        rbox(x, 48, 13.6, 9.4, MUTED, GRAY_F)
        text(x + 6.8, 54.4, label, size=5.8, ha='center')
        text(x + 6.8, 50.0, sym, size=5.9, ha='center', color=INK)
        arrow((x + 6.8, 48), (17.7, 45.3))
    rbox(3, 39.6, 29.4, 5.6, BLUE, BLUE_F)
    text(17.7, 42.4, T['lstm'], size=6.1, ha='center', color=INK)
    arrow((17.7, 39.6), (17.7, 36.6))
    rbox(3, 31.0, 29.4, 5.6, ORANGE, ORANGE_F)
    text(17.7, 33.8, T['align'], size=6.0, ha='center', color=INK)
    text(17.7, 29.4, T['align_note'], size=4.9, ha='center', color=MUTED, style='italic')
    rbox(1, 9.6, 33.4, 16.6, AQUA, AQUA_F)
    text(2.4, 23.8, T['ov'], size=6.0, color=INK)
    text(2.4, 20.6, T['ov_eq'], size=5.8, color=INK)
    text(2.4, 16.4, T['ov_rel'], size=4.8)
    text(2.4, 13.3, T['ov_ent'], size=4.8)
    arrow((32.4, 35.2), (bx - 0.4, 50.1), rad=-0.18)

    # ── 2. đầu vào bộ chấm ──
    title(41, T['p2'])
    bx, sw = 48.0, 9.2
    cols = ((ORANGE, ORANGE_F), (MUTED, GRAY_F), (BLUE, BLUE_F), (AQUA, AQUA_F))
    text(41.6, 55.6, T['ques'], size=5.6, color=INK)
    for k, ((edge_c, face_c), lab) in enumerate(zip(cols, T['seg'])):     # hàng tiêu đề cột (màu nối với panel 1)
        rect(bx + k * sw, 48.4, sw, 3.4, edge_c, face_c, lw=0.9)
        text(bx + k * sw + sw / 2, 50.1, lab + '  512', size=5.7, ha='center', color=INK)
    text(41.6, 44.4, T['cand'], size=5.7, color=INK)
    rows_y = [38.6, 34.4, 30.2, 26.0, 21.8]
    for (label, _), y in zip(PROBS, rows_y):
        stop = label == 'STOP'
        text(bx - 0.8, y + 1.4, label, size=5.0, color=INK, ha='right')
        for k, (edge_c, face_c) in enumerate(cols):
            if stop and k == 2:
                edge_c, face_c = MUTED, GRAY_F
            rect(bx + k * sw, y, sw, 2.8, edge_c, face_c)
            lab = T['seg'][k] if not (stop and k == 2) else r'$\mathbf{c}_{\mathrm{STOP}}$'
            text(bx + k * sw + sw / 2, y + 1.4, lab, size=5.6, ha='center')
        ax.plot([bx + 4 * sw + 0.6, 87.0], [y + 1.4, y + 1.4], color=HAIR, linewidth=0.6)
    text(41.6, 17.0, T['concat'], size=5.7, color=INK)
    text(41.6, 13.2, T['cdef'], size=5.2)
    text(41.6, 9.6, T['odef'], size=5.2)
    text(41.6, 3.6, T['train'], size=5.6)

    # ── 3. MLP dùng chung ──
    title(88, T['p3'])
    mx, mw = 88.4, 19.2
    layers = list(zip(T['layers'], [47.4, 43.2, 38.0, 33.8, 28.6]))
    for name, y in layers:
        lin = name.startswith('Linear')
        h = 3.6 if lin else 2.6
        rbox(mx, y, mw, h, ORANGE if lin else HAIR, ORANGE_F if lin else '#ffffff', r=0.6)
        text(mx + mw / 2, y + h / 2, name, size=6.0 if lin else 5.7, ha='center', color=INK if lin else INK2)
    for (n1, y1), (n2, y2) in zip(layers, layers[1:]):
        arrow((mx + mw / 2, y1), (mx + mw / 2, y2 + (3.6 if n2.startswith('Linear') else 2.6)))
    arrow((mx + mw / 2, 28.6), (mx + mw / 2, 24.4))
    text(mx + mw / 2, 22.6, T['logit'], size=6.2, ha='center', color=INK)
    text(mx + mw / 2, 14.2, T['mlp_note'], size=4.8, ha='center', color=MUTED, style='italic')
    rbox(87, 9.6, mw + 2.8, 43.0, ORANGE, 'none', lw=0.6, dashed=True)

    # ── 4. softmax & chọn ──
    title(112, T['p4'])
    text(112, 55.2, T['softmax'], size=5.9, color=INK)
    arrow((109.8, 35), (113.6, 35))
    bar_x, bar_w, scale = 127, 14.5, 1.0
    cum, keep = 0., []
    for _, p in PROBS[:-1]:
        keep.append(cum < TAU or len(keep) < 3); cum += p
    keep.append(True)
    for (label, p), y, k in zip(PROBS, [46.8, 42.4, 38.0, 33.6, 29.2], keep):
        text(bar_x - 0.8, y + 1.4, label, size=5.5 if label != 'STOP' else 5.3, ha='right', color=INK)
        rect(bar_x, y, bar_w, 2.8, HAIR, '#ffffff', lw=0.5)
        rect(bar_x, y, max(bar_w * p / scale, 0.25), 2.8, 'none', ORANGE if k else HAIR, lw=0)
        text(bar_x + bar_w * p / scale + 0.6, y + 1.4, f'{p:.2f}', size=5.3)
    for i, (lab, col) in enumerate([(T['kept'], ORANGE), (T['dropped'], HAIR)]):
        rect(bar_x - 13 + i * 10, 24.6, 1.8, 1.8, 'none', col, lw=0)
        text(bar_x - 13 + i * 10 + 2.4, 25.5, lab, size=5.5)
    text(bar_x - 13, 22.4, T['illus'], size=4.8, color=MUTED, style='italic')
    text(112, 17.6, T['keep'], size=5.2)
    text(112, 8.0, T['next'], size=5.3, color=INK)

    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(HERE / f'actor_mlp_{lang}.{ext}', dpi=400 if ext == 'png' else None, facecolor='#ffffff')
    plt.close(fig)
    print('saved', HERE / f'actor_mlp_{lang}.pdf')


for lang in TEXT:
    draw(lang)
