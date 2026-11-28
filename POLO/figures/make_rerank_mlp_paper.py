"""Hình 3 (paper): MLP xếp hạng lại pool ứng viên, cùng phong cách Notebook/baseline/figures/relation_mlp_*.
python make_rerank_mlp_paper.py -> rerank_mlp_{en,vi}.{pdf,svg,png}
Mô hình chốt (final13fq_bn_c4_noR, "bản 512" không tiền nghiệm, bỏ 3 cột C yếu): 4 cột đường đi + 4 ràng buộc; q, x_e nguyên 512 chiều ghép ngay từ đầu
[q; x_e; u] (không chiếu, không tích q⊙e), u chuẩn hoá theo từng cột (BatchNorm học được), MLP giảm dần 512 -> 256 -> 128 -> 1.
Điểm số ở panel 4 = dự đoán thật của final13fq_bn_c4_noR (PrimeKG, seed tốt nhất theo dev) cho câu test #5503."""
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
PURPLE, PURPLE_F = '#7a5bb0', '#efe9f8'

FEATS = dict(path=4, constr=4)               # mô hình chốt final13fq_bn_c4_noR: 8 cột = P 4 + C 4 (m2_f1, m2_w1, ment_d1, ment_d2)
N_NUM = sum(FEATS.values())
D_EMB = 512                                  # q, x_e giữ nguyên 512 chiều (không chiếu)
LAYERS = [2 * D_EMB + N_NUM, 512, 256, 128]  # MLP giảm dần
# (hạng, tên, điểm s(e), đúng, trị B-cell neoplasm, nhắm JAK3) -- điểm thật của final13fq_bn (PrimeKG v29 ab_final13fq_bn_s1, seed
# tốt nhất theo dev; test_predictions_final13fq_bn.jsonl) cho câu #5503. Quan hệ kiểm trên KG: Zanubrutinib indication + target JAK3;
# R-348, Tofacitinib chỉ target JAK3; Carmustine chỉ indication (hạng 6). Chỉ Zanubrutinib thoả cả hai ràng buộc.
SCORES = [(1, 'Zanubrutinib', 3.69, True, True, True), (2, 'R-348', -1.92, False, False, True),
          (4, 'Mechlorethamine', -2.66, False, True, False), (6, 'Tofacitinib', -2.78, False, False, True)]
# ^ điểm thật của mô hình chốt final13fq_bn_c4_noR (PrimeKG kernel polo-rerank-bm25-512-c4nor, ab_final13fq_bn_c4_noR_s1, seed tốt
#   nhất theo dev) cho câu #5503; quan hệ kiểm trên KG: Mechlorethamine chỉ indication, R-348 / Tofacitinib chỉ target JAK3.

TEXT = {
    'en': dict(
        p1='1  Evidence per candidate', p2='2  Scorer input (one row per candidate)', p3='3  MLP scorer', p4='4  Listwise ranking',
        cand=r'every endpoint $e\in\mathcal{C}(q)$ of the frozen $\pi_\theta$',
        path=f'P · Path statistics ({FEATS["path"]})', path_l=['log-probs of all paths to $e$:', 'log-sum-exp, max, mean,', 'margin to the best candidate'],
        constr=f'C · Question constraints ({FEATS["constr"]})', constr_l=['entities named in $q$ (other than $e_0$):', 'fraction of them $e$ links to, specificity-', 'weighted; $e$ is 1-hop / 2-hop from them'],
        emb='Embeddings', emb_l=['question $\\mathbf{q}$, entity $\\mathbf{x}_e$ (frozen, 512)'],
        example=['example (test #5503): “What drugs treat', 'B-cell neoplasms and target the JAK3 gene?”'],
        seg=[r'$\mathbf{q}$', r'$\mathbf{x}_e$', 'P', 'C'],
        row=r'each row $[\mathbf{q};\,\mathbf{x}_e;\,\mathrm{P};\,\mathrm{C}]$  →  score $s(e)$',
        layers=[f'Linear {LAYERS[0]} → {LAYERS[1]}', 'ReLU', f'Linear {LAYERS[1]} → {LAYERS[2]}', 'ReLU',
                f'Linear {LAYERS[2]} → {LAYERS[3]}', 'ReLU', f'Linear {LAYERS[3]} → 1'],
        score='score $s(e)$', mlp_note='same MLP for every\ncandidate; 0.72 M params',
        soft=r'$p(e)=\mathrm{softmax}_{e\in\mathcal{C}(q)}\,s(e)$',
        cols=['treats', 'JAK3'], gold='gold answer', rows='(≈ 700 rows)', answer='prediction = argmax $s(e)$',
        noc='only Zanubrutinib satisfies\nboth constraints',
        loss=r'training (train split):  $\mathcal{L}=-\log\,\Sigma_{a\in\mathcal{A}(q)}\,p(a)$,  early stop on dev Hit@1'),
    'vi': dict(
        p1='1  Bằng chứng của mỗi ứng viên', p2='2  Đầu vào bộ chấm (mỗi ứng viên một hàng)', p3='3  MLP chấm điểm', p4='4  Xếp hạng listwise',
        cand=r'mọi điểm cuối $e\in\mathcal{C}(q)$ của $\pi_\theta$ đã đóng băng',
        path=f'P · Thống kê đường đi ({FEATS["path"]})', path_l=['log-prob mọi đường tới $e$:', 'log-sum-exp, max, mean,', 'khoảng cách tới ứng viên tốt nhất'],
        constr=f'C · Ràng buộc câu hỏi ({FEATS["constr"]})', constr_l=['thực thể được nhắc trong $q$ (ngoài $e_0$):', 'tỉ lệ $e$ nối tới chúng, có trọng số độ', 'đặc hiệu; $e$ kề / cách 2 bước chúng'],
        emb='Embedding', emb_l=['câu hỏi $\\mathbf{q}$, thực thể $\\mathbf{x}_e$ (đóng băng, 512)'],
        example=['ví dụ (test #5503): “Thuốc nào trị u tế bào B', 'và nhắm vào gen JAK3?”'],
        seg=[r'$\mathbf{q}$', r'$\mathbf{x}_e$', 'P', 'C'],
        row=r'mỗi hàng $[\mathbf{q};\,\mathbf{x}_e;\,\mathrm{P};\,\mathrm{C}]$  →  điểm $s(e)$',
        layers=[f'Linear {LAYERS[0]} → {LAYERS[1]}', 'ReLU', f'Linear {LAYERS[1]} → {LAYERS[2]}', 'ReLU',
                f'Linear {LAYERS[2]} → {LAYERS[3]}', 'ReLU', f'Linear {LAYERS[3]} → 1'],
        score='điểm $s(e)$', mlp_note='cùng một MLP cho mọi\nứng viên; 0,72 M tham số',
        soft=r'$p(e)=\mathrm{softmax}_{e\in\mathcal{C}(q)}\,s(e)$',
        cols=['trị bệnh', 'JAK3'], gold='đáp án đúng', rows='(≈ 700 hàng)', answer='dự đoán = argmax $s(e)$',
        noc='chỉ Zanubrutinib thoả\ncả hai ràng buộc',
        loss=r'huấn luyện (tập train):  $\mathcal{L}=-\log\,\Sigma_{a\in\mathcal{A}(q)}\,p(a)$,  dừng sớm theo Hit@1 dev'),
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

    def arrow(p, q, color=INK2, lw=0.8, rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=6.5, linewidth=lw, color=color,
                                     connectionstyle=f'arc3,rad={rad}', shrinkA=0.4, shrinkB=0.4))

    def text(x, y, s, size=6.3, color=INK2, **kw):
        kw.setdefault('va', 'center'); kw.setdefault('ha', 'left')
        ax.text(x, y, s, fontsize=size, color=color, linespacing=LS, **kw)

    def title(x, s):
        text(x, 61, s, size=7.2, color=INK, fontweight='bold', va='top')

    # ── 1. bằng chứng của mỗi ứng viên ──
    title(1, T['p1'])
    text(1.4, 56.0, T['cand'], size=5.6, color=INK)
    groups = [(T['path'], T['path_l'], ORANGE, ORANGE_F, 41.6, 11.4),
              (T['constr'], T['constr_l'], AQUA, AQUA_F, 27.4, 11.6), (T['emb'], T['emb_l'], BLUE, BLUE_F, 16.4, 7.4)]
    for name, lines, edge_c, face_c, y, h in groups:
        rbox(1, y, 34, h, edge_c, face_c)
        text(2.3, y + h - 2.0, name, size=6.1, color=INK, fontweight='bold')
        for k, ln in enumerate(lines):
            text(2.3, y + h - 4.6 - k * 2.4, ln, size=5.2)
    text(1.4, 7.0, T['example'][0], size=5.1, color=INK, style='italic')
    text(1.4, 4.4, T['example'][1], size=5.1, color=INK, style='italic')

    # ── 2. đầu vào bộ chấm ──
    title(40, T['p2'])
    bx = 57.0
    widths = [9.4, 9.4, 4.8, 6.4]
    cols = [(BLUE, BLUE_F), (BLUE, BLUE_F), (ORANGE, ORANGE_F), (AQUA, AQUA_F)]
    x = bx
    dims = [str(D_EMB), str(D_EMB), str(FEATS['path']), str(FEATS['constr'])]
    for w_, (edge_c, face_c), lab, dm in zip(widths, cols, T['seg'], dims):
        rect(x, 48.4, w_, 3.4, edge_c, face_c, lw=0.9)
        text(x + w_ / 2, 50.1, lab, size=5.0 if len(lab) > 5 else 5.6, ha='center', color=INK)
        text(x + w_ / 2, 53.4, dm, size=5.0, ha='center', color=MUTED)
        x += w_
    rows_y = [41.0, 36.8, 32.6, 28.4]
    for (rk, nm, sc, ok, a, b), y in zip(SCORES, rows_y):
        text(bx - 0.8, y + 1.4, nm, size=5.4, color=INK, ha='right', fontweight=('bold' if ok else 'normal'))
        x = bx
        for w_, (edge_c, face_c) in zip(widths, cols):
            rect(x, y, w_, 2.8, edge_c, face_c)
            x += w_
        ax.plot([x + 0.6, 91.0], [y + 1.4, y + 1.4], color=HAIR, linewidth=0.6)
    text(bx - 0.8, 24.6, r'$\vdots$', size=5.4, color=MUTED, ha='right')
    text(40.6, 16.0, T['row'], size=5.7, color=INK)
    text(40.6, 3.6, T['loss'], size=5.5)
    for (_, _, edge_c, _, y, h) in groups:
        ax.plot([35.6, 38.2], [y + h / 2, y + h / 2], color=edge_c, linewidth=0.8)
    arrow((36.4, 48.2), (bx - 0.6, 50.1), rad=-0.12)

    # ── 3. MLP chấm điểm ──
    title(93, T['p3'])
    mx, mw = 93.4, 18.6
    # khối xếp từ trên xuống: Linear cao 3.2, ReLU cao 2.1, cách nhau 1.15 (MLP giảm dần 4 lớp = 7 khối)
    hs = [3.2 if n.startswith('Linear') else 2.1 for n in T['layers']]
    ys, top = [], 51.2
    for h in hs:
        ys.append(top - h)
        top -= h + 1.15
    for name, y, h in zip(T['layers'], ys, hs):
        lin = name.startswith('Linear')
        rbox(mx, y, mw, h, ORANGE if lin else HAIR, ORANGE_F if lin else '#ffffff', r=0.6)
        text(mx + mw / 2, y + h / 2, name, size=5.8 if lin else 5.3, ha='center', color=INK if lin else INK2)
    for y1, y2, h2 in zip(ys, ys[1:], hs[1:]):
        arrow((mx + mw / 2, y1), (mx + mw / 2, y2 + h2))
    arrow((mx + mw / 2, ys[-1]), (mx + mw / 2, ys[-1] - 2.6))
    text(mx + mw / 2, ys[-1] - 4.0, T['score'], size=6.1, ha='center', color=INK)
    text(mx + mw / 2, 13.2, T['mlp_note'], size=4.8, ha='center', color=MUTED, style='italic')
    rbox(92.2, 9.6, mw + 2.4, 43.0, ORANGE, 'none', lw=0.6, dashed=True)

    # ── 4. xếp hạng listwise ──
    title(116, T['p4'])
    text(116, 55.2, T['soft'], size=5.9, color=INK)
    arrow((113.6, 20.8), (116.6, 20.8))
    # thanh hai chiều quanh mốc 0 (điểm s(e) là logit, có thể âm; softmax không đổi khi cộng hằng số)
    bar_x, bar_w = 117.4, 14.0          # tên nằm TRÊN thanh -> thanh rộng, cột ✓/✗ ở bên phải
    lo, hi = min(0., min(s[2] for s in SCORES)), max(0., max(s[2] for s in SCORES))   # thang luôn chứa mốc 0
    k_ = bar_w / (hi - lo)
    z0 = bar_x - lo * k_
    cx1, cx2 = 138.8, 141.9
    rows4 = [43.6, 37.8, 32.0, 26.2]
    text(cx1, rows4[0] + 6.4, T['cols'][0], size=4.6, color=MUTED, ha='center')
    text(cx2, rows4[0] + 4.6, T['cols'][1], size=4.6, color=MUTED, ha='center')
    text(z0, rows4[0] + 6.4, r'$s(e)=0$', size=4.6, color=MUTED, ha='center')
    for (rk, nm, sc, ok, a, b), y in zip(SCORES, rows4):
        ax.plot([z0, z0], [y - 0.5, y + 2.7], color=INK2, linewidth=0.6)       # mốc 0 chỉ trong phạm vi thanh
        text(bar_x, y + 3.6, f'{rk}. {nm}', size=5.3, ha='left', color=INK, fontweight=('bold' if ok else 'normal'))
        x0, x1 = sorted((z0, z0 + sc * k_))
        rect(x0, y, x1 - x0, 2.2, 'none', AQUA if ok else HAIR, lw=0)
        if sc >= 0:
            text(x1 + 0.4, y + 1.1, f'{sc:+.2f}', size=5.0, ha='left', color=INK)
        else:
            text(z0 + 0.4, y + 1.1, f'{sc:+.2f}', size=5.0, ha='left', color=INK2)
        for cx_, v in ((cx1, a), (cx2, b)):
            text(cx_, y + 1.1, r'$\checkmark$' if v else r'$\times$', size=6.0, ha='center', color=AQUA if v else '#c8424f')
    text(117.4, 20.8, T['answer'], size=5.7, color=INK)
    rect(117.4, 15.6, 1.8, 1.8, 'none', AQUA, lw=0)
    text(119.8, 16.5, T['gold'], size=5.4)
    text(117.4, 9.6, T['noc'], size=5.3, color='#c8424f', style='italic')

    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(HERE / f'rerank_mlp_{lang}.{ext}', dpi=400 if ext == 'png' else None, facecolor='#ffffff')
    plt.close(fig)
    print('saved', HERE / f'rerank_mlp_{lang}.pdf')


for lang in TEXT:
    draw(lang)
