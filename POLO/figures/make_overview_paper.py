"""Hình 1 (paper): tổng quan phương pháp hiện tại, cùng phong cách Notebook/baseline/figures/pipeline_paper_*.
python make_overview_paper.py -> overview_paper_{en,vi}.{pdf,svg,png}
Ví dụ câu hỏi = câu test #5503 (PrimeKG). Không có số liệu cụ thể của bộ dữ liệu ngoài kích thước pool."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

HERE = Path(__file__).parent
plt.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'stixsans', 'svg.fonttype': 'none',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
INK, INK2, MUTED, HAIR = '#0b0b0b', '#52514e', '#898781', '#c3c2b7'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
FILL = {'in': '#f3f2ef', 'enc': '#eaf2fc', 'pol': '#fdeee6', 'rank': '#e5f6ef', 'train': '#ffffff'}
EDGE = {'in': '#898781', 'enc': BLUE, 'pol': ORANGE, 'rank': AQUA, 'train': INK2}

PI, F_PHI, G = r'$\pi_\theta$', r'$f_\phi$', r'$\mathcal{G}$'
REL_EQ = r'$r_t \sim \pi_\theta(r \mid \mathbf{s}_t, \mathbf{q})$'
ENT_EQ = r'$e_t \sim \pi_\theta(e \mid \mathbf{s}_t, r_t)$,  $e\in\mathcal{N}_{r_t}(e_{t-1})$'
ANS = r'$\hat a_1, \hat a_2, \hat a_3, \ldots$'

TEXT = {
    'en': dict(
        question='Question $q$', q_example=['“What drugs treat B-cell', ' neoplasms and target', ' the JAK3 gene?”'],
        topic='Topic entity $e_0$', topic_sub=['given with the question'], kg=f'Knowledge graph {G}',
        enc='Frozen text\nencoder', enc_sub='BERT-Medium, 512-d',
        enc_q='question', enc_qv=r'$\rightarrow\ \mathbf{q}$',
        enc_ent=['entity name, type,', 'description'], enc_x=r'$\rightarrow\ \mathbf{x}_v$  (all $v\in\mathcal{G}$)',
        enc_rel='relation name', enc_rv=r'$\rightarrow\ \mathbf{r}$',
        enc_note=['pre-computed once,', 'not fine-tuned'],
        policy=f'Hierarchical path policy {PI}',
        state=[r'State $\mathbf{s}_t$ = LN-LSTM(path so far)', '+ BM25 overlap with $q$'],
        rel=['Relation step', f'{REL_EQ}  or STOP'], ent=['Entity step', ENT_EQ],
        shared='one shared action MLP scores both steps (Fig. 2)',
        beam='beam search: keep actions until $\\Sigma\\pi \\geq 0.95$', loop='$t\\!+\\!1$\n$\\leq 3$\nhops',
        cand='Candidate\npool $\\mathcal{C}(q)$', cand_note='≈ 700 endpoints =\ncandidate answers',
        rerank=f'MLP reranker {F_PHI}', rerank_lines=['path statistics', 'entity prior', 'question constraints', '$\\mathbf{q}\\cdot\\mathbf{e}$ similarity', '(Fig. 3)'],
        out='Ranked answers', out_lines=[ANS, 'top-1 = prediction'], start='start node',
        training='Training (train split only)',
        s1='Stage 1 · Behaviour cloning', s1_lines=['imitate BFS shortest paths', 'from $e_0$ to the gold answers'],
        s2='Stage 2 · Actor–critic (A2C)', s2_lines=[f'sample rollouts from {PI}; reward =', r'newly reached answers; critic $V(\mathbf{s}_t)$'],
        s3='Stage 3 · Reranker learning', s3_lines=[f'candidate pools of the frozen {PI};', 'listwise loss over gold endpoints'],
        to_policy=f'init. → fine-tune {PI}', to_rerank=f'trains {F_PHI}'),
    'vi': dict(
        question='Câu hỏi $q$', q_example=['“Thuốc nào trị u tế bào B', ' và nhắm vào', ' gen JAK3?”'],
        topic='Thực thể chủ đề $e_0$', topic_sub=['cho sẵn kèm câu hỏi'], kg=f'Đồ thị tri thức {G}',
        enc='Bộ mã hoá\nđóng băng', enc_sub='BERT-Medium, 512-d',
        enc_q='câu hỏi', enc_qv=r'$\rightarrow\ \mathbf{q}$',
        enc_ent=['tên, loại, mô tả', 'của thực thể'], enc_x=r'$\rightarrow\ \mathbf{x}_v$  (mọi $v\in\mathcal{G}$)',
        enc_rel='tên quan hệ', enc_rv=r'$\rightarrow\ \mathbf{r}$',
        enc_note=['tính trước một lần,', 'không tinh chỉnh'],
        policy=f'Policy tìm đường phân cấp {PI}',
        state=[r'Trạng thái $\mathbf{s}_t$ = LN-LSTM(đường đi)', '+ độ trùng BM25 với $q$'],
        rel=['Bước chọn quan hệ', f'{REL_EQ}  hoặc STOP'], ent=['Bước chọn thực thể', ENT_EQ],
        shared='một MLP dùng chung chấm cả hai bước (Hình 2)',
        beam='beam search: giữ action tới khi $\\Sigma\\pi \\geq 0.95$', loop='$t\\!+\\!1$\n$\\leq 3$\nhop',
        cand='Pool ứng viên\n$\\mathcal{C}(q)$', cand_note='≈ 700 điểm cuối =\nđáp án ứng viên',
        rerank=f'MLP xếp hạng {F_PHI}', rerank_lines=['thống kê đường đi', 'tiền nghiệm thực thể', 'ràng buộc câu hỏi', 'khớp $\\mathbf{q}\\cdot\\mathbf{e}$', '(Hình 3)'],
        out='Đáp án xếp hạng', out_lines=[ANS, 'top-1 = dự đoán'], start='nút xuất phát',
        training='Huấn luyện (chỉ tập train)',
        s1='Giai đoạn 1 · Học bắt chước', s1_lines=['bắt chước đường ngắn nhất (BFS)', 'từ $e_0$ tới đáp án đúng'],
        s2='Giai đoạn 2 · Actor–critic (A2C)', s2_lines=[f'lấy mẫu rollout từ {PI}; thưởng = đáp án', r'mới tìm được; critic $V(\mathbf{s}_t)$'],
        s3='Giai đoạn 3 · Học bộ xếp hạng', s3_lines=[f'pool ứng viên của {PI} đã đóng băng;', 'loss listwise trên các điểm cuối đúng'],
        to_policy=f'khởi tạo → tinh chỉnh {PI}', to_rerank=f'huấn luyện {F_PHI}'),
}

W, H = 144, 62
TOP = 24


def draw(lang):
    T = TEXT[lang]
    LS = 1.15 if lang == 'en' else 1.32
    fig = plt.figure(figsize=(7.2, 7.2 * H / W))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

    def box(x, y, w, h, role, title=None, lines=(), fs=6.6, tfs=7.6, dashed=False, lw=0.9, lh=2.75):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', linewidth=lw,
                                    edgecolor=EDGE[role], facecolor=FILL[role], linestyle=(0, (3, 2)) if dashed else '-'))
        top = y + h - 1.3
        if title:
            ax.text(x + 1.3, top, title, ha='left', va='top', fontsize=tfs, fontweight='bold', color=INK, linespacing=LS)
            top -= 3.4 * LS / 1.15 * (title.count('\n') + 1) + 0.4
        for i, line in enumerate(lines):
            ax.text(x + 1.3, top - i * lh, line, ha='left', va='top', fontsize=fs, color=INK2)

    def arrow(p, q, color=INK2, lw=0.9, rad=0.0, dashed=False):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, linewidth=lw, color=color,
                                     connectionstyle=f'arc3,rad={rad}', linestyle=(0, (3, 2)) if dashed else '-',
                                     shrinkA=0.5, shrinkB=0.5))

    def node(x, y, r=0.95, face='#ffffff', edge=INK2, lw=0.7):
        ax.add_patch(Circle((x, y), r, facecolor=face, edgecolor=edge, linewidth=lw, zorder=3))

    def edge(p, q, color=HAIR, lw=0.7, z=2):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, linewidth=lw, zorder=z, solid_capstyle='round')

    # 1. đầu vào
    box(1, 48.0, 21, 12.0, 'in', T['question'], T['q_example'], fs=6.0, lh=2.3)
    box(1, 38.5, 21, 8.6, 'in', T['topic'], T['topic_sub'], tfs=7.4 if lang == 'en' else 7.0, fs=6.3)
    box(1, TOP, 21, 12.6, 'in', T['kg'], tfs=7.1)
    kg = [(4.5, 28), (9, 30.6), (8.8, 25.8), (13.5, 28.6), (18, 30.4), (17.6, 26.2), (13, 25.4)]
    for a, b in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (2, 6), (6, 5), (1, 4)]:
        edge(kg[a], kg[b], color=MUTED, lw=0.6)
    for p in kg:
        node(*p, r=0.85)

    # 2. bộ mã hoá văn bản đóng băng
    box(26, TOP, 21, 36, 'enc', T['enc'], [], tfs=7.4 if lang == 'en' else 7.0)
    ax.text(27.3, 52.7, T['enc_sub'], fontsize=6.1, color=MUTED, va='top', style='italic')
    bold = dict(fontsize=6.5, color=INK2, va='top', fontweight='bold')
    plain = dict(fontsize=6.5, color=INK2, va='top')
    ax.text(27.3, 49.6, T['enc_q'], **bold)
    ax.text(27.3, 47.0, T['enc_qv'], **plain)
    ax.text(27.3, 43.2, T['enc_ent'][0], **bold)
    ax.text(27.3, 40.6, T['enc_ent'][1], **bold)
    ax.text(27.3, 38.0, T['enc_x'], **plain)
    ax.text(27.3, 34.2, T['enc_rel'], **bold)
    ax.text(27.3, 31.6, T['enc_rv'], **plain)
    ax.text(27.3, 28.4, T['enc_note'][0], fontsize=6.1, color=MUTED, va='top', style='italic')
    ax.text(27.3, 26.0, T['enc_note'][1], fontsize=6.1, color=MUTED, va='top', style='italic')

    # 3. policy tìm đường phân cấp
    px, pw = 51, 42
    ax.add_patch(FancyBboxPatch((px, TOP), pw, 36, boxstyle='round,pad=0,rounding_size=1.2', linewidth=1.0,
                                edgecolor=ORANGE, facecolor='#fff8f4'))
    ax.text(px + 1.3, TOP + 34.7, T['policy'], fontsize=7.6, fontweight='bold', color=INK, va='top')
    sx, sw = px + 2, 30
    box(sx, 48.0, sw, 7.0, 'pol', None, T['state'], fs=6.2)
    box(sx, 39.4, sw, 7.0, 'pol', None, T['rel'], fs=6.4)
    box(sx, 30.8, sw, 7.0, 'pol', None, T['ent'], fs=6.4)
    ax.text(sx + 0.2, 29.6, T['shared'], fontsize=6.0, color=INK2, va='top')
    ax.text(sx + 0.2, 26.9, T['beam'], fontsize=5.9, color=MUTED, va='top', style='italic')
    arrow((sx + sw / 2, 48.0), (sx + sw / 2, 46.5))
    arrow((sx + sw / 2, 39.4), (sx + sw / 2, 37.9))
    arrow((sx + sw, 34.3), (sx + sw, 51.5), color=ORANGE, rad=0.38, lw=1.0)
    ax.text(sx + sw + 4.6, 42.9, T['loop'], fontsize=6.2, color=INK2, ha='left', va='center', linespacing=1.1)

    # 4. pool ứng viên (hình cây)
    cx0 = 97
    box(cx0, TOP, 21, 36, 'pol', T['cand'], [], tfs=7.4 if lang == 'en' else 7.0)
    e0 = (cx0 + 3, 40.5)
    h1 = [(cx0 + 8, 48), (cx0 + 8, 40.5), (cx0 + 8, 33)]
    h2 = [(cx0 + 14, 50.5), (cx0 + 14, 45.5), (cx0 + 14, 40), (cx0 + 14, 34.5), (cx0 + 14, 30)]
    ends = [(cx0 + 18.4, 48), (cx0 + 18.4, 37), (cx0 + 18.4, 31.5)]
    for a in h1:
        edge(e0, a)
    for a, b in [(0, 0), (0, 1), (1, 2), (2, 3), (2, 4), (1, 1)]:
        edge(h1[a], h2[b])
    for path in [(e0, h1[0], h2[1], ends[0]), (e0, h1[1], h2[2], ends[1]), (e0, h1[2], h2[4], ends[2]), (e0, h1[2], h2[3], ends[1])]:
        for p, q in zip(path, path[1:]):
            edge(p, q, color=ORANGE, lw=1.1, z=2.5)
    node(*e0, r=1.15, face=INK, edge=INK)
    for p in h1 + h2:
        node(*p, r=0.8)
    for p in ends:
        node(*p, r=1.05, face='#fbd9c8', edge=ORANGE, lw=0.9)
    ax.text(e0[0], e0[1] - 2.4, '$e_0$', fontsize=6.4, color=INK, ha='center', va='top')
    ax.text(cx0 + 10.5, 24.9, T['cand_note'], fontsize=6.0, color=MUTED, ha='center', va='bottom', style='italic', linespacing=LS)

    # 5. reranker + đầu ra
    box(122, 38.4, 21, 21.6, 'rank', T['rerank'], T['rerank_lines'][:4], fs=6.2, tfs=7.2 if lang == 'en' else 6.9, lh=2.6)
    ax.text(123.3, 39.6, T['rerank_lines'][4], fontsize=5.9, color=MUTED, va='bottom', style='italic')
    box(122, TOP, 21, 12.0, 'rank', T['out'], T['out_lines'], fs=6.4, tfs=7.4 if lang == 'en' else 7.0)
    arrow((132.5, 38.4), (132.5, 36.2))

    # các mũi tên chính
    arrow((22, 54.5), (26, 54.5)); arrow((22, 30.3), (26, 30.3))
    arrow((47, 49.5), (px, 49.5)); arrow((47, 40.5), (px, 40.5)); arrow((47, 33.4), (px, 33.4))
    ax.plot([22, 24, 24, 49], [42.8, 42.8, 22.5, 22.5], color=INK2, linewidth=0.9)
    ax.plot([49, 49], [22.5, 26], color=INK2, linewidth=0.9)
    arrow((49, 26), (px + 0.2, 28.5), rad=-0.3)
    ax.text(36.5, 22.0, T['start'], fontsize=6.0, color=MUTED, ha='center', va='top', style='italic')
    arrow((px + pw, 42), (cx0, 42))
    arrow((cx0 + 21, 50), (122, 50))

    # các giai đoạn huấn luyện
    ax.text(1, 18.4, T['training'], fontsize=7.6, fontweight='bold', color=INK, va='top')
    stf = 7.6 if lang == 'en' else 7.1
    box(1, 3, 38, 11, 'train', T['s1'], T['s1_lines'], fs=6.4, tfs=stf)
    box(45, 3, 48, 11, 'train', T['s2'], T['s2_lines'], fs=6.4, tfs=stf)
    box(99, 3, 44, 11, 'train', T['s3'], T['s3_lines'], fs=6.4, tfs=stf)
    arrow((39, 8.5), (45, 8.5))
    arrow((72, 14), (72, TOP), color=ORANGE, dashed=True)
    ax.text(73, 19.6, T['to_policy'], fontsize=6.0, color=INK2, va='center')
    arrow((132.5, 14), (132.5, TOP - 0.1), color=AQUA, dashed=True)
    ax.text(131.5, 19.6, T['to_rerank'], fontsize=6.0, color=INK2, va='center', ha='right')
    arrow((93, 8.5), (99, 8.5))

    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(HERE / f'overview_paper_{lang}.{ext}', dpi=400 if ext == 'png' else None, facecolor='#ffffff')
    plt.close(fig)
    print('saved', HERE / f'overview_paper_{lang}.pdf')


for lang in TEXT:
    draw(lang)
