# POLO: hierarchical A2C path reasoning + MLP reranker

Pipeline 2 stage cho multi-hop QA trên KG y sinh (RiTeK: PrimeKG, ADInt, PharmKG).

1. **Stage 1, policy:**
   - BERT-Medium frozen (vector 512) → policy phân cấp (relation → entity / STOP, LN-LSTM).
   - Huấn luyện: behavior cloning từ BFS teacher, rồi A2C.
   - Beam search tạo candidate pool.
2. **Stage 2, reranker:**
   - MLP trên [q; x_e; P; C].
   - P = 4 feature log-prob của policy; C = 4 feature ràng buộc từ mention trong câu hỏi.
   - Cấu hình chốt: `final13fq_bn_c4_noR`.

## Notebooks (`notebooks/`)

| Notebook | Việc |
|---|---|
| `polo-a2c-train-512-bm25.ipynb` | Train policy: 10 epoch BFS/BC rồi `A2C_EPOCHS = 20`; chọn checkpoint theo dev pool recall |
| `polo-a2c-rerank-512-bm25.ipynb` | Sinh pool train/dev/test từ checkpoint policy, train MLP reranker (5 seed), `RERANK_MODE = 'train'` |
| `polo-a2c-infer-512-bm25.ipynb` | Giống rerank nhưng `RERANK_MODE = 'infer'`: nạp MLP đã lưu và dự đoán |

Các notebook dùng chung một config (28 code cell đầu giống hệt nhau):
- `DATASET = 'prime' | 'pharmkg' | 'adint'`
- `BEAM = 100`, entity beam 50–100, `CANDIDATE_POOL_SIZE = 1000`
- `MAX_HOPS` = 3 (4 với ADInt)

Notebook chạy trên Kaggle, đọc dữ liệu từ `/kaggle/input` (KG `*.txt`, `node_info*.pkl`, `edge_type_dict*.pkl`, file QA `*_with_topic_entity.json`, cache text 512 chiều). Dữ liệu và checkpoint không nằm trong repo.

## Figures (`figures/`)

`python make_overview_paper.py`, `make_actor_mlp_paper.py`, `make_rerank_mlp_paper.py` sinh figure cho paper (en + vi; png/pdf/svg ghi cạnh script). `results_progression.tex` là bảng hành trình kết quả và ablation.

## Kết quả (Hit@1 test, trung bình 5 seed)

| | PrimeKG | ADInt | PharmKG |
|---|---|---|---|
| Policy-only | — | 56.4 | 72.3 |
| + MLP rerank (C4 noR) | 41.4 | 66.8 | 76.6 |
