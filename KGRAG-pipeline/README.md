# KGRAG pipeline: chạy GNN-RAG và SubgraphRAG bằng code repo gốc (ADInt, PharmKG)

Pipeline cũ hơn, chạy script train/infer của chính 2 repo gốc trên dữ liệu đã chuyển đổi.

| File | Việc |
|---|---|
| `kgrag_common.py` | Hàm dùng chung: đọc KG / QA, chuyển định dạng, metric |
| `adapters/prepare_kg.py`, `adapters/prepare_data.py` | Chuyển KG và QA sang định dạng của từng repo |
| `adapters/run.py` | Gọi script của repo gốc: `python adapters/run.py <adint\|pharmkg> <prepare\|sgr_emb\|sgr_train\|sgr_infer\|gnn_train\|gnn_infer>` |
| `adint/*.py`, `pharmkg/*.py` | Lối tắt cho từng dataset và phương pháp |
| `adapters/entity_metrics_sgr.py` | Metric theo entity cho output của SubgraphRAG |
| `adapters/make_notebooks.py`, `adapters/make_kaggle_package.py` | Sinh `notebooks/kgrag-<ds>.ipynb` và gói upload Kaggle |

## Cần 2 repo gốc kèm bản sửa
`adapters/run.py` tìm repo ở `repos/GNN-RAG` và `repos/SubgraphRAG` (không đưa vào git). Để dựng lại:

```bash
mkdir -p repos && cd repos
git clone https://github.com/cmavro/GNN-RAG.git && (cd GNN-RAG && git checkout 28d31bc0db3d54f0930e6125f1c98b5b1ace1ba4 && git apply ../../patches/GNN-RAG.patch)
git clone https://github.com/Graph-COM/SubgraphRAG.git && (cd SubgraphRAG && git checkout 48eb05e56d11293fa780849512310462c45b956b && git apply ../../patches/SubgraphRAG.patch && cp -r ../../patches/SubgraphRAG-new-files/* .)
```

- `patches/GNN-RAG.patch`: sửa loader, evaluate, train và parsing của `gnn/`.
- `patches/SubgraphRAG.patch` và `patches/SubgraphRAG-new-files/`: sửa `retrieve/` và thêm config `adint` / `pharmkg`, `emb_local.py`, `kg_retriever.py`.
