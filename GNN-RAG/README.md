# GNN-RAG (ReaRev) trên toàn KG: baseline

Baseline GNN-RAG / ReaRev, dùng code gốc [cmavro/GNN-RAG](https://github.com/cmavro/GNN-RAG) pin commit `28d31bc…`, encoder SBERT `all-MiniLM-L6-v2`. Mô hình chạy trên toàn KG của ADInt / PharmKG.

| File | Việc |
|---|---|
| `notebooks/gnn-rag-fullkg-train.ipynb` | Train ReaRev full KG, 2 GPU |
| `notebooks/gnnrag-fullkg-infer.ipynb` | Infer từ checkpoint của notebook train (`best_h1.pt` / `best_f1.pt` / `final.pt`) |
| `adapters/gnn_fullkg_infer_worker.py` | Worker infer, nhúng vào notebook infer |
| `adapters/make_gnn_infer_notebook.py` | Sinh lại notebook infer: `python adapters/make_gnn_infer_notebook.py` |

## Notebook infer
- **Nguồn code adapter:** adapter full-KG (`install_fast_adapters`, `f1_and_hits`) được trích nguyên văn từ notebook train lúc sinh, nên infer chạy đúng cùng code với train.
- **Kiểm tra khi chạy:**
  - SHA 7 file lõi của repo gốc.
  - Checkpoint khớp với dữ liệu: số node/triple, số relation, độ dài token relation, encoder.
- **Output:**
  - `test_metrics.json`, `dev_metrics.json`: Hit@1/5, Recall@10/20, MRR trên toàn bộ node trừ topic; F1/EM/Hit@1 theo `f1_and_hits` của repo.
  - `trace_<split>.jsonl`.
- **Chạy:** 2 GPU chia câu hỏi; nếu lỗi thì tự thử lại với 1 GPU.
