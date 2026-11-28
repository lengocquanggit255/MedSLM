# SubgraphRAG trên toàn KG: baseline

Retriever của [Graph-COM/SubgraphRAG](https://github.com/Graph-COM/SubgraphRAG), pin commit `48eb05e…`. Dùng class `Retriever` gốc (DDE, topic PE, MLP) và encoder `gte-large-en-v1.5`, chạy trên toàn KG.

| File | Việc |
|---|---|
| `notebooks/subgraphrag-fullkg-train-pharmkg.ipynb` | Train trên PharmKG |
| `notebooks/subgraphrag-fullkg-train-adint.ipynb` | Train trên ADInt |
| `adapters/sgr_fullkg_worker.py` | Worker train, nhúng vào notebook |
| `adapters/make_sgr_train_notebook.py` | Sinh lại 2 notebook: `python adapters/make_sgr_train_notebook.py` |

## Ghi chú
- **Dữ liệu train:**
  - Mỗi câu dùng toàn bộ KG.
  - Câu không có đường đi topic → đáp án bị bỏ khi train (như `skip_no_path` của repo).
  - Nhãn = các triple nằm trên mọi đường đi có hướng ngắn nhất.
- **Thích nghi cho ~10^6 triple/câu:**
  - Lớp đầu MLP tính theo từng phần. Cách này tương đương về đại số, và parity với `Retriever.forward` gốc được kiểm tra khi khởi động.
  - Train trên triple dương + triple âm lấy mẫu; validation chấm toàn bộ triple.
- **Dev:**
  - Có file dev thì bắt buộc dùng.
  - Không có thì tách 10% train, phân tầng theo loại node đáp án × số đáp án.
- **Early stopping:** đánh giá `triple_recall@100` trên dev mỗi 2 epoch.
- **Chạy dài:** resume chính xác từ `last.pt`; retry 2 GPU → 1 GPU; giới hạn 11 giờ.
