# QuDAR Replication – Truy xuất thông tin (CS419)

Tái hiện và mở rộng bài báo **QuDAR: Query-Wise Dual-Perspective Adaptive Retrieval** (ACL 2026, KAIST) cho đồ án môn Truy xuất thông tin (CS419), UIT. Đồ án thuộc bài toán **"Chọn công thức tính giá trị xếp hạng tốt nhất"**: QuDAR trộn 4 danh sách kết quả (BM25 / Contriever × query gốc / query mở rộng) bằng trọng số riêng cho từng câu truy vấn.

- Paper: QuDAR, ACL 2026 (Long Papers)
- Code gốc của tác giả: <https://github.com/kaist-dmlab/QuDAR> (không chép vào repo này; notebook tự `git clone` khi chạy)
- Thực hiện: `Bùi Huy Chương` – `24520230`

## Trạng thái

| Step | Nội dung |
|---|---|
| 0 | Chuẩn bị dữ liệu, môi trường |
| 1 | BM25 (bm25s), encode Contriever, sinh query mở rộng bằng LLaMA 3.1-8B-Instruct |
| 2 | 4 danh sách truy xuất OS / OD / ES / ED (top-1000) |
| 3 | Fusion và baseline: Static Avg/UB, RRF, Equal, Confidence, DAT |
| 4 | QuDAR-llm (gpt-4o-mini) + ablation prompt × thứ tự |
| 5 | Phân tích: Table 8, Figure 2–5 |
| 6 | Mở rộng: học trọng số theo query, khử thiên lệch vị trí, kiểm định thống kê |
| 7 | Đánh giá RAG end-to-end (Table 3) |
| 11 | Bộ ngữ liệu Cranfield: 5 cách chọn term cho BM25, 16 phương pháp xếp hạng, MAP / P / R / F1 và kiểm định |
| 12 | MAP / P / R / F1 cho 16 phương pháp trên 4 bộ BEIR (từ danh sách đã lưu) |
| — | Báo cáo (Typst) |

## Quy trình truy xuất trong đồ án

| Khâu | Sparse (BM25) | Dense (Contriever) |
|---|---|---|
| Tài liệu | 4 corpus BEIR và Cranfield, ghép `title + text` | như bên cạnh |
| Phân tích tài liệu | chữ thường, tách từ regex, bỏ stopword tiếng Anh, stemming Snowball (PyStemmer) | WordPiece, tối đa 512 token, tiền tố `passage: `, mean pooling, chuẩn hóa L2 → vector 768 chiều |
| Lập chỉ mục | inverted index của bm25s (ma trận thưa term × tài liệu, trọng số BM25 tính sẵn, k1 = 1.5, b = 0.75) | FAISS IndexFlatIP (FiQA, SciDocs); shard fp16 (Climate-FEVER, HotpotQA) |
| Phân tích câu truy vấn | cùng bộ tách từ + **mở rộng query bằng LLaMA 3.1-8B-Instruct** | tiền tố `query: ` (gốc), `passage: ` (mở rộng) |
| Truy xuất chỉ mục | posting list → điểm BM25, top-1000 | tích vô hướng toàn bộ, top-1000 |
| **Xếp hạng (trọng tâm)** | chuẩn hóa min-max rồi trộn 4 danh sách: Static, RRF, Equal, Confidence, LLM, DAT, trọng số học được (Step 6) | |

## Dữ liệu và mô hình

| Thành phần | Lựa chọn |
|---|---|
| Dataset | FiQA (57.638 tài liệu / 648 query test), SciDocs (25.657 / 1.000), Climate-FEVER (5.416.593 / 1.535), HotpotQA (5.233.329 / 7.405), Cranfield (1.400 / 225); train: FiQA 5.500, HotpotQA 10.000 query đầu |
| Sparse | bm25s, phương pháp lucene, stopword tiếng Anh, PyStemmer |
| Dense | `facebook/contriever` |
| Mở rộng query | `meta-llama/Llama-3.1-8B-Instruct`, prompt Phụ lục G, giải mã tham lam (greedy), tối đa 256 token |
| LLM chấm điểm | `gpt-4o-mini`, temperature 0 |
| Học trọng số (Step 6) | LightGBM |
| RAG (Step 7) | `Qwen/Qwen2.5-7B-Instruct` sinh câu trả lời và tự chấm theo QA-Eval |
| Chỉ số | Recall@10, nDCG@10, Precision@1 (pytrec_eval) như paper; Step 11–12 thêm MAP, P, R, F1 (`scripts/ir_metrics.py`) |

## Cấu trúc repo

```
scripts/      phần bổ sung cho pipeline của tác giả (xem bảng dưới)
notebooks/    notebook Kaggle/Colab, đánh số theo thứ tự chạy
results/      kết quả nhỏ: CSV đánh giá, điểm LLM, bảng và hình cuối
data/         bộ Cranfield đã chuyển sang định dạng BEIR (corpus, queries, qrels)
report/       báo cáo (Typst) và bản PDF
docs/         findings.md: các chỗ code công bố lệch paper và kết quả ablation
```

| Script | Step | Việc |
|---|---|---|
| `bm25_fast.py`, `apply_patch.py` | 1–2 | Thay `rank_bm25` của repo gốc bằng bm25s (cấu hình khớp paper, chạy được 5 triệu tài liệu) |
| `encode_shards.py`, `build_index_from_shards.py` | 1 | Encode corpus lớn thành shard fp16, chạy tiếp được khi bị ngắt |
| `expand_queries.py` | 1 | Sinh query mở rộng (vLLM, dự phòng transformers) |
| `check_datasets.py` | 2 | Kiểm tra cấu trúc và số lượng các dataset Kaggle |
| `run_retrieval.py` | 2 | 4 danh sách truy xuất + mọi kết quả không cần LLM; cho `eval_results.csv` trùng với `qudar.cli`, tiết kiệm RAM, tìm dense trên GPU |
| `grid_sweep.py` | 3, 5 | Lưới 1.331 tổ hợp (α, β1, β2) cho từng query: Static Avg/UB 4 danh sách, cận trên theo query |
| `llm_score.py` | 3–4 | gpt-4o-mini chấm top-1: `paper`, `code`, `paper_fixed`, `code_shuffle`, `dat` |
| `step5_analysis.py` | 5 | Bảng so với paper, Figure 2–5, thống kê thiên lệch vị trí |
| `step6.py` | 6 | Đặc trưng, mô hình học trọng số A/B (LightGBM), QuDAR-llm khử thiên lệch, ablation LLM, kiểm định thống kê |
| `step6b.py` | 6 | Bản sửa duy nhất (đăng ký trước): mô hình có cổng quanh Static-train, đặc trưng không phụ thuộc thang đo, hiệu chỉnh Holm |
| `rag_eval.py` | 7 | RAG end-to-end: Qwen2.5-7B sinh câu trả lời từ top-5 và tự chấm theo QA-Eval, kiểm định cặp |
| `cranfield_to_beir.py` | 11 | Chuyển bộ Cranfield gốc sang định dạng BEIR (corpus, queries, qrels) |
| `cranfield_baselines.py` | 11 | BM25 với 5 cách chọn term và Contriever trên Cranfield |
| `cranfield_qudar_eval.py` | 11 | 16 phương pháp xếp hạng trên Cranfield: MAP, P, R, F1, 15 kiểm định cặp (hiệu chỉnh Holm) |
| `cranfield_examples.py` | 11 | Ví dụ minh họa tính từ dữ liệu thật cho báo cáo (chọn term, BM25, trộn, chỉ mục, trường hợp tốt/xấu) |
| `beir_map_prf.py` | 12 | MAP, P, R, F1 cho 16 phương pháp trên 4 bộ BEIR, cùng định nghĩa và kiểm định như Cranfield |
| `ir_metrics.py` | 11–12 | AP/MAP, P, R, F1 (@k và trên toàn bộ danh sách trả về), R-Precision, nDCG@10, đường P-R 11 điểm |
| `qudar_core.py` | 11–12 | Công thức dùng chung: lưới trọng số, QuDAR-confidence, QuDAR-llm, đặc trưng của Model A/B |

## Dataset trên Kaggle

File lớn (index, shard, `retrieval_result.json`, `grid_metrics.npz`) không nằm trong repo mà ở các dataset sau:

| Dataset | Nội dung |
|---|---|
| [qudar-beir-data](https://www.kaggle.com/datasets/karrychuong/qudar-beir-data) | 4 bộ BEIR (corpus, query, qrels) |
| [qudar-patches](https://www.kaggle.com/datasets/karrychuong/qudar-patches) | thư mục `scripts/` |
| [qudar-index-small](https://www.kaggle.com/datasets/karrychuong/qudar-index-small) | FAISS index FiQA, SciDocs |
| [qudar-shards-climate-fever](https://www.kaggle.com/datasets/karrychuong/qudar-shards-climate-fever), [qudar-shards-hotpotqa](https://www.kaggle.com/datasets/karrychuong/qudar-shards-hotpotqa) | 11 shard embedding fp16 mỗi bộ |
| [qudar-expansions](https://www.kaggle.com/datasets/karrychuong/qudar-expansions) | query mở rộng (test 4 bộ, train FiQA + HotpotQA) |
| [qudar-runs](https://www.kaggle.com/datasets/karrychuong/qudar-runs) | output Step 2 |
| [qudar-grid](https://www.kaggle.com/datasets/karrychuong/qudar-grid) | output `grid_sweep.py` |
| [qudar-llm](https://www.kaggle.com/datasets/karrychuong/qudar-llm) | điểm LLM, QuDAR-llm, DAT |
| [qudar-llm-ablation](https://www.kaggle.com/datasets/karrychuong/qudar-llm-ablation) | ablation prompt × thứ tự trên 4 bộ (Step 6.1) |
| [qudar-step6](https://www.kaggle.com/datasets/karrychuong/qudar-step6) | output `step6.py`: mô hình LightGBM, trọng số đã chọn, độ lệch vị trí |

## Cách chạy lại

Mọi notebook chạy trên Kaggle (Colab với `01a`), cần bật Internet. Secret: `HF_TOKEN` (LLaMA), `OPENAI_API_KEY` (Step 4, 6.1).

| Notebook | Máy | Ghi chú |
|---|---|---|
| `00_prepare_data` | CPU | tải BEIR, tạo `qudar-beir-data` |
| `01a_bm25_dense_check_colab` | Colab T4 | index FiQA, SciDocs; chẩn đoán BM25 / OD / ED |
| `01b_encode_climate-fever`, `01b_encode_hotpotqa` | T4 ×2 | chạy song song trên 2 tài khoản |
| `01c_query_expansion_test`, `01c_query_expansion_train` | T4 ×2 | vLLM, LLaMA 3.1-8B-Instruct fp16 |
| `02_retrieval_*` | T4 ×1 | FiQA + SciDocs / Climate-FEVER / HotpotQA |
| `03_grid_sweep` | CPU |  |
| `04_llm_scoring_test`, `04_llm_scoring_train`, `04_llm_ablation_fiqa` | CPU | tổng chi phí OpenAI khoảng 5 USD |
| `05_analysis` | CPU | |
| `06a_llm_ablation_3datasets` | CPU | ablation 2×2 trên SciDocs, Climate-FEVER, HotpotQA (1.500 query) |
| `06b_step6_learned_weighting`, `06c_step6b_gated_scalefree` | CPU | học trọng số, khử thiên lệch, kiểm định |
| `07_rag_eval` | T4 ×2 | vLLM, Qwen2.5-7B-Instruct, 500 query × 2 bộ × 13 phương pháp |
| `11b_cranfield_qudar` | T4 ×1 | Cranfield: query mở rộng, 4 danh sách, lưới trọng số, điểm LLM |
| `12-beir-map-prf` | CPU | chạy `beir_map_prf.py` trên danh sách đã lưu của Step 2 |

### Chạy trên máy cá nhân (Step 11–12)

Các script cho Cranfield chạy trên CPU của laptop (Windows, PowerShell, từ thư mục gốc repo):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu   # chỉ cần cho Contriever trong cranfield_baselines.py
pip install -r requirements.txt

python scripts/cranfield_to_beir.py --src <thư mục Cranfield gốc> --out data/cranfield
python scripts/cranfield_baselines.py          # 5 cách chọn term + Contriever -> results/step11_cranfield
# chạy notebook 11b_cranfield_qudar trên Kaggle, giải nén step11b_cranfield.zip vào results/step11_cranfield/kaggle
python scripts/cranfield_qudar_eval.py         # 16 phương pháp, MAP / P / R / F1, kiểm định -> results/step11_cranfield/qudar
python scripts/cranfield_examples.py           # ví dụ minh họa -> results/step11_cranfield/examples
```

## Kết quả chính

Recall@10 trên tập test, **của đồ án / paper** (bảng đầy đủ với nDCG@10 và P@1: [`results/step5_analysis/table_main.md`](results/step5_analysis/table_main.md)).

| Phương pháp | FiQA | SciDocs | Climate-FEVER | HotpotQA |
|---|---|---|---|---|
| OS (BM25, query gốc) | 0.3178 / 0.3135 | 0.1653 / 0.1655 | 0.1733 / 0.1750 | 0.5995 / 0.6039 |
| OD (Contriever, query gốc) | 0.1492 / 0.1649 | 0.0950 / 0.1112 | 0.0999 / 0.1235 | 0.3849 / 0.4011 |
| ES (BM25, query mở rộng) | 0.2047 / 0.2085 | 0.1459 / 0.1497 | 0.2576 / 0.2598 | 0.4047 / 0.4151 |
| ED (Contriever, query mở rộng) | 0.1261 / 0.1835 | 0.1361 / 0.1487 | 0.1234 / 0.1960 | 0.4526 / 0.4838 |
| DAT | 0.2894 / 0.2842 | 0.1624 / 0.1614 | 0.1679 / 0.1699 | 0.6009 / 0.5781 |
| Static UB (4 danh sách) | 0.3631 / 0.3715 | 0.1925 / 0.1917 | 0.2929 / 0.2972 | 0.7041 / 0.7110 |
| QuDAR-simple (RRF) | 0.3145 / 0.3219 | 0.1877 / 0.1893 | 0.2422 / 0.2411 | 0.6700 / 0.6741 |
| QuDAR-simple (Equal) | 0.3333 / 0.3402 | 0.1901 / 0.1906 | 0.2504 / 0.2464 | 0.6828 / 0.6924 |
| QuDAR-confidence | 0.3354 / 0.3438 | 0.1907 / 0.1920 | 0.2507 / 0.2473 | 0.6853 / 0.6962 |
| QuDAR-llm | 0.3281 / 0.3639 | 0.1899 / 0.1920 | 0.2567 / 0.2583 | 0.6704 / 0.6883 |
| Query-wise UB (4 danh sách) | 0.4944 / 0.5011 | 0.2749 / 0.2745 | 0.3734 / 0.3859 | 0.7708 / 0.7891 |

Tóm tắt:
- Các biến thể QuDAR không dùng LLM và các cận trên lệch paper trong khoảng ±3%; độ lệch lớn tập trung ở retriever dense (OD, ED).
- Cận trên khi chọn trọng số riêng cho từng query cao hơn trọng số tĩnh tốt nhất 9–43% (Recall@10), xác nhận động lực của paper.
- Code công bố và mô tả trong paper khác nhau ở nhiều chỗ, chi tiết trong [`docs/findings.md`](docs/findings.md).


![Figure 2–3](results/step5_analysis/fig2_3_static_sweeps.png)
![Figure 4b](results/step5_analysis/fig4b_upper_bounds.png) 
![Figure 4a](results/step5_analysis/fig4a_optimal_hist.png)  
![Figure 5](results/step5_analysis/fig5_optimal_heatmap.png) 

## Kết quả mở rộng (Step 6)

Recall@10 / nDCG@10 trên tập test. Static-train = một bộ trọng số cố định chọn trên tập train (FiQA + HotpotQA). Chi tiết: [`results/step6b/`](results/step6b/), [`docs/findings.md`](docs/findings.md) mục 9–12.

| Phương pháp | FiQA | SciDocs (zero-shot) | Climate-FEVER (zero-shot) | HotpotQA |
|---|---|---|---|---|
| QuDAR-confidence | 0.3354 / 0.2525 | 0.1907 / 0.1798 | 0.2507 / 0.2043 | 0.6853 / 0.6366 |
| QuDAR-llm | 0.3281 / 0.2539 | 0.1899 / 0.1799 | 0.2567 / 0.2093 | 0.6704 / 0.6355 |
| **Static-train** | **0.3555 / 0.2754** | 0.1917 / 0.1808 | 0.2473 / 0.2012 | **0.7039 / 0.6621** |
| Direct-B (học, có LLM) | 0.3587 / 0.2803 | 0.1939 / 0.1823 | 0.2462 / 0.2026 | **0.7074 / 0.6715** |
| Gated B (học, có LLM) | 0.3529 / 0.2850 | 0.1899 / 0.1766 | 0.2334 / 0.1894 | 0.7014 / 0.6656 |
| Query-wise UB (oracle) | 0.4944 / 0.4321 | 0.2749 / 0.2810 | 0.3734 / 0.3471 | 0.7708 / 0.7637 |

- Khi có dữ liệu train cùng miền, một bộ trọng số tĩnh chọn trên train vượt QuDAR-confidence và QuDAR-llm có ý nghĩa thống kê (FiQA, HotpotQA; Holm p < 0.05).
- Học trọng số theo từng query chỉ thêm được một chút trên HotpotQA (Direct-B so với Static-train: nDCG +0.0095, Recall +0.0035, có ý nghĩa) và không tổng quát hóa sang SciDocs, Climate-FEVER.
- gpt-4o-mini thiên lệch vị trí mạnh ở cả 6 run; thứ tự passage cố định chỉ có lợi trên FiQA, còn prompt của code công bố tốt hơn prompt trong paper khá nhất quán.

![Thiên lệch vị trí](results/step6/fig6_position_bias.png)

## Đánh giá RAG (Step 7)

Gen. = tỷ lệ câu trả lời đúng của Qwen2.5-7B-Instruct trên 500 query ngẫu nhiên mỗi bộ, khi đưa top-5 của từng phương pháp. Prompt chấm và cách chọn query của paper không được công bố nên **chỉ so thứ tự giữa các phương pháp**, không so số tuyệt đối với paper. Bảng đầy đủ: [`results/step7/`](results/step7/), [`docs/findings.md`](docs/findings.md) mục 13.

| Phương pháp | FiQA Gen. | HotpotQA Gen. |
|---|---|---|
| OS | 0.508 | 0.454 |
| QuDAR-confidence | 0.494 | 0.532 |
| QuDAR-llm | 0.508 | 0.546 |
| Static-train | 0.534 | 0.540 |
| Model B (học, có LLM) | 0.552 | 0.508 |
| Query-wise UB (oracle) | 0.600 | 0.588 |

- Recall@10 và Gen. tương quan mạnh trên 13 phương pháp (Pearson 0.91 FiQA, 0.98 HotpotQA).
- HotpotQA tái hiện kết luận của paper: QuDAR hơn retriever đơn tốt nhất +17% và hơn trộn một chiều +13% (Holm p < 0.05). FiQA không có khác biệt có ý nghĩa giữa các phương pháp thực tế.

## Cranfield và MAP / P / R / F1 (Step 11–12)

MAP trên toàn bộ danh sách trả về. Bảng đầy đủ (P, R, F1 @5/@10/@20 và @all, R-Precision, nDCG@10) và kiểm định: [`results/step11_cranfield/`](results/step11_cranfield/), [`results/step12_beir_map_prf/`](results/step12_beir_map_prf/), [`docs/findings.md`](docs/findings.md) mục 14.

| Phương pháp | Cranfield | FiQA | SciDocs | Climate-FEVER | HotpotQA |
|---|---|---|---|---|---|
| OS (BM25, query gốc) | 0.3012 | 0.2057 | 0.1099 | 0.1036 | 0.4867 |
| OD (Contriever, query gốc) | 0.1959 | 0.0940 | 0.0608 | 0.0496 | 0.2690 |
| QuDAR-simple (RRF) | 0.3041 | 0.1940 | 0.1232 | 0.1476 | 0.5236 |
| QuDAR-simple (Equal) | 0.3185 | 0.2039 | 0.1279 | 0.1568 | 0.5507 |
| QuDAR-confidence | 0.3194 | 0.2050 | 0.1281 | 0.1561 | 0.5556 |
| QuDAR-llm | 0.3264 | 0.2094 | 0.1285 | 0.1590 | 0.5580 |
| Static-train | 0.3289 | 0.2262 | 0.1286 | 0.1539 | 0.5800 |
| Query-wise UB (oracle) | 0.4225 | 0.3590 | 0.1899 | 0.2660 | 0.6956 |

- Chọn term (Cranfield): tách bằng regex + bỏ stopword + stemming hơn tách theo khoảng trắng 0.060 MAP; stemming đóng góp chính (+0.025, có ý nghĩa), bỏ stopword không đổi MAP nhưng giảm 17% số posting.
- BM25 hơn Contriever không giám sát có ý nghĩa trên cả 5 bộ dữ liệu.
- Trộn 4 danh sách bằng tổng điểm (Equal) hơn RRF có ý nghĩa trên cả 5 bộ; với 2 danh sách (BM25 + Contriever), CombSUM hơn RRF có ý nghĩa trên FiQA, SciDocs, HotpotQA và không khác biệt có ý nghĩa trên Climate-FEVER, Cranfield.
- Trên Cranfield (zero-shot), Static-train cao nhất trong các phương pháp không dùng nhãn của Cranfield (0.329), hơn Equal có ý nghĩa; QuDAR-llm, Model A, Model B không khác Static-train có ý nghĩa.

## Báo cáo
Chi tiết báo cáo bên trong [`report/CS419.R11_QuDAR.pdf`](report/CS419.R11_QuDAR.pdf) và toàn bộ mã nguồn của báo cáo (nằm cùng thư mục) được viết bằng công cụ Typst.

## Ghi nhận

Dữ liệu từ BEIR; code pipeline gốc, prompt và số liệu so sánh từ paper QuDAR và repo của tác giả. Các script trong `scripts/` là phần đồ án bổ sung.
