= KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

== Kết luận

*Kết quả đạt được.* Đồ án hiện thực đầy đủ sáu khâu của một hệ truy xuất thông tin trên năm bộ dữ liệu (bốn bộ BEIR, kể cả hai corpus hơn 5 triệu tài liệu, và Cranfield) với tài nguyên miễn phí. Ở khâu xếp hạng, đồ án tái hiện được các phương pháp trộn của QuDAR trong khoảng ±3% so với bài báo, đánh giá 16 phương pháp xếp hạng theo MAP, P, R, F1 trên cả năm bộ dữ liệu với kiểm định thống kê, và xác nhận rằng chọn trọng số riêng cho từng câu truy vấn có dư địa lớn (Query-wise UB cao hơn Static UB 9–43% theo Recall\@10, và cao hơn phương pháp không dùng nhãn tốt nhất 0.06–0.12 MAP).

*Phát hiện chính:*

+ *Chọn term.* Trên Cranfield, cách chọn term của đồ án (regex + stopword + stemming) hơn cách tách theo khoảng trắng của mã nguồn gốc 0.060 MAP; stemming là thành phần đóng góp chính (+0.025, có ý nghĩa), còn bỏ stopword không đổi độ chính xác nhưng giảm 17% số posting. Trên FiQA và SciDocs, cấu hình BM25 của mã nguồn gốc thấp hơn cấu hình của đồ án 15–32% Recall\@10.
+ *Hai mô hình.* BM25 với cách chọn term regex + stopword + stemming vượt Contriever không giám sát có ý nghĩa trên cả năm bộ dữ liệu (trên Cranfield: MAP 0.301 so với 0.196). Contriever vẫn có giá trị bổ sung: nó tìm được những tài liệu mà BM25 bỏ sót vì lệch từ vựng (74/1.612 cặp liên quan trên Cranfield).
+ *Hai công thức.* CombSUM (tổng điểm chuẩn hóa có trọng số) tốt hơn RRF một cách nhất quán: khi trộn bốn danh sách, RRF kém có ý nghĩa trên cả năm bộ dữ liệu. Giữ độ lớn của điểm quan trọng hơn sự bền vững theo thang đo mà RRF mang lại.
+ *Chọn trọng số.* Một trọng số tĩnh chọn trên dữ liệu có nhãn (Static-train) là lựa chọn mạnh và ổn định nhất: tốt nhất trên Cranfield (MAP 0.329), vượt QuDAR-llm có ý nghĩa trên FiQA và HotpotQA, và không kém có ý nghĩa ở bộ nào. Luật thích ứng của QuDAR và mô hình học trọng số chỉ hơn ở một số bộ; phân tích từng câu cho thấy chúng thắng khi phát hiện đúng danh sách cứu được lỗi lệch từ vựng, và thua khi LLM chấm sai hoặc câu mở rộng trôi chủ đề.
+ *Kiểm chứng bài báo.* Mã nguồn công bố khác bài báo ở bốn điểm (BM25, tiền tố Contriever, cách encode câu truy vấn mở rộng, thứ tự và prompt của QuDAR-llm). Thay BM25 bằng bm25s khắc phục khoảng hụt 30%. LLM chấm điểm thiên lệch vị trí rõ rệt; ưu thế của QuDAR-llm trên FiQA gắn với thứ tự đoạn văn cố định của mã nguồn.
+ *RAG.* Truy xuất tốt hơn dẫn tới câu trả lời RAG tốt hơn: tái hiện được trên HotpotQA, chưa rõ trên FiQA.

*Hạn chế.* Chưa giải thích được khoảng hụt của bộ truy xuất dense (ED thấp hơn bài báo tới 37%). Đồ án mới dùng một LLM chấm điểm (gpt-4o-mini), một bộ truy xuất dense không giám sát (Contriever) và hai bộ dữ liệu có tập train. Các độ đo trên toàn bộ kết quả (P, R, F1\@all) ít thông tin vì danh sách trả về gần như bao trùm corpus; một phần "lỗi" trên Cranfield và FiQA đến từ cách gán nhãn (tài liệu gần chủ đề bị đánh giá không liên quan, nhãn thưa) chứ không từ mô hình. Đánh giá RAG là bản dựng lại, với mô hình tự chấm câu trả lời của chính nó.

== Hướng phát triển

Liên hệ tác giả để làm rõ các điểm khác biệt; thêm một LLM chấm điểm mã nguồn mở để kiểm tra thiên lệch vị trí; thêm các bộ dữ liệu có tập train (SciFact, NFCorpus) và đo số câu có nhãn cần để Static-train vượt QuDAR; thử một bộ truy xuất dense mạnh hơn hoặc đã tinh chỉnh (ví dụ E5, mô hình vốn dùng tiền tố `query:`/`passage:`); và tìm đặc trưng dự đoán được trọng số theo câu truy vấn, vì đó là điểm nghẽn chính giữa các phương pháp hiện có và Query-wise UB. Những kết quả này có thể phát triển thành một bài báo tái hiện (reproducibility paper).
