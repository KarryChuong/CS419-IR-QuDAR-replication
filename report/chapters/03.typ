= PHƯƠNG PHÁP QuDAR

Chương này trình bày phương pháp chính của đề tài: QuDAR @kim2026qudar, cách kết hợp điểm của bốn danh sách kết quả với trọng số chọn riêng cho từng câu truy vấn. Phần đầu đặt bài toán; tiếp theo là các chiến lược chọn trọng số tĩnh, hai luật thích ứng của QuDAR, các mở rộng của nhóm, và một ví dụ tính bằng số thật.

== Bài toán kết hợp bốn danh sách <sec:qudar-problem>

QuDAR nhìn mỗi câu truy vấn từ hai góc:

- *Góc nhìn bộ truy xuất:* thưa (BM25, @sec:bm25-theory) hoặc dày (Contriever, @sec:dense-theory).
- *Góc nhìn câu truy vấn:* câu gốc hoặc câu mở rộng do LLaMA 3.1-8B-Instruct sinh ra.

Hai góc nhìn cho bốn danh sách top-1000: OS (câu gốc, BM25), OD (câu gốc, Contriever), ES (câu mở rộng, BM25) và ED (câu mở rộng, Contriever). Điểm cuối của tài liệu $d$ là CombSUM có trọng số của bốn điểm đã chuẩn hóa min-max (@sec:fusion-theory):

$ S(d) = sum_(k in {"OS", "OD", "ES", "ED"}) w_k dot tilde(s)_k (d), quad sum_k w_k = 1 $

QuDAR tham số hóa bốn trọng số theo đúng hai góc nhìn, bằng ba hệ số trong $[0, 1]$: $alpha$ là phần dành cho bộ truy xuất dày, $beta_1$ là phần dành cho câu mở rộng bên trong BM25, $beta_2$ là phần tương ứng bên trong Contriever:

$ w_"OS" = (1 - alpha)(1 - beta_1), quad w_"ES" = (1 - alpha) beta_1, quad w_"OD" = alpha (1 - beta_2), quad w_"ED" = alpha beta_2 $

Với bước 0.1, lưới $(alpha, beta_1, beta_2)$ có $11^3 = 1.331$ điểm. Bài toán của đề tài là: *chọn điểm lưới nào cho mỗi câu truy vấn?* Một trọng số cố định cho mọi câu truy vấn là đơn giản nhất. QuDAR cho rằng câu truy vấn khác nhau cần trọng số khác nhau: câu chứa thuật ngữ chính xác hợp với BM25, câu diễn đạt tự nhiên hợp với Contriever, câu ngắn thiếu ngữ cảnh hợp với câu mở rộng.

== Các chiến lược chọn trọng số

@tab:strategies tóm tắt mọi chiến lược được so sánh trong đồ án, chia thành bốn nhóm: tĩnh, thích ứng theo luật (của bài báo), học từ dữ liệu (của nhóm), và oracle (biết trước nhãn, chỉ dùng để đo dư địa).

#figure(
  text(size: 9pt, table(
    columns: (auto, 1fr),
    align: (left, left),
    table.header([*Chiến lược*], [*Cách chọn trọng số*]),
    table.cell(colspan: 2)[_Trọng số tĩnh (một bộ trọng số cho mọi câu truy vấn)_],
    [QuDAR-simple (Equal)], [$w_k = 0.25$ cho cả bốn danh sách],
    [QuDAR-simple (RRF)], [Công thức RRF trên bốn danh sách, không dùng trọng số],
    [Static Avg], [Trung bình chỉ số trên mọi điểm lưới (một trọng số "ngẫu nhiên" điển hình)],
    [Static-train (nhóm đề xuất)], [Điểm lưới có nDCG\@10 trung bình cao nhất trên tập train của FiQA và HotpotQA; $alpha = 0.4$, $beta_1 = 0.3$, $beta_2 = 0.5$, tức $w = (0.42, 0.20, 0.18, 0.20)$ cho (OS, OD, ES, ED)],
    table.cell(colspan: 2)[_Thích ứng theo luật (bài báo)_],
    [QuDAR-confidence], [$w = "softmax"(m \/ tau)$, $tau = 2$, với $m_k = max(tilde(s)_k^((1)) - tilde(s)_k^((2)), 0)$ là khoảng cách điểm chuẩn hóa giữa kết quả thứ nhất và thứ hai của danh sách $k$],
    [QuDAR-llm], [gpt-4o-mini chấm tài liệu đứng đầu của mỗi danh sách bằng điểm nguyên $g_k in {0, ..., 5}$; $w = "softmax"(g \/ tau)$, $tau = 3$; nếu cả bốn bằng 0 thì chia đều],
    [DAT @hsu2025dat (baseline)], [LLM chấm top-1 của BM25 và Contriever (câu gốc); $alpha = 0.5$ nếu cả hai bằng 0, $alpha in {0, 1}$ nếu chỉ một bên đạt 5, ngược lại $alpha = g_"dense" \/ (g_"dense" + g_"BM25")$ làm tròn 0.1],
    table.cell(colspan: 2)[_Học từ dữ liệu và khử thiên lệch (nhóm đề xuất)_],
    [Model A / Model B], [LightGBM dự đoán nDCG\@10 của 216 điểm lưới thô từ 55 đặc trưng của câu truy vấn (Model B thêm 8 đặc trưng LLM), chọn điểm có dự đoán cao nhất],
    [Direct, Gated], [Hồi quy thẳng $(alpha, beta_1, beta_2)$; hoặc chỉ rời Static-train khi lợi ích dự đoán vượt ngưỡng],
    [QuDAR-llm khử lệch], [Trừ độ lệch điểm theo vị trí đoạn văn trong prompt (ước lượng trên train) trước khi tính softmax],
    table.cell(colspan: 2)[_Oracle (biết nhãn của tập kiểm tra)_],
    [Static UB], [Điểm lưới tốt nhất trên chính tập kiểm tra: cận trên của mọi trọng số tĩnh],
    [Query-wise UB], [Điểm lưới tốt nhất cho riêng từng câu truy vấn: dư địa tối đa của việc chọn trọng số theo câu],
  )),
  caption: [Các chiến lược chọn trọng số trộn],
) <tab:strategies>

=== Hai luật thích ứng của QuDAR

*QuDAR-confidence* dựa trên giả định: một danh sách "tự tin" khi kết quả thứ nhất bỏ xa kết quả thứ hai. Khoảng cách $m_k$ giữa điểm chuẩn hóa của hạng 1 và hạng 2 được đưa qua softmax với nhiệt độ $tau = 2$. Vì $m_k in [0, 1]$ và $tau = 2$ khá lớn, trọng số thường chỉ lệch nhẹ khỏi 0.25: luật này gần với Equal.

*QuDAR-llm* hỏi trực tiếp một LLM: bốn tài liệu đứng đầu của bốn danh sách (đã xáo trộn thứ tự, theo Phụ lục D của bài báo) được gpt-4o-mini chấm mức liên quan từ 0 (không liên quan) đến 5 (trả lời trực tiếp). Danh sách có top-1 được chấm cao nhận trọng số lớn: với $tau = 3$, chênh 3 điểm LLM tương ứng trọng số gấp $e approx 2.7$ lần. Luật này dựa trên hai giả định: LLM chấm đúng, và chất lượng của tài liệu đứng đầu phản ánh chất lượng của cả danh sách.

=== Các mở rộng của nhóm

*Static-train.* Bài báo so QuDAR với Static Avg và Static UB, nhưng Static UB chọn trên chính tập kiểm tra nên không dùng được thực tế. Khi có câu truy vấn có nhãn, baseline tự nhiên nhất là chọn một trọng số tĩnh trên tập train rồi dùng nguyên cho tập kiểm tra. Static-train chọn trên tập train của FiQA và HotpotQA, rồi áp dụng không đổi cho cả bốn bộ BEIR và cho Cranfield.

*Học trọng số theo câu truy vấn (Model A, Model B).* Mỗi câu truy vấn được mô tả bằng 55 đặc trưng rẻ, tính từ bốn danh sách và từ câu truy vấn: điểm top-1, khoảng cách top-1/top-2, độ dốc điểm trong top-10 của từng danh sách; độ trùng top-10 (Jaccard) giữa các cặp danh sách; top-1 của danh sách này có nằm trong danh sách khác không; độ dài câu truy vấn và câu mở rộng. Model B thêm 8 đặc trưng LLM (4 điểm và vị trí của chúng trong prompt), tổng 63. LightGBM @ke2017lightgbm học dự đoán nDCG\@10 (đã trừ trung bình theo câu truy vấn) của từng điểm lưới bước 0.2 (216 điểm) từ đặc trưng và tọa độ điểm lưới; khi dùng, mô hình chọn điểm có dự đoán cao nhất. Biến thể Direct hồi quy thẳng $(alpha, beta_1, beta_2)$; biến thể Gated chỉ rời Static-train khi lợi ích dự đoán vượt một ngưỡng chọn trên 20% validation tách từ tập train.

*Khử thiên lệch vị trí.* Khi đo trên dữ liệu (@sec:position-bias), gpt-4o-mini chấm đoạn văn đứng đầu prompt cao hơn đoạn đứng cuối 0,8–1,5 điểm. Bản khử lệch trừ độ lệch trung bình của từng vị trí (ước lượng trên tập train) khỏi điểm LLM trước khi tính trọng số.

== Ví dụ minh họa trên Cranfield <sec:qudar-example>

Tiếp tục câu truy vấn 17 ở @sec:bm25-theory. BM25 xếp tài liệu liên quan D106 ở hạng 7, sau tài liệu không liên quan D1108. @tab:ex-norm cho điểm thô, điểm chuẩn hóa min-max (trên top-1000 của từng danh sách) và hạng của hai tài liệu trong bốn danh sách.

#figure(
  text(size: 8pt, table(
  columns: (auto,) * 9,
  align: (left, center, center, center, center, center, center, center, center),
  table.header([*Danh sách*], [*max*], [*min*], [*D106 thô*], [*D106 chuẩn hóa*], [*D106 hạng*], [*D1108 thô*], [*D1108 chuẩn hóa*], [*D1108 hạng*]),
  [OS], [10.2162], [0.6234], [7.7737], [0.7454], [7], [10.2162], [1.0000], [1],
  [OD], [0.5638], [0.3412], [0.5638], [1.0000], [1], [0.5005], [0.7159], [12],
  [ES], [36.6573], [7.2160], [36.6573], [1.0000], [1], [23.3033], [0.5464], [30],
  [ED], [0.6066], [0.3372], [0.6066], [1.0000], [1], [0.4662], [0.4789], [42],
)),
  caption: [Điểm thô, điểm chuẩn hóa và hạng của D106 (liên quan) và D1108 (không liên quan) trong bốn danh sách của câu truy vấn 17],
) <tab:ex-norm>

Ba trong bốn danh sách đặt D106 ở hạng 1, chỉ OS đặt nó ở hạng 7. gpt-4o-mini chấm top-1 của bốn danh sách lần lượt OS 2, OD 3, ES 3, ED 3, nên QuDAR-llm cho $w = "softmax"((2, 3, 3, 3) \/ 3) = (0.193, 0.269, 0.269, 0.269)$. @tab:ex-fusion tính điểm trộn của hai tài liệu theo từng công thức. Ví dụ với Static-train:

$ S("D106") = 0.42 dot 0.7454 + 0.20 dot 1 + 0.18 dot 1 + 0.20 dot 1 = 0.8931 $
$ S("D1108") = 0.42 dot 1 + 0.20 dot 0.7159 + 0.18 dot 0.5464 + 0.20 dot 0.4789 = 0.7573 $

#figure(
  text(size: 8.5pt, table(
  columns: (auto,) * 7,
  align: (left, center, center, center, center, center, center),
  table.header([*Công thức*], [*w (OS, OD, ES, ED)*], [*điểm D106*], [*hạng D106*], [*điểm D1108*], [*hạng D1108*], [*AP của truy vấn*]),
  [Equal], [(0.25, 0.25, 0.25, 0.25)], [0.9363], [1], [0.6853], [3], [0.5263],
  [Static-train], [(0.42, 0.20, 0.18, 0.20)], [0.8931], [1], [0.7573], [2], [0.5213],
  [QuDAR-llm], [(0.19, 0.27, 0.27, 0.27)], [0.9509], [1], [0.6613], [3], [0.5250],
  [BM25 + Contriever (CombSUM)], [(0.50, 0.50, 0.00, 0.00)], [0.8727], [1], [0.8579], [2], [0.5093],
  [RRF (4 danh sách)], [1/(60 + hạng)], [0.0641], [1], [0.0512], [4], [0.5278],
)),
  caption: [Điểm trộn và hạng của D106 và D1108 theo từng công thức, và AP của câu truy vấn 17 (AP của OS là 0.0810)],
) <tab:ex-fusion>

Mọi công thức trộn đều đưa D106 lên hạng 1, và AP của câu truy vấn tăng từ 0.081 (OS) lên khoảng 0.52. Cơ chế ở đây là *sự đồng thuận*: một tài liệu được nhiều danh sách cùng xếp cao sẽ thắng một tài liệu chỉ một danh sách xếp cao. Với RRF, D106 nhận $1\/(60 + 7) + 3 dot 1\/61 = 0.0641$, còn D1108 nhận $1\/61 + 1\/72 + 1\/90 + 1\/102 = 0.0512$. Ví dụ này cũng cho thấy giới hạn của mọi công thức: tài liệu liên quan thứ hai, D196, nằm ở hạng 105 (OS) và 259 (OD), nên không công thức nào đưa nó vào top-10.
