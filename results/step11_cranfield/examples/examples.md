# Ví dụ minh họa từ dữ liệu Cranfield 

## 2. Chọn term

### 2.1 Pipeline tách term trên truy vấn 17

> can the three-dimensional problem of a transverse potential flow about a body of revolution be reduced to a two-dimensional problem .

| Cách | Số term | Các term |
|---|---|---|
| T1_split | 21 | can the three-dimensional problem of a transverse potential flow about a body of revolution be reduced to a two-dimensional problem . |
| T2_regex | 19 | can the three dimensional problem of transverse potential flow about body of revolution be reduced to two dimensional problem |
| T3_regex+stop | 14 | can three dimensional problem transverse potential flow about body revolution reduced two dimensional problem |
| T4_regex+stem | 19 | can the three dimension problem of transvers potenti flow about bodi of revolut be reduc to two dimension problem |
| T5_regex+stop+stem | 14 | can three dimension problem transvers potenti flow about bodi revolut reduc two dimension problem |

Danh sách stopword 'en' của bm25s (33 từ, trùng danh sách mặc định của Lucene): a, an, and, are, as, at, be, but, by, for, if, in, into, is, it, no, not, of, on, or, such, that, the, their, then, there, these, they, this, to, was, will, with.
Các từ để hỏi/trợ động từ còn lại sau khi bỏ stopword: can, about.

### 2.2 Stemming giúp khớp: truy vấn 202, tài liệu liên quan 1309

> Q202: how accurate are existing analytical theories in estimating pressure distributions on cones at incidence, at hypersonic speeds .
>
> D1309: hypersonic flows past a yawed circular cone and other pointed bodies

Hạng của D1309: 289 khi không stemming (T3) → **4** khi có stemming (T5). Các cặp chỉ khớp được nhờ stemming:
- 'existing' (truy vấn) ~ 'exists' (tài liệu) → 'exist'
- 'analytical' (truy vấn) ~ 'analytic' (tài liệu) → 'analyt'
- 'theories' (truy vấn) ~ 'theory' (tài liệu) → 'theori'
- 'cones' (truy vấn) ~ 'cone' (tài liệu) → 'cone'
- 'speeds' (truy vấn) ~ 'speed' (tài liệu) → 'speed'

### 2.3 Giới hạn của stemming: truy vấn 153, tài liệu liên quan 1083

> Q153: how should the navier-stokes difference equations be solved .
>
> D1083: an investigation of fluid flow in two dimensions . flow of an inviscid fluid . dash there are in existence several methods of obtaining numerical solutions to the two dimensional flow of a perfect fluid for given boundary conditions . part 2 of the present paper gives a method of obtaining a numeric ...

Term của truy vấn sau T5: how, should, navier, stoke, differ, equat, solv. Term chung với D1083: **không có**. Snowball đưa 'solved' về 'solv' nhưng 'solutions' về 'solut', nên hai dạng không khớp; D1083 có điểm BM25 = 0 và không nằm trong danh sách OS. Contriever xếp D1083 ở hạng 11.

### 2.4 Tác dụng của bỏ stopword

Các term có posting list dài nhất khi *không* bỏ stopword (T2): 'of' (1394 tài liệu), 'the' (1391 tài liệu), 'and' (1323 tài liệu), 'to' (1256 tài liệu), 'in' (1241 tài liệu), 'is' (1151 tài liệu), 'for' (1144 tài liệu), 'are' (1029 tài liệu).

| Cách | Số term (từ vựng) | Tổng posting | Term/tài liệu | Term/truy vấn | Tài liệu được chạm/truy vấn (điểm > 0, chưa cắt top-1000) | MAP |
|---|---|---|---|---|---|---|
| T1_split | 10769 | 126930 | 167.7 | 17.97 | 1398.0 | 0.2413 |
| T2_regex | 7436 | 119259 | 155.1 | 16.80 | 1362.3 | 0.2718 |
| T3_regex+stop | 7404 | 99112 | 100.7 | 11.92 | 822.2 | 0.2734 |
| T4_regex+stem | 4722 | 112951 | 155.1 | 16.80 | 1370.6 | 0.2969 |
| T5_regex+stop+stem | 4692 | 92947 | 100.7 | 11.92 | 970.2 | 0.3012 |

Kiểm định cặp trên AP (225 truy vấn; t-test cặp, Holm trên 6 phép so sánh):

| A − B | ΔMAP | KTC 95% (bootstrap) | Thắng/thua | p (Holm) |
|---|---|---|---|---|
| T5_regex+stop+stem − T1_split | +0.0599 | [+0.0397, +0.0812] | 145/76 | 0.0000 |
| T2_regex − T1_split | +0.0305 | [+0.0150, +0.0482] | 111/102 | 0.0018 |
| T3_regex+stop − T2_regex | +0.0016 | [-0.0034, +0.0067] | 106/96 | 0.5504 |
| T4_regex+stem − T2_regex | +0.0251 | [+0.0111, +0.0395] | 129/85 | 0.0018 |
| T5_regex+stop+stem − T4_regex+stem | +0.0042 | [+0.0001, +0.0088] | 111/90 | 0.1241 |
| T5_regex+stop+stem − T3_regex+stop | +0.0278 | [+0.0140, +0.0426] | 132/80 | 0.0007 |

## 3. Mô hình và công thức xếp hạng: truy vấn 17

> Q17: can the three-dimensional problem of a transverse potential flow about a body of revolution be reduced to a two-dimensional problem .

- D106 (liên quan, mức Cleverdon 2): the transverse potential flow past a body of revolution
- D1108 (không liên quan): a study of second order supersonic flow theory

N = 1400 tài liệu, avgdl = 100.73 term (sau T5), k1 = 1.5, b = 0.75.  idf(t) = ln(1 + (N − df + 0.5)/(df + 0.5));  điểm term = idf · tf / (tf + k1·(1 − b + b·|d|/avgdl)).

**D106** (|d| = 38 term):

| term | df | idf | tf | k1·(1−b+b·\|d\|/avgdl) | điểm |
|---|---|---|---|---|---|
| can | 289 | 1.577 | 0 | 0.799 | 0.000 |
| three | 140 | 2.300 | 0 | 0.799 | 0.000 |
| dimension | 237 | 1.775 | 0 | 0.799 | 0.000 |
| problem | 323 | 1.466 | 0 | 0.799 | 0.000 |
| transvers | 61 | 3.126 | 1 | 0.799 | 1.737 |
| potenti | 58 | 3.176 | 2 | 0.799 | 2.269 |
| flow | 730 | 0.651 | 2 | 0.799 | 0.465 |
| about | 178 | 2.060 | 0 | 0.799 | 0.000 |
| bodi | 293 | 1.563 | 3 | 0.799 | 1.234 |
| revolut | 77 | 2.895 | 2 | 0.799 | 2.068 |
| reduc | 131 | 2.366 | 0 | 0.799 | 0.000 |
| two | 432 | 1.175 | 0 | 0.799 | 0.000 |
| dimension | 237 | 1.775 | 0 | 0.799 | 0.000 |
| problem | 323 | 1.466 | 0 | 0.799 | 0.000 |

Tổng = **7.7737** (bm25s: 7.7737), hạng BM25 = 7.

**D1108** (|d| = 164 term):

| term | df | idf | tf | k1·(1−b+b·\|d\|/avgdl) | điểm |
|---|---|---|---|---|---|
| can | 289 | 1.577 | 4 | 2.207 | 1.016 |
| three | 140 | 2.300 | 2 | 2.207 | 1.093 |
| dimension | 237 | 1.775 | 2 | 2.207 | 0.844 |
| problem | 323 | 1.466 | 6 | 2.207 | 1.072 |
| transvers | 61 | 3.126 | 0 | 2.207 | 0.000 |
| potenti | 58 | 3.176 | 0 | 2.207 | 0.000 |
| flow | 730 | 0.651 | 5 | 2.207 | 0.452 |
| about | 178 | 2.060 | 0 | 2.207 | 0.000 |
| bodi | 293 | 1.563 | 5 | 2.207 | 1.084 |
| revolut | 77 | 2.895 | 2 | 2.207 | 1.376 |
| reduc | 131 | 2.366 | 3 | 2.207 | 1.363 |
| two | 432 | 1.175 | 0 | 2.207 | 0.000 |
| dimension | 237 | 1.775 | 2 | 2.207 | 0.844 |
| problem | 323 | 1.466 | 6 | 2.207 | 1.072 |

Tổng = **10.2162** (bm25s: 10.2162), hạng BM25 = 1.

Điểm thô, chuẩn hóa min-max trên top-1000 của từng danh sách ((s − min)/(max − min)), và hạng:

| Danh sách | max | min | D106 thô | D106 chuẩn hóa | D106 hạng | D1108 thô | D1108 chuẩn hóa | D1108 hạng |
|---|---|---|---|---|---|---|---|---|
| OS | 10.2162 | 0.6234 | 7.7737 | 0.7454 | 7 | 10.2162 | 1.0000 | 1 |
| OD | 0.5638 | 0.3412 | 0.5638 | 1.0000 | 1 | 0.5005 | 0.7159 | 12 |
| ES | 36.6573 | 7.2160 | 36.6573 | 1.0000 | 1 | 23.3033 | 0.5464 | 30 |
| ED | 0.6066 | 0.3372 | 0.6066 | 1.0000 | 1 | 0.4662 | 0.4789 | 42 |

Điểm LLM (0–5) cho top-1 của OS/OD/ES/ED: OS 2, OD 3, ES 3, ED 3 → QuDAR-llm w = softmax(điểm/3) = (0.193, 0.269, 0.269, 0.269).

| Công thức | w (OS, OD, ES, ED) | điểm D106 | hạng D106 | điểm D1108 | hạng D1108 | AP của truy vấn |
|---|---|---|---|---|---|---|
| Equal | (0.25, 0.25, 0.25, 0.25) | 0.9363 | 1 | 0.6853 | 3 | 0.5263 |
| Static-train | (0.42, 0.20, 0.18, 0.20) | 0.8931 | 1 | 0.7573 | 2 | 0.5213 |
| QuDAR-llm | (0.19, 0.27, 0.27, 0.27) | 0.9509 | 1 | 0.6613 | 3 | 0.5250 |
| BM25+Contriever CombSUM | (0.50, 0.50, 0.00, 0.00) | 0.8727 | 1 | 0.8579 | 2 | 0.5093 |
| RRF (4 danh sách) | 1/(60 + hạng) | 0.0641 | 1 | 0.0512 | 4 | 0.5278 |

AP của từng danh sách đơn: OS 0.0810, OD 0.5039, ES 0.5147, ED 0.5556.

## 4. Lập chỉ mục và xử lý truy vấn

Chỉ mục ngược (T5): 1400 tài liệu, 4692 term, 92947 posting (trung bình 19.8 tài liệu/term), avgdl 100.7. Thời gian dựng bằng bm25s: 0.106 s cho cả 1.400 tài liệu. Posting dài nhất: 'flow' (730), 'result' (692), 'from' (621), 'which' (595), 'number' (571), 'pressur' (552), 'effect' (541), 'use' (514).

Posting list (docid:tf, 8 phần tử đầu) của các term trong truy vấn 17:

| term | df | idf | posting |
|---|---|---|---|
| can | 289 | 1.577 | 2:2 13:3 14:4 17:1 24:2 30:1 32:1 35:1 … |
| three | 140 | 2.300 | 6:1 7:3 8:2 14:1 40:1 59:2 64:1 80:5 … |
| dimension | 237 | 1.775 | 2:2 4:1 5:1 6:1 7:3 8:5 9:1 14:1 … |
| problem | 323 | 1.466 | 1:1 2:4 4:1 6:1 11:2 12:1 13:1 14:3 … |
| transvers | 61 | 3.126 | 9:1 23:1 25:1 44:1 61:3 87:1 88:2 94:5 … |
| potenti | 58 | 3.176 | 1:1 60:2 106:2 133:1 148:1 162:1 234:1 278:1 … |
| flow | 730 | 0.651 | 1:1 2:6 3:2 4:3 6:1 7:3 9:3 16:1 … |
| about | 178 | 2.060 | 27:1 32:1 39:1 46:1 49:2 56:1 57:1 69:2 … |
| bodi | 293 | 1.563 | 2:2 13:1 17:1 19:1 20:4 24:1 25:8 27:4 … |
| revolut | 77 | 2.895 | 25:2 56:2 57:1 106:2 117:1 124:2 142:1 146:1 … |
| reduc | 131 | 2.366 | 14:3 15:1 24:1 32:1 44:1 61:1 77:2 94:1 … |
| two | 432 | 1.175 | 2:2 4:1 8:3 9:1 11:1 15:1 18:1 19:1 … |

Vết xử lý truy vấn term-at-a-time cho Q17 (số tài liệu trong bộ tích lũy sau mỗi term):

Term lặp lại trong truy vấn được cộng điểm thêm một lần nữa (như bm25s), nhưng không chạm thêm tài liệu mới.

| # | term | độ dài posting | tài liệu đã chạm |
|---|---|---|---|
| 1 | can | 289 | 289 |
| 2 | three | 140 | 403 |
| 3 | dimension | 237 | 535 |
| 4 | problem | 323 | 711 |
| 5 | transvers | 61 | 743 |
| 6 | potenti | 58 | 767 |
| 7 | flow | 730 | 1056 |
| 8 | about | 178 | 1086 |
| 9 | bodi | 293 | 1125 |
| 10 | revolut | 77 | 1125 |
| 11 | reduc | 131 | 1145 |
| 12 | two | 432 | 1194 |
| 13 | dimension | 237 | 1194 |
| 14 | problem | 323 | 1194 |

Kết quả: 1194 tài liệu có điểm > 0 (trên 1400); top-5: D1108 10.216, D1301 8.929, D700 8.769, D1281 8.709, D445 8.641.

Cùng truy vấn với T2 (không bỏ stopword): 19 term, chạm 1398 tài liệu.

Chỉ mục dense phẳng: ma trận 1400 × 768 (fp16 ≈ 2.15 MB); mỗi truy vấn cần 1400 tích vô hướng. Encode corpus bằng Contriever: 278.76 s trên cpu (Step 11a).

## 5. Trường hợp tốt và xấu

**Static-train so với OS**: tốt hơn ở 141 truy vấn, kém hơn ở 77, bằng ở 7. Tăng nhiều nhất: Q93 (+0.500), Q17 (+0.440), Q89 (+0.272), Q107 (+0.265), Q188 (+0.253). Giảm nhiều nhất: Q36 (-0.308), Q205 (-0.250), Q208 (-0.247), Q167 (-0.233), Q5 (-0.228).

**QuDAR-llm so với QuDAR-simple (Equal)**: tốt hơn ở 116 truy vấn, kém hơn ở 81, bằng ở 28. Tăng nhiều nhất: Q208 (+0.261), Q165 (+0.250), Q14 (+0.250), Q81 (+0.167), Q91 (+0.139). Giảm nhiều nhất: Q161 (-0.171), Q119 (-0.167), Q150 (-0.167), Q16 (-0.150), Q191 (-0.126).

**ES so với OS**: tốt hơn ở 91 truy vấn, kém hơn ở 131, bằng ở 3. Tăng nhiều nhất: Q93 (+0.500), Q17 (+0.434), Q14 (+0.389), Q178 (+0.343), Q183 (+0.302). Giảm nhiều nhất: Q119 (-0.923), Q185 (-0.615), Q172 (-0.611), Q67 (-0.501), Q143 (-0.494).

Truy vấn mà mọi phương pháp đều có AP < 0.05: 10 (Q13, Q22, Q28, Q31, Q44, Q63, Q87, Q128, Q139, Q216).

### Q17: can the three-dimensional problem of a transverse potential flow about a body of revolution be reduced to a two-dimensional problem .

Truy vấn mở rộng (LLaMA, 300 ký tự đầu): _The concept of transverse potential flow about a body of revolution involves the study of fluid dynamics where a fluid flows around a symmetrical object that can be rotated around a central axis, resulting in a flow pattern that is independent of the azimuthal angle due to its rotational symmetry. T…_

Điểm LLM cho top-1: OS 2, OD 3, ES 3, ED 3; w QuDAR-llm = (0.193, 0.269, 0.269, 0.269).

|  | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B |
|---|---|---|---|---|---|---|---|---|---|
| AP | 0.0810 | 0.5039 | 0.5147 | 0.5556 | 0.5263 | 0.5278 | 0.5250 | 0.5213 | 0.5182 |

Các tài liệu đã đánh giá (mức Cleverdon: 1 = trả lời trọn vẹn … 4 = ít quan tâm, −1 = không liên quan) và hạng của chúng:

| Tài liệu | Mức | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B | Tiêu đề |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D106 | 2 | 7 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | the transverse potential flow past a body of revolution |
| D196 | 3 | 105 | 259 | 68 | 18 | 38 | 36 | 40 | 47 | 55 | pressure distributions |
| D498 | -1 | 10 | 10 | 13 | 2 | 2 | 2 | 2 | 3 | 3 | calculation of potential flow about bodies of revolution having axes perpendicular to the  |

Top-3: 
- OS: D1108 (a study of second order supersonic flow theory), D1301 (compressible boundary layers on bodies of revolution), D700 (two and three dimensional unsteady lift problems in high spe)
- OD: D106 ✓ (the transverse potential flow past a body of revolution), D1276 (a three dimensional linearized analysis of the forces exerte), D320 (comment on improved numerical solution of the blasius proble)
- ES: D106 ✓ (the transverse potential flow past a body of revolution), D987 (a general theory of three dimensional flow in subsonic and s), D57 (applicability of the hypersonic similarity rule to pressure )

### Q153: how should the navier-stokes difference equations be solved .

Truy vấn mở rộng (LLaMA, 300 ký tự đầu): _The Navier-Stokes equations are a set of nonlinear partial differential equations that describe the motion of fluid substances, such as liquids and gases, and are a fundamental concept in fluid dynamics, encompassing the principles of conservation of mass, momentum, and energy, with the equations co…_

Điểm LLM cho top-1: OS 5, OD 5, ES 5, ED 0; w QuDAR-llm = (0.314, 0.314, 0.314, 0.059).

|  | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B |
|---|---|---|---|---|---|---|---|---|---|
| AP | 0.3146 | 0.1738 | 0.0790 | 0.1146 | 0.2758 | 0.2657 | 0.3071 | 0.2884 | 0.2240 |

Các tài liệu đã đánh giá (mức Cleverdon: 1 = trả lời trọn vẹn … 4 = ít quan tâm, −1 = không liên quan) và hạng của chúng:

| Tài liệu | Mức | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B | Tiêu đề |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D1078 | 3 | 19 | 8 | 41 | 313 | 21 | 14 | 10 | 16 | 8 | the steady flow of a viscous fluid past a circular cylinder at reynolds numbers 40 and 44 |
| D1083 | 3 | – | 11 | 159 | 34 | 31 | 28 | 44 | 47 | 12 | an investigation of fluid flow in two dimensions |
| D1084 | 3 | 268 | 40 | 280 | 139 | 75 | 82 | 77 | 84 | 31 | the flow past circular cylinders at low speeds |
| D1085 | 3 | 2 | 13 | 19 | 2 | 2 | 2 | 2 | 2 | 6 | note on the convergence of numerical solutions of the navier stokes equations |
| D1080 | 4 | 95 | 80 | 454 | 118 | 100 | 78 | 121 | 76 | 90 | viscous flow round a sphere at low reynolds numbers |
| D1081 | 4 | 4 | 6 | 26 | 102 | 7 | 5 | 4 | 6 | 5 | numerical solution of the navier stokes equations for the flow around a circular cylinder  |
| D1082 | 4 | 3 | 363 | 6 | 30 | 4 | 9 | 6 | 4 | 69 | the flow past pitot tube at low reynolds numbers, part 1 dash the numerical solution of th |
| D1063 | -1 | 1 | 1 | 1 | 9 | 1 | 1 | 1 | 1 | 1 | on obtaining solutions to the navier stokes equations with high speed digital computers |

Top-3: 
- OS: D1063 (on obtaining solutions to the navier stokes equations with h), D1085 ✓ (note on the convergence of numerical solutions of the navier), D1082 ✓ (the flow past pitot tube at low reynolds numbers, part 1 das)
- OD: D1063 (on obtaining solutions to the navier stokes equations with h), D393 (the shear flow along a flat plate with uniform suction), D228 (navier stokes solutions at large distances from a finite bod)
- ES: D1063 (on obtaining solutions to the navier stokes equations with h), D1079 (finite difference formulae for the square lattices), D1061 (turbulent mixing of a rocket exhaust jet with a supersonic s)

### Q119: what is the effect of initial axisymmetric deviations from circularity on the non linear (large-deflection) load-deflection response of cylinders under hydrostatic pressure .

Truy vấn mở rộng (LLaMA, 300 ký tự đầu): _The non-linear load-deflection response of cylinders under hydrostatic pressure is a complex phenomenon that can be significantly influenced by initial axisymmetric deviations from circularity, which can arise from various manufacturing processes or material imperfections. These deviations, often ch…_

Điểm LLM cho top-1: OS 2, OD 4, ES 5, ED 3; w QuDAR-llm = (0.142, 0.276, 0.385, 0.198).

|  | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B |
|---|---|---|---|---|---|---|---|---|---|
| AP | 1.0000 | 0.0233 | 0.0769 | 0.3333 | 0.5000 | 0.2500 | 0.3333 | 1.0000 | 0.5000 |

Các tài liệu đã đánh giá (mức Cleverdon: 1 = trả lời trọn vẹn … 4 = ít quan tâm, −1 = không liên quan) và hạng của chúng:

| Tài liệu | Mức | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B | Tiêu đề |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D926 | 4 | 1 | 43 | 13 | 3 | 2 | 4 | 3 | 1 | 2 | post buckling behaviour of circular cylinderical shells under hydrostatic pressure |
| D897 | -1 | 4 | 5 | 6 | 7 | 1 | 1 | 1 | 2 | 5 | some results on buckling and postbuckling of cylindrical shells |

Top-3: 
- OS: D926 ✓ (post buckling behaviour of circular cylinderical shells unde), D1024 (note on creep buckling of columns), D928 (a new theory for the buckling of thin cylinders under axial )
- OD: D1045 (the bending strength of pressurized cylinders), D932 (buckling of circular cones under axial compression), D1046 (the bending strength of pressurized cylinders)
- ES: D928 (a new theory for the buckling of thin cylinders under axial ), D744 (lower buckling load in the non linear buckling theory of thi), D852 (stress and displacement analysis of simply supported non cir)

### Q36: has anyone investigated relaxation effects on gaseous heat transfer to a suddenly heated wall .

Truy vấn mở rộng (LLaMA, 300 ký tự đầu): _Research into the thermal behavior of gases near a suddenly heated wall has been a subject of interest in the field of heat transfer, with scientists employing various experimental and numerical methods to study the phenomenon. The sudden application of heat to a wall can cause a significant increas…_

Điểm LLM cho top-1: OS 5, OD 3, ES 4, ED 2; w QuDAR-llm = (0.385, 0.198, 0.276, 0.142).

|  | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B |
|---|---|---|---|---|---|---|---|---|---|
| AP | 0.5103 | 0.1145 | 0.2976 | 0.2530 | 0.2917 | 0.2262 | 0.2500 | 0.2019 | 0.5200 |

Các tài liệu đã đánh giá (mức Cleverdon: 1 = trả lời trọn vẹn … 4 = ít quan tâm, −1 = không liên quan) và hạng của chúng:

| Tài liệu | Mức | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B | Tiêu đề |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D169 | 2 | 97 | 69 | 2 | 2 | 4 | 7 | 8 | 13 | 50 | on the sudden contact between a hot gas and a cold solid |
| D168 | 3 | 1 | 5 | 21 | 329 | 6 | 6 | 4 | 4 | 1 | heat conduction through a gas with one inert internal model |
| D518 | -1 | 11 | 32 | 9 | 153 | 13 | 11 | 7 | 12 | 7 | heat conduction through a polyatomic gas |

Top-3: 
- OS: D168 ✓ (heat conduction through a gas with one inert internal model), D123 (the downstream influence of mass transfer at the nose of a s), D550 (laminar heat transfer in tubes under slip flow conditions)
- OD: D480 (adiabatic wall temperature due to mass transfer cooling with), D339 (experimental evaluation of heat transfer with transpiration ), D509 (a graphical approximation for temperatures and sublimation r)
- ES: D185 (some possibilities of using gas mixtures other than in aerod), D169 ✓ (on the sudden contact between a hot gas and a cold solid), D353 (the effect of helium injection at an axially symmetric stagn)

### Q13: what is the basic mechanism of the transonic aileron buzz .

Truy vấn mở rộng (LLaMA, 300 ký tự đầu): _The transonic aileron buzz is a complex aerodynamic phenomenon that occurs when an aircraft's aileron, a control surface located on the trailing edge of the wing, oscillates violently at speeds near the transonic regime, typically between Mach 0.8 and Mach 1.2. This phenomenon is characterized by a …_

Điểm LLM cho top-1: OS 5, OD 5, ES 5, ED 2; w QuDAR-llm = (0.297, 0.297, 0.297, 0.109).

|  | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B |
|---|---|---|---|---|---|---|---|---|---|
| AP | 0.0000 | 0.0081 | 0.0417 | 0.0478 | 0.0282 | 0.0330 | 0.0227 | 0.0217 | 0.0104 |

Các tài liệu đã đánh giá (mức Cleverdon: 1 = trả lời trọn vẹn … 4 = ít quan tâm, −1 = không liên quan) và hạng của chúng:

| Tài liệu | Mức | OS | OD | ES | ED | QuDAR-simple (Equal) | QuDAR-simple (RRF) | QuDAR-llm | Static-train | Model B | Tiêu đề |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D265 | 2 | – | 70 | 20 | 21 | 24 | 18 | 26 | 35 | 165 | some instabilities arising from the interaction between shock waves and boundary layer |
| D64 | 2 | – | 564 | 172 | 34 | 153 | 133 | 262 | 169 | 283 | unsteady oblique interaction of a shock wave with plane disturbances |
| D311 | 4 | – | 296 | 25 | 59 | 55 | 49 | 69 | 76 | 169 | a method for predicting the onset of buffeting and other separation effects from wind tunn |
| D65 | 4 | – | 657 | 205 | 118 | 265 | 309 | 333 | 282 | 306 | convection of a pattern of vorticity through a shock wave |
| D496 | -1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | a theory of transonic aileron buzz, neglecting viscous effects |

Top-3: 
- OS: D496 (a theory of transonic aileron buzz, neglecting viscous effec), D903 (two dimensional transonic unsteady flow with shock waves), D520 (wing tail interference as a cause of 'magnus' effects on a f)
- OD: D496 (a theory of transonic aileron buzz, neglecting viscous effec), D1090 (pressure distribution and force measurements on a vtol tilti), D903 (two dimensional transonic unsteady flow with shock waves)
- ES: D496 (a theory of transonic aileron buzz, neglecting viscous effec), D903 (two dimensional transonic unsteady flow with shock waves), D199 (measurement of two dimensional derivatives on a wing aileron)
