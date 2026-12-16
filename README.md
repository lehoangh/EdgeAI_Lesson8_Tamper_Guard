# Tamper Guard · Phát hiện camera bị che trên NPU Snapdragon 8 Elite (SM8750)

**Mức độ: 3** (bài toán riêng, model tự huấn luyện, đi hết quy trình dữ liệu → huấn luyện → ONNX → compile → lượng tử → ứng dụng Android).

## Bài toán

Camera an ninh ở ATM, phòng giao dịch, kho, cảng... có thể bị che (dán băng, úp vật, che bằng tay) để vô hiệu hóa giám sát.
Ứng dụng nhận khung hình camera, trả lời **camera có bị che không** và **che khoảng bao nhiêu phần trăm**, rồi báo động.

Lý do chạy trên thiết bị thay vì gửi lên đám mây:
- Vẫn chạy được khi mất mạng. Cắt mạng hoặc phá Wi-Fi cũng là một cách phá camera.
- Không phải gửi luồng video ra ngoài, chỉ gửi cảnh báo, nên tiết kiệm băng thông và giữ được riêng tư.
- Độ trễ thấp: model chạy 0,24 ms trên NPU, nên tốc độ kiểm tra chỉ bị giới hạn bởi camera.

## Sơ đồ hệ thống

Hai model chạy trên NPU, bổ sung cho nhau:
- **Nhánh 1 (TamperNet)** nhìn **một khung hình** và trả lời "đây có giống ảnh bị che không".
  Nó bắt tốt vật che phẳng, nhiễu và mờ, nhưng không thể bắt vật che trông như cảnh thật, vì một ảnh đơn lẻ không cho biết cảnh này đúng ra phải trông thế nào.
- **Nhánh 2 (RefNet + RefMatcher)** so khung hình với **ảnh tham chiếu của chính camera đó** ("học cảnh"). Nó bắt được thứ nhánh 1 bỏ sót.

```
Camera (CameraX, RGBA)
  → resize 224×224, RGB 0..1, NCHW (một lần, dùng chung)          [CPU, TamperNet.nchw]
      ├─► Nhánh 1: TamperNet INT8 (MobileNetV2) trên NPU              → p(bị che), tỉ lệ che
      └─► Nhánh 2: RefNet INT8 (MobileNetV2 tới lớp 14) trên NPU      → lưới 14×14×96
              → chuẩn hóa L2 từng ô, so với ngân hàng ảnh bình thường (3×3 ô lân cận) → điểm bất thường  [CPU, RefMatcher.java]
  → bị che = (p > 0,5) HOẶC (điểm > 0,70)
  → làm mượt: báo động khi ≥6/10 lần kiểm tra gần nhất bị che, hết khi ≤2/10     [Debounce.java]
  → giao diện: nền xanh/vàng/đỏ, tiếng bíp, lưu ảnh bằng chứng                    [MainActivity.java]
```

- **Học cảnh:** bấm nút **Học cảnh**, giữ camera yên trong khoảng 24 giây. App lưu 24 khung hình bình thường (mỗi giây một khung, bỏ khung mà nhánh 1 nghi là bị che) làm ngân hàng.
- **Cập nhật ngân hàng:** mỗi phút một lần, khi mọi thứ bình thường, ngân hàng thêm một khung (ghi đè khung cũ nhất, tối đa 48) để theo kịp thay đổi ánh sáng.

TamperNet: MobileNetV2 (ImageNet pretrained), pooling, Linear 1280→128, ReLU, Linear 128→2, Sigmoid. Chuẩn hóa ImageNet nằm trong model. Vào `[1,3,224,224]` float32, ra `[1,2]`.
RefNet: MobileNetV2 (ImageNet, không huấn luyện thêm) cắt sau `features[13]`. Vào `[1,3,224,224]`, ra `[1,96,14,14]`.

## Dữ liệu

| Tập | Nội dung | Dùng để |
|---|---|---|
| `test_dataset` | 2.080 ảnh từ 52 camera ở 49 địa điểm. 1.040 ảnh bình thường, 1.040 ảnh bị che (tỉ lệ che 0,3 / 0,5 / 0,7 / 0,9 / 1,0; vị trí left/right/top/bottom/center). Có `labels.csv` | train / val / test |
| `10min_dataset` | 5.824 ảnh bình thường, mỗi camera 112 ảnh chụp cách nhau 10 phút (07/12 13:28 đến 08/12 07:50, gồm cả ngày lẫn đêm) | thêm ảnh bình thường cho tập train |

Ảnh bị che là ảnh bình thường của cùng khung hình được dán thêm một khối màu phẳng. Vì vậy **phải chia theo địa điểm (`location`)**, không chia ngẫu nhiên từng ảnh.
Có 3 địa điểm có 2 camera, nên chia theo camera vẫn bị trùng cảnh giữa train và test.

| Tập | Ảnh | Địa điểm | Camera |
|---|---|---|---|
| train | 1.400 (+3.920 ảnh bình thường từ `10min_dataset`, chỉ lấy từ địa điểm train) | 34 | 35 |
| val | 280 | 7 | 7 |
| test | 400 | 8 | 10 |

Dữ liệu không được nộp kèm (thư mục `data/` nằm trong `.gitignore`). Giải nén hai file vào `data/`:
```
data/test_dataset/{<cam_id>/*.jpg, labels.csv}
data/10min_dataset/<cam_id>/*.jpg
```

## Kết quả

### Độ chính xác trên tập test (400 ảnh, 8 địa điểm chưa thấy khi huấn luyện)

Số đo của bản float và INT8 là kết quả **chạy thật trên Galaxy S25 (SM8750)** qua AI Hub (inference job), không phải chạy trên PC.

| Model | Độ chính xác | Báo nhầm trên ảnh bình thường | Recall ở tỉ lệ che 0,3 | Sai số tỉ lệ che (MAE) |
|---|---|---|---|---|
| Baseline CPU (luật + logistic regression, không dùng NN) | 100% | 0% | 100% | không có |
| TamperNet FP32, NPU (job `jgdjq97kg`) | 100% | 0% | 100% | 0,0073 |
| TamperNet INT8 W8A8, NPU (job `jp2296r4p`) | 100% | 0% | 100% | 0,0082 |

Tập test gốc **quá dễ**: vật che là khối màu phẳng, nên luật thống kê đơn giản cũng đạt 100%.
Do đó nhóm làm thêm một **tập stress**: lấy 200 ảnh bình thường của địa điểm test, che bằng các loại vật che mà model chưa thấy khi huấn luyện, và đo recall:

| Loại vật che | Baseline CPU | TamperNet FP32 | TamperNet INT8 |
|---|---|---|---|
| khối tối phẳng (giống dữ liệu) | 1,00 | 1,00 | 1,00 |
| nhiễu (có trong tăng cường dữ liệu) | 0,00 | 1,00 | 1,00 |
| khối sáng phẳng (chưa thấy) | 0,92 | 1,00 | 0,98 |
| chuyển màu gradient (chưa thấy) | 0,51 | 0,86 | 0,59 |
| làm mờ một vùng (chưa thấy) | 0,07 | 0,94 | 0,23 |
| vân tối (chưa thấy) | 0,00 | 0,16 | 0,08 |
| dán mảnh ảnh khác (chưa thấy) | 0,00 | 0,00 | 0,00 |
| báo nhầm trên ảnh bình thường | 0,00 | 0,00 | 0,00 |

Nguồn: `results_eval_float.json`, `results_stress_int8.json`. Cột INT8 là model QDQ do AI Hub tạo ra, chạy bằng onnxruntime trên CPU.

Nhận xét:
- Model tổng quát hóa tốt hơn baseline ở các vật che có kết cấu (nhiễu, mờ, gradient), nhưng vẫn chưa bắt được vật che "trông giống cảnh thật" (dán mảnh ảnh khác).
- **Lượng tử INT8 giữ nguyên độ chính xác trên phân phối dữ liệu thật, nhưng làm giảm mạnh khả năng tổng quát hóa** (làm mờ: 0,94 xuống 0,23). Đây là cái giá của INT8 cần nói rõ khi trình bày.

### Nhánh 2: so với ảnh tham chiếu (bắt thêm vật che mà nhánh 1 bỏ sót)

Cách đo: ngân hàng của mỗi camera lấy từ `10min_dataset`, **bỏ các ảnh chụp trong vòng ±10 phút quanh ảnh đang kiểm tra** (vì ảnh test nằm trong chính tập đó). Ngưỡng chọn trên tập val sao cho báo nhầm 1%. Tập test là 8 địa điểm chưa thấy khi huấn luyện.
Cột "mảnh dán" là mảnh cắt từ ảnh khác (camera khác, hoặc cùng camera nhưng cảnh khác vị trí) dán lên 30 đến 100% khung hình.

Mô phỏng bằng onnxruntime trên PC, model INT8 do AI Hub tạo ra (`results_ref_int8.json`):

| Vật che (tỉ lệ che 30 đến 100%) | Nhánh 1 INT8 | Nhánh 2 INT8 (ngân hàng cả ngày) |
|---|---|---|
| ảnh bị che của dataset | 1,00 | 1,00 |
| làm mờ một vùng | 0,23 | 0,93 |
| vân tối | 0,08 | 1,00 |
| gradient | 0,59 | 0,99 |
| mảnh dán từ **camera khác** | 0,00 | **0,995** |
| mảnh dán từ **chính camera đó** | 0,00 | 0,29 |
| báo nhầm trên ảnh bình thường | 0,00 | 0,00 |

Kết quả đo **thật trên Galaxy S25** (inference job `jp8lww0og` cho INT8, `jpej44285` cho FP32): 400 ảnh của 10 camera test, mỗi camera có ngân hàng 16 khung chọn đều trong ngày, đặc trưng do NPU tính, so khớp bằng cùng thuật toán với app, ngưỡng cố định 0,70 (`results_ref_device_e2e.json`):

| | INT8 | FP32 |
|---|---|---|
| báo nhầm trên ảnh bình thường (1 trên 60 ảnh) | 1,7% | 1,7% |
| ảnh bị che của dataset | recall 1,00 | 1,00 |
| mảnh dán từ camera khác | recall 0,98 | 0,98 |
| mảnh dán từ chính camera đó | recall 0,32 | 0,32 |

- Lượng tử INT8 gần như không làm hỏng nhánh 2 (recall chênh nhau không đáng kể).
- Ngân hàng chỉ 16 khung nên khoảng cách bình thường cao hơn lúc mô phỏng bằng ngân hàng đầy (điểm lớn nhất của ảnh bình thường là 0,75). Báo nhầm 1,7% ở mức từng khung hình là chấp nhận được vì bộ làm mượt `Debounce` chỉ báo động khi 6 trên 10 lần kiểm tra liên tiếp bị che.
- **Chưa bắt được:** mảnh dán là ảnh của **chính cảnh đó** (recall 0,3). Với ảnh tĩnh như vậy, đặc trưng nhìn gần giống cảnh bình thường. Cách có khả năng bắt được là thêm tín hiệu theo thời gian (một vùng hoàn toàn không thay đổi trong khi phần còn lại có nhiễu và người đi lại), cần video thật để thử.
- Chưa đo riêng độ chính xác của **cả hệ thống hai nhánh** (hợp của hai nhánh). Vì báo động khi một trong hai nhánh báo, recall của hệ thống không thấp hơn recall của từng nhánh, nhưng tỉ lệ báo nhầm có thể cao hơn từng nhánh một chút. Khi chưa học cảnh, hệ thống chỉ còn nhánh 1.

### Tốc độ và kích thước trên Galaxy S25 (SM8750)

| Cấu hình | Thời gian suy luận | Bộ nhớ đỉnh | Kích thước model | Job profile |
|---|---|---|---|---|
| FP32, CPU | 2,53 ms | | 9,51 MB | `j5qjro44g` |
| FP32, GPU | 1,87 ms | | 9,51 MB | `jgjj244eg` |
| FP32, NPU | 0,327 ms | 35,1 MB | 9,51 MB | `jgdjqj2eg` |
| INT8, CPU | 0,974 ms | | 2,87 MB | `jgz1jkkxp` |
| **INT8, NPU** | **0,242 ms** | 32,7 MB | **2,87 MB** | `jprz2kz75` |

Nhánh 2 (RefNet), cùng thiết bị:

| Cấu hình | Thời gian | Bộ nhớ đỉnh | Kích thước | Số lớp trên NPU | Job profile |
|---|---|---|---|---|---|
| FP32, NPU | 0,314 ms | 27,8 MB | 2,16 MB | 55 | `jg9693vlg` |
| **INT8, NPU** | **0,234 ms** | 28,4 MB | **0,78 MB** | 57 | `jgdj7rweg` |

Phần so khớp (CPU) chạy bằng `RefMatcher.java`, khoảng 4 ms mỗi khung với ngân hàng 20 ảnh trên Mac (số trên điện thoại cần đo thêm).
Hai nhánh cộng lại khoảng 0,48 ms trên NPU mỗi khung hình.

- NPU INT8 nhanh hơn CPU FP32 **10,5 lần** và nhanh hơn NPU FP32 1,35 lần. File model nhỏ hơn 3,3 lần.
- Toàn bộ 76 lớp của bản INT8 (74 lớp của bản FP32) chạy trên NPU, không lớp nào phải rơi về CPU.
- Thời gian **cả vòng** (lấy khung hình, xoay, resize, NPU, làm mượt) do app tự đo và hiện trên màn hình (`vòng ... ms`). Nhóm cần điền số đo này sau khi chạy trên điện thoại thật.
  Dự đoán: phần chậm nhất là tiền xử lý Bitmap trên CPU (`createScaledBitmap` + vòng `getPixels`), không phải NPU.

Toàn bộ mã job AI Hub nằm trong `artifacts/hub_jobs_float.json`, `artifacts/hub_jobs_int8.json`, `artifacts/hub_jobs_cpu_gpu.json` và `results_device.json`.

| Bước | Job |
|---|---|
| compile FP32 → TFLite | `jgdjqjzeg` |
| quantize W8A8 (`--range_scheme min_max`) | `jp2298qrp` |
| compile INT8 → TFLite | `jg96yv6wg` |
| nhánh 2: quantize W8A8 `min_max` / compile FP32 / compile INT8 | `jgoje17d5` / `jpvjz1ymp` / `jp0ne1n65` |

## Phải sửa gì để chạy được trên NPU và để INT8 không sập

1. **Shape cố định, không int64, chuẩn hóa nằm trong model.** Xuất ONNX opset 17, đầu vào `1×3×224×224`. App chỉ cần chia cho 255.
2. **MobileNetV3-small → MobileNetV2.** Bản MobileNetV3 (Hardswish + SE) sau khi lượng tử INT8 trên AI Hub luôn trả về "không che" (độ chính xác 50%). MobileNetV2 chỉ dùng ReLU6, dễ lượng tử hơn.
3. **Bỏ Slice/Concat ở cuối model.** Ban đầu model tính `concat(sigmoid(logit), tỉ_lệ)`. AI Hub gán thang lượng tử 2,5e-7 cho phép Concat cuối, nên mọi đầu ra đều thành 0. Bản cuối chỉ dùng một phép `Sigmoid` trên vector 2 phần tử, về mặt toán vẫn tương đương.
4. **`--range_scheme min_max` thay cho mặc định.** Với 8-bit, AI Hub mặc định dùng `mse_minimizer`, cắt bỏ phần đuôi của phân phối.
   Logit lớp cuối có hai đỉnh (khoảng −16 cho ảnh bình thường và +10 cho ảnh bị che). `mse_minimizer` chọn khoảng `[−15,9; 0]` và cắt mất toàn bộ đỉnh dương, nên INT8 luôn ra "không che".
   Với `min_max`, khoảng thành `[−20,2; 13,7]` và độ chính xác về lại 100%.
   Cách tìm ra lỗi này: chạy model QDQ của AI Hub bằng onnxruntime và in giá trị trước và sau QuantizeLinear của lớp cuối (`src/check_hub_qdq.py`).
   Bài học: luôn kiểm tra model QDQ trên CPU (vài giây) trước khi compile và chạy trên thiết bị (vài phút).

Các bản thử nghiệm thất bại được giữ lại trong `artifacts/v1_logit_output/`, `v2_mnv3_prob_output/`, `v3_mnv2_concat_output/` để đối chiếu.

## Cấu trúc thư mục

```
capstone_tamper.ipynb     notebook chạy lại toàn bộ quy trình (gọi các script trong src/)
src/
  data.py                 đọc labels.csv, chia theo địa điểm, cache ảnh 224×224, ảnh bình thường từ 10min_dataset
  baseline_cpu.py         baseline không dùng NN
  occluders.py            tạo vật che tổng hợp (để tăng cường dữ liệu và làm tập stress)
  model.py                TamperNet (MobileNetV2 / MobileNetV3-small)
  train.py                huấn luyện
  evaluate.py             so baseline với các bản CNN trên tập test và tập stress (float, PC)
  export_onnx.py          xuất ONNX cho NPU
  local_quant_check.py    INT8 cục bộ bằng onnxruntime
  hub_float.py            AI Hub: compile + profile FP32
  hub_quant.py            AI Hub: quantize W8A8 min_max + compile + profile INT8
  check_hub_qdq.py        tải model QDQ của AI Hub, kiểm tra khoảng lượng tử và độ chính xác trên CPU
  hub_infer.py            AI Hub: suy luận 400 ảnh test trên Galaxy S25, float và INT8
  hub_cpu_profile.py      AI Hub: profile cùng model trên CPU và GPU
  stress_int8.py          so float và INT8 trên tập stress
  show_predictions.py     vẽ lưới ảnh kèm dự đoán vào figures/
  reference_compare.py    thử nghiệm đầu tiên của nhánh 2 (đặc trưng ImageNet, lưới 7×7)
  reference_patch.py      so lưới 7×7 với 14×14 trên vật che dạng mảnh dán
  export_ref_onnx.py      nhánh 2: xuất RefNet ra ONNX
  hub_ref.py              nhánh 2: AI Hub quantize + compile + profile
  ref_eval.py             nhánh 2: đánh giá bằng ONNX (float hoặc QDQ INT8)
  hub_ref_infer.py        nhánh 2: suy luận 400 ảnh trên Galaxy S25 rồi so khớp
android/                  app Android (Java, TFLite + QNN delegate, CameraX)
results_*.json            số đo
```

## Cài đặt và chạy lại

### Phần Python (macOS hoặc Linux)

```bash
pip install torch torchvision onnx onnxruntime qai-hub scikit-learn pillow numpy nbformat
qai-hub configure --api_token <TOKEN>      # token lưu ở ~/.qai_hub, không ghi vào mã

python3 src/baseline_cpu.py
python3 src/train.py --name v3_mnv2 --arch mnv2 --aug --extra --kinds solid_dark,noise --p_syn 0.3 --lr 5e-4 --epochs 10
python3 src/evaluate.py
python3 src/export_onnx.py
python3 src/local_quant_check.py
python3 src/hub_float.py
python3 src/hub_quant.py
python3 src/check_hub_qdq.py $(python3 -c "import json;print(json.load(open('artifacts/hub_jobs_int8.json'))['quantize'])")
python3 src/hub_infer.py
python3 src/hub_cpu_profile.py
python3 src/stress_int8.py
```
Hoặc mở `capstone_tamper.ipynb` và chạy lần lượt. Huấn luyện mất khoảng 7 phút trên Apple M5 Pro (MPS).

`capstone_tamper.ipynb` được commit **kèm output** của một lần chạy lại toàn bộ từ đầu (15 cell code, không lỗi, khoảng 1 giờ 30 phút, phần lớn là chờ AI Hub).
Lần chạy lại tạo job AI Hub mới, nên mã job trong output khác với mã job trong các bảng của README (README dùng lần chạy đầu).
Con số thì giống nhau: độ chính xác, báo nhầm, recall và sai số tỉ lệ che trùng khớp hoàn toàn; thời gian suy luận chênh vài micro giây (ví dụ INT8 nhánh 1: 242 µs và 240 µs).
Output đã được làm sạch bằng `src/clean_notebook.py` (bỏ thanh tiến trình, đường dẫn cá nhân, tên camera nếu có).

### App Android (điện thoại SM8750)

1. Đặt bốn model vào `android/app/src/main/assets/models/` (đã có sẵn trong repo này):
   `tampernet_int8.tflite`, `tampernet_float.tflite`, `refnet_int8.tflite`, `refnet_float.tflite`.
   Tải lại bằng `hub.get_job("<compile job>").get_target_model().download(...)`, hoặc chạy lại `hub_float.py`, `hub_quant.py`, `hub_ref.py`.
2. Mở thư mục `android/` bằng Android Studio (AGP 8.7, JDK 17), rồi Run lên máy SM8750 (Galaxy S25, Hexagon V79).
3. Cấp quyền camera, hướng camera vào cảnh cần giám sát, giữ yên, rồi bấm **Học cảnh** và chờ khoảng 24 giây (thanh trạng thái hiện "Đang học cảnh…").
4. Sau khi học xong, thử che ống kính:
   - Bình thường: nền xanh, "Bình thường".
   - Một vài khung bị che: nền vàng, "Nghi bị che…".
   - Che liên tục khoảng 1,2 giây (6 trên 10 lần kiểm tra, mỗi lần cách 200 ms): nền đỏ, "⚠ CAMERA BỊ CHE", có tiếng bíp, và ảnh được lưu vào `Android/data/vn.edgeai.tamper/files/alarms/`.
   - Thử che bằng vật có hoa văn (tờ báo, ảnh in của một cảnh khác). Nhánh 1 thường bỏ sót, nhánh 2 bắt được.
   - Trước khi bấm **Học cảnh**, chỉ có nhánh 1 hoạt động.
5. Nút **Model** chuyển giữa INT8 và FP32 (và xóa ngân hàng, cần học cảnh lại). Nút **Ảnh trong máy** dùng để thử ảnh trong `test_dataset` đã chép sang điện thoại.
   Màn hình hiện p(che) và tỉ lệ che ước lượng của nhánh 1, điểm so tham chiếu của nhánh 2, thời gian NPU của từng nhánh, thời gian tiền xử lý, thời gian so khớp CPU, thời gian cả vòng và số lần kiểm tra mỗi giây.

> Lưu ý: app **chưa được build** trên máy phát triển (chưa cài Android SDK) và chưa chạy trên điện thoại thật. Số đo trên thiết bị ở trên lấy từ AI Hub (Galaxy S25 trên đám mây).

## Slide và video

- `slides/tamper_guard.pptx`: 11 slide theo khung COLE của khóa (nền lấy từ deck Buổi 4), có ghi chú thuyết trình cho từng slide (khoảng 7 phút). Tạo bằng `cd slides && npm install && node build_deck.js`. Slide 1 chưa ghi tên nhóm, cần điền.
- `src/make_demo_video.py`: tạo video **mô phỏng trên PC** (`video/demo_simulation.mp4`, khoảng 49 giây). Video chạy đúng logic của app (học cảnh 24 khung, hai nhánh, hợp bằng HOẶC, làm mượt 6/10 và 2/10) với hai model INT8 do AI Hub tạo, chạy onnxruntime trên CPU.
  Đây **không phải video quay trên điện thoại**, và đề bài yêu cầu quay thiết bị đang chạy. Video này chỉ để dự phòng và để tập kịch bản. Đoạn khung hình được chọn là đoạn ánh sáng ổn định nhất của một camera test, và vật che do mã tạo ra. Video chứa khung hình camera thật nên không được commit.

## Phần nào lấy từ mã nguồn mẫu, phần nào nhóm tự viết

| Phần | Nguồn |
|---|---|
| `android/.../Npu.java` | lấy nguyên từ app Android Buổi 6 (`Qualcomm_CV_App/android`), chỉ đổi package |
| `android/build.gradle`, `settings.gradle`, cấu hình TFLite + QNN delegate trong `app/build.gradle` | dựa theo Buổi 6. Nhóm sửa: chỉ giữ Skel V79, thêm CameraX |
| `MainActivity.java` | nhóm tự viết. Cách kiểm chip và mở ảnh dựa theo MainActivity Buổi 6 |
| `TamperNet.java`, `RefNet.java`, `RefMatcher.java`, `Debounce.java`, layout | nhóm tự viết. `RefMatcher.java` đã được kiểm tra: điểm trùng với `src/ref_eval.py` đến 4 chữ số thập phân |
| MobileNetV2 pretrained ImageNet | torchvision |
| Toàn bộ `src/*.py`, notebook, dữ liệu stress, cách chia tập | nhóm tự viết |

## Giới hạn và hướng làm tiếp

- Dữ liệu che là khối màu phẳng nhân tạo. Cần quay video che thật (tay, băng dính, xịt sơn, xoay camera) để đánh giá đúng. Vật che dạng "mảnh dán" và các loại che lạ trong báo cáo này cũng là tạo bằng mã, chưa phải che thật.
- Nhánh 1 không bắt được vật che trông giống cảnh thật. Thử thêm mảnh dán vào huấn luyện (bản `aug`) làm recall tăng nhưng báo nhầm lên 18%, nên không dùng. Nhánh 2 giải quyết phần lớn trường hợp này.
- Cả hai nhánh chưa bắt được ảnh **của chính cảnh đó** dán lên ống kính (recall khoảng 0,3). Hướng làm tiếp: thêm tín hiệu theo thời gian (vùng đứng yên hoàn toàn trong khi phần còn lại có nhiễu).
- INT8 của nhánh 1 mất khả năng tổng quát hóa với vật che lạ (làm mờ: 0,94 xuống 0,23). Có thể thử `--lite_mp`, QAT, hoặc dựa nhiều hơn vào nhánh 2 (gần như không mất gì khi lượng tử).
- Ngưỡng nhánh 2 (0,70) chọn trên 7 địa điểm val, chưa kiểm chứng trên camera điện thoại. Cần chỉnh lại sau khi thử thực tế.
- Nhánh 2 giả định camera cố định. Camera được di chuyển có chủ ý sẽ báo động cho tới khi bấm **Học cảnh** lại.
