// Tạo slide capstone theo khung của khóa (nền COLE lấy từ deck Buổi 4). Chạy: node build_deck.js
const pptxgen = require("pptxgenjs");
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5, giống deck của khóa
pres.title = "Tamper Guard · Capstone Buổi 8";

const BG_TITLE = "assets/bg_title.jpeg", BG_CONTENT = "assets/bg_content.jpeg";
const C = { ink: "111827", body: "374151", mute: "5B6576", orange: "FF5600", navy: "113D8A", blue: "2563EB",
            pale: "EEF4FF", line: "C9D7F2", gold: "FFD966", green: "15803D", red: "B91C1C", white: "FFFFFF" };
const F = "Arial";
let n = 0;

function content(title, footer) {
  const s = pres.addSlide();
  n += 1;
  s.background = { path: BG_CONTENT };
  s.addText(title, { x: 0.44, y: 0, w: 12.4, h: 0.87, fontFace: F, fontSize: 30, color: C.white, valign: "middle", margin: 0 });
  s.addText(`${footer} · ${String(n).padStart(2, "0")}`, { x: 3.61, y: 7.06, w: 9.43, h: 0.24, fontFace: F, fontSize: 11, color: C.mute, align: "right", margin: 0 });
  return s;
}
const card = (s, x, y, w, h, fill = C.pale) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: C.line, width: 0.75 } });
const banner = (s, label, text) => {
  const y = 5.95; // phía trên logo COLE ở góc dưới trái
  s.addShape(pres.shapes.RECTANGLE, { x: 0.67, y, w: 12.0, h: 0.62, fill: { color: C.navy }, line: { color: C.navy, width: 0 } });
  s.addText(label, { x: 0.92, y, w: 1.7, h: 0.62, fontFace: "Courier New", fontSize: 15, color: C.gold, valign: "middle", margin: 0 });
  s.addText(text, { x: 2.55, y, w: 10.0, h: 0.62, fontFace: F, fontSize: 17, color: C.white, valign: "middle", margin: 0 });
};
const bullets = (items, o = {}) => items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6, ...o } }));

// ---------- 1. Tiêu đề ----------
{
  const s = pres.addSlide(); n += 1;
  s.background = { path: BG_TITLE };
  s.addText("CAPSTONE · BUỔI 8 · MỨC 3", { x: 3.5, y: 2.73, w: 6.33, h: 0.32, fontFace: F, fontSize: 15, color: "D6E3FA", align: "center", margin: 0 });
  s.addText("TAMPER GUARD", { x: 0.94, y: 3.2, w: 11.44, h: 0.95, fontFace: F, fontSize: 56, bold: true, color: C.white, align: "center", margin: 0 });
  s.addText("Phát hiện camera bị che, chạy trên NPU Snapdragon 8 Elite (SM8750)", { x: 0.94, y: 4.38, w: 11.44, h: 0.45, fontFace: F, fontSize: 22, color: "D6E3FA", align: "center", margin: 0 });
  s.addText("Hà Nội, tháng 12/2026", { x: 0.94, y: 5.69, w: 11.44, h: 0.57, fontFace: F, fontSize: 24, color: C.white, align: "center", margin: 0 });
  s.addNotes("(20 giây) Chào cả lớp. Em làm bài toán phát hiện camera an ninh bị che, chạy hoàn toàn trên NPU của Galaxy S25. Mức độ em chọn là mức 3: tự có dữ liệu, tự huấn luyện, tự đi hết quy trình tới ứng dụng Android.");
}

// ---------- 2. Bài toán ----------
{
  const s = content("Bài toán: camera bị che thì không còn giám sát", "Bài toán · Vì sao trên thiết bị");
  s.addText("Camera ở ATM, phòng giao dịch, kho, cảng có thể bị che bằng tay, băng dính, vật chắn. App nhận khung hình và trả lời: camera có bị che không, che bao nhiêu phần trăm, rồi báo động.",
    { x: 0.67, y: 1.2, w: 12.0, h: 0.95, fontFace: F, fontSize: 18, color: C.body, valign: "top", margin: 0 });
  const items = [
    ["01", "Mất mạng vẫn chạy", "Cắt mạng hay phá Wi-Fi cũng là cách phá camera. Model nằm trên máy nên vẫn báo động."],
    ["02", "Không gửi video ra ngoài", "Chỉ gửi cảnh báo, không gửi luồng hình. Tiết kiệm băng thông và giữ riêng tư."],
    ["03", "Nhanh và rẻ", "0,24 ms trên NPU cho mỗi khung hình, nên tốc độ kiểm tra chỉ bị giới hạn bởi camera."],
  ];
  items.forEach(([k, h, t], i) => {
    const x = 0.67 + i * 4.05;
    card(s, x, 2.35, 3.9, 3.3, C.white);
    s.addText(k, { x: x + 0.25, y: 2.55, w: 1.2, h: 0.4, fontFace: "Courier New", fontSize: 17, color: C.orange, margin: 0 });
    s.addText(h, { x: x + 0.25, y: 2.95, w: 3.4, h: 0.8, fontFace: F, fontSize: 22, bold: true, color: C.ink, valign: "top", margin: 0 });
    s.addText(t, { x: x + 0.25, y: 3.85, w: 3.4, h: 1.7, fontFace: F, fontSize: 17, color: C.body, valign: "top", margin: 0 });
  });
  banner(s, "ĐẦU RA", "xác suất bị che · tỉ lệ diện tích bị che · báo động sau khi làm mượt theo thời gian", 6.2);
  s.addNotes("(45 giây) Vì sao chạy trên thiết bị: ba lý do trên slide. Nhấn mạnh lý do thứ nhất: kẻ phá camera thường cắt mạng trước. Đầu ra của app gồm xác suất bị che và tỉ lệ che.");
}

// ---------- 3. Sơ đồ hệ thống ----------
{
  const s = content("Hệ thống: hai model trên NPU bổ sung cho nhau", "Sơ đồ hệ thống");
  const box = (x, y, w, h, fill, lines, fc = C.ink) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill === C.white ? C.line : fill, width: 1 } });
    s.addText(lines, { x: x + 0.1, y, w: w - 0.2, h, fontFace: F, fontSize: 14, color: fc, align: "center", valign: "middle", margin: 0 });
  };
  const arrow = (x1, y1, x2, y2) => s.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: C.mute, width: 1.75, endArrowType: "triangle" } });
  box(0.55, 3.0, 1.6, 1.15, C.white, [{ text: "Camera", options: { bold: true, breakLine: true } }, { text: "CameraX" }]);
  box(2.55, 3.0, 1.9, 1.15, C.white, [{ text: "Tiền xử lý", options: { bold: true, breakLine: true } }, { text: "224×224, RGB 0..1" }, { text: "(CPU, một lần)" }]);
  box(4.95, 1.55, 3.55, 1.75, C.navy, [{ text: "Nhánh 1 · TamperNet", options: { bold: true, breakLine: true, fontSize: 17 } }, { text: "MobileNetV2 INT8 trên NPU", options: { breakLine: true } }, { text: "p(bị che) và tỉ lệ che", options: { color: C.gold } }], C.white);
  box(4.95, 3.85, 3.55, 1.95, C.blue, [{ text: "Nhánh 2 · RefNet", options: { bold: true, breakLine: true, fontSize: 17 } }, { text: "MobileNetV2 INT8 trên NPU", options: { breakLine: true } }, { text: "so lưới 14×14 với ảnh tham chiếu của chính camera (CPU)", options: { breakLine: true } }, { text: "điểm bất thường", options: { color: C.gold } }], C.white);
  box(9.0, 2.95, 1.9, 1.25, C.white, [{ text: "HOẶC", options: { bold: true, breakLine: true } }, { text: "làm mượt" }, { text: "6/10 khung" }]);
  box(11.3, 2.95, 1.5, 1.25, C.orange, [{ text: "Cảnh báo", options: { bold: true, breakLine: true } }, { text: "bíp, lưu ảnh" }], C.white);
  arrow(2.15, 3.575, 2.55, 3.575); arrow(4.45, 3.575, 4.95, 2.45); arrow(4.45, 3.575, 4.95, 4.8);
  arrow(8.5, 2.45, 9.0, 3.4); arrow(8.5, 4.8, 9.0, 3.8); arrow(10.9, 3.575, 11.3, 3.575);
  s.addText([{ text: "Vì sao cần hai nhánh: ", options: { bold: true } }, { text: "một khung hình riêng lẻ không cho biết cảnh này đúng ra phải trông thế nào, nên nhánh 1 bỏ sót vật che trông giống cảnh thật. Nhánh 2 học cảnh trong 24 giây rồi so sánh." }],
    { x: 0.67, y: 6.0, w: 12.0, h: 0.85, fontFace: F, fontSize: 16, color: C.body, valign: "top", margin: 0 });
  s.addNotes("(60 giây) Đi theo sơ đồ từ trái sang phải. Tiền xử lý một lần, dùng chung cho hai nhánh. Nhánh 1 là bộ phân loại. Nhánh 2 so sánh với ảnh tham chiếu của chính camera, ảnh này app học trong 24 giây khi bấm Học cảnh. Hợp hai nhánh bằng HOẶC, rồi làm mượt để một người đi ngang ống kính không gây báo động.");
}

// ---------- 4. Dữ liệu ----------
{
  const s = content("Dữ liệu: chia theo địa điểm, và tập test gốc quá dễ", "Dữ liệu · Đánh giá");
  const stat = (x, big, label) => {
    card(s, x, 1.2, 2.9, 1.85, C.white);
    s.addText(big, { x: x + 0.1, y: 1.25, w: 2.7, h: 0.85, fontFace: F, fontSize: 38, bold: true, color: C.blue, align: "center", valign: "middle", margin: 0 });
    s.addText(label, { x: x + 0.15, y: 2.1, w: 2.6, h: 0.9, fontFace: F, fontSize: 12.5, color: C.body, align: "center", valign: "top", margin: 0 });
  };
  stat(0.67, "2.080", "ảnh có nhãn, 52 camera, 49 địa điểm");
  stat(3.77, "5.824", "ảnh bình thường thêm, mỗi camera 112 ảnh chụp cách nhau 10 phút");
  stat(6.87, "34 / 7 / 8", "địa điểm train, val, test (chia theo địa điểm)");
  stat(9.97, "100%", "độ chính xác của luật CPU không dùng NN trên tập test");
  s.addText(bullets([
    "Ảnh bị che là ảnh bình thường cùng khung hình bị dán một khối màu phẳng (che 30 đến 100%). Chia ngẫu nhiên từng ảnh sẽ làm cảnh test lọt vào lúc train, nên chia theo địa điểm.",
    "Vật che phẳng quá dễ: một luật thống kê đơn giản trên CPU đã đạt 100%. Vì vậy mình tự tạo tập stress từ ảnh bình thường của địa điểm test: nhiễu, mờ, gradient, vân tối, mảnh dán từ ảnh khác.",
    "Model được huấn luyện với khối tối phẳng và nhiễu. Mờ, gradient, vân tối, mảnh dán là loại chưa thấy khi huấn luyện.",
  ], { fontFace: F, fontSize: 16, color: C.body }), { x: 0.67, y: 3.3, w: 12.0, h: 2.5, valign: "top", margin: 0 });
  banner(s, "LƯU Ý", "con số 100% trên tập test không chứng minh model tốt, tập stress mới là thước đo", 6.2);
  s.addNotes("(45 giây) Dữ liệu: 2080 ảnh có nhãn và thêm 5824 ảnh bình thường. Chia theo địa điểm. Điểm quan trọng: tập test gốc quá dễ, luật CPU đơn giản cũng đạt 100%. Vì vậy em tự tạo tập stress để đo khả năng tổng quát hóa.");
}

// ---------- 5. Chuẩn bị và biên dịch cho NPU ----------
{
  const s = content("Chuẩn bị cho NPU: INT8 trên AI Hub sập, ba nguyên nhân", "Compile · Lượng tử");
  const head = (t) => ({ text: t, options: { bold: true, color: C.white, fill: { color: C.navy }, fontFace: F, fontSize: 15 } });
  const cell = (t, o = {}) => ({ text: t, options: { fontFace: F, fontSize: 14, color: C.body, valign: "middle", ...o } });
  s.addTable([
    [head("Triệu chứng"), head("Nguyên nhân"), head("Cách sửa")],
    [cell("INT8 luôn ra \"không che\" (50%)", { bold: true, color: C.ink }), cell("Nghi ngờ ban đầu: MobileNetV3 (Hardswish + SE) nhạy với lượng tử"), cell("Thử MobileNetV2 (ReLU6). Nguyên nhân chính chỉ lộ ra ở dòng 3")],
    [cell("Mọi đầu ra INT8 bằng 0", { bold: true, color: C.ink }), cell("Phép Concat cuối bị gán thang lượng tử 2,5e-7"), cell("Bỏ Slice và Concat, một phép Sigmoid duy nhất")],
    [cell("INT8 vẫn ra \"không che\"", { bold: true, color: C.ink }), cell("Mặc định mse_minimizer cắt mất đỉnh logit dương (khoảng −15,9 đến 0)"), cell("--range_scheme min_max (khoảng −20,2 đến 13,7), độ chính xác về 100%")],
  ], { x: 0.67, y: 1.2, w: 12.0, colW: [3.3, 4.6, 4.1], rowH: [0.45, 0.85, 0.85, 1.0], border: { type: "solid", pt: 0.75, color: C.line }, fill: { color: C.white }, margin: [0.05, 0.12, 0.05, 0.12] });
  s.addText(bullets([
    "ONNX: shape cố định 1×3×224×224, không int64, chuẩn hóa ImageNet nằm trong model, app chỉ chia cho 255.",
    "Cách tìm lỗi: tải model QDQ do AI Hub tạo ra, chạy bằng onnxruntime trên CPU và in thang lượng tử lớp cuối. Mất vài giây, trong khi compile và chạy trên thiết bị mất vài phút.",
  ], { fontFace: F, fontSize: 15, color: C.body }), { x: 0.67, y: 4.5, w: 12.0, h: 1.35, valign: "top", margin: 0 });
  banner(s, "BÀI HỌC", "luôn kiểm tra model QDQ trên CPU trước khi compile lên thiết bị", 6.25);
  s.addNotes("(60 giây) Đây là phần khó nhất. INT8 sập nhiều lần với ba nguyên nhân chồng lên nhau. Ban đầu em nghi MobileNetV3 và đổi sang MobileNetV2, nhưng nguyên nhân chính là lần cuối: chế độ chọn khoảng mặc định cắt mất toàn bộ logit dương của lớp cuối. Cách em tìm ra: chạy model QDQ trên CPU và in thang lượng tử. Bài học: kiểm tra QDQ trên CPU trước khi compile.");
}

// ---------- 6. Lượng tử: mất bao nhiêu ----------
{
  const s = content("Lượng tử INT8: giữ độ chính xác, mất khả năng tổng quát", "Lượng tử · Nhánh 1");
  s.addChart(pres.charts.BAR, [
    { name: "FP32", labels: ["làm mờ", "gradient", "khối sáng", "vân tối"], values: [0.94, 0.86, 1.0, 0.155] },
    { name: "INT8", labels: ["làm mờ", "gradient", "khối sáng", "vân tối"], values: [0.225, 0.585, 0.98, 0.08] },
  ], { x: 0.55, y: 1.1, w: 7.4, h: 4.7, barDir: "col", barGrouping: "clustered", chartColors: [C.blue, C.orange],
       showTitle: true, title: "Recall trên vật che chưa thấy khi huấn luyện (nhánh 1)", titleFontFace: F, titleFontSize: 15, titleColor: C.ink,
       showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 12, dataLabelColor: C.ink,
       valAxisMaxVal: 1.1, valAxisMinVal: 0, valAxisLabelFontSize: 12, catAxisLabelFontSize: 13, valAxisLabelColor: C.mute, catAxisLabelColor: C.body,
       valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 13 });
  const rows = [["", "FP32", "INT8"], ["Độ chính xác (test, trên S25)", "100%", "100%"], ["Báo nhầm", "0%", "0%"], ["Sai số tỉ lệ che", "0,0073", "0,0082"], ["Kích thước", "9,5 MB", "2,9 MB"]];
  s.addTable(rows.map((r, i) => r.map((t, j) => ({ text: t, options: { fontFace: F, fontSize: 14, bold: i === 0 || j === 0 && false, color: i === 0 ? C.white : C.body,
    fill: { color: i === 0 ? C.navy : C.white }, align: j === 0 ? "left" : "center", valign: "middle" } }))),
    { x: 8.2, y: 1.3, w: 4.6, colW: [2.2, 1.2, 1.2], rowH: 0.5, border: { type: "solid", pt: 0.75, color: C.line }, margin: [0.03, 0.1, 0.03, 0.1] });
  s.addText(bullets([
    "Cách lượng tử: W8A8, hiệu chuẩn bằng 200 ảnh train (100 bình thường, 100 bị che, xáo trộn), min_max.",
    "Trên dữ liệu giống lúc huấn luyện: không mất gì. Trên vật che lạ: mờ tụt từ 0,94 xuống 0,23.",
  ], { fontFace: F, fontSize: 14, color: C.body }), { x: 8.2, y: 4.0, w: 4.6, h: 1.85, valign: "top", margin: 0 });
  banner(s, "KẾT LUẬN", "INT8 nhỏ gấp 3,3 lần nhưng nhánh 1 cần nhánh 2 để bù khả năng tổng quát", 6.25);
  s.addNotes("(45 giây) Lượng tử giữ nguyên độ chính xác trên dữ liệu giống lúc huấn luyện, đo thật trên S25: 100 phần trăm, 0 báo nhầm. Nhưng với vật che lạ, INT8 yếu hơn rõ: mờ tụt từ 0,94 xuống 0,23. Đây là cái giá của INT8 và là lý do em thêm nhánh 2.");
}

// ---------- 7. Số đo trên thiết bị ----------
{
  const s = content("Số đo trên Galaxy S25: NPU INT8 nhanh gấp 10 lần CPU FP32", "Số đo trên thiết bị");
  s.addChart(pres.charts.BAR, [{ name: "ms", labels: ["FP32 · CPU", "FP32 · GPU", "INT8 · CPU", "FP32 · NPU", "INT8 · NPU"], values: [2.533, 1.871, 0.974, 0.327, 0.242] }],
    { x: 0.55, y: 1.1, w: 7.6, h: 4.7, barDir: "bar", chartColors: [C.blue], showTitle: true, title: "Thời gian suy luận nhánh 1 (ms, càng thấp càng tốt)", titleFontFace: F, titleFontSize: 15, titleColor: C.ink,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 13, dataLabelColor: C.ink, valAxisMaxVal: 3.2, valAxisMinVal: 0,
      catAxisOrientation: "maxMin", valAxisLabelFontSize: 12, catAxisLabelFontSize: 14, valAxisLabelColor: C.mute, catAxisLabelColor: C.body, valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false });
  const big = (y, v, l) => {
    card(s, 8.45, y, 4.35, 1.3, C.white);
    s.addText(v, { x: 8.55, y: y + 0.05, w: 1.9, h: 1.2, fontFace: F, fontSize: 32, bold: true, color: C.orange, valign: "middle", align: "center", margin: 0 });
    s.addText(l, { x: 10.5, y: y + 0.05, w: 2.2, h: 1.2, fontFace: F, fontSize: 13, color: C.body, valign: "middle", margin: 0 });
  };
  big(1.3, "10,5×", "NPU INT8 so với CPU FP32");
  big(2.75, "0,48 ms", "cả hai nhánh trên NPU (0,242 + 0,234)");
  big(4.2, "76/76", "lớp của nhánh 1 INT8 chạy trên NPU, không rơi về CPU");
  s.addText("Số đo từ AI Hub trên Galaxy S25 (SM8750). Mã job profile: FP32 NPU jgdjqj2eg · INT8 NPU jprz2kz75 · FP32 CPU j5qjro44g · FP32 GPU jgjj244eg · INT8 CPU jgz1jkkxp",
    { x: 0.67, y: 5.9, w: 12.0, h: 0.7, fontFace: F, fontSize: 12, color: C.mute, valign: "top", margin: 0 });
  s.addNotes("(45 giây) Số đo thật trên Galaxy S25 qua AI Hub. NPU INT8 mất 0,242 mili giây, nhanh gấp 10 lần CPU FP32. Cả hai nhánh cộng lại khoảng nửa mili giây. Mọi lớp đều chạy trên NPU. Mã job ghi ở dưới. Chưa có thời gian cả vòng trên điện thoại vì app chưa chạy trên máy thật.");
}

// ---------- 8. Nhánh 2 ----------
{
  const s = content("Nhánh 2: so với ảnh tham chiếu, bắt thứ nhánh 1 bỏ sót", "Nhánh 2 · Ảnh tham chiếu");
  const labels = ["làm mờ", "gradient", "vân tối", "mảnh dán camera khác", "mảnh dán cùng camera"];
  s.addChart(pres.charts.BAR, [
    { name: "Nhánh 1 INT8", labels, values: [0.225, 0.585, 0.08, 0.0, 0.0] },
    { name: "Nhánh 2 INT8", labels, values: [0.925, 0.99, 1.0, 0.995, 0.285] },
  ], { x: 0.55, y: 1.1, w: 8.0, h: 4.7, barDir: "col", barGrouping: "clustered", chartColors: [C.orange, C.blue], showTitle: true,
       title: "Recall theo loại vật che (mô phỏng INT8, báo nhầm 0% trên test)", titleFontFace: F, titleFontSize: 15, titleColor: C.ink,
       showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 11, dataLabelColor: C.ink, valAxisMaxVal: 1.15, valAxisMinVal: 0,
       valAxisLabelFontSize: 12, catAxisLabelFontSize: 11, valAxisLabelColor: C.mute, catAxisLabelColor: C.body, valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 13 });
  s.addText([{ text: "Đo thật trên S25", options: { bold: true, color: C.ink, fontSize: 17, breakLine: true } }].concat(bullets([
    "Mảnh dán từ camera khác: bắt 98%",
    "Ảnh bị che của dataset: bắt 100%",
    "Báo nhầm từng khung: 1,7%, bộ làm mượt lọc phần này",
  ], { fontFace: F, fontSize: 15, color: C.body })), { x: 8.8, y: 1.3, w: 4.0, h: 2.4, valign: "top", margin: 0, fontFace: F });
  s.addText([{ text: "Giới hạn", options: { bold: true, color: C.red, fontSize: 17, breakLine: true } }].concat(bullets([
    "Ảnh của chính cảnh đó dán lên ống kính: bắt 32%",
    "Cần thêm tín hiệu theo thời gian và video thật để thử",
  ], { fontFace: F, fontSize: 15, color: C.body })), { x: 8.8, y: 3.8, w: 4.0, h: 2.0, valign: "top", margin: 0, fontFace: F });
  banner(s, "CÁCH LÀM", "MobileNetV2 tới lớp 14, lưới 14×14×96, cosine với 3×3 ô lân cận, ngân hàng 24 khung", 6.25);
  s.addNotes("(60 giây) Nhánh 2 là phần em thêm sau khi thấy nhánh 1 không bắt được mảnh dán. Cách làm: lấy đặc trưng, so với ngân hàng ảnh bình thường của chính camera. Kết quả trên biểu đồ: mảnh dán từ camera khác từ 0 lên 0,98. Giới hạn: ảnh của chính cảnh đó dán lên chỉ bắt được khoảng 32 phần trăm. Em ghi rõ điều này vì đây là điểm cần làm tiếp.");
}

// ---------- 9. Hình dự đoán ----------
{
  const s = content("Kết quả dự đoán: đầu ra chạy thật trên Galaxy S25", "Kết quả · Dự đoán");
  s.addImage({ path: "assets/pred_slide.jpg", x: 0.55, y: 1.05, w: 6.45, h: 5.57 });
  s.addText(bullets([
    "Mỗi ô ghi nhãn thật, p(bị che) và tỉ lệ che do model INT8 trên NPU tính ra, kèm FP32.",
    "Viền xanh là đúng. Cả 400 ảnh test đều đúng.",
    "Tỉ lệ che ước lượng sát thực tế: che 50% đoán 50%, che 70% đoán 69%, che 90% đoán 92%.",
      ], { fontFace: F, fontSize: 18, color: C.body }), { x: 7.4, y: 1.3, w: 5.4, h: 5.0, valign: "top", margin: 0 });
  s.addNotes("(30 giây) Đây là đầu ra thật của model INT8 trên Galaxy S25 cho 12 ảnh test. Viền xanh là đúng. Tỉ lệ che ước lượng rất sát thực tế.");
}

// ---------- 10. Demo ----------
{
  const s = content("Demo trên điện thoại SM8750", "Demo");
  const steps = [
    ["1", "Học cảnh", "Hướng camera vào cảnh, giữ yên 24 giây. App lưu 24 khung bình thường làm ảnh tham chiếu."],
    ["2", "Che ống kính", "Che bằng tay: nền chuyển vàng rồi đỏ, có tiếng bíp, ảnh bằng chứng được lưu."],
    ["3", "Che bằng vật có hoa văn", "Che bằng tờ báo hoặc ảnh in: nhánh 1 thường bỏ sót, nhánh 2 bắt được."],
    ["4", "Đổi INT8 và FP32", "Bấm nút Model để so thời gian NPU của hai bản ngay trên màn hình."],
  ];
  steps.forEach(([k, h, t], i) => {
    const x = 0.67 + (i % 2) * 6.1, y = 1.2 + Math.floor(i / 2) * 2.3;
    card(s, x, y, 5.9, 2.1, C.white);
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.3, w: 0.7, h: 0.7, fill: { color: C.orange }, line: { color: C.orange, width: 0 } });
    s.addText(k, { x: x + 0.25, y: y + 0.3, w: 0.7, h: 0.7, fontFace: F, fontSize: 22, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(h, { x: x + 1.15, y: y + 0.25, w: 4.5, h: 0.6, fontFace: F, fontSize: 20, bold: true, color: C.ink, valign: "middle", margin: 0 });
    s.addText(t, { x: x + 1.15, y: y + 0.9, w: 4.5, h: 1.1, fontFace: F, fontSize: 15, color: C.body, valign: "top", margin: 0 });
  });
  banner(s, "MÀN HÌNH", "hiện p(che), điểm so tham chiếu, thời gian NPU từng nhánh và thời gian cả vòng", 6.25);
  s.addNotes("(60 giây) Demo trực tiếp, bốn bước trên slide. Nếu demo lỗi, chuyển sang video đã quay. Màn hình app hiện thời gian NPU từng nhánh và thời gian cả vòng.");
}

// ---------- 11. Khó khăn và hướng làm tiếp ----------
{
  const s = content("Khó khăn, cách xử lý, hướng làm tiếp", "Tổng kết");
  const col = (x, title, color, items) => {
    card(s, x, 1.2, 3.9, 4.45, C.white);
    s.addText(title, { x: x + 0.25, y: 1.4, w: 3.4, h: 0.55, fontFace: F, fontSize: 20, bold: true, color, valign: "middle", margin: 0 });
    s.addText(bullets(items, { fontFace: F, fontSize: 16, color: C.body }), { x: x + 0.25, y: 2.0, w: 3.4, h: 3.55, valign: "top", margin: 0 });
  };
  col(0.67, "Khó khăn", C.red, [
    "INT8 trên AI Hub sập nhiều lần, ba nguyên nhân chồng lên nhau.",
    "Tập test gốc quá dễ nên phải tự dựng tập stress.",
    "Thêm mảnh dán vào huấn luyện làm báo nhầm tăng lên 18%.",
  ]);
  col(4.72, "Cách xử lý", C.green, [
    "Thử MobileNetV2, bỏ Concat, dùng min_max (cách sửa chính).",
    "Kiểm tra model QDQ trên CPU trước khi compile.",
    "Thêm nhánh 2 so ảnh tham chiếu thay vì ép nhánh 1 học mọi loại vật che.",
  ]);
  col(8.77, "Làm tiếp", C.blue, [
    "Quay video che thật: tay, băng dính, xịt sơn, xoay camera.",
    "Tín hiệu theo thời gian để bắt ảnh dán của chính cảnh đó.",
    "Thử --lite_mp hoặc QAT cho nhánh 1; chỉnh ngưỡng nhánh 2 trên điện thoại.",
  ]);
  banner(s, "MÃ NGUỒN", "github.com/lehoangh/EdgeAI_Lesson8_Tamper_Guard", 6.25);
  s.addNotes("(45 giây) Ba khó khăn chính và cách xử lý. Điểm em muốn nhấn mạnh: thay vì ép một model học mọi loại vật che, em thêm nhánh thứ hai so với ảnh tham chiếu. Việc tiếp theo là quay video che thật để đánh giá đúng. Cảm ơn thầy cô và các bạn.");
}

pres.writeFile({ fileName: "tamper_guard.pptx" }).then((f) => console.log("ghi", f, "- số slide:", n));
