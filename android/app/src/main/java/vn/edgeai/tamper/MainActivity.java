package vn.edgeai.tamper;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.AudioManager;
import android.media.ToneGenerator;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Nhóm tự viết (cách kiểm chip và nạp ảnh dựa theo MainActivity của Buổi 6).
 *  Camera → hai model trên NPU:
 *   nhánh 1 TamperNet: bộ phân loại "bị che / không" + tỉ lệ che (bắt vật che phẳng, nhiễu, mờ)
 *   nhánh 2 RefNet + RefMatcher: so với ảnh tham chiếu của chính camera (bắt cả vật che giống cảnh thật khác camera)
 *  → hợp hai nhánh → làm mượt → cảnh báo (nền đỏ, bíp, lưu ảnh). */
public class MainActivity extends AppCompatActivity {
    private static final String[] TAMPER = {"models/tampernet_int8.tflite", "models/tampernet_float.tflite"};
    private static final String[] REF = {"models/refnet_int8.tflite", "models/refnet_float.tflite"};
    private static final String[] MODEL_NAMES = {"INT8", "FP32"};
    private static final float THRESH = 0.5f;          // nhánh 1: p(che) > 0.5
    private static final float REF_THR = 0.70f;        // nhánh 2: điểm bất thường (chọn trên tập val, xem README)
    private static final int LEARN_N = 24;             // số khung bình thường để học cảnh (mỗi 1 s)
    private static final int MIN_BANK = 8;             // ít nhất bấy nhiêu ảnh mới bật nhánh 2
    private static final int BANK_CAP = 48;
    private static final long PERIOD_MS = 200;         // 5 lần kiểm tra mỗi giây
    private static final long BANK_UPDATE_MS = 60_000; // cập nhật chậm ngân hàng khi mọi thứ bình thường

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Debounce debounce = new Debounce(10, 6, 2);   // ~2 s cửa sổ
    private final RefMatcher matcher = new RefMatcher(BANK_CAP);
    private TamperNet net;
    private RefNet ref;
    private int modelIdx = 0;
    private volatile boolean learning;
    private PreviewView preview;
    private ImageView image;
    private TextView status, text;
    private ToneGenerator tone;
    private boolean alarm;
    private long lastRun, frames, loopStart, lastLearn, lastBankUpdate;
    private int learned;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        setContentView(R.layout.activity_main);
        preview = findViewById(R.id.preview);
        image = findViewById(R.id.image);
        status = findViewById(R.id.status);
        text = findViewById(R.id.text);
        tone = new ToneGenerator(AudioManager.STREAM_ALARM, 80);
        if (!Build.SOC_MODEL.contains("8750")) {
            status.setText("Chip " + Build.SOC_MODEL + " chưa hỗ trợ (cần SM8750)");
            return;
        }
        setTitle("Tamper Guard · " + Build.SOC_MODEL);
        worker.execute(this::loadModel);

        Button mode = findViewById(R.id.mode);
        mode.setOnClickListener(v -> {
            modelIdx = 1 - modelIdx;
            mode.setText("Model: " + MODEL_NAMES[modelIdx]);
            matcher.clear();                       // đặc trưng FP32 và INT8 khác nhau một chút: học lại
            worker.execute(this::loadModel);
        });
        findViewById(R.id.gallery).setOnClickListener(v ->
                startActivityForResult(new Intent(Intent.ACTION_GET_CONTENT).setType("image/*"), 1));
        findViewById(R.id.live).setOnClickListener(v -> startCamera());
        findViewById(R.id.learn).setOnClickListener(v -> {
            matcher.clear(); learned = 0; lastLearn = 0; learning = true;
            debounce.reset(); alarm = false;
        });
        startCamera();
    }

    private void loadModel() {
        if (net != null) net.close();
        if (ref != null) ref.close();
        net = new TamperNet(this, TAMPER[modelIdx]);
        ref = new RefNet(this, REF[modelIdx]);
    }

    // ---------- camera trực tiếp ----------
    private void startCamera() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, 2);
            return;
        }
        image.setVisibility(View.GONE);
        preview.setVisibility(View.VISIBLE);
        loopStart = System.currentTimeMillis(); frames = 0;
        ProcessCameraProvider.getInstance(this).addListener(() -> {
            try {
                ProcessCameraProvider cp = ProcessCameraProvider.getInstance(this).get();
                Preview p = new Preview.Builder().build();
                p.setSurfaceProvider(preview.getSurfaceProvider());
                ImageAnalysis an = new ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888).build();
                an.setAnalyzer(worker, this::analyze);
                cp.unbindAll();
                cp.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, p, an);
            } catch (Exception e) { status.setText("camera: " + e); }
        }, getMainExecutor());
    }

    @Override public void onRequestPermissionsResult(int req, String[] perms, int[] res) {
        super.onRequestPermissionsResult(req, perms, res);
        if (res.length > 0 && res[0] == PackageManager.PERMISSION_GRANTED) startCamera();
    }

    private void analyze(ImageProxy frame) {
        try {
            long now = System.currentTimeMillis();
            if (net == null || ref == null || now - lastRun < PERIOD_MS) return;
            lastRun = now;
            Bitmap bmp = frame.toBitmap();
            int rot = frame.getImageInfo().getRotationDegrees();
            if (rot != 0) {
                Matrix m = new Matrix(); m.postRotate(rot);
                bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.getWidth(), bmp.getHeight(), m, true);
            }
            long t0 = System.nanoTime();
            float[] x = TamperNet.nchw(bmp);                          // tiền xử lý một lần cho cả hai nhánh
            long t1 = System.nanoTime();
            float[] y = net.runPre(x);                                // nhánh 1 (NPU)
            long t2 = System.nanoTime();
            float[] feat = ref.features(x);                           // nhánh 2: đặc trưng (NPU)
            long t3 = System.nanoTime();
            boolean c1 = y[0] > THRESH;

            float refScore = -1; boolean c2 = false; String refInfo;
            if (learning) {
                if (!c1 && now - lastLearn >= 1000) { matcher.add(feat); lastLearn = now; learned++; }
                if (learned >= LEARN_N) { learning = false; lastBankUpdate = now; }
                refInfo = String.format(Locale.US, "đang học cảnh %d/%d (giữ camera yên, không che)", learned, LEARN_N);
            } else if (matcher.ready(MIN_BANK)) {
                refScore = matcher.score(feat);                       // nhánh 2: so khớp (CPU)
                c2 = refScore > REF_THR;
                refInfo = String.format(Locale.US, "so tham chiếu: %.2f (ngưỡng %.2f), ngân hàng %d ảnh", refScore, REF_THR, matcher.size());
            } else {
                refInfo = "chưa có cảnh tham chiếu: bấm \"Học cảnh\"";
            }
            long t4 = System.nanoTime();

            boolean covered = c1 || c2;
            boolean nowAlarm = debounce.push(covered);
            if (nowAlarm && !alarm) onAlarm(bmp, y);
            alarm = nowAlarm;
            if (!covered && !nowAlarm && !learning && matcher.ready(MIN_BANK) && now - lastBankUpdate > BANK_UPDATE_MS) {
                matcher.add(feat); lastBankUpdate = now;             // theo kịp thay đổi ánh sáng chậm
            }
            frames++;
            String info = String.format(Locale.US,
                    "%s | nhánh 1: p(che)=%.2f, tỉ lệ≈%.0f%%\n%s\n" +
                    "NPU nhánh 1 %.2f ms · NPU nhánh 2 %.2f ms · tiền xử lý %.1f ms · so khớp CPU %.1f ms\n" +
                    "vòng %.1f ms · cửa sổ %d/%d khung bị che · %.1f lần/s",
                    MODEL_NAMES[modelIdx], y[0], y[1] * 100, refInfo, net.npuMs(), ref.npuMs(),
                    (t1 - t0) / 1e6, (t4 - t3) / 1e6, (t4 - t0) / 1e6,
                    debounce.covered(), debounce.window(), frames * 1000.0 / (now - loopStart + 1));
            final boolean a = nowAlarm, cv = covered;
            runOnUiThread(() -> show(a, cv, info));
        } catch (Exception e) {
            runOnUiThread(() -> text.setText("lỗi: " + e));
        } finally { frame.close(); }
    }

    private void show(boolean alarm, boolean covered, String info) {
        status.setText(alarm ? "⚠ CAMERA BỊ CHE" : covered ? "Nghi bị che…" : learning ? "Đang học cảnh…" : "Bình thường");
        status.setBackgroundColor(alarm ? 0xFFC62828 : covered ? 0xFFF9A825 : 0xFF2E7D32);
        text.setText(info);
    }

    /** Khi vừa bắt đầu báo động: bíp và lưu ảnh làm bằng chứng vào bộ nhớ riêng của app. */
    private void onAlarm(Bitmap bmp, float[] y) {
        tone.startTone(ToneGenerator.TONE_CDMA_ALERT_CALL_GUARD, 600);
        try {
            File dir = new File(getExternalFilesDir(null), "alarms");
            dir.mkdirs();
            String name = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date())
                    + String.format(Locale.US, "_r%02d.jpg", Math.round(y[1] * 100));
            try (FileOutputStream o = new FileOutputStream(new File(dir, name))) {
                bmp.compress(Bitmap.CompressFormat.JPEG, 85, o);
            }
        } catch (Exception ignored) { }
    }

    // ---------- ảnh tĩnh (thử với ảnh trong tập test) ----------
    @Override protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null) return;
        try {
            ProcessCameraProvider.getInstance(this).get().unbindAll();
            Bitmap bmp;
            try (InputStream in = getContentResolver().openInputStream(data.getData())) {
                bmp = BitmapFactory.decodeStream(in).copy(Bitmap.Config.ARGB_8888, false);
            }
            preview.setVisibility(View.GONE);
            image.setVisibility(View.VISIBLE);
            image.setImageBitmap(bmp);
            final Bitmap in = bmp;
            worker.execute(() -> {
                float[] x = TamperNet.nchw(in);
                float[] y = net.runPre(x);
                boolean c = y[0] > THRESH;
                String info = String.format(Locale.US, "%s | nhánh 1: p(che)=%.3f, tỉ lệ≈%.0f%%\nNPU %.3f ms (trung vị 20 lần)",
                        MODEL_NAMES[modelIdx], y[0], y[1] * 100, net.npuMs());
                if (matcher.ready(MIN_BANK)) {
                    float s = matcher.score(ref.features(x));
                    c |= s > REF_THR;
                    info += String.format(Locale.US, "\nnhánh 2: so tham chiếu %.2f (ngưỡng %.2f)", s, REF_THR);
                }
                final boolean cc = c; final String ii = info;
                runOnUiThread(() -> show(cc, cc, ii));
            });
        } catch (Exception e) { text.setText(e.toString()); }
    }

    @Override protected void onDestroy() {
        super.onDestroy();
        worker.execute(() -> { if (net != null) net.close(); if (ref != null) ref.close(); });
        worker.shutdown();
        tone.release();
    }
}
