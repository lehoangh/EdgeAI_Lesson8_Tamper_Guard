package vn.edgeai.tamper;

import android.content.Context;
import android.graphics.Bitmap;

/** Nhóm tự viết. Bao bọc model TamperNet trên NPU.
 *  Vào: [1,3,224,224] float32 RGB 0..1 (NCHW; chuẩn hóa ImageNet nằm trong model).
 *  Ra:  [1,2] = {xác suất bị che, tỉ lệ diện tích bị che}. */
final class TamperNet {
    static final int S = 224;
    private final Npu npu;
    double totalMs;   // tiền xử lý + NPU

    TamperNet(Context ctx, String asset) { npu = new Npu(ctx, asset); }

    /** Trả về {pCovered, coverRatio}. Ảnh được resize thẳng về 224x224 (không crop), giống lúc huấn luyện. */
    float[] run(Bitmap img) {
        long t0 = System.nanoTime();
        float[] y = npu.run(nchw(img))[0];
        totalMs = (System.nanoTime() - t0) / 1e6;
        return y;
    }

    /** Chạy trên tensor đã tiền xử lý (dùng chung với nhánh 2 để chỉ resize một lần). */
    float[] runPre(float[] x) { return npu.run(x)[0]; }

    double npuMs() { return npu.ms; }

    void close() { npu.close(); }

    static float[] nchw(Bitmap src) {
        Bitmap b = Bitmap.createScaledBitmap(src, S, S, true);
        int[] px = new int[S * S];
        b.getPixels(px, 0, S, 0, 0, S, S);
        float[] out = new float[3 * S * S];
        for (int i = 0; i < S * S; i++) {
            out[i]             = ((px[i] >> 16) & 255) / 255f;
            out[S * S + i]     = ((px[i] >> 8) & 255) / 255f;
            out[2 * S * S + i] = (px[i] & 255) / 255f;
        }
        return out;
    }
}
