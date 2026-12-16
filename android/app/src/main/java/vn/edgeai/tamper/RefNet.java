package vn.edgeai.tamper;

import android.content.Context;

/** Nhóm tự viết. Nhánh 2: MobileNetV2 (ImageNet) cắt sau features[13] trên NPU.
 *  Vào: [1,3,224,224] float32 RGB 0..1 (giống TamperNet, nên tiền xử lý dùng chung).
 *  Ra:  [1,96,14,14] NCHW → trả về [196][96] đã chuẩn hóa L2 theo kênh (mỗi ô một vector). */
final class RefNet {
    static final int CELLS = 196, C = 96;
    private final Npu npu;

    RefNet(Context ctx, String asset) { npu = new Npu(ctx, asset); }

    float[] features(float[] nchw) {
        float[] f = npu.run(nchw)[0];                 // NCHW: f[c * 196 + p]
        float[] out = new float[CELLS * C];            // [p][c]
        for (int p = 0; p < CELLS; p++) {
            double n = 0;
            for (int c = 0; c < C; c++) { float v = f[c * CELLS + p]; out[p * C + c] = v; n += v * v; }
            float inv = (float) (1.0 / Math.max(Math.sqrt(n), 1e-8));
            for (int c = 0; c < C; c++) out[p * C + c] *= inv;
        }
        return out;
    }

    double npuMs() { return npu.ms; }

    void close() { npu.close(); }
}
