package vn.edgeai.tamper;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Nhóm tự viết. So đặc trưng khung hình hiện tại với "ngân hàng" ảnh bình thường của chính camera này.
 *  Với mỗi ô p của lưới 14×14: sim(p) = max cosine với 9 ô lân cận (3×3) của mọi ảnh trong ngân hàng.
 *  Điểm = trung bình K ô có (1 − sim) lớn nhất. Giống src/ref_eval.py. */
final class RefMatcher {
    private static final int G = 14, K = 20;
    private static final int[][] NB = new int[RefNet.CELLS][];
    static {
        for (int y = 0; y < G; y++) for (int x = 0; x < G; x++) {
            List<Integer> l = new ArrayList<>();
            for (int yy = Math.max(0, y - 1); yy <= Math.min(G - 1, y + 1); yy++)
                for (int xx = Math.max(0, x - 1); xx <= Math.min(G - 1, x + 1); xx++) l.add(yy * G + xx);
            NB[y * G + x] = new int[l.size()];
            for (int i = 0; i < l.size(); i++) NB[y * G + x][i] = l.get(i);
        }
    }

    private final float[][] bank;
    private int size, next;

    RefMatcher(int capacity) { bank = new float[capacity][]; }

    int size() { return size; }
    boolean ready(int min) { return size >= min; }

    /** thêm ảnh bình thường; khi đầy thì ghi đè ảnh cũ nhất (ngân hàng tự cập nhật chậm theo ánh sáng) */
    void add(float[] feat) {
        bank[next] = feat;
        next = (next + 1) % bank.length;
        size = Math.min(size + 1, bank.length);
    }

    void clear() { Arrays.fill(bank, null); size = 0; next = 0; }

    /** Điểm bất thường: 0 = giống ngân hàng, càng cao càng lạ. */
    float score(float[] q) {
        float[] dist = new float[RefNet.CELLS];
        for (int p = 0; p < RefNet.CELLS; p++) {
            float best = -2f;
            for (int b = 0; b < size; b++) {
                float[] f = bank[b];
                for (int qn : NB[p]) {
                    float dot = 0;
                    int a = p * RefNet.C, o = qn * RefNet.C;
                    for (int c = 0; c < RefNet.C; c++) dot += q[a + c] * f[o + c];
                    if (dot > best) best = dot;
                }
            }
            dist[p] = 1f - best;
        }
        Arrays.sort(dist);
        float s = 0;
        for (int i = dist.length - K; i < dist.length; i++) s += dist[i];
        return s / K;
    }
}
