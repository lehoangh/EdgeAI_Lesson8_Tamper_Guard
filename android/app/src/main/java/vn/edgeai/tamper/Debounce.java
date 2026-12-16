package vn.edgeai.tamper;

/** Nhóm tự viết. Làm mượt theo thời gian để một người đi ngang ống kính không gây báo động:
 *  báo động khi ≥ K trong N khung gần nhất bị che; hết báo động khi ≤ K_CLEAR khung bị che. */
final class Debounce {
    private final boolean[] ring;
    private final int k, kClear;
    private int idx, count;
    private boolean alarm;

    Debounce(int n, int k, int kClear) { ring = new boolean[n]; this.k = k; this.kClear = kClear; }

    /** Trả về trạng thái báo động sau khi thêm khung mới. */
    boolean push(boolean covered) {
        if (ring[idx]) count--;
        ring[idx] = covered;
        if (covered) count++;
        idx = (idx + 1) % ring.length;
        if (!alarm && count >= k) alarm = true;
        else if (alarm && count <= kClear) alarm = false;
        return alarm;
    }

    void reset() { java.util.Arrays.fill(ring, false); count = 0; idx = 0; alarm = false; }

    int covered() { return count; }
    int window() { return ring.length; }
}
