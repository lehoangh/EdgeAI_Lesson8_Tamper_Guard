// Lấy từ Buổi 6 (Qualcomm_CV_App/android/.../Npu.java), chỉ đổi package. Không phải mã nhóm tự viết.
package vn.edgeai.tamper;

import android.content.Context;
import android.content.res.AssetFileDescriptor;

import com.qualcomm.qti.QnnDelegate;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/** Runs a .tflite model on the Hexagon NPU with TFLite + QNN delegate (as in qualcomm/ai-hub-apps).
 *  Inputs and outputs are float: this class quantizes  q = round(x/s) + z  and dequantizes  x = s·(q − z)  per tensor. */
final class Npu {
    private final Interpreter interpreter;
    private final QnnDelegate qnn;
    double ms;                                             // NPU time, median of 20 runs

    Npu(Context ctx, String asset) {
        QnnDelegate.Options o = new QnnDelegate.Options();
        o.setBackendType(QnnDelegate.Options.BackendType.HTP_BACKEND);                       // NPU
        o.setSkelLibraryDir(ctx.getApplicationInfo().nativeLibraryDir);                    // where libQnnHtpVxxSkel.so lives
        o.setHtpPerformanceMode(QnnDelegate.Options.HtpPerformanceMode.HTP_PERFORMANCE_BURST);
        qnn = new QnnDelegate(o);
        interpreter = new Interpreter(load(ctx, asset), new Interpreter.Options().addDelegate(qnn));
    }

    float[][] run(float[] x) {
        // 1. float → buffer of the input tensor's type
        Tensor t = interpreter.getInputTensor(0);
        ByteBuffer in = ByteBuffer.allocateDirect(t.numBytes()).order(ByteOrder.nativeOrder());
        float s = t.quantizationParams().getScale();
        int z = t.quantizationParams().getZeroPoint();
        for (float v : x) {
            if (t.dataType() == DataType.FLOAT32) in.putFloat(v);
            else in.put((byte) Math.max(0, Math.min(255, Math.round(v / s) + z)));          // uint8
        }
        // 2. run 20 times, keep the median time
        Map<Integer, Object> out = new HashMap<>();
        for (int i = 0; i < interpreter.getOutputTensorCount(); i++)
            out.put(i, ByteBuffer.allocateDirect(interpreter.getOutputTensor(i).numBytes()).order(ByteOrder.nativeOrder()));
        double[] times = new double[20];
        for (int k = 0; k < times.length; k++) {
            in.rewind();
            for (Object b : out.values()) ((ByteBuffer) b).rewind();
            long t0 = System.nanoTime();
            interpreter.runForMultipleInputsOutputs(new Object[]{in}, out);
            times[k] = (System.nanoTime() - t0) / 1e6;
        }
        Arrays.sort(times);
        ms = times[times.length / 2];
        // 3. output buffers → float (dequantize uint8; scale = 0 means not quantized, e.g. the DeepLab mask)
        float[][] y = new float[out.size()][];
        for (int i = 0; i < y.length; i++) {
            Tensor o = interpreter.getOutputTensor(i);
            ByteBuffer b = (ByteBuffer) out.get(i);
            b.rewind();
            float so = o.quantizationParams().getScale();
            int zo = o.quantizationParams().getZeroPoint();
            y[i] = new float[o.numElements()];
            for (int j = 0; j < y[i].length; j++) {
                if (o.dataType() == DataType.FLOAT32) y[i][j] = b.getFloat();
                else { int q = b.get() & 0xFF; y[i][j] = so == 0 ? q : so * (q - zo); }
            }
        }
        return y;
    }

    void close() { interpreter.close(); qnn.close(); }

    /** memory-map the model from assets (assets must be uncompressed, see noCompress in build.gradle) */
    private static MappedByteBuffer load(Context ctx, String asset) {
        try (AssetFileDescriptor f = ctx.getAssets().openFd(asset);
             FileChannel ch = new FileInputStream(f.getFileDescriptor()).getChannel()) {
            return ch.map(FileChannel.MapMode.READ_ONLY, f.getStartOffset(), f.getDeclaredLength());
        } catch (Exception e) { throw new RuntimeException(e); }
    }
}
