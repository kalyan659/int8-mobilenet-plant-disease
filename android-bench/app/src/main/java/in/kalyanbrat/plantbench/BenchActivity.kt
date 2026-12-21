package `in`.kalyanbrat.plantbench

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import java.nio.FloatBuffer
import java.util.Random
import kotlin.concurrent.thread

/**
 * On-device latency benchmark for the paper's ONNX models (revision step 4; protocol fixed in research/experiment_log.md).
 *
 * Models: every *.onnx in getExternalFilesDir("models") (pushed with adb). For each of ROUNDS interleaved rounds, each model
 * and each thread count: new session, WARMUP runs, then RUNS timed runs at batch 1 (1x3x224x224, fixed random input).
 * Writes bench_results.csv and bench_done.txt to getExternalFilesDir(null); progress lines go to logcat (tag PlantBench).
 */
class BenchActivity : Activity() {
    private val rounds = 5
    private val warmup = 10
    private val runs = 50
    private val threadCounts = intArrayOf(1, 4)
    private lateinit var view: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        view = TextView(this).apply { textSize = 12f; setPadding(24, 24, 24, 24) }
        setContentView(ScrollView(this).apply { addView(view) })
        thread(name = "bench") { runBenchmark() }
    }

    private fun show(line: String) {
        Log.i("PlantBench", line)
        runOnUiThread { view.append(line + "\n") }
    }

    private fun thermal(): Int =
        if (Build.VERSION.SDK_INT >= 29) (getSystemService(POWER_SERVICE) as PowerManager).currentThermalStatus else -1

    private fun runBenchmark() {
        val outDir = getExternalFilesDir(null)!!
        File(outDir, "bench_done.txt").delete()
        val models = (getExternalFilesDir("models")!!.listFiles() ?: emptyArray())
            .filter { it.name.endsWith(".onnx") }.sortedBy { it.name }
        val soc = if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE
        show("device ${Build.MANUFACTURER} ${Build.MODEL} | SoC $soc | Android ${Build.VERSION.RELEASE} | models ${models.size}")
        if (models.isEmpty()) {
            show("no models found in ${getExternalFilesDir("models")}"); return
        }
        val env = OrtEnvironment.getEnvironment()
        val rnd = Random(0)
        val input = FloatArray(3 * 224 * 224) { rnd.nextGaussian().toFloat() }
        val shape = longArrayOf(1, 3, 224, 224)
        val csv = StringBuilder("device,soc,android,round,model,threads,file_mb,load_ms,heap_mb,median_ms,p90_ms,mean_ms,thermal\n")
        for (round in 1..rounds) {
            for (model in models) {
                for (t in threadCounts) {
                    val heapBefore = Debug.getNativeHeapAllocatedSize()
                    val opts = OrtSession.SessionOptions().apply {
                        setIntraOpNumThreads(t)
                        setInterOpNumThreads(1)
                        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    }
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    val session = env.createSession(model.absolutePath, opts)
                    val loadMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
                    val name = session.inputNames.first()
                    val times = DoubleArray(runs)
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { tensor ->
                        repeat(warmup) { session.run(mapOf(name to tensor)).close() }
                        for (i in 0 until runs) {
                            val s = SystemClock.elapsedRealtimeNanos()
                            session.run(mapOf(name to tensor)).close()
                            times[i] = (SystemClock.elapsedRealtimeNanos() - s) / 1e6
                        }
                    }
                    val heapMb = (Debug.getNativeHeapAllocatedSize() - heapBefore) / 1e6
                    session.close()
                    opts.close()
                    val sorted = times.sorted()
                    val median = (sorted[runs / 2 - 1] + sorted[runs / 2]) / 2
                    val p90 = sorted[(0.9 * runs).toInt() - 1]
                    val mean = times.average()
                    val th = thermal()
                    csv.append("${Build.MODEL},$soc,${Build.VERSION.RELEASE},$round,${model.name},$t,")
                        .append("%.3f,%.1f,%.1f,%.2f,%.2f,%.2f,%d\n".format(model.length() / 1e6, loadMs, heapMb, median, p90, mean, th))
                    show("r$round ${model.name.removeSuffix(".onnx")} ${t}thr: median %.2f ms p90 %.2f (thermal %d)".format(median, p90, th))
                    File(outDir, "bench_results.csv").writeText(csv.toString())
                }
            }
        }
        File(outDir, "bench_done.txt").writeText("done\n")
        show("DONE")
    }
}
