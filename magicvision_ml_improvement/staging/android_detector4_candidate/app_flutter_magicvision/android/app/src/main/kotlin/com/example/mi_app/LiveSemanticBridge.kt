package com.example.mi_app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.media.Image
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/** Processes only the current preview frame. The slow risk/depth pipeline owns separate sessions. */
class LiveSemanticBridge(private val context: Context, messenger: BinaryMessenger) : EventChannel.StreamHandler {
    private val channel = EventChannel(messenger, "magicvision/live_semantic")
    private val main = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private val busy = AtomicBoolean(false)
    private val input = ByteBuffer.allocateDirect(3 * SIDE * SIDE * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    @Volatile private var source: String? = null
    @Volatile private var generation = 0
    @Volatile private var lastStart = 0L
    private var sink: EventChannel.EventSink? = null
    private var session: OrtSession? = null // worker only
    private var formatted: Layout? = null // single frame owner
    private var measuredSince = 0L
    private var frames = 0
    private var totalLatency = 0L
    private var previousMaskHash: Int? = null
    private var changed = 0

    init { channel.setStreamHandler(this) }

    override fun onListen(arguments: Any?, events: EventChannel.EventSink) {
        generation++
        sink = events
        source = arguments as? String
        Log.i("MagicVisionLive", "start source=$source")
        frames = 0
        totalLatency = 0
        changed = 0
        previousMaskHash = null
        measuredSince = SystemClock.elapsedRealtime()
    }

    override fun onCancel(arguments: Any?) {
        Log.i("MagicVisionLive", "stop source=$source")
        source = null
        generation++
        sink = null
    }

    // Invoked on the main thread when the preview's orientation or camera changes.
    fun reset(camera: String) {
        if (source == camera) {
            generation++
            sink?.success(null)
        }
    }

    fun internal(image: Image, degrees: Int) {
        submit("internal") {
            val crop = image.cropRect
            val planes = image.planes
            val y = planes[0]; val u = planes[1]; val v = planes[2]
            val yb = y.buffer; val ub = u.buffer; val vb = v.buffer
            val y0 = yb.position(); val u0 = ub.position(); val v0 = vb.position()
            prepare(crop.width(), crop.height(), degrees) { sx, sy ->
                val x = sx + crop.left; val row = sy + crop.top
                pack(yb.get(y0 + row * y.rowStride + x * y.pixelStride),
                    ub.get(u0 + (row / 2) * u.rowStride + (x / 2) * u.pixelStride),
                    vb.get(v0 + (row / 2) * v.rowStride + (x / 2) * v.pixelStride))
            }
        }
    }

    fun usb(buffer: ByteBuffer, width: Int, height: Int) {
        submit("usb") {
            val bytes = buffer.duplicate().apply { rewind() }
            val lumaSize = width * height
            require(bytes.remaining() >= lumaSize + lumaSize / 2)
            prepare(width, height, 0) { x, y ->
                val chroma = lumaSize + (y / 2) * width + (x and -2)
                pack(bytes.get(y * width + x), bytes.get(chroma + 1), bytes.get(chroma))
            }
        }
    }

    private fun pack(y: Byte, u: Byte, v: Byte) =
        ((y.toInt() and 255) shl 16) or ((u.toInt() and 255) shl 8) or (v.toInt() and 255)

    private data class Layout(val width: Int, val height: Int, val rotation: Int) {
        val portraitTurn = rotation == 90 || rotation == 270
        val scale = OUT.toDouble() / maxOf(width, height)
        val rawW = (width * scale).roundToInt().coerceIn(1, OUT)
        val rawH = (height * scale).roundToInt().coerceIn(1, OUT)
        val maskW = if (portraitTurn) rawH else rawW
        val maskH = if (portraitTurn) rawW else rawH
        val left = (OUT - maskW) / 2
        val top = (OUT - maskH) / 2
    }

    private inline fun prepare(width: Int, height: Int, rotation: Int, sample: (Int, Int) -> Int): Layout {
        val layout = Layout(width, height, rotation)
        if (formatted != layout) {
            for (i in 0 until input.capacity()) input.put(i, 114f / 255)
            formatted = layout
        }
        val w = layout.rawW * 2; val h = layout.rawH * 2
        val offset = 2 * (layout.top * SIDE + layout.left)
        val plane = SIDE * SIDE
        for (row in 0 until h) {
            val sy = ((2 * row + 1) * height / (2 * h)).coerceAtMost(height - 1)
            for (col in 0 until w) {
                val sx = ((2 * col + 1) * width / (2 * w)).coerceAtMost(width - 1)
                val pixel = sample(sx, sy)
                val cy = 298 * ((pixel ushr 16) - 16).coerceAtLeast(0)
                val u = ((pixel ushr 8) and 255) - 128; val v = (pixel and 255) - 128
                val i = offset + when (rotation) {
                    90 -> col * SIDE + h - 1 - row
                    180 -> (h - 1 - row) * SIDE + w - 1 - col
                    270 -> (w - 1 - col) * SIDE + row
                    else -> row * SIDE + col
                }
                input.put(i, (((cy + 409 * v + 128) shr 8).coerceIn(0, 255)) / 255f)
                input.put(plane + i, (((cy - 100 * u - 208 * v + 128) shr 8).coerceIn(0, 255)) / 255f)
                input.put(plane * 2 + i, (((cy + 516 * u + 128) shr 8).coerceIn(0, 255)) / 255f)
            }
        }
        return layout
    }

    private inline fun submit(camera: String, prepareInput: () -> Layout) {
        if (source != camera) return
        val token = generation
        val start = SystemClock.elapsedRealtime()
        if (start - lastStart < 48 || !busy.compareAndSet(false, true)) return
        lastStart = start
        try {
            val layout = prepareInput() // Camera buffers are valid only inside their callback.
            worker.execute {
                try {
                    val payload = predict(layout)
                    main.post {
                        try {
                            val now = SystemClock.elapsedRealtime()
                            val age = now - start
                            if (token == generation && age < MAX_AGE_MS) {
                                payload["captured_ms"] = System.currentTimeMillis() - age
                                sink?.success(payload)
                                recordTiming(now, age, (payload.getValue("ids") as ByteArray).contentHashCode())
                            }
                        } finally { busy.set(false) }
                    }
                } catch (e: Exception) {
                    main.post {
                        if (token == generation) {
                            source = null
                            sink?.error("live_segmentation", "No se pudo iniciar la segmentación en vivo.", null)
                            Log.e("MagicVisionLive", "Preview inference failed", e)
                        }
                        busy.set(false)
                    }
                }
            }
        } catch (_: RuntimeException) {
            busy.set(false)
        }
    }

    private fun predict(layout: Layout): MutableMap<String, Any> {
        val env = OrtEnvironment.getEnvironment()
        val model = session ?: OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            options.setInterOpNumThreads(1)
            options.addConfigEntry("session.intra_op.allow_spinning", "0")
            val bytes = context.assets.open("live_priority4.onnx").use { it.readBytes() }
            env.createSession(bytes, options).also { session = it }
        }
        input.rewind()
        OnnxTensor.createTensor(env, input, longArrayOf(1, 3, SIDE.toLong(), SIDE.toLong())).use { tensor ->
            model.run(mapOf("rgb" to tensor)).use { result ->
                val output = (result[0] as OnnxTensor).byteBuffer
                val ids = ByteArray(layout.maskW * layout.maskH)
                val confidence = ByteArray(ids.size)
                for (y in 0 until layout.maskH) {
                    val src = (layout.top + y) * OUT + layout.left
                    output.position(src)
                    output.get(ids, y * layout.maskW, layout.maskW)
                    output.position(OUT * OUT + src)
                    output.get(confidence, y * layout.maskW, layout.maskW)
                }
                return mutableMapOf("width" to layout.maskW, "height" to layout.maskH,
                    "aspect" to if (layout.portraitTurn) layout.height.toDouble() / layout.width else layout.width.toDouble() / layout.height,
                    "ids" to ids, "confidence" to confidence)
            }
        }
    }

    private fun recordTiming(now: Long, latency: Long, hash: Int) {
        frames++
        totalLatency += latency
        if (previousMaskHash != null && previousMaskHash != hash) changed++
        previousMaskHash = hash
        if (now - measuredSince >= 5000) {
            Log.i("MagicVisionLive", "frames=$frames elapsed_ms=${now - measuredSince} mean_latency_ms=${totalLatency / frames} mask_changes=$changed")
            frames = 0; totalLatency = 0; changed = 0; measuredSince = now
        }
    }

    fun destroy() {
        onCancel(null)
        channel.setStreamHandler(null)
        worker.execute { session?.close(); session = null }
        worker.shutdown()
    }

    companion object {
        private const val SIDE = 320
        private const val OUT = 160
        private const val MAX_AGE_MS = 500L
    }
}

