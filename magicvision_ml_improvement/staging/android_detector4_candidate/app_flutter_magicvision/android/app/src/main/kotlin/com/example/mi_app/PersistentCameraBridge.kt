package com.example.mi_app

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.view.Surface
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.view.TextureRegistry
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors

/** Camera2 session independent of the Activity lifecycle. The foreground service
 * authorizes ongoing access; a reader-only session avoids a blocked preview queue
 * when Flutter stops rendering on the lock screen. One requested frame at a time. */
class PersistentCameraBridge(private val activity: Activity, messenger: BinaryMessenger,
                             private val textures: TextureRegistry, private val live: LiveSemanticBridge) : EventChannel.StreamHandler {
    private val methods = MethodChannel(messenger, "magicvision/internal_camera")
    private val events = EventChannel(messenger, "magicvision/internal_camera_events")
    private val manager = activity.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val main = Handler(Looper.getMainLooper())
    private val thread = HandlerThread("MagicVisionCamera").apply { start() }
    private val handler = Handler(thread.looper)
    private val encoder = Executors.newSingleThreadExecutor()
    private var sink: EventChannel.EventSink? = null
    private var camera: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var texture: TextureRegistry.SurfaceTextureEntry? = null
    private var previewSurface: Surface? = null
    private var cameraId: String? = null
    private var requestedWidth: Int? = null
    private var requestedHeight: Int? = null
    private var width = 1280
    private var height = 720
    private var sensorOrientation = 90
    private var front = false
    @Volatile private var rotation = 90
    private var displayDegrees = 0
    @Volatile private var state = "cameraDisconnected"
    private var message: String? = null
    private var initialized = false
    private var suspended = false
    @Volatile private var visible = true
    @Volatile private var destroyed = false
    @Volatile private var generation = 0
    private var sessionGeneration = 0
    private var opening: MethodChannel.Result? = null
    @Volatile private var pending: MethodChannel.Result? = null
    @Volatile private var rawCapture = false
    @Volatile private var frameTicket = 0
    @Volatile private var encoding = false
    private val captureTimeout = Runnable { failCapture("capture_timeout", "La cámara no entregó una imagen reciente") }
    private val openTimeout = Runnable { failOpen("La cámara tardó demasiado en abrir. Usa Reconectar cámara.") }

    init {
        events.setStreamHandler(this)
        methods.setMethodCallHandler { call, result ->
            try {
                when (call.method) {
                    "initialize" -> initialize(call, result)
                    "captureFrame" -> capture(result, false)
                    "capturePixels" -> capture(result, true)
                    "dispose" -> { initialized = false; release(); result.success(null) }
                    else -> result.notImplemented()
                }
            } catch (_: Exception) { result.error("camera_error", "No se pudo usar la cámara interna", null) }
        }
    }

    private fun initialize(call: MethodCall, result: MethodChannel.Result) {
        if (destroyed) { result.error("disposed", "Cámara cerrada", null); return }
        release()
        cameraId = call.argument<String>("camera_id") ?: manager.cameraIdList.firstOrNull { id ->
            manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        } ?: manager.cameraIdList.firstOrNull()
        val mode = call.argument<Map<String, Any>>("mode")
        requestedWidth = (mode?.get("width") as? Number)?.toInt()
        requestedHeight = (mode?.get("height") as? Number)?.toInt()
        initialized = true
        suspended = false
        opening = result
        open()
    }

    @Suppress("MissingPermission")
    private fun open() {
        if (destroyed || suspended || !initialized) return
        val id = cameraId
        if (id == null || activity.checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            failOpen("Permiso de cámara denegado o dispositivo no disponible")
            return
        }
        val current = ++generation
        try {
            val info = manager.getCameraCharacteristics(id)
            sensorOrientation = info.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
            front = info.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT
            val modes = info.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(ImageFormat.YUV_420_888)?.filter { it.width % 2 == 0 && it.height % 2 == 0 } ?: emptyList()
            val chosen = if (requestedWidth != null) modes.firstOrNull { it.width == requestedWidth && it.height == requestedHeight }
            else modes.firstOrNull { it.width == 1280 && it.height == 720 }
                ?: modes.filter { it.width <= 1280 && it.height <= 1280 }.maxByOrNull { it.width * it.height }
                ?: modes.minByOrNull { it.width.toLong() * it.height }
            if (chosen == null) { failOpen("La cámara no admite ese tamaño. Selecciona un perfil disponible."); return }
            width = chosen.width; height = chosen.height
            texture = textures.createSurfaceTexture()
            texture!!.surfaceTexture().setDefaultBufferSize(width, height)
            previewSurface = Surface(texture!!.surfaceTexture())
            reader = ImageReader.newInstance(width, height, ImageFormat.YUV_420_888, 3)
            reader!!.setOnImageAvailableListener({ input ->
                val image = try { input.acquireLatestImage() } catch (_: Exception) { null }
                if (image != null) image.use { processFrame(it, current) }
            }, handler)
            updateRotation()
            emit("cameraConnecting")
            main.postDelayed(openTimeout, 10000)
            manager.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(device: CameraDevice) {
                    main.post {
                        if (current != generation || destroyed || suspended) device.close()
                        else { camera = device; configureSession(current) }
                    }
                }
                override fun onDisconnected(device: CameraDevice) {
                    device.close()
                    main.post { if (current == generation) failOpen("Cámara desconectada. Usa Reconectar cámara.") }
                }
                override fun onError(device: CameraDevice, error: Int) {
                    device.close()
                    main.post { if (current == generation) failOpen("Android interrumpió el acceso a la cámara. Abre la app y reconecta.") }
                }
            }, handler)
        } catch (_: Exception) { failOpen("No se pudo abrir la cámara. Puede estar ocupada por otra aplicación.") }
    }

    @Suppress("DEPRECATION")
    private fun configureSession(current: Int) {
        val active = camera ?: return
        val output = reader?.surface ?: return
        val ticket = ++sessionGeneration
        session?.close(); session = null
        val outputs = mutableListOf(output)
        if (visible) previewSurface?.let { outputs.add(it) }
        try {
            active.createCaptureSession(outputs, object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(value: CameraCaptureSession) {
                    main.post {
                        if (current != generation || ticket != sessionGeneration || destroyed || camera !== active) {
                            value.close(); return@post
                        }
                        try {
                            session = value
                            val request = active.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                                addTarget(output)
                                if (visible) previewSurface?.let { addTarget(it) }
                                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                            }.build()
                            value.setRepeatingRequest(request, null, handler)
                            main.removeCallbacks(openTimeout)
                            emit("cameraReady")
                            val reply = opening; opening = null; reply?.success(snapshot())
                        } catch (_: Exception) { failOpen("La cámara no pudo iniciar una sesión de captura.") }
                    }
                }
                override fun onConfigureFailed(value: CameraCaptureSession) {
                    main.post { if (current == generation && ticket == sessionGeneration) failOpen("Formato de cámara no compatible. Elige un tamaño menor.") }
                }
            }, handler)
        } catch (_: Exception) { failOpen("No se pudo configurar la cámara.") }
    }

    private fun processFrame(image: Image, current: Int) {
        // Snapshot request ownership on main, then copy only that requested frame.
        // This callback runs on the camera thread; generation/ticket gates reject late delivery.
        if (current != generation || state != "cameraReady") return
        if (visible) live.internal(image, rotation)
        val reply = pending ?: return
        if (current != generation || encoding || state != "cameraReady") return
        encoding = true
        val ticket = frameTicket
        val raw = rawCapture
        val rotate = rotation
        val timestamp = System.currentTimeMillis()
        try {
            val crop = image.cropRect
            val scale = minOf(1.0, 1280.0 / maxOf(crop.width(), crop.height()))
            val ow = maxOf(2, (crop.width() * scale).toInt() / 2 * 2)
            val oh = maxOf(2, (crop.height() * scale).toInt() / 2 * 2)
            val bytes = copyNv21(image, crop, ow, oh)
            encoder.execute {
                try {
                    val payload: Any = if (raw) mapOf("bytes" to bytes, "width" to ow, "height" to oh,
                        "format" to "nv21", "rotation_degrees" to rotate, "timestamp_ms" to timestamp)
                    else {
                        val stream = ByteArrayOutputStream()
                        check(YuvImage(bytes, ImageFormat.NV21, ow, oh, null).compressToJpeg(Rect(0, 0, ow, oh), 95, stream))
                        orientJpeg(stream.toByteArray(), rotate)
                    }
                    main.post {
                        if (current == generation && ticket == frameTicket && pending === reply && state == "cameraReady") {
                            pending = null; encoding = false
                            main.removeCallbacks(captureTimeout)
                            reply.success(payload)
                        }
                    }
                } catch (_: Exception) { main.post { if (current == generation && ticket == frameTicket) failCapture("invalid_frame", "No se pudo preparar la captura") } }
            }
        } catch (_: Exception) { main.post { if (current == generation && ticket == frameTicket) failCapture("invalid_frame", "Fotograma de cámara incompatible") } }
    }

    private fun copyNv21(image: Image, crop: Rect, ow: Int, oh: Int): ByteArray {
        val planes = image.planes
        val y = planes[0].buffer.duplicate(); val u = planes[1].buffer.duplicate(); val v = planes[2].buffer.duplicate()
        val y0 = y.position(); val u0 = u.position(); val v0 = v.position()
        val out = ByteArray(ow * oh * 3 / 2)
        for (row in 0 until oh) {
            val sy = crop.top + row * crop.height() / oh
            for (col in 0 until ow) {
                val sx = crop.left + col * crop.width() / ow
                out[row * ow + col] = y.get(y0 + sy * planes[0].rowStride + sx * planes[0].pixelStride)
                if (row % 2 == 0 && col % 2 == 0) {
                    val dest = ow * oh + (row / 2) * ow + col
                    out[dest] = v.get(v0 + (sy / 2) * planes[2].rowStride + (sx / 2) * planes[2].pixelStride)
                    out[dest + 1] = u.get(u0 + (sy / 2) * planes[1].rowStride + (sx / 2) * planes[1].pixelStride)
                }
            }
        }
        return out
    }

    /** Tiny EXIF orientation segment; no GPS or identifying camera metadata. */
    private fun orientJpeg(jpeg: ByteArray, degrees: Int): ByteArray {
        if (degrees == 0) return jpeg
        val orientation = when (degrees) { 90 -> 6; 180 -> 3; 270 -> 8; else -> 1 }
        val header = ByteBuffer.allocate(36).order(ByteOrder.BIG_ENDIAN)
            .putShort(0xffe1.toShort()).putShort(34).put(byteArrayOf(69, 120, 105, 102, 0, 0))
            .order(ByteOrder.LITTLE_ENDIAN).putShort(0x4949).putShort(42).putInt(8)
            .putShort(1).putShort(0x0112).putShort(3).putInt(1).putShort(orientation.toShort()).putShort(0).putInt(0).array()
        return jpeg.copyOfRange(0, 2) + header + jpeg.copyOfRange(2, jpeg.size)
    }

    private fun capture(result: MethodChannel.Result, raw: Boolean) {
        if (state != "cameraReady" || suspended) { result.error("camera_disconnected", "Cámara no disponible", null); return }
        if (pending != null) { result.error("camera_busy", "Captura en curso", null); return }
        updateRotation()
        rawCapture = raw; encoding = false; frameTicket++; pending = result
        main.postDelayed(captureTimeout, 4000)
    }
    @Suppress("DEPRECATION")
    private fun updateRotation() {
        if (!visible) return // Keep the last screen coordinate reference while locked.
        displayDegrees = when (activity.windowManager.defaultDisplay.rotation) { Surface.ROTATION_90 -> 90; Surface.ROTATION_180 -> 180; Surface.ROTATION_270 -> 270; else -> 0 }
        // ImageReader pixels are raw sensor data; SurfaceTexture already carries
        // the camera's sensor transform (including front-camera mirroring).
        val previous = rotation
        rotation = (sensorOrientation + (if (front) displayDegrees else -displayDegrees) + 360) % 360
        if (previous != rotation) live.reset("internal")
    }
    private fun failCapture(code: String, text: String) {
        frameTicket++; encoding = false
        main.removeCallbacks(captureTimeout)
        val reply = pending; pending = null; reply?.error(code, text, null)
    }
    private fun failOpen(text: String) {
        main.removeCallbacks(openTimeout)
        failCapture("camera_disconnected", text)
        val reply = opening; opening = null
        releaseResources()
        emit("error", text)
        reply?.error("camera_error", text, null)
    }
    private fun snapshot(): Map<String, Any?> = mapOf("state" to state, "message" to message,
        "texture_id" to texture?.id(), "width" to width, "height" to height,
        "rotation_degrees" to rotation, "front" to front,
        "preview_rotation_degrees" to displayDegrees,
        "preview_width" to if (sensorOrientation % 180 != 0) height else width,
        "preview_height" to if (sensorOrientation % 180 != 0) width else height)
    private fun emit(value: String, text: String? = null) { state = value; message = text; sink?.success(snapshot()) }
    private fun releaseResources() {
        live.reset("internal")
        generation++; sessionGeneration++
        session?.close(); session = null
        camera?.close(); camera = null
        reader?.close(); reader = null
        previewSurface?.release(); previewSurface = null
        texture?.release(); texture = null
    }
    private fun release() {
        main.removeCallbacks(openTimeout)
        failCapture("camera_disconnected", "Cámara cerrada")
        val reply = opening; opening = null; reply?.error("cancelled", "Apertura cancelada", null)
        releaseResources(); emit("cameraDisconnected")
    }
    fun setPreviewVisible(value: Boolean) {
        if (visible == value) { if (value) { updateRotation(); if (state == "cameraReady") emit(state) }; return }
        visible = value; live.reset("internal"); updateRotation()
        if (camera != null && !suspended) configureSession(generation)
    }
    fun suspendCamera() { suspended = true; if (initialized) release() }
    fun resumeCamera() { val old = suspended; suspended = false; if (initialized && old) { visible = true; open() } else setPreviewVisible(true) }
    fun destroy() {
        destroyed = true; initialized = false; release()
        encoder.shutdown(); thread.quitSafely()
        methods.setMethodCallHandler(null); events.setStreamHandler(null); sink = null
    }
    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) { sink = events; sink?.success(snapshot()) }
    override fun onCancel(arguments: Any?) { sink = null }
}
