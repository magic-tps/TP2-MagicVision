package com.example.mi_app

import android.app.Activity
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbManager
import android.os.Handler
import android.os.Looper
import android.view.Surface
import com.herohan.uvcapp.CameraException
import com.herohan.uvcapp.CameraHelper
import com.herohan.uvcapp.ICameraHelper
import com.serenegiant.usb.UVCCamera
import com.serenegiant.usb.Size
import com.serenegiant.utils.UVCUtils
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import io.flutter.view.TextureRegistry
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean

/** USB Host permission/attach handling is provided by CameraHelper's USBMonitor.
 * CameraX is never used for UVC. A frame is copied only for an explicit capture.
 */
class UsbCameraBridge(private val activity: Activity, messenger: BinaryMessenger,
                      private val textures: TextureRegistry, private val live: LiveSemanticBridge) : EventChannel.StreamHandler {
    private val methods = MethodChannel(messenger, "magicvision/usb_camera")
    private val events = EventChannel(messenger, "magicvision/usb_camera_events")
    private val main = Handler(Looper.getMainLooper())
    private val encoder = Executors.newSingleThreadExecutor()
    private val wantsFrame = AtomicBoolean(false)
    private var helper: CameraHelper? = null
    private var texture: TextureRegistry.SurfaceTextureEntry? = null
    private var surface: Surface? = null
    private var sink: EventChannel.EventSink? = null
    private var device: UsbDevice? = null
    private var pending: MethodChannel.Result? = null
    private var rawCapture = false
    private var state = "cameraDisconnected"
    private var message: String? = null
    private var width = 640
    private var height = 480
    @Volatile private var generation = 0
    @Volatile private var captureId = 0
    private var initialized = false
    private var suspended = false
    @Volatile private var previewVisible = true
    private var requestedDeviceName: String? = null
    private var requestedMode: Map<*, *>? = null
    private var supportedModes: List<Size> = emptyList()
    private val captureTimeout = Runnable { failCapture("capture_timeout", "La camara no entrego una imagen") }
    private val openTimeout = Runnable {
        if (state == "cameraConnecting") {
            helper?.closeCamera()
            emit("error", "No se pudo abrir la camara USB. Usa Reconectar camara")
        }
    }

    init {
        UVCUtils.init(activity.applicationContext)
        events.setStreamHandler(this)
        methods.setMethodCallHandler { call, result ->
            try {
                when (call.method) {
                    "initialize" -> {
                        requestedDeviceName = call.argument<String>("device_name")
                        requestedMode = call.argument<Map<String, Any>>("mode")
                        initialized = true
                        start()
                        result.success(snapshot())
                    }
                    "captureFrame" -> capture(result, false)
                    "capturePixels" -> capture(result, true)
                    "dispose" -> { initialized = false; release(); result.success(null) }
                    else -> result.notImplemented()
                }
            } catch (_: Exception) {
                result.error("usb_error", "No se pudo usar la camara USB", null)
            }
        }
    }

    private fun isUvc(d: UsbDevice): Boolean = d.deviceClass == UsbConstants.USB_CLASS_VIDEO ||
        (0 until d.interfaceCount).any { d.getInterface(it).interfaceClass == UsbConstants.USB_CLASS_VIDEO }

    private fun start() {
        if (suspended) return
        release()
        val current = ++generation
        val camera = CameraHelper()
        helper = camera
        texture = textures.createSurfaceTexture()
        surface = Surface(texture!!.surfaceTexture())
        camera.setStateCallback(object : ICameraHelper.StateCallback {
            override fun onAttach(d: UsbDevice) {
                if (current == generation && device == null && isUvc(d) &&
                    (requestedDeviceName == null || requestedDeviceName == d.deviceName)) select(d)
            }
            override fun onDeviceOpen(d: UsbDevice, first: Boolean) {
                if (current == generation && device?.deviceId == d.deviceId && !suspended) camera.openCamera()
            }
            override fun onCameraOpen(d: UsbDevice) {
                if (current != generation || suspended || device?.deviceId != d.deviceId) return
                supportedModes = (camera.supportedSizeList ?: emptyList()).filter {
                    it.width > 0 && it.height > 0 && it.width % 2 == 0 && it.height % 2 == 0 &&
                    (it.type == UVCCamera.UVC_VS_FRAME_MJPEG || it.type == UVCCamera.UVC_VS_FRAME_UNCOMPRESSED)
                }
                val request = requestedMode
                val chosen = if (request != null) supportedModes.firstOrNull {
                    it.width == (request["width"] as? Number)?.toInt() &&
                    it.height == (request["height"] as? Number)?.toInt() &&
                    (request["type"] == null || it.type == (request["type"] as Number).toInt()) &&
                    ((request["fps"] as? Number)?.toInt().let { fps -> fps == null || fps == 0 || fps == it.fps || it.fpsList?.contains(fps) == true })
                }?.clone()?.apply { (request["fps"] as? Number)?.toInt()?.takeIf { it > 0 }?.let { fps = it } }
                else supportedModes.filter { it.width <= 1280 && it.height <= 720 }
                    .sortedWith(compareByDescending<Size> { it.width * it.height }
                        .thenByDescending { it.type == UVCCamera.UVC_VS_FRAME_MJPEG }).firstOrNull()
                if (request != null && chosen == null) {
                    emit("error", "La cámara no admite la resolución/formato guardado. Selecciona otro.")
                    return
                }
                if (chosen != null && (camera.previewSize?.width != chosen.width ||
                        camera.previewSize?.height != chosen.height || camera.previewSize?.type != chosen.type || camera.previewSize?.fps != chosen.fps)) {
                    camera.setPreviewSize(chosen)
                    waitForMode(camera, chosen, current, 0)
                } else installPreview(camera, current)
            }
            override fun onCameraClose(d: UsbDevice) { disconnected(d, current) }
            override fun onDeviceClose(d: UsbDevice) { disconnected(d, current) }
            override fun onDetach(d: UsbDevice) {
                // Never select another USB device after unplugging the selected one.
                disconnected(d, current)
            }
            override fun onCancel(d: UsbDevice) {
                if (current != generation || device?.deviceId != d.deviceId) return
                device = null
                main.removeCallbacks(openTimeout)
                emit("error", "Permiso USB rechazado. Usa Seleccionar cámara para reintentar")
            }
            override fun onError(d: UsbDevice, error: CameraException) {
                if (current != generation) return
                main.removeCallbacks(openTimeout)
                failCapture("usb_error", "No se pudo abrir la cámara USB")
                device = null
                emit("error", "Android no pudo abrir la cámara USB. Revisa permiso, cable OTG y alimentación.")
            }
        })
        val manager = activity.getSystemService(Context.USB_SERVICE) as UsbManager
        manager.deviceList.values.firstOrNull {
            isUvc(it) && (requestedDeviceName == null || requestedDeviceName == it.deviceName)
        }?.let { select(it) }
        if (device == null) emit("cameraDisconnected", "Cámara USB no conectada. Usa Seleccionar cámara.")
    }

    private fun waitForMode(camera: CameraHelper, chosen: Size, current: Int, attempt: Int) {
        main.postDelayed({
            if (current == generation && !suspended) {
                val actual = camera.previewSize
                if (actual?.width == chosen.width && actual.height == chosen.height && actual.type == chosen.type && actual.fps == chosen.fps) {
                    installPreview(camera, current)
                } else if (attempt < 30) waitForMode(camera, chosen, current, attempt + 1)
                else emit("error", "La cámara no pudo activar la resolución solicitada.")
            }
        }, 100)
    }

    private fun installPreview(camera: CameraHelper, current: Int) {
                if (current != generation || suspended) return
                val size = camera.previewSize
                width = size?.width ?: 640
                height = size?.height ?: 480
                if (width <= 0 || height <= 0 || width > 8192 || height > 8192) {
                    camera.closeCamera()
                    emit("error", "Formato UVC no compatible con captura reducida")
                    return
                }
                texture?.surfaceTexture()?.setDefaultBufferSize(width, height)
                if (previewVisible) surface?.let { camera.addSurface(it, false) }
                val frameWidth = width
                val frameHeight = height
                camera.setFrameCallback({ buffer ->
                    if (current == generation && previewVisible) live.usb(buffer, frameWidth, frameHeight)
                    if (current == generation && wantsFrame.compareAndSet(true, false)) {
                        val ticket = captureId
                        val capturedAt = System.currentTimeMillis()
                        val raw = rawCapture
                        val required = frameWidth * frameHeight * 3 / 2
                        val frame = buffer.duplicate().apply { rewind() }
                        if (frame.remaining() < required) {
                            main.post { if (ticket == captureId) failCapture("invalid_frame", "Frame UVC invalido") }
                        } else {
                            val bytes = ByteArray(required)
                            frame.get(bytes)
                            try { encoder.execute {
                                try {
                                    // Downsample NV21 before JPEG conversion: do not encode/decode a full 4K JPEG.
                                    val scale = minOf(1.0, 1280.0 / maxOf(frameWidth, frameHeight))
                                    val outWidth = maxOf(2, (frameWidth * scale).toInt() / 2 * 2)
                                    val outHeight = maxOf(2, (frameHeight * scale).toInt() / 2 * 2)
                                    val reduced = if (scale < 1.0) resizeNv21(bytes, frameWidth, frameHeight, outWidth, outHeight) else bytes
                                    val payload: Any = if (raw) mapOf("bytes" to reduced,
                                        "width" to outWidth, "height" to outHeight,
                                        "format" to "nv21", "timestamp_ms" to capturedAt)
                                    else {
                                        val output = ByteArrayOutputStream()
                                        check(YuvImage(reduced, ImageFormat.NV21, outWidth, outHeight, null)
                                            .compressToJpeg(Rect(0, 0, outWidth, outHeight), 95, output))
                                        output.toByteArray()
                                    }
                                    main.post {
                                        if (current == generation && ticket == captureId && state == "cameraReady") {
                                            val reply = pending
                                            pending = null
                                            main.removeCallbacks(captureTimeout)
                                            reply?.success(payload)
                                        }
                                    }
                                } catch (_: Exception) {
                                    main.post { if (current == generation && ticket == captureId) failCapture("invalid_frame", "No se pudo codificar el frame") }
                                }
                            } } catch (_: RejectedExecutionException) {
                                // Engine disposal may race the native frame callback.
                                main.post { if (current == generation && ticket == captureId) failCapture("camera_disconnected", "Camara desconectada") }
                            }
                        }
                    }
                }, UVCCamera.PIXEL_FORMAT_NV21)
                camera.startPreview()
                main.removeCallbacks(openTimeout)
                emit("cameraReady")
    }

    private fun resizeNv21(input: ByteArray, w: Int, h: Int, ow: Int, oh: Int): ByteArray {
        val output = ByteArray(ow * oh * 3 / 2)
        for (y in 0 until oh) for (x in 0 until ow) {
            output[y * ow + x] = input[(y * h / oh) * w + x * w / ow]
        }
        for (y in 0 until oh / 2) for (x in 0 until ow step 2) {
            val source = w * h + (y * h / oh) * w + (x * w / ow / 2 * 2)
            val destination = ow * oh + y * ow + x
            output[destination] = input[source]
            output[destination + 1] = input[source + 1]
        }
        return output
    }

    private fun select(d: UsbDevice) {
        if (device != null || suspended) return
        device = d
        emit("cameraConnecting")
        // USBMonitor requests UsbManager permission and reports denial in onCancel.
        helper?.selectDevice(d)
        main.postDelayed(openTimeout, 30000)
    }

    private fun disconnected(d: UsbDevice, current: Int) {
        if (current != generation || device?.deviceId != d.deviceId) return
        main.removeCallbacks(openTimeout)
        failCapture("camera_disconnected", "Camara desconectada")
        device = null
        emit("cameraDisconnected")
    }

    private fun capture(result: MethodChannel.Result, raw: Boolean) {
        if (state != "cameraReady" || suspended) {
            result.error("camera_disconnected", "Camara desconectada", null)
            return
        }
        if (pending != null) { result.error("camera_busy", "Captura en curso", null); return }
        pending = result
        rawCapture = raw
        captureId++
        wantsFrame.set(true)
        main.postDelayed(captureTimeout, 4000)
    }

    private fun failCapture(code: String, text: String) {
        captureId++
        main.removeCallbacks(captureTimeout)
        wantsFrame.set(false)
        val reply = pending
        pending = null
        reply?.error(code, text, null)
    }

    private fun snapshot(): Map<String, Any?> = mapOf("state" to state, "message" to message,
        "texture_id" to texture?.id(), "width" to width, "height" to height,
        "vendor_id" to device?.vendorId, "product_id" to device?.productId,
        "modes" to supportedModes.flatMap { mode ->
            (mode.fpsList?.takeIf { it.isNotEmpty() } ?: listOf(mode.fps)).map { fps -> mapOf(
                "width" to mode.width, "height" to mode.height, "fps" to fps, "type" to mode.type,
                "format" to if (mode.type == UVCCamera.UVC_VS_FRAME_MJPEG) "MJPEG" else "YUY2"
            ) }
        })
    private fun emit(value: String, text: String? = null) {
        state = value
        message = text
        sink?.success(snapshot())
    }

    private fun release() {
        live.reset("usb")
        generation++
        main.removeCallbacks(openTimeout)
        failCapture("camera_disconnected", "Camara desconectada")
        helper?.setStateCallback(null)
        helper?.releaseAll()
        helper = null
        surface?.release()
        surface = null
        texture?.release()
        texture = null
        device = null
        supportedModes = emptyList()
        emit("cameraDisconnected")
    }

    fun suspendCamera() { suspended = true; if (initialized) release() }
    fun setPreviewVisible(value: Boolean) {
        if (previewVisible == value) return
        previewVisible = value
        live.reset("usb")
        surface?.let { target ->
            if (value) helper?.addSurface(target, false) else helper?.removeSurface(target)
        }
    }
    fun resumeCamera() {
        val wasSuspended = suspended
        suspended = false
        if (initialized && wasSuspended) { previewVisible = true; start() }
        else setPreviewVisible(true)
    }
    fun destroy() { initialized = false; release(); encoder.shutdown(); methods.setMethodCallHandler(null); events.setStreamHandler(null); sink = null }
    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) { sink = events; sink?.success(snapshot()) }
    override fun onCancel(arguments: Any?) { sink = null }
}
