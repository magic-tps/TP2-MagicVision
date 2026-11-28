package com.example.mi_app

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel

/** Discovery never opens a camera or requests permission. Only video-class USB is listed. */
class CameraCatalogBridge(private val context: Context, messenger: BinaryMessenger) : EventChannel.StreamHandler {
    private val methods = MethodChannel(messenger, "magicvision/camera_catalog")
    private val events = EventChannel(messenger, "magicvision/camera_devices")
    private var sink: EventChannel.EventSink? = null
    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val cameraCallback = object : CameraManager.AvailabilityCallback() {
        override fun onCameraAvailable(cameraId: String) { sink?.success("devicesChanged") }
        override fun onCameraUnavailable(cameraId: String) { sink?.success("devicesChanged") }
    }
    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) { sink?.success("devicesChanged") }
    }
    init {
        val filter = IntentFilter().apply {
            addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED)
            addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
        }
        if (Build.VERSION.SDK_INT >= 33) context.registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
        else context.registerReceiver(receiver, filter)
        events.setStreamHandler(this)
        cameraManager.registerAvailabilityCallback(cameraCallback, Handler(Looper.getMainLooper()))
        methods.setMethodCallHandler { call, result ->
            try {
                when (call.method) {
                    "usbDevices" -> {
                        val usb = context.getSystemService(Context.USB_SERVICE) as UsbManager
                        result.success(usb.deviceList.values.filter { d ->
                            d.deviceClass == UsbConstants.USB_CLASS_VIDEO ||
                                (0 until d.interfaceCount).any { d.getInterface(it).interfaceClass == UsbConstants.USB_CLASS_VIDEO }
                        }.map { d -> mapOf(
                            "device_name" to d.deviceName, "port" to d.deviceName.substringAfterLast('/'),
                            "vendor_id" to d.vendorId, "product_id" to d.productId,
                            "label" to "${d.productName ?: "Cámara USB UVC"} (${d.vendorId}:${d.productId})",
                            "permission" to usb.hasPermission(d)
                        ) })
                    }
                    "internalModes" -> {
                        val cameras = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
                        result.success(cameras.cameraIdList.associateWith { id ->
                            val characteristics = cameras.getCameraCharacteristics(id)
                            val configs = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                            (configs?.getOutputSizes(ImageFormat.YUV_420_888)?.toList() ?: emptyList())
                                .distinctBy { "${it.width}:${it.height}" }
                                .sortedBy { it.width.toLong() * it.height }
                                .map { mapOf("width" to it.width, "height" to it.height, "format" to "YUV420") }
                        })
                    }
                    else -> result.notImplemented()
                }
            } catch (_: Exception) {
                result.error("camera_catalog", "Android no permite consultar las cámaras. Revisa los permisos.", null)
            }
        }
    }
    fun destroy() {
        cameraManager.unregisterAvailabilityCallback(cameraCallback)
        context.unregisterReceiver(receiver)
        methods.setMethodCallHandler(null)
        events.setStreamHandler(null)
        sink = null
    }
    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) { sink = events; sink?.success("devicesChanged") }
    override fun onCancel(arguments: Any?) { sink = null }
}
