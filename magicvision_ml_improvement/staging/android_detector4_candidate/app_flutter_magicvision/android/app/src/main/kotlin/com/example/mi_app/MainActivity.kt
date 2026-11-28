package com.example.mi_app

import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.content.res.Configuration
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    private var liveSemantic: LiveSemanticBridge? = null
    private var usbCamera: UsbCameraBridge? = null
    private var audioChannel: MethodChannel? = null
    private var localInference: LocalInferenceBridge? = null
    private var cameraCatalog: CameraCatalogBridge? = null
    private var persistentCamera: PersistentCameraBridge? = null
    private var assistanceRuntime: AssistanceRuntimeBridge? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        cameraCatalog = CameraCatalogBridge(this, flutterEngine.dartExecutor.binaryMessenger)
        assistanceRuntime = AssistanceRuntimeBridge(this, flutterEngine.dartExecutor.binaryMessenger)
        val live = LiveSemanticBridge(this, flutterEngine.dartExecutor.binaryMessenger)
        liveSemantic = live
        persistentCamera = PersistentCameraBridge(this, flutterEngine.dartExecutor.binaryMessenger, flutterEngine.renderer, live)
        localInference = LocalInferenceBridge(this, flutterEngine.dartExecutor.binaryMessenger)
        usbCamera = UsbCameraBridge(this, flutterEngine.dartExecutor.binaryMessenger, flutterEngine.renderer, live)
        assistanceRuntime?.onStoppedInBackground = {
            persistentCamera?.suspendCamera()
            usbCamera?.suspendCamera()
        }
        audioChannel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "magicvision/audio_input").also { channel ->
            channel.setMethodCallHandler { call, result ->
                if (call.method != "inputDevices") {
                    result.notImplemented()
                } else {
                    val manager = getSystemService(Context.AUDIO_SERVICE) as AudioManager
                    val inputs = manager.getDevices(AudioManager.GET_DEVICES_INPUTS)
                    val usb = inputs.filter { it.type == AudioDeviceInfo.TYPE_USB_DEVICE || it.type == AudioDeviceInfo.TYPE_USB_HEADSET }
                    result.success(mapOf("usb_available" to usb.isNotEmpty(), "explicit_selection" to false,
                        "devices" to inputs.map { mapOf("id" to it.id, "type" to it.type, "name" to it.productName.toString()) }))
                }
            }
        }
    }

    override fun onStop() {
        assistanceRuntime?.visible = false
        if (AssistanceRuntimeService.running) {
            persistentCamera?.setPreviewVisible(false)
            usbCamera?.setPreviewVisible(false)
        } else {
            usbCamera?.suspendCamera()
            persistentCamera?.suspendCamera()
        }
        super.onStop()
    }

    override fun onStart() {
        super.onStart()
        assistanceRuntime?.visible = true
        usbCamera?.resumeCamera()
        persistentCamera?.resumeCamera()
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        persistentCamera?.setPreviewVisible(assistanceRuntime?.visible != false)
    }

    override fun cleanUpFlutterEngine(flutterEngine: FlutterEngine) {
        assistanceRuntime?.destroy()
        assistanceRuntime = null
        persistentCamera?.destroy()
        persistentCamera = null
        cameraCatalog?.destroy()
        cameraCatalog = null
        localInference?.destroy()
        localInference = null
        usbCamera?.destroy()
        usbCamera = null
        liveSemantic?.destroy()
        liveSemantic = null
        audioChannel?.setMethodCallHandler(null)
        audioChannel = null
        super.cleanUpFlutterEngine(flutterEngine)
    }
}
