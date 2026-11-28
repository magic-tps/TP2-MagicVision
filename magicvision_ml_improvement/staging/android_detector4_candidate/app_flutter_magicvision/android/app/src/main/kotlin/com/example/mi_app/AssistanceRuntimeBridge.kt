package com.example.mi_app

import android.app.Activity
import android.content.Intent
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.view.WindowManager
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel

class AssistanceRuntimeBridge(private val activity: Activity, messenger: BinaryMessenger) : EventChannel.StreamHandler {
    private val methods = MethodChannel(messenger, "magicvision/assistance_runtime")
    private val events = EventChannel(messenger, "magicvision/assistance_runtime_events")
    private val main = Handler(Looper.getMainLooper())
    private var sink: EventChannel.EventSink? = null
    var visible = true
    var onStoppedInBackground: (() -> Unit)? = null
    private var destroyed = false
    init {
        events.setStreamHandler(this)
        AssistanceRuntimeService.observer = { active, reason ->
            if (!active && !visible) onStoppedInBackground?.invoke()
            if (!destroyed) sink?.success(mapOf("background_active" to active, "reason" to reason))
        }
        methods.setMethodCallHandler { call, result ->
            if (call.method != "configure") { result.notImplemented(); return@setMethodCallHandler }
            if (call.argument<Boolean>("keep_screen_on") == true) activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            else activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            val active = call.argument<Boolean>("background") == true
            val intent = Intent(activity, AssistanceRuntimeService::class.java)
            if (!active) {
                activity.stopService(intent)
                result.success(mapOf("background_active" to false))
            } else if (!visible && !AssistanceRuntimeService.running) {
                result.error("foreground_required", "Abre MagicVision y activa la asistencia antes de bloquear.", null)
            } else {
                try {
                    if (visible) {
                        AssistanceRuntimeService.lastError = null
                        if (Build.VERSION.SDK_INT >= 26) activity.startForegroundService(intent) else activity.startService(intent)
                    }
                    awaitService(result, 0)
                } catch (_: Exception) {
                    result.error("background_unavailable", "Android no permitió iniciar la asistencia con pantalla bloqueada.", null)
                }
            }
        }
    }
    private fun awaitService(result: MethodChannel.Result, attempt: Int) {
        if (destroyed) { result.error("disposed", "Aplicación cerrada", null); return }
        if (AssistanceRuntimeService.running) result.success(mapOf("background_active" to true))
        else if (AssistanceRuntimeService.lastError != null || attempt >= 50) result.error("background_unavailable",
            AssistanceRuntimeService.lastError ?: "No se pudo activar el servicio de asistencia.", null)
        else main.postDelayed({ awaitService(result, attempt + 1) }, 50)
    }
    fun destroy() {
        destroyed = true
        activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        activity.stopService(Intent(activity, AssistanceRuntimeService::class.java))
        AssistanceRuntimeService.observer = null
        methods.setMethodCallHandler(null)
        events.setStreamHandler(null)
        sink = null
    }
    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
        sink = events; sink?.success(mapOf("background_active" to AssistanceRuntimeService.running))
    }
    override fun onCancel(arguments: Any?) { sink = null }
}
