package com.example.mi_app

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager

/** Started only by a visible, user-activated assistance session. Never on boot. */
class AssistanceRuntimeService : Service() {
    companion object {
        const val STOP = "com.example.mi_app.STOP_ASSISTANCE"
        const val CHANNEL = "magicvision_active_assistance"
        const val NOTIFICATION = 4101
        @Volatile var running = false
        @Volatile var lastError: String? = null
        var observer: ((Boolean, String?) -> Unit)? = null
        private fun publish(active: Boolean, reason: String?) {
            running = active
            Handler(Looper.getMainLooper()).post { observer?.invoke(active, reason) }
        }
    }
    private var wakeLock: PowerManager.WakeLock? = null
    private val handler = Handler(Looper.getMainLooper())
    private val renew = object : Runnable {
        override fun run() {
            if (!running) return
            wakeLock?.let { if (it.isHeld) it.release(); it.acquire(60 * 60 * 1000L) }
            handler.postDelayed(this, 30 * 60 * 1000L)
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == STOP) {
            publish(false, "user_stop")
            stopSelf()
            return START_NOT_STICKY
        }
        try {
            if (Build.VERSION.SDK_INT >= 26) {
                getSystemService(NotificationManager::class.java).createNotificationChannel(
                    NotificationChannel(CHANNEL, "Asistencia visual activa", NotificationManager.IMPORTANCE_LOW)
                        .apply { description = "Cámara y alertas de MagicVision durante la asistencia" }
                )
            }
            val open = PendingIntent.getActivity(this, 0,
                Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
            val stop = PendingIntent.getService(this, 1,
                Intent(this, AssistanceRuntimeService::class.java).setAction(STOP),
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
            val builder = if (Build.VERSION.SDK_INT >= 26) Notification.Builder(this, CHANNEL) else Notification.Builder(this)
            val notification = builder.setSmallIcon(android.R.drawable.ic_menu_view)
                .setContentTitle("MagicVision: asistencia activa")
                .setContentText("La cámara y las alertas continúan con la pantalla bloqueada.")
                .setContentIntent(open).setOngoing(true).setOnlyAlertOnce(true)
                .setCategory(Notification.CATEGORY_SERVICE)
                .addAction(Notification.Action.Builder(android.R.drawable.ic_media_pause, "Detener", stop).build()).build()
            if (Build.VERSION.SDK_INT >= 30) {
                var types = ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
                if (Build.VERSION.SDK_INT >= 30 && checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    types = types or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                }
                startForeground(NOTIFICATION, notification, types)
            } else startForeground(NOTIFICATION, notification)
            lastError = null
            val manager = getSystemService(POWER_SERVICE) as PowerManager
            if (wakeLock == null) wakeLock = manager.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "MagicVision:assistance").apply { setReferenceCounted(false) }
            publish(true, null)
            handler.removeCallbacks(renew)
            renew.run()
        } catch (_: Exception) {
            lastError = "Android no permitió mantener la asistencia en segundo plano. Abre la app y reanuda."
            publish(false, lastError)
            stopSelf()
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        handler.removeCallbacks(renew)
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
        publish(false, if (lastError != null) lastError else "service_stopped")
        super.onDestroy()
    }
    override fun onTaskRemoved(rootIntent: Intent?) { stopSelf(); super.onTaskRemoved(rootIntent) }
    override fun onBind(intent: Intent?): IBinder? = null
}
