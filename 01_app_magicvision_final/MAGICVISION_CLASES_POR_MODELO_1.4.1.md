# MagicVision 1.4.1 — clases por modelo

Actualización del 21 de noviembre de 2026. Versión `1.4.1+11`, Android API24+, ARM64, paquete `com.example.mi_app.dualmode`.

## Usar la selección

Abre **⋮ → Clases por modelo**, o toca el selector de modelo y **Elegir clases** debajo del modelo que quieras configurar.

- **Modelo 1:** personas, tachos de basura, escaleras y puertas.
- **Modelo 2:** las 22 clases de su detector.

Marca las clases que quieres reconocer y desmarca las que quieres omitir. Puedes activar o desactivar todas; el Modelo 2 incluye un buscador. Las preferencias se guardan automáticamente y por separado, incluso al cerrar la aplicación. Editar la pestaña de otro modelo no cambia el modelo que está en uso.

Las clases desactivadas se eliminan de los resultados, máscaras, cajas, etiquetas y avisos de voz. Un cambio invalida las capturas pendientes y elimina el resultado anterior. El panel refleja también cambios hechos por voz en el modelo activo.

Si desactivas todas, se detiene el análisis de objetos y aparece **Sin clases activas** con el botón **Elegir clases**. La cámara y la lectura de texto permanecen disponibles. Los comandos de voz para clases ausentes del Modelo 1 indican que están disponibles en el Modelo 2.

La selección es un filtro de resultados; no reentrena los modelos ni elimina canales de sus redes. No se incorporaron datos nuevos ni cambiaron pesos, confianza, políticas, segmentación, profundidad o geometría de la cámara. Se conservaron las selecciones y demás preferencias anteriores.

## Verificación

- **286 pruebas Flutter aprobadas**; una integración remota TLS optativa omitida.
- Análisis Flutter sin incidencias y APK release compilada y firmada.
- Pruebas de guardado independiente, reinicio, cambios rápidos entre pestañas, edición del modelo inactivo, fallos y reintentos de persistencia, sincronización por voz, texto ampliado y filtrado de máscaras/avisos.
- Todos los archivos de modelos del APK coinciden con 1.4.0. Las fuentes nativas y de inferencia permanecen iguales; mantienen la evidencia de las 11 pruebas nativas aprobadas de esa versión, sin repetirlas para este cambio de interfaz/preferencias.

Capturas de los widgets de prueba: `../magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision/build/class_selection_review/model1.png` y `model2.png`. No son capturas del teléfono.

No había un dispositivo conectado por ADB al cierre. Esta APK aún requiere comprobación física en el celular.

## Instalar

APK: `MagicVision_1.4.1_CLASES_POR_MODELO.apk`.

SHA256: `57a655ba59b044cd7fc0b809f1bae931cb635cadf3edb4f3a2b92b263659560d`.

Con el celular conectado por USB y la depuración autorizada, ejecuta:

```powershell
& "C:\Users\User\Desktop\Tomas\Tesis\01_app_magicvision_final\Instalar_MagicVision_Clases.ps1"
```

El instalador comprueba el checksum, actualiza sin borrar datos, confirma `1.4.1+11` y abre MagicVision. Si hay varios dispositivos, añade `-DeviceId SERIAL`.

Fuente activa: `../magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision`. Las fuentes estables y las APK anteriores permanecen preservadas. Respaldo de 1.4.0 y verificación de esta entrega: `../magicvision_ml_improvement/staging/per_model_classes_20261121/`.

Para compilar, usa `magicvision_ml_improvement/scripts/build_dual_android.ps1 -RunChecks`. La verificación de esta entrega se reproduce desde la raíz de Tesis con `python magicvision_ml_improvement/scripts/verify_model_class_release.py`.
