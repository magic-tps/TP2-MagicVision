param(
  [string]$OutputPath
)

$ErrorActionPreference = 'Stop'
$workspaceRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutputPath)) {
  $OutputPath = Join-Path $workspaceRoot '03_documentacion\INVENTARIO_MAESTRO_COMPLETO.md'
} elseif (-not [IO.Path]::IsPathRooted($OutputPath)) {
  $OutputPath = Join-Path $workspaceRoot $OutputPath
}

$outputFullPath = [IO.Path]::GetFullPath($OutputPath)
$workspaceFullPath = [IO.Path]::GetFullPath($workspaceRoot)
if (-not $outputFullPath.StartsWith($workspaceFullPath + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
  throw "El inventario debe escribirse dentro del workspace: $workspaceFullPath"
}

$outputDirectory = Split-Path -Parent $outputFullPath
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$temporaryPath = Join-Path ([IO.Path]::GetTempPath()) ('magicvision_inventory_' + [guid]::NewGuid().ToString('N') + '.md')

function Format-Bytes([long]$Bytes) {
  if ($Bytes -ge 1TB) { return ('{0:N2} TiB' -f ($Bytes / 1TB)) }
  if ($Bytes -ge 1GB) { return ('{0:N2} GiB' -f ($Bytes / 1GB)) }
  if ($Bytes -ge 1MB) { return ('{0:N2} MiB' -f ($Bytes / 1MB)) }
  if ($Bytes -ge 1KB) { return ('{0:N2} KiB' -f ($Bytes / 1KB)) }
  return "$Bytes B"
}

function Escape-Markdown([string]$Value) {
  if ($null -eq $Value) { return '' }
  return $Value.Replace('|', '\|').Replace("`r", '').Replace("`n", ' ')
}

function Relative-Path([string]$FullName) {
  $absolute = [IO.Path]::GetFullPath($FullName)
  $prefix = $workspaceFullPath.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
  if (-not $absolute.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Ruta fuera del workspace: $absolute"
  }
  return $absolute.Substring($prefix.Length).Replace('\', '/')
}

function Get-TopLevelName([string]$RelativePath) {
  $separator = $RelativePath.IndexOf('/')
  if ($separator -lt 0) { return '(raíz)' }
  return $RelativePath.Substring(0, $separator)
}

function Get-Category([string]$RelativePath) {
  if ($RelativePath -match '^01_app_magicvision_final/') { return 'Aplicación y entregables Android' }
  if ($RelativePath -match '^02_paper_metricas_modelo_final/') { return 'Material del paper' }
  if ($RelativePath -match '^03_documentacion/') { return 'Documentación y evidencia consolidada' }
  if ($RelativePath -match '^04_entregables/') { return 'Paquetes de distribución y AWS' }
  if ($RelativePath -match '^05_modelos_base/') { return 'Modelos base' }
  if ($RelativePath -match '^90_respaldos/') { return 'Respaldos históricos' }
  if ($RelativePath -match '^91_herramientas/') { return 'Herramientas auxiliares' }
  if ($RelativePath -match '^magicvision_ml_improvement/') { return 'Machine learning, datasets y evaluación' }
  if ($RelativePath -match '^\.android_tools/') { return 'Toolchain Flutter/Android portable' }
  if ($RelativePath -match '^\.venv_') { return 'Entorno virtual Python' }
  if ($RelativePath -match '^\.campus22_packages/') { return 'Paquetes Python portables de Campus22' }
  if ($RelativePath -match '^\.local_onnx_packages/') { return 'Paquetes locales ONNX' }
  if ($RelativePath -match '^\.pytest_cache/') { return 'Caché de pytest' }
  if ($RelativePath -match '^\.vscode/') { return 'Configuración del editor' }
  return 'Archivo o carpeta de la raíz'
}

function Get-FileRole([string]$RelativePath) {
  $normalized = $RelativePath.Replace('\', '/').ToLowerInvariant()
  $extension = [IO.Path]::GetExtension($normalized)
  $name = [IO.Path]::GetFileName($normalized)

  if ($normalized -match '(^|/)(\.venv[^/]*|site-packages|test_deps)/') {
    return 'Archivo de entorno o dependencia Python de terceros'
  }
  if ($normalized.StartsWith('.android_tools/')) {
    return 'Archivo del toolchain portátil Flutter/Android/JDK'
  }
  if ($normalized -match '(^|/)(build|\.dart_tool|\.gradle|\.kotlin|__pycache__|\.pytest_cache)/') {
    return 'Artefacto generado, caché o salida de compilación'
  }
  if ($normalized.StartsWith('90_respaldos/')) {
    return 'Archivo histórico de respaldo'
  }
  if ($normalized.StartsWith('03_documentacion/consolidado/')) {
    return 'Copia, evidencia o artefacto de la entrega consolidada'
  }
  if ($normalized.Contains('/datasets/')) {
    if ($name -eq 'manifest.jsonl' -or $extension -eq '.jsonl') { return 'Manifiesto de dataset, procedencia y trazabilidad' }
    if ($normalized.Contains('/labels/') -and $extension -eq '.txt') { return 'Etiqueta YOLO normalizada de una imagen' }
    if ($normalized.Contains('/images/') -and $extension -match '^\.(jpg|jpeg|png|webp|bmp)$') { return 'Imagen de dataset para entrenamiento, validación o prueba' }
    if ($name -eq 'data.yaml' -or $name -eq 'data.yml') { return 'Configuración YOLO de rutas, splits y clases' }
    if ($name -eq 'index.html') { return 'Interfaz HTML para revisión o inspección del dataset' }
    if ($extension -match '^\.(csv|parquet|xml)$') { return 'Datos tabulares o anotaciones de una fuente externa' }
    if ($extension -match '^\.(jpg|jpeg|png|webp|bmp)$') { return 'Imagen, miniatura o evidencia asociada al dataset' }
  }

  switch ($extension) {
    '.dart' { return 'Código fuente Dart/Flutter' }
    '.py' { return 'Código, prueba o herramienta Python' }
    '.pyi' { return 'Declaración de tipos Python' }
    '.pyc' { return 'Bytecode Python generado' }
    '.kt' { return 'Código fuente Kotlin/Android' }
    '.java' { return 'Código fuente Java/Android o dependencia' }
    '.swift' { return 'Código fuente Swift de plataforma' }
    '.c' { return 'Código fuente C propio o de dependencia' }
    '.cc' { return 'Código fuente C++ propio o de dependencia' }
    '.cpp' { return 'Código fuente C++ propio o de dependencia' }
    '.h' { return 'Cabecera C/C++ propia o de dependencia' }
    '.hpp' { return 'Cabecera C++ propia o de dependencia' }
    '.md' { return 'Documento Markdown, guía, informe o licencia' }
    '.txt' { return 'Texto, lista, etiqueta, metadato o licencia' }
    '.json' { return 'Configuración, contrato, metadato o resultado JSON' }
    '.jsonl' { return 'Registros o manifiesto JSON Lines' }
    '.yaml' { return 'Configuración YAML' }
    '.yml' { return 'Configuración YAML' }
    '.xml' { return 'Configuración, anotación o recurso XML' }
    '.csv' { return 'Tabla CSV de datos, métricas o inventario' }
    '.xlsx' { return 'Libro Excel de contrato, datos o evidencia' }
    '.parquet' { return 'Dataset tabular Parquet' }
    '.jpg' { return 'Imagen JPEG, figura, muestra o artefacto visual' }
    '.jpeg' { return 'Imagen JPEG, figura, muestra o artefacto visual' }
    '.png' { return 'Imagen PNG, recurso de interfaz, figura o evidencia' }
    '.svg' { return 'Gráfico o recurso vectorial SVG' }
    '.onnx' { return 'Modelo de machine learning en formato ONNX' }
    '.pt' { return 'Checkpoint o pesos PyTorch/YOLO' }
    '.tflite' { return 'Modelo TensorFlow Lite histórico o exportado' }
    '.weights' { return 'Fragmento de pesos de modelo' }
    '.npy' { return 'Tensor o matriz NumPy' }
    '.npz' { return 'Colección comprimida de tensores NumPy' }
    '.apk' { return 'Paquete instalable Android' }
    '.aab' { return 'Android App Bundle' }
    '.zip' { return 'Archivo comprimido, entrega, paquete o instalador' }
    '.gz' { return 'Archivo comprimido GZip o paquete de modelo' }
    '.sha256' { return 'Checksum SHA-256 de verificación' }
    '.log' { return 'Log de ejecución, build, prueba o integración' }
    '.html' { return 'Página o informe HTML' }
    '.pdf' { return 'Documento PDF' }
    '.docx' { return 'Documento Word' }
    '.cmd' { return 'Lanzador o script de Windows CMD' }
    '.bat' { return 'Script de Windows Batch' }
    '.ps1' { return 'Script PowerShell de automatización' }
    '.sh' { return 'Script de shell Unix' }
    '.gradle' { return 'Configuración de build Gradle' }
    '.kts' { return 'Script Kotlin/Gradle' }
    '.lock' { return 'Archivo de bloqueo de dependencias' }
    '.so' { return 'Biblioteca nativa compartida de dependencia' }
    '.dll' { return 'Biblioteca dinámica Windows de dependencia' }
    '.lib' { return 'Biblioteca estática/importación de dependencia' }
    '.a' { return 'Biblioteca estática nativa de dependencia' }
    '.exe' { return 'Ejecutable de herramienta o dependencia' }
    '.jar' { return 'Biblioteca Java/Android' }
    '.aar' { return 'Biblioteca Android AAR' }
    '.class' { return 'Bytecode Java compilado' }
    '.dex' { return 'Bytecode Android DEX generado' }
    '.whl' { return 'Paquete wheel Python para instalación offline' }
    default {
      if ([string]::IsNullOrWhiteSpace($extension)) { return 'Archivo sin extensión; binario, ejecutable o metadato' }
      return ('Archivo de tipo {0}' -f $extension)
    }
  }
}

$allItems = Get-ChildItem -LiteralPath $workspaceFullPath -Force -Recurse -ErrorAction SilentlyContinue |
  Where-Object { [IO.Path]::GetFullPath($_.FullName) -ne $outputFullPath }
$rootItems = Get-ChildItem -LiteralPath $workspaceFullPath -Force -ErrorAction Stop |
  Where-Object { [IO.Path]::GetFullPath($_.FullName) -ne $outputFullPath }
$items = @($rootItems) + @($allItems)

# Get-ChildItem -Recurse ya devuelve los hijos inmediatos; se eliminan duplicados
# introducidos por la suma explícita de la raíz.
$seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$uniqueItems = [Collections.Generic.List[IO.FileSystemInfo]]::new()
foreach ($item in $items) {
  if ($seen.Add([IO.Path]::GetFullPath($item.FullName))) {
    $uniqueItems.Add($item)
  }
}

$files = @($uniqueItems | Where-Object { -not $_.PSIsContainer })
$directories = @($uniqueItems | Where-Object { $_.PSIsContainer })
$totalBytes = [long](($files | Measure-Object -Property Length -Sum).Sum)
$generatedAt = Get-Date

$topStats = @{}
$extensionStats = @{}
$categoryStats = @{}
foreach ($file in $files) {
  $relative = Relative-Path $file.FullName
  $top = Get-TopLevelName $relative
  $extension = if ([string]::IsNullOrWhiteSpace($file.Extension)) { '(sin extensión)' } else { $file.Extension.ToLowerInvariant() }
  $category = Get-Category $relative
  foreach ($entry in @(@($topStats, $top), @($extensionStats, $extension), @($categoryStats, $category))) {
    $dictionary = $entry[0]
    $key = [string]$entry[1]
    if (-not $dictionary.ContainsKey($key)) {
      $dictionary[$key] = [pscustomobject]@{ Files = 0L; Bytes = 0L }
    }
    $dictionary[$key].Files++
    $dictionary[$key].Bytes += [long]$file.Length
  }
}

$writer = [IO.StreamWriter]::new($temporaryPath, $false, [Text.UTF8Encoding]::new($false))
try {
  $writer.WriteLine('# Inventario maestro y descripción total del proyecto MagicVision')
  $writer.WriteLine()
  $writer.WriteLine(('> Inventario generado automáticamente el {0} (America/Lima). Incluye todos los elementos presentes en el workspace, incluidos archivos ocultos, datasets, builds, paquetes instalados y entornos virtuales. El propio archivo de inventario se menciona de forma explícita, pero se excluye de sus conteos para evitar una autorreferencia imposible.' -f $generatedAt.ToString('yyyy-MM-dd HH:mm:ss')))
  $writer.WriteLine()
  $writer.WriteLine('## Alcance y criterio')
  $writer.WriteLine()
  $writer.WriteLine('Este documento cumple dos funciones: explica la arquitectura y el propósito de cada bloque del proyecto, y proporciona un anexo exhaustivo con cada carpeta y archivo. Una entrada en el anexo no implica que sea código fuente activo: se distinguen código, datos, artefactos generados, dependencias, herramientas y copias históricas.')
  $writer.WriteLine()
  $writer.WriteLine(('- Workspace: `{0}`' -f (Escape-Markdown $workspaceFullPath)))
  $writer.WriteLine('- Este inventario: `03_documentacion/INVENTARIO_MAESTRO_COMPLETO.md`')
  $writer.WriteLine(('- Carpetas encontradas: **{0:N0}**' -f $directories.Count))
  $writer.WriteLine(('- Archivos encontrados, sin contar este MD: **{0:N0}**' -f $files.Count))
  $writer.WriteLine(('- Elementos totales inventariados: **{0:N0}**' -f ($directories.Count + $files.Count)))
  $writer.WriteLine(('- Tamaño lógico acumulado de archivos: **{0}** ({1:N0} bytes)' -f (Format-Bytes $totalBytes), $totalBytes))
  $writer.WriteLine()

  $writer.WriteLine('## Resumen ejecutivo')
  $writer.WriteLine()
  $writer.WriteLine('MagicVision es una tesis de asistencia visual con una aplicación Flutter/Android, inferencia local ONNX, una alternativa histórica de inferencia AWS, reglas CERM para transformar detecciones en alertas, herramientas de entrenamiento YOLO y un corpus documental amplio. La app activa vive en `01_app_magicvision_final/app_flutter_magicvision`; el trabajo de datos y entrenamiento está en `magicvision_ml_improvement`; el paper usa `02_paper_metricas_modelo_final`; las pruebas, informes y contratos están en `03_documentacion`.')
  $writer.WriteLine()
  $writer.WriteLine('La aplicación actual utiliza modelos YOLO26m Campus22 y Depth en formato ONNX. La cámara interna es la opción predeterminada y la asistencia puede describir objetos y peligros de forma continua. Se conservan OCR, voz, GPS, contactos, SOS, historial y componentes históricos de VLM/AWS. Los respaldos de etapas anteriores se mantienen aislados en `90_respaldos` y no deben confundirse con el código activo.')
  $writer.WriteLine()

  $writer.WriteLine('## Cómo ejecutar y verificar')
  $writer.WriteLine()
  $writer.WriteLine('- App: abrir `01_app_magicvision_final/app_flutter_magicvision`, ejecutar `flutter pub get`, `flutter analyze`, `flutter test` y luego `flutter run`.')
  $writer.WriteLine('- Preflight de entrenamiento: ejecutar `ENTRENAR_CAMPUS22.cmd --check` desde la raíz.')
  $writer.WriteLine('- Entrenamiento: ejecutar `ENTRENAR_CAMPUS22.cmd`; utiliza el entorno `.venv_campus22` si está disponible.')
  $writer.WriteLine('- Instrucciones: consultar `COMO_ENTRENAR_CAMPUS22.md`, `LEEME_ESTRUCTURA.md` y el `README.md` de la raíz.')
  $writer.WriteLine()

  $writer.WriteLine('## Descripción detallada de los bloques')
  $writer.WriteLine()
  $writer.WriteLine('### 1. Aplicación final y APK (`01_app_magicvision_final`)')
  $writer.WriteLine()
  $writer.WriteLine('Contiene dos APK finales con sus archivos SHA-256 y el proyecto Flutter completo. En `app_flutter_magicvision` están el código Dart, la integración Android/Kotlin, configuraciones de iOS/macOS/web, pruebas unitarias y de widgets, backend Python histórico, scripts AWS, modelos y assets locales, herramientas de exportación/verificación, documentación y artefactos de build. El punto de entrada de la app es `lib/main.dart`.')
  $writer.WriteLine()
  $writer.WriteLine('La capa funcional se divide en fuentes de cámara y audio, modelos de dominio, configuración de inferencia, servicios de captura, preprocesamiento, inferencia, profundidad, CERM/riesgo, narración, voz y persistencia. El puente nativo Android ejecuta ONNX Runtime. `assets/models` contiene etiquetas, metadatos y modelos empaquetados. `test` contiene la regresión Dart/Flutter; `integration_test` cubre el flujo Android real; `backend` y `scripts/aws` conservan el camino remoto histórico.')
  $writer.WriteLine()
  $writer.WriteLine('Datos concretos: paquete `mi_app`, versión `1.1.1+3`, SDK Dart `^3.9.2`, entrada `lib/main.dart` e interfaz `lib/ui/vision_workspace.dart`. La plataforma principal es Android, aunque se conserva scaffolding para iOS, Linux, macOS, web y Windows. El flujo actual es `cámara → preprocesamiento → YOLO26m Campus22 ONNX → YOLO26m Depth → CERM → interfaz/TTS/historial`.')
  $writer.WriteLine()
  $writer.WriteLine('`assets/models/best.onnx` es el detector Campus22 FP32 de 22 clases y `assets/models/yolo26m-depth.onnx` es el modelo de profundidad. `assets/mobilevlm/lfm2-vl-1.6b` conserva físicamente el VLM histórico y explica gran parte del tamaño de assets. En Android, `MainActivity.kt` registra canales nativos, `LocalInferenceBridge.kt` integra ONNX Runtime y `UsbCameraBridge.kt` atiende UVC/USB. La última regresión ejecutada antes de este inventario obtuvo 117 pruebas aprobadas y una integración real omitida intencionalmente.')
  $writer.WriteLine()
  $writer.WriteLine('La carpeta `build` y `.dart_tool` son generadas por Flutter/Gradle y pueden reconstruirse; no constituyen fuente autoritativa. Los logs `integration_*`, `gradle_threads.log` y artefactos similares documentan ejecuciones previas.')
  $writer.WriteLine()

  $writer.WriteLine('### 2. Material del paper (`02_paper_metricas_modelo_final`)')
  $writer.WriteLine()
  $writer.WriteLine('Reúne figuras numeradas, CSV/YAML con métricas del entrenamiento y textos de apoyo. Incluye curvas de resultados, matrices de confusión, curvas precisión-recall/F1/confianza, distribución de etiquetas y mosaicos de validación con etiquetas reales y predicciones. `captions_figuras.md` aporta pies de figura y `README.md` explica el conjunto.')
  $writer.WriteLine()
  $writer.WriteLine('Este bloque corresponde al experimento histórico YOLO26m de 10 clases, 80 épocas, batch 8 e imagen 640. La mejor época por mAP50-95 fue la 50: mAP50 0,58750, mAP50-95 0,35306, precisión 0,68426 y recall 0,55655. No son métricas del detector Campus22 vigente.')
  $writer.WriteLine()

  $writer.WriteLine('### 3. Documentación (`03_documentacion`)')
  $writer.WriteLine()
  $writer.WriteLine('Separa informes técnicos, diseño del dataset, validación, contratos, administración y una entrega consolidada. `informes` describe el estado de la app, la inferencia local, diagnóstico y mejora del modelo. `diseno_dataset` conserva decisiones de clases, ampliaciones, distribución y entrenamiento Campus22. `validacion` contiene evidencia de interfaz y dispositivo S25. `contratos` reúne las matrices CERM y catálogos de entradas/salidas en Markdown y Excel. `consolidado` contiene el informe maestro multiformato, fuentes copiadas, evidencia, inventarios y manifiestos de una entrega anterior.')
  $writer.WriteLine()

  $writer.WriteLine('### 4. Entregables (`04_entregables`)')
  $writer.WriteLine()
  $writer.WriteLine('Contiene paquetes ZIP de despliegue AWS en variantes estándar y CUDA 11.8, cada uno acompañado por su SHA-256. Son artefactos de distribución; el código editable correspondiente vive principalmente dentro de la app.')
  $writer.WriteLine()

  $writer.WriteLine('### 5. Modelos base (`05_modelos_base`)')
  $writer.WriteLine()
  $writer.WriteLine('Conserva `yolo26n.pt`, un peso base separado de los checkpoints entrenados y de los modelos ONNX activos de la app.')
  $writer.WriteLine()

  $writer.WriteLine('### 6. Machine learning (`magicvision_ml_improvement`)')
  $writer.WriteLine()
  $writer.WriteLine('Es el workspace de adquisición, preparación, revisión, entrenamiento y evaluación. `configs` define clases, fuentes, políticas de anotación, contratos y dataset activo. `datasets` contiene fuentes, manifests JSONL, imágenes, etiquetas YOLO, lotes de revisión HTML y las divisiones ensambladas. `training` implementa inventarios, preflight, experimentos, entrenamiento Campus22, sondeo de batch y seguimiento de progreso. `evaluation` compara modelos y subgrupos y produce informes. `tests` valida contratos, datos, peligros, evaluación y utilidades. `models` contiene pesos base; `training/runs` guarda ejecuciones y checkpoints; `reports` conserva resultados, auditorías y páginas de calidad.')
  $writer.WriteLine()
  $writer.WriteLine('El dataset completo usado por el lanzador es `datasets/campus22_full_existing_v1`, con 24.226 registros: 16.570 de entrenamiento, 5.238 de validación y 2.418 de prueba. Reúne 5.104 imágenes heredadas y 19.122 añadidas; 998 tienen revisión humana explícita y 23.228 conservan anotaciones heredadas. `fire_extinguisher` no aparece en validación/prueba. El preflight actual termina con `ready: true`, pero esto no convierte los datos heredados en un benchmark completamente revisado.')
  $writer.WriteLine()
  $writer.WriteLine('El contrato objetivo `magicvision-campus22-v1` ordena estas clases: person, car, motorcycle, bus, bicycle, stairs, pothole, pole, traffic_sign, obstacle, trash_can, ramp, curb_step, door, glass_door, chair, table_desk, backpack, construction_barrier, handrail, cone y fire_extinguisher. El inventario candidato formal tiene 24.770 imágenes únicas y sigue marcado como no listo para un release plenamente revisado. Cable, wet_floor y elevator fueron retiradas del contrato histórico de 25 clases.')
  $writer.WriteLine()
  $writer.WriteLine('El run completo principal es `training/runs/campus22_yolo26m_20260924T095615105578Z`: 98 épocas antes de early stopping, unas 19,12 horas, mejor época 78, precisión 0,57324, recall 0,44303, mAP50 0,45257 y mAP50-95 0,26854. Son resultados experimentales sobre anotaciones mayoritariamente heredadas, no una certificación de desempeño real.')
  $writer.WriteLine()

  $writer.WriteLine('### 7. Respaldos (`90_respaldos`)')
  $writer.WriteLine()
  $writer.WriteLine('Contiene instantáneas anteriores a migración cloud, inferencia asíncrona AWS, ONNX local, Campus22 local, pruebas físicas S25 e integración automática de interfaz. Son material histórico y de recuperación. No deben ejecutarse como proyectos principales ni mezclarse con la app vigente.')
  $writer.WriteLine()

  $writer.WriteLine('### 8. Herramientas (`91_herramientas`)')
  $writer.WriteLine()
  $writer.WriteLine('Guarda el lanzador histórico, configuraciones locales de Ultralytics y este generador de inventario. El lanzador vigente permanece en la raíz como `ENTRENAR_CAMPUS22.cmd`.')
  $writer.WriteLine()

  $writer.WriteLine('### 9. Toolchains y entornos ocultos')
  $writer.WriteLine()
  $writer.WriteLine('- `.android_tools`: Flutter, Dart, Android SDK/NDK, utilidades, reportes y artefactos de prueba portables.')
  $writer.WriteLine('- `.venv_campus22`: entorno Python 3.14 del entrenamiento Campus22, con PyTorch, Torchvision, Ultralytics, OpenCV, NumPy, SciPy, pytest y dependencias.')
  $writer.WriteLine('- `.venv_depth_cu118`: entorno Python 3.11/CUDA 11.8 para profundidad, con PyTorch 2.7.1+cu118, Torchvision, Ultralytics y Hugging Face Hub.')
  $writer.WriteLine('- `.local_onnx_packages`: instalación local vendorizada de ONNX, ONNX Runtime, Ultralytics y dependencias.')
  $writer.WriteLine('- `.campus22_packages`: wheels offline de Torch, Torchvision, Ultralytics, OpenCV, NumPy, SciPy y dependencias.')
  $writer.WriteLine('- `.pytest_cache`: caché generada por pytest.')
  $writer.WriteLine('- `.vscode`: exclusiones y configuración del editor.')
  $writer.WriteLine()
  $writer.WriteLine('Estos árboles contienen decenas de miles de archivos de terceros. Se incluyen individualmente en el anexo por exhaustividad, pero no son código propio de MagicVision. Mover los entornos virtuales puede invalidar rutas internas.')
  $writer.WriteLine()
  $writer.WriteLine('El toolchain portátil incluye Flutter 3.35.3, Dart 3.9.2, Eclipse Temurin JDK 21, Android APIs 34/35/36, build-tools 35.0.0, NDK 27, CMake 3.22.1 y ADB. También conserva instaladores, previsualizaciones y APK de prueba; todo aparece línea por línea en los anexos.')
  $writer.WriteLine()

  $writer.WriteLine('## Clasificación de autoridad y regenerabilidad')
  $writer.WriteLine()
  $writer.WriteLine('| Tipo | Ejemplos | Tratamiento |')
  $writer.WriteLine('| --- | --- | --- |')
  $writer.WriteLine('| Fuente activa | `lib`, `android/app/src`, `backend`, `scripts`, `training`, `evaluation`, `tests`, `configs` | Editar y versionar con cuidado. |')
  $writer.WriteLine('| Datos autoritativos | manifests, imágenes, etiquetas, YAML/JSON de contrato | Preservar procedencia, splits y hashes. |')
  $writer.WriteLine('| Modelos/entregables | ONNX, PT, TFLite, APK, ZIP | Binarios grandes; validar hashes antes de distribuir. |')
  $writer.WriteLine('| Evidencia | reportes, logs, CSV, figuras, resultados y consolidado | Mantener como trazabilidad; puede describir estados históricos. |')
  $writer.WriteLine('| Generado | `build`, `.dart_tool`, `.pytest_cache`, `__pycache__` | Se puede regenerar, aunque se inventaría porque existe físicamente. |')
  $writer.WriteLine('| Dependencias | `.venv_*`, SDK, paquetes vendorizados | Código de terceros; no confundir con lógica propia. |')
  $writer.WriteLine('| Respaldo | `90_respaldos` | Solo recuperación/comparación; no ejecutar como app vigente. |')
  $writer.WriteLine()

  $writer.WriteLine('## Artefactos críticos y hashes actuales')
  $writer.WriteLine()
  $writer.WriteLine('| Ruta | Bytes | SHA-256 |')
  $writer.WriteLine('| --- | ---: | --- |')
  $keyArtifactPaths = @(
    '01_app_magicvision_final\MagicVision_1.1.0_YOLO26.apk',
    '01_app_magicvision_final\MagicVision_1.1.1_YOLO26.apk',
    '01_app_magicvision_final\app_flutter_magicvision\assets\models\best.onnx',
    '01_app_magicvision_final\app_flutter_magicvision\assets\models\yolo26m-depth.onnx',
    '04_entregables\aws\ENTREGA_MAGICVISION_AWS_20260910.zip',
    '04_entregables\aws\ENTREGA_MAGICVISION_AWS_CU118_20260919.zip',
    '05_modelos_base\yolo26n.pt',
    'magicvision_ml_improvement\models\yolo26m.pt'
  )
  foreach ($artifactRelative in $keyArtifactPaths) {
    $artifactPath = Join-Path $workspaceFullPath $artifactRelative
    if (Test-Path -LiteralPath $artifactPath -PathType Leaf) {
      $artifact = Get-Item -LiteralPath $artifactPath
      $hash = (Get-FileHash -LiteralPath $artifactPath -Algorithm SHA256).Hash.ToLowerInvariant()
      $writer.WriteLine(('| `{0}` | {1:N0} | `{2}` |' -f (Escape-Markdown $artifactRelative.Replace('\', '/')), $artifact.Length, $hash))
    }
  }
  $writer.WriteLine()

  $writer.WriteLine('## Limitaciones y advertencias registradas')
  $writer.WriteLine()
  $writer.WriteLine('- La arquitectura AWS está conservada, pero no representa necesariamente la ruta predeterminada ni un despliegue activo.')
  $writer.WriteLine('- La profundidad monocular produce estimaciones; no es una medición certificada de seguridad.')
  $writer.WriteLine('- Las métricas del paper corresponden al modelo histórico de 10 clases, no al Campus22 actual.')
  $writer.WriteLine('- Parte de Campus22 conserva anotaciones heredadas que pueden omitir objetos; las preanotaciones no son ground truth y los negativos candidatos no son negativos verificados.')
  $writer.WriteLine('- Builds, entornos, cachés y paquetes hacen que el workspace sea mucho mayor que el código propio y pueden contener rutas absolutas.')
  $writer.WriteLine('- La entrega consolidada de octubre de 2026 es una instantánea documental y sus inventarios internos describen ese momento.')
  $writer.WriteLine('- El wrapper `91_herramientas/lanzadores_anteriores/ENTRENAR/_CAMPUS22.cmd` es legado; el lanzador vigente está en la raíz.')
  $writer.WriteLine()

  $writer.WriteLine('## Estadísticas por categoría funcional')
  $writer.WriteLine()
  $writer.WriteLine('| Categoría | Archivos | Tamaño lógico |')
  $writer.WriteLine('| --- | ---: | ---: |')
  foreach ($key in ($categoryStats.Keys | Sort-Object)) {
    $stat = $categoryStats[$key]
    $writer.WriteLine(('| {0} | {1:N0} | {2} |' -f (Escape-Markdown $key), $stat.Files, (Format-Bytes $stat.Bytes)))
  }
  $writer.WriteLine()

  $writer.WriteLine('## Estadísticas por elemento superior')
  $writer.WriteLine()
  $writer.WriteLine('| Elemento | Archivos | Tamaño lógico |')
  $writer.WriteLine('| --- | ---: | ---: |')
  foreach ($key in ($topStats.Keys | Sort-Object)) {
    $stat = $topStats[$key]
    $writer.WriteLine(('| `{0}` | {1:N0} | {2} |' -f (Escape-Markdown $key), $stat.Files, (Format-Bytes $stat.Bytes)))
  }
  $writer.WriteLine()

  $writer.WriteLine('## Tipos de archivo')
  $writer.WriteLine()
  $writer.WriteLine('| Extensión | Archivos | Tamaño lógico |')
  $writer.WriteLine('| --- | ---: | ---: |')
  foreach ($key in ($extensionStats.Keys | Sort-Object { -$extensionStats[$_].Files }, { $_ })) {
    $stat = $extensionStats[$key]
    $writer.WriteLine(('| `{0}` | {1:N0} | {2} |' -f (Escape-Markdown $key), $stat.Files, (Format-Bytes $stat.Bytes)))
  }
  $writer.WriteLine()

  $writer.WriteLine('## Archivos más grandes')
  $writer.WriteLine()
  $writer.WriteLine('| Ruta | Bytes | Tamaño | Modificado |')
  $writer.WriteLine('| --- | ---: | ---: | --- |')
  foreach ($file in ($files | Sort-Object Length -Descending | Select-Object -First 200)) {
    $relative = Relative-Path $file.FullName
    $writer.WriteLine(('| `{0}` | {1:N0} | {2} | {3} |' -f (Escape-Markdown $relative), $file.Length, (Format-Bytes $file.Length), $file.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss')))
  }
  $writer.WriteLine()

  $writer.WriteLine('## Anexo A — inventario exhaustivo de todas las carpetas')
  $writer.WriteLine()
  $writer.WriteLine('Cada carpeta se lista una vez con su ruta relativa y fecha de modificación. La clasificación indica su bloque funcional principal.')
  $writer.WriteLine()
  $writer.WriteLine('| N.º | Ruta de carpeta | Categoría | Modificada |')
  $writer.WriteLine('| ---: | --- | --- | --- |')
  $directoryNumber = 0
  foreach ($directory in ($directories | Sort-Object FullName)) {
    $directoryNumber++
    $relative = Relative-Path $directory.FullName
    $writer.WriteLine(('| {0:N0} | `{1}/` | {2} | {3} |' -f $directoryNumber, (Escape-Markdown $relative), (Escape-Markdown (Get-Category $relative)), $directory.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss')))
  }
  $writer.WriteLine()

  $writer.WriteLine('## Anexo B — inventario exhaustivo de todos los archivos')
  $writer.WriteLine()
  $writer.WriteLine('Cada archivo se lista una vez. El tamaño es lógico; el espacio real en disco puede variar por compresión, clústeres, enlaces duros o archivos dispersos.')
  $writer.WriteLine()
  $writer.WriteLine('| N.º | Ruta de archivo | Función o tipo | Categoría | Bytes | Modificado |')
  $writer.WriteLine('| ---: | --- | --- | --- | ---: | --- |')
  $fileNumber = 0
  foreach ($file in ($files | Sort-Object FullName)) {
    $fileNumber++
    $relative = Relative-Path $file.FullName
    $writer.WriteLine(('| {0:N0} | `{1}` | {2} | {3} | {4:N0} | {5} |' -f $fileNumber, (Escape-Markdown $relative), (Escape-Markdown (Get-FileRole $relative)), (Escape-Markdown (Get-Category $relative)), $file.Length, $file.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss')))
  }
  $writer.WriteLine()
  $writer.WriteLine('## Nota de regeneración')
  $writer.WriteLine()
  $writer.WriteLine('Para actualizar este documento después de añadir, mover o eliminar archivos:')
  $writer.WriteLine()
  $writer.WriteLine('```powershell')
  $writer.WriteLine('.\91_herramientas\generar_inventario_maestro.ps1')
  $writer.WriteLine('```')
} finally {
  $writer.Dispose()
}

Move-Item -LiteralPath $temporaryPath -Destination $outputFullPath -Force
$result = Get-Item -LiteralPath $outputFullPath
[pscustomobject]@{
  Output = $result.FullName
  Bytes = $result.Length
  Files = $files.Count
  Directories = $directories.Count
  TotalBytes = $totalBytes
} | Format-List
