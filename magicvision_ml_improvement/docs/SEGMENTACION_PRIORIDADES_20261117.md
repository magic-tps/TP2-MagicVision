# Segmentación de personas, tachos, escaleras y puertas

Se preparó un conjunto independiente con máscaras públicas originales y se
compararon modelos para automatizar las cuatro prioridades. Las puertas de
vidrio se incluyen en `door` para segmentación; el detector mantiene las dos
clases `door` y `glass_door`.

## Datos incorporados

`datasets/priority4_public_v2/` contiene 11 581 imágenes: 10 336 de entrenamiento,
680 de validación y 565 de prueba. Se conservó el entrenamiento oficial y se
dividió de forma determinista la validación de ADE20K antes de entrenar;
se excluyeron las ocho apariciones de cuatro imágenes duplicadas entre
particiones. `preparation.json` y `manifest.jsonl` registran los hashes de las
imágenes, máscaras originales, máscaras adaptadas y configuración.

| Fuente | Imágenes | Uso de sus etiquetas |
|---|---:|---|
| [ADE20K / MIT CSAIL](https://github.com/CSAILVision/sceneparsing) | 11 081 | Anotación densa original: personas, tachos, escaleras, puertas y otras regiones. |
| [Trans10K-v2 / Trans2Seg](https://github.com/xieenze/Trans2Seg) | 500 | Máscaras originales de puertas de vidrio ya disponibles en el proyecto. El resto de los píxeles queda ignorado. |

Los tachos proceden de la clase `ashcan/trash can`, que representa recipientes.
No se confundieron datasets de basura suelta con datasets de tachos. ADE20K
usa etiquetas PNG desde 1; el identificador 0 original significa desconocido.
Se agruparon `stairs` y `stairway`, y `door` y `screen door`. El ensayo
jerárquico conserva los dos tipos de escalera durante el entrenamiento.

La mitad determinista de la validación oficial de ADE20K se reservó para la
prueba de estos experimentos antes de entrenar. Es una evaluación pública,
no una prueba independiente del campus: los modelos publicados también pueden
haber usado la validación oficial para su selección. Se mantienen las
[condiciones de ADE20K](https://ade20k.csail.mit.edu/terms/) y las referencias de
licencia del conjunto original de puertas; no se presume autorización comercial.

## Comparaciones que evitan resultados engañosos

El modelo anterior de superficies estaba entrenado en Cityscapes y no tenía
clases para tachos, escaleras ni puertas. En las mismas 580 imágenes con
anotación densa de validación, su mIoU de las cuatro prioridades era 0,1344.
YOLO26s con ADE20K obtuvo 0,5145 y SegFormer-B5 obtuvo 0,5165.
Estos valores miden solapamiento de píxeles y no son porcentajes de precisión
del detector ni una medición del teléfono.

El primer reentrenamiento de cinco clases obtuvo 0,4524 en esas escenas densas
y se descartó. Su resultado agregado parecía mejor al mezclar las puertas de
Trans10K, pero esa fuente solo etiqueta los píxeles de puerta: no permite
medir falsos positivos fuera de ella. Por eso la selección usa ADE20K por
separado y registra Trans10K como supervisión parcial.

Se probó SAM 2.1 sobre 32 escenas de validación elegidas por clase. Algunos
contornos mejoraron, pero la precisión de tachos, escaleras y puertas bajó.
Ninguna clase pasó el criterio establecido; el refinamiento SAM queda
desactivado. Su puntuación interna de calidad no se presenta como exactitud.

Los resultados reproducibles están en `reports/priority4_public_evaluation/`
y `reports/priority4_sam_pilot_val/comparison.json`. El informe final de
selección añade las métricas por clase y la prueba con los umbrales congelados.

El consenso alcanzó en las 580 escenas densas de validación una precisión de
píxeles de 91,7 % para personas y 90,0 % para las otras tres prioridades.
La parte de los píxeles reales que recuperó fue 88,4 % para personas, 40,3 %
para tachos, 27,4 % para escaleras y 35,3 % para puertas. Esa pérdida de
cobertura queda visible como incertidumbre; no equivale a máscaras completas
con 90 % de exactitud en cualquier imagen. La prueba reservada se informa en
[RESULTADOS.md](../reports/priority4_public_evaluation/RESULTADOS.md).

En las escenas densas de la prueba reservada, la precisión de los píxeles
aceptados fue **91,1 % en personas, 80,4 % en tachos, 90,9 % en escaleras y
92,3 % en puertas**. La recuperación fue 84,4 %, 51,4 %, 32,3 % y 46,4 %,
respectivamente. Tachos no sostuvo el objetivo de 90 % fuera de validación;
sus propuestas requieren especial revisión. No se reajustaron los umbrales
con estos resultados de prueba.

## Automatización y significado de las máscaras

`tools/semantic_preparation/priority_auto.py` calibra confianza únicamente con
la validación densa y genera propuestas en una carpeta nueva. El consenso
exige que SegFormer-B5 y YOLO26s/ADE20K coincidan en la clase; cuando discrepan,
el píxel queda desconocido después del filtro. Los pesos y el preprocesamiento
se verifican mediante hashes antes de reutilizar resultados.

| ID | Etiqueta | Color de vista previa |
|---:|---|---|
| 0 | Otra región / fondo | Gris |
| 1 | Persona | Rojo |
| 2 | Tacho de basura | Turquesa |
| 3 | Escalera | Naranja |
| 4 | Puerta, incluida puerta de vidrio | Violeta |
| 255 | Píxel incierto | Imagen sin pintar |

**Fondo no significa camino libre.** Estas máscaras describen las cuatro
prioridades; no sustituyen las clases de piso, rampa, vereda ni la medición de
profundidad. Tampoco son máscaras de instancia: dos personas que se tocan
pueden formar una región semántica continua.

Esta taxonomía tiene cinco clases y es diferente de la taxonomía anterior de
once superficies. Para entrenarla se usa su propio `dataset.yaml` y
`training/priority_semantic.py`; interpretar estos PNG con los identificadores
de la configuración anterior cambiaría el significado de las etiquetas.

`datasets/magicvision_priority4_auto_v2/` guarda las máscaras sin filtrar,
las máscaras filtradas, sus hashes, incertidumbre, partición y referencia a las
correcciones manuales previas. Ninguna propuesta obtiene aprobación humana
automática. Los archivos originales y las ediciones manuales se conservan.
Las propuestas de validación y prueba no se incorporan al entrenamiento.

Para generar o reanudar el conjunto: `SEGMENTAR_PRIORIDADES.cmd`, desde la raíz.
Para abrir la galería, una vez terminada: `VER_SEGMENTACION_PRIORITARIA.cmd`.
Para inspeccionar 64 ejemplos con máscaras públicas humanas del entrenamiento:
`VER_DATA_PUBLICA_SEGMENTADA.cmd`.
La ejecución se puede reanudar; rechaza una carpeta generada con otros pesos,
umbrales o código de inferencia. No ejecutar dos generadores sobre la misma carpeta.

## Entrenamientos y aplicación móvil

Se ejecutó un ajuste del detector con las 998 imágenes revisadas existentes,
19 recortes negativos y 100 repeticiones de escenas difíciles del entrenamiento.
La minería no usó validación ni prueba. Se comparó con el detector original
en las mismas 189 imágenes revisadas de validación y con los mismos umbrales.

El candidato aumentó la recuperación global, pero perdió calidad en escaleras
y puertas comunes. No pasó el criterio de selección y **no reemplaza el modelo
del APK**. La evidencia está en `reports/reviewed_detector_pair_val/comparison.json`.
También se probaron tres interpolaciones entre los pesos originales y los
reentrenados; ninguna pasó el mismo criterio. El ensayo jerárquico de
segmentación terminó las 12 épocas, obtuvo mIoU 0,4712 en validación densa
y tampoco reemplaza los modelos del generador.
El nuevo APK es `01_app_magicvision_final/MagicVision_1.1.3_PRIORIDADES.apk`.
En **Ajustes de asistencia → Perfil de detección → Prioridades**, muestra y
anuncia personas, tachos, escaleras y puertas comunes o de vidrio. El perfil
se conserva al reiniciar y se puede cambiar a los perfiles anteriores.
Los pesos del detector y los umbrales son los mismos de la versión 1.1.2;
filtrar las clases visibles no mejora por sí solo el reconocimiento del modelo.
Esta automatización de segmentación se ejecuta en la PC.

La app pasó 168 pruebas Flutter, con una omitida, y el análisis estático de
los archivos modificados no encontró problemas. Se verificaron la versión
1.1.3, el código Android 2005 y los hashes de los dos modelos ONNX dentro del APK. Esta versión
todavía no se probó en un teléfono. La evidencia está en
`reports/priority4_public_evaluation/apk.json`.

El APK final contiene únicamente bibliotecas ARM64 y ocupa unos 196 MiB.
La compilación reproducible usa `flutter build apk --release --split-per-abi
--target-platform android-arm64 --dart-define=INFERENCE_MODE=local`, con las
herramientas de `.android_tools/use_build_tools.ps1`. El código de Android
incorpora el desplazamiento de ABI que añade Flutter a la compilación base 5;
mantener esta variante ARM64 al preparar una actualización posterior.

Los modelos de segmentación se entrenan con CUDA en la RTX 4070 local.
`training/priority_loss.py` conserva la misma entropía cruzada y Dice del
entrenador; evita operaciones CUDA ineficientes con pocas clases. Las pruebas
comprueban igualdad numérica y de gradientes, además del mapeo de etiquetas,
abstención, hashes y conservación de correcciones manuales.

La mejora de máscaras públicas no garantiza precisión en las cámaras del
campus. Esa diferencia se mantiene explícita en los reportes y metadatos.
