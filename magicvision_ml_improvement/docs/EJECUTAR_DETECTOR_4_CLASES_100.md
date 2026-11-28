# Ejecutar el detector de cuatro clases durante 100 épocas completas

Preparado el **21 de noviembre de 2026**. Este procedimiento corresponde al detector de cajas con salidas `person`, `trash_can`, `stairs` y `door`. El entrenamiento lo inicia el usuario.

Abre PowerShell en la carpeta `magicvision_ml_improvement`. Los comandos siguientes se ejecutan desde esa carpeta. **`ENTRENAR_4_CLASES.cmd` inicia el modelo de segmentación anterior; para este entrenamiento usa `ENTRENAR_DETECTOR_4_CLASES_100.cmd`.**

También puedes abrir por doble clic `ENTRENAR_DETECTOR_100.cmd`, ubicado en la carpeta superior `Tesis`. Ese atajo entra automáticamente en `magicvision_ml_improvement` y ejecuta el mismo entrenamiento predeterminado.

## Comprobar antes de entrenar

La ayuda y la comprobación usan CPU y no inician entrenamiento:

```powershell
.\ENTRENAR_DETECTOR_4_CLASES_100.cmd --help
& ..\.venv_depth_cu118\Scripts\python.exe -u training\four_class_detector_train100.py check
```

`check` comprueba el checkpoint inicial, sus cuatro clases y los datos verificados. Para entrenar se necesita CUDA; ejecutar `check` no ocupa la GPU para entrenamiento.

## Iniciar una corrida nueva

```powershell
.\ENTRENAR_DETECTOR_4_CLASES_100.cmd
```

El programa crea automáticamente una carpeta de corrida única y muestra su ruta. Consérvala para consultar resultados o reanudar. También puedes elegir una carpeta nueva:

```powershell
.\ENTRENAR_DETECTOR_4_CLASES_100.cmd --output "training\runs\detector4_100_mi_corrida"
```

Antes de que aparezca la barra de épocas, relee las anotaciones originales y verifica sus hashes. Esta fase usa CPU y puede tardar unos minutos; los mensajes `Verified original...` indican su avance.

La inicialización usa la copia preservada del mejor detector de cuatro clases ya entrenado durante 12 épocas, `models/priority4_detector_m_v1/best.pt`, SHA-256 `cd73ce1620605d80aabae0ef74ac138118554089496a7c2329a37a4faed0affe`. Esta es **una corrida nueva de 100 épocas completas adicionales**, con optimizador nuevo; las 12 anteriores no se cuentan dentro de esas 100.

El comando sin argumentos ya usa **`--epochs 100 --patience 0`**: la parada temprana está desactivada y una meseta o caída de la validación no termina el entrenamiento. La corrida completa las 100 épocas, salvo una interrupción o un error. No hace falta añadir opciones para obtener este comportamiento.

El mejor checkpoint se elige por mAP50–95 de las cuatro clases con cobertura de anotación conocida. Antes de la primera época se valida también el detector inicial con el mismo criterio: participa como **época 0**. Si ninguna época nueva lo supera, se conserva ese detector inicial como mejor modelo, incluso si hay empate. Esta evaluación no cuenta dentro de las 100 épocas de entrenamiento.

**`best.pt` conserva el mejor candidato; `last.pt` conserva la última época entrenada.** Pueden corresponder a épocas distintas: completar las 100 no obliga a usar la época 100. Entrenar más épocas no garantiza mejorar la precisión ni todas las clases.

La tasa inicial es `5e-5` para los clasificadores y `5e-6` para cuello y cajas, con AdamW, calentamiento de 2 épocas y descenso coseno hasta el 5 % de la tasa inicial. El decaimiento de pesos es `1e-4`, sin aplicarlo a sesgos ni capas de normalización. Se conservan las primeras diez capas y las estadísticas BatchNorm congeladas. Los aumentos son suaves: traslación `0.03`, escala `0.15`, giro horizontal `0.5` y HSV `0.01/0.20/0.20`. No se mezclan fotografías: sin mosaic, mixup, cutmix ni copy-paste. Estos valores son una configuración conservadora; su mejora se comprueba con los resultados de la corrida.

Los datos siguen siendo **4553 fotografías train y 290 val**, con cajas humanas originales LVIS y Open Images xclick. Cada fotografía declara qué clases están exhaustivamente anotadas; las clases desconocidas no aportan negativos de clasificación ni falsos positivos de validación. Se conservan las particiones, el muestreo uniforme y el test protegido; no se sobremuestrean las clases escasas. Persona tiene sólo 30 fotos positivas de train y 7 de val; puerta, 336 de train y 5 de val. El soporte pequeño limita la interpretación de esas métricas.

## Reanudar una interrupción

Usa la carpeta de la misma corrida, no un archivo `.pt`:

```powershell
.\REANUDAR_DETECTOR_4_CLASES_100.cmd "training\runs\detector4_100_mi_corrida"
```

La reanudación recupera `resume/last.pt`, la instantánea completa del modelo y del optimizador de esa corrida. `fit/weights/best.pt` es el modelo seleccionado para evaluar y exportar; los checkpoints antiguos reducidos no sirven para recuperar el estado completo del optimizador.

Conserva la carpeta completa, `protocol.json`, `initial_validation.json` y el recibo `resume/last.pt.sha256.json`. La reanudación comprueba sus vínculos con los datos y la corrida, y recupera el modelo, el optimizador, el plan de aprendizaje, la validación inicial y el mejor checkpoint guardados al completar una época. Continúa hasta completar las 100 épocas de esa misma corrida; no añade otras 100. Los trabajadores de carga hacen que no se prometa una secuencia idéntica bit a bit. Si la interrupción fue antes de completar la primera época, todavía no habrá snapshot: inicia una corrida nueva. Si fue durante el cierre, después de completar la época 100, `resume` recupera el cierre sin entrenar una época adicional.

Para consultar las opciones de reanudación:

```powershell
.\REANUDAR_DETECTOR_4_CLASES_100.cmd --help
```

## Resultados y cierre automático

Dentro de la carpeta de corrida encontrarás:

- `console.log`: salida de consola del entrenamiento y su cierre automático.
- `protocol.json`: plan fijado al iniciar, incluido el objetivo de 100 épocas y la parada temprana desactivada.
- `initial_validation.json`: evaluación del detector inicial, candidato de época 0.
- `history.json` y `status.json`: progreso, épocas completadas y estado; al completar el plan deben indicar 100 épocas.
- `fit/weights/best.pt`: mejor detector de esta corrida según validación.
- `fit/weights/last.pt`: detector de la última época completada.
- `resume/last.pt`: estado completo para reanudar entrenamiento.

Al terminar se ejecutan por defecto la validación, el informe y la exportación local del modelo seleccionado. Este cierre no integra automáticamente el modelo en Android. Si sólo quieres entrenar, añade `--skip-postprocess` al comando de inicio.

Si termina el entrenamiento pero falla el cierre o la exportación, vuelve a ejecutar únicamente el cierre:

```powershell
& ..\.venv_depth_cu118\Scripts\python.exe -u training\four_class_detector_train100.py finish --output "training\runs\detector4_100_mi_corrida"
```

El cierre usa la GPU elegida al iniciar; para realizar esa evaluación sin CUDA, añade `--device cpu`. La exportación ONNX y su comprobación de paridad usan CPU. El cierre conserva los intentos incompletos y reutiliza los informes válidos; no vuelve a entrenar. Al completarse, abre `LEER_RESULTADOS.txt`: incluye la comparación contra el ensayo anterior de 12 épocas, las métricas por clase y las rutas del checkpoint, ONNX e informes. La app estable no se sustituye automáticamente.

Revisa `status.json` y los mensajes de consola si aparece un código de salida distinto de cero. Una ejecución sin argumentos del launcher hace una pausa al terminar para que la ventana abierta por doble clic siga visible. Las ejecuciones con argumentos no hacen esa pausa. Puedes desactivarla desde PowerShell con `$env:MAGICVISION_NO_PAUSE = '1'`.
