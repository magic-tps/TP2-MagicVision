# PyTorch vs ONNX: validacion MagicVision Campus22

Estado: VERIFICADO. 40 imagenes locales.

Referencia: best.pt original con Ultralytics 8.4.56, CPU FP32, rect=False.
Checkpoint: `../../magicvision_ml_improvement/training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt`. 22 clases reales.
Dataset: `../../magicvision_ml_improvement/datasets/campus22_full_existing_v1/data.yaml`; split `test`.
ONNX: CPUExecutionProvider, mismo letterbox 640x640 y mismas imagenes.
Criterios: igual cantidad y clase; IoU >= 0.99; delta confianza <= 0.001; delta caja <= 0.5 px.
Se comparan predicciones entre runtimes, no aciertos contra ground truth ni precision/recall.

| Imagen | PT | ONNX | IoU minimo | Delta confianza max. | Estado |
|---|---:|---:|---:|---:|---|
| d33168022dfb72dce3d15b1b97370028fbd4c3b6ccb4b7d0bdfb49748922f44d.jpg | 1 | 1 | 0.9999998 | 0.00000012 | PASS |
| d655d7d7b7655153a6b8534f3619d5ffe11cb2e3274476ea6068a08594a39135.jpg | 3 | 3 | 0.9999989 | 0.00000131 | PASS |
| 4bcec296f6e14e03075f56fdd91d7c829a24d79fa7726590df9d462edd8569d6.jpg | 1 | 1 | 1.0000000 | 0.00000131 | PASS |
| a62f4f3a540039098572a8913ef2b95368716a1218c3406ac6c20e9a874ef2ab.jpg | 1 | 1 | 0.9999998 | 0.00000039 | PASS |
| e4d725aed722f6f2d6bea8be92ff682c5a3ba3c7da8277e768be7541f9e1c94d.jpg | 1 | 1 | 0.9999998 | 0.00000048 | PASS |
| 3e3ee085e47f5ead270035c9837ec52a87b0f1a6eaa722bd6ddbad67c6e51085.jpg | 1 | 1 | 0.9999998 | 0.00000006 | PASS |
| cb65b476267fc729a4c81e05eb0aaed0999fe0b17fb921f2d74cf5b59b1e6a8e.jpg | 2 | 2 | 0.9999954 | 0.00000244 | PASS |
| 7aa24bade3a64cd9addccc8361faf4910717677f31773c57b82adb0da0d7da29.jpg | 1 | 1 | 0.9999992 | 0.00000018 | PASS |
| b11e91e4b96270ef5c5c84ed196730c825122ddca81a02f66f31b289eef9cd95.jpg | 1 | 1 | 0.9999998 | 0.00000113 | PASS |
| e00a037d5a2d458d41ca2309daf328bb2ae8f379164b95d1a4647ed6680e86ac.jpg | 2 | 2 | 0.9999996 | 0.00000179 | PASS |
| 5daa905e436a50e13ce499fb6830a8b3f8b491973c440e4c06926cbfb145d489.jpg | 1 | 1 | 0.9999998 | 0.00000024 | PASS |
| 1903f142c23b9f00e3c2df6c67dd1af67e2ed2c4582df9027f0b805fccf740d6.jpg | 1 | 1 | 0.9999995 | 0.00000030 | PASS |
| 3e367774dcd764213a50ec71385cf04c9094b4fbac717a92c25916fe5c27511a.jpg | 2 | 2 | 0.9999980 | 0.00000137 | PASS |
| 71eed39d8f07712c52b8852b06ffcc173d0cd638d50adc4a9a37567f8b23ffa3.jpg | 1 | 1 | 0.9999995 | 0.00000119 | PASS |
| 3d486a9e8c803b71a846b4edeb610672d5128ecc969c05b1593b00c92d139551.jpg | 2 | 2 | 0.9999989 | 0.00000042 | PASS |
| 40d2ecf9673857b4cd7142d1698a75bbbf2de299a667ece0e8e7cced3a7f222f.jpg | 8 | 8 | 0.9999980 | 0.00000390 | PASS |
| cb24fbd7e01202b4032c69ed9687bf997cf276606a53a6392a7d52a2cd7a6fbe.jpg | 2 | 2 | 0.9999994 | 0.00000101 | PASS |
| 6ea6f7a685a2be45be9a9379431c412747016b95b42870f2a0605b323e50c4ea.jpg | 1 | 1 | 0.9999993 | 0.00000012 | PASS |
| f3c98efca68ee31ed292319ec48de41c2a9add5f2d58b8fe110e28c51cc26d17.jpg | 4 | 4 | 0.9999990 | 0.00000370 | PASS |
| 5369763374e2d374df338ca13fa460cea61620ee524a2f0ff40124b4bd5ecdc6.jpg | 7 | 7 | 0.9999972 | 0.00000107 | PASS |
| 0f6683773a6f6d68f832844bbb2b3bcc4a994399cef5c7d3ce776d691e4f30c1.jpg | 1 | 1 | 0.9999996 | 0.00000048 | PASS |
| 6051bd41eca2a3026e36e9919d0ba91af43733982e4e792f8995fd6dd30fd8ea.jpg | 1 | 1 | 1.0000000 | 0.00000063 | PASS |
| 7d8e4612d70591f22042ad713427cfa644ca681cd4b0a1a5da7dac8d441f3302.jpg | 1 | 1 | 0.9999993 | 0.00000006 | PASS |
| e714ca16c10af7e5cc1cfa76a23d04344b2aa0e5bf0c58f7c787958dd1b15cc6.jpg | 4 | 4 | 0.9999995 | 0.00000381 | PASS |
| d35a2a9fe85bb116bd65e80e5a042589389bf98adf2f7a6b96f1b7a6d19e0d8f.jpg | 1 | 1 | 0.9999998 | 0.00000057 | PASS |
| f6c7ba49c33deb4f34868cc9f596e15a17715d75f03e81a71989f1d6a87568fd.jpg | 2 | 2 | 0.9999990 | 0.00000009 | PASS |
| ec0e164d6b8f64184cb425a1c980163eabf28c625503539304ff02998ac11008.jpg | 3 | 3 | 0.9999998 | 0.00000128 | PASS |
| 603013773e6bca16d1e4af56e76b38b3f7510c62d41e6089072905419ef4373f.jpg | 1 | 1 | 0.9999992 | 0.00000000 | PASS |
| b7b66b3ead7af19e1cbb6ccf965ae33cc524255418ea0a1874e844211b5621ed.jpg | 1 | 1 | 1.0000000 | 0.00000000 | PASS |
| 5dc5e8a2ce237b00b6dd7a14f6703315b71b5974839b947a4a4b0117a3c7b3b8.jpg | 1 | 1 | 0.9999994 | 0.00001076 | PASS |
| 6c47c8c9097daa1eb2ac8f9bdc99b56eeacdc5b2fc81a5201f58356388b0c9d4.jpg | 1 | 1 | 0.9999996 | 0.00000113 | PASS |
| 74a1037b490b198dc254fecaa290aeedfab5ae30c2349bfe8f17887af039c0e6.jpg | 0 | 0 | N/A | N/A | PASS |
| ed7fe04b7c9f764f1f56e938cb77bc8dda9c7ee98a773064fec88cb3e16e2466.jpg | 2 | 2 | 0.9999985 | 0.00000286 | PASS |
| 9b29234e5111761808498d4823431bb5af7217dbf7d888e809d84335d607a2cc.jpg | 3 | 3 | 0.9999992 | 0.00000167 | PASS |
| b294f21bcc053cd79f41f5301af29171e83c44dc07a06a00ffcc96fd4eb54cb2.jpg | 2 | 2 | 0.9999989 | 0.00000033 | PASS |
| 4185e741b14c3e6e2b9da920217a988d08cb89dfc41d377c3aeb4f1e41d8c2f3.jpg | 2 | 2 | 0.9999993 | 0.00000036 | PASS |
| 20bf22beb105a820029e09644afbbc86486bc812f90a8c389d02cba2e87d9db8.jpg | 17 | 17 | 0.9999983 | 0.00000280 | PASS |
| 5552f4ef1159490887b5b3c6096fc9ac73c77fe5ec24c37bd3251b6be1f53d1b.jpg | 1 | 1 | 0.9999991 | 0.00000012 | PASS |
| 77da6647d1f63d3e70ab63590e2f192b1db29f1d8e4521730f49e5d7be346e98.jpg | 1 | 1 | 0.9999986 | 0.00000161 | PASS |
| 6e4af910c938a52f19957dae4ca540c30326baccce4ac44f38c350f3425de28c.jpg | 1 | 1 | 1.0000000 | 0.00000048 | PASS |

## Cobertura por clase

| ID | Etiqueta | Anotaciones disponibles | Imagenes anotadas en muestra | Detecciones equivalentes |
|---:|---|---:|---:|---:|
| 0 | person | 3034 | 16 | 36 |
| 1 | car | 895 | 5 | 4 |
| 2 | motorcycle | 194 | 3 | 1 |
| 3 | bus | 183 | 2 | 0 |
| 4 | bicycle | 241 | 3 | 2 |
| 5 | stairs | 294 | 4 | 3 |
| 6 | pothole | 1664 | 2 | 5 |
| 7 | pole | 279 | 2 | 1 |
| 8 | traffic_sign | 551 | 3 | 4 |
| 9 | obstacle | 187 | 2 | 2 |
| 10 | trash_can | 241 | 2 | 3 |
| 11 | ramp | 22 | 2 | 0 |
| 12 | curb_step | 163 | 2 | 3 |
| 13 | door | 80 | 2 | 1 |
| 14 | glass_door | 422 | 3 | 3 |
| 15 | chair | 442 | 2 | 3 |
| 16 | table_desk | 168 | 3 | 5 |
| 17 | backpack | 82 | 2 | 2 |
| 18 | construction_barrier | 14 | 3 | 6 |
| 19 | handrail | 114 | 2 | 1 |
| 20 | cone | 18 | 2 | 4 |
| 21 | fire_extinguisher | 0 | 0 | 0 |

Una clase sin ejemplos o detecciones en esta muestra no tiene calidad validada por esta comparacion.
SHA256 best.pt antes/despues: `d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a`.
SHA256 best.onnx: `4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1`.
El original se conserva. Detalle de cajas, scores, clases y hashes: `tools/local_inference/artifacts/validation.json`.

Salida inspeccionada: float32 [1,300,6], xyxy (pixeles letterbox), score, class_id.
YOLO26 end-to-end one-to-one: no incluye NonMaxSuppression y no requiere NMS externo.
Las medidas de CPU del PC no representan latencia ni FPS del Samsung.
La prueba fija rect=False para aislar la exportacion. AWS puede usar letterbox rectangular: no se afirma equivalencia de ese resize.
Este reporte PC no valida paridad de codecs/resampling Android ni calidad por clase. Estado de runtime, camara y voz del telefono: [validacion S25 Ultra](../../03_documentacion/validacion/MAGICVISION_S25_VALIDATION.md).
