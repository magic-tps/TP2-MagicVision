# Categorías recomendadas para entornos universitarios

> Alcance actual: **22 categorías**, con cables, pisos mojados y ascensores excluidos por decisión del usuario. Consultar el [informe completo](../informes/MAGICVISION_INFORME_COMPLETO_APP.md) y el [mapeo de IDs activo](../../magicvision_ml_improvement/datasets/campus22_v1/class_mapping.json). Las propuestas siguientes son históricas; los criterios de la política V4 se aplican por nombre solo a las clases retenidas.

El dataset actual ya tiene once clases: persona, auto, motocicleta, bus, bicicleta, escalera, bache, poste, señal de tránsito, obstáculo y tacho de basura. Para una universidad no conviene añadir muchas clases sin datos suficientes. La prioridad debe ser detectar aquello que cambia la decisión de caminar y aquello que actualmente queda escondido dentro de `obstacle`.

## Prioridad alta

| Nueva clase propuesta | Por qué sirve en el campus | Ejemplos que deben recopilarse |
|---|---|---|
| `ramp` / rampa | Una rampa cambia la ruta y la accesibilidad | Ascendente, descendente, lateral, interior, exterior, con y sin baranda |
| `curb_step` / desnivel | Un bordillo o escalón aislado no siempre es una escalera | Bordillos, primer escalón, cambios de nivel y desniveles parciales |
| `door` / puerta | Una puerta abierta, cerrada o entreabierta puede bloquear el paso | Puertas de aula, vidrio, metal, dobles y parcialmente abiertas |
| `glass_door` / puerta de vidrio | El vidrio es un riesgo específico y puede confundirse con un espacio libre | Con reflejos, transparente, con franjas visibles y sin señalización |
| `chair` / silla | Sillas en pasillos, salas y laboratorios son obstáculos frecuentes | Una silla, varias sillas, apiladas, de perfil y parcialmente ocultas |
| `table_desk` / mesa o escritorio | Puede ocupar la zona de paso y no debe depender de `obstacle` | Mesas de aula, laboratorios, recepción y mesas plegables |
| `backpack` / mochila | Puede convertirse en un obstáculo cuando está en el piso; la clase no establece esa posición | Mochilas oscuras, pequeñas, parcialmente tapadas y junto a paredes |
| `cable` / cable o extensión | Riesgo de tropiezo en laboratorios, auditorios y obras | Cables cruzando el piso, enrollados y de bajo contraste |
| `wet_floor` / piso mojado o derrame | Es un peligro contextual que requiere ejemplos específicos | Líquido visible en el piso; añadir reflejos y carteles como casos de contraste, sin etiquetarlos como derrame |

## Prioridad media

| Nueva clase propuesta | Uso |
|---|---|
| `handrail` / pasamanos | Permite informar apoyo disponible junto a escaleras o rampas |
| `elevator` / ascensor | Puede servir como referencia visual, pero no confirma que sea accesible o funcional |
| `fire_extinguisher` / extintor | Referencia útil en pasillos; no es un peligro de paso por sí mismo |
| `construction_barrier` / barrera de obra | Debe separarse de `obstacle` si aparece frecuentemente en el campus |
| `cone` / cono de seguridad | Indica mantenimiento o zona restringida; necesita reglas propias para no generar falsas alarmas |
| `wheelchair` / silla de ruedas | Puede mejorar la descripción de accesibilidad, pero requiere criterios de privacidad y suficientes ejemplos |
| `walking_cane` / bastón | Puede ser útil para describir apoyo o accesibilidad, pero no debe inferir identidad o discapacidad |
| `stroller` / coche de bebé | Objeto móvil frecuente en zonas comunes; solo añadirlo si existe en las rutas evaluadas |

## Información que no debería convertirse automáticamente en clase YOLO

El nombre del aula, edificio, biblioteca, laboratorio, baño o pabellón debe tratarse como texto mediante OCR o como un campo de mapa. No conviene crear una clase por cada lugar. `traffic_sign` tampoco significa que el sistema lea automáticamente “SALIDA”, “EVACUACIÓN” o “PISO 2”; para eso se necesita OCR y validación del texto.

La dirección de movimiento, “se acerca”, “se aleja”, “está cruzando” y “la ruta izquierda está libre” requieren seguimiento entre varios fotogramas, calibración o un mapa de transitabilidad. Una sola caja no demuestra distancia física, velocidad ni ruta segura.

“Estudiante”, “profesor”, “personal de seguridad” y “persona con discapacidad” no deben ser clases del detector. La clase debe seguir siendo `person`; no se debe inferir identidad, función o condición personal desde la imagen.

## Etiquetas de contexto recomendadas

Además de las cajas, cada imagen del campus debería poder llevar etiquetas verificadas de escena:

- `indoor` / `outdoor`.
- `corridor`, `classroom`, `laboratory`, `library`, `cafeteria`, `courtyard`, `parking`, `entrance`.
- `low_light`, `backlight`, `rain`, `blur`, `occlusion`.
- `stairs_up`, `stairs_down`, `stairs_partial`.
- `person_near`, `person_far`, `person_occluded`.
- `bin_small`, `bin_large`.
- `route_blocked`, `route_partially_blocked`, `route_clear_verified`.

Estas etiquetas no sustituyen las cajas. Sirven para separar la validación: por ejemplo, medir escaleras ascendentes y descendentes por separado, o comprobar el rendimiento en pasillos oscuros.

## Orden recomendado para ampliar el dataset

Primero recopilaría rampas, desniveles, puertas, sillas, mesas, mochilas, cables y barreras de obra. Después añadiría piso mojado, vidrio, pasamanos y ascensores. Cada clase nueva debería tener escenas reales de la universidad, positivos y negativos difíciles, y una partición por recorrido.

Como regla de trabajo, no añadir una clase solo porque el nombre aparece en una imagen. Antes de incorporarla al contrato YOLO debe existir una definición de caja, ejemplos suficientes en entrenamiento, validación y prueba, y una regla clara de qué mensaje genera. Si todavía no hay datos suficientes, es mejor conservar la imagen como pendiente de revisión o usar `obstacle` con una anotación consistente.

## Ejemplo de ampliación del contrato

Si se aprueban las primeras ocho clases nuevas, la tabla de IDs podría continuar después de `trash_bin`:

```text
11 ramp
12 curb_step
13 door
14 glass_door
15 chair
16 table_desk
17 backpack
18 cable
```

Los IDs actuales 0–10 deben permanecer sin cambios. Antes de entrenar, habría que actualizar `classes_v2.txt`, `data.yaml`, el mapeo del backend, CERM, el resumen del generador visual, las pruebas y el contrato de la app.

La recomendación principal es ampliar primero la cobertura universitaria de las once clases actuales y medirla con recorridos del campus. Añadir veinte clases nuevas con pocos ejemplos puede hacer que el modelo aprenda peor y que los mensajes sean menos fiables.
