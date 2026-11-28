# Corregir las máscaras de toda la data

Ejecutar `CORREGIR_MASCARAS.cmd` desde la raíz de Tesis. Abre el CVAT local en
http://localhost:8080/projects. El usuario es `magicvision`; su contraseña está en
`91_herramientas/cvat_config/admin_credentials.local.json`, protegido para la cuenta
local de Windows. Los datos se mantienen en esta computadora.

Hay dos proyectos: **Superficies**, con las 11 clases semánticas, y **Objetos**, con
las 22 clases de instancias. Cada proyecto contiene los mismos 98 lotes, conservando
train/val/test. Los trabajos dividen cada lote en grupos de hasta 50 imágenes.

El índice `reports/segmentation_full/cvat_review/CORREGIR_IMAGENES.html` permite
buscar una imagen, filtrar por partición o clase y abrir su fotograma directamente.
El orden prioriza señales de posible error; esas señales no prueban por sí solas
que una anotación esté mal.

1. Abrir la imagen en **Superficies** y comparar el color de cada región con la
   fotografía. Corregir con pincel, borrador o polígono convertido a máscara.
   Los píxeles sin etiqueta representan desconocido/ignorado (255).
2. Separar piso interior, vereda, carretera, escalera y rampa. No etiquetar
   cualquier superficie como transitable solo por su apariencia. Delimitar la
   superficie visible y respetar muebles, personas y oclusiones.
3. Abrir el mismo fotograma en **Objetos**. Ajustar las máscaras existentes,
   eliminar etiquetas equivocadas y añadir los objetos de las 22 clases que falten.
   Dos personas u objetos distintos deben conservar máscaras independientes.
4. En puertas de vidrio, revisar hoja/marco, reflejos, fondo y zonas transparentes.
   Una caja original correcta no garantiza un contorno correcto.
5. Guardar en CVAT y marcar el trabajo como completado solo después de recorrer
   sus imágenes. Un plano o dibujo ajeno al dominio de cámara debe señalarse para
   excluirlo de entrenamiento; no tratarlo como una fotografía negativa.
6. Ejecutar `GUARDAR_CORRECCIONES.cmd`. Exporta los trabajos completados y guarda
   las correcciones con versiones locales. No modifica las imágenes originales.
   Las importaciones permanecen pendientes hasta registrar una revisión humana
   real de cobertura y calidad.

Las máscaras semánticas se cargan en CVAT mediante COCO RLE para conservar los
píxeles desconocidos sin crear una clase `background` entrenable. Los objetos usan
COCO RLE con sus 22 categorías. Se comprobó una importación real y la identidad de
píxeles de una máscara corregida. Las tres imágenes con orientación EXIF usan copias
PNG con los mismos píxeles y coordenadas originales para evitar giros implícitos.

Las correcciones del asistente están identificadas como parciales, con sus razones,
versiones anteriores y comparación visual. No son aprobaciones humanas ni evidencia
de que se haya revisado el resto del conjunto. La integridad estructural de la
generación y la calidad de las etiquetas son comprobaciones diferentes.

Las herramientas oficiales de CVAT incluyen [pincel y polígonos para máscaras](https://docs.cvat.ai/docs/manual/advanced/annotation-with-brush-tool/).
