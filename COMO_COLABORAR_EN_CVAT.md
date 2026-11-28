# Corregir con otra persona desde otra casa

El editor privado está en **http://100.115.19.89:8080/jobs**. Funciona con
Tailscale conectado y la invitación del equipo aceptada. La página de revisión
del propietario continúa en http://localhost:8767.

## Invitar a la otra persona

1. Abre [Machines de Tailscale](https://login.tailscale.com/admin/machines).
2. Busca **magicvision-tesis**, abre su menú **… → Share** y elige
   **Copy invite link / Copy share link**. Usa una invitación de un solo uso.
3. Envía ese enlace a la persona que te ayudará. Debe instalar Tailscale,
   iniciar sesión con su propia cuenta y aceptar la invitación.
4. Envíale también `ACCESO_COLABORADOR.txt`, que contiene su usuario y contraseña
   exclusivos de CVAT y los enlaces a sus trabajos. Comparte este archivo solo
   con esa persona. Tu cuenta administrativa sigue siendo tuya.

## Acceso a toda la data

La cuenta **colaborador** mantiene su rol de anotador (`worker`) y ahora está
asignada a los dos proyectos completos. Puede ver y editar las **24.226 imágenes**
en ambos modos, incluyendo entrenamiento, validación y prueba:

| Modo | Lotes | Enlace privado |
| --- | --- | --- |
| Superficies, 11 clases | 98 | http://100.115.19.89:8080/projects/1 |
| Objetos, 22 clases | 98 | http://100.115.19.89:8080/projects/2 |

En **Projects** ya aparecen ambos proyectos. **Jobs** muestra los 972 trabajos
de los dos modos: http://100.115.19.89:8080/jobs. Son las mismas 24.226 imágenes
con dos tipos de anotación, no dos conjuntos distintos de imágenes.

Las 24.226 imágenes están protegidas frente al barrido automático. La ampliación
de permisos conserva las máscaras, las clases y las particiones. La cuenta
propietaria `magicvision` conserva el control de los proyectos. El colaborador
también puede abrir el trabajo 97 y cualquier otro trabajo de estos proyectos.

## Guardar y continuar

Antes de editar, repartan los lotes y usen **Assignee** para identificar quién
trabaja en cada uno. Ambos tienen acceso completo, pero deben editar trabajos
distintos al mismo tiempo para evitar sobrescribir cambios. Se guarda con **Save** en CVAT y se
marca un trabajo completado después de recorrer todas sus imágenes. Superficies
y Objetos conservan sus anotaciones por separado. La clase agrupada `vehicle`
se mantiene en Superficies; Objetos conserva sus 22 clases.

`GUARDAR_CORRECCIONES.cmd` importa los trabajos completados a versiones locales
pendientes de revisión. Una asignación o un guardado no aprueba máscaras para
entrenamiento. El propietario puede comprobar las correcciones desde su panel.

Mantén esta computadora encendida y Docker/Tailscale en ejecución.
`COMPARTIR_CVAT.cmd` restablece la entrada privada si hace falta.
`DETENER_ACCESO_REMOTO.cmd` desactiva el puerto privado de CVAT y conserva el
editor local. Para revocar la invitación, abre **Machines → magicvision-tesis
→ Share → Revoke** en Tailscale.

La comprobación se hizo desde esta computadora por la dirección de Tailscale,
con la cuenta del colaborador. La prueba desde la otra casa queda pendiente
hasta que la persona acepte la invitación.

Evidencia: `magicvision_ml_improvement/reports/segmentation_full/collaboration/SETUP.json`.
Fuentes: [compartir un equipo en Tailscale](https://tailscale.com/docs/features/sharing),
[Tailscale Serve](https://tailscale.com/docs/reference/tailscale-cli/serve).
