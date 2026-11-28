import 'package:flutter/material.dart';
import 'magicvision_theme.dart';
import '../camera/camera_catalog.dart';
import '../camera/camera_source.dart';
import '../camera/selectable_camera_source.dart';

class CameraSettingsSheet extends StatelessWidget {
  const CameraSettingsSheet({
    super.key,
    required this.camera,
    required this.onSelect,
  });
  final SelectableCameraSource camera;
  final Future<void> Function(CameraOption, CameraMode?) onSelect;

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: camera,
    builder: (context, _) {
      final modes = {
        for (final mode in camera.modes) mode.key: mode,
      }.values.toList();
      final maxArea = modes.fold<int>(
        0,
        (a, m) => a > m.width * m.height ? a : m.width * m.height,
      );
      final offered = modes
          .where(
            (m) =>
                (m.width == 640 && m.height == 480) ||
                (m.width == 1280 && m.height == 720) ||
                (m.width == 1920 && m.height == 1080) ||
                m.width * m.height == maxArea ||
                m.key == camera.selectedMode?.key,
          )
          .toList();
      return SafeArea(
        child: ConstrainedBox(
          constraints: BoxConstraints(
            maxHeight: MediaQuery.sizeOf(context).height * .85,
          ),
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(20),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                MagicVisionSheetHeader(
                  title: 'Seleccionar cámara',
                  subtitle: 'Elige la cámara para reconocer tu entorno.',
                  icon: Icons.camera_alt_outlined,
                  trailing: IconButton(
                    tooltip: 'Actualizar dispositivos',
                    onPressed: camera.switching ? null : camera.refresh,
                    icon: const Icon(Icons.refresh_rounded),
                  ),
                ),
                if (camera.switching) const LinearProgressIndicator(),
                if (camera.errorMessage != null)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 8),
                    child: MagicVisionNotice(
                      message: camera.errorMessage!,
                      isError: true,
                      liveRegion: true,
                    ),
                  ),
                if (camera.devices.isEmpty)
                  const Text(
                    'No se detectaron cámaras. Conecta la cámara USB UVC y actualiza.',
                  ),
                for (final device in camera.devices)
                  ListTile(
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(
                        MagicVisionRadii.control,
                      ),
                    ),
                    tileColor: MagicVisionColors.surfaceRaised,
                    contentPadding: const EdgeInsets.symmetric(
                      horizontal: 16,
                      vertical: 10,
                    ),
                    leading: Icon(
                      device.isUsb
                          ? Icons.usb
                          : device.isFront
                          ? Icons.camera_front
                          : Icons.camera_rear,
                    ),
                    title: Text(device.label),
                    subtitle: Text(
                      '${device.type} · ${camera.selected?.id == device.id ? switch (camera.status) {
                              CameraStatus.ready => 'Conectada',
                              CameraStatus.connecting => 'Conectando…',
                              CameraStatus.error => 'Error de acceso',
                              CameraStatus.disconnected => 'Desconectada',
                            } : 'Disponible'}${device.isUsb ? '\nVID ${device.vendorId} · PID ${device.productId}' : ''}',
                    ),
                    trailing: camera.selected?.id == device.id
                        ? const Icon(Icons.check_circle)
                        : null,
                    enabled: !camera.switching,
                    onTap: () => onSelect(device, null),
                  ),
                if (camera.selected != null &&
                    !camera.devices.any((d) => d.id == camera.selected!.id))
                  ListTile(
                    title: Text(camera.selected!.label),
                    subtitle: const Text(
                      'Desconectada · selecciona otra cámara',
                    ),
                    leading: const Icon(Icons.videocam_off),
                  ),
                if (camera.status == CameraStatus.ready) ...[
                  const Divider(),
                  Text('Resolución actual: ${camera.resolutionLabel}'),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    children: [
                      for (final (title, mode) in [
                        (
                          'Equilibrado · 720p',
                          cameraProfileMode(modes, width: 1280, height: 720),
                        ),
                        (
                          'Detalle · 1080p',
                          cameraProfileMode(modes, width: 1920, height: 1080),
                        ),
                        (
                          'Máxima anunciada',
                          cameraProfileMode(modes, maximum: true),
                        ),
                      ])
                        if (mode != null)
                          ActionChip(
                            label: Text(title),
                            onPressed: camera.switching
                                ? null
                                : () => onSelect(camera.selected!, mode),
                          ),
                    ],
                  ),
                  const Padding(
                    padding: EdgeInsets.symmetric(vertical: 8),
                    child: Text(
                      'Se recuerda el perfil por cámara. Mayor resolución del sensor no garantiza mayor precisión; YOLO conserva su entrada de 640 × 640.',
                    ),
                  ),
                  if (!camera.selected!.isUsb)
                    const Padding(
                      padding: EdgeInsets.symmetric(vertical: 8),
                      child: Text(
                        'Se muestran tamaños anunciados por la cámara. La captura para análisis se reduce cuando supera 1280 píxeles de lado mayor.',
                      ),
                    ),
                  if (offered.isNotEmpty)
                    DropdownButtonFormField<String>(
                      key: ValueKey(
                        '${camera.selected!.id}:${camera.selectedMode?.key}',
                      ),
                      initialValue:
                          offered.any((m) => m.key == camera.selectedMode?.key)
                          ? camera.selectedMode!.key
                          : null,
                      isExpanded: true,
                      decoration: InputDecoration(
                        labelText: camera.selected!.isUsb
                            ? 'Resolución y FPS anunciados'
                            : 'Resolución anunciada por la cámara',
                      ),
                      hint: const Text('Automática eficiente'),
                      items: [
                        for (final mode in offered)
                          DropdownMenuItem(
                            value: mode.key,
                            child: Text(
                              mode.label,
                              overflow: TextOverflow.ellipsis,
                            ),
                          ),
                      ],
                      onChanged: camera.switching
                          ? null
                          : (key) {
                              final mode = offered.firstWhere(
                                (m) => m.key == key,
                              );
                              onSelect(camera.selected!, mode);
                            },
                    ),
                ],
                const SizedBox(height: 16),
                const Text(
                  'La cámara elegida se recuerda. Al desconectar USB se detiene su análisis; no se cambia a otra cámara automáticamente.',
                ),
              ],
            ),
          ),
        ),
      );
    },
  );
}
