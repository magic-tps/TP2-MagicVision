import 'package:flutter/material.dart';

const _ink = Color(0xfff1f5f9);
const _muted = Color(0xffbac5d5);
const _accent = Color(0xff60a5fa);
const _surface = Color(0xff101722);
const _danger = Color(0xfff87171);

class VisionWorkspace extends StatelessWidget {
  const VisionWorkspace({
    super.key,
    required this.preview,
    required this.ready,
    required this.continuous,
    required this.reading,
    required this.busy,
    required this.speaking,
    required this.listening,
    required this.status,
    required this.description,
    required this.voiceStatus,
    required this.lastWords,
    required this.objects,
    required this.highRisk,
    required this.onToggle,
    required this.onDescribe,
    required this.onReading,
    required this.onStopSpeaking,
    required this.onReconnect,
    required this.onTool,
    this.navigation,
    this.capturedAt,
    this.inferenceMs,
    this.riskLevel,
    this.recommendation,
    this.cameraLabel,
    this.cameraStatus,
    this.captureResolution,
    this.detectionCount,
    this.timings,
    this.qualityWarning,
    this.runtimeStatus,
    this.onInspectCapture,
    this.classFilterStatus,
    this.onClasses,
    this.hasEstimatedDistances = false,
    this.showBoxes = true,
    this.showLabels = true,
    this.showConfidence = true,
    this.onSelectCamera,
    this.onToggleBoxes,
    this.onToggleLabels,
    this.onToggleConfidence,
  });

  final Widget preview;
  final bool ready, continuous, reading, busy, speaking, listening, highRisk;
  final String status, description, voiceStatus, lastWords;
  final List<String> objects;
  final String? navigation;
  final DateTime? capturedAt;
  final double? inferenceMs;
  final String? riskLevel, recommendation;
  final String? cameraLabel, cameraStatus, captureResolution;
  final int? detectionCount;
  final Map<String, dynamic>? timings;
  final String? qualityWarning;
  final String? runtimeStatus;
  final VoidCallback? onInspectCapture;
  final String? classFilterStatus;
  final VoidCallback? onClasses;
  final bool hasEstimatedDistances;
  final bool showBoxes, showLabels, showConfidence;
  final VoidCallback? onSelectCamera,
      onToggleBoxes,
      onToggleLabels,
      onToggleConfidence;
  final VoidCallback onToggle,
      onDescribe,
      onReading,
      onStopSpeaking,
      onReconnect;
  final ValueChanged<String> onTool;

  @override
  Widget build(BuildContext context) => Scaffold(
    backgroundColor: const Color(0xff05070b),
    body: SafeArea(
      child: LayoutBuilder(
        builder: (context, constraints) {
          final landscape = constraints.maxWidth > constraints.maxHeight;
          final sideWidth = constraints.maxWidth * .49 - 18;
          return Stack(
            fit: StackFit.expand,
            children: [
              Positioned.fill(
                child: RepaintBoundary(
                  key: const Key('vision-camera-preview'),
                  child: ready
                      ? preview
                      : Center(
                          child: Padding(
                            padding: const EdgeInsets.all(24),
                            child: Column(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                const Icon(
                                  Icons.videocam_off_outlined,
                                  size: 42,
                                  color: _muted,
                                ),
                                const SizedBox(height: 12),
                                Text(
                                  status,
                                  textAlign: TextAlign.center,
                                  style: const TextStyle(color: _ink),
                                ),
                                TextButton.icon(
                                  onPressed: onReconnect,
                                  icon: const Icon(Icons.refresh),
                                  label: const Text('Reconectar cámara'),
                                ),
                              ],
                            ),
                          ),
                        ),
                ),
              ),
              const IgnorePointer(
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    gradient: LinearGradient(
                      begin: Alignment.topCenter,
                      end: Alignment.bottomCenter,
                      colors: [
                        Color(0x6605070b),
                        Color(0x0005070b),
                        Color(0x7705070b),
                      ],
                    ),
                  ),
                ),
              ),
              Positioned(
                left: 12,
                top: 12,
                right: landscape ? null : 12,
                width: landscape ? sideWidth : null,
                child: ConstrainedBox(
                  constraints: BoxConstraints(
                    maxHeight: constraints.maxHeight * .44,
                  ),
                  child: SingleChildScrollView(child: _statusPanel()),
                ),
              ),
              Positioned(
                left: landscape ? null : 12,
                right: 12,
                bottom: 12,
                top: landscape ? 12 : null,
                width: landscape ? sideWidth : null,
                child: ConstrainedBox(
                  constraints: BoxConstraints(
                    maxHeight: landscape
                        ? constraints.maxHeight - 24
                        : constraints.maxHeight * .53,
                  ),
                  child: _commandPanel(),
                ),
              ),
            ],
          );
        },
      ),
    ),
  );

  Widget _statusPanel() => _Panel(
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Row(
          children: [
            const Icon(Icons.visibility_outlined, color: _accent, size: 23),
            const SizedBox(width: 8),
            const Expanded(
              child: Text(
                'MagicVision',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: _ink,
                  fontSize: 17,
                  fontWeight: FontWeight.w800,
                ),
              ),
            ),
            IconButton(
              tooltip: 'Activar SOS',
              onPressed: () => onTool('sos'),
              icon: const Icon(Icons.sos_outlined, color: _danger),
            ),
            PopupMenuButton<String>(
              tooltip: 'Más opciones',
              onSelected: onTool,
              itemBuilder: (_) => const [
                PopupMenuItem(value: 'help', child: Text('Comandos de voz')),
                PopupMenuItem(value: 'contacts', child: Text('Contactos')),
                PopupMenuItem(value: 'history', child: Text('Historial')),
                PopupMenuItem(
                  value: 'settings',
                  child: Text('Ajustes de asistencia'),
                ),
                PopupMenuItem(value: 'location', child: Text('Mi ubicación')),
                PopupMenuItem(value: 'time', child: Text('Hora')),
                PopupMenuItem(value: 'date', child: Text('Fecha')),
                PopupMenuItem(
                  value: 'models',
                  child: Text('Estado de los modelos'),
                ),
              ],
            ),
          ],
        ),
        if (onSelectCamera != null) ...[
          TextButton.icon(
            onPressed: onSelectCamera,
            icon: const Icon(Icons.switch_camera_outlined),
            label: const Text('Seleccionar cámara'),
          ),
          Text(
            '${cameraLabel ?? ''} · ${cameraStatus ?? ''}',
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(color: _muted, fontSize: 11),
          ),
        ],
        Text(
          reading
              ? 'Modo lectura'
              : continuous
              ? 'Asistencia activa'
              : 'Asistencia pausada',
          style: const TextStyle(
            color: _accent,
            fontSize: 12,
            fontWeight: FontWeight.w700,
          ),
        ),
        if (onClasses != null)
          TextButton.icon(
            onPressed: onClasses,
            icon: const Icon(Icons.filter_list),
            label: Text(classFilterStatus ?? 'Clases de detección'),
          ),
        if (runtimeStatus != null)
          Text(
            runtimeStatus!,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(color: _muted, fontSize: 11),
          ),
        const SizedBox(height: 6),
        Row(
          children: [
            Icon(
              listening
                  ? Icons.mic
                  : speaking
                  ? Icons.volume_up_outlined
                  : Icons.mic_none,
              size: 16,
              color: listening ? const Color(0xfff8d66d) : _muted,
            ),
            const SizedBox(width: 7),
            Expanded(
              child: Text(
                speaking ? 'Describiendo el entorno' : voiceStatus,
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(color: _muted, fontSize: 12),
              ),
            ),
          ],
        ),
      ],
    ),
  );

  Widget _commandPanel() => _Panel(
    danger: highRisk && !reading,
    child: SingleChildScrollView(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(
                reading
                    ? Icons.document_scanner_outlined
                    : highRisk
                    ? Icons.warning_amber_outlined
                    : Icons.radar_outlined,
                size: 20,
                color: highRisk && !reading ? _danger : _accent,
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  reading
                      ? 'Texto reconocido'
                      : highRisk
                      ? 'Peligro detectado'
                      : 'Tu entorno',
                  style: const TextStyle(
                    color: _ink,
                    fontSize: 15,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
              if (speaking)
                IconButton(
                  onPressed: onStopSpeaking,
                  tooltip: 'Silenciar voz',
                  icon: const Icon(Icons.volume_off_outlined, size: 21),
                ),
            ],
          ),
          const SizedBox(height: 8),
          if (onInspectCapture != null)
            Align(
              alignment: Alignment.centerLeft,
              child: TextButton.icon(
                onPressed: onInspectCapture,
                icon: const Icon(Icons.photo_outlined),
                label: const Text('Ver captura con cuadros'),
              ),
            ),
          if (qualityWarning != null)
            Semantics(
              liveRegion: true,
              child: Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: Text(
                  qualityWarning!,
                  style: const TextStyle(
                    color: Color(0xffffbf47),
                    fontSize: 13,
                  ),
                ),
              ),
            ),
          if (detectionCount != null ||
              captureResolution?.isNotEmpty == true) ...[
            Text(
              [
                if (detectionCount != null) '$detectionCount objetos',
                if (inferenceMs != null)
                  'Detector ${inferenceMs!.toStringAsFixed(0)} ms',
                if (timings?['depth_ms'] is num)
                  'Depth ${(timings!['depth_ms'] as num).toStringAsFixed(0)} ms',
                if (timings?['total_ms'] is num)
                  'Total ${(timings!['total_ms'] as num).toStringAsFixed(0)} ms',
              ].join(' · '),
              style: const TextStyle(fontSize: 11, color: _muted),
            ),
            if (captureResolution?.isNotEmpty == true)
              Text(
                captureResolution!,
                style: const TextStyle(fontSize: 11, color: _muted),
              ),
            if (capturedAt != null)
              Text(
                'Último análisis · ${capturedAt!.toLocal().hour.toString().padLeft(2, '0')}:${capturedAt!.toLocal().minute.toString().padLeft(2, '0')}:${capturedAt!.toLocal().second.toString().padLeft(2, '0')}',
                style: const TextStyle(fontSize: 11, color: _muted),
              ),
          ],
          if (onToggleBoxes != null)
            Wrap(
              spacing: 6,
              children: [
                IconButton.filledTonal(
                  tooltip: showBoxes ? 'Ocultar cuadros' : 'Mostrar cuadros',
                  isSelected: showBoxes,
                  onPressed: onToggleBoxes,
                  icon: const Icon(Icons.crop_free),
                ),
                IconButton.filledTonal(
                  tooltip: showLabels
                      ? 'Ocultar etiquetas'
                      : 'Mostrar etiquetas',
                  isSelected: showLabels,
                  onPressed: onToggleLabels,
                  icon: const Icon(Icons.label_outline),
                ),
                IconButton.filledTonal(
                  tooltip: showConfidence
                      ? 'Ocultar porcentajes'
                      : 'Mostrar porcentajes',
                  isSelected: showConfidence,
                  onPressed: onToggleConfidence,
                  icon: const Icon(Icons.percent),
                ),
              ],
            ),
          if (onToggleConfidence != null && showConfidence)
            const Text(
              'Porcentaje del detector: no indica que el paso sea seguro.',
              style: TextStyle(fontSize: 11, color: _muted),
            ),
          if (hasEstimatedDistances)
            const Text(
              'Distancias de Depth aproximadas, sin calibración.',
              style: TextStyle(fontSize: 11, color: _muted),
            ),
          Text(
            description,
            maxLines: reading ? 6 : 3,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(color: _ink, fontSize: 14, height: 1.35),
          ),
          if (!reading && recommendation?.isNotEmpty == true) ...[
            const SizedBox(height: 6),
            Text(
              recommendation!,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: highRisk ? _danger : _muted,
                fontSize: 12,
                height: 1.3,
              ),
            ),
          ],
          if (navigation != null) ...[
            const SizedBox(height: 8),
            Row(
              children: [
                const Icon(Icons.navigation_outlined, size: 18, color: _accent),
                const SizedBox(width: 7),
                Expanded(
                  child: Text(
                    navigation!,
                    style: const TextStyle(color: _ink, fontSize: 13),
                  ),
                ),
                IconButton(
                  tooltip: 'Detener ruta',
                  onPressed: () => onTool('stop-route'),
                  icon: const Icon(Icons.close, size: 20),
                ),
              ],
            ),
          ],
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(
                child: _Action(
                  label: reading ? 'Leer ahora' : '¿Qué ves?',
                  icon: reading
                      ? Icons.document_scanner_outlined
                      : Icons.visibility_outlined,
                  primary: true,
                  onPressed: ready ? onDescribe : null,
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: _Action(
                  label: continuous ? 'Pausar' : 'Reanudar',
                  icon: continuous ? Icons.pause : Icons.play_arrow,
                  onPressed: ready && !reading ? onToggle : null,
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              Expanded(
                child: _Action(
                  label: reading ? 'Volver al entorno' : 'Leer un texto',
                  icon: reading
                      ? Icons.visibility_outlined
                      : Icons.chrome_reader_mode_outlined,
                  onPressed: onReading,
                ),
              ),
              const SizedBox(width: 4),
              IconButton(
                tooltip: 'Contactos',
                onPressed: () => onTool('contacts'),
                icon: const Icon(Icons.contacts_outlined),
              ),
              IconButton(
                tooltip: 'Historial',
                onPressed: () => onTool('history'),
                icon: const Icon(Icons.history),
              ),
            ],
          ),
          if (lastWords.isNotEmpty) ...[
            const SizedBox(height: 8),
            Text(
              'Último comando: $lastWords',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(color: _muted, fontSize: 11),
            ),
          ],
        ],
      ),
    ),
  );
}

class _Panel extends StatelessWidget {
  const _Panel({required this.child, this.danger = false});
  final Widget child;
  final bool danger;

  @override
  Widget build(BuildContext context) => Container(
    padding: const EdgeInsets.all(12),
    decoration: BoxDecoration(
      color: _surface.withValues(alpha: .86),
      borderRadius: BorderRadius.circular(8),
      border: Border.all(
        color: danger
            ? _danger.withValues(alpha: .75)
            : const Color(0x22ffffff),
      ),
    ),
    child: child,
  );
}

class _Action extends StatelessWidget {
  const _Action({
    required this.label,
    required this.icon,
    required this.onPressed,
    this.primary = false,
  });
  final String label;
  final IconData icon;
  final VoidCallback? onPressed;
  final bool primary;

  @override
  Widget build(BuildContext context) {
    final child = Row(
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        Icon(icon, size: 19),
        const SizedBox(width: 7),
        Flexible(
          child: Text(
            label,
            textAlign: TextAlign.center,
            style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 13),
          ),
        ),
      ],
    );
    final style = ButtonStyle(
      minimumSize: const WidgetStatePropertyAll(Size(0, 48)),
      padding: const WidgetStatePropertyAll(
        EdgeInsets.symmetric(horizontal: 10, vertical: 12),
      ),
      foregroundColor: WidgetStateProperty.resolveWith(
        (states) => states.contains(WidgetState.disabled)
            ? _muted.withValues(alpha: .5)
            : primary
            ? const Color(0xff08162c)
            : _ink,
      ),
      shape: WidgetStatePropertyAll(
        RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
      ),
    );
    return primary
        ? FilledButton(
            onPressed: onPressed,
            style: style.copyWith(
              backgroundColor: WidgetStateProperty.resolveWith(
                (states) => states.contains(WidgetState.disabled)
                    ? const Color(0xff233144)
                    : _accent,
              ),
            ),
            child: child,
          )
        : OutlinedButton(onPressed: onPressed, style: style, child: child);
  }
}
