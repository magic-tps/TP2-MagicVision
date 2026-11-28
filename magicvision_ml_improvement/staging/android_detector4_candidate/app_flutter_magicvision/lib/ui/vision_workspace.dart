import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'magicvision_theme.dart';
import 'detector_mode_sheet.dart';

const _ink = MagicVisionColors.text;
const _muted = MagicVisionColors.muted;
const _accent = MagicVisionColors.accent;
const _surface = MagicVisionColors.surface;
const _danger = MagicVisionColors.danger;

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
    this.onTalk,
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
    this.selectedModeId = 'essential',
    this.onSelectDetectorMode,
    this.onConfigureClasses,
    this.hasActiveClasses = true,
    this.modelSwitching = false,
    this.onReadText,
    this.onExitReading,
    this.hasCurrentAnalysis,
    this.analysisError = false,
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
  final String? qualityWarning, runtimeStatus, classFilterStatus;
  final VoidCallback? onTalk, onInspectCapture, onClasses;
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
  final String selectedModeId;
  final Future<void> Function(String)? onSelectDetectorMode;
  final ValueChanged<String>? onConfigureClasses;
  final bool hasActiveClasses;
  final bool modelSwitching;

  final VoidCallback? onReadText, onExitReading;
  final bool? hasCurrentAnalysis;
  final bool analysisError;

  bool get detectorUnavailable => analysisError && !reading;

  String get modelLabel =>
      selectedModeId == 'complete' ? 'Modelo 2' : 'Modelo 1';
  bool get paused =>
      ready &&
      !continuous &&
      !reading &&
      !busy &&
      !modelSwitching &&
      !detectorUnavailable;

  Future<void> _selectMode(BuildContext context) async {
    if (onSelectDetectorMode == null || modelSwitching) return;
    final configureMode = await showModalBottomSheet<String>(
      sheetAnimationStyle: MagicVisionMotion.sheetStyle(context),
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      showDragHandle: true,
      backgroundColor: _surface,
      builder: (sheetContext) => DetectorModeSheet(
        selectedModeId: selectedModeId,
        onSelect: onSelectDetectorMode!,
        onConfigureClasses: onConfigureClasses == null
            ? null
            : (modeId) => Navigator.pop(sheetContext, modeId),
      ),
    );
    if (configureMode != null && context.mounted) {
      onConfigureClasses?.call(configureMode);
    }
  }

  @override
  Widget build(BuildContext context) => AnnotatedRegion<SystemUiOverlayStyle>(
    value: const SystemUiOverlayStyle(
      statusBarColor: Colors.transparent,
      statusBarIconBrightness: Brightness.light,
      systemNavigationBarColor: MagicVisionColors.background,
      systemNavigationBarIconBrightness: Brightness.light,
    ),
    child: Scaffold(
      backgroundColor: MagicVisionColors.background,
      body: SafeArea(
        child: FocusTraversalGroup(
          policy: OrderedTraversalPolicy(),
          child: LayoutBuilder(
            builder: (context, box) {
              final horizontal = box.maxWidth > box.maxHeight;
              final header = RepaintBoundary(
                key: const Key('camera-workspace-header'),
                child: MagicVisionHeader(
                  workspace: this,
                  compact:
                      box.maxWidth < 360 ||
                      (MediaQuery.textScalerOf(context).scale(1) > 1.4 &&
                          box.maxWidth < 560),
                  onSelectModel: () => _selectMode(context),
                  onMenu: (value) {
                    if (value == 'camera') {
                      onSelectCamera?.call();
                    } else if (value == 'display') {
                      _showDisplayOptions(context);
                    } else if (value == 'classes') {
                      onClasses?.call();
                    } else {
                      onTool(value);
                    }
                  },
                ),
              );
              final camera = CameraWorkspace(
                preview: preview,
                ready: ready,
                status: status,
                onReconnect: onReconnect,
                landscape: horizontal,
              );
              final dock = CompactEnvironmentDock(
                workspace: this,
                vertical: horizontal,
                onDetails: () => _showEnvironmentDetails(context),
              );
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  header,
                  Expanded(
                    child: horizontal
                        ? Row(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              Expanded(child: camera),
                              SizedBox(
                                width: (box.maxWidth * .32).clamp(220.0, 280.0),
                                child: dock,
                              ),
                            ],
                          )
                        : camera,
                  ),
                  if (!horizontal)
                    ConstrainedBox(
                      constraints: BoxConstraints(
                        maxHeight: box.maxHeight * .4,
                      ),
                      child: dock,
                    ),
                ],
              );
            },
          ),
        ),
      ),
    ),
  );
  Future<void> _showEnvironmentDetails(BuildContext context) async {
    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      showDragHandle: true,
      sheetAnimationStyle: MagicVisionMotion.sheetStyle(context),
      builder: (_) => SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(16, 0, 16, 20),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const MagicVisionSheetHeader(
              title: 'Detalle del entorno',
              subtitle:
                  'Información del análisis mostrado al abrir este panel.',
            ),
            EnvironmentPanel(workspace: this),
          ],
        ),
      ),
    );
  }

  Future<void> _showDisplayOptions(BuildContext context) async {
    await showModalBottomSheet<void>(
      sheetAnimationStyle: MagicVisionMotion.sheetStyle(context),
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      showDragHandle: true,
      backgroundColor: _surface,
      builder: (context) => SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(22, 0, 22, 24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  const Expanded(
                    child: Text(
                      'Vista y último análisis',
                      style: TextStyle(
                        color: _ink,
                        fontSize: 21,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  IconButton(
                    tooltip: 'Cerrar',
                    onPressed: () => Navigator.pop(context),
                    icon: const Icon(Icons.close, color: _ink),
                  ),
                ],
              ),
              if (onToggleBoxes != null)
                _DisplayOption(
                  label: selectedModeId == 'essential'
                      ? 'Contornos de segmentación'
                      : 'Cuadros de detección',
                  value: showBoxes,
                  onPressed: onToggleBoxes!,
                ),
              if (onToggleLabels != null)
                _DisplayOption(
                  label: 'Nombres de objetos',
                  value: showLabels,
                  onPressed: onToggleLabels!,
                ),
              if (onToggleConfidence != null) ...[
                _DisplayOption(
                  label: selectedModeId == 'essential'
                      ? 'Confianza de la segmentación'
                      : 'Porcentajes del detector',
                  value: showConfidence,
                  onPressed: onToggleConfidence!,
                ),
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 8),
                  child: Text(
                    selectedModeId == 'essential'
                        ? 'El porcentaje en vivo es la confianza media de los píxeles del objeto.'
                        : 'El porcentaje del detector no indica que el paso sea seguro.',
                    style: const TextStyle(color: _muted),
                  ),
                ),
              ],
              if (onInspectCapture != null)
                ListTile(
                  contentPadding: EdgeInsets.zero,
                  leading: const Icon(Icons.photo_outlined, color: _accent),
                  title: Text(
                    selectedModeId == 'essential'
                        ? 'Ver captura con segmentación'
                        : 'Ver captura con cuadros',
                  ),
                  trailing: const Icon(Icons.chevron_right),
                  onTap: () {
                    Navigator.pop(context);
                    onInspectCapture!();
                  },
                ),
              if (cameraLabel?.isNotEmpty == true)
                _Detail('Cámara', cameraLabel!),
              if (cameraStatus?.isNotEmpty == true)
                _Detail('Estado de cámara', cameraStatus!),
              if (runtimeStatus?.isNotEmpty == true)
                _Detail('Estado', runtimeStatus!),
              if (classFilterStatus?.isNotEmpty == true)
                _Detail('Objetos y avisos', classFilterStatus!),
              if (detectionCount != null)
                _Detail('Objetos detectados', '$detectionCount'),
              if (captureResolution?.isNotEmpty == true)
                _Detail('Resolución', captureResolution!),
              if (inferenceMs != null)
                _Detail('Análisis del detector', '${inferenceMs!.round()} ms'),
              if (selectedModeId == 'essential' &&
                  timings?['segmentation_ms'] is num)
                _Detail(
                  'Segmentación',
                  '${(timings!['segmentation_ms'] as num).round()} ms',
                ),
              if (timings?['total_ms'] is num)
                _Detail(
                  'Análisis total',
                  '${(timings!['total_ms'] as num).round()} ms',
                ),
              if (capturedAt != null)
                _Detail(
                  'Último análisis',
                  '${capturedAt!.toLocal().hour.toString().padLeft(2, '0')}:${capturedAt!.toLocal().minute.toString().padLeft(2, '0')}:${capturedAt!.toLocal().second.toString().padLeft(2, '0')}',
                ),
              if (hasEstimatedDistances)
                const Padding(
                  padding: EdgeInsets.only(top: 12),
                  child: Text(
                    'Las distancias son aproximadas y no están calibradas.',
                    style: TextStyle(color: _muted),
                  ),
                ),
              if (lastWords.isNotEmpty) _Detail('Último comando', lastWords),
            ],
          ),
        ),
      ),
    );
  }
}

class _DisplayOption extends StatefulWidget {
  const _DisplayOption({
    required this.label,
    required this.value,
    required this.onPressed,
  });
  final String label;
  final bool value;
  final VoidCallback onPressed;
  @override
  State<_DisplayOption> createState() => _DisplayOptionState();
}

class _DisplayOptionState extends State<_DisplayOption> {
  late bool _value = widget.value;
  @override
  Widget build(BuildContext context) => SwitchListTile(
    contentPadding: EdgeInsets.zero,
    title: Text(widget.label, style: const TextStyle(color: _ink)),
    value: _value,
    activeThumbColor: _accent,
    onChanged: (value) {
      widget.onPressed();
      setState(() => _value = value);
    },
  );
}

class _Detail extends StatelessWidget {
  const _Detail(this.label, this.value);
  final String label, value;
  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.only(top: 12),
    child: Text.rich(
      TextSpan(
        text: '$label: ',
        style: const TextStyle(color: _muted, height: 1.4),
        children: [
          TextSpan(
            text: value,
            style: const TextStyle(color: _ink),
          ),
        ],
      ),
    ),
  );
}

class MagicVisionHeader extends StatelessWidget {
  const MagicVisionHeader({
    super.key,
    required this.workspace,
    required this.onSelectModel,
    required this.onMenu,
    this.compact = false,
  });
  final VisionWorkspace workspace;
  final bool compact;
  final VoidCallback onSelectModel;
  final ValueChanged<String> onMenu;
  @override
  Widget build(BuildContext context) {
    final state = workspace.modelSwitching
        ? 'Preparando modelo'
        : workspace.reading
        ? 'Modo lectura'
        : !workspace.ready
        ? 'Cámara no disponible'
        : workspace.detectorUnavailable
        ? 'Asistencia no disponible'
        : workspace.continuous
        ? 'Asistencia activa'
        : 'Asistencia pausada';
    final active =
        workspace.ready &&
        !workspace.detectorUnavailable &&
        (workspace.continuous || workspace.reading);
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
      child: Row(
        children: [
          Semantics(
            label: 'MagicVision. $state',
            liveRegion: true,
            child: ExcludeSemantics(
              child: SizedBox(
                width: 28,
                height: 36,
                child: Stack(
                  alignment: Alignment.center,
                  children: [
                    const Icon(
                      Icons.visibility_outlined,
                      color: MagicVisionColors.primary,
                      size: 27,
                    ),
                    Positioned(
                      right: 0,
                      bottom: 1,
                      child: DecoratedBox(
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: active ? MagicVisionColors.primary : _muted,
                        ),
                        child: const SizedBox(width: 6, height: 6),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
          const SizedBox(width: 8),
          if (compact)
            const Spacer()
          else
            const Expanded(
              child: Text(
                'MagicVision',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 18,
                  color: _ink,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
          const SizedBox(width: 8),
          SizedBox(
            width: MediaQuery.textScalerOf(context).scale(1) > 1.3 ? 148 : 122,
            child: OutlinedButton(
              key: const Key('detector-mode-selector'),
              onPressed:
                  workspace.onSelectDetectorMode != null &&
                      !workspace.modelSwitching
                  ? onSelectModel
                  : null,
              style: OutlinedButton.styleFrom(
                minimumSize: const Size(48, 48),
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 8,
                ),
                side: BorderSide(
                  color: MagicVisionColors.border.withValues(alpha: .6),
                ),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  if (workspace.modelSwitching) ...[
                    const SizedBox(
                      width: 16,
                      height: 16,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        semanticsLabel: 'Preparando modelo',
                      ),
                    ),
                    const SizedBox(width: 6),
                  ],
                  Expanded(
                    child: FittedBox(
                      fit: BoxFit.scaleDown,
                      child: Text(
                        workspace.modelLabel,
                        maxLines: 1,
                        style: const TextStyle(
                          fontSize: 14,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 4),
                  const Icon(Icons.expand_more_rounded, size: 18),
                ],
              ),
            ),
          ),
          PopupMenuButton<String>(
            tooltip: 'Más opciones',
            icon: const Icon(Icons.more_horiz_rounded, color: _ink),
            constraints: const BoxConstraints(minWidth: 230),
            position: PopupMenuPosition.under,
            onSelected: onMenu,
            itemBuilder: (_) => [
              if (workspace.onSelectCamera != null)
                const PopupMenuItem(
                  value: 'camera',
                  child: Text('Seleccionar cámara'),
                ),
              if (workspace.onClasses != null)
                const PopupMenuItem(
                  value: 'classes',
                  child: Text('Clases por modelo'),
                ),
              const PopupMenuItem(
                value: 'display',
                child: Text('Vista y último análisis'),
              ),
              const PopupMenuItem(
                value: 'settings',
                child: Text('Ajustes de asistencia'),
              ),
              const PopupMenuItem(
                value: 'help',
                child: Text('Comandos de voz'),
              ),
              const PopupMenuItem(value: 'contacts', child: Text('Contactos')),
              const PopupMenuItem(value: 'history', child: Text('Historial')),
              const PopupMenuItem(
                value: 'location',
                child: Text('Mi ubicación'),
              ),
              const PopupMenuItem(value: 'time', child: Text('Hora')),
              const PopupMenuItem(value: 'date', child: Text('Fecha')),
              const PopupMenuItem(
                value: 'models',
                child: Text('Estado de los modelos'),
              ),
              const PopupMenuItem(value: 'sos', child: Text('Activar SOS')),
            ],
          ),
        ],
      ),
    );
  }
}

class AssistanceStatus extends StatelessWidget {
  const AssistanceStatus({super.key, required this.workspace});
  final VisionWorkspace workspace;
  @override
  Widget build(BuildContext context) {
    final label = workspace.modelSwitching
        ? 'Preparando modelo'
        : workspace.reading
        ? 'Modo lectura'
        : !workspace.ready
        ? 'Cámara no disponible'
        : workspace.detectorUnavailable
        ? 'Asistencia no disponible'
        : workspace.continuous
        ? 'Asistencia activa'
        : 'Asistencia pausada';
    final active =
        workspace.ready &&
        !workspace.detectorUnavailable &&
        (workspace.continuous || workspace.reading);
    return Semantics(
      liveRegion: true,
      child: Row(
        children: [
          AnimatedContainer(
            duration: MagicVisionMotion.duration(context),
            width: 9,
            height: 9,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: active ? MagicVisionColors.primary : _muted,
              boxShadow: active
                  ? [
                      BoxShadow(
                        color: _accent.withValues(alpha: .2),
                        blurRadius: 9,
                      ),
                    ]
                  : const [],
            ),
          ),
          const SizedBox(width: 9),
          Flexible(
            child: Text(
              label,
              style: TextStyle(
                fontSize: 14,
                fontWeight: FontWeight.w600,
                color: active ? _accent : _muted,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class CameraWorkspace extends StatelessWidget {
  const CameraWorkspace({
    super.key,
    required this.preview,
    required this.ready,
    required this.status,
    required this.onReconnect,
    required this.landscape,
  });
  final Widget preview;
  final bool ready, landscape;
  final String status;
  final VoidCallback onReconnect;
  @override
  Widget build(BuildContext context) => RepaintBoundary(
    key: const Key('vision-camera-preview'),
    child: ColoredBox(
      color: Colors.black,
      child: ready
          ? preview
          : Center(
              child: SingleChildScrollView(
                padding: const EdgeInsets.all(24),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const Icon(
                      Icons.videocam_off_outlined,
                      size: 36,
                      color: _muted,
                    ),
                    const SizedBox(height: 12),
                    Text(
                      status,
                      textAlign: TextAlign.center,
                      style: const TextStyle(
                        color: _ink,
                        fontSize: 16,
                        height: 1.4,
                      ),
                    ),
                  ],
                ),
              ),
            ),
    ),
  );
}

/// A small dock outside the preview; full analysis is opened explicitly.
class CompactEnvironmentDock extends StatelessWidget {
  const CompactEnvironmentDock({
    super.key,
    required this.workspace,
    required this.onDetails,
    this.vertical = false,
  });
  final VisionWorkspace workspace;
  final VoidCallback onDetails;
  final bool vertical;

  @override
  Widget build(BuildContext context) {
    final w = workspace;
    final message = w.modelSwitching
        ? 'Preparando ${w.modelLabel}…'
        : !w.ready
        ? 'Cámara no disponible'
        : w.detectorUnavailable
        ? w.status
        : !w.reading && !w.hasActiveClasses
        ? 'Sin clases activas en ${w.modelLabel}'
        : w.paused
        ? 'Asistencia pausada'
        : !w.highRisk && w.qualityWarning?.isNotEmpty == true
        ? w.qualityWarning!
        : w.description;
    final available = w.ready && !w.busy && !w.modelSwitching;
    final describe = _CompactAction(
      label: w.reading
          ? 'Leer de nuevo'
          : !w.hasActiveClasses
          ? 'Elegir clases'
          : w.detectorUnavailable
          ? 'Reintentar'
          : 'Describir',
      icon: w.reading
          ? Icons.document_scanner_outlined
          : !w.hasActiveClasses
          ? Icons.checklist_rounded
          : w.detectorUnavailable
          ? Icons.refresh_rounded
          : Icons.visibility_outlined,
      primary: true,
      onPressed: available
          ? !w.reading && !w.hasActiveClasses
                ? w.onClasses
                : w.detectorUnavailable
                ? w.onReconnect
                : w.onDescribe
          : null,
    );
    final read = _CompactAction(
      label: w.reading ? 'Volver' : 'Leer texto',
      icon: w.reading ? Icons.arrow_back_rounded : Icons.notes_rounded,
      onPressed: available
          ? w.reading
                ? w.onExitReading ?? w.onReading
                : w.onReadText ?? w.onReading
          : null,
    );
    final pause = IconButton.filledTonal(
      tooltip: w.continuous ? 'Pausar' : 'Reanudar',
      onPressed: w.ready && !w.modelSwitching ? w.onToggle : null,
      style: IconButton.styleFrom(
        minimumSize: const Size(56, 52),
        backgroundColor: MagicVisionColors.surfaceRaised,
        foregroundColor: _accent,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      ),
      icon: Icon(w.continuous ? Icons.pause_rounded : Icons.play_arrow_rounded),
    );
    final controls = !w.ready
        ? _CompactAction(
            label: 'Reconectar cámara',
            icon: Icons.refresh_rounded,
            primary: true,
            onPressed: w.modelSwitching ? null : w.onReconnect,
          )
        : vertical
        ? Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              describe,
              const SizedBox(height: 8),
              read,
              if (!w.reading) ...[const SizedBox(height: 8), pause],
            ],
          )
        : MediaQuery.textScalerOf(context).scale(1) > 1.3
        ? Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              describe,
              const SizedBox(height: 8),
              Row(
                children: [
                  Expanded(child: read),
                  if (!w.reading) ...[const SizedBox(width: 8), pause],
                ],
              ),
            ],
          )
        : Row(
            children: [
              Expanded(child: describe),
              const SizedBox(width: 8),
              Expanded(child: read),
              if (!w.reading) ...[const SizedBox(width: 8), pause],
            ],
          );
    return Material(
      key: const Key('camera-workspace-dock'),
      color: _surface,
      child: SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(12, 0, 12, 10),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                VoiceStatusIndicator(
                  listening: w.listening,
                  speaking: w.speaking,
                  voiceStatus: w.voiceStatus,
                  onStopSpeaking: w.onStopSpeaking,
                  onTalk: w.onTalk,
                  compact: true,
                ),
                if (w.busy || w.modelSwitching)
                  const SizedBox.square(
                    dimension: 14,
                    child: CircularProgressIndicator(
                      strokeWidth: 2,
                      semanticsLabel: 'Preparando análisis',
                    ),
                  ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    message,
                    key: const Key('camera-summary-description'),
                    maxLines: w.highRisk ? 2 : 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      color: w.highRisk ? _danger : _ink,
                      fontSize: 14,
                      height: 1.35,
                    ),
                  ),
                ),
                IconButton(
                  key: const Key('environment-details'),
                  tooltip: 'Ver detalles del entorno',
                  onPressed: onDetails,
                  icon: const Icon(Icons.expand_less_rounded, color: _muted),
                ),
              ],
            ),
            controls,
          ],
        ),
      ),
    );
  }
}

class _CompactAction extends StatelessWidget {
  const _CompactAction({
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
    final style = ButtonStyle(
      minimumSize: const WidgetStatePropertyAll(Size(48, 52)),
      padding: const WidgetStatePropertyAll(
        EdgeInsets.symmetric(horizontal: 10, vertical: 12),
      ),
      shape: WidgetStatePropertyAll(
        RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      ),
    );
    final child = Row(
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        Icon(icon, size: 20),
        const SizedBox(width: 6),
        Flexible(
          child: Text(
            label,
            textAlign: TextAlign.center,
            style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w600),
          ),
        ),
      ],
    );
    return primary
        ? FilledButton(onPressed: onPressed, style: style, child: child)
        : OutlinedButton(onPressed: onPressed, style: style, child: child);
  }
}

class EnvironmentPanel extends StatefulWidget {
  const EnvironmentPanel({super.key, required this.workspace});
  final VisionWorkspace workspace;
  @override
  State<EnvironmentPanel> createState() => _EnvironmentPanelState();
}

class _EnvironmentPanelState extends State<EnvironmentPanel> {
  bool _expanded = false;
  @override
  void didUpdateWidget(covariant EnvironmentPanel oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.workspace.reading != widget.workspace.reading ||
        oldWidget.workspace.selectedModeId != widget.workspace.selectedModeId) {
      _expanded = false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final w = widget.workspace, paused = widget.workspace.paused;
    final message = w.modelSwitching
        ? 'Preparando ${w.modelLabel}. Espera un momento.'
        : !w.ready || w.detectorUnavailable
        ? w.status
        : !w.reading && !w.hasActiveClasses
        ? 'Sin clases activas en ${w.modelLabel}. Elige qué clases detectar.'
        : paused
        ? 'La asistencia está en pausa. Reanuda para actualizar tu entorno.'
        : w.description;
    return _CameraSurface(
      child: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                MagicVisionIconBadge(
                  icon: w.reading
                      ? Icons.notes_rounded
                      : Icons.graphic_eq_rounded,
                  size: 40,
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Semantics(
                    header: true,
                    child: Text(
                      w.reading ? 'Texto reconocido' : 'Tu entorno',
                      style: const TextStyle(
                        color: _ink,
                        fontSize: 22,
                        fontWeight: FontWeight.w700,
                        letterSpacing: -.4,
                      ),
                    ),
                  ),
                ),
                if (w.busy || w.modelSwitching)
                  Padding(
                    padding: const EdgeInsets.only(left: 8),
                    child: SizedBox(
                      width: 20,
                      height: 20,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        semanticsLabel: w.reading
                            ? 'Reconociendo texto'
                            : w.modelSwitching
                            ? 'Preparando modelo'
                            : 'Analizando el entorno',
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 13),
            if (w.highRisk && !w.reading && !paused && !w.modelSwitching)
              const Padding(
                padding: EdgeInsets.only(bottom: 7),
                child: Row(
                  children: [
                    Icon(Icons.warning_amber_rounded, color: _danger, size: 19),
                    SizedBox(width: 7),
                    Flexible(
                      child: Text(
                        'Atención a tu entorno',
                        style: TextStyle(
                          color: _danger,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            LayoutBuilder(
              builder: (context, box) {
                final text = TextPainter(
                  text: TextSpan(
                    text: message,
                    style: DefaultTextStyle.of(
                      context,
                    ).style.merge(const TextStyle(fontSize: 17, height: 1.45)),
                  ),
                  textScaler: MediaQuery.textScalerOf(context),
                  maxLines: w.reading ? 3 : 2,
                  textDirection: Directionality.of(context),
                )..layout(maxWidth: box.maxWidth);
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    AnimatedSize(
                      duration: MagicVisionMotion.duration(context),
                      alignment: Alignment.topLeft,
                      child: TweenAnimationBuilder<double>(
                        key: ValueKey(message),
                        tween: Tween(
                          begin:
                              MagicVisionMotion.duration(context) ==
                                  Duration.zero
                              ? 1
                              : 0,
                          end: 1,
                        ),
                        duration: MagicVisionMotion.duration(context),
                        builder: (context, opacity, child) =>
                            Opacity(opacity: opacity, child: child),
                        child: Text(
                          message,
                          key: const Key('environment-description'),
                          maxLines: _expanded
                              ? null
                              : w.reading
                              ? 3
                              : 2,
                          overflow: _expanded
                              ? TextOverflow.visible
                              : TextOverflow.ellipsis,
                          style: const TextStyle(
                            color: _ink,
                            fontSize: 17,
                            height: 1.45,
                          ),
                        ),
                      ),
                    ),
                    if (text.didExceedMaxLines || _expanded)
                      Align(
                        alignment: Alignment.centerLeft,
                        child: TextButton.icon(
                          key: const Key('environment-expand'),
                          onPressed: () =>
                              setState(() => _expanded = !_expanded),
                          icon: Icon(
                            _expanded
                                ? Icons.expand_less_rounded
                                : Icons.expand_more_rounded,
                          ),
                          label: Text(
                            _expanded
                                ? 'Mostrar menos'
                                : 'Leer descripción completa',
                          ),
                        ),
                      ),
                  ],
                );
              },
            ),
            if (paused && (w.hasCurrentAnalysis ?? w.capturedAt != null))
              TextButton(
                onPressed: () => showModalBottomSheet<void>(
                  sheetAnimationStyle: MagicVisionMotion.sheetStyle(context),
                  context: context,
                  isScrollControlled: true,
                  useSafeArea: true,
                  showDragHandle: true,
                  builder: (_) => SingleChildScrollView(
                    padding: const EdgeInsets.all(24),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const MagicVisionSheetHeader(
                          title: 'Última descripción',
                          subtitle:
                              'La asistencia está pausada. Esta descripción no se está actualizando.',
                        ),
                        SelectableText(
                          w.description,
                          style: Theme.of(context).textTheme.bodyLarge,
                        ),
                      ],
                    ),
                  ),
                ),
                child: const Text('Ver última descripción'),
              ),
            if (!paused &&
                !w.modelSwitching &&
                w.recommendation?.isNotEmpty == true &&
                !w.reading)
              Padding(
                padding: const EdgeInsets.only(top: 8),
                child: Text(
                  w.recommendation!,
                  maxLines: _expanded ? null : 2,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 14,
                    height: 1.4,
                    color: w.highRisk ? _danger : _muted,
                  ),
                ),
              ),
            if (w.qualityWarning?.isNotEmpty == true &&
                !paused &&
                !w.modelSwitching)
              Padding(
                padding: const EdgeInsets.only(top: 10),
                child: MagicVisionNotice(
                  message: w.qualityWarning!,
                  liveRegion: true,
                ),
              ),
            if (w.navigation != null)
              Padding(
                padding: const EdgeInsets.only(top: 8),
                child: Row(
                  children: [
                    const Icon(Icons.navigation_outlined, size: 20),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        w.navigation!,
                        style: const TextStyle(color: _ink),
                      ),
                    ),
                    IconButton(
                      tooltip: 'Detener ruta',
                      onPressed: () => w.onTool('stop-route'),
                      icon: const Icon(Icons.close_rounded),
                    ),
                  ],
                ),
              ),
            if (!w.ready || w.detectorUnavailable) ...[
              const SizedBox(height: 14),
              SizedBox(
                width: double.infinity,
                child: OutlinedButton.icon(
                  onPressed: w.modelSwitching ? null : w.onReconnect,
                  icon: const Icon(Icons.refresh_rounded),
                  label: Text(
                    w.ready ? 'Reintentar asistencia' : 'Reconectar cámara',
                  ),
                ),
              ),
            ],
            const SizedBox(height: 18),
            AssistanceControls(workspace: w),
            const SizedBox(height: 12),
            VoiceStatusIndicator(
              listening: w.listening,
              speaking: w.speaking,
              voiceStatus: w.voiceStatus,
              onStopSpeaking: w.onStopSpeaking,
              onTalk: w.onTalk,
            ),
          ],
        ),
      ),
    );
  }
}

class AssistanceControls extends StatelessWidget {
  const AssistanceControls({super.key, required this.workspace});
  final VisionWorkspace workspace;
  @override
  Widget build(BuildContext context) {
    final w = workspace;
    final available =
        w.ready && !w.modelSwitching && !w.busy && !w.detectorUnavailable;
    final describe = _WorkspaceAction(
      label: w.reading ? 'Leer de nuevo' : 'Describir entorno',
      icon: w.reading
          ? Icons.document_scanner_outlined
          : Icons.visibility_outlined,
      primary: true,
      onPressed: available ? w.onDescribe : null,
    );
    final read = _WorkspaceAction(
      label: w.reading ? 'Volver al entorno' : 'Leer texto',
      icon: w.reading ? Icons.visibility_outlined : Icons.notes_rounded,
      onPressed: !w.modelSwitching && !w.busy && (w.reading || w.ready)
          ? w.reading
                ? w.onExitReading ?? w.onReading
                : w.onReadText ?? w.onReading
          : null,
    );
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        LayoutBuilder(
          builder: (context, box) {
            return box.maxWidth < 322 ||
                    MediaQuery.textScalerOf(context).scale(1) > 1.25
                ? Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [describe, const SizedBox(height: 10), read],
                  )
                : Row(
                    children: [
                      Expanded(flex: 6, child: describe),
                      const SizedBox(width: 10),
                      Expanded(flex: 5, child: read),
                    ],
                  );
          },
        ),
        if (!w.reading) ...[
          const SizedBox(height: 10),
          _WorkspaceAction(
            label: w.continuous ? 'Pausar' : 'Reanudar',
            icon: w.continuous ? Icons.pause_rounded : Icons.play_arrow_rounded,
            onPressed: w.ready && !w.modelSwitching ? w.onToggle : null,
          ),
        ],
      ],
    );
  }
}

class VoiceStatusIndicator extends StatelessWidget {
  const VoiceStatusIndicator({
    super.key,
    required this.listening,
    required this.speaking,
    required this.voiceStatus,
    required this.onStopSpeaking,
    this.onTalk,
    this.compact = false,
  });
  final bool compact;
  final bool listening, speaking;
  final String voiceStatus;
  final VoidCallback onStopSpeaking;
  final VoidCallback? onTalk;
  @override
  Widget build(BuildContext context) {
    final missing = voiceStatus.toLowerCase().contains('sin permiso');
    final label = missing
        ? 'Sin permiso de micrófono'
        : speaking
        ? 'Reproduciendo voz'
        : listening
        ? 'Escuchando'
        : 'Micrófono desactivado';
    final detail = missing
        ? 'Habilita el micrófono en los ajustes de Android.'
        : voiceStatus.startsWith('Voz:') ||
              voiceStatus.contains('no disponible') ||
              voiceStatus.contains('no se pudo')
        ? voiceStatus
        : null;
    final talkButton = IconButton(
      tooltip: 'Hablar',
      onPressed: onTalk,
      icon: Icon(
        listening ? Icons.mic_rounded : Icons.mic_none_rounded,
        color: listening ? _accent : _ink,
      ),
    );
    if (compact) {
      return Semantics(label: detail ?? label, child: talkButton);
    }
    return Semantics(
      liveRegion: true,
      child: Row(
        children: [
          ExcludeSemantics(
            child: Icon(
              missing
                  ? Icons.mic_off_outlined
                  : speaking
                  ? Icons.volume_up_outlined
                  : listening
                  ? Icons.mic_none_rounded
                  : Icons.mic_off_outlined,
              size: 21,
              color: listening && !missing ? MagicVisionColors.primary : _muted,
            ),
          ),
          const SizedBox(width: 9),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  label,
                  style: const TextStyle(
                    color: _muted,
                    fontSize: 14,
                    height: 1.35,
                  ),
                ),
                if (detail != null)
                  Text(
                    detail,
                    style: const TextStyle(color: _muted, fontSize: 12),
                  ),
              ],
            ),
          ),
          if (onTalk != null) talkButton,
          if (speaking)
            IconButton(
              tooltip: 'Silenciar voz',
              onPressed: onStopSpeaking,
              icon: const Icon(Icons.volume_off_outlined, color: _ink),
            ),
        ],
      ),
    );
  }
}

class _WorkspaceAction extends StatelessWidget {
  const _WorkspaceAction({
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
    final style = ButtonStyle(
      minimumSize: const WidgetStatePropertyAll(Size(48, 56)),
      padding: const WidgetStatePropertyAll(
        EdgeInsets.symmetric(horizontal: 12, vertical: 16),
      ),
      foregroundColor: WidgetStateProperty.resolveWith(
        (states) => states.contains(WidgetState.disabled)
            ? _muted.withValues(alpha: .65)
            : primary
            ? MagicVisionColors.onAccent
            : _ink,
      ),
      shape: WidgetStatePropertyAll(
        RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(MagicVisionRadii.control),
        ),
      ),
      side: const WidgetStatePropertyAll(
        BorderSide(color: MagicVisionColors.border),
      ),
    );
    final child = Row(
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        Icon(icon, size: 23),
        const SizedBox(width: 9),
        Flexible(
          child: Text(
            label,
            textAlign: TextAlign.center,
            style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 15),
          ),
        ),
      ],
    );
    return primary
        ? FilledButton(
            onPressed: onPressed,
            style: style.copyWith(
              backgroundColor: WidgetStateProperty.resolveWith(
                (s) => s.contains(WidgetState.disabled)
                    ? MagicVisionColors.surfaceRaised
                    : MagicVisionColors.primary,
              ),
              side: const WidgetStatePropertyAll(BorderSide.none),
            ),
            child: child,
          )
        : OutlinedButton(
            onPressed: onPressed,
            style: style.copyWith(
              backgroundColor: const WidgetStatePropertyAll(Color(0x75192a39)),
            ),
            child: child,
          );
  }
}

class _CameraSurface extends StatelessWidget {
  const _CameraSurface({required this.child});
  final Widget child;
  @override
  Widget build(BuildContext context) => RepaintBoundary(
    child: Container(
      clipBehavior: Clip.antiAlias,
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: const [Color(0xf21a3438), Color(0xf5081722)],
        ),
        borderRadius: BorderRadius.circular(MagicVisionRadii.card),
        border: Border.all(
          color: MagicVisionColors.border.withValues(alpha: .85),
        ),
        boxShadow: const [
          BoxShadow(
            color: Color(0x42000000),
            blurRadius: 18,
            offset: Offset(0, 6),
          ),
        ],
      ),
      child: Stack(
        children: [
          Positioned.fill(
            child: IgnorePointer(
              child: ExcludeSemantics(
                child: CustomPaint(
                  painter: _SurfaceAccentPainter(header: false),
                ),
              ),
            ),
          ),
          Padding(padding: const EdgeInsets.all(16), child: child),
        ],
      ),
    ),
  );
}

class _SurfaceAccentPainter extends CustomPainter {
  const _SurfaceAccentPainter({required this.header});
  final bool header;
  @override
  void paint(Canvas canvas, Size size) {
    final p = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1
      ..color = _accent.withValues(alpha: .2);
    final path = Path();
    if (header) {
      path.moveTo(size.width * .4, 0);
      path.quadraticBezierTo(
        size.width * .7,
        size.height * .32,
        size.width,
        size.height * .08,
      );
    } else {
      path.moveTo(size.width * .38, size.height);
      path.quadraticBezierTo(
        size.width * .8,
        size.height * .7,
        size.width,
        size.height * .92,
      );
    }
    canvas.drawPath(path, p);
  }

  @override
  bool shouldRepaint(covariant _SurfaceAccentPainter old) =>
      old.header != header;
}
