import 'package:flutter/material.dart';
import 'magicvision_theme.dart';

/// Chooses the class scope. The caller owns the detector lifecycle.
class DetectorModeSheet extends StatefulWidget {
  const DetectorModeSheet({
    super.key,
    required this.selectedModeId,
    required this.onSelect,
    this.onConfigureClasses,
  });

  final String selectedModeId;
  final Future<void> Function(String) onSelect;
  final ValueChanged<String>? onConfigureClasses;

  @override
  State<DetectorModeSheet> createState() => _DetectorModeSheetState();
}

class _DetectorModeSheetState extends State<DetectorModeSheet> {
  String? _pending;
  String? _error;

  Future<void> _select(String id) async {
    if (_pending != null) return;
    if (id == widget.selectedModeId) {
      Navigator.pop(context);
      return;
    }
    setState(() {
      _pending = id;
      _error = null;
    });
    try {
      await widget.onSelect(id);
      if (mounted) Navigator.pop(context);
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _pending = null;
        _error = 'No se pudo cambiar el modo. Inténtalo de nuevo.';
      });
    }
  }

  @override
  Widget build(BuildContext context) => SafeArea(
    child: SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(22, 0, 22, 28),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Expanded(
                child: Text(
                  'Elegir modelo',
                  style: TextStyle(
                    color: MagicVisionColors.text,
                    fontSize: 23,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
              IconButton(
                tooltip: 'Cerrar',
                onPressed: _pending == null
                    ? () => Navigator.pop(context)
                    : null,
                icon: const Icon(Icons.close, color: MagicVisionColors.text),
              ),
            ],
          ),
          const SizedBox(height: 8),
          const Text(
            'Elige la asistencia que necesitas en este momento.',
            style: TextStyle(
              color: MagicVisionColors.muted,
              fontSize: 15,
              height: 1.4,
            ),
          ),
          const SizedBox(height: 22),
          _ModeOption(
            id: 'essential',
            label: 'Modelo 1',
            count: 'Asistencia esencial',
            description:
                'Segmentación de personas, tachos, escaleras y puertas.',
            icon: Icons.center_focus_strong,
            selected: widget.selectedModeId == 'essential',
            pending: _pending == 'essential',
            onPressed: _pending == null ? () => _select('essential') : null,
            onConfigureClasses:
                widget.onConfigureClasses == null || _pending != null
                ? null
                : () => widget.onConfigureClasses!('essential'),
          ),
          const SizedBox(height: 12),
          _ModeOption(
            id: 'complete',
            label: 'Modelo 2',
            count: 'Exploración ampliada',
            description:
                'Detección con cajas de 22 clases: vehículos, rampas, mobiliario y otros objetos.',
            icon: Icons.grid_view,
            selected: widget.selectedModeId == 'complete',
            pending: _pending == 'complete',
            onPressed: _pending == null ? () => _select('complete') : null,
            onConfigureClasses:
                widget.onConfigureClasses == null || _pending != null
                ? null
                : () => widget.onConfigureClasses!('complete'),
          ),
          if (_pending != null)
            Padding(
              padding: const EdgeInsets.only(top: 18),
              child: Semantics(
                liveRegion: true,
                child: const Text(
                  'Preparando modelo. Espera un momento…',
                  style: TextStyle(color: MagicVisionColors.accent),
                ),
              ),
            ),
          if (_error != null)
            Padding(
              padding: const EdgeInsets.only(top: 18),
              child: Semantics(
                liveRegion: true,
                child: Text(
                  _error!,
                  style: const TextStyle(color: Color(0xffffb4a9)),
                ),
              ),
            ),
        ],
      ),
    ),
  );
}

class _ModeOption extends StatelessWidget {
  const _ModeOption({
    required this.id,
    required this.label,
    required this.count,
    required this.description,
    required this.icon,
    required this.selected,
    required this.pending,
    required this.onPressed,
    this.onConfigureClasses,
  });
  final String id, label, count, description;
  final IconData icon;
  final bool selected, pending;
  final VoidCallback? onPressed;
  final VoidCallback? onConfigureClasses;

  @override
  Widget build(BuildContext context) => Semantics(
    selected: selected,
    button: true,
    child: Material(
      color: selected
          ? const Color(0xff1c3934)
          : MagicVisionColors.surfaceRaised,
      borderRadius: BorderRadius.circular(20),
      child: InkWell(
        key: ValueKey('detector-mode-$id'),
        borderRadius: BorderRadius.circular(20),
        onTap: onPressed,
        child: Container(
          padding: const EdgeInsets.all(18),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(20),
            border: Border.all(
              width: selected ? 1.5 : 1,
              color: selected
                  ? MagicVisionColors.accent
                  : MagicVisionColors.border,
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Icon(icon, color: MagicVisionColors.accent, size: 25),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      label,
                      style: const TextStyle(
                        color: MagicVisionColors.text,
                        fontSize: 19,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  if (pending)
                    const SizedBox(
                      width: 22,
                      height: 22,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        color: MagicVisionColors.accent,
                      ),
                    )
                  else if (selected)
                    const Icon(
                      Icons.check_circle,
                      color: MagicVisionColors.accent,
                    ),
                ],
              ),
              const SizedBox(height: 12),
              Text(
                count,
                style: const TextStyle(
                  color: MagicVisionColors.accent,
                  fontWeight: FontWeight.w700,
                  fontSize: 13,
                ),
              ),
              const SizedBox(height: 5),
              Text(
                description,
                style: const TextStyle(
                  color: MagicVisionColors.muted,
                  fontSize: 14,
                  height: 1.4,
                ),
              ),
              if (onConfigureClasses != null) ...[
                const SizedBox(height: 8),
                Align(
                  alignment: Alignment.centerLeft,
                  child: TextButton.icon(
                    key: ValueKey('configure-model-classes-$id'),
                    onPressed: onConfigureClasses,
                    icon: const Icon(Icons.checklist_rounded),
                    label: const Text('Elegir clases'),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    ),
  );
}
