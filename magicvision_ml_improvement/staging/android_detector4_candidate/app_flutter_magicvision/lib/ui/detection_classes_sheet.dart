import 'dart:async';

import 'package:flutter/material.dart';

import '../core/config/campus_contract.dart';
import '../core/config/detection_mode.dart';
import '../core/services/assistance_preferences.dart';
import '../core/services/walking_assist.dart' show campusSpanish;
import 'magicvision_theme.dart';

/// Edits each model's saved class selection without selecting an inference graph.
class DetectionClassesSheet extends StatefulWidget {
  const DetectionClassesSheet({
    super.key,
    required this.preferences,
    required this.initialModeId,
    required this.activeModeId,
    required this.onChanged,
  });

  final AssistancePreferences preferences;
  final String initialModeId, activeModeId;
  final Future<void> Function() onChanged;

  @override
  State<DetectionClassesSheet> createState() => _DetectionClassesSheetState();
}

class _DetectionClassesSheetState extends State<DetectionClassesSheet> {
  late String _editingMode;
  final _excluded = <String, Set<int>>{};
  final _loading = <String>{};
  final _loadErrors = <String>{};
  final _saveErrors = <String, String>{};
  final _revisions = <String, int>{};
  final _pending = <String, int>{};
  Future<void> _saveQueue = Future.value();
  String _search = '';
  bool _refreshAfterSave = false;
  int _refreshGeneration = 0;

  @override
  void initState() {
    super.initState();
    _editingMode = DetectionMode.fromId(widget.initialModeId).id;
    widget.preferences.addListener(_preferencesChanged);
    unawaited(_load(_editingMode));
  }

  @override
  void dispose() {
    widget.preferences.removeListener(_preferencesChanged);
    super.dispose();
  }

  bool get _hasPendingSaves => _pending.values.any((count) => count > 0);

  void _preferencesChanged() {
    if (_hasPendingSaves) {
      _refreshAfterSave = true;
      return;
    }
    unawaited(_refreshActiveSelection());
  }

  Future<void> _refreshActiveSelection() async {
    if (_hasPendingSaves) {
      _refreshAfterSave = true;
      return;
    }
    final mode = widget.activeModeId;
    final revision = _revisions[mode] ?? 0;
    final generation = ++_refreshGeneration;
    try {
      final value = await widget.preferences.excludedClassesForMode(mode);
      if (!mounted || generation != _refreshGeneration) return;
      if (_hasPendingSaves || (_revisions[mode] ?? 0) != revision) {
        _refreshAfterSave = true;
        return;
      }
      setState(() => _excluded[mode] = Set.of(value));
    } catch (_) {
      if (!mounted || generation != _refreshGeneration) return;
      setState(
        () => _saveErrors[mode] =
            'No se pudo actualizar la selección. Vuelve a abrir el panel.',
      );
    }
  }

  List<int> _classIds(String mode) => DetectionMode.fromId(mode).classIds;

  Future<void> _load(String mode) async {
    if (_loading.contains(mode)) return;
    setState(() {
      _loading.add(mode);
      _loadErrors.remove(mode);
    });
    try {
      final value = await widget.preferences.excludedClassesForMode(mode);
      if (!mounted) return;
      setState(() {
        _excluded.putIfAbsent(mode, () => Set.of(value));
        _loading.remove(mode);
      });
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _loading.remove(mode);
        _loadErrors.add(mode);
      });
    }
  }

  void _editMode(String mode) {
    if (mode == _editingMode) return;
    setState(() {
      _editingMode = mode;
      _search = '';
    });
    if (!_excluded.containsKey(mode)) unawaited(_load(mode));
  }

  void _save(String mode, Set<int> excluded) {
    // Capture the target and value at the tap, not when a queued write begins.
    final snapshot = Set<int>.of(excluded);
    final preferences = widget.preferences;
    final onChanged = widget.onChanged;
    final applyToActive = mode == widget.activeModeId;
    final revision = (_revisions[mode] ?? 0) + 1;
    setState(() {
      _excluded[mode] = snapshot;
      _revisions[mode] = revision;
      _pending[mode] = (_pending[mode] ?? 0) + 1;
      _saveErrors.remove(mode);
    });
    _saveQueue = _saveQueue.then((_) async {
      var persisted = false;
      String? error;
      try {
        await preferences.setExcludedClassesForMode(mode, snapshot);
        persisted = true;
        if (applyToActive) await onChanged();
      } catch (_) {
        error = persisted
            ? 'Clases guardadas. No se pudo actualizar el modelo activo.'
            : 'No se pudo guardar la selección. Reintenta.';
      }
      if (!mounted) return;
      setState(() {
        _pending[mode] = (_pending[mode] ?? 1) - 1;
        if (_revisions[mode] == revision) {
          if (error == null) {
            _saveErrors.remove(mode);
          } else {
            _saveErrors[mode] = error;
          }
        }
      });
      if (!_hasPendingSaves && _refreshAfterSave) {
        _refreshAfterSave = false;
        unawaited(_refreshActiveSelection());
      }
    });
  }

  String _label(int id) => switch (id) {
    0 => 'Personas',
    10 => 'Tachos de basura',
    5 => 'Escaleras',
    13 => 'Puertas',
    _ => campusSpanish(campusClassNames[id]),
  };

  @override
  Widget build(BuildContext context) {
    final mode = _editingMode;
    final ids = _classIds(mode);
    final excluded = _excluded[mode];
    final enabled = excluded == null
        ? 0
        : ids.where((id) => !excluded.contains(id)).length;
    final saving = (_pending[mode] ?? 0) > 0;
    final modelName = mode == 'essential' ? 'Modelo 1' : 'Modelo 2';
    return SafeArea(
      child: SizedBox(
        height: MediaQuery.sizeOf(context).height * .9,
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 4, 12, 4),
              child: Row(
                children: [
                  const Expanded(
                    child: Text(
                      'Elegir clases',
                      style: TextStyle(
                        fontSize: 23,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  IconButton(
                    tooltip: 'Cerrar',
                    onPressed: () => Navigator.pop(context),
                    icon: const Icon(Icons.close),
                  ),
                ],
              ),
            ),
            Expanded(
              child: SingleChildScrollView(
                key: const Key('detection-classes-scroll'),
                padding: const EdgeInsets.fromLTRB(20, 8, 20, 12),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Elige qué objetos se muestran y generan avisos en cada modelo.',
                    ),
                    const SizedBox(height: 12),
                    Wrap(
                      spacing: 10,
                      runSpacing: 8,
                      children: [
                        for (final id in ['essential', 'complete'])
                          ChoiceChip(
                            key: ValueKey('class-edit-mode-$id'),
                            label: Text(
                              id == 'essential' ? 'Modelo 1' : 'Modelo 2',
                              style: const TextStyle(fontFamily: 'Roboto'),
                            ),
                            selected: mode == id,
                            onSelected: (_) => _editMode(id),
                          ),
                      ],
                    ),
                    const SizedBox(height: 8),
                    Text(
                      mode == widget.activeModeId
                          ? '$modelName está en uso.'
                          : 'Estás editando $modelName. El modelo en uso se mantiene.',
                      style: const TextStyle(color: MagicVisionColors.muted),
                    ),
                    const SizedBox(height: 16),
                    if (_loading.contains(mode))
                      const Padding(
                        padding: EdgeInsets.all(24),
                        child: Center(child: CircularProgressIndicator()),
                      )
                    else if (_loadErrors.contains(mode)) ...[
                      const Text('No se pudieron cargar las clases.'),
                      TextButton(
                        key: const Key('retry-load-classes'),
                        onPressed: () => unawaited(_load(mode)),
                        child: const Text('Reintentar'),
                      ),
                    ] else if (excluded != null) ...[
                      Text(
                        '$enabled de ${ids.length} clases activas',
                        key: const Key('enabled-class-count'),
                        style: const TextStyle(fontWeight: FontWeight.w700),
                      ),
                      if (enabled == 0)
                        const Padding(
                          padding: EdgeInsets.only(top: 8),
                          child: Text('Ninguna clase activa en este modelo'),
                        ),
                      Wrap(
                        spacing: 12,
                        children: [
                          TextButton(
                            key: const Key('enable-all-classes'),
                            onPressed: () => _save(
                              mode,
                              Set.of(_excluded[mode]!)..removeAll(ids),
                            ),
                            child: const Text('Activar todas'),
                          ),
                          TextButton(
                            key: const Key('disable-all-classes'),
                            onPressed: () => _save(
                              mode,
                              Set.of(_excluded[mode]!)..addAll(ids),
                            ),
                            child: const Text('Desactivar todas'),
                          ),
                        ],
                      ),
                      if (mode == 'complete')
                        Padding(
                          padding: const EdgeInsets.only(bottom: 8),
                          child: TextField(
                            key: ValueKey('class-search-$mode'),
                            decoration: const InputDecoration(
                              labelText: 'Buscar clase',
                              prefixIcon: Icon(Icons.search),
                            ),
                            onChanged: (value) => setState(
                              () => _search = value.trim().toLowerCase(),
                            ),
                          ),
                        ),
                      for (final id in ids)
                        if (_search.isEmpty ||
                            _label(id).toLowerCase().contains(_search))
                          CheckboxListTile(
                            key: ValueKey('class-toggle-$mode-$id'),
                            contentPadding: EdgeInsets.zero,
                            controlAffinity: ListTileControlAffinity.leading,
                            title: Text(_label(id)),
                            value: !excluded.contains(id),
                            onChanged: (value) {
                              final next = Set<int>.of(_excluded[mode]!);
                              if (value == true) {
                                next.remove(id);
                              } else {
                                next.add(id);
                              }
                              _save(mode, next);
                            },
                          ),
                      const SizedBox(height: 12),
                      const Text(
                        'Guardado automático',
                        style: TextStyle(color: MagicVisionColors.muted),
                      ),
                      Semantics(
                        liveRegion: true,
                        child: Text(
                          saving
                              ? 'Guardando…'
                              : _saveErrors[mode] ?? 'Cambios guardados',
                        ),
                      ),
                      if (_saveErrors.containsKey(mode) && !saving)
                        TextButton(
                          key: const Key('retry-save-classes'),
                          onPressed: () => _save(mode, _excluded[mode]!),
                          child: const Text('Reintentar guardado'),
                        ),
                    ],
                  ],
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 4, 20, 12),
              child: SizedBox(
                width: double.infinity,
                child: FilledButton(
                  onPressed: () => Navigator.pop(context),
                  child: const Text('Hecho'),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
