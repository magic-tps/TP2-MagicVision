import 'package:flutter/material.dart';
import 'package:share_plus/share_plus.dart';
import '../core/services/detection_review_archive.dart';
import '../core/services/vision_analysis_service.dart';
import '../core/services/walking_assist.dart' show campusSpanish;

class DetectionFeedbackDialog extends StatefulWidget {
  const DetectionFeedbackDialog({
    super.key,
    required this.capture,
    this.archive = const DetectionReviewArchive(),
  });
  final AnalyzedCapture capture;
  final DetectionReviewArchive archive;
  @override
  State<DetectionFeedbackDialog> createState() =>
      _DetectionFeedbackDialogState();
}

class _DetectionFeedbackDialogState extends State<DetectionFeedbackDialog> {
  final _session = TextEditingController(
    text:
        'campus_${DateTime.now().toLocal().toIso8601String().substring(0, 10).replaceAll('-', '')}',
  );
  final _note = TextEditingController();
  final Set<int> _suspected = {};
  String _issue = 'false_positive';
  bool _saving = false;
  String? _error;
  DetectionReviewRecord? _record;

  @override
  void dispose() {
    _session.dispose();
    _note.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    if (_saving) return;
    setState(() {
      _saving = true;
      _error = null;
    });
    try {
      final record = await widget.archive.save(
        capture: widget.capture,
        sessionId: _session.text.trim(),
        issue: _issue,
        suspectedIndices: _suspected,
        note: _note.text.trim(),
      );
      if (mounted) setState(() => _record = record);
    } catch (_) {
      if (mounted) {
        setState(
          () => _error =
              'No se pudo guardar. Usa letras, números o guiones en la sesión y comprueba el espacio disponible.',
        );
      }
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  @override
  Widget build(BuildContext context) => AlertDialog(
    icon: const Icon(Icons.rate_review_outlined),
    title: Text(
      _record == null
          ? 'Reportar error de detección'
          : 'Captura guardada para revisión',
    ),
    content: SizedBox(
      width: 460,
      child: SingleChildScrollView(
        child: _record != null
            ? const Text(
                'La foto y sus detecciones se guardaron en este teléfono. Comparte ambos archivos para incorporarlos a la revisión del dataset.',
              )
            : Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Text(
                    'Guarda esta foto y las detecciones para corregir el dataset. La imagen puede incluir a otras personas.',
                  ),
                  DropdownButtonFormField<String>(
                    isExpanded: true,
                    initialValue: _issue,
                    decoration: const InputDecoration(labelText: 'Qué falló'),
                    items: const [
                      DropdownMenuItem(
                        value: 'false_positive',
                        child: Text('Inventó un objeto'),
                      ),
                      DropdownMenuItem(
                        value: 'wrong_class',
                        child: Text('Confundió la clase'),
                      ),
                      DropdownMenuItem(
                        value: 'missed_object',
                        child: Text('No detectó un objeto'),
                      ),
                    ],
                    onChanged: _saving
                        ? null
                        : (v) => setState(() => _issue = v!),
                  ),
                  for (
                    var i = 0;
                    i < widget.capture.response.detections.length;
                    i++
                  )
                    CheckboxListTile(
                      title: Text(
                        '${campusSpanish(widget.capture.response.detections[i].label)} · ${(widget.capture.response.detections[i].confidence * 100).toStringAsFixed(1)} %',
                      ),
                      subtitle: Text('Detección ${i + 1}'),
                      value: _suspected.contains(i),
                      onChanged: _saving
                          ? null
                          : (value) => setState(() {
                              if (value == true) {
                                _suspected.add(i);
                              } else {
                                _suspected.remove(i);
                              }
                            }),
                    ),
                  TextField(
                    controller: _session,
                    enabled: !_saving,
                    decoration: const InputDecoration(
                      labelText: 'Sesión o recorrido',
                      helperMaxLines: 2,
                      helperText:
                          'Cambia el nombre para un recorrido diferente.',
                    ),
                  ),
                  TextField(
                    controller: _note,
                    enabled: !_saving,
                    maxLength: 1000,
                    maxLines: 3,
                    decoration: const InputDecoration(
                      labelText: 'Descripción del error',
                    ),
                  ),
                  if (_error != null)
                    Text(
                      _error!,
                      style: TextStyle(
                        color: Theme.of(context).colorScheme.error,
                      ),
                    ),
                ],
              ),
      ),
    ),
    actions: [
      TextButton(
        onPressed: _saving ? null : () => Navigator.pop(context),
        child: const Text('Cerrar'),
      ),
      if (_record == null)
        FilledButton(
          onPressed: _saving ? null : _save,
          child: Text(_saving ? 'Guardando…' : 'Guardar foto para revisar'),
        )
      else
        FilledButton(
          onPressed: () async {
            final box = context.findRenderObject() as RenderBox?;
            await SharePlus.instance.share(
              ShareParams(
                files: [
                  XFile(_record!.image.path),
                  XFile(_record!.metadata.path),
                ],
                sharePositionOrigin: box == null
                    ? null
                    : box.localToGlobal(Offset.zero) & box.size,
              ),
            );
          },
          child: const Text('Compartir captura'),
        ),
    ],
  );
}
