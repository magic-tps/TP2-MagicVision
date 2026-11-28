import 'package:flutter/material.dart';
import 'magicvision_theme.dart';
import '../core/services/assistance_preferences.dart';
import '../core/config/campus_contract.dart';
import '../core/services/walking_assist.dart' show campusSpanish;
import '../core/services/detection_policy.dart';

class AssistanceSettingsSheet extends StatelessWidget {
  const AssistanceSettingsSheet({
    super.key,
    required this.preferences,
    required this.onChanged,
    this.expandClasses = false,
    this.availableClassIds,
  });
  final AssistancePreferences preferences;
  final Future<void> Function() onChanged;
  final bool expandClasses;

  /// Canonical class IDs produced by the currently selected detector.
  /// Omit to retain all 22 classes for existing callers.
  final Set<int>? availableClassIds;
  List<int> get _availableIds => [
    for (var id = 0; id < campusClassNames.length; id++)
      if (availableClassIds == null || availableClassIds!.contains(id)) id,
  ];
  int get _enabledCount => _availableIds
      .where((id) => !preferences.excludedClassIds.contains(id))
      .length;
  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: preferences,
    builder: (context, _) => SafeArea(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(20),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const MagicVisionSheetHeader(
              title: 'Ajustes de asistencia',
              subtitle:
                  'Personaliza los objetos, la voz y la respuesta de MagicVision.',
              icon: Icons.tune_rounded,
            ),
            MagicVisionSection(
              title: 'Reconocimiento',
              children: [
                if (_availableIds.length < campusClassNames.length)
                  const Padding(
                    padding: EdgeInsets.symmetric(vertical: 12),
                    child: Text(
                      'Modelo 1 · Asistencia esencial. Para ampliar los objetos reconocidos, elige Modelo 2 en la cámara.',
                    ),
                  ),
                if (_availableIds.length == campusClassNames.length)
                  DropdownButtonFormField<DetectionProfile>(
                    isExpanded: true,
                    key: ValueKey(preferences.detectionProfile),
                    initialValue: preferences.detectionProfile,
                    decoration: const InputDecoration(
                      labelText: 'Perfil de detección',
                    ),
                    items: [
                      for (final profile in DetectionProfile.values)
                        DropdownMenuItem(
                          value: profile,
                          child: Text(profile.label),
                        ),
                    ],
                    onChanged: (profile) async {
                      if (profile == null ||
                          profile == DetectionProfile.custom) {
                        return;
                      }
                      await preferences.update(profile: profile);
                      await onChanged();
                    },
                  ),
                if (_availableIds.length == campusClassNames.length &&
                    preferences.detectionProfile == DetectionProfile.priorities)
                  const Padding(
                    padding: EdgeInsets.only(top: 8),
                    child: Text(
                      'Personas, tachos, escaleras y puertas comunes o de vidrio.',
                    ),
                  ),
                SwitchListTile(
                  title: const Text('Reducir falsas detecciones'),
                  subtitle: const Text(
                    'Usa confianza por clase. Puede omitir más objetos; los ajustes siguen en evaluación.',
                  ),
                  value: preferences.reduceFalseAlarms,
                  onChanged: (value) async {
                    await preferences.update(fewerFalseAlarms: value);
                    await onChanged();
                  },
                ),
                ExpansionTile(
                  initiallyExpanded: expandClasses,
                  title: Text(
                    'Clases de detección ($_enabledCount/${_availableIds.length})',
                  ),
                  subtitle: const Text(
                    'Elige qué objetos aparecen y generan avisos.',
                  ),
                  children: [
                    const Padding(
                      padding: EdgeInsets.all(12),
                      child: Text(
                        'Las clases desactivadas se omiten en resultados, cuadros y alertas. Las personas activas se agrupan para evitar avisos por cada individuo.',
                      ),
                    ),
                    Wrap(
                      spacing: 12,
                      children: [
                        TextButton(
                          onPressed: () async {
                            final excluded =
                                preferences.excludedClassIds.toSet()
                                  ..removeAll(_availableIds);
                            await preferences.update(excludedClasses: excluded);
                            await onChanged();
                          },
                          child: const Text('Activar todas'),
                        ),
                        TextButton(
                          onPressed: () async {
                            await preferences.update(
                              excludedClasses:
                                  preferences.excludedClassIds.toSet()
                                    ..addAll(_availableIds),
                            );
                            await onChanged();
                          },
                          child: const Text('Desactivar todas'),
                        ),
                      ],
                    ),
                    for (final id in _availableIds) ...[
                      CheckboxListTile(
                        key: ValueKey('detection-class-$id'),
                        title: Text(
                          id == 0
                              ? 'Personas'
                              : campusSpanish(campusClassNames[id]),
                        ),
                        value: !preferences.excludedClassIds.contains(id),
                        onChanged: (enabled) async {
                          final excluded = preferences.excludedClassIds.toSet();
                          if (enabled == true) {
                            excluded.remove(id);
                          } else {
                            excluded.add(id);
                          }
                          await preferences.update(excludedClasses: excluded);
                          await onChanged();
                        },
                      ),
                      if (preferences.reduceFalseAlarms &&
                          !preferences.excludedClassIds.contains(id))
                        Padding(
                          padding: const EdgeInsets.only(
                            left: 16,
                            right: 16,
                            bottom: 8,
                          ),
                          child: DropdownButtonFormField<double>(
                            isExpanded: true,
                            key: ValueKey(
                              'confidence-$id-${preferences.confidenceOverrides[campusClassNames[id]]}',
                            ),
                            initialValue:
                                preferences
                                    .confidenceOverrides[campusClassNames[id]] ??
                                0,
                            decoration: const InputDecoration(
                              labelText: 'Confianza mínima',
                            ),
                            items: [
                              const DropdownMenuItem(
                                value: 0,
                                child: Text('Automática por clase'),
                              ),
                              for (final value in [
                                .30,
                                .45,
                                .55,
                                .65,
                                .75,
                                .85,
                              ])
                                DropdownMenuItem(
                                  value: value,
                                  child: Text('${(value * 100).round()} %'),
                                ),
                            ],
                            onChanged: (value) async {
                              if (value == null) return;
                              final overrides = Map<String, double>.of(
                                preferences.confidenceOverrides,
                              );
                              if (value == 0) {
                                overrides.remove(campusClassNames[id]);
                              } else {
                                overrides[campusClassNames[id]] = value;
                              }
                              await preferences.update(
                                confidenceOverrides: overrides,
                              );
                              await onChanged();
                            },
                          ),
                        ),
                    ],
                  ],
                ),
              ],
            ),
            MagicVisionSection(
              title: 'Voz y continuidad',
              children: [
                SwitchListTile(
                  title: const Text('Vibrar ante peligros prioritarios'),
                  value: preferences.haptics,
                  onChanged: (v) async {
                    await preferences.update(vibrate: v);
                    await onChanged();
                  },
                ),
                SwitchListTile(
                  title: const Text('Mantener pantalla encendida'),
                  subtitle: const Text(
                    'Evita el apagado automático mientras usas MagicVision; el botón de bloqueo sigue funcionando.',
                  ),
                  value: preferences.keepScreenOn,
                  onChanged: (v) async {
                    await preferences.update(awake: v);
                    await onChanged();
                  },
                ),
                SwitchListTile(
                  title: const Text('Continuar con pantalla bloqueada'),
                  subtitle: const Text(
                    'Mantiene cámara y avisos con una notificación de asistencia activa. Puedes detenerla desde la notificación.',
                  ),
                  value: preferences.continueScreenOff,
                  onChanged: (v) async {
                    await preferences.update(screenOff: v);
                    await onChanged();
                  },
                ),
                SwitchListTile(
                  title: const Text('Mensajes breves'),
                  subtitle: const Text(
                    'Conserva las advertencias y la incertidumbre.',
                  ),
                  value: preferences.concise,
                  onChanged: (v) async {
                    await preferences.update(brief: v);
                    await onChanged();
                  },
                ),
                const ListTile(title: Text('Velocidad de voz')),
                Slider(
                  value: preferences.speechRate,
                  min: .35,
                  max: .65,
                  divisions: 6,
                  label: '${(preferences.speechRate * 100).round()} %',
                  semanticFormatterCallback: (v) =>
                      '${(v * 100).round()} por ciento',
                  onChanged: (v) {
                    preferences.update(rate: v);
                  },
                  onChangeEnd: (_) => onChanged(),
                ),
                SwitchListTile(
                  title: const Text('Captura directa de fotogramas'),
                  subtitle: const Text(
                    'Experimental. Evita la foto JPEG de entrada; requiere comprobar colores y orientación en tu teléfono. Compatible es la opción predeterminada.',
                  ),
                  value: preferences.directFrames,
                  onChanged: (v) async {
                    await preferences.update(direct: v);
                    await onChanged();
                  },
                ),
              ],
            ),
            const Padding(
              padding: EdgeInsets.symmetric(vertical: 12),
              child: Text(
                'La ausencia de detecciones no confirma un paso libre. Una distancia sin calibrar no se anunciará como metros medidos.',
              ),
            ),
          ],
        ),
      ),
    ),
  );
}
