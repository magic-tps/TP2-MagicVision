import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/ui/magicvision_theme.dart';
import 'package:mi_app/ui/vision_workspace.dart';

Widget classWorkspace({
  bool hasActiveClasses = true,
  ValueChanged<String>? onConfigure,
  Future<void> Function(String)? onSelect,
  VoidCallback? onClasses,
  VoidCallback? onRead,
}) => MaterialApp(
  theme: MagicVisionTheme.dark,
  home: VisionWorkspace(
    preview: const ColoredBox(
      key: Key('class-access-camera'),
      color: Colors.black,
    ),
    ready: true,
    continuous: false,
    reading: false,
    busy: false,
    speaking: false,
    listening: false,
    status: 'Cámara lista',
    description: 'Esperando análisis',
    voiceStatus: '',
    lastWords: '',
    objects: const [],
    highRisk: false,
    hasActiveClasses: hasActiveClasses,
    onSelectDetectorMode: onSelect,
    onConfigureClasses: onConfigure,
    onClasses: onClasses,
    onToggle: () {},
    onDescribe: () {},
    onReading: () {},
    onReadText: onRead,
    onStopSpeaking: () {},
    onReconnect: () {},
    onTool: (_) {},
  ),
);

void main() {
  testWidgets(
    'a model class button opens its editor without selecting a graph',
    (tester) async {
      final configured = <String>[];
      final selected = <String>[];
      await tester.pumpWidget(
        classWorkspace(
          onConfigure: configured.add,
          onSelect: (id) async => selected.add(id),
        ),
      );
      await tester.tap(find.byKey(const Key('detector-mode-selector')));
      await tester.pumpAndSettle();
      final classes = find.byKey(
        const ValueKey('configure-model-classes-complete'),
      );
      await tester.ensureVisible(classes);
      await tester.tap(classes);
      await tester.pumpAndSettle();
      expect(configured, ['complete']);
      expect(selected, isEmpty);
      expect(find.text('Elegir modelo'), findsNothing);
    },
  );

  testWidgets('the camera menu has a direct class-selection entry', (
    tester,
  ) async {
    var opens = 0;
    await tester.pumpWidget(classWorkspace(onClasses: () => opens++));
    await tester.tap(find.byTooltip('Más opciones'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Clases por modelo'));
    await tester.pumpAndSettle();
    expect(opens, 1);
    expect(find.byKey(const Key('class-access-camera')), findsOneWidget);
  });

  testWidgets('no selected classes offers the editor and keeps OCR available', (
    tester,
  ) async {
    var opens = 0, reads = 0;
    await tester.pumpWidget(
      classWorkspace(
        hasActiveClasses: false,
        onClasses: () => opens++,
        onRead: () => reads++,
      ),
    );
    expect(find.text('Sin clases activas en Modelo 1'), findsOneWidget);
    expect(find.text('Describir'), findsNothing);
    await tester.tap(find.text('Elegir clases'));
    await tester.pumpAndSettle();
    expect(opens, 1);
    await tester.tap(find.text('Leer texto'));
    await tester.pumpAndSettle();
    expect(reads, 1);
    expect(find.byKey(const Key('class-access-camera')), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}
