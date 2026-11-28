import 'dart:async';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/ui/assistance_settings_sheet.dart';
import 'package:mi_app/ui/vision_workspace.dart';
import 'package:shared_preferences/shared_preferences.dart';

VisionWorkspace workspace({
  String mode = 'essential',
  bool switching = false,
  bool reading = false,
  Future<void> Function(String)? onSelect,
  VoidCallback? onBoxes,
  VoidCallback? onCapture,
}) => VisionWorkspace(
  preview: const ColoredBox(color: Color(0xff40504d)),
  ready: true,
  continuous: true,
  reading: reading,
  busy: false,
  speaking: false,
  listening: true,
  status: 'Cámara lista',
  description: reading
      ? 'Biblioteca. Horario de atención: de lunes a viernes.'
      : 'Persona a la izquierda. Puerta al frente.',
  voiceStatus: 'Micrófono activo',
  lastWords: '',
  objects: const ['Persona', 'Puerta'],
  highRisk: false,
  hasCurrentAnalysis: true,
  selectedModeId: mode,
  modelSwitching: switching,
  onSelectDetectorMode: onSelect,
  onToggle: () {},
  onDescribe: () {},
  onReading: () {},
  onStopSpeaking: () {},
  onReconnect: () {},
  onToggleBoxes: onBoxes,
  onInspectCapture: onCapture,
  onTool: (_) {},
);

Widget shell(Widget child, {double scale = 1}) => MaterialApp(
  debugShowCheckedModeBanner: false,
  theme: ThemeData.dark(useMaterial3: true).copyWith(
    textTheme: ThemeData.dark().textTheme.apply(fontFamily: 'PreviewSans'),
  ),
  builder: (context, navigator) => MediaQuery(
    data: MediaQuery.of(context).copyWith(textScaler: TextScaler.linear(scale)),
    child: navigator!,
  ),
  home: child,
);

void main() {
  setUp(() => SharedPreferences.setMockInitialValues({}));

  testWidgets('mode selector calls once and waits for the detector change', (
    tester,
  ) async {
    final pending = Completer<void>();
    final selected = <String>[];
    await tester.pumpWidget(
      shell(
        workspace(
          onSelect: (mode) {
            selected.add(mode);
            return pending.future;
          },
        ),
      ),
    );
    expect(find.text('Modelo 1'), findsOneWidget);
    expect(find.text('4 clases'), findsNothing);
    expect(find.text('22 clases'), findsNothing);
    expect(find.text('Personas'), findsNothing);
    expect(find.text('Tachos'), findsNothing);
    await tester.tap(find.byKey(const Key('detector-mode-selector')));
    await tester.pumpAndSettle();
    expect(
      find.byKey(const ValueKey('detector-mode-complete')),
      findsOneWidget,
    );
    await tester.tap(find.byKey(const ValueKey('detector-mode-complete')));
    await tester.pump();
    expect(selected, ['complete']);
    expect(find.byType(CircularProgressIndicator), findsWidgets);
    await tester.tap(find.byKey(const ValueKey('detector-mode-essential')));
    await tester.pump();
    expect(selected, ['complete']);
    pending.complete();
    await tester.pumpAndSettle();
    expect(find.byKey(const ValueKey('detector-mode-complete')), findsNothing);
  });

  testWidgets('failed switch stays open and lets the user retry', (
    tester,
  ) async {
    var attempts = 0;
    await tester.pumpWidget(
      shell(
        workspace(
          onSelect: (_) async {
            if (++attempts == 1) throw StateError('test failure');
          },
        ),
      ),
    );
    await tester.tap(find.byKey(const Key('detector-mode-selector')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('detector-mode-complete')));
    await tester.pumpAndSettle();
    expect(find.textContaining('No se pudo'), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('detector-mode-complete')));
    await tester.pumpAndSettle();
    expect(attempts, 2);
    expect(find.byKey(const ValueKey('detector-mode-complete')), findsNothing);
  });

  testWidgets('active complete mode is visible and can return to essential', (
    tester,
  ) async {
    String? selected;
    await tester.pumpWidget(
      shell(
        workspace(
          mode: 'complete',
          onSelect: (mode) async {
            selected = mode;
          },
        ),
      ),
    );
    expect(find.text('Modelo 2'), findsOneWidget);
    expect(find.textContaining('22 clases'), findsNothing);
    expect(find.text('Tachos'), findsNothing);
    await tester.tap(find.byKey(const Key('detector-mode-selector')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('detector-mode-essential')));
    await tester.pumpAndSettle();
    expect(selected, 'essential');
  });

  testWidgets('switching disables capture and further mode requests', (
    tester,
  ) async {
    await tester.pumpWidget(
      shell(workspace(switching: true, onSelect: (_) async {})),
    );
    final selector = tester.widget<OutlinedButton>(
      find.byKey(const Key('detector-mode-selector')),
    );
    expect(selector.onPressed, isNull);
    expect(
      tester
          .widget<FilledButton>(find.widgetWithText(FilledButton, 'Describir'))
          .onPressed,
      isNull,
    );
    expect(find.textContaining('Preparando'), findsWidgets);
  });

  testWidgets('display options preserve overlay and capture actions', (
    tester,
  ) async {
    var boxes = 0, captures = 0;
    await tester.pumpWidget(
      shell(workspace(onBoxes: () => boxes++, onCapture: () => captures++)),
    );
    await tester.tap(find.byTooltip('Más opciones'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Vista y último análisis'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Contornos de segmentación'));
    await tester.pumpAndSettle();
    expect(boxes, 1);
    expect(
      tester.widget<SwitchListTile>(find.byType(SwitchListTile)).value,
      isFalse,
    );
    await tester.tap(find.text('Ver captura con segmentación'));
    await tester.pumpAndSettle();
    expect(captures, 1);
  });

  testWidgets(
    'essential settings offer only four classes and preserve other choices',
    (tester) async {
      final prefs = AssistancePreferences();
      await prefs.update(excludedClasses: {1, 5});
      await tester.pumpWidget(
        shell(
          Scaffold(
            body: AssistanceSettingsSheet(
              preferences: prefs,
              availableClassIds: const {0, 5, 10, 13},
              expandClasses: true,
              onChanged: () async {},
            ),
          ),
        ),
      );
      expect(find.text('Clases de detección (3/4)'), findsOneWidget);
      expect(find.byKey(const ValueKey('detection-class-0')), findsOneWidget);
      expect(find.byKey(const ValueKey('detection-class-5')), findsOneWidget);
      expect(find.byKey(const ValueKey('detection-class-10')), findsOneWidget);
      expect(find.byKey(const ValueKey('detection-class-13')), findsOneWidget);
      expect(find.byKey(const ValueKey('detection-class-14')), findsNothing);
      expect(find.byKey(const ValueKey('detection-class-1')), findsNothing);
      expect(find.text('Perfil de detección'), findsNothing);
      await tester.ensureVisible(find.text('Activar todas'));
      await tester.tap(find.text('Activar todas'));
      await tester.pumpAndSettle();
      expect(prefs.excludedClassIds, {1});
      await tester.tap(find.text('Desactivar todas'));
      await tester.pumpAndSettle();
      expect(prefs.excludedClassIds, {0, 1, 5, 10, 13});
      await tester.pumpWidget(const SizedBox());
      prefs.dispose();
    },
  );

  for (final size in [const Size(320, 740), const Size(740, 320)]) {
    for (final mode in ['essential', 'complete']) {
      testWidgets('mode sheet fits $mode at $size and 2x text', (tester) async {
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);
        await tester.pumpWidget(
          shell(workspace(mode: mode, onSelect: (_) async {}), scale: 2),
        );
        await tester.tap(find.byKey(const Key('detector-mode-selector')));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await tester.ensureVisible(
          find.byKey(const ValueKey('detector-mode-complete')),
        );
        expect(tester.takeException(), isNull);
      });
    }
  }

  testWidgets('renders deterministic mode and reading review images', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(412, 915);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    await tester.runAsync(() async {
      for (final entry in {
        'PreviewSans': 'C:/Windows/Fonts/segoeui.ttf',
        'MaterialIcons':
            'build/app/intermediates/flutter/debug/flutter_assets/fonts/MaterialIcons-Regular.otf',
      }.entries) {
        final file = File(entry.value);
        if (!file.existsSync()) continue;
        await (FontLoader(entry.key)..addFont(
              Future.value(ByteData.sublistView(file.readAsBytesSync())),
            ))
            .load();
      }
    });
    final boundaryKey = GlobalKey();
    Future<void> screenshot(String name) async {
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      final boundary =
          boundaryKey.currentContext!.findRenderObject()!
              as RenderRepaintBoundary;
      await tester.runAsync(() async {
        final image = await boundary.toImage(pixelRatio: 1);
        final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
        final file = File('build/ui_review/$name.png');
        await file.parent.create(recursive: true);
        await file.writeAsBytes(bytes!.buffer.asUint8List());
        image.dispose();
      });
    }

    for (final mode in ['essential', 'complete']) {
      await tester.pumpWidget(
        RepaintBoundary(
          key: boundaryKey,
          child: shell(workspace(mode: mode, onSelect: (_) async {})),
        ),
      );
      await screenshot(mode);
    }
    await tester.tap(find.byKey(const Key('detector-mode-selector')));
    await screenshot('selector');
    await tester.tap(find.byTooltip('Cerrar'));
    await tester.pumpAndSettle();
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundaryKey,
        child: shell(workspace(reading: true, onSelect: (_) async {})),
      ),
    );
    await screenshot('reading');
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundaryKey,
        child: shell(workspace(onSelect: (_) async {}), scale: 1.6),
      ),
    );
    await screenshot('large_text');
  });
}
