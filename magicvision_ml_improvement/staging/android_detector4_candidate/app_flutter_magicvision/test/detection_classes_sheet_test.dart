import 'dart:async';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/ui/detection_classes_sheet.dart';
import 'package:mi_app/ui/detector_mode_sheet.dart';
import 'package:mi_app/ui/magicvision_theme.dart';
import 'package:shared_preferences/shared_preferences.dart';

class ControlledPreferences extends AssistancePreferences {
  final selections = <String, Set<int>>{'essential': {}, 'complete': {}};
  final writes = <({String mode, Set<int> excluded})>[];
  int selectedGraphCalls = 0;
  bool failNextWrite = false;
  Completer<void>? writeGate;

  @override
  Future<Set<int>> excludedClassesForMode(String modeId) async =>
      Set.of(selections[modeId]!);

  @override
  Future<void> setExcludedClassesForMode(
    String modeId,
    Set<int> excluded,
  ) async {
    writes.add((mode: modeId, excluded: Set.of(excluded)));
    await writeGate?.future;
    if (failNextWrite) {
      failNextWrite = false;
      throw StateError('Storage unavailable');
    }
    selections[modeId] = Set.of(excluded);
  }

  @override
  Future<void> selectDetectionMode(String modeId) async {
    selectedGraphCalls++;
  }
}

Widget shell(Widget child, {double scale = 1}) => MaterialApp(
  debugShowCheckedModeBanner: false,
  theme: MagicVisionTheme.dark,
  builder: (context, navigator) => MediaQuery(
    data: MediaQuery.of(context).copyWith(textScaler: TextScaler.linear(scale)),
    child: navigator!,
  ),
  home: Scaffold(body: child),
);

DetectionClassesSheet sheet(
  AssistancePreferences prefs, {
  String initial = 'essential',
  String active = 'essential',
  Future<void> Function()? onChanged,
}) => DetectionClassesSheet(
  preferences: prefs,
  initialModeId: initial,
  activeModeId: active,
  onChanged: onChanged ?? () async {},
);

Future<void> tapVisible(WidgetTester tester, Finder finder) async {
  await tester.ensureVisible(finder);
  await tester.tap(finder);
  await tester.pumpAndSettle();
}

void main() {
  setUp(() => SharedPreferences.setMockInitialValues({}));

  testWidgets('model 1 exposes exactly four classes and model 2 exactly 22', (
    tester,
  ) async {
    final prefs = ControlledPreferences();
    await tester.pumpWidget(shell(sheet(prefs)));
    await tester.pumpAndSettle();
    expect(find.byType(CheckboxListTile), findsNWidgets(4));
    for (final id in [0, 10, 5, 13]) {
      expect(
        find.byKey(ValueKey('class-toggle-essential-$id')),
        findsOneWidget,
      );
    }
    for (final label in [
      'Personas',
      'Tachos de basura',
      'Escaleras',
      'Puertas',
    ]) {
      expect(find.text(label), findsOneWidget);
    }
    expect(find.text('4 de 4 clases activas'), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('class-edit-mode-complete')));
    await tester.pumpAndSettle();
    expect(find.byType(CheckboxListTile), findsNWidgets(22));
    for (var id = 0; id < 22; id++) {
      expect(find.byKey(ValueKey('class-toggle-complete-$id')), findsOneWidget);
    }
    expect(find.text('22 de 22 clases activas'), findsOneWidget);
    expect(prefs.selectedGraphCalls, 0);
  });

  testWidgets(
    'saved selections survive reopening and stay separate per model',
    (tester) async {
      final prefs = AssistancePreferences();
      await prefs.load();
      await prefs.selectDetectionMode('essential');
      var applied = 0;
      await tester.pumpWidget(
        shell(
          sheet(
            prefs,
            onChanged: () async {
              applied++;
            },
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tapVisible(
        tester,
        find.byKey(const ValueKey('class-toggle-essential-0')),
      );
      expect(applied, 1);
      await tester.ensureVisible(
        find.byKey(const ValueKey('class-edit-mode-complete')),
      );
      await tester.tap(find.byKey(const ValueKey('class-edit-mode-complete')));
      await tester.pumpAndSettle();
      await tapVisible(
        tester,
        find.byKey(const ValueKey('class-toggle-complete-1')),
      );
      expect(applied, 1); // Editing an inactive model does not alter inference.
      await tester.pumpWidget(const SizedBox.shrink());
      final reopened = AssistancePreferences();
      await reopened.load();
      await tester.pumpWidget(shell(sheet(reopened)));
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<CheckboxListTile>(
              find.byKey(const ValueKey('class-toggle-essential-0')),
            )
            .value,
        isFalse,
      );
      await tester.tap(find.byKey(const ValueKey('class-edit-mode-complete')));
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<CheckboxListTile>(
              find.byKey(const ValueKey('class-toggle-complete-0')),
            )
            .value,
        isTrue,
      );
      expect(
        tester
            .widget<CheckboxListTile>(
              find.byKey(const ValueKey('class-toggle-complete-1')),
            )
            .value,
        isFalse,
      );
    },
  );

  testWidgets(
    'voice edits update the active tab and survive the next checkbox change',
    (tester) async {
      final prefs = AssistancePreferences();
      await prefs.load();
      await prefs.selectDetectionMode('essential');
      await prefs.setExcludedClassesForMode('complete', {1});
      await tester.pumpWidget(shell(sheet(prefs)));
      await tester.pumpAndSettle();
      // Voice commands update this same shared preferences object externally.
      await prefs.update(excludedClasses: {0});
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<CheckboxListTile>(
              find.byKey(const ValueKey('class-toggle-essential-0')),
            )
            .value,
        isFalse,
      );
      expect(find.text('3 de 4 clases activas'), findsOneWidget);
      await tapVisible(
        tester,
        find.byKey(const ValueKey('class-toggle-essential-10')),
      );
      expect(await prefs.excludedClassesForMode('essential'), {0, 10});
      await tester.ensureVisible(
        find.byKey(const ValueKey('class-edit-mode-complete')),
      );
      await tester.tap(find.byKey(const ValueKey('class-edit-mode-complete')));
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<CheckboxListTile>(
              find.byKey(const ValueKey('class-toggle-complete-0')),
            )
            .value,
        isTrue,
      );
      expect(
        tester
            .widget<CheckboxListTile>(
              find.byKey(const ValueKey('class-toggle-complete-1')),
            )
            .value,
        isFalse,
      );
      await tester.pumpWidget(const SizedBox.shrink());
      await prefs.update(excludedClasses: {13});
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'bulk selection affects only the editing model and permits none',
    (tester) async {
      final prefs = ControlledPreferences();
      await tester.pumpWidget(shell(sheet(prefs)));
      await tester.pumpAndSettle();
      await tapVisible(tester, find.byKey(const Key('disable-all-classes')));
      expect(find.text('0 de 4 clases activas'), findsOneWidget);
      expect(find.text('Ninguna clase activa en este modelo'), findsOneWidget);
      expect(prefs.selections['essential'], {0, 10, 5, 13});
      expect(prefs.selections['complete'], isEmpty);
      await tapVisible(tester, find.byKey(const Key('enable-all-classes')));
      expect(find.text('4 de 4 clases activas'), findsOneWidget);
      expect(prefs.selections['essential'], isEmpty);
    },
  );

  testWidgets(
    'rapid taps capture the model and latest value before tab changes',
    (tester) async {
      final gate = Completer<void>();
      final prefs = ControlledPreferences()..writeGate = gate;
      var applied = 0;
      await tester.pumpWidget(
        shell(
          sheet(
            prefs,
            onChanged: () async {
              applied++;
            },
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('class-toggle-essential-0')));
      await tester.pump();
      await tester.tap(find.byKey(const ValueKey('class-toggle-essential-0')));
      await tester.pump();
      await tester.tap(find.byKey(const ValueKey('class-edit-mode-complete')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('class-toggle-complete-0')));
      await tester.pump();
      expect(prefs.writes.length, 1); // Remaining saves are queued.
      expect(prefs.writes.first.mode, 'essential');
      expect(prefs.writes.first.excluded, {0});
      gate.complete();
      await tester.pumpAndSettle();
      expect(prefs.writes.map((write) => write.mode), [
        'essential',
        'essential',
        'complete',
      ]);
      expect(prefs.selections['essential'], isEmpty);
      expect(prefs.selections['complete'], {0});
      expect(applied, 2);
      expect(prefs.selectedGraphCalls, 0);
    },
  );

  testWidgets('failed saves keep optimistic choice and offer a working retry', (
    tester,
  ) async {
    final prefs = ControlledPreferences()..failNextWrite = true;
    var applied = 0;
    await tester.pumpWidget(
      shell(
        sheet(
          prefs,
          onChanged: () async {
            applied++;
          },
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tapVisible(
      tester,
      find.byKey(const ValueKey('class-toggle-essential-0')),
    );
    expect(
      tester
          .widget<CheckboxListTile>(
            find.byKey(const ValueKey('class-toggle-essential-0')),
          )
          .value,
      isFalse,
    );
    expect(
      find.text('No se pudo guardar la selección. Reintenta.'),
      findsOneWidget,
    );
    expect(applied, 0);
    await tapVisible(tester, find.byKey(const Key('retry-save-classes')));
    expect(prefs.selections['essential'], {0});
    expect(find.text('Cambios guardados'), findsOneWidget);
    expect(applied, 1);
  });

  testWidgets(
    'model selector configures classes without selecting a graph or popping',
    (tester) async {
      final configured = <String>[];
      var graphSelections = 0;
      await tester.pumpWidget(
        shell(
          DetectorModeSheet(
            selectedModeId: 'essential',
            onSelect: (_) async {
              graphSelections++;
            },
            onConfigureClasses: configured.add,
          ),
        ),
      );
      await tapVisible(
        tester,
        find.byKey(const ValueKey('configure-model-classes-essential')),
      );
      await tapVisible(
        tester,
        find.byKey(const ValueKey('configure-model-classes-complete')),
      );
      expect(configured, ['essential', 'complete']);
      expect(graphSelections, 0);
      expect(find.byType(DetectorModeSheet), findsOneWidget);
    },
  );

  testWidgets('classes remain usable on a narrow screen with 2x text', (
    tester,
  ) async {
    await tester.binding.setSurfaceSize(const Size(320, 640));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    await tester.pumpWidget(shell(sheet(ControlledPreferences()), scale: 2));
    await tester.pumpAndSettle();
    await tapVisible(
      tester,
      find.byKey(const ValueKey('class-edit-mode-complete')),
    );
    await tapVisible(
      tester,
      find.byKey(const ValueKey('class-toggle-complete-21')),
    );
    expect(tester.takeException(), isNull);
    expect(find.text('Hecho'), findsOneWidget);
  });

  testWidgets('renders class selection review with actual widgets and fonts', (
    tester,
  ) async {
    await tester.runAsync(() async {
      final flutterRoot =
          Platform.environment['FLUTTER_ROOT'] ??
          '../../../../.android_tools/flutter';
      final fontRoot = '$flutterRoot/bin/cache/artifacts/material_fonts';
      final fonts = {
        'Roboto': ['roboto-regular.ttf', 'roboto-bold.ttf'],
        'MaterialIcons': ['MaterialIcons-Regular.otf'],
      };
      for (final family in fonts.entries) {
        final loader = FontLoader(family.key);
        var found = false;
        for (final name in family.value) {
          final file = File('$fontRoot/$name');
          if (!file.existsSync()) continue;
          loader.addFont(
            Future.value(ByteData.sublistView(file.readAsBytesSync())),
          );
          found = true;
        }
        if (found) await loader.load();
      }
    });
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetDevicePixelRatio);
    addTearDown(tester.view.resetPhysicalSize);
    final boundaryKey = GlobalKey();
    Future<void> save(String name) async {
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      final boundary =
          boundaryKey.currentContext!.findRenderObject()!
              as RenderRepaintBoundary;
      await tester.runAsync(() async {
        final image = await boundary.toImage(pixelRatio: 1);
        final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
        final file = File('build/class_selection_review/$name.png');
        await file.parent.create(recursive: true);
        await file.writeAsBytes(bytes!.buffer.asUint8List());
        image.dispose();
      });
    }

    for (final scenario in [
      (
        name: 'model1',
        mode: 'essential',
        size: const Size(412, 915),
        scale: 1.0,
      ),
      (
        name: 'model2',
        mode: 'complete',
        size: const Size(412, 915),
        scale: 1.0,
      ),
      (
        name: 'narrow_text2',
        mode: 'complete',
        size: const Size(320, 640),
        scale: 2.0,
      ),
    ]) {
      await tester.pumpWidget(const SizedBox.shrink());
      tester.view.physicalSize = scenario.size;
      await tester.pumpWidget(
        RepaintBoundary(
          key: boundaryKey,
          child: shell(
            Align(
              alignment: Alignment.bottomCenter,
              child: Material(
                color: MagicVisionColors.surface,
                borderRadius: const BorderRadius.vertical(
                  top: Radius.circular(28),
                ),
                child: sheet(ControlledPreferences(), initial: scenario.mode),
              ),
            ),
            scale: scenario.scale,
          ),
        ),
      );
      await save(scenario.name);
      if (scenario.scale == 2) {
        await tester.ensureVisible(
          find.byKey(const ValueKey('class-toggle-complete-21')),
        );
        await save('narrow_text2_bottom');
      }
    }
  });
}
