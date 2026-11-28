import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/ui/magicvision_theme.dart';
import 'package:mi_app/ui/vision_workspace.dart';

Widget cameraPage({
  double scale = 1,
  EdgeInsets padding = EdgeInsets.zero,
  String description = 'Puerta al frente.',
  bool active = true,
}) => MaterialApp(
  theme: MagicVisionTheme.dark,
  home: Builder(
    builder: (context) => MediaQuery(
      data: MediaQuery.of(
        context,
      ).copyWith(textScaler: TextScaler.linear(scale), padding: padding),
      child: VisionWorkspace(
        preview: const ColoredBox(color: Color(0xff314044)),
        ready: true,
        continuous: active,
        reading: false,
        busy: false,
        speaking: false,
        listening: true,
        status: 'Cámara lista',
        description: description,
        voiceStatus: 'Escuchando',
        lastWords: '',
        objects: const [],
        highRisk: false,
        hasCurrentAnalysis: true,
        onToggle: () {},
        onDescribe: () {},
        onReading: () {},
        onStopSpeaking: () {},
        onReconnect: () {},
        onTool: (_) {},
        onSelectDetectorMode: (_) async {},
      ),
    ),
  ),
);

void viewport(WidgetTester tester, Size size) {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
}

void assertSeparated(WidgetTester tester, {required String reason}) {
  final camera = tester.getRect(find.byKey(const Key('vision-camera-preview')));
  final header = tester.getRect(
    find.byKey(const Key('camera-workspace-header')),
  );
  final dock = tester.getRect(find.byKey(const Key('camera-workspace-dock')));
  expect(camera.width, greaterThan(0), reason: reason);
  expect(camera.height, greaterThan(0), reason: reason);
  expect(
    camera.overlaps(header),
    isFalse,
    reason: '$reason: the toolbar must not cover any of the preview',
  );
  expect(
    camera.overlaps(dock),
    isFalse,
    reason: '$reason: descriptions and actions must sit outside the preview',
  );
}

void main() {
  for (final size in [
    const Size(412, 915),
    const Size(320, 640),
    const Size(915, 412),
    const Size(740, 320),
    const Size(1024, 768),
  ]) {
    for (final scale in [1.0, 2.0]) {
      testWidgets('camera stays uncovered at $size and text $scale', (
        tester,
      ) async {
        viewport(tester, size);
        await tester.pumpWidget(
          cameraPage(
            scale: scale,
            padding: const EdgeInsets.fromLTRB(8, 24, 8, 20),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        assertSeparated(tester, reason: '$size / text $scale');
      });
    }
  }

  testWidgets('portrait default gives the live preview most of the display', (
    tester,
  ) async {
    viewport(tester, const Size(412, 915));
    await tester.pumpWidget(cameraPage());
    final camera = tester.getRect(
      find.byKey(const Key('vision-camera-preview')),
    );
    expect(camera.height, greaterThanOrEqualTo(915 * .60));
    expect(camera.width, greaterThanOrEqualTo(412 * .90));
    expect(
      find.text('Tu entorno'),
      findsNothing,
      reason:
          'The large environment card belongs in details, not over the camera.',
    );
  });

  testWidgets('landscape reserves most width for the live preview', (
    tester,
  ) async {
    viewport(tester, const Size(915, 412));
    await tester.pumpWidget(cameraPage());
    final camera = tester.getRect(
      find.byKey(const Key('vision-camera-preview')),
    );
    expect(camera.width, greaterThanOrEqualTo(915 * .60));
    assertSeparated(tester, reason: 'landscape default');
  });

  testWidgets('large text keeps the primary action word readable', (
    tester,
  ) async {
    viewport(tester, const Size(320, 640));
    await tester.runAsync(() async {
      const fontRoot =
          'C:/Users/User/Desktop/Tomas/Tesis/.android_tools/flutter/bin/cache/artifacts/material_fonts';
      final fonts = FontLoader('Roboto');
      for (final name in ['roboto-regular.ttf', 'roboto-bold.ttf']) {
        fonts.addFont(
          Future.value(
            ByteData.sublistView(File('$fontRoot/$name').readAsBytesSync()),
          ),
        );
      }
      await fonts.load();
    });
    await tester.pumpWidget(cameraPage(scale: 2));
    final label = tester.renderObject<RenderParagraph>(find.text('Describir'));
    expect(
      label.getBoxesForSelection(
        const TextSelection(baseOffset: 0, extentOffset: 9),
      ),
      hasLength(1),
      reason: 'Describir must not split a word across lines at large text.',
    );
  });

  testWidgets(
    'a longer live description does not resize or cover the preview',
    (tester) async {
      viewport(tester, const Size(412, 915));
      await tester.pumpWidget(cameraPage());
      final before = tester.getRect(
        find.byKey(const Key('vision-camera-preview')),
      );
      await tester.pumpWidget(
        cameraPage(
          description: List.filled(
            20,
            'Persona a la izquierda. Escalera al frente.',
          ).join(' '),
        ),
      );
      await tester.pumpAndSettle();
      final after = tester.getRect(
        find.byKey(const Key('vision-camera-preview')),
      );
      expect(after, before);
      expect(
        tester
            .widget<Text>(find.byKey(const Key('camera-summary-description')))
            .maxLines,
        1,
      );
      assertSeparated(tester, reason: 'long description');
    },
  );
}
