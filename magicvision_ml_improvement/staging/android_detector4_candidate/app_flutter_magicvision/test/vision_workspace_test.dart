import 'dart:io';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/ui/vision_workspace.dart';

void main() {
  for (final size in [
    const Size(320, 740),
    const Size(740, 320),
    const Size(1024, 768),
  ]) {
    for (final ready in [true, false]) {
      testWidgets(
        'layout ${size.width}x${size.height}, camera=$ready, large text',
        (tester) async {
          tester.view.physicalSize = size;
          tester.view.devicePixelRatio = 1;
          addTearDown(tester.view.resetPhysicalSize);
          addTearDown(tester.view.resetDevicePixelRatio);
          await tester.pumpWidget(
            MaterialApp(
              theme: ThemeData.dark(useMaterial3: true),
              home: MediaQuery(
                data: const MediaQueryData(textScaler: TextScaler.linear(2)),
                child: VisionWorkspace(
                  preview: const ColoredBox(color: Colors.black),
                  ready: ready,
                  continuous: ready,
                  reading: false,
                  busy: true,
                  speaking: true,
                  listening: false,
                  highRisk: true,
                  status: 'No se pudo conectar la cámara',
                  description:
                      'Persona al frente. Barrera de construcción a la derecha.',
                  voiceStatus: 'Micrófono activo',
                  lastWords: '',
                  objects: const ['Barrera de construcción', 'Extintor'],
                  capturedAt: ready ? DateTime(2026, 10, 2, 18, 0) : null,
                  inferenceMs: ready ? 763 : null,
                  riskLevel: ready ? 'alto' : null,
                  recommendation: ready ? 'Verifica el entorno.' : null,
                  onToggle: () {},
                  onDescribe: () {},
                  onReading: () {},
                  onStopSpeaking: () {},
                  onReconnect: () {},
                  onTool: (_) {},
                ),
              ),
            ),
          );
          expect(tester.takeException(), isNull);
          final previewSize = tester.getSize(
            find.byKey(const Key('vision-camera-preview')),
          );
          expect(previewSize.width, greaterThan(0));
          expect(previewSize.height, greaterThan(0));
          expect(previewSize.width, lessThanOrEqualTo(size.width));
          expect(previewSize.height, lessThanOrEqualTo(size.height));
          expect(find.textContaining('YOLO '), findsNothing);
          expect(find.textContaining('Captura '), findsNothing);
        },
      );
    }
  }
  testWidgets('main actions work at small widths and enlarged text', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(320, 740);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    var requested = 0, toggled = 0;
    await tester.pumpWidget(
      MaterialApp(
        theme: ThemeData.dark(useMaterial3: true),
        home: MediaQuery(
          data: const MediaQueryData(textScaler: TextScaler.linear(1.6)),
          child: VisionWorkspace(
            preview: const ColoredBox(color: Colors.black),
            ready: true,
            continuous: true,
            reading: false,
            busy: false,
            speaking: false,
            listening: true,
            status: 'Cámara lista',
            description: 'Persona a la izquierda. Puerta al frente.',
            voiceStatus: 'Micrófono activo',
            lastWords: '',
            objects: const ['Persona', 'Puerta'],
            highRisk: false,
            onToggle: () => toggled++,
            onDescribe: () => requested++,
            onReading: () {},
            onStopSpeaking: () {},
            onReconnect: () {},
            onTool: (_) {},
          ),
        ),
      ),
    );
    expect(tester.takeException(), isNull);
    await tester.ensureVisible(find.text('Describir'));
    await tester.tap(find.text('Describir'));
    await tester.ensureVisible(find.byTooltip('Pausar'));
    await tester.tap(find.byTooltip('Pausar'));
    expect(requested, 1);
    expect(toggled, 1);
  });

  testWidgets('renders preview artifact of the restored camera interface', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(412, 915);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final boundaryKey = GlobalKey();
    ui.Image? previewFrame;
    await tester.runAsync(() async {
      final textFont = File('C:/Windows/Fonts/segoeui.ttf');
      if (textFont.existsSync()) {
        final loader = FontLoader('PreviewSans')
          ..addFont(
            Future.value(ByteData.sublistView(textFont.readAsBytesSync())),
          );
        await loader.load();
      }
      final iconFont = File(
        'build/app/intermediates/flutter/debug/flutter_assets/fonts/MaterialIcons-Regular.otf',
      );
      if (iconFont.existsSync()) {
        final loader = FontLoader('MaterialIcons')
          ..addFont(
            Future.value(ByteData.sublistView(iconFont.readAsBytesSync())),
          );
        await loader.load();
      }
      final codec = await ui.instantiateImageCodec(
        File(
          'tools/local_inference/artifacts/validation_image.jpg',
        ).readAsBytesSync(),
      );
      previewFrame = (await codec.getNextFrame()).image;
      codec.dispose();
    });
    await tester.pumpWidget(
      MaterialApp(
        theme: ThemeData.dark(useMaterial3: true).copyWith(
          textTheme: ThemeData.dark().textTheme.apply(
            fontFamily: 'PreviewSans',
          ),
        ),
        home: RepaintBoundary(
          key: boundaryKey,
          child: VisionWorkspace(
            preview: RawImage(image: previewFrame, fit: BoxFit.contain),
            ready: true,
            continuous: true,
            reading: false,
            busy: false,
            speaking: false,
            listening: true,
            status: 'Cámara lista',
            description:
                'Cuidado. Puerta al frente, aproximadamente a 1 metro.',
            voiceStatus: 'Micrófono activo',
            lastWords: '',
            objects: const ['Puerta'],
            highRisk: true,
            capturedAt: DateTime(2026, 10, 2, 18, 0),
            inferenceMs: 763,
            riskLevel: 'alto',
            recommendation: 'Detente y verifica el paso.',
            onToggle: () {},
            onDescribe: () {},
            onReading: () {},
            onStopSpeaking: () {},
            onReconnect: () {},
            onTool: (_) {},
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
    final boundary =
        boundaryKey.currentContext!.findRenderObject()!
            as RenderRepaintBoundary;
    await tester.runAsync(() async {
      final rendered = await boundary.toImage(pixelRatio: 1);
      final bytes = await rendered.toByteData(format: ui.ImageByteFormat.png);
      await File(
        'tools/local_inference/artifacts/magicvision_ui_preview.png',
      ).writeAsBytes(bytes!.buffer.asUint8List());
      rendered.dispose();
      previewFrame?.dispose();
    });
  });
}
