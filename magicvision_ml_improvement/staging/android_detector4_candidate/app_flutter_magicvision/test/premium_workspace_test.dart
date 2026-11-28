import 'dart:io';
import 'dart:convert';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/ui/vision_workspace.dart';
import 'package:mi_app/ui/magicvision_theme.dart';
import 'package:mi_app/ui/assistance_settings_sheet.dart';
import 'package:mi_app/ui/camera_settings_sheet.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/camera/selectable_camera_source.dart';
import 'package:shared_preferences/shared_preferences.dart';

VisionWorkspace workspace({
  Widget preview = const ColoredBox(color: Color(0xff455451)),
  bool ready = true,
  bool active = true,
  bool reading = false,
  bool busy = false,
  bool listening = true,
  bool speaking = false,
  bool switching = false,
  bool analysisError = false,
  String model = 'essential',
  String description = 'Persona a la izquierda. Puerta al frente.',
  String voiceStatus = 'Escuchando',
  String status = 'Cámara lista',
  VoidCallback? talk,
  VoidCallback? describe,
  VoidCallback? read,
  VoidCallback? exitReading,
  VoidCallback? toggle,
  VoidCallback? reconnect,
}) => VisionWorkspace(
  onTalk: talk,
  preview: preview,
  ready: ready,
  continuous: active,
  reading: reading,
  busy: busy,
  speaking: speaking,
  listening: listening,
  status: status,
  description: description,
  voiceStatus: voiceStatus,
  lastWords: '',
  objects: const [],
  highRisk: false,
  selectedModeId: model,
  modelSwitching: switching,
  onSelectDetectorMode: (_) async {},
  onToggle: toggle ?? () {},
  onDescribe: describe ?? () {},
  onReading: () {},
  onReadText: read,
  onExitReading: exitReading,
  onStopSpeaking: () {},
  onReconnect: reconnect ?? () {},
  onTool: (_) {},
  hasCurrentAnalysis: true,
  analysisError: analysisError,
);

Widget shell(
  Widget child, {
  double scale = 1,
  bool reduceMotion = false,
  EdgeInsets padding = EdgeInsets.zero,
}) => MaterialApp(
  debugShowCheckedModeBanner: false,
  theme: MagicVisionTheme.dark,
  builder: (context, navigator) => MediaQuery(
    data: MediaQuery.of(context).copyWith(
      textScaler: TextScaler.linear(scale),
      disableAnimations: reduceMotion,
      padding: padding,
    ),
    child: navigator!,
  ),
  home: child,
);

void size(WidgetTester tester, Size value) {
  tester.view.physicalSize = value;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
}

class PreviewProbe extends StatefulWidget {
  const PreviewProbe({super.key});
  static int mounts = 0, disposals = 0;
  @override
  State<PreviewProbe> createState() => _PreviewProbeState();
}

class _PreviewProbeState extends State<PreviewProbe> {
  @override
  void initState() {
    super.initState();
    PreviewProbe.mounts++;
  }

  @override
  void dispose() {
    PreviewProbe.disposals++;
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => const ColoredBox(color: Colors.black);
}

void main() {
  testWidgets('home uses friendly model names and no technical taxonomy', (
    tester,
  ) async {
    await tester.pumpWidget(shell(workspace()));
    expect(find.text('Modelo 1'), findsOneWidget);
    for (final label in [
      '4 clases',
      '22 clases',
      'Personas',
      'YOLO26',
      'ONNX',
    ]) {
      expect(find.textContaining(label), findsNothing);
    }
    await tester.pumpWidget(shell(workspace(model: 'complete')));
    expect(find.text('Modelo 2'), findsOneWidget);
  });

  testWidgets(
    'pause clearly hides the prior analysis until explicitly requested',
    (tester) async {
      const old = 'Puerta a la derecha. Esta es una descripción anterior.';
      await tester.pumpWidget(
        shell(workspace(active: false, description: old)),
      );
      expect(find.text(old), findsNothing);
      expect(find.byTooltip('Reanudar'), findsOneWidget);
      await tester.tap(find.byKey(const Key('environment-details')));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.text('Ver última descripción'));
      await tester.tap(find.text('Ver última descripción'));
      await tester.pumpAndSettle();
      expect(find.text('Última descripción'), findsOneWidget);
      expect(find.text(old), findsOneWidget);
    },
  );

  testWidgets(
    'OCR and describe actions invoke their distinct real view bindings',
    (tester) async {
      size(tester, const Size(412, 915));
      var described = 0, read = 0, toggled = 0, exited = 0;
      await tester.pumpWidget(
        shell(
          workspace(
            describe: () => described++,
            read: () => read++,
            toggle: () => toggled++,
          ),
        ),
      );
      for (final label in ['Describir', 'Leer texto']) {
        await tester.ensureVisible(find.text(label));
        await tester.tap(find.text(label));
      }
      await tester.tap(find.byTooltip('Pausar'));
      expect([described, read, toggled], [1, 1, 1]);
      await tester.pumpWidget(
        shell(
          workspace(
            reading: true,
            description: 'Texto reconocido por OCR',
            exitReading: () => exited++,
          ),
        ),
      );
      expect(find.text('Texto reconocido por OCR'), findsOneWidget);
      await tester.ensureVisible(find.text('Volver'));
      await tester.tap(find.text('Volver'));
      expect(exited, 1);
    },
  );

  testWidgets(
    'Hablar stays accessible while camera analysis and narration run',
    (tester) async {
      var taps = 0;
      await tester.pumpWidget(
        shell(workspace(busy: true, speaking: true, talk: () => taps++)),
      );
      await tester.tap(find.byTooltip('Hablar'));
      expect(taps, 1);
    },
  );

  testWidgets(
    'microphone indicator follows real listening and permission states',
    (tester) async {
      Widget indicator({
        bool listening = false,
        bool speaking = false,
        String status = 'Voz lista en es_PE',
      }) => shell(
        Scaffold(
          body: VoiceStatusIndicator(
            listening: listening,
            speaking: speaking,
            voiceStatus: status,
            onStopSpeaking: () {},
          ),
        ),
      );
      await tester.pumpWidget(indicator());
      expect(find.text('Micrófono desactivado'), findsOneWidget);
      expect(find.text('Escuchando'), findsNothing);
      await tester.pumpWidget(indicator(status: 'Micrófono sin permiso'));
      expect(find.text('Sin permiso de micrófono'), findsOneWidget);
      await tester.pumpWidget(indicator(listening: true, status: 'Escuchando'));
      expect(find.text('Escuchando'), findsOneWidget);
      await tester.pumpWidget(indicator(speaking: true));
      expect(find.text('Reproduciendo voz'), findsOneWidget);
      expect(find.byTooltip('Silenciar voz'), findsOneWidget);
    },
  );

  testWidgets(
    'camera permission failure offers an accessible actual reconnect callback',
    (tester) async {
      var reconnected = 0;
      await tester.pumpWidget(
        shell(
          workspace(
            ready: false,
            status: 'Permiso de cámara denegado',
            reconnect: () => reconnected++,
          ),
        ),
      );
      await tester.ensureVisible(find.text('Reconectar cámara'));
      await tester.tap(find.text('Reconectar cámara'));
      expect(reconnected, 1);
      expect(find.text('Describir'), findsNothing);
    },
  );

  testWidgets(
    'detector errors remain visible and do not hide independent OCR results',
    (tester) async {
      var retries = 0;
      await tester.pumpWidget(
        shell(
          workspace(
            active: false,
            analysisError: true,
            status: 'No se pudo preparar el modelo',
            reconnect: () => retries++,
          ),
        ),
      );
      expect(find.text('No se pudo preparar el modelo'), findsWidgets);
      await tester.ensureVisible(find.text('Reintentar'));
      await tester.tap(find.text('Reintentar'));
      expect(retries, 1);
      await tester.pumpWidget(
        shell(
          workspace(
            reading: true,
            analysisError: true,
            description: 'Biblioteca abierta de lunes a viernes.',
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(
        find.text('Biblioteca abierta de lunes a viernes.'),
        findsOneWidget,
      );
      expect(
        tester
            .widget<FilledButton>(
              find.widgetWithText(FilledButton, 'Leer de nuevo'),
            )
            .onPressed,
        isNotNull,
      );
    },
  );

  testWidgets(
    'processing blocks duplicate requests and model changes show loading',
    (tester) async {
      await tester.pumpWidget(shell(workspace(busy: true)));
      expect(
        tester
            .widget<FilledButton>(
              find.widgetWithText(FilledButton, 'Describir'),
            )
            .onPressed,
        isNull,
      );
      expect(find.byType(CircularProgressIndicator), findsWidgets);
      await tester.pumpWidget(shell(workspace(switching: true)));
      expect(find.textContaining('Preparando Modelo 1'), findsOneWidget);
      expect(
        tester
            .widget<OutlinedButton>(
              find.byKey(const Key('detector-mode-selector')),
            )
            .onPressed,
        isNull,
      );
    },
  );

  testWidgets(
    'long descriptions expand without remounting the camera preview',
    (tester) async {
      size(tester, const Size(412, 915));
      PreviewProbe.mounts = 0;
      PreviewProbe.disposals = 0;
      final message = List.filled(
        15,
        'Persona al frente. Puerta a la derecha.',
      ).join(' ');
      await tester.pumpWidget(
        shell(workspace(preview: const PreviewProbe(), description: message)),
      );
      await tester.tap(find.byKey(const Key('environment-details')));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byKey(const Key('environment-expand')));
      await tester.tap(find.byKey(const Key('environment-expand')));
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<Text>(find.byKey(const Key('environment-description')))
            .maxLines,
        isNull,
      );
      expect(PreviewProbe.mounts, 1);
      expect(PreviewProbe.disposals, 0);
      Navigator.of(tester.element(find.byType(EnvironmentPanel))).pop();
      await tester.pumpAndSettle();
      await tester.pumpWidget(
        shell(
          workspace(
            preview: const PreviewProbe(),
            description: 'Nueva descripción.',
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(PreviewProbe.mounts, 1);
      expect(PreviewProbe.disposals, 0);
    },
  );

  testWidgets(
    'Android tap targets and semantic labels meet Flutter guidelines',
    (tester) async {
      size(tester, const Size(412, 915));
      final semantics = tester.ensureSemantics();
      await tester.pumpWidget(shell(workspace()));
      await tester.pumpAndSettle();
      await expectLater(tester, meetsGuideline(androidTapTargetGuideline));
      await expectLater(tester, meetsGuideline(labeledTapTargetGuideline));
      await expectLater(tester, meetsGuideline(textContrastGuideline));
      semantics.dispose();
    },
  );

  testWidgets('reduced motion disables presentation transitions', (
    tester,
  ) async {
    await tester.pumpWidget(shell(workspace(), reduceMotion: true));
    await tester.tap(find.byKey(const Key('environment-details')));
    await tester.pumpAndSettle();
    expect(
      tester.widget<AnimatedSize>(find.byType(AnimatedSize).first).duration,
      Duration.zero,
    );
  });

  for (final viewport in [
    const Size(320, 640),
    const Size(740, 320),
    const Size(1024, 768),
  ]) {
    for (final reading in [false, true]) {
      testWidgets(
        'fits $viewport text2 and reading=$reading with display cutouts',
        (tester) async {
          size(tester, viewport);
          await tester.pumpWidget(
            shell(
              workspace(reading: reading),
              scale: 2,
              padding: const EdgeInsets.fromLTRB(8, 24, 8, 20),
            ),
          );
          expect(tester.takeException(), isNull);
          await tester.ensureVisible(
            reading ? find.text('Volver') : find.byTooltip('Pausar'),
          );
          expect(tester.takeException(), isNull);
        },
      );
    }
  }

  testWidgets('renders clear camera screenshots from the real presentation widgets', (
    tester,
  ) async {
    size(tester, const Size(412, 915));
    ui.Image? frame;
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
      await (FontLoader('MaterialIcons')..addFont(
            Future.value(
              ByteData.sublistView(
                File('$fontRoot/materialicons-regular.otf').readAsBytesSync(),
              ),
            ),
          ))
          .load();
      final codec = await ui.instantiateImageCodec(
        File(
              '../../../../../magicvision_ml_improvement/datasets/verified_ade150_replay_v2/images/val/ADE_val_00000279.jpg',
            ).absolute.existsSync()
            ? File(
                '../../../../../magicvision_ml_improvement/datasets/verified_ade150_replay_v2/images/val/ADE_val_00000279.jpg',
              ).readAsBytesSync()
            : File(
                'C:/Users/User/Desktop/Tomas/Tesis/magicvision_ml_improvement/datasets/verified_ade150_replay_v2/images/val/ADE_val_00000279.jpg',
              ).readAsBytesSync(),
      );
      frame = (await codec.getNextFrame()).image;
      codec.dispose();
    });
    final boundary = GlobalKey();
    Future<void> capture(String name) async {
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      await tester.runAsync(() async {
        final image =
            await (boundary.currentContext!.findRenderObject()!
                    as RenderRepaintBoundary)
                .toImage(pixelRatio: 2);
        final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
        final out = File('build/ui_review/clear_camera/$name.png');
        out.parent.createSync(recursive: true);
        out.writeAsBytesSync(bytes!.buffer.asUint8List());
        image.dispose();
      });
    }

    Future<void> render(String name, Widget view, {double scale = 1}) async {
      await tester.pumpWidget(
        RepaintBoundary(
          key: boundary,
          child: shell(view, scale: scale),
        ),
      );
      await capture(name);
    }

    final preview = RawImage(image: frame, fit: BoxFit.contain);
    await render('home', workspace(preview: preview));
    final previewRect = tester.getRect(
      find.byKey(const Key('vision-camera-preview')),
    );
    final headerRect = tester.getRect(
      find.byKey(const Key('camera-workspace-header')),
    );
    final dockRect = tester.getRect(
      find.byKey(const Key('camera-workspace-dock')),
    );
    await tester.runAsync(
      () async => File('build/ui_review/clear_camera/layout_metrics.json')
          .writeAsString(
            jsonEncode({
              'viewport': {'width': 412, 'height': 915},
              'camera': {
                'left': previewRect.left,
                'top': previewRect.top,
                'width': previewRect.width,
                'height': previewRect.height,
              },
              'camera_height_fraction': previewRect.height / 915,
              'header_does_not_cover_camera': !headerRect.overlaps(previewRect),
              'dock_does_not_cover_camera': !dockRect.overlaps(previewRect),
              'preview_fixture_fit': 'contain',
            }),
          ),
    );
    await render('model2', workspace(preview: preview, model: 'complete'));
    tester.view.physicalSize = const Size(915, 412);
    await render('landscape', workspace(preview: preview));
    tester.view.physicalSize = const Size(412, 915);
    await render('paused', workspace(preview: preview, active: false));
    await render(
      'reading',
      workspace(
        preview: preview,
        reading: true,
        description: 'Biblioteca. Horario de atención de lunes a viernes.',
      ),
    );
    await render(
      'camera_permission',
      workspace(
        ready: false,
        listening: false,
        status: 'Permiso de cámara denegado',
        voiceStatus: 'Micrófono sin permiso',
      ),
    );
    await render('large_text', workspace(preview: preview), scale: 2);
    await render('home', workspace(preview: preview));
    await tester.tap(find.byKey(const Key('environment-details')));
    await capture('details');
    Navigator.of(tester.element(find.byType(EnvironmentPanel))).pop();
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('detector-mode-selector')));
    await capture('selector');
    await tester.pumpWidget(const SizedBox());
    SharedPreferences.setMockInitialValues({});
    final prefs = AssistancePreferences();
    await prefs.load();
    await prefs.selectDetectionMode('essential');
    await render(
      'settings',
      Scaffold(
        body: AssistanceSettingsSheet(
          preferences: prefs,
          onChanged: () async {},
          availableClassIds: const {0, 10, 5, 13},
        ),
      ),
    );
    final camera = SelectableCameraSource();
    await render(
      'camera_selector',
      Scaffold(
        body: CameraSettingsSheet(camera: camera, onSelect: (_, _) async {}),
      ),
    );
    expect(find.text('Seleccionar cámara'), findsOneWidget);
    await tester.pumpWidget(const SizedBox());
    prefs.dispose();
    camera.dispose();
    frame?.dispose();
  });
}
