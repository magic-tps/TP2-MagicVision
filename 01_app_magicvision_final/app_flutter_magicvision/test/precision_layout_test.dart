import 'dart:io';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/core/services/detection_policy.dart';
import 'package:mi_app/core/services/inference_image_processor.dart';
import 'package:mi_app/core/services/risk_assessment_service.dart';
import 'package:mi_app/core/services/vision_analysis_service.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/ui/assistance_settings_sheet.dart';
import 'package:mi_app/ui/detection_feedback_dialog.dart';
import 'inference_test.dart' as fixtures;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() => SharedPreferences.setMockInitialValues({}));

  Future<void> snapshot(WidgetTester tester, String name) async {
    final boundary = tester.renderObject<RenderRepaintBoundary>(
      find.byKey(const Key('precision-preview')),
    );
    await tester.runAsync(() async {
      final image = await boundary.toImage(pixelRatio: 1);
      final data = await image.toByteData(format: ui.ImageByteFormat.png);
      final file = File(
        '../../magicvision_ml_improvement/reports/precision_20261117/$name.png',
      );
      await file.writeAsBytes(data!.buffer.asUint8List());
      image.dispose();
    });
  }

  Future<void> fonts(WidgetTester tester) => tester.runAsync(() async {
    final font = File('C:/Windows/Fonts/segoeui.ttf');
    if (font.existsSync()) {
      await (FontLoader('PreviewSans')..addFont(
            Future.value(ByteData.sublistView(font.readAsBytesSync())),
          ))
          .load();
    }
    final icons = File(
      'build/app/intermediates/flutter/debug/flutter_assets/fonts/MaterialIcons-Regular.otf',
    );
    if (icons.existsSync()) {
      await (FontLoader('MaterialIcons')..addFont(
            Future.value(ByteData.sublistView(icons.readAsBytesSync())),
          ))
          .load();
    }
  });

  testWidgets('confidence settings fit a narrow screen with enlarged text', (
    tester,
  ) async {
    await tester.binding.setSurfaceSize(const Size(390, 844));
    await fonts(tester);
    addTearDown(() => tester.binding.setSurfaceSize(null));
    final prefs = AssistancePreferences();
    await tester.pumpWidget(
      RepaintBoundary(
        key: const Key('precision-preview'),
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            brightness: Brightness.dark,
            useMaterial3: true,
            fontFamily: 'PreviewSans',
          ),
          home: MediaQuery(
            data: const MediaQueryData(
              size: Size(390, 844),
              textScaler: TextScaler.linear(1.3),
            ),
            child: Scaffold(
              body: AssistanceSettingsSheet(
                preferences: prefs,
                expandClasses: true,
                onChanged: () async {},
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await prefs.update(profile: DetectionProfile.priorities);
    await tester.pumpAndSettle();
    expect(find.text('Perfil de detección'), findsOneWidget);
    expect(
      find.text('Personas, tachos, escaleras y puertas comunes o de vidrio.'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
    await snapshot(tester, 'settings_preview');
    await tester.pumpWidget(const SizedBox());
    prefs.dispose();
  });

  testWidgets(
    'error feedback fits a narrow screen and remains usable with no detections',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(390, 844));
      await fonts(tester);
      addTearDown(() => tester.binding.setSurfaceSize(null));
      final capture = AnalyzedCapture(
        image: PreparedInferenceImage(fixtures.jpeg(), 16, 12, 16, 12),
        response: DetectionResponse(
          requestId: 'preview-1',
          processingTimeMs: 10,
          imageWidth: 16,
          imageHeight: 12,
          detections: const [],
        ),
        analysis: RiskAssessmentService().assess([]),
        capturedAt: DateTime.now(),
      );
      await tester.pumpWidget(
        RepaintBoundary(
          key: const Key('precision-preview'),
          child: MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: ThemeData(
              brightness: Brightness.dark,
              useMaterial3: true,
              fontFamily: 'PreviewSans',
            ),
            home: MediaQuery(
              data: const MediaQueryData(
                size: Size(390, 844),
                textScaler: TextScaler.linear(1.3),
              ),
              child: Scaffold(body: DetectionFeedbackDialog(capture: capture)),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Guardar foto para revisar'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await snapshot(tester, 'feedback_preview');
    },
  );
}
