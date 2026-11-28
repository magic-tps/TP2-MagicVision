import 'dart:async';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/services/assistance_commands.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/core/services/scene_narrator.dart';
import 'package:mi_app/core/services/vision_analysis_service.dart';
import 'package:mi_app/core/services/walking_assist.dart';
import 'package:mi_app/ui/assistance_settings_sheet.dart';
import 'inference_test.dart'
    show FakeCamera, FakeDetector, MemoryLogger, response, detection;

TrackedHazard person(
  int track,
  double distance, {
  int classId = 0,
  double x = .5,
}) => CampusRiskEngine().assess(
  TrackedHazard(
    Detection(
      classId: classId,
      label: detectionClassNames[classId],
      confidence: .9,
      bbox: BoundingBox(left: x - .1, top: .1, right: x + .1, bottom: .9),
      distanceRawM: distance,
      depthStatus: 'estimated',
    ),
    trackId: track,
    distance: distance,
  ),
);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test(
    'class selection persists rapid changes and ignores invalid class identifiers',
    () async {
      final prefs = AssistancePreferences();
      await prefs.load();
      expect(prefs.enabledClassCount, 18);
      await Future.wait([
        prefs.update(excludedClasses: {0, 1, -1, 22}),
        prefs.update(excludedClasses: {0, 5}),
      ]);
      final reopened = AssistancePreferences();
      await reopened.load();
      expect(reopened.excludedClassIds, {0, 5});
      expect(reopened.enabledClassCount, 20);
      prefs.dispose();
      reopened.dispose();
    },
  );

  test(
    'voice accepts explicit class controls without matching unrelated speech',
    () {
      expect(parseDetectionClassCommand('desactivar personas')!.classId, 0);
      expect(
        parseDetectionClassCommand('desactivar personas')!.enabled,
        isFalse,
      );
      expect(parseDetectionClassCommand('activar clase escalera')!.classId, 5);
      expect(
        parseDetectionClassCommand('activar clase escalera')!.enabled,
        isTrue,
      );
      expect(
        parseDetectionClassCommand('hay que quitar personas de la foto'),
        isNull,
      );
      expect(parseDetectionClassCommand('desactivar asistencia'), isNull);
    },
  );

  test(
    'excluded classes never reach assessment, displayed boxes or walking input',
    () async {
      final camera = FakeCamera();
      final detector = FakeDetector()..pending = Completer<DetectionResponse>();
      final log = MemoryLogger();
      final service = VisionAnalysisService(
        camera: camera,
        objectDetectionService: detector,
        logger: log,
      );
      service.setExcludedClasses({0});
      final pending = service.analyzeCurrentFrame();
      await detector.started.future;
      detector.pending!.complete(
        DetectionResponse.fromJson(
          response(
            id: detector.requestId!,
            detections: [
              {...detection(), 'class_id': 0, 'label': 'person'},
              detection(),
            ],
          ),
        ),
      );
      final analysis = await pending;
      expect(analysis!.description.toLowerCase(), isNot(contains('persona')));
      expect(service.lastCapture!.response.detections.map((d) => d.classId), [
        6,
      ]);
      expect(service.lastResponse!.detections.map((d) => d.classId), [6]);
      expect(log.events.last['raw_detections_count'], 2);
      expect(log.events.last['detections_count'], 1);
      expect(log.events.last['excluded_class_ids'], [0]);
      service.dispose();
      camera.dispose();
    },
  );

  test(
    'changing classes during inference invalidates the old result',
    () async {
      final camera = FakeCamera();
      final detector = FakeDetector()..pending = Completer<DetectionResponse>();
      final service = VisionAnalysisService(
        camera: camera,
        objectDetectionService: detector,
        logger: MemoryLogger(),
      );
      final pending = service.analyzeCurrentFrame();
      await detector.started.future;
      service.setExcludedClasses({6});
      detector.pending!.complete(
        DetectionResponse.fromJson(response(id: detector.requestId!)),
      );
      expect(await pending, isNull);
      expect(service.lastCapture, isNull);
      expect(service.lastResponse, isNull);
      service.dispose();
      camera.dispose();
    },
  );

  test('crowd announces one group and the nearest current estimated range', () {
    final scene = [person(1, 3), person(2, 1.6), person(3, 2.2)];
    final text = SceneNarrator().describe(scene, 0)!;
    expect(text, contains('Grupo de 3 personas'));
    expect(text, contains('2 metros estimados'));
    expect(text, startsWith('Alto. Grupo de 3 personas'));
  });

  test('people changing tracking IDs do not retrigger unchanged warnings', () {
    final alerts = CampusAlertManager();
    expect(alerts.select([person(1, 2)], 0), hasLength(1));
    expect(alerts.select([person(9, 2.1), person(10, 2.3)], 4000), isEmpty);
    expect(alerts.select([person(21, 1.9)], 8000), isEmpty);
    expect(alerts.select([person(33, 2.1)], 20000), hasLength(1));
  });

  test(
    'sudden close person and a new different hazard bypass crowd cooldown',
    () {
      final alerts = CampusAlertManager();
      alerts.select([person(1, 2)], 0);
      expect(alerts.select([person(9, .6)], 500), hasLength(1));
      expect(alerts.select([person(10, .6, classId: 5)], 600), hasLength(1));
    },
  );

  test(
    'small range jitter and new people do not restart a stable crowd narrative',
    () {
      final narrator = SceneNarrator();
      expect(narrator.describe([person(1, 2.4)], 0), isNotNull);
      expect(narrator.describe([person(9, 2.6), person(10, 3)], 4000), isNull);
      expect(narrator.describe([person(20, 2.3)], 12000), isNull);
      expect(narrator.describe([person(30, 2.4)], 20000), isNotNull);
    },
  );

  testWidgets(
    'class switch changes preferences and all classes can be restored',
    (tester) async {
      final prefs = AssistancePreferences();
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: AssistanceSettingsSheet(
              preferences: prefs,
              onChanged: () async {},
              expandClasses: true,
            ),
          ),
        ),
      );
      await tester.ensureVisible(
        find.byKey(const ValueKey('detection-class-0')),
      );
      await tester.tap(find.byKey(const ValueKey('detection-class-0')));
      await tester.pumpAndSettle();
      expect(prefs.excludedClassIds, {0, 8, 9, 19, 21});
      await tester.ensureVisible(find.text('Activar todas'));
      await tester.tap(find.text('Activar todas'));
      await tester.pumpAndSettle();
      expect(prefs.enabledClassCount, 22);
      await tester.pumpWidget(const SizedBox());
      prefs.dispose();
    },
  );
}
