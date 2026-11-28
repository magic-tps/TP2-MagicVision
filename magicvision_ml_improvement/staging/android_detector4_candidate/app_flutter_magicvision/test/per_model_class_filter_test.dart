import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/models/semantic_segmentation.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/core/services/scene_narrator.dart';
import 'package:mi_app/core/services/vision_analysis_service.dart';
import 'package:mi_app/core/services/walking_assist.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'inference_test.dart' show FakeCamera, FakeDetector, MemoryLogger;

DetectionResponse _fourClassFrame(String requestId) => DetectionResponse(
  requestId: requestId,
  processingTimeMs: 1,
  imageWidth: 16,
  imageHeight: 12,
  detections: [
    for (var column = 0; column < 4; column++)
      Detection(
        classId: SemanticSegmentation.canonicalClassIds[column],
        label: const ['person', 'trash_can', 'stairs', 'door'][column],
        confidence: .99,
        bbox: BoundingBox(
          left: column / 4,
          top: 0,
          right: (column + 1) / 4,
          bottom: 1,
        ),
      ),
  ],
  segmentation: SemanticSegmentation(
    width: 4,
    height: 3,
    imageWidth: 16,
    imageHeight: 12,
    classIds: Uint8List.fromList([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]),
    modelHash: 'a' * 64,
  ),
);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test(
    'the selected model filter removes disabled classes from masks, assessment and walking narration',
    () async {
      final preferences = AssistancePreferences();
      addTearDown(preferences.dispose);
      await preferences.selectDetectionMode('essential');
      await preferences.update(excludedClasses: {0, 10, 5});
      await preferences.selectDetectionMode('complete');
      expect(preferences.excludedClassIds, isEmpty);
      await preferences.selectDetectionMode('essential');

      final camera = FakeCamera();
      final detector = FakeDetector()..pending = Completer<DetectionResponse>();
      final service = VisionAnalysisService(
        camera: camera,
        objectDetectionService: detector,
        logger: MemoryLogger(),
      );
      addTearDown(() {
        service.dispose();
        camera.dispose();
      });
      service.setExcludedClasses(preferences.excludedClassIds);
      final analyzing = service.analyzeCurrentFrame();
      await detector.started.future;
      final raw = _fourClassFrame(detector.requestId!);
      detector.pending!.complete(raw);
      final assessment = await analyzing;

      expect(assessment, isNotNull);
      final displayed = service.lastCapture!.response;
      expect(displayed.detections.map((d) => d.label), ['door']);
      expect(displayed.segmentation!.classIds, [
        0,
        0,
        0,
        4,
        0,
        0,
        0,
        4,
        0,
        0,
        0,
        4,
      ]);
      expect(raw.segmentation!.classIds, [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]);
      expect(assessment!.detectedObjects, ['door']);

      final walkingScene = displayed.detections
          .map((d) => CampusRiskEngine().assess(TrackedHazard(d)))
          .toList();
      final narrative = SceneNarrator()
          .describe(walkingScene, 0)!
          .toLowerCase();
      expect(narrative, contains('puerta'));
      for (final disabledName in ['persona', 'tacho', 'escalera']) {
        expect(narrative, isNot(contains(disabledName)));
        expect(
          assessment.speechText.toLowerCase(),
          isNot(contains(disabledName)),
        );
      }
    },
  );

  test(
    'disabling a class while a semantic frame is pending prevents delivery of its old masks and speech assessment',
    () async {
      final camera = FakeCamera();
      final detector = FakeDetector()..pending = Completer<DetectionResponse>();
      final service = VisionAnalysisService(
        camera: camera,
        objectDetectionService: detector,
        logger: MemoryLogger(),
      );
      addTearDown(() {
        service.dispose();
        camera.dispose();
      });
      final analyzing = service.analyzeCurrentFrame();
      await detector.started.future;
      service.setExcludedClasses({13});
      detector.pending!.complete(_fourClassFrame(detector.requestId!));

      expect(await analyzing, isNull);
      expect(service.lastResponse, isNull);
      expect(service.lastCapture, isNull);
      expect(service.lastImage, isNull);
    },
  );
}
