import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:mi_app/core/config/inference_image_config.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/core/services/detection_policy.dart';
import 'package:mi_app/core/services/detection_review_archive.dart';
import 'package:mi_app/core/services/vision_analysis_service.dart';
import 'inference_test.dart' as fixtures;

Detection object(int id, double confidence) => Detection(
  classId: id,
  label: detectionClassNames[id],
  confidence: confidence,
  bbox: BoundingBox(left: .1, top: .1, right: .8, bottom: .9),
);

DetectionResponse result(
  List<Detection> detections, {
  String id = 'capture-1',
}) => DetectionResponse(
  requestId: id,
  processingTimeMs: 12,
  imageWidth: 16,
  imageHeight: 12,
  detections: detections,
  modelVersion: 'a' * 64,
  frameId: 'frame-1',
  performance: {'total_ms': 12},
  pixelSha256: 'b' * 64,
);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test(
    'class-specific Float32 boundaries filter before results and preserve provenance',
    () {
      final boundary = Float32List.fromList([.55])[0];
      final raw = result([
        object(0, .50),
        object(5, boundary),
        object(5, .56),
        object(1, .99),
      ]);
      final filtered = DetectionPolicy(
        thresholds: {'person': .45, 'stairs': .55},
      ).apply(raw, {1});
      expect(filtered.detections.map((d) => d.classId), [0, 5]);
      expect(raw.detections, hasLength(4));
      expect(filtered.pixelSha256, raw.pixelSha256);
      expect(filtered.frameId, raw.frameId);
      expect(filtered.performance, raw.performance);
    },
  );

  test('invalid thresholds and unknown class names are rejected', () {
    for (final value in [.29, 1.0, double.nan, double.infinity]) {
      expect(
        () => DetectionPolicy(thresholds: {'person': value}),
        throwsFormatException,
      );
    }
    expect(
      () => DetectionPolicy(thresholds: {'invented': .5}),
      throwsFormatException,
    );
  });

  test(
    'priority profile persists and filters exactly the requested objects',
    () async {
      final preferences = AssistancePreferences();
      await preferences.load();
      await preferences.update(profile: DetectionProfile.priorities);
      final restored = AssistancePreferences();
      await restored.load();
      expect(restored.detectionProfile, DetectionProfile.priorities);
      expect(restored.enabledClassCount, 5);
      final filtered = DetectionPolicy().apply(
        result([
          for (var id = 0; id < detectionClassNames.length; id++)
            object(id, .99),
        ]),
        restored.excludedClassIds,
      );
      expect(filtered.detections.map((d) => d.classId), [0, 5, 10, 13, 14]);
      await restored.update(profile: DetectionProfile.campus);
      expect(restored.enabledClassCount, 18);
      preferences.dispose();
      restored.dispose();
    },
  );

  test(
    'profile and overrides survive rapid saves and legacy choices survive migration',
    () async {
      final prefs = AssistancePreferences();
      await prefs.load();
      expect(prefs.enabledClassCount, 18);
      expect(
        prefs.excludedClassIds.intersection({0, 5, 6, 12, 13, 14}),
        isEmpty,
      );
      await Future.wait([
        prefs.update(profile: DetectionProfile.indoors),
        prefs.update(confidenceOverrides: {'person': .65}),
        prefs.update(fewerFalseAlarms: false),
      ]);
      final restored = AssistancePreferences();
      await restored.load();
      expect(restored.detectionProfile, DetectionProfile.indoors);
      expect(restored.enabledClassCount, 14);
      expect(restored.confidenceOverrides, {'person': .65});
      expect(restored.reduceFalseAlarms, isFalse);
      SharedPreferences.setMockInitialValues({
        'assistance_preferences_v1.excludedClasses': ['0', '5'],
      });
      final legacy = AssistancePreferences();
      await legacy.load();
      expect(legacy.excludedClassIds, {0, 5});
      expect(legacy.detectionProfile, DetectionProfile.custom);
      prefs.dispose();
      restored.dispose();
      legacy.dispose();
    },
  );

  test(
    'changing confidence invalidates an in-flight capture and does not publish old results',
    () async {
      final camera = fixtures.FakeCamera();
      final detector = fixtures.FakeDetector()
        ..pending = Completer<DetectionResponse>();
      final service = VisionAnalysisService(
        camera: camera,
        objectDetectionService: detector,
        logger: fixtures.MemoryLogger(),
        config: const InferenceImageConfig(maxWidth: 16, maxHeight: 12),
      );
      await service.initialize();
      final analysis = service.analyzeCurrentFrame();
      await detector.started.future;
      service.setDetectionPolicy(DetectionPolicy(thresholds: {'pothole': .65}));
      detector.pending!.complete(
        result([object(6, .6)], id: detector.requestId!),
      );
      expect(await analysis, isNull);
      expect(service.lastCapture, isNull);
      service.dispose();
    },
  );

  test(
    'raw detections remain available when filtering suppresses a false positive',
    () async {
      final camera = fixtures.FakeCamera();
      final detector = fixtures.FakeDetector();
      final service = VisionAnalysisService(
        camera: camera,
        objectDetectionService: detector,
        logger: fixtures.MemoryLogger(),
        config: const InferenceImageConfig(maxWidth: 16, maxHeight: 12),
      );
      service.setDetectionPolicy(DetectionPolicy(thresholds: {'pothole': .95}));
      await service.initialize();
      await service.analyzeCurrentFrame();
      expect(service.lastCapture!.response.detections, isEmpty);
      expect(service.lastCapture!.rawResponse!.detections, hasLength(1));
      service.dispose();
    },
  );

  test(
    'manual feedback saves the exact frame with raw evidence and never marks a negative',
    () async {
      final folder = await Directory.systemTemp.createTemp('detection-review-');
      try {
        final camera = fixtures.FakeCamera();
        final service = VisionAnalysisService(
          camera: camera,
          objectDetectionService: fixtures.FakeDetector(),
          logger: fixtures.MemoryLogger(),
          config: const InferenceImageConfig(maxWidth: 16, maxHeight: 12),
        );
        await service.initialize();
        await service.analyzeCurrentFrame();
        final saved = await DetectionReviewArchive(directory: folder).save(
          capture: service.lastCapture!,
          sessionId: 'campus_01',
          issue: 'false_positive',
          suspectedIndices: {0},
        );
        final metadata = jsonDecode(await saved.metadata.readAsString()) as Map;
        expect(metadata['verified_negative'], isFalse);
        expect(metadata['coverage_complete'], isFalse);
        expect(metadata['annotation_status'], 'needs_review');
        expect(metadata['raw_detections'], hasLength(1));
        expect(metadata['suspected_detection_indices'], [0]);
        expect(
          await saved.image.readAsBytes(),
          service.lastCapture!.image.bytes,
        );
        await expectLater(
          DetectionReviewArchive(directory: folder).save(
            capture: service.lastCapture!,
            sessionId: '../escape',
            issue: 'false_positive',
            suspectedIndices: {},
          ),
          throwsFormatException,
        );
        service.dispose();
      } finally {
        await folder.delete(recursive: true);
      }
    },
  );
}
