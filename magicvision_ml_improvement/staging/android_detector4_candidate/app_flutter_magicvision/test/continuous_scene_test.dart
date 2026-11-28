import 'dart:async';
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/services/local_depth_processing.dart';
import 'package:mi_app/core/services/local_yolo_processing.dart';
import 'package:mi_app/core/services/scene_narrator.dart';
import 'package:mi_app/core/services/walking_assist.dart';

Detection object({int id = 21}) => Detection(
  classId: id,
  label: detectionClassNames[id],
  confidence: .9,
  bbox: BoundingBox(left: .1, top: .1, right: .3, bottom: .5),
);

void main() {
  testWidgets('captures repeat without clicks and never overlap', (
    tester,
  ) async {
    var captures = 0;
    final pending = <Completer<(List<Detection>, DateTime)?>>[];
    final loop = WalkingAssistLoop(
      intervalMs: 200,
      capture: () {
        captures++;
        final frame = Completer<(List<Detection>, DateTime)?>();
        pending.add(frame);
        return frame.future;
      },
      available: () => true,
      cancel: () {},
      deliver: (_) async {},
    );
    addTearDown(loop.stop);
    loop.start();
    await tester.pump(const Duration(seconds: 2));
    expect(captures, 1);
    pending.first.complete(([object()], DateTime.now()));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 200));
    expect(captures, 2);
    loop.stop();
    pending.last.complete(([object()], DateTime.now()));
    await tester.pump(const Duration(seconds: 2));
    expect(captures, 2);
  });

  testWidgets('busy voice does not consume alert cooldown or stop capture', (
    tester,
  ) async {
    var voiceAvailable = false, captures = 0;
    final timestamp = DateTime.now().subtract(const Duration(seconds: 1));
    final selected = <List<TrackedHazard>>[];
    final loop = WalkingAssistLoop(
      intervalMs: 200,
      capture: () async {
        captures++;
        return ([object()], timestamp.add(Duration(milliseconds: captures)));
      },
      canDeliver: () => voiceAvailable,
      available: () => true,
      cancel: () {},
      deliver: (_) async {},
      onScene: (_, alerts) async => selected.add(alerts),
    );
    addTearDown(loop.stop);
    loop.start();
    await tester.pump();
    expect(selected.single, isEmpty);
    voiceAvailable = true;
    await tester.pump(const Duration(milliseconds: 200));
    expect(captures, 2);
    loop.stop();
    expect(selected.last, isNotEmpty);
  });

  testWidgets('repeated failures stop with an explicit recoverable state', (
    tester,
  ) async {
    final loop = WalkingAssistLoop(
      intervalMs: 200,
      capture: () async => null,
      available: () => true,
      cancel: () {},
      deliver: (_) async {},
    );
    addTearDown(loop.stop);
    loop.start();
    await tester.pump();
    for (var i = 0; i < 3; i++) {
      await tester.pump(const Duration(milliseconds: 200));
    }
    expect(loop.running, isFalse);
    expect(loop.failureMessage, isNotNull);
    loop.start();
    expect(loop.running, isTrue);
    expect(loop.failureMessage, isNull);
    await tester.pump();
    loop.stop();
  });

  test(
    'automatic scene describes contextual objects without a manual request',
    () async {
      final delivered = Completer<List<TrackedHazard>>();
      final loop = WalkingAssistLoop(
        capture: () async => ([object()], DateTime.now()),
        available: () => true,
        cancel: () {},
        deliver: (_) async {},
        onScene: (scene, _) async {
          delivered.complete(scene);
        },
      );
      loop.start();
      final scene = await delivered.future;
      expect(scene.single.risk, 'low');
      expect(SceneNarrator().describe(scene, 0), contains('Extintor'));
      loop.stop();
    },
  );

  testWidgets('temporary pause does not count as repeated capture failures', (
    tester,
  ) async {
    var availableToCapture = false, captures = 0;
    final loop = WalkingAssistLoop(
      capture: () async {
        captures++;
        return ([object()], DateTime.now());
      },
      deliver: (_) async {},
      cancel: () {},
      available: () => true,
      shouldCapture: () => availableToCapture,
    );
    loop.start();
    for (var i = 0; i < 5; i++) {
      await tester.pump(const Duration(seconds: 1));
    }
    expect(loop.running, isTrue);
    expect(loop.failureMessage, isNull);
    expect(captures, 0);
    availableToCapture = true;
    await tester.pump(const Duration(seconds: 1));
    expect(captures, 1);
    loop.stop();
  });

  test(
    'scene changes speak, stable scenes repeat periodically, danger bypasses cooldown',
    () {
      final narrator = SceneNarrator();
      final scene = [CampusRiskEngine().assess(TrackedHazard(object()))];
      expect(narrator.describe(scene, 0), isNotNull);
      expect(narrator.describe(scene, 2000), isNull);
      expect(narrator.describe(scene, 11000), isNull);
      expect(narrator.describe(scene, 12000), isNotNull);
      expect(narrator.describe(scene, 12500, urgent: true), isNotNull);
      expect(
        narrator.describe([], 16000),
        contains('no confirma que el camino'),
      );
      expect(narrator.describe([], 17000), isNull);
    },
  );

  test('a new routine obstacle can be described within the next second', () {
    final narrator = SceneNarrator();
    final engine = CampusRiskEngine();
    final first = [engine.assess(TrackedHazard(object()))];
    final second = [engine.assess(TrackedHazard(object(id: 0)))];
    expect(narrator.describe(first, 0), contains('Extintor'));
    expect(narrator.describe(second, 750), contains('Persona'));
    expect(narrator.describe(second, 1500), isNull);
  });

  test(
    'Depth estimates sample the object ROI and remain separate from calibrated metres',
    () {
      final data = ByteData(640 * 640 * 4);
      for (var i = 0; i < 640 * 640; i++) {
        data.setFloat32(i * 4, 100, Endian.little);
      }
      for (var y = 140; y < 500; y++) {
        for (var x = 0; x < 640; x++) {
          data.setFloat32((y * 640 + x) * 4, 2.5, Endian.little);
        }
      }
      final image = LocalTensorImage(Uint8List(0), 640, 360, 1, 0, 140);
      final unverified = fuseLocalDepth((
        [object()],
        data.buffer.asUint8List(),
        image,
      )).single;
      expect(unverified.distanceRawM, 2.5);
      expect(unverified.depthStatus, 'uncalibrated');
      expect(unverified.approximateDistanceM, isNull);
      final fused = fuseLocalDepth((
        [object()],
        data.buffer.asUint8List(),
        image,
      ), allowModelEstimates: true).single;
      expect(fused.distanceRawM, 2.5);
      expect(fused.distanceM, isNull);
      expect(fused.approximateDistanceM, 2.5);
      expect(fused.distanceIsEstimated, isTrue);
      expect(fused.depthStatus, 'estimated');
      for (var i = 0; i < 640 * 640; i++) {
        data.setFloat32(i * 4, double.nan, Endian.little);
      }
      final invalid = fuseLocalDepth((
        [object()],
        data.buffer.asUint8List(),
        image,
      ), allowModelEstimates: true).single;
      expect(invalid.depthStatus, 'invalid_roi');
      expect(invalid.distanceRawM, isNull);
      expect(invalid.approximateDistanceM, isNull);
    },
  );

  test('local package contains only detection and Depth neural models', () {
    final manifest = File('pubspec.yaml').readAsStringSync();
    expect(manifest, contains('assets/models/yolo26m-depth.onnx'));
    expect(manifest, isNot(contains('mobilevlm')));
    expect(manifest, isNot(contains('cactus:')));
  });
  test(
    'real exported Depth output fuses with detector output from the same JPEG',
    () {
      final config = LocalModelConfig.parse(
        File('assets/models/model_config.json').readAsStringSync(),
        File('assets/models/labels.txt').readAsStringSync(),
      );
      final image = prepareLocalTensor((
        File(
          'tools/local_inference/artifacts/validation_image.jpg',
        ).readAsBytesSync(),
        config,
      ));
      final detections = decodeLocalDetections((
        File(
          'tools/local_inference/artifacts/validation_output.bin',
        ).readAsBytesSync(),
        image,
        config,
      ));
      final fused = fuseLocalDepth((
        detections,
        File(
          'tools/local_inference/artifacts/depth_validation_output.bin',
        ).readAsBytesSync(),
        image,
      ), allowModelEstimates: true);
      expect(fused, hasLength(detections.length));
      expect(fused.first.label, detections.first.label);
      expect(fused.first.distanceRawM, greaterThan(0));
      expect(fused.first.distanceM, isNull);
      expect(fused.first.approximateDistanceM, greaterThan(0));
      expect(fused.first.depthStatus, 'estimated');
    },
  );
}
