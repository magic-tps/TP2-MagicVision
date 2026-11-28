import 'dart:async';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/services/cerm_detection_mapper.dart';
import 'package:mi_app/core/services/risk_assessment_service.dart';
import 'package:mi_app/core/services/scene_narrator.dart';
import 'package:mi_app/core/services/walking_assist.dart';

Detection sample({int id = 14, double? distance}) => Detection(
  classId: id,
  label: detectionClassNames[id],
  confidence: .9,
  bbox: BoundingBox(left: .2, top: .1, right: .8, bottom: .95),
  distanceM: distance,
  depthStatus: distance == null ? null : 'calibrated',
);

void main() {
  Detection estimate(double distance, {int id = 14}) => Detection(
    classId: id,
    label: detectionClassNames[id],
    confidence: .9,
    bbox: BoundingBox(left: .2, top: .1, right: .8, bottom: .95),
    distanceRawM: distance,
    depthStatus: 'estimated',
  );

  test(
    'model estimates warn about nearby hazards without claiming calibration',
    () {
      final detection = estimate(1.83);
      expect(detection.distanceM, isNull);
      expect(detection.approximateDistanceM, 1.83);
      expect(Detection.fromJson(detection.toJson()).approximateDistanceM, 1.83);
      final hazard = CampusRiskEngine().assess(
        CampusTracker().update([detection], 1000).single,
      );
      expect(hazard.distanceIsEstimated, isTrue);
      expect(hazard.risk, 'high');
      expect(hazard.message, startsWith('Alto.'));
      expect(hazard.message, contains('2 metros estimados'));
      expect(hazard.detection.distanceM, isNull);
      expect(
        CampusRiskEngine()
            .assess(CampusTracker().update([estimate(.6)], 1000).single)
            .message,
        contains('menos de un metro estimado'),
      );
    },
  );

  test(
    'raw uncalibrated remote depth is never spoken as a metric estimate',
    () {
      final uncalibrated = Detection(
        classId: 14,
        label: detectionClassNames[14],
        confidence: .9,
        bbox: BoundingBox(left: .2, top: .1, right: .8, bottom: .95),
        distanceRawM: 1.5,
        depthStatus: 'uncalibrated',
      );
      expect(uncalibrated.approximateDistanceM, isNull);
      expect(
        CampusRiskEngine()
            .assess(CampusTracker().update([uncalibrated], 1000).single)
            .message,
        isNot(contains('metro')),
      );
      expect(
        () => Detection(
          classId: 14,
          label: detectionClassNames[14],
          confidence: .9,
          bbox: uncalibrated.bbox,
          distanceM: 1.5,
          depthStatus: 'estimated',
        ),
        throwsFormatException,
      );
    },
  );

  test('estimated depth survives the manual analysis mapping', () {
    final response = DetectionResponse(
      requestId: 'estimate',
      processingTimeMs: 10,
      imageWidth: 640,
      imageHeight: 640,
      detections: [estimate(1.83)],
    );
    final mapped = CermDetectionMapper().map(response).detections;
    expect(mapped.single.distanceM, isNull);
    expect(mapped.single.estimatedDistanceM, 1.83);
    final result = RiskAssessmentService().assess(mapped, source: 'local_onnx');
    expect(result.riskLevel, 'alto');
    expect(result.description, contains('2 metros estimados'));
  });

  test('estimated range never overrides clear nearby obstruction geometry', () {
    final hazard = CampusRiskEngine().assess(
      CampusTracker().update([estimate(8, id: 0)], 1000).single,
    );
    expect(hazard.risk, 'high');
    expect(hazard.message, contains('8 metros estimados'));
    final calibrated = CampusRiskEngine().assess(
      CampusTracker().update([sample(id: 0, distance: 8)], 1000).single,
    );
    expect(calibrated.risk, 'low');
  });

  test('voice prioritizes at most two hazards over contextual objects', () {
    final engine = CampusRiskEngine();
    final tracker = CampusTracker();
    final hazards = tracker
        .update([
          sample(id: 21, distance: .5),
          estimate(1.4),
          estimate(1.5, id: 5),
          estimate(1.7, id: 0),
        ], 1000)
        .map(engine.assess)
        .toList();
    final message = SceneNarrator().describe(hazards, 0)!;
    expect(message, isNot(contains('Extintor')));
    expect(message, startsWith('Alto.'));
    expect('Alto.'.allMatches(message), hasLength(1));
    expect(message, contains('Escalera'));
    expect(message, contains('Puerta de vidrio'));
  });

  test('irrelevant context changes do not repeat a stable hazard warning', () {
    final risk = CampusRiskEngine();
    final danger = risk.assess(TrackedHazard(estimate(1.8), distance: 1.8));
    final context = risk.assess(TrackedHazard(sample(id: 21)));
    final narrator = SceneNarrator();
    expect(narrator.describe([danger], 0), isNotNull);
    expect(narrator.describe([danger, context], 4000), isNull);
  });

  test('tracker does not smooth across estimated and calibrated scales', () {
    final tracker = CampusTracker();
    tracker.update([estimate(8)], 1000);
    final calibrated = tracker.update([sample(distance: 1.4)], 2000).single;
    expect(calibrated.distance, 1.4);
    expect(calibrated.distanceIsEstimated, isFalse);
  });

  test(
    'estimated approach is tracked and proximity escalation bypasses cooldown',
    () {
      final tracker = CampusTracker();
      final alerts = CampusAlertManager();
      final risk = CampusRiskEngine();
      TrackedHazard? hazard;
      for (final (time, distance) in [
        (1000, 3.8),
        (2000, 3.2),
        (3000, 2.6),
        (4000, 2.1),
      ]) {
        hazard = risk.assess(tracker.update([estimate(distance)], time).single);
      }
      expect(hazard!.trackId, 1);
      expect(hazard.distance, closeTo(2.9, .0001));
      expect(hazard.approaching, isTrue);
      expect(alerts.select([hazard], 4000), hasLength(1));
      final near = risk.assess(
        TrackedHazard(estimate(.65), trackId: 1, distance: .65),
      );
      expect(near.risk, 'critical');
      expect(alerts.select([near], 4500), hasLength(1));
      expect(alerts.select([near], 5000), isEmpty);
    },
  );

  test(
    'a new close estimate warns in the same frame despite distance smoothing',
    () {
      final tracker = CampusTracker();
      final engine = CampusRiskEngine();
      for (var time = 1000; time <= 5000; time += 1000) {
        tracker.update([estimate(3)], time);
      }
      final close = engine.assess(tracker.update([estimate(.6)], 6000).single);
      expect(close.distance, closeTo(.6, .0001));
      expect(close.risk, 'critical');
      expect(close.message, contains('menos de un metro estimado'));
      final high = engine.assess(tracker.update([estimate(1.6)], 7000).single);
      expect(high.distance, closeTo(1.6, .0001));
      expect(high.risk, 'high');
    },
  );

  test('all 22 classes have explicit priority translation and risk', () {
    expect(detectionClassNames.length, 22);
    expect(detectionClassNames[10], 'trash_can');
    expect(detectionClassNames.sublist(18), [
      'construction_barrier',
      'handrail',
      'cone',
      'fire_extinguisher',
    ]);
    for (var id = 0; id < 22; id++) {
      final h = CampusRiskEngine().assess(TrackedHazard(sample(id: id)));
      expect(h.message, isNotEmpty);
      expect(h.risk, isNotEmpty);
    }
    expect(() => sample(distance: double.nan), throwsFormatException);
  });
  test(
    'glass door precedes close contextual extinguisher and emits rounded calibrated distance',
    () {
      final risk = CampusRiskEngine();
      final door = risk.assess(
        TrackedHazard(sample(distance: 1.83), distance: 1.83),
      );
      final extinguisher = risk.assess(
        TrackedHazard(sample(id: 21, distance: .8), distance: .8),
      );
      expect(door.risk, 'high');
      expect(door.message, contains('al frente, a aproximadamente 2 metros'));
      expect(extinguisher.risk, 'low');
      expect(door.score, greaterThan(extinguisher.score));
      expect(
        risk.assess(TrackedHazard(sample())).message,
        isNot(contains('metro')),
      );
    },
  );
  test(
    'tracker preserves identity median approach and clears missing distances',
    () {
      final tracker = CampusTracker();
      TrackedHazard? h;
      for (var i = 0; i < 4; i++) {
        h = tracker.update([
          sample(distance: [3.8, 3.2, 2.6, 2.1][i]),
        ], i * 1000).single;
        expect(h.trackId, 1);
      }
      expect(h!.distance, closeTo(2.9, .0001));
      expect(h.approaching, isTrue);
      expect(tracker.update([sample()], 4000).single.distance, isNull);
      expect(() => tracker.update([], 4000), throwsFormatException);
      expect(tracker.update([sample()], 8001).single.trackId, 2);
    },
  );
  test(
    'cooldown permits escalation and at most one critical plus one secondary',
    () {
      final manager = CampusAlertManager(), risk = CampusRiskEngine();
      TrackedHazard h(double d, {int id = 14, int track = 1}) => risk.assess(
        TrackedHazard(
          sample(id: id, distance: d),
          trackId: track,
          distance: d,
        ),
      );
      expect(manager.select([h(3)], 0).length, 1);
      expect(manager.select([h(2.9)], 1000), isEmpty);
      expect(manager.select([h(1.8)], 2000).length, 1);
      final selected = manager.select([
        h(.8),
        h(.7, id: 5, track: 2),
        h(.6, id: 21, track: 3),
      ], 3000);
      expect(selected.length, 2);
      expect(selected.where((h) => h.risk == 'critical').length, 1);
    },
  );
  test('walking stop cancels delivery of an in-flight response', () async {
    final pending = Completer<(List<Detection>, DateTime)?>();
    var calls = 0, spoken = 0, cancelled = 0;
    final loop = WalkingAssistLoop(
      capture: () {
        calls++;
        return pending.future;
      },
      deliver: (_) async {
        spoken++;
      },
      cancel: () {
        cancelled++;
      },
      available: () => true,
    );
    loop.start();
    loop.start();
    expect(calls, 1);
    loop.stop();
    pending.complete(([sample()], DateTime.now()));
    await Future<void>.delayed(Duration.zero);
    expect(spoken, 0);
    expect(cancelled, 1);
    expect(loop.running, isFalse);
  });
}
