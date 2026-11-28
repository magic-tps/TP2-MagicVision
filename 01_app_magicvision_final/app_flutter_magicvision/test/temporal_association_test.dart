import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/services/walking_assist.dart';

Detection object(double center, {int classId = 10, double? distance}) =>
    Detection(
      classId: classId,
      label: detectionClassNames[classId],
      confidence: .85,
      bbox: BoundingBox(
        left: center - .1,
        top: .3,
        right: center + .1,
        bottom: .8,
      ),
      distanceRawM: distance,
      depthStatus: distance == null ? null : 'estimated',
    );

void main() {
  test(
    'production keeps original association until motion passes release gates',
    () {
      final actual = CampusTracker(),
          baseline = CampusTracker(useMotionPrediction: false);
      for (final (time, center) in [(0, .2), (1000, .3), (2000, .42)]) {
        expect(
          actual.update([object(center)], time).single.trackId,
          baseline.update([object(center)], time).single.trackId,
        );
      }
    },
  );
  test(
    'observed motion preserves ID when last-box overlap falls below gate',
    () {
      final current = CampusTracker(useMotionPrediction: true),
          baseline = CampusTracker(useMotionPrediction: false);
      final actualIds = <int?>[], oldIds = <int?>[];
      for (final (time, center) in [
        (0, .2),
        (1000, .3),
        (2000, .42),
        (3000, .55),
      ]) {
        actualIds.add(current.update([object(center)], time).single.trackId);
        oldIds.add(baseline.update([object(center)], time).single.trackId);
      }
      expect(actualIds.toSet(), {1});
      expect(oldIds.toSet().length, greaterThan(1));
    },
  );

  test(
    'crossing same-class objects retain identities despite reverse input order',
    () {
      final tracker = CampusTracker(useMotionPrediction: true);
      int? aId, bId;
      for (var i = 0; i < 5; i++) {
        final a = object(.2 + .08 * i), b = object(.8 - .08 * i);
        final reverse = i.isOdd;
        final scene = tracker.update(reverse ? [b, a] : [a, b], i * 1000);
        final aTrack = scene[reverse ? 1 : 0], bTrack = scene[reverse ? 0 : 1];
        aId ??= aTrack.trackId;
        bId ??= bTrack.trackId;
        expect(aTrack.trackId, aId);
        expect(bTrack.trackId, bId);
        expect(aTrack.detection, same(a));
        expect(bTrack.detection, same(b));
      }
      expect(aId, isNot(bId));
    },
  );

  test(
    'predictions never emit missing objects or reuse another semantic class',
    () {
      final tracker = CampusTracker(useMotionPrediction: true);
      tracker.update([object(.2)], 0);
      tracker.update([object(.3)], 1000);
      expect(tracker.update([], 2000), isEmpty);
      final different = tracker.update([object(.4, classId: 7)], 2500).single;
      expect(different.trackId, isNot(1));
      expect(different.detection.classId, 7);
      expect(tracker.update([], 6000), isEmpty);
      expect(tracker.tracks, isEmpty);
      expect(tracker.update([object(.4)], 7000).single.trackId, isNot(1));
    },
  );

  test('long gaps and camera jumps do not extrapolate distant tracks', () {
    final tracker = CampusTracker(useMotionPrediction: true);
    tracker.update([object(.2)], 0);
    tracker.update([object(.3)], 1000);
    final afterGap = tracker.update([object(.5)], 3000).single;
    expect(afterGap.trackId, isNot(1));
    final afterJump = tracker.update([object(.85)], 4000).single;
    expect(afterJump.trackId, isNot(afterGap.trackId));
  });

  test(
    'motion association keeps current boxes confidences and unavailable ranges',
    () {
      final tracker = CampusTracker(useMotionPrediction: true);
      tracker.update([object(.2, distance: 3)], 0);
      tracker.update([object(.3, distance: 2)], 1000);
      final observation = object(.42);
      final result = tracker.update([observation], 2000).single;
      expect(result.detection, same(observation));
      expect(result.trackId, 1);
      expect(result.distance, isNull);
      expect(result.approaching, isFalse);
    },
  );
}
