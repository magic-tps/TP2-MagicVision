import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/services/walking_assist.dart';
import 'package:mi_app/core/models/detection_response.dart';

void main() {
  testWidgets(
    'a slow photograph keeps refreshing without delivering stale walking alerts',
    (tester) async {
      var captures = 0;
      var scenes = 0;
      final loop = WalkingAssistLoop(
        available: () => true,
        cancel: () {},
        deliver: (_) async {},
        onScene: (_, _) async {
          scenes++;
        },
        intervalMs: 200,
        maxAgeMs: 5000,
        keepCapturingWhenLate: () => true,
        capture: () async {
          captures++;
          return (
            <Detection>[],
            DateTime.now().subtract(const Duration(seconds: 6)),
          );
        },
      );
      addTearDown(loop.stop);
      loop.start();
      for (var i = 0; i < 7; i++) {
        await tester.pump(const Duration(milliseconds: 250));
      }
      expect(captures, greaterThan(3));
      expect(scenes, 0);
      expect(loop.running, isTrue);
      loop.stop();
    },
  );
}
