import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/ui/live_semantic_camera.dart';
import 'package:mi_app/core/services/detection_policy.dart';
import 'package:mi_app/core/services/scene_narrator.dart';
import 'package:mi_app/core/services/speech_session.dart';
import 'package:mi_app/core/services/walking_warnings.dart';
import 'package:mi_app/core/services/walking_assist.dart';

Map<String, dynamic> movingFrame(int col, {int ageMs = 0}) {
  final ids = Uint8List(12 * 8);
  for (var y = 2; y < 6; y++) {
    for (var x = col; x < col + 3; x++) {
      ids[y * 12 + x] = 1;
    }
  }
  return {
    'width': 12,
    'height': 8,
    'aspect': 1.5,
    'ids': ids,
    'confidence': Uint8List.fromList(List.filled(ids.length, 204)),
    'captured_ms': DateTime.now().millisecondsSinceEpoch - ageMs,
  };
}

void main() {
  for (final (id, label) in [
    (3, 'Escalera'),
    (2, 'Tacho de basura'),
    (1, 'Persona'),
  ]) {
    testWidgets(
      'first 78% live $label warns while a routine message is playing',
      (tester) async {
        final events = StreamController<dynamic>.broadcast(sync: true);
        final alerts = WalkingWarnings(liveMaxAge: LiveSemanticFrame.maxAge);
        final narrator = SceneNarrator();
        final spoken = <String>[];
        final routineDone = Completer<void>();
        late final SpeechSession voice;
        voice = SpeechSession(
          cancelInput: () async {},
          stopOutput: () async {
            routineDone.complete();
            voice.notifyStopped();
          },
          speakOutput: (text) async {
            spoken.add(text);
            if (text == 'Descripción') await routineDone.future;
          },
        );
        unawaited(voice.speak('Descripción'));
        await tester.pumpWidget(
          MaterialApp(
            home: LiveSemanticCamera(
              camera: const SizedBox(),
              source: 'internal',
              frames: events.stream,
              excluded: const {},
              builder: (camera, frame) => camera,
              onFrame: (frame) {
                final scene = frame.walkingHazards(DetectionPolicy());
                alerts.observe(
                  scene,
                  frame.capturedAt,
                  live: true,
                  isCurrent: () => true,
                  speak: (selected, current) => voice.speak(
                    narrator.describe(
                      scene,
                      0,
                      urgent: true,
                      alerts: selected,
                    )!,
                    isCurrent: current,
                  ),
                );
              },
            ),
          ),
        );
        final event = movingFrame(5);
        final ids = event['ids'] as Uint8List;
        for (var i = 0; i < ids.length; i++) {
          if (ids[i] > 0) ids[i] = id;
        }
        event['confidence'] = Uint8List.fromList(List.filled(ids.length, 199));
        final captured = DateTime.now().millisecondsSinceEpoch;
        events.add({...event, 'captured_ms': captured - 100});
        await tester.pump(); // No photo, depth result or timer advance.
        expect(spoken, ['Descripción', 'Alto. $label al frente.']);
        events.add({...event, 'captured_ms': captured - 50});
        await tester.pump();
        expect(spoken, hasLength(2));
        await tester.pumpWidget(const SizedBox());
        await events.close();
      },
    );
  }

  test(
    'stale warnings expire during speech replacement and failed speech can retry',
    () async {
      var now = DateTime.utc(2026);
      final warnings = WalkingWarnings(
        liveMaxAge: LiveSemanticFrame.maxAge,
        clock: () => now,
      );
      final frame = LiveSemanticFrame.fromEvent(movingFrame(5), {});
      final scene = frame.walkingHazards(DetectionPolicy());
      expect(
        frame.walkingHazards(DetectionPolicy(thresholds: {'person': .85})),
        isEmpty,
      );
      final stopped = Completer<void>();
      final spoken = <String>[];
      Future<bool> speak(
        List<TrackedHazard> selected,
        bool Function() current,
      ) async {
        await stopped.future;
        if (!current()) return false;
        spoken.add(selected.single.message);
        return true;
      }

      void observe(
        List<TrackedHazard> objects, {
        bool live = true,
        DateTime? at,
      }) => warnings.observe(
        objects,
        at ?? now,
        live: live,
        isCurrent: () => true,
        speak: speak,
      );
      observe(scene);
      now = now.add(const Duration(milliseconds: 501));
      stopped.complete();
      await Future<void>.delayed(Duration.zero);
      expect(spoken, isEmpty);
      observe(scene);
      await Future<void>.delayed(Duration.zero);
      expect(spoken, ['Alto. Persona al frente.']);
      final oldPhoto = now;
      now = now.add(const Duration(milliseconds: 100));
      observe([]);
      now = now.add(const Duration(milliseconds: 1100));
      observe([]);
      observe(scene, live: false, at: oldPhoto);
      await Future<void>.delayed(Duration.zero);
      expect(spoken, hasLength(1));
      now = now.add(const Duration(milliseconds: 50));
      observe(scene);
      await Future<void>.delayed(Duration.zero);
      expect(spoken, hasLength(2));
    },
  );

  test(
    'a moving silhouette and its label use the new pixels on each frame',
    () {
      final a = LiveSemanticFrame.fromEvent(movingFrame(1), {});
      final b = LiveSemanticFrame.fromEvent(movingFrame(7), {});
      expect(a.regions.single.rect.right, lessThan(b.regions.single.rect.left));
      expect(b.regions.single.confidence, closeTo(.8, .001));
      expect(b.mask.classIds[2 * 12 + 1], 0);
      expect(b.mask.classIds[2 * 12 + 7], 1);
      final hidden = LiveSemanticFrame.fromEvent(movingFrame(7), {0});
      expect(hidden.regions, isEmpty);
      expect(hidden.mask.classIds.every((p) => p == 0), isTrue);
    },
  );

  testWidgets(
    'video keeps running through motion, expiry, pause and camera changes',
    (tester) async {
      final events = StreamController<dynamic>.broadcast(sync: true);
      addTearDown(events.close);
      const cameraKey = Key('live-camera');
      LiveSemanticFrame? rendered;
      Widget build(String? source) => MaterialApp(
        home: LiveSemanticCamera(
          frames: events.stream,
          source: source,
          excluded: const {},
          camera: const ColoredBox(key: cameraKey, color: Colors.black),
          builder: (camera, frame) {
            rendered = frame;
            return camera;
          },
        ),
      );
      await tester.pumpWidget(build('internal'));
      final camera = tester.element(find.byKey(cameraKey));
      events.add(movingFrame(1));
      await tester.pump();
      final first = rendered!;
      events.add(movingFrame(7));
      await tester.pump();
      expect(
        rendered!.regions.single.rect.left,
        greaterThan(first.regions.single.rect.right),
      );
      await tester.pump(const Duration(milliseconds: 501));
      expect(rendered, isNull);
      events.add(movingFrame(1, ageMs: 1100));
      await tester.pump();
      expect(rendered, isNull);
      events.add(movingFrame(4));
      await tester.pump();
      await tester.pumpWidget(build('usb'));
      expect(rendered, isNull);
      events.add(movingFrame(3));
      await tester.pump();
      expect(rendered, isNotNull);
      await tester.pumpWidget(build(null));
      events.add(movingFrame(7));
      await tester.pump();
      expect(rendered, isNull);
      expect(tester.element(find.byKey(cameraKey)), same(camera));
    },
  );
}
