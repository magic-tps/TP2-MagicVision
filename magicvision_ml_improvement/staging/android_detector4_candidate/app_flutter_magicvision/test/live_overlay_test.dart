import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/main.dart'
    show Detection, DetectionPainter, LiveDetectionPreview;

void main() {
  testWidgets(
    'boxes and confidence overlay a camera that stays mounted between results',
    (tester) async {
      const videoKey = ValueKey('moving-camera');
      final result = Detection(
        label: 'person',
        confidence: .932,
        sourceSize: const Size(480, 640),
        rect: const Rect.fromLTWH(100, 100, 200, 400),
      );
      Widget view(List<Detection> detections, {bool visible = true}) =>
          MaterialApp(
            home: LiveDetectionPreview(
              camera: const ColoredBox(key: videoKey, color: Colors.black),
              detections: detections,
              showBoxes: visible,
              showLabels: visible,
              showConfidence: visible,
            ),
          );
      await tester.pumpWidget(view([]));
      final video = tester.element(find.byKey(videoKey));
      await tester.pumpWidget(view([result]));
      final overlay = tester.widget<CustomPaint>(
        find.byKey(const Key('live-detection-overlay')),
      );
      final painter = overlay.painter! as DetectionPainter;
      expect(painter.fit, BoxFit.contain);
      expect(
        painter.showBoxes && painter.showConfidence && painter.showLabels,
        isTrue,
      );
      expect(painter.detections.single.confidence, .932);
      expect(identical(video, tester.element(find.byKey(videoKey))), isTrue);
      await tester.pumpWidget(view([result], visible: false));
      expect(find.byKey(const Key('live-detection-overlay')), findsNothing);
      expect(identical(video, tester.element(find.byKey(videoKey))), isTrue);
      await tester.pumpWidget(view([]));
      expect(identical(video, tester.element(find.byKey(videoKey))), isTrue);
    },
  );
}
