import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/models/semantic_segmentation.dart';
import 'package:mi_app/main.dart'
    show Detection, DetectionPainter, LiveDetectionPreview;
import 'package:mi_app/ui/semantic_segmentation_overlay.dart';

SemanticSegmentation asymmetricMask() => SemanticSegmentation(
  width: 8,
  height: 4,
  imageWidth: 400,
  imageHeight: 200,
  classIds: Uint8List.fromList([
    0,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    2,
    2,
    0,
    0,
    1,
    1,
    1,
    0,
    2,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
  ]),
  modelHash: 'a' * 64,
);

const acceptedPerson = Detection(
  label: 'person',
  confidence: .94,
  sourceSize: Size(400, 200),
  rect: Rect.fromLTWH(50, 0, 150, 150),
);

Future<Uint8List> renderPainter(CustomPainter painter, Size size) async {
  final recorder = ui.PictureRecorder();
  final canvas = Canvas(recorder);
  painter.paint(canvas, size);
  final picture = recorder.endRecording();
  final image = await picture.toImage(size.width.toInt(), size.height.toInt());
  final data = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
  final pixels = Uint8List.fromList(data!.buffer.asUint8List());
  image.dispose();
  picture.dispose();
  return pixels;
}

List<int> pixel(Uint8List bytes, int x, int y, {int width = 400}) =>
    bytes.sublist((y * width + x) * 4, (y * width + x) * 4 + 4);

void main() {
  test('geometry is cached by mask identity and validates labels locally', () {
    final mask = asymmetricMask();
    final geometry = SemanticSegmentationGeometry.forMask(mask);
    expect(
      identical(geometry, SemanticSegmentationGeometry.forMask(mask)),
      isTrue,
    );
    expect(
      geometry.hasClassPixelsInRect(
        1,
        acceptedPerson.rect,
        acceptedPerson.sourceSize,
      ),
      isTrue,
    );
    expect(
      geometry.hasClassPixelsInRect(
        1,
        const Rect.fromLTWH(250, 50, 100, 100),
        const Size(400, 200),
      ),
      isFalse,
    );
    expect(
      geometry.hasClassPixelsInRect(
        2,
        const Rect.fromLTWH(250, 50, 100, 100),
        const Size(400, 200),
      ),
      isTrue,
    );
    expect(
      geometry.hasClassPixelsInRect(
        4,
        acceptedPerson.rect,
        acceptedPerson.sourceSize,
      ),
      isFalse,
    );
  });

  testWidgets('semantic pixels preserve holes, transparency, and letterbox', (
    tester,
  ) async {
    final bytes = await tester.runAsync(
      () => renderPainter(
        SemanticSegmentationPainter(
          geometry: SemanticSegmentationGeometry.forMask(asymmetricMask()),
        ),
        const Size(400, 400),
      ),
    );
    expect(pixel(bytes!, 75, 125)[3], inInclusiveRange(40, 60));
    expect(pixel(bytes, 275, 175)[3], inInclusiveRange(40, 60));
    expect(pixel(bytes, 125, 175)[3], 0); // Hole inside the person's extent.
    expect(pixel(bytes, 175, 125)[3], 0); // Not a filled rectangle.
    expect(pixel(bytes, 75, 50)[3], 0); // Top letterbox.
    expect(pixel(bytes, 75, 350)[3], 0); // Bottom letterbox.
    expect(pixel(bytes, 75, 100)[3], greaterThan(100)); // Thin contour.
  });

  testWidgets('front camera mirrors the mask without moving the letterbox', (
    tester,
  ) async {
    final bytes = await tester.runAsync(
      () => renderPainter(
        SemanticSegmentationPainter(
          geometry: SemanticSegmentationGeometry.forMask(asymmetricMask()),
          mirrored: true,
        ),
        const Size(400, 400),
      ),
    );
    expect(pixel(bytes!, 325, 125)[3], inInclusiveRange(40, 60));
    expect(pixel(bytes, 75, 125)[3], 0);
    expect(pixel(bytes, 125, 175)[3], inInclusiveRange(40, 60));
    expect(pixel(bytes, 275, 175)[3], 0); // Mirrored hole.
    expect(pixel(bytes, 325, 50)[3], 0);
  });

  testWidgets('semantic labels never cause rectangle fill or corners', (
    tester,
  ) async {
    final bytes = await tester.runAsync(
      () => renderPainter(
        DetectionPainter(
          [acceptedPerson],
          segmentationMode: true,
          showBoxes: true,
          showLabels: false,
          showConfidence: false,
        ),
        const Size(400, 400),
      ),
    );
    expect(bytes!.every((value) => value == 0), isTrue);
  });

  testWidgets('model 1 never falls back to boxes when its mask is absent', (
    tester,
  ) async {
    const cameraKey = ValueKey('live-camera-semantic');
    Widget view({SemanticSegmentation? mask, bool showBoxes = true}) =>
        MaterialApp(
          home: LiveDetectionPreview(
            camera: const ColoredBox(key: cameraKey, color: Colors.black),
            detections: const [acceptedPerson],
            segmentationMode: true,
            segmentation: mask,
            showBoxes: showBoxes,
          ),
        );
    await tester.pumpWidget(view());
    final cameraElement = tester.element(find.byKey(cameraKey));
    expect(find.byKey(const Key('live-detection-overlay')), findsNothing);
    expect(find.byType(SemanticSegmentationOverlay), findsNothing);
    final mask = asymmetricMask();
    await tester.pumpWidget(view(mask: mask));
    expect(find.byType(SemanticSegmentationOverlay), findsOneWidget);
    final painter =
        tester
                .widget<CustomPaint>(
                  find.byKey(const Key('live-detection-overlay')),
                )
                .painter!
            as DetectionPainter;
    expect(painter.segmentationMode, isTrue);
    await tester.pumpWidget(view(mask: mask, showBoxes: false));
    expect(find.byType(SemanticSegmentationOverlay), findsNothing);
    // Capture expiry, mode reset, OCR, and error clear the caller's capture.
    await tester.pumpWidget(view());
    expect(find.byType(SemanticSegmentationOverlay), findsNothing);
    expect(find.byKey(const Key('live-detection-overlay')), findsNothing);
    expect(
      identical(cameraElement, tester.element(find.byKey(cameraKey))),
      isTrue,
    );
  });

  testWidgets('semantic labels keep the highest ranked overlapping label', (
    tester,
  ) async {
    const lowerConfidenceNeighbor = Detection(
      label: 'person',
      confidence: .61,
      sourceSize: Size(400, 200),
      rect: Rect.fromLTWH(60, 10, 150, 150),
    );
    final reference = await tester.runAsync(
      () => renderPainter(
        DetectionPainter([acceptedPerson], segmentationMode: true),
        const Size(400, 400),
      ),
    );
    final overlapping = await tester.runAsync(
      () => renderPainter(
        DetectionPainter([
          lowerConfidenceNeighbor,
          acceptedPerson,
        ], segmentationMode: true),
        const Size(400, 400),
      ),
    );
    expect(reference!.any((value) => value != 0), isTrue);
    // The lower-confidence detection is deliberately first in the input. Risk
    // and confidence order still select the same visible label as the reference.
    expect(overlapping, orderedEquals(reference));
    final boxMode = await tester.runAsync(
      () => renderPainter(
        DetectionPainter([
          lowerConfidenceNeighbor,
          acceptedPerson,
        ], showBoxes: false),
        const Size(400, 400),
      ),
    );
    expect(boxMode, isNot(orderedEquals(reference)));
  });

  testWidgets('labels require their own class pixels inside their detection', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        home: LiveDetectionPreview(
          camera: const ColoredBox(color: Colors.black),
          segmentationMode: true,
          segmentation: asymmetricMask(),
          detections: const [
            acceptedPerson,
            Detection(
              label: 'person',
              confidence: .9,
              sourceSize: Size(400, 200),
              rect: Rect.fromLTWH(250, 50, 100, 100),
            ),
            Detection(
              label: 'door',
              confidence: .9,
              sourceSize: Size(400, 200),
              rect: Rect.fromLTWH(50, 0, 150, 150),
            ),
          ],
        ),
      ),
    );
    final painter =
        tester
                .widget<CustomPaint>(
                  find.byKey(const Key('live-detection-overlay')),
                )
                .painter!
            as DetectionPainter;
    expect(painter.detections, [acceptedPerson]);
  });

  testWidgets('model 2 keeps boxes and ignores a previous semantic mask', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        home: LiveDetectionPreview(
          camera: const ColoredBox(color: Colors.black),
          detections: const [acceptedPerson],
          segmentation: asymmetricMask(),
        ),
      ),
    );
    expect(find.byType(SemanticSegmentationOverlay), findsNothing);
    final painter =
        tester
                .widget<CustomPaint>(
                  find.byKey(const Key('live-detection-overlay')),
                )
                .painter!
            as DetectionPainter;
    expect(painter.segmentationMode, isFalse);
    expect(painter.showBoxes, isTrue);
    expect(painter.detections, [acceptedPerson]);
  });
}
