import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../core/models/semantic_segmentation.dart';
import 'detection_geometry.dart';

/// Colors distinguish the four semantic classes; they do not encode safe passage.
const semanticSegmentationColors = <Color>[
  Colors.transparent,
  Color(0xff65e8be), // Person.
  Color(0xff63b8ff), // Trash can.
  Color(0xffffbe60), // Stairs.
  Color(0xffc4a1ff), // Door.
];

int semanticClassIdForLabel(String label) => switch (label) {
  'person' => 1,
  'trash_can' => 2,
  'stairs' => 3,
  'door' => 4,
  _ => 0,
};

/// Paths are generated once for each immutable result, never from bounding boxes.
/// The weak cache lets labels and the paint layer share that work while a capture
/// is displayed, without retaining old captures after their lifecycle ends.
class SemanticSegmentationGeometry {
  SemanticSegmentationGeometry._(this.segmentation) {
    final width = segmentation.width;
    final height = segmentation.height;
    final pixels = segmentation.classIds;
    valid =
        width > 0 &&
        height > 0 &&
        segmentation.imageWidth > 0 &&
        segmentation.imageHeight > 0 &&
        pixels.length == width * height;
    if (!valid) return;
    for (var y = 0; y < height; y++) {
      var x = 0;
      while (x < width) {
        final classId = pixels[y * width + x];
        final start = x++;
        while (x < width && pixels[y * width + x] == classId) {
          x++;
        }
        if (classId < 1 || classId > 4) continue;
        hasPixels = true;
        final end = x;
        _runs[classId].add(_MaskRun(y, start, end));
        fillPaths[classId].addRect(
          Rect.fromLTRB(
            start.toDouble(),
            y.toDouble(),
            end.toDouble(),
            y + 1.0,
          ),
        );
        // A run starts and ends at a class boundary. Horizontal boundaries are
        // joined into runs as well, avoiding a separate path for every pixel.
        final contour = contourPaths[classId];
        contour
          ..moveTo(start.toDouble(), y.toDouble())
          ..lineTo(start.toDouble(), y + 1.0)
          ..moveTo(end.toDouble(), y.toDouble())
          ..lineTo(end.toDouble(), y + 1.0);
        for (final neighborY in [y - 1, y + 1]) {
          var edgeStart = -1;
          final edgeY = neighborY < y ? y.toDouble() : y + 1.0;
          for (var edgeX = start; edgeX <= end; edgeX++) {
            final boundary =
                edgeX < end &&
                (neighborY < 0 ||
                    neighborY >= height ||
                    pixels[neighborY * width + edgeX] != classId);
            if (boundary && edgeStart < 0) edgeStart = edgeX;
            if (!boundary && edgeStart >= 0) {
              contour
                ..moveTo(edgeStart.toDouble(), edgeY)
                ..lineTo(edgeX.toDouble(), edgeY);
              edgeStart = -1;
            }
          }
        }
      }
    }
  }

  static final _cache = Expando<SemanticSegmentationGeometry>();

  static SemanticSegmentationGeometry forMask(SemanticSegmentation mask) =>
      _cache[mask] ??= SemanticSegmentationGeometry._(mask);

  final SemanticSegmentation segmentation;
  final fillPaths = List<Path>.generate(5, (_) => Path());
  final contourPaths = List<Path>.generate(5, (_) => Path());
  final _runs = List<List<_MaskRun>>.generate(5, (_) => []);
  late final bool valid;
  bool hasPixels = false;

  /// Labels require pixels of their own class inside that accepted detection.
  /// A different object elsewhere in the frame cannot validate this label.
  bool hasClassPixelsInRect(int classId, Rect imageRect, Size imageSize) {
    if (!valid || classId < 1 || classId > 4 || imageSize.isEmpty) return false;
    final left = imageRect.left / imageSize.width * segmentation.width;
    final right = imageRect.right / imageSize.width * segmentation.width;
    final top = imageRect.top / imageSize.height * segmentation.height;
    final bottom = imageRect.bottom / imageSize.height * segmentation.height;
    if (![left, right, top, bottom].every((value) => value.isFinite)) {
      return false;
    }
    return _runs[classId].any(
      (run) =>
          run.y + 1 > top &&
          run.y < bottom &&
          run.end > left &&
          run.start < right,
    );
  }
}

class _MaskRun {
  const _MaskRun(this.y, this.start, this.end);
  final int y, start, end;
}

class SemanticSegmentationOverlay extends StatelessWidget {
  const SemanticSegmentationOverlay({
    super.key,
    required this.segmentation,
    this.mirrored = false,
  });

  final SemanticSegmentation segmentation;
  final bool mirrored;

  @override
  Widget build(BuildContext context) => CustomPaint(
    painter: SemanticSegmentationPainter(
      geometry: SemanticSegmentationGeometry.forMask(segmentation),
      mirrored: mirrored,
    ),
  );
}

class SemanticSegmentationPainter extends CustomPainter {
  SemanticSegmentationPainter({required this.geometry, this.mirrored = false});

  final SemanticSegmentationGeometry geometry;
  final bool mirrored;

  @override
  void paint(Canvas canvas, Size size) {
    if (!geometry.valid || !geometry.hasPixels || size.isEmpty) return;
    final mask = geometry.segmentation;
    final source = Size(
      mask.imageWidth.toDouble(),
      mask.imageHeight.toDouble(),
    );
    final frame = detectionPreviewRect(Offset.zero & source, source, size);
    final scaleX = frame.width / mask.width;
    final scaleY = frame.height / mask.height;
    canvas.save();
    canvas.clipRect(Offset.zero & size);
    canvas.translate(frame.left, frame.top);
    canvas.scale(scaleX, scaleY);
    if (mirrored) {
      canvas.translate(mask.width.toDouble(), 0);
      canvas.scale(-1, 1);
    }
    for (var classId = 1; classId <= 4; classId++) {
      final color = semanticSegmentationColors[classId];
      canvas.drawPath(
        geometry.fillPaths[classId],
        Paint()
          ..isAntiAlias = false
          ..style = PaintingStyle.fill
          ..color = color.withValues(alpha: .19),
      );
      canvas.drawPath(
        geometry.contourPaths[classId],
        Paint()
          ..isAntiAlias = true
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.2 / math.max(scaleX, scaleY)
          ..color = color.withValues(alpha: .88),
      );
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant SemanticSegmentationPainter oldDelegate) =>
      !identical(oldDelegate.geometry, geometry) ||
      oldDelegate.mirrored != mirrored;
}
