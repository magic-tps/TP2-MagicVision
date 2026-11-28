import 'dart:math' as math;
import 'package:flutter/painting.dart';

/// Coordinates are already unletterboxed and EXIF-oriented by the inference pipeline.
/// Apply only the presentation transform shared with the displayed capture.
Rect detectionPreviewRect(
  Rect rect,
  Size source,
  Size viewport, {
  BoxFit fit = BoxFit.contain,
  bool mirrored = false,
  int quarterTurns = 0,
}) {
  if (source.isEmpty || viewport.isEmpty) return Rect.zero;
  final turns = quarterTurns % 4;
  Offset rotate(Offset p) => switch (turns) {
    1 => Offset(source.height - p.dy, p.dx),
    2 => Offset(source.width - p.dx, source.height - p.dy),
    3 => Offset(p.dy, source.width - p.dx),
    _ => p,
  };
  final dimensions = turns.isOdd ? Size(source.height, source.width) : source;
  final points = [
    rotate(rect.topLeft),
    rotate(rect.topRight),
    rotate(rect.bottomLeft),
    rotate(rect.bottomRight),
  ].map((p) => mirrored ? Offset(dimensions.width - p.dx, p.dy) : p).toList();
  final scale = fit == BoxFit.cover
      ? math.max(
          viewport.width / dimensions.width,
          viewport.height / dimensions.height,
        )
      : math.min(
          viewport.width / dimensions.width,
          viewport.height / dimensions.height,
        );
  final dx = (viewport.width - dimensions.width * scale) / 2;
  final dy = (viewport.height - dimensions.height * scale) / 2;
  return Rect.fromLTRB(
    points.map((p) => p.dx).reduce(math.min) * scale + dx,
    points.map((p) => p.dy).reduce(math.min) * scale + dy,
    points.map((p) => p.dx).reduce(math.max) * scale + dx,
    points.map((p) => p.dy).reduce(math.max) * scale + dy,
  );
}

String detectionVisualLabel(
  String name,
  double confidence, {
  bool showName = true,
  bool showConfidence = true,
}) => [
  if (showName) name,
  if (showConfidence) '${(confidence * 100).toStringAsFixed(1)} %',
].join(' ');
