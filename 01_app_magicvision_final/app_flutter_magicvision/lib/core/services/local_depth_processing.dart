import 'dart:math' as math;
import 'dart:typed_data';
import '../models/detection_response.dart';
import 'inference_exception.dart';
import 'local_yolo_processing.dart';
import 'walking_assist.dart' show campusPolicy;

/// Both graphs receive the exact same letterboxed tensor. Crop ROIs in that
/// coordinate system; padding must never be interpreted as scene depth.
List<Detection> fuseLocalDepth(
  (List<Detection>, Uint8List, LocalTensorImage) arguments, {
  bool allowModelEstimates = false,
}) {
  final (detections, bytes, image) = arguments;
  if (bytes.length != 640 * 640 * 4) {
    throw const InferenceException(
      'unexpected_tensor',
      'Mapa Depth incompatible',
    );
  }
  final data = ByteData.sublistView(bytes);
  double quantile(List<double> values, double fraction) {
    final position = (values.length - 1) * fraction;
    final lo = position.floor(), hi = position.ceil();
    return values[lo] + (values[hi] - values[lo]) * (position - lo);
  }

  return detections.map((d) {
    final policy = campusPolicy['roi'] as Map;
    final kind = d.label == 'stairs'
        ? 'stairs'
        : ['door', 'glass_door'].contains(d.label)
        ? 'door'
        : (campusPolicy['ground_classes'] as List).contains(d.label)
        ? 'ground'
        : 'default';
    final roi = (policy[kind] as List).cast<num>();
    final b = d.bbox;
    int x(double fraction) =>
        (image.padLeft +
                (b.left + (b.right - b.left) * fraction) *
                    image.width *
                    image.gain)
            .round()
            .clamp(
              image.padLeft,
              math.min(640, image.padLeft + (image.width * image.gain).round()),
            );
    int y(double fraction) =>
        (image.padTop +
                (b.top + (b.bottom - b.top) * fraction) *
                    image.height *
                    image.gain)
            .round()
            .clamp(
              image.padTop,
              math.min(640, image.padTop + (image.height * image.gain).round()),
            );
    final left = x(roi[0].toDouble()), top = y(roi[1].toDouble());
    final right = x(roi[2].toDouble()), bottom = y(roi[3].toDouble());
    final values = <double>[];
    // A bounded sample avoids sorting tens of thousands of pixels per object.
    // Samples still cover the complete ROI, including near ground surfaces.
    final area = (right - left) * (bottom - top);
    final stride = math.max(1, math.sqrt(area / 4096).ceil());
    var count = 0;
    for (var row = top; row < bottom; row += stride) {
      for (var col = left; col < right; col += stride) {
        count++;
        final v = data.getFloat32((row * 640 + col) * 4, Endian.little);
        if (v.isFinite && v >= .02 && v <= 150) values.add(v);
      }
    }
    double? raw;
    if (values.length >= 8 && count > 0 && values.length / count >= .5) {
      values.sort();
      final low = quantile(values, .05), high = quantile(values, .95);
      final trimmed = values.where((v) => v >= low && v <= high).toList();
      raw = quantile(trimmed, .25);
    }
    return Detection(
      classId: d.classId,
      label: d.label,
      confidence: d.confidence,
      bbox: d.bbox,
      distanceRawM: raw,
      // The bundled checkpoint applies its pretrained global metric scale.
      // This is an estimate; distanceM stays reserved for camera calibration.
      depthStatus: raw == null
          ? 'invalid_roi'
          : allowModelEstimates
          ? 'estimated'
          : 'uncalibrated',
    );
  }).toList();
}
