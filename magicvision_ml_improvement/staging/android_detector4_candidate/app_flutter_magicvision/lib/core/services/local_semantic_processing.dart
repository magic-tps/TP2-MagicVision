import 'dart:math' as math;
import 'dart:typed_data';
import '../config/semantic_model_config.dart';
import '../models/semantic_segmentation.dart';
import 'inference_exception.dart';
import 'local_yolo_processing.dart';
import 'rgb_bilinear_resize.dart';

/// Bilinear align_corners=false; spatial logits are reconstructed before sigmoid.
Float32List _resizeLogitPlane(Float32List values, int offset) {
  const input = 80, output = 640;
  final horizontal = Float32List(input * output);
  for (var y = 0; y < input; y++) {
    for (var x = 0; x < output; x++) {
      final source = (x + .5) * input / output - .5;
      final first = source.floor();
      final weight = source - first;
      final x0 = first.clamp(0, input - 1);
      final x1 = (first + 1).clamp(0, input - 1);
      horizontal[y * output + x] =
          values[offset + y * input + x0] * (1 - weight) +
          values[offset + y * input + x1] * weight;
    }
  }
  final restored = Float32List(output * output);
  for (var y = 0; y < output; y++) {
    final source = (y + .5) * input / output - .5;
    final first = source.floor();
    final weight = source - first;
    final y0 = first.clamp(0, input - 1);
    final y1 = (first + 1).clamp(0, input - 1);
    for (var x = 0; x < output; x++) {
      restored[y * output + x] =
          horizontal[y0 * output + x] * (1 - weight) +
          horizontal[y1 * output + x] * weight;
    }
  }
  return restored;
}

SemanticSegmentation decodeLocalSemantic(
  (Uint8List, LocalTensorImage, SemanticModelConfig) arguments,
) {
  final (bytes, image, config) = arguments;
  if (bytes.lengthInBytes != config.outputBytes ||
      image.width < 1 ||
      image.height < 1 ||
      image.width > 1280 ||
      image.height > 1280 ||
      !image.gain.isFinite ||
      image.gain <= 0) {
    throw const InferenceException(
      'unexpected_tensor',
      'Tensor semantico incompatible',
    );
  }
  final gain = math.min(640 / image.width, 640 / image.height);
  final width = roundResizeDimension(image.width * gain);
  final height = roundResizeDimension(image.height * gain);
  final left = roundResizeDimension((640 - width) / 2 - .1);
  final top = roundResizeDimension((640 - height) / 2 - .1);
  if ((image.gain - gain).abs() > 1e-9 ||
      image.padLeft != left ||
      image.padTop != top ||
      width < 1 ||
      height < 1 ||
      left + width > 640 ||
      top + height > 640) {
    throw const InferenceException(
      'unexpected_tensor',
      'Referencia de mascara incompatible',
    );
  }
  final data = ByteData.sublistView(bytes);
  final logits = Float32List(4 * 80 * 80);
  for (var index = 0; index < logits.length; index++) {
    final value = data.getFloat32(index * 4, Endian.little);
    if (!value.isFinite) {
      throw const InferenceException(
        'unexpected_tensor',
        'Logits semanticos no finitos',
      );
    }
    logits[index] = value;
  }
  final planes = List.generate(
    4,
    (channel) => _resizeLogitPlane(logits, channel * 80 * 80),
  );
  final pixels = Uint8List(width * height);
  final rounded = Float32List(1);
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      final index = (top + y) * 640 + left + x;
      var best = -1.0, encoded = 0;
      for (var channel = 0; channel < 4; channel++) {
        final logit = planes[channel][index];
        final exponential = math.exp(-logit.abs());
        rounded[0] = logit >= 0
            ? 1 / (1 + exponential)
            : exponential / (1 + exponential);
        final probability = rounded[0];
        if (probability >= config.thresholds[channel] && probability > best) {
          best = probability;
          encoded = channel + 1;
        }
      }
      pixels[y * width + x] = encoded;
    }
  }
  return SemanticSegmentation(
    width: width,
    height: height,
    imageWidth: image.width,
    imageHeight: image.height,
    classIds: pixels,
    modelHash: config.modelHash,
  );
}
