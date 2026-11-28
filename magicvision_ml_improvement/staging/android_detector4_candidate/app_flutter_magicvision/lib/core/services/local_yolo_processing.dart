import 'dart:math' as math;
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import '../config/local_model_config.dart';
import '../models/detection_response.dart';
import 'inference_exception.dart';
import 'rgb_bilinear_resize.dart';

class LocalTensorImage {
  const LocalTensorImage(
    this.tensorBytes,
    this.width,
    this.height,
    this.gain,
    this.padLeft,
    this.padTop,
  );
  final Uint8List tensorBytes;
  final int width, height, padLeft, padTop;
  final double gain;
}

LocalTensorImage prepareLocalTensor((Uint8List, LocalModelConfig) arguments) {
  final (bytes, config) = arguments;
  img.Image? decoded;
  try {
    decoded = img.decodeImage(bytes);
  } catch (_) {
    throw const InferenceException('invalid_frame', 'Imagen local invalida');
  }
  if (decoded == null || decoded.width > 1280 || decoded.height > 1280) {
    throw const InferenceException('invalid_frame', 'Imagen local invalida');
  }
  return prepareLocalTensorFromImage(img.bakeOrientation(decoded), config);
}

/// Shares the decoded, oriented pixels with image preparation. Camera frames
/// need one JPEG decode, rather than encoding and decoding an intermediate JPEG.
LocalTensorImage prepareLocalTensorFromImage(
  img.Image decoded,
  LocalModelConfig config,
) {
  final image =
      decoded.format == img.Format.uint8 &&
          decoded.numChannels == 3 &&
          !decoded.hasPalette
      ? decoded
      : decoded.convert(format: img.Format.uint8, numChannels: 3);
  final gain = math.min(
    config.width / image.width,
    config.height / image.height,
  );
  final resizedWidth = roundResizeDimension(image.width * gain);
  final resizedHeight = roundResizeDimension(image.height * gain);
  if (resizedWidth < 1 || resizedHeight < 1) {
    throw const InferenceException(
      'invalid_frame',
      'Proporcion de imagen incompatible',
    );
  }
  final left = roundResizeDimension((config.width - resizedWidth) / 2 - .1);
  final top = roundResizeDimension((config.height - resizedHeight) / 2 - .1);
  final plane = config.width * config.height;
  final tensor = Float32List(plane * 3)..fillRange(0, plane * 3, 114 / 255);
  final pixels = resizeRgbBilinear(
    image,
    resizedWidth,
    resizedHeight,
  ).toUint8List();
  for (var y = 0; y < resizedHeight; y++) {
    for (var x = 0; x < resizedWidth; x++) {
      final source = (y * resizedWidth + x) * 3;
      final target = (y + top) * config.width + x + left;
      tensor[target] = pixels[source] / 255;
      tensor[plane + target] = pixels[source + 1] / 255;
      tensor[2 * plane + target] = pixels[source + 2] / 255;
    }
  }
  // Android/Windows are little-endian. Retain the channel contract explicitly
  // for any future platform with a different native byte order.
  if (Endian.host != Endian.little) {
    final bytes = ByteData(tensor.lengthInBytes);
    for (var index = 0; index < tensor.length; index++) {
      bytes.setFloat32(index * 4, tensor[index], Endian.little);
    }
    return LocalTensorImage(
      bytes.buffer.asUint8List(),
      image.width,
      image.height,
      gain,
      left,
      top,
    );
  }
  return LocalTensorImage(
    tensor.buffer.asUint8List(),
    image.width,
    image.height,
    gain,
    left,
    top,
  );
}

List<Detection> decodeLocalDetections(
  (Uint8List, LocalTensorImage, LocalModelConfig) arguments,
) {
  final (bytes, image, config) = arguments;
  final rows = config.outputShape[1];
  if (bytes.length != rows * 6 * 4) {
    throw const InferenceException(
      'unexpected_tensor',
      'Tensor de salida incompatible',
    );
  }
  final data = ByteData.sublistView(bytes);
  final thresholdBytes = ByteData(4)
    ..setFloat32(0, config.confidence, Endian.little);
  final threshold = thresholdBytes.getFloat32(0, Endian.little);
  final detections = <Detection>[];
  for (var row = 0; row < rows; row++) {
    final values = List.generate(
      6,
      (i) => data.getFloat32((row * 6 + i) * 4, Endian.little),
    );
    if (values.any((v) => !v.isFinite)) continue;
    final [x1, y1, x2, y2, score, classValue] = values;
    if (score <= threshold ||
        score > 1 ||
        classValue != classValue.roundToDouble() ||
        classValue < 0 ||
        classValue >= config.labels.length ||
        x2 <= x1 ||
        y2 <= y1) {
      continue;
    }
    final left = ((x1 - image.padLeft) / image.gain / image.width)
        .clamp(0.0, 1.0)
        .toDouble();
    final top = ((y1 - image.padTop) / image.gain / image.height)
        .clamp(0.0, 1.0)
        .toDouble();
    final right = ((x2 - image.padLeft) / image.gain / image.width)
        .clamp(0.0, 1.0)
        .toDouble();
    final bottom = ((y2 - image.padTop) / image.gain / image.height)
        .clamp(0.0, 1.0)
        .toDouble();
    if (right <= left || bottom <= top) continue;
    final modelId = classValue.toInt();
    final id = config.canonicalIdForModel(modelId);
    detections.add(
      Detection(
        classId: id,
        label: config.canonicalLabelForModel(modelId),
        confidence: score,
        bbox: BoundingBox(left: left, top: top, right: right, bottom: bottom),
      ),
    );
  }
  detections.sort((a, b) => b.confidence.compareTo(a.confidence));
  // The inspected one-to-one graph already selects detections. Applying NMS
  // here would change the checkpoint's predictions, including overlapping people.
  return detections.take(config.maxDetections).toList();
}
