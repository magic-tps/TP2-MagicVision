import 'dart:math' as math;
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as img;
import 'package:mi_app/core/config/inference_image_config.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/services/inference_exception.dart';
import 'local_yolo_processing.dart';
import 'package:mi_app/camera/camera_pixel_frame.dart';
import 'package:mi_app/core/services/camera_pixel_decoder.dart';
import 'package:mi_app/core/services/perception_quality.dart';

class PreparedInferenceImage {
  const PreparedInferenceImage(
    this.bytes,
    this.originalWidth,
    this.originalHeight,
    this.width,
    this.height, {
    this.exifOrientation = 1,
    this.localTensor,
    this.decodeMs = 0,
    this.tensorPreprocessMs = 0,
    this.quality,
    this.captureEncoding = 'jpeg',
  });
  final Uint8List bytes;
  final int originalWidth, originalHeight, width, height;
  final int exifOrientation;
  final LocalTensorImage? localTensor;
  final double decodeMs, tensorPreprocessMs;
  final PerceptionQuality? quality;
  final String captureEncoding;
  // originalWidth/Height retain the existing oriented-coordinate convention.
  int get encodedOriginalWidth => exifOrientation >= 5 && exifOrientation <= 8
      ? originalHeight
      : originalWidth;
  int get encodedOriginalHeight => exifOrientation >= 5 && exifOrientation <= 8
      ? originalWidth
      : originalHeight;
}

class InferenceImageProcessor {
  const InferenceImageProcessor(this.config);
  final InferenceImageConfig config;
  Future<PreparedInferenceImage> prepare(
    Uint8List bytes, {
    LocalModelConfig? localModel,
  }) {
    config.validate();
    return compute(_prepare, (bytes, config, localModel));
  }

  Future<PreparedInferenceImage> preparePixels(
    CameraPixelFrame frame, {
    required LocalModelConfig localModel,
  }) {
    config.validate();
    return compute(_preparePixels, (frame, config, localModel));
  }
}

PreparedInferenceImage _preparePixels(
  (CameraPixelFrame, InferenceImageConfig, LocalModelConfig) input,
) {
  final (frame, config, model) = input;
  final watch = Stopwatch()..start();
  final oriented = decodeCameraPixels(frame);
  watch.stop();
  return _prepareOriented(
    oriented,
    config,
    model,
    decodeMs: watch.elapsedMicroseconds / 1000,
    encoding: frame.format.name,
  );
}

PreparedInferenceImage _prepare(
  (Uint8List, InferenceImageConfig, LocalModelConfig?) input,
) {
  final (bytes, config, localModel) = input;
  if (bytes.isEmpty) {
    throw const InferenceException('empty_image', 'Imagen vacia');
  }
  img.Image? decoded;
  final decodeWatch = Stopwatch()..start();
  var exifOrientation = 1;
  try {
    final isJpeg = bytes.length >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8;
    // image's JPEG decoder bakes rotation and clears its tag. Read the source
    // tag before decoding so the archived pixel reference stays recoverable.
    if (isJpeg) {
      exifOrientation = img.decodeJpgExif(bytes)?.imageIfd.orientation ?? 1;
    }
    decoded = img.decodeImage(bytes);
    if (!isJpeg) {
      exifOrientation = decoded?.exif.imageIfd.orientation ?? 1;
    }
  } catch (_) {
    throw const InferenceException('invalid_frame', 'Frame invalido');
  }
  if (decoded == null) {
    throw const InferenceException('invalid_frame', 'Frame invalido');
  }
  final oriented = img.bakeOrientation(decoded);
  decodeWatch.stop();
  return _prepareOriented(
    oriented,
    config,
    localModel,
    exifOrientation: exifOrientation,
    decodeMs: decodeWatch.elapsedMicroseconds / 1000,
  );
}

PreparedInferenceImage _prepareOriented(
  img.Image oriented,
  InferenceImageConfig config,
  LocalModelConfig? localModel, {
  int exifOrientation = 1,
  double decodeMs = 0,
  String encoding = 'jpeg',
}) {
  final scale = math.min(
    1.0,
    math.min(
      config.maxWidth / oriented.width,
      config.maxHeight / oriented.height,
    ),
  );
  final resized = img.copyResize(
    oriented,
    width: math.max(1, (oriented.width * scale).round()),
    height: math.max(1, (oriented.height * scale).round()),
    interpolation: img.Interpolation.linear,
  );
  // bakeOrientation/copyResize retain EXIF, which can contain GPS. The
  // detector receives pixels in the oriented reference, never source EXIF.
  resized.exif = img.ExifData();
  final tensorWatch = Stopwatch()..start();
  final tensor = localModel == null
      ? null
      : prepareLocalTensorFromImage(resized, localModel);
  tensorWatch.stop();
  return PreparedInferenceImage(
    Uint8List.fromList(img.encodeJpg(resized, quality: config.jpegQuality)),
    oriented.width,
    oriented.height,
    resized.width,
    resized.height,
    exifOrientation: exifOrientation,
    localTensor: tensor,
    decodeMs: decodeMs,
    tensorPreprocessMs: tensorWatch.elapsedMicroseconds / 1000,
    quality: inspectPerceptionQuality(resized),
    captureEncoding: encoding,
  );
}
