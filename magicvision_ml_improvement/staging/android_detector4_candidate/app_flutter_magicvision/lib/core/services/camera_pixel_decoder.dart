import 'dart:typed_data';
import 'package:image/image.dart' as img;
import '../../camera/camera_pixel_frame.dart';
import 'inference_exception.dart';

/// Android camera/UVC NV21 uses limited-range YUV conversion. Device parity must
/// be checked before enabling this optional path for a specific camera.
img.Image decodeCameraPixels(CameraPixelFrame frame) {
  final w = frame.width, h = frame.height;
  if (w <= 0 ||
      h <= 0 ||
      w * h > 25000000 ||
      ![0, 90, 180, 270].contains(frame.rotationDegrees)) {
    throw const InferenceException(
      'invalid_frame',
      'Dimensiones u orientación de cámara incompatibles',
    );
  }
  final expectedPlanes = frame.format == CameraPixelFormat.yuv420 ? 3 : 1;
  if (frame.planes.length != expectedPlanes) {
    throw const InferenceException(
      'invalid_frame',
      'Planos de cámara incompatibles',
    );
  }
  void checkPlane(CameraPixelPlane p, int cols, int rows, {int channels = 1}) {
    if (p.rowStride < 1 ||
        p.pixelStride < 1 ||
        p.rowStride < (cols - 1) * p.pixelStride + channels ||
        p.bytes.length <
            (rows - 1) * p.rowStride + (cols - 1) * p.pixelStride + channels) {
      throw const InferenceException(
        'invalid_frame',
        'Fotograma de cámara truncado',
      );
    }
  }

  if (frame.format == CameraPixelFormat.bgra8888) {
    if (frame.planes[0].pixelStride < 4) {
      throw const InferenceException(
        'invalid_frame',
        'Plano BGRA incompatible',
      );
    }
    checkPlane(frame.planes[0], w, h, channels: 4);
  } else if (frame.format == CameraPixelFormat.yuv420) {
    checkPlane(frame.planes[0], w, h);
    checkPlane(frame.planes[1], (w + 1) ~/ 2, (h + 1) ~/ 2);
    checkPlane(frame.planes[2], (w + 1) ~/ 2, (h + 1) ~/ 2);
  } else {
    if (w.isOdd ||
        h.isOdd ||
        frame.planes[0].rowStride != w ||
        frame.planes[0].bytes.length < w * h * 3 ~/ 2) {
      throw const InferenceException('invalid_frame', 'NV21 incompatible');
    }
  }
  final rgb = Uint8List(w * h * 3);
  final first = frame.planes[0];
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final destination = (y * w + x) * 3;
      if (frame.format == CameraPixelFormat.bgra8888) {
        final index = y * first.rowStride + x * first.pixelStride;
        rgb[destination] = first.bytes[index + 2];
        rgb[destination + 1] = first.bytes[index + 1];
        rgb[destination + 2] = first.bytes[index];
      } else {
        final luma = first.bytes[y * first.rowStride + x * first.pixelStride];
        int u, v;
        if (frame.format == CameraPixelFormat.nv21) {
          final offset = w * h + (y ~/ 2) * w + (x ~/ 2) * 2;
          v = first.bytes[offset];
          u = first.bytes[offset + 1];
        } else {
          final up = frame.planes[1], vp = frame.planes[2];
          u = up.bytes[(y ~/ 2) * up.rowStride + (x ~/ 2) * up.pixelStride];
          v = vp.bytes[(y ~/ 2) * vp.rowStride + (x ~/ 2) * vp.pixelStride];
        }
        final c = (luma - 16).clamp(0, 255), d = u - 128, e = v - 128;
        rgb[destination] = ((298 * c + 409 * e + 128) >> 8).clamp(0, 255);
        rgb[destination + 1] = ((298 * c - 100 * d - 208 * e + 128) >> 8).clamp(
          0,
          255,
        );
        rgb[destination + 2] = ((298 * c + 516 * d + 128) >> 8).clamp(0, 255);
      }
    }
  }
  final decoded = img.Image.fromBytes(
    width: w,
    height: h,
    bytes: rgb.buffer,
    numChannels: 3,
  );
  return frame.rotationDegrees == 0
      ? decoded
      : img.copyRotate(decoded, angle: frame.rotationDegrees);
}
