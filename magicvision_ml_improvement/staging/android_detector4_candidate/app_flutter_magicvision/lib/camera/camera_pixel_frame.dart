import 'dart:typed_data';

enum CameraPixelFormat { yuv420, nv21, bgra8888 }

class CameraPixelPlane {
  const CameraPixelPlane(
    this.bytes, {
    required this.rowStride,
    this.pixelStride = 1,
  });
  final Uint8List bytes;
  final int rowStride, pixelStride;
}

/// Owned snapshot of a newly delivered frame; no references to reusable native buffers.
class CameraPixelFrame {
  const CameraPixelFrame({
    required this.width,
    required this.height,
    required this.format,
    required this.planes,
    required this.timestamp,
    this.rotationDegrees = 0,
  });
  final int width, height, rotationDegrees;
  final CameraPixelFormat format;
  final List<CameraPixelPlane> planes;
  final DateTime timestamp;
}

int cameraFrameRotation({
  required int sensorOrientation,
  required int deviceDegrees,
  required bool front,
}) =>
    (sensorOrientation + (front ? deviceDegrees : -deviceDegrees) + 360) % 360;
