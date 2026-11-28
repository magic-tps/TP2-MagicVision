import 'dart:typed_data';
import 'package:flutter/widgets.dart';
import 'camera_frame.dart';
import 'camera_pixel_frame.dart';

enum CameraStatus { disconnected, connecting, ready, error }

abstract class CameraSource extends ChangeNotifier {
  String get name;
  CameraStatus get status;
  String? get errorMessage;
  Stream<CameraFrame> get frames;
  Future<void> initialize();
  Future<Uint8List> captureFrame();

  /// Optional direct path. Null explicitly requests the compatible JPEG path.
  Future<CameraPixelFrame?> capturePixels() async => null;
  Future<void> pauseFrameStream() async {}
  Widget buildPreview();
  Future<void> close();
}
