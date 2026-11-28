import 'dart:async';
import 'dart:io';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter/services.dart' show DeviceOrientation;
import '../core/services/inference_exception.dart';
import 'camera_frame.dart';
import 'camera_source.dart';
import 'camera_catalog.dart';
import 'camera_pixel_frame.dart';

/// Optional explicit source for laboratory comparisons; never an automatic USB fallback.
class InternalCameraSource extends CameraSource {
  InternalCameraSource({this.description, this.requestedMode});
  final CameraDescription? description;
  final CameraMode? requestedMode;
  String get resolutionLabel {
    final size = _controller?.value.previewSize;
    return size == null
        ? ''
        : '${size.width.toInt()} × ${size.height.toInt()} (preview)';
  }

  CameraController? _controller;
  CameraDescription? _openedDescription;
  Completer<CameraPixelFrame?>? _pendingPixels;
  Future<void>? _streamStarting;
  bool _pixelsUnsupported = false;
  final _frames = StreamController<CameraFrame>.broadcast();
  CameraStatus _status = CameraStatus.disconnected;
  String? _error;
  bool _closed = false;
  @override
  String get name => description == null
      ? 'internal_camera'
      : 'internal_camera:${description!.name}';
  @override
  CameraStatus get status => _status;
  @override
  String? get errorMessage => _error;
  @override
  Stream<CameraFrame> get frames => _frames.stream;
  @override
  Future<void> initialize() async {
    if (_closed || _status == CameraStatus.ready) return;
    _error = null;
    _status = CameraStatus.connecting;
    notifyListeners();
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) throw StateError('Camara no disponible');
      final device =
          description ??
          cameras.firstWhere(
            (c) => c.lensDirection == CameraLensDirection.back,
            orElse: () => cameras.first,
          );
      _openedDescription = device;
      final controller = CameraController(
        device,
        requestedMode == null
            ? ResolutionPreset.high
            : requestedMode!.width <= 640
            ? ResolutionPreset.medium
            : requestedMode!.width <= 1280
            ? ResolutionPreset.high
            : requestedMode!.width <= 1920
            ? ResolutionPreset.veryHigh
            : ResolutionPreset.max,
        enableAudio: false,
      );
      _controller = controller;
      await controller.initialize();
      if (_closed) {
        await controller.dispose();
        return;
      }
      _status = CameraStatus.ready;
    } catch (_) {
      await _controller?.dispose();
      _controller = null;
      _status = CameraStatus.error;
      _error = 'No se pudo abrir la camara interna';
    }
    if (!_closed) notifyListeners();
  }

  @override
  Future<Uint8List> captureFrame() async {
    final controller = _controller;
    if (_closed || status != CameraStatus.ready || controller == null) {
      throw const InferenceException(
        'camera_disconnected',
        'Camara desconectada',
      );
    }
    if (_pendingPixels != null) {
      throw const InferenceException('camera_busy', 'Captura en curso');
    }
    if (controller.value.isStreamingImages) await controller.stopImageStream();
    final picture = await controller.takePicture();
    final file = File(picture.path);
    try {
      final bytes = await file.readAsBytes();
      if (!_closed) {
        _frames.add(
          CameraFrame(
            bytes: bytes,
            timestamp: DateTime.now().toUtc(),
            source: name,
          ),
        );
      }
      return bytes;
    } finally {
      if (await file.exists()) await file.delete();
    }
  }

  @override
  Future<CameraPixelFrame?> capturePixels() async {
    if (_pixelsUnsupported) return null;
    final controller = _controller;
    if (_closed || controller == null || status != CameraStatus.ready) {
      throw const InferenceException(
        'camera_disconnected',
        'Cámara desconectada',
      );
    }
    if (_pendingPixels != null || controller.value.isTakingPicture) {
      throw const InferenceException('camera_busy', 'Captura en curso');
    }
    final pending = Completer<CameraPixelFrame?>();
    _pendingPixels = pending;
    try {
      if (!controller.value.isStreamingImages) {
        _streamStarting = controller.startImageStream((image) {
          final request = _pendingPixels;
          if (_closed || request == null || request.isCompleted) return;
          final format = switch (image.format.group) {
            ImageFormatGroup.yuv420 => CameraPixelFormat.yuv420,
            ImageFormatGroup.nv21 => CameraPixelFormat.nv21,
            ImageFormatGroup.bgra8888 => CameraPixelFormat.bgra8888,
            _ => null,
          };
          if (format == null) {
            _pixelsUnsupported = true;
            request.complete(null);
            return;
          }
          final deviceDegrees =
              switch (controller.value.lockedCaptureOrientation ??
              controller.value.deviceOrientation) {
                DeviceOrientation.portraitUp => 0,
                DeviceOrientation.landscapeLeft => 90,
                DeviceOrientation.portraitDown => 180,
                DeviceOrientation.landscapeRight => 270,
              };
          final device = _openedDescription!;
          request.complete(
            CameraPixelFrame(
              width: image.width,
              height: image.height,
              format: format,
              planes: image.planes
                  .map(
                    (p) => CameraPixelPlane(
                      Uint8List.fromList(p.bytes),
                      rowStride: p.bytesPerRow,
                      pixelStride:
                          p.bytesPerPixel ??
                          (format == CameraPixelFormat.bgra8888 ? 4 : 1),
                    ),
                  )
                  .toList(),
              timestamp: DateTime.now().toUtc(),
              rotationDegrees: cameraFrameRotation(
                sensorOrientation: device.sensorOrientation,
                deviceDegrees: deviceDegrees,
                front: device.lensDirection == CameraLensDirection.front,
              ),
            ),
          );
        });
        await _streamStarting;
        _streamStarting = null;
      }
      return await pending.future.timeout(const Duration(seconds: 3));
    } on CameraException {
      _pixelsUnsupported = true;
      return null;
    } on TimeoutException {
      throw const InferenceException(
        'capture_timeout',
        'La cámara no entregó un fotograma reciente',
      );
    } finally {
      _streamStarting = null;
      if (identical(_pendingPixels, pending)) _pendingPixels = null;
    }
  }

  @override
  Widget buildPreview() => _controller == null || status != CameraStatus.ready
      ? const SizedBox.expand()
      // CameraPreview owns its orientation-aware AspectRatio. Loose constraints
      // let it fit the pane without stretching under the surrounding Stack.
      : Center(child: CameraPreview(_controller!));
  @override
  Future<void> pauseFrameStream() async {
    final request = _pendingPixels;
    if (request != null && !request.isCompleted) request.complete(null);
    try {
      await _streamStarting;
    } on CameraException {
      /* Start may fail while the activity stops. */
    }
    final controller = _controller;
    if (!_closed && controller?.value.isStreamingImages == true) {
      try {
        await controller!.stopImageStream();
      } on CameraException {
        /* The activity may already be stopped. */
      }
    }
  }

  @override
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    final pending = _pendingPixels;
    if (pending != null && !pending.isCompleted) pending.complete(null);
    await _controller?.dispose();
    await _frames.close();
  }

  @override
  void dispose() {
    unawaited(close());
    super.dispose();
  }
}
