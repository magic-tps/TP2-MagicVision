import 'dart:async';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'camera_catalog.dart';
import 'camera_frame.dart';
import 'camera_pixel_frame.dart';
import 'camera_source.dart';
import '../core/services/inference_exception.dart';

/// Android Camera2 preview never stops for a still photo or Activity.onStop.
class PersistentInternalCameraSource extends CameraSource {
  PersistentInternalCameraSource({
    required this.cameraId,
    this.mode,
    MethodChannel? channel,
    EventChannel? events,
  }) : _channel = channel ?? const MethodChannel('magicvision/internal_camera'),
       _events =
           events ?? const EventChannel('magicvision/internal_camera_events');
  final String cameraId;
  final CameraMode? mode;
  final MethodChannel _channel;
  final EventChannel _events;
  final _frames = StreamController<CameraFrame>.broadcast();
  StreamSubscription<dynamic>? _subscription;
  CameraStatus _status = CameraStatus.disconnected;
  String? _error;
  int? _texture;
  int _width = 1280, _height = 720, _generation = 0;
  int _previewWidth = 720, _previewHeight = 1280, _previewRotation = 0;
  bool _closed = false, _capturing = false;
  String get resolutionLabel => '$_width × $_height';
  @override
  String get name => 'internal_camera:$cameraId';
  @override
  CameraStatus get status => _status;
  @override
  String? get errorMessage => _error;
  @override
  Stream<CameraFrame> get frames => _frames.stream;
  @override
  Future<void> initialize() async {
    if (_closed || _status == CameraStatus.ready) return;
    _subscription ??= _events.receiveBroadcastStream().listen(
      _event,
      onError: (_) {
        _setStatus(CameraStatus.error, 'La cámara interna dejó de responder');
      },
    );
    _setStatus(CameraStatus.connecting);
    try {
      final result = await _channel.invokeMapMethod<String, dynamic>(
        'initialize',
        {'camera_id': cameraId, 'mode': mode?.toMap()},
      );
      if (result != null && !_closed) _event(result);
    } on PlatformException catch (e) {
      _setStatus(
        CameraStatus.error,
        e.message ?? 'No se pudo abrir la cámara interna',
      );
    } on MissingPluginException {
      _setStatus(CameraStatus.error, 'La cámara persistente requiere Android');
    }
  }

  void _event(dynamic value) {
    if (_closed || value is! Map) return;
    _texture = value['texture_id'] as int? ?? _texture;
    _width = (value['width'] as num?)?.toInt() ?? _width;
    _height = (value['height'] as num?)?.toInt() ?? _height;
    _previewRotation =
        (value['preview_rotation_degrees'] as num?)?.toInt() ??
        _previewRotation;
    _previewWidth = (value['preview_width'] as num?)?.toInt() ?? _previewWidth;
    _previewHeight =
        (value['preview_height'] as num?)?.toInt() ?? _previewHeight;
    _setStatus(switch (value['state']) {
      'cameraReady' => CameraStatus.ready,
      'cameraConnecting' => CameraStatus.connecting,
      'error' => CameraStatus.error,
      _ => CameraStatus.disconnected,
    }, value['message'] as String?);
  }

  void _setStatus(CameraStatus status, [String? error]) {
    if (_closed) return;
    if (status != CameraStatus.ready) _generation++;
    _status = status;
    _error = error;
    notifyListeners();
  }

  Future<T?> _capture<T>(String method) async {
    if (_closed || _status != CameraStatus.ready) {
      throw const InferenceException(
        'camera_disconnected',
        'Cámara no disponible',
      );
    }
    if (_capturing) {
      throw const InferenceException('camera_busy', 'Captura en curso');
    }
    final generation = _generation;
    _capturing = true;
    try {
      final result = await _channel
          .invokeMethod<T>(method)
          .timeout(const Duration(seconds: 5));
      if (_closed ||
          generation != _generation ||
          _status != CameraStatus.ready) {
        throw const InferenceException(
          'camera_disconnected',
          'La cámara cambió durante la captura',
        );
      }
      return result;
    } on PlatformException catch (e) {
      throw InferenceException(
        e.code,
        e.message ?? 'No se pudo capturar la imagen',
      );
    } on TimeoutException {
      throw const InferenceException(
        'capture_timeout',
        'No llegó una captura reciente',
      );
    } finally {
      _capturing = false;
    }
  }

  @override
  Future<Uint8List> captureFrame() async {
    final bytes = await _capture<Uint8List>('captureFrame');
    if (bytes == null || bytes.isEmpty) {
      throw const InferenceException('invalid_frame', 'Captura vacía');
    }
    _frames.add(
      CameraFrame(
        bytes: bytes,
        timestamp: DateTime.now().toUtc(),
        source: name,
      ),
    );
    return bytes;
  }

  @override
  Future<CameraPixelFrame?> capturePixels() async {
    final raw = await _capture<Map>('capturePixels');
    if (raw == null ||
        raw['bytes'] is! Uint8List ||
        raw['format'] != 'nv21' ||
        raw['timestamp_ms'] is! int) {
      throw const InferenceException(
        'invalid_frame',
        'Fotograma interno incompatible',
      );
    }
    final width = (raw['width'] as num).toInt();
    return CameraPixelFrame(
      width: width,
      height: (raw['height'] as num).toInt(),
      format: CameraPixelFormat.nv21,
      planes: [CameraPixelPlane(raw['bytes'] as Uint8List, rowStride: width)],
      rotationDegrees: (raw['rotation_degrees'] as num).toInt(),
      timestamp: DateTime.fromMillisecondsSinceEpoch(
        raw['timestamp_ms'] as int,
        isUtc: true,
      ),
    );
  }

  @override
  Widget buildPreview() {
    if (_texture == null || _status != CameraStatus.ready) {
      return const SizedBox.expand();
    }
    return ClipRect(
      child: FittedBox(
        // Keep the complete oriented stream visible inside the camera pane.
        fit: BoxFit.contain,
        child: RotatedBox(
          // SurfaceTexture already corrects sensor rotation and front mirroring.
          // Only display rotation remains; raw capture rotation is separate.
          quarterTurns: _previewRotation ~/ 90,
          child: SizedBox(
            width: _previewWidth.toDouble(),
            height: _previewHeight.toDouble(),
            child: Texture(textureId: _texture!, freeze: false),
          ),
        ),
      ),
    );
  }

  @override
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    _generation++;
    await _subscription?.cancel();
    try {
      await _channel.invokeMethod<void>('dispose');
    } on PlatformException {
      /* Activity closing. */
    } on MissingPluginException {
      /* Test host. */
    }
    await _frames.close();
  }

  @override
  void dispose() {
    unawaited(close());
    super.dispose();
  }
}
