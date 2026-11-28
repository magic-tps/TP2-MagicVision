import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/widgets.dart';
import 'package:shared_preferences/shared_preferences.dart';
import '../core/services/inference_exception.dart';
import 'camera_catalog.dart';
import 'camera_frame.dart';
import 'camera_pixel_frame.dart';
import 'camera_source.dart';
import 'internal_camera_source.dart';
import 'usb_camera_source.dart';
import 'persistent_internal_camera_source.dart';

/// Stable camera identity for VisionAnalysisService; swapping does not reload ONNX.
class SelectableCameraSource extends CameraSource {
  SelectableCameraSource({
    CameraCatalog? catalog,
    CameraSource Function(CameraOption, CameraMode?)? factory,
  }) : catalog = catalog ?? CameraCatalog(),
       _factory = factory ?? _create;
  final CameraCatalog catalog;
  final CameraSource Function(CameraOption, CameraMode?) _factory;
  static const preferenceKey = 'preferred_camera_v1';
  static const modeKey = 'preferred_camera_mode_v1';
  final _frames = StreamController<CameraFrame>.broadcast();
  CameraSource? _active;
  CameraOption? selected;
  CameraMode? selectedMode;
  List<CameraOption> devices = [];
  StreamSubscription<dynamic>? _devicesSubscription;
  StreamSubscription<CameraFrame>? _frameSubscription;
  bool switching = false, _closed = false;
  String? _error;
  int _generation = 0;
  Future<void>? _switchOperation;
  static CameraSource _create(CameraOption option, CameraMode? mode) =>
      option.isUsb
      ? UsbCameraSource(deviceName: option.deviceName, mode: mode)
      : Platform.isAndroid
      ? PersistentInternalCameraSource(
          cameraId: option.internal!.name,
          mode: mode,
        )
      : InternalCameraSource(description: option.internal, requestedMode: mode);
  @override
  String get name => _active?.name ?? 'camera_selector';
  @override
  CameraStatus get status => switching
      ? CameraStatus.connecting
      : _active?.status ?? CameraStatus.disconnected;
  @override
  String? get errorMessage => _error ?? _active?.errorMessage;
  @override
  Stream<CameraFrame> get frames => _frames.stream;
  List<CameraMode> get modes => _active is UsbCameraSource
      ? (_active as UsbCameraSource).supportedModes
      : selected?.modes ?? [];
  String get resolutionLabel => _active is UsbCameraSource
      ? (_active as UsbCameraSource).resolutionLabel
      : _active is PersistentInternalCameraSource
      ? (_active as PersistentInternalCameraSource).resolutionLabel
      : _active is InternalCameraSource
      ? (_active as InternalCameraSource).resolutionLabel
      : '';

  Future<void> refresh() async {
    final found = await catalog.discover();
    if (_closed) return;
    devices = found;
    notifyListeners();
  }

  @override
  Future<void> initialize() async {
    if (_closed) return;
    _devicesSubscription ??= CameraCatalog.events
        .receiveBroadcastStream()
        .listen((_) => unawaited(refresh()), onError: (_) {});
    await refresh();
    if (_active != null) {
      await _active!.initialize();
      return;
    }
    final prefs = await SharedPreferences.getInstance();
    final preferred = prefs.getString(preferenceKey);
    CameraOption? option;
    for (final d in devices) {
      if (d.id == preferred) option = d;
    }
    if (preferred != null && option == null) {
      _error = 'La cámara guardada no está conectada. Usa Seleccionar cámara.';
      notifyListeners();
      return;
    }
    if (option == null) {
      final usbDefault =
          const String.fromEnvironment(
            'CAMERA_SOURCE',
            defaultValue: 'internal',
          ) ==
          'usb';
      for (final d in devices) {
        if (d.isUsb == usbDefault && !d.isFront) {
          option = d;
          break;
        }
      }
      option ??= devices.isEmpty ? null : devices.first;
    }
    if (option == null) {
      _error =
          'No se detectaron cámaras. Conecta una UVC o revisa los permisos.';
      notifyListeners();
      return;
    }
    final savedMode = prefs.getString('$modeKey:${option.id}');
    CameraMode? mode;
    if (savedMode != null) {
      try {
        mode = CameraMode.fromMap(jsonDecode(savedMode) as Map);
      } catch (_) {
        /* Ignore an invalid preference. */
      }
    }
    await select(option, mode: mode);
  }

  Future<void> select(CameraOption option, {CameraMode? mode}) async {
    if (_closed || switching) return;
    final done = Completer<void>();
    _switchOperation = done.future;
    switching = true;
    _generation++;
    _error = null;
    notifyListeners(); // Cancels old in-flight inference before closing its source.
    try {
      final preferences = await SharedPreferences.getInstance();
      if (mode == null) {
        final saved = preferences.getString('$modeKey:${option.id}');
        if (saved != null) {
          try {
            mode = CameraMode.fromMap(jsonDecode(saved) as Map);
          } catch (_) {
            /* Invalid saved mode: automatic. */
          }
        }
      }
      await _frameSubscription?.cancel();
      final previous = _active;
      _active = null;
      previous?.removeListener(_changed);
      await previous?.close();
      previous?.dispose();
      if (_closed) return;
      selected = option;
      selectedMode = mode;
      final source = _factory(option, mode);
      _active = source;
      source.addListener(_changed);
      _frameSubscription = source.frames.listen((frame) {
        if (!_closed) _frames.add(frame);
      });
      await source.initialize();
      if (_closed) return;
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(preferenceKey, option.id);
      if (mode != null) {
        await prefs.setString(
          '$modeKey:${option.id}',
          jsonEncode({...mode.toMap(), 'format': mode.format}),
        );
      } else {
        await prefs.remove('$modeKey:${option.id}');
      }
    } catch (_) {
      _error =
          'No se pudo abrir la cámara seleccionada. Selecciona otra o reintenta.';
    } finally {
      switching = false;
      done.complete();
      _switchOperation = null;
      if (!_closed) notifyListeners();
    }
  }

  void _changed() {
    if (!_closed) notifyListeners();
  }

  @override
  Future<Uint8List> captureFrame() async {
    final source = _active, generation = _generation;
    if (switching || source == null || _closed) {
      throw const InferenceException(
        'camera_disconnected',
        'Cámara no disponible',
      );
    }
    final bytes = await source.captureFrame();
    if (_closed ||
        switching ||
        generation != _generation ||
        !identical(source, _active)) {
      throw const InferenceException(
        'cancelled',
        'La cámara cambió durante la captura',
      );
    }
    return bytes;
  }

  @override
  Widget buildPreview() => _active?.buildPreview() ?? const SizedBox.expand();
  @override
  Future<void> pauseFrameStream() async {
    await _active?.pauseFrameStream();
  }

  @override
  Future<CameraPixelFrame?> capturePixels() async {
    final source = _active, generation = _generation;
    if (_closed || switching || source == null) {
      throw const InferenceException(
        'camera_disconnected',
        'Cámara no disponible',
      );
    }
    final frame = await source.capturePixels();
    if (_closed ||
        switching ||
        generation != _generation ||
        !identical(source, _active)) {
      throw const InferenceException(
        'cancelled',
        'La cámara cambió durante la captura',
      );
    }
    return frame;
  }

  @override
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    _generation++;
    await _switchOperation;
    await _devicesSubscription?.cancel();
    await _frameSubscription?.cancel();
    _active?.removeListener(_changed);
    await _active?.close();
    _active?.dispose();
    await _frames.close();
  }

  @override
  void dispose() {
    unawaited(close());
    super.dispose();
  }
}
