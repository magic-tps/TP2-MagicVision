import 'package:camera/camera.dart';
import 'package:flutter/services.dart';

class CameraMode {
  const CameraMode(
    this.width,
    this.height, {
    this.fps = 0,
    this.format = '',
    this.nativeType,
  });
  final int width, height, fps;
  final String format;
  final int? nativeType;
  String get key => '$width:$height:$format:$fps';
  String get label =>
      '$width × $height${fps > 0 ? ' · $fps FPS' : ''}${format.isEmpty ? '' : ' · $format'}';
  Map<String, Object?> toMap() => {
    'width': width,
    'height': height,
    'fps': fps,
    'type': nativeType,
  };
  factory CameraMode.fromMap(Map<dynamic, dynamic> map) => CameraMode(
    (map['width'] as num).toInt(),
    (map['height'] as num).toInt(),
    fps: (map['fps'] as num?)?.toInt() ?? 0,
    format: map['format'] as String? ?? '',
    nativeType: (map['type'] as num?)?.toInt(),
  );
}

class CameraOption {
  const CameraOption({
    required this.id,
    required this.label,
    this.internal,
    this.deviceName,
    this.vendorId,
    this.productId,
    this.modes = const [],
  });
  final String id, label;
  final CameraDescription? internal;
  final String? deviceName;
  final int? vendorId, productId;
  final List<CameraMode> modes;
  bool get isUsb => deviceName != null;
  bool get isFront => internal?.lensDirection == CameraLensDirection.front;
  String get type => isUsb
      ? 'USB UVC'
      : isFront
      ? 'Frontal'
      : internal?.lensDirection == CameraLensDirection.back
      ? 'Trasera'
      : 'Externa del sistema';
}

/// Camera-side presets only: model size/threshold and Depth remain unchanged.
CameraMode? cameraProfileMode(
  List<CameraMode> modes, {
  int? width,
  int? height,
  bool maximum = false,
}) {
  var eligible = modes
      .where((m) => maximum || (m.width == width && m.height == height))
      .toList();
  if (eligible.isEmpty) return null;
  if (maximum) {
    final maxArea = eligible
        .map((m) => m.width * m.height)
        .reduce((a, b) => a > b ? a : b);
    eligible = eligible.where((m) => m.width * m.height == maxArea).toList();
  }
  eligible.sort((a, b) {
    final fa = a.fps > 30 ? -a.fps : a.fps, fb = b.fps > 30 ? -b.fps : b.fps;
    final fps = fb.compareTo(fa);
    return fps != 0
        ? fps
        : (b.format == 'MJPEG' ? 1 : 0).compareTo(a.format == 'MJPEG' ? 1 : 0);
  });
  return eligible.first;
}

class CameraCatalog {
  CameraCatalog({
    MethodChannel? channel,
    Future<List<CameraDescription>> Function()? internalCameras,
  }) : channel = channel ?? const MethodChannel('magicvision/camera_catalog'),
       _internalCameras = internalCameras ?? availableCameras;
  final MethodChannel channel;
  final Future<List<CameraDescription>> Function() _internalCameras;
  static const events = EventChannel('magicvision/camera_devices');

  Future<List<CameraOption>> discover() async {
    final result = <CameraOption>[];
    Map<String, dynamic> nativeModes = {};
    try {
      nativeModes =
          await channel.invokeMapMethod<String, dynamic>('internalModes') ?? {};
    } on MissingPluginException {
      // Other supported Flutter platforms still provide availableCameras().
    } on PlatformException {
      // Enumerate the camera plugin even if native capabilities are unavailable.
    }
    try {
      for (final camera in await _internalCameras()) {
        final modes = (nativeModes[camera.name] as List? ?? [])
            .map((e) => CameraMode.fromMap(e as Map))
            .toList();
        final name = switch (camera.lensDirection) {
          CameraLensDirection.front => 'Cámara frontal',
          CameraLensDirection.back => 'Cámara trasera',
          CameraLensDirection.external => 'Cámara externa del sistema',
        };
        result.add(
          CameraOption(
            id: 'internal:${camera.name}',
            label: '$name (${camera.name})',
            internal: camera,
            modes: modes,
          ),
        );
      }
    } on MissingPluginException {
      // Widget tests and non-Android hosts may not have a camera provider.
    } on PlatformException {
      // USB discovery remains available when the system camera provider fails.
    }
    try {
      final usb = await channel.invokeListMethod<dynamic>('usbDevices') ?? [];
      for (final entry in usb.cast<Map>()) {
        final vendor = (entry['vendor_id'] as num).toInt();
        final product = (entry['product_id'] as num).toInt();
        final path = entry['device_name'] as String;
        result.add(
          CameraOption(
            id: 'usb:$vendor:$product:${entry['port']}',
            label: entry['label'] as String,
            deviceName: path,
            vendorId: vendor,
            productId: product,
          ),
        );
      }
    } on MissingPluginException {
      // USB is Android-only.
    } on PlatformException {
      // No access to the USB host on this device.
    }
    return result;
  }
}
