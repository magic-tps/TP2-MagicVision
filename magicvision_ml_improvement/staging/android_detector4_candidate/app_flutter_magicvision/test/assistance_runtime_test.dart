import 'dart:async';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:mi_app/camera/camera_source.dart';
import 'package:mi_app/camera/persistent_internal_camera_source.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/core/services/assistance_runtime.dart';
import 'package:mi_app/core/services/inference_exception.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  const runtimeMethods = MethodChannel('test/runtime');
  const runtimeEvents = EventChannel('test/runtime_events');
  const cameraMethods = MethodChannel('test/persistent_camera');
  const cameraEvents = EventChannel('test/persistent_camera_events');
  const ready = {
    'state': 'cameraReady',
    'texture_id': 1,
    'width': 1280,
    'height': 720,
    'rotation_degrees': 90,
    'front': false,
    'preview_rotation_degrees': 0,
    'preview_width': 720,
    'preview_height': 1280,
  };

  Future<void> event(EventChannel channel, Map<String, Object> value) async {
    await messenger.handlePlatformMessage(
      channel.name,
      const StandardMethodCodec().encodeSuccessEnvelope(value),
      (_) {},
    );
  }

  setUp(() {
    SharedPreferences.setMockInitialValues({});
    for (final name in [runtimeEvents.name, cameraEvents.name]) {
      messenger.setMockMethodCallHandler(
        MethodChannel(name),
        (_) async => null,
      );
    }
  });
  tearDown(() {
    for (final name in [
      runtimeMethods.name,
      runtimeEvents.name,
      cameraMethods.name,
      cameraEvents.name,
    ]) {
      messenger.setMockMethodCallHandler(MethodChannel(name), null);
    }
  });

  test(
    'screen choices survive reopening and manual screen-off is enabled by default',
    () async {
      final prefs = AssistancePreferences();
      await prefs.load();
      expect(prefs.keepScreenOn && prefs.continueScreenOff, isTrue);
      await prefs.update(awake: false, screenOff: false);
      final reopened = AssistancePreferences();
      await reopened.load();
      expect(reopened.keepScreenOn || reopened.continueScreenOff, isFalse);
      prefs.dispose();
      reopened.dispose();
    },
  );

  test(
    'failed foreground service never claims background assistance',
    () async {
      messenger.setMockMethodCallHandler(runtimeMethods, (_) async {
        throw PlatformException(
          code: 'foreground_required',
          message: 'Abre la app',
        );
      });
      final runtime = AssistanceRuntime(
        channel: runtimeMethods,
        events: runtimeEvents,
      );
      await runtime.configure(keepScreenOn: true, background: true);
      expect(runtime.backgroundActive, isFalse);
      expect(runtime.errorMessage, 'Abre la app');
      runtime.dispose();
    },
  );

  test('notification stop reaches the assistance controller', () async {
    messenger.setMockMethodCallHandler(
      runtimeMethods,
      (_) async => {'background_active': true},
    );
    final runtime = AssistanceRuntime(
      channel: runtimeMethods,
      events: runtimeEvents,
    )..start();
    await runtime.configure(keepScreenOn: true, background: true);
    expect(runtime.backgroundActive, isTrue);
    await event(runtimeEvents, {
      'background_active': false,
      'reason': 'user_stop',
    });
    expect(runtime.backgroundActive, isFalse);
    expect(runtime.stoppedByUser, isTrue);
    runtime.dispose();
  });

  testWidgets('a capture leaves the moving camera texture mounted', (
    tester,
  ) async {
    messenger.setMockMethodCallHandler(
      cameraMethods,
      (call) async => switch (call.method) {
        'initialize' => ready,
        'captureFrame' => Uint8List.fromList([255, 216, 255, 217]),
        _ => null,
      },
    );
    final camera = PersistentInternalCameraSource(
      cameraId: '0',
      channel: cameraMethods,
      events: cameraEvents,
    );
    await tester.runAsync(camera.initialize);
    expect(camera.status, CameraStatus.ready);
    await tester.pumpWidget(MaterialApp(home: camera.buildPreview()));
    final texture = tester.element(find.byType(Texture));
    // Android has already rotated the texture by the sensor's 90 degrees.
    expect(tester.widget<RotatedBox>(find.byType(RotatedBox)).quarterTurns, 0);
    expect(tester.getSize(find.byType(Texture)), const Size(720, 1280));
    await tester.runAsync(camera.captureFrame);
    await tester.pumpWidget(MaterialApp(home: camera.buildPreview()));
    expect(identical(texture, tester.element(find.byType(Texture))), isTrue);
    expect(tester.widget<Texture>(find.byType(Texture)).freeze, isFalse);
    await event(cameraEvents, {
      ...ready,
      'rotation_degrees': 0,
      'preview_rotation_degrees': 90,
    });
    await tester.pumpWidget(MaterialApp(home: camera.buildPreview()));
    expect(tester.widget<RotatedBox>(find.byType(RotatedBox)).quarterTurns, 1);
    await tester.runAsync(camera.close);
    camera.dispose();
  });

  test(
    'camera disconnect invalidates a pending capture instead of returning stale bytes',
    () async {
      final pending = Completer<Uint8List>();
      messenger.setMockMethodCallHandler(
        cameraMethods,
        (call) async => switch (call.method) {
          'initialize' => ready,
          'captureFrame' => pending.future,
          _ => null,
        },
      );
      final camera = PersistentInternalCameraSource(
        cameraId: '0',
        channel: cameraMethods,
        events: cameraEvents,
      );
      await camera.initialize();
      final capture = camera.captureFrame();
      final rejected = expectLater(
        capture,
        throwsA(
          isA<InferenceException>().having(
            (e) => e.code,
            'code',
            'camera_disconnected',
          ),
        ),
      );
      await event(cameraEvents, {'state': 'cameraDisconnected'});
      pending.complete(Uint8List.fromList([1, 2]));
      await rejected;
      expect(camera.status, CameraStatus.disconnected);
      await camera.close();
      camera.dispose();
    },
  );
}
