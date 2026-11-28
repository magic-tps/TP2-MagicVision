import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/camera/persistent_internal_camera_source.dart';
import 'package:mi_app/camera/usb_camera_source.dart';
import 'package:mi_app/ui/detection_geometry.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  const method = MethodChannel('full_frame_preview/method');
  const events = EventChannel('full_frame_preview/events');
  const eventMethods = MethodChannel('full_frame_preview/events');

  setUp(() {
    messenger.setMockMethodCallHandler(eventMethods, (_) async => null);
  });
  tearDown(() {
    messenger.setMockMethodCallHandler(method, null);
    messenger.setMockMethodCallHandler(eventMethods, null);
  });

  void viewport(WidgetTester tester) {
    tester.view.physicalSize = const Size(400, 600);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
  }

  for (final rotation in [0, 90]) {
    testWidgets(
      'persistent preview keeps every stream edge visible at rotation $rotation',
      (tester) async {
        viewport(tester);
        messenger.setMockMethodCallHandler(method, (call) async {
          if (call.method == 'initialize') {
            return {
              'state': 'cameraReady',
              'texture_id': 11,
              'width': 1280,
              'height': 720,
              'preview_width': 720,
              'preview_height': 1280,
              'preview_rotation_degrees': rotation,
            };
          }
          return null;
        });
        final camera = PersistentInternalCameraSource(
          cameraId: '0',
          channel: method,
          events: events,
        );
        await tester.runAsync(camera.initialize);
        await tester.pumpWidget(
          Directionality(
            textDirection: TextDirection.ltr,
            child: SizedBox.expand(child: camera.buildPreview()),
          ),
        );
        final frame = tester.getRect(find.byType(Texture));
        final expected = rotation == 0
            ? const Rect.fromLTRB(31.25, 0, 368.75, 600)
            : const Rect.fromLTRB(0, 187.5, 400, 412.5);
        expect(frame.left, closeTo(expected.left, .001));
        expect(frame.top, closeTo(expected.top, .001));
        expect(frame.right, closeTo(expected.right, .001));
        expect(frame.bottom, closeTo(expected.bottom, .001));
        expect(tester.takeException(), isNull);
        await tester.pumpWidget(const SizedBox());
        await tester.runAsync(camera.close);
        camera.dispose();
      },
    );
  }

  testWidgets('UVC preview preserves its full landscape frame in portrait', (
    tester,
  ) async {
    viewport(tester);
    messenger.setMockMethodCallHandler(method, (call) async {
      if (call.method == 'initialize') {
        return {
          'state': 'cameraReady',
          'texture_id': 12,
          'width': 640,
          'height': 480,
        };
      }
      return null;
    });
    final camera = UsbCameraSource(channel: method, events: events);
      await tester.runAsync(camera.initialize);
    await tester.pumpWidget(
      Directionality(
        textDirection: TextDirection.ltr,
        child: SizedBox.expand(child: camera.buildPreview()),
      ),
    );
    expect(
      tester.getRect(find.byType(Texture)),
      const Rect.fromLTRB(0, 150, 400, 450),
    );
    expect(tester.takeException(), isNull);
    await tester.pumpWidget(const SizedBox());
      await tester.runAsync(camera.close);
    camera.dispose();
  });

  test(
    'overlay includes complete frame bounds and uses its letterbox offset',
    () {
      const source = Size(640, 480), pane = Size(400, 600);
      expect(
        detectionPreviewRect(const Rect.fromLTRB(0, 0, 640, 480), source, pane),
        const Rect.fromLTRB(0, 150, 400, 450),
      );
      expect(
        detectionPreviewRect(
          const Rect.fromLTRB(100, 50, 300, 150),
          source,
          pane,
        ),
        const Rect.fromLTRB(62.5, 181.25, 187.5, 243.75),
      );
    },
  );
}
