import 'dart:async';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:mi_app/camera/camera_catalog.dart';
import 'package:mi_app/camera/camera_frame.dart';
import 'package:mi_app/camera/camera_source.dart';
import 'package:mi_app/camera/selectable_camera_source.dart';
import 'package:mi_app/core/services/inference_exception.dart';
import 'package:mi_app/ui/detection_geometry.dart';
import 'package:mi_app/ui/vision_workspace.dart';

const back = CameraOption(
  id: 'back',
  label: 'Trasera',
  internal: CameraDescription(
    name: '0',
    lensDirection: CameraLensDirection.back,
    sensorOrientation: 90,
  ),
);
const front = CameraOption(
  id: 'front',
  label: 'Frontal',
  internal: CameraDescription(
    name: '1',
    lensDirection: CameraLensDirection.front,
    sensorOrientation: 270,
  ),
);
const usb = CameraOption(
  id: 'usb',
  label: 'Arducam',
  deviceName: '/dev/bus/usb/001/002',
  vendorId: 123,
  productId: 456,
);

class FakeCatalog extends CameraCatalog {
  List<CameraOption> found = [back, front, usb];
  @override
  Future<List<CameraOption>> discover() async => found;
}

class FakeSource extends CameraSource {
  FakeSource(this.option);
  final CameraOption option;
  final stream = StreamController<CameraFrame>.broadcast();
  Completer<Uint8List>? pending;
  bool closed = false;
  CameraStatus current = CameraStatus.disconnected;
  @override
  String get name => option.id;
  @override
  CameraStatus get status => current;
  @override
  String? get errorMessage => null;
  @override
  Stream<CameraFrame> get frames => stream.stream;
  @override
  Future<void> initialize() async {
    current = CameraStatus.ready;
    notifyListeners();
  }

  @override
  Future<Uint8List> captureFrame() async =>
      pending == null ? Uint8List.fromList([1]) : pending!.future;
  @override
  Widget buildPreview() => const SizedBox();
  @override
  Future<void> close() async {
    if (closed) return;
    closed = true;
    await stream.close();
  }

  void detach() {
    current = CameraStatus.disconnected;
    notifyListeners();
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  setUp(() {
    SharedPreferences.setMockInitialValues({});
    messenger.setMockMethodCallHandler(
      const MethodChannel('magicvision/camera_devices'),
      (_) async => null,
    );
  });
  tearDown(
    () => messenger.setMockMethodCallHandler(
      const MethodChannel('magicvision/camera_devices'),
      null,
    ),
  );

  test(
    'catalog combines internal lens directions with actual native USB inventory',
    () async {
      const channel = MethodChannel('test_camera_catalog');
      messenger.setMockMethodCallHandler(
        channel,
        (call) async => call.method == 'internalModes'
            ? {
                '0': [
                  {'width': 1280, 'height': 720, 'format': 'JPEG'},
                ],
              }
            : [
                {
                  'device_name': '/usb/1',
                  'vendor_id': 123,
                  'product_id': 456,
                  'port': '1',
                  'label': 'Arducam UVC',
                },
              ],
      );
      final catalog = CameraCatalog(
        channel: channel,
        internalCameras: () async => [back.internal!, front.internal!],
      );
      final found = await catalog.discover();
      expect(found.map((d) => d.type), ['Trasera', 'Frontal', 'USB UVC']);
      expect(found.first.modes.single.width, 1280);
      expect(found.last.vendorId, 123);
      messenger.setMockMethodCallHandler(channel, null);
    },
  );

  testWidgets(
    'camera selector and independent overlay controls remain available',
    (tester) async {
      var camera = 0, boxes = 0, labels = 0, percentages = 0;
      await tester.pumpWidget(
        MaterialApp(
          home: VisionWorkspace(
            preview: const ColoredBox(color: Colors.black),
            ready: true,
            continuous: true,
            reading: false,
            busy: false,
            speaking: false,
            listening: true,
            status: 'Lista',
            description: 'Persona al frente',
            voiceStatus: 'Activo',
            lastWords: '',
            objects: const ['person'],
            highRisk: false,
            onToggle: () {},
            onDescribe: () {},
            onReading: () {},
            onStopSpeaking: () {},
            onReconnect: () {},
            onTool: (_) {},
            cameraLabel: 'Arducam UVC',
            cameraStatus: 'USB conectada',
            detectionCount: 1,
            inferenceMs: 500,
            onSelectCamera: () => camera++,
            onToggleBoxes: () => boxes++,
            onToggleLabels: () => labels++,
            onToggleConfidence: () => percentages++,
          ),
        ),
      );
      await tester.tap(find.byTooltip('Más opciones'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Seleccionar cámara'));
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('Más opciones'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Vista y último análisis'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Contornos de segmentación'));
      expect([camera, boxes, labels, percentages], [1, 1, 0, 0]);
      await tester.tap(find.text('Nombres de objetos'));
      expect([camera, boxes, labels, percentages], [1, 1, 1, 0]);
      await tester.tap(find.text('Confianza de la segmentación'));
      await tester.pumpAndSettle();
      expect([camera, boxes, labels, percentages], [1, 1, 1, 1]);
      expect(
        find.textContaining('Objetos detectados: 1', findRichText: true),
        findsOneWidget,
      );
      expect(tester.takeException(), isNull);
    },
  );

  for (final option in [back, front, usb]) {
    test(
      'select ${option.label}, close previous source, persist selection',
      () async {
        final opened = <FakeSource>[];
        final source = SelectableCameraSource(
          catalog: FakeCatalog(),
          factory: (o, _) {
            final s = FakeSource(o);
            opened.add(s);
            return s;
          },
        );
        await source.initialize();
        await source.select(option);
        expect(source.selected!.id, option.id);
        expect(source.status, CameraStatus.ready);
        expect(opened.first.closed, isTrue);
        expect(
          (await SharedPreferences.getInstance()).getString(
            SelectableCameraSource.preferenceKey,
          ),
          option.id,
        );
        await source.close();
        source.dispose();
      },
    );
  }
  test(
    'restores preferred USB and resolution without selecting internal camera',
    () async {
      const mode = CameraMode(
        1920,
        1080,
        fps: 30,
        format: 'MJPEG',
        nativeType: 7,
      );
      final first = SelectableCameraSource(
        catalog: FakeCatalog(),
        factory: (o, _) => FakeSource(o),
      );
      await first.select(usb, mode: mode);
      await first.close();
      first.dispose();
      CameraMode? restored;
      final second = SelectableCameraSource(
        catalog: FakeCatalog(),
        factory: (o, m) {
          restored = m;
          return FakeSource(o);
        },
      );
      await second.initialize();
      expect(second.selected!.id, usb.id);
      expect(restored!.key, mode.key);
      await second.close();
      second.dispose();
    },
  );
  test('missing preferred USB never silently falls back', () async {
    SharedPreferences.setMockInitialValues({
      SelectableCameraSource.preferenceKey: usb.id,
    });
    final catalog = FakeCatalog()..found = [back, front];
    var opens = 0;
    final source = SelectableCameraSource(
      catalog: catalog,
      factory: (o, _) {
        opens++;
        return FakeSource(o);
      },
    );
    await source.initialize();
    expect(opens, 0);
    expect(source.status, CameraStatus.disconnected);
    expect(source.errorMessage, contains('Seleccionar cámara'));
    await source.close();
    source.dispose();
  });
  test(
    'switch invalidates pending capture and discovery updates do not select cameras',
    () async {
      final catalog = FakeCatalog();
      final opened = <FakeSource>[];
      final source = SelectableCameraSource(
        catalog: catalog,
        factory: (o, _) {
          final s = FakeSource(o);
          opened.add(s);
          return s;
        },
      );
      await source.select(usb);
      final completion = Completer<Uint8List>();
      opened.last.pending = completion;
      final pending = source.captureFrame();
      final assertion = expectLater(
        pending,
        throwsA(isA<InferenceException>()),
      );
      await source.select(front);
      completion.complete(Uint8List.fromList([2]));
      await assertion;
      catalog.found = [front];
      await source.refresh();
      expect(source.devices.length, 1);
      expect(source.selected!.id, front.id);
      opened.last.detach();
      expect(source.status, CameraStatus.disconnected);
      expect(source.selected!.id, front.id);
      await source.close();
      source.dispose();
    },
  );
  test(
    'contain, cover, rotation and front mirror use the displayed image geometry',
    () {
      const rect = Rect.fromLTRB(100, 50, 300, 150);
      const source = Size(640, 480), viewport = Size(320, 320);
      expect(
        detectionPreviewRect(rect, source, viewport),
        const Rect.fromLTRB(50, 65, 150, 115),
      );
      expect(
        detectionPreviewRect(rect, source, viewport, mirrored: true),
        const Rect.fromLTRB(170, 65, 270, 115),
      );
      expect(
        detectionPreviewRect(rect, source, viewport, quarterTurns: 1),
        const Rect.fromLTRB(205, 50, 255, 150),
      );
      final covered = detectionPreviewRect(
        rect,
        source,
        viewport,
        fit: BoxFit.cover,
      );
      expect(covered.left, closeTo(13.333333, .0001));
      expect(covered.top, closeTo(33.333333, .0001));
    },
  );
  test(
    'confidence percentages retain one decimal from the actual YOLO field',
    () {
      expect(detectionVisualLabel('Persona', .932), 'Persona 93.2 %');
      expect(detectionVisualLabel('Escaleras', .885), 'Escaleras 88.5 %');
      expect(detectionVisualLabel('Persona', .932, showName: false), '93.2 %');
      expect(
        detectionVisualLabel('Persona', .932, showConfidence: false),
        'Persona',
      );
      expect(
        detectionVisualLabel(
          'Persona',
          .932,
          showName: false,
          showConfidence: false,
        ),
        '',
      );
    },
  );
}
