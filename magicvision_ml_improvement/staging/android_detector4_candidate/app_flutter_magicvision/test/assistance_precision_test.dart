import 'dart:io';
import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:shared_preferences/shared_preferences.dart';
import 'package:mi_app/camera/camera_catalog.dart';
import 'package:mi_app/camera/camera_pixel_frame.dart';
import 'package:mi_app/core/config/inference_image_config.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/services/assistance_commands.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/core/services/camera_pixel_decoder.dart';
import 'package:mi_app/core/services/inference_exception.dart';
import 'package:mi_app/core/services/inference_image_processor.dart';
import 'package:mi_app/core/services/perception_quality.dart';
import 'package:mi_app/core/services/scene_narrator.dart';
import 'package:mi_app/core/services/track_assignment.dart';
import 'package:mi_app/core/services/walking_assist.dart';

CameraPixelFrame nv21(List<int> bytes, {int rotation = 0}) => CameraPixelFrame(
  width: 2,
  height: 2,
  format: CameraPixelFormat.nv21,
  planes: [CameraPixelPlane(Uint8List.fromList(bytes), rowStride: 2)],
  timestamp: DateTime.now().toUtc(),
  rotationDegrees: rotation,
);

Detection hazard({
  double confidence = .9,
  double? estimate,
  double? calibrated,
}) => Detection(
  classId: 5,
  label: 'stairs',
  confidence: confidence,
  bbox: BoundingBox(left: .3, top: .3, right: .7, bottom: .9),
  distanceRawM: estimate,
  distanceM: calibrated,
  depthStatus: calibrated != null
      ? 'calibrated'
      : estimate != null
      ? 'estimated'
      : null,
);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test(
    'defaults preserve compatible capture and preferences survive rapid updates',
    () async {
      final prefs = AssistancePreferences();
      await prefs.load();
      expect(prefs.directFrames, isFalse);
      await Future.wait([
        prefs.update(boxes: false, rate: .62),
        prefs.update(labels: false, confidence: false),
      ]);
      final restored = AssistancePreferences();
      await restored.load();
      expect(
        [restored.showBoxes, restored.showLabels, restored.showConfidence],
        [false, false, false],
      );
      expect(restored.speechRate, .62);
      prefs.dispose();
      restored.dispose();
    },
  );
  test('voice controls accept explicit camera and display actions only', () {
    expect(
      parseAssistanceAction('usar cámara USB'),
      AssistanceAction.cameraUsb,
    );
    expect(
      parseAssistanceAction('ocultar porcentajes'),
      AssistanceAction.confidenceOff,
    );
    expect(
      parseAssistanceAction('activar vibración'),
      AssistanceAction.hapticsOn,
    );
    expect(parseAssistanceAction('llamar a camara'), isNull);
    expect(parseAssistanceAction('usar cámara'), isNull);
  });
  test(
    'YUV conversion preserves black white and NV21 chroma channel order',
    () {
      final image = decodeCameraPixels(nv21([16, 235, 16, 235, 128, 128]));
      expect(image.getPixel(0, 0).r, 0);
      expect(image.getPixel(1, 0).r, 255);
      final red = decodeCameraPixels(
        nv21([81, 81, 81, 81, 240, 90]),
      ).getPixel(0, 0);
      expect(red.r, greaterThan(250));
      expect(red.g, lessThan(3));
      expect(red.b, lessThan(3));
    },
  );
  test(
    'padded YUV planes with pixel strides produce correctly aligned pixels',
    () {
      final frame = CameraPixelFrame(
        width: 2,
        height: 2,
        format: CameraPixelFormat.yuv420,
        timestamp: DateTime.now(),
        planes: [
          CameraPixelPlane(
            Uint8List.fromList([16, 235, 0, 0, 16, 235]),
            rowStride: 4,
          ),
          CameraPixelPlane(
            Uint8List.fromList([128]),
            rowStride: 2,
            pixelStride: 2,
          ),
          CameraPixelPlane(
            Uint8List.fromList([128]),
            rowStride: 2,
            pixelStride: 2,
          ),
        ],
      );
      final image = decodeCameraPixels(frame);
      expect(image.getPixel(0, 1).r, 0);
      expect(image.getPixel(1, 1).r, 255);
    },
  );
  test(
    'BGRA pixel order and 90 degree rotation preserve image coordinates',
    () {
      final image = decodeCameraPixels(
        CameraPixelFrame(
          width: 2,
          height: 1,
          format: CameraPixelFormat.bgra8888,
          rotationDegrees: 90,
          timestamp: DateTime.now(),
          planes: [
            CameraPixelPlane(
              Uint8List.fromList([0, 0, 255, 255, 255, 0, 0, 255]),
              rowStride: 8,
              pixelStride: 4,
            ),
          ],
        ),
      );
      expect([image.width, image.height], [1, 2]);
      expect(image.getPixel(0, 0).r, 255);
      expect(image.getPixel(0, 1).b, 255);
      expect(
        cameraFrameRotation(
          sensorOrientation: 90,
          deviceDegrees: 90,
          front: false,
        ),
        0,
      );
      expect(
        cameraFrameRotation(
          sensorOrientation: 270,
          deviceDegrees: 90,
          front: true,
        ),
        0,
      );
    },
  );
  test(
    'truncated or invalid raw frames fail instead of fabricating an empty scene',
    () {
      expect(
        () => decodeCameraPixels(nv21([16])),
        throwsA(isA<InferenceException>()),
      );
      expect(
        () =>
            decodeCameraPixels(nv21([16, 16, 16, 16, 128, 128], rotation: 45)),
        throwsA(isA<InferenceException>()),
      );
    },
  );
  test(
    'direct preparation retains the 640 RGB float32 model contract',
    () async {
      final model = LocalModelConfig.parse(
        File('assets/models/model_config.json').readAsStringSync(),
        File('assets/models/labels.txt').readAsStringSync(),
      );
      final prepared = await const InferenceImageProcessor(
        InferenceImageConfig(),
      ).preparePixels(nv21([81, 81, 81, 81, 240, 90]), localModel: model);
      expect(prepared.captureEncoding, 'nv21');
      expect(prepared.localTensor!.tensorBytes.length, 640 * 640 * 3 * 4);
      expect(prepared.bytes.take(2), [255, 216]);
      final values = ByteData.sublistView(prepared.localTensor!.tensorBytes);
      expect(values.getFloat32(0, Endian.little), greaterThan(.98));
      expect(values.getFloat32(640 * 640 * 4, Endian.little), lessThan(.02));
    },
  );
  test(
    'quality diagnostics describe uncertainty without claiming detector accuracy',
    () {
      final black = inspectPerceptionQuality(img.Image(width: 64, height: 64));
      expect(black.tooDark, isTrue);
      expect(black.warning, contains('Poca luz'));
      final white = img.Image(width: 64, height: 64)
        ..clear(img.ColorRgb8(255, 255, 255));
      expect(inspectPerceptionQuality(white).tooBright, isTrue);
    },
  );
  test(
    'global IoU assignment avoids greedy identity swaps without lowering gates',
    () {
      expect(
        assignTracks([
          [.9, .8],
          [.85, .1],
        ]),
        {0: 1, 1: 0},
      );
      expect(
        assignTracks([
          [.29, 0],
          [0, .31],
        ]),
        {1: 1},
      );
      expect(assignTracks([[], []]), isEmpty);
    },
  );
  test(
    'estimated distance cannot lower visual risk and is explicitly labelled',
    () {
      final risk = CampusRiskEngine().assess(
        TrackedHazard(hazard(estimate: 50), distance: 50),
      );
      expect(risk.risk, 'high');
      expect(risk.message, contains('50 metros estimados'));
      expect(risk.detection.distanceM, isNull);
      final measured = CampusRiskEngine().assess(
        TrackedHazard(hazard(calibrated: 1.5), distance: 1.5),
      );
      expect(measured.message, contains('metro'));
      final uncertain = CampusRiskEngine().assess(
        TrackedHazard(hazard(confidence: .35)),
      );
      expect(uncertain.risk, 'high');
      expect(uncertain.message, contains('Posible'));
    },
  );
  test(
    'lost danger produces uncertainty warning and never retains old ranges',
    () {
      final narrator = SceneNarrator();
      final danger = CampusRiskEngine().assess(
        TrackedHazard(hazard(estimate: 1), distance: 1),
      );
      expect(narrator.describe([danger], 0), isNotNull);
      final lost = narrator.describe([], 500)!;
      expect(lost, contains('No puedo confirmar'));
      expect(lost, isNot(contains('metro')));
      expect(narrator.describe([], 600), isNull);
      narrator.reset();
      expect(narrator.describe([], 1000), contains('no confirma'));
    },
  );
  test(
    'camera profiles use only advertised modes and avoid unnecessary 60fps',
    () {
      const modes = [
        CameraMode(1280, 720, fps: 60),
        CameraMode(1280, 720, fps: 30),
        CameraMode(3840, 2160, fps: 15),
      ];
      expect(cameraProfileMode(modes, width: 1280, height: 720)!.fps, 30);
      expect(cameraProfileMode(modes, width: 1920, height: 1080), isNull);
      expect(cameraProfileMode(modes, maximum: true)!.width, 3840);
    },
  );
}
