import 'dart:async';
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:mi_app/core/config/detection_mode.dart';
import 'package:mi_app/core/config/semantic_model_config.dart';
import 'package:mi_app/core/services/inference_exception.dart';
import 'package:mi_app/core/services/local_object_detection_service.dart';

class SemanticTestAssets extends CachingAssetBundle {
  @override
  Future<ByteData> load(String key) async =>
      ByteData.sublistView(await File(key).readAsBytes());
}

Uint8List detectorBytes() {
  final data = ByteData(300 * 6 * 4);
  final values = [0.0, 140.0, 640.0, 500.0, .9, 0.0];
  for (var i = 0; i < 6; i++) {
    data.setFloat32(i * 4, values[i], Endian.little);
  }
  return data.buffer.asUint8List();
}

Uint8List semanticBytes({bool invalid = false}) {
  final data = ByteData(4 * 80 * 80 * 4);
  for (var i = 0; i < 4 * 80 * 80; i++) {
    data.setFloat32(i * 4, i < 80 * 80 ? 20 : -20, Endian.little);
  }
  if (invalid) data.setFloat32(0, double.nan, Endian.little);
  return data.buffer.asUint8List();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const channel = MethodChannel('magicvision/local_inference');
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  final semantic = SemanticModelConfig.parse(
    File(SemanticModelConfig.configAsset).readAsStringSync(),
  );
  late Uint8List frame;
  late Map config;
  late String modeId;
  late bool missingOutput,
      badOutputHash,
      badOutputBytes,
      badLogits,
      badReadyHash,
      leakComplete,
      missingTiming;
  Completer<void>? blockedInference;
  Completer<void>? inferenceStarted;
  late List<Map> initializations;

  setUp(() {
    frame = Uint8List.fromList(
      img.encodePng(img.Image(width: 640, height: 360)),
    );
    config = {};
    modeId = '';
    missingOutput = badOutputHash = badOutputBytes = badLogits = badReadyHash =
        leakComplete = missingTiming = false;
    blockedInference = inferenceStarted = null;
    initializations = [];
    messenger.setMockMethodCallHandler(channel, (call) async {
      final args = call.arguments as Map?;
      if (call.method == 'initialize') {
        initializations.add(args!);
        config = args['config'] as Map;
        modeId = args['mode_id'] as String;
        final essential = modeId == DetectionMode.priority4.id;
        expect(args.containsKey('segmentation_config'), essential);
        if (essential) {
          expect(
            (args['segmentation_config'] as Map)['input']['shape'],
            config['input']['shape'],
          );
        }
        return {
          'model_sha256': config['onnx_sha256'],
          'mode_id': modeId,
          'model_asset': args['model_asset'],
          'detector_class_count': (config['labels'] as List).length,
          'runtime': 'onnxruntime',
          'runtime_version': '1.23.2',
          'execution_provider': 'CPUExecutionProvider',
          'input_shape': config['input']['shape'],
          'output_shape': config['output']['shape'],
          'depth_model_sha256': (args['depth_config'] as Map)['onnx_sha256'],
          'depth_output_shape': [1, 1, 640, 640],
          if (essential)
            'segmentation_model_sha256': badReadyHash
                ? '0' * 64
                : semantic.modelHash,
          if (essential) 'segmentation_output_shape': semantic.outputShape,
        };
      }
      if (call.method == 'infer') {
        final essential = modeId == DetectionMode.priority4.id;
        expect(args!['tensor'], isA<Uint8List>());
        expect(
          (args['tensor'] as Uint8List).lengthInBytes,
          1 * 3 * 640 * 640 * 4,
        );
        expect(args.containsKey('segmentation_model_sha256'), essential);
        if (essential) {
          expect(args['segmentation_model_sha256'], semantic.modelHash);
        }
        inferenceStarted?.complete();
        await blockedInference?.future;
        return {
          'request_id': args['request_id'],
          'model_sha256': config['onnx_sha256'],
          'mode_id': modeId,
          'output': detectorBytes(),
          'output_shape': config['output']['shape'],
          'inference_ms': 10.0,
          'depth_output': Float32List.fromList(
            List.filled(640 * 640, 2.0),
          ).buffer.asUint8List(),
          'depth_output_shape': [1, 1, 640, 640],
          'depth_ms': 12.0,
          'depth_skipped': false,
          if (!missingTiming) 'segmentation_ms': essential ? 7.0 : 0.0,
          if ((essential && !missingOutput) || leakComplete)
            'segmentation_output': badOutputBytes
                ? Uint8List(4)
                : semanticBytes(invalid: badLogits),
          if (essential || leakComplete)
            'segmentation_output_shape': semantic.outputShape,
          if (essential || leakComplete)
            'segmentation_model_sha256': badOutputHash
                ? '0' * 64
                : semantic.modelHash,
        };
      }
      return null;
    });
  });
  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  test(
    'essential uses same tensor and returns true semantic pixels with detector and depth',
    () async {
      final service = LocalObjectDetectionService(
        channel: channel,
        assets: SemanticTestAssets(),
      );
      addTearDown(service.dispose);
      final response = await service.detect(frame);
      expect(response.detections.single.label, 'person');
      expect(response.detections.single.depthStatus, isNotNull);
      expect(
        (response.segmentation!.width, response.segmentation!.height),
        (640, 360),
      );
      expect(response.segmentation!.classIds.every((id) => id == 1), isTrue);
      expect(response.segmentation!.modelHash, semantic.modelHash);
      expect(response.performance!['segmentation_ms'], 7.0);
      expect(response.performance!['depth_ms'], 12.0);
      expect(
        response
            .withDetections([])
            .segmentation!
            .classIds
            .every((id) => id == 1),
        isTrue,
      );
      expect(initializations.single['segmentation_config'], isA<Map>());
    },
  );

  test(
    'complete never requests or accepts semantic output and requires zero timing',
    () async {
      final service = LocalObjectDetectionService(
        channel: channel,
        assets: SemanticTestAssets(),
        mode: DetectionMode.general22,
      );
      addTearDown(service.dispose);
      final response = await service.detect(frame);
      expect(response.segmentation, isNull);
      expect(response.performance!['segmentation_ms'], 0.0);
      leakComplete = true;
      await expectLater(
        service.detect(frame),
        throwsA(isA<InferenceException>()),
      );
      leakComplete = false;
      missingTiming = true;
      await expectLater(
        service.detect(frame),
        throwsA(isA<InferenceException>()),
      );
    },
  );

  test(
    'essential rejects missing bytes, wrong hash, malformed bytes and nonfinite logits',
    () async {
      final service = LocalObjectDetectionService(
        channel: channel,
        assets: SemanticTestAssets(),
      );
      addTearDown(service.dispose);
      await service.ensureReady();
      for (var variant = 0; variant < 4; variant++) {
        missingOutput = variant == 0;
        badOutputHash = variant == 1;
        badOutputBytes = variant == 2;
        badLogits = variant == 3;
        await expectLater(
          service.detect(frame),
          throwsA(isA<InferenceException>()),
        );
      }
    },
  );

  test(
    'failed essential readiness rolls back complete graph without stale semantic config',
    () async {
      final service = LocalObjectDetectionService(
        channel: channel,
        assets: SemanticTestAssets(),
        mode: DetectionMode.general22,
      );
      addTearDown(service.dispose);
      await service.ensureReady();
      badReadyHash = true;
      await expectLater(
        service.switchMode(DetectionMode.priority4),
        throwsA(isA<InferenceException>()),
      );
      expect(service.activeMode, DetectionMode.general22);
      final response = await service.detect(frame);
      expect(response.segmentation, isNull);
      expect(initializations.map((args) => args['mode_id']), [
        'complete',
        'essential',
        'complete',
      ]);
    },
  );

  test(
    'mode switch cancels in-flight semantics and waits before loading complete',
    () async {
      final service = LocalObjectDetectionService(
        channel: channel,
        assets: SemanticTestAssets(),
      );
      addTearDown(service.dispose);
      blockedInference = Completer<void>();
      inferenceStarted = Completer<void>();
      final pending = service.detect(frame);
      final cancelled = expectLater(
        pending,
        throwsA(
          isA<InferenceException>().having((e) => e.code, 'code', 'cancelled'),
        ),
      );
      await inferenceStarted!.future;
      final switching = service.switchMode(DetectionMode.general22);
      await Future<void>.delayed(Duration.zero);
      expect(initializations.length, 1);
      await expectLater(
        service.detect(frame),
        throwsA(
          isA<InferenceException>().having(
            (e) => e.code,
            'code',
            'switching_model',
          ),
        ),
      );
      blockedInference!.complete();
      await cancelled;
      await switching;
      blockedInference = inferenceStarted = null;
      expect(service.activeMode, DetectionMode.general22);
      expect((await service.detect(frame)).segmentation, isNull);
    },
  );
}
