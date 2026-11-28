import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/config/campus_contract.dart';
import 'package:mi_app/core/config/detection_mode.dart';
import 'package:mi_app/core/config/detector_class_contract.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/config/semantic_model_config.dart';
import 'package:mi_app/core/services/detection_policy.dart';
import 'package:mi_app/core/services/inference_exception.dart';
import 'package:mi_app/core/services/inference_image_processor.dart';
import 'package:mi_app/core/services/local_object_detection_service.dart';
import 'package:mi_app/core/services/local_yolo_processing.dart';
import 'package:mi_app/core/services/vision_analysis_service.dart';

import 'inference_test.dart' as fixtures;

class _TrackingCamera extends fixtures.FakeCamera {
  int captures = 0;
  int initializations = 0;

  @override
  Future<void> initialize() async {
    initializations++;
  }

  @override
  Future<Uint8List> captureFrame() async {
    captures++;
    return super.captureFrame();
  }
}

class _ModeAssets extends CachingAssetBundle {
  _ModeAssets() {
    final legacyPath = File(DetectionMode.general22.configAsset).existsSync()
        ? DetectionMode.general22.configAsset
        : 'assets/models/model_config.json';
    final legacy = jsonDecode(File(legacyPath).readAsStringSync()) as Map;
    for (final mode in DetectionMode.values) {
      final data = Map<String, dynamic>.from(legacy);
      if (mode == DetectionMode.priority4) {
        data
          ..['taxonomy'] = detectorFourTaxonomy
          ..['canonical_taxonomy'] = campusTaxonomy
          ..['num_classes'] = 4
          ..['labels'] = detectorFourNames
          ..['model_to_canonical_class_ids'] = detectorFourCanonicalIds
          ..['onnx_sha256'] = List.filled(64, '4').join()
          ..['source_sha256'] = List.filled(64, '5').join();
      }
      contents[mode.configAsset] = jsonEncode(data);
      contents[mode.labelsAsset] = '${(data['labels'] as List).join('\n')}\n';
    }
    contents['assets/models/depth_config.json'] = File(
      'assets/models/depth_config.json',
    ).readAsStringSync();
    contents[SemanticModelConfig.configAsset] = File(
      SemanticModelConfig.configAsset,
    ).readAsStringSync();
  }

  final contents = <String, String>{};

  @override
  Future<ByteData> load(String key) async =>
      ByteData.sublistView(Uint8List.fromList(utf8.encode(contents[key]!)));
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const channel = MethodChannel('magicvision/local_inference');
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
  late _ModeAssets assets;
  late List<String> operations;
  late Set<String> failModes;
  Map<String, dynamic>? nativeConfig;
  Map<String, dynamic>? nativeSegmentationConfig;
  String? nativeMode;
  Completer<void>? inferGate;
  Completer<void>? initializeGate;
  Completer<void>? inferStarted;
  Completer<void>? switchStarted;

  final prepared = PreparedInferenceImage(
    Uint8List(0),
    640,
    640,
    640,
    640,
    localTensor: LocalTensorImage(
      Uint8List(1 * 3 * 640 * 640 * 4),
      640,
      640,
      1,
      0,
      0,
    ),
  );

  Matcher failure(String code) =>
      isA<InferenceException>().having((error) => error.code, 'code', code);

  setUp(() {
    assets = _ModeAssets();
    operations = [];
    failModes = {};
    nativeConfig = null;
    nativeSegmentationConfig = null;
    nativeMode = null;
    inferGate = null;
    initializeGate = null;
    inferStarted = null;
    switchStarted = null;
    messenger.setMockMethodCallHandler(channel, (call) async {
      final args = call.arguments as Map?;
      if (call.method == 'initialize') {
        final mode = args!['mode_id'] as String;
        operations.add('initialize:$mode');
        final descriptor = DetectionMode.fromId(mode);
        expect(args['model_asset'], descriptor.modelAsset);
        expect(args['config_asset'], descriptor.configAsset);
        expect(args['labels_asset'], descriptor.labelsAsset);
        expect(args.containsKey('segmentation_config'), mode == 'essential');
        if (mode == 'complete') {
          switchStarted?.complete();
          await initializeGate?.future;
        }
        if (failModes.contains(mode)) {
          throw PlatformException(
            code: 'model_corrupt',
            message: 'Invalid graph',
          );
        }
        nativeMode = mode;
        nativeConfig = Map<String, dynamic>.from(args['config'] as Map);
        nativeSegmentationConfig = mode == 'essential'
            ? Map<String, dynamic>.from(args['segmentation_config'] as Map)
            : null;
        final depth = args['depth_config'] as Map;
        return {
          'mode_id': mode,
          'model_asset': descriptor.modelAsset,
          'detector_class_count': nativeConfig!['num_classes'],
          'model_sha256': nativeConfig!['onnx_sha256'],
          'runtime': 'onnxruntime',
          'runtime_version': '1.23.2',
          'execution_provider': 'CPUExecutionProvider',
          'input_shape': [1, 3, 640, 640],
          'output_shape': [1, 300, 6],
          'depth_model_sha256': depth['onnx_sha256'],
          'depth_output_shape': [1, 1, 640, 640],
          if (nativeSegmentationConfig != null)
            'segmentation_model_sha256':
                nativeSegmentationConfig!['onnx_sha256'],
          if (nativeSegmentationConfig != null)
            'segmentation_output_shape':
                nativeSegmentationConfig!['output']['shape'],
        };
      }
      if (call.method == 'infer') {
        final mode = nativeMode!;
        final hash = nativeConfig!['onnx_sha256'];
        expect(args!['mode_id'], mode);
        expect(args['model_sha256'], hash);
        expect(
          args.containsKey('segmentation_model_sha256'),
          mode == 'essential',
        );
        if (mode == 'essential') {
          expect(
            args['segmentation_model_sha256'],
            nativeSegmentationConfig!['onnx_sha256'],
          );
        }
        operations.add('infer:$mode');
        inferStarted?.complete();
        await inferGate?.future;
        final output = ByteData(300 * 6 * 4);
        final row = [
          10.0,
          20.0,
          100.0,
          150.0,
          .9,
          mode == 'essential' ? 3.0 : 14.0,
        ];
        for (var index = 0; index < row.length; index++) {
          output.setFloat32(index * 4, row[index], Endian.little);
        }
        final semanticOutput = ByteData(4 * 80 * 80 * 4);
        if (mode == 'essential') {
          // Actual float logits: only door4 is positive. The service must clip
          // those predicted pixels to the matching accepted door13 box.
          for (var index = 0; index < 4 * 80 * 80; index++) {
            semanticOutput.setFloat32(
              index * 4,
              index >= 3 * 80 * 80 ? 20 : -20,
              Endian.little,
            );
          }
        }
        return {
          'request_id': args['request_id'],
          'model_sha256': hash,
          'mode_id': mode,
          'output': output.buffer.asUint8List(),
          'output_shape': [1, 300, 6],
          'inference_ms': 1.0,
          'depth_output': Float32List.fromList(
            List.filled(640 * 640, 2),
          ).buffer.asUint8List(),
          'depth_output_shape': [1, 1, 640, 640],
          'depth_ms': 2.0,
          'depth_skipped': false,
          'segmentation_ms': mode == 'essential' ? 3.0 : 0.0,
          if (mode == 'essential')
            'segmentation_output': semanticOutput.buffer.asUint8List(),
          if (mode == 'essential')
            'segmentation_output_shape':
                nativeSegmentationConfig!['output']['shape'],
          if (mode == 'essential')
            'segmentation_model_sha256':
                nativeSegmentationConfig!['onnx_sha256'],
        };
      }
      return null;
    });
  });

  tearDown(() => messenger.setMockMethodCallHandler(channel, null));

  test('packaged model identities, labels and policies match each mode', () {
    final hashes = <String>{};
    for (final mode in DetectionMode.values) {
      final config = LocalModelConfig.parse(
        File(mode.configAsset).readAsStringSync(),
        File(mode.labelsAsset).readAsStringSync(),
      );
      final policy = DetectionPolicy.parse(
        File(mode.confidencePolicyAsset).readAsStringSync(),
      );
      expect(config.canonicalClassIds, mode.classIds);
      expect(config.labels.length, mode.classIds.length);
      expect(
        File(mode.modelAsset).lengthSync(),
        config.json['onnx_size_bytes'],
      );
      expect(policy.modelSourceHash, config.sourceHash);
      hashes.add(config.modelHash);
    }
    expect(hashes.length, 2);
  });

  test(
    'default loads the four-class graph and maps door to canonical 13',
    () async {
      final detector = LocalObjectDetectionService(assets: assets);
      addTearDown(detector.dispose);
      final response = await detector.detectPrepared(prepared);
      expect(detector.activeMode, DetectionMode.priority4);
      expect(detector.modelConfig!.labels.length, 4);
      expect(response.detections.single.classId, 13);
      expect(response.detections.single.label, 'door');
      expect(response.performance!['detector_mode'], 'essential');
      expect(response.detections.single.distanceRawM, 2);
      expect(response.segmentation, isNotNull);
      expect(response.segmentation!.classIds.any((id) => id == 4), isTrue);
      expect(
        response.segmentation!.classIds
            .where((id) => id != 0)
            .every((id) => id == 4),
        isTrue,
      );
      // The semantic model also predicts the door outside the detector box.
      expect(response.segmentation!.classIds.first, 4);
      expect(response.performance!['segmentation_ms'], 3.0);
      expect(DetectionMode.fromId(null), DetectionMode.priority4);
      expect(DetectionMode.fromId('complete'), DetectionMode.general22);
    },
  );

  test(
    'switch waits for native return and cancels old-model delivery',
    () async {
      final detector = LocalObjectDetectionService(assets: assets);
      addTearDown(detector.dispose);
      await detector.ensureReady();
      inferGate = Completer<void>();
      inferStarted = Completer<void>();
      final oldFrame = detector.detectPrepared(prepared);
      final cancelled = expectLater(oldFrame, throwsA(failure('cancelled')));
      await inferStarted!.future;
      final switched = detector.switchMode(DetectionMode.general22);
      await expectLater(
        detector.detectPrepared(prepared),
        throwsA(failure('switching_model')),
      );
      expect(operations, ['initialize:essential', 'infer:essential']);
      inferGate!.complete();
      await cancelled;
      await switched;
      inferGate = null;
      inferStarted = null;
      final response = await detector.detectPrepared(prepared);
      expect(response.detections.single.classId, 14);
      expect(response.detections.single.label, 'glass_door');
      expect(response.segmentation, isNull);
      expect(response.performance!['segmentation_ms'], 0.0);
      expect(detector.modelConfig!.labels.length, 22);
      expect(operations, [
        'initialize:essential',
        'infer:essential',
        'initialize:complete',
        'infer:complete',
      ]);
    },
  );

  test(
    'consecutive selections serialize and finish with the last graph',
    () async {
      final detector = LocalObjectDetectionService(assets: assets);
      addTearDown(detector.dispose);
      await detector.ensureReady();
      initializeGate = Completer<void>();
      switchStarted = Completer<void>();
      final complete = detector.switchMode(DetectionMode.general22);
      await switchStarted!.future;
      final essential = detector.switchMode(DetectionMode.priority4);
      expect(detector.isSwitching, isTrue);
      initializeGate!.complete();
      await Future.wait([complete, essential]);
      expect(detector.activeMode, DetectionMode.priority4);
      expect(detector.isSwitching, isFalse);
      expect(operations, [
        'initialize:essential',
        'initialize:complete',
        'initialize:essential',
      ]);
      final response = await detector.detectPrepared(prepared);
      expect(response.segmentation, isNotNull);
      expect(response.segmentation!.classIds.any((id) => id == 4), isTrue);
    },
  );

  test(
    'failed selection reconfirms the previous graph and remains usable',
    () async {
      final detector = LocalObjectDetectionService(assets: assets);
      addTearDown(detector.dispose);
      await detector.ensureReady();
      failModes.add('complete');
      await expectLater(
        detector.switchMode(DetectionMode.general22),
        throwsA(failure('model_corrupt')),
      );
      expect(detector.activeMode, DetectionMode.priority4);
      final response = await detector.detectPrepared(prepared);
      expect(response.detections.single.classId, 13);
      expect(response.segmentation, isNotNull);
      expect(
        response.segmentation!.modelHash,
        nativeSegmentationConfig!['onnx_sha256'],
      );
      expect(operations, [
        'initialize:essential',
        'initialize:complete',
        'initialize:essential',
        'infer:essential',
      ]);
    },
  );

  test(
    'rollback failure clears readiness and permits a later recovery',
    () async {
      final detector = LocalObjectDetectionService(assets: assets);
      addTearDown(detector.dispose);
      await detector.ensureReady();
      failModes.addAll(['complete', 'essential']);
      await expectLater(
        detector.switchMode(DetectionMode.general22),
        throwsA(failure('model_rollback_failed')),
      );
      expect(detector.modelConfig, isNull);
      failModes.clear();
      await detector.switchMode(DetectionMode.general22);
      expect(detector.activeMode, DetectionMode.general22);
      expect(detector.modelConfig!.labels.length, 22);
      final recovered = await detector.detectPrepared(prepared);
      expect(recovered.segmentation, isNull);
      expect(recovered.performance!['segmentation_ms'], 0.0);
    },
  );

  test('switch invalidates an idle previous analysis before loading', () async {
    final camera = _TrackingCamera();
    final detector = LocalObjectDetectionService(assets: assets);
    final vision = VisionAnalysisService(
      camera: camera,
      objectDetectionService: detector,
      logger: fixtures.MemoryLogger(),
    );
    addTearDown(vision.dispose);
    addTearDown(camera.dispose);
    await vision.initialize();
    final oldResult = await vision.analyzeCurrentFrame();
    expect(oldResult, isNotNull);
    expect(vision.lastCapture, isNotNull);
    initializeGate = Completer<void>();
    switchStarted = Completer<void>();
    final switched = vision.switchDetectionMode(DetectionMode.general22);
    expect(vision.lastResponse, isNull);
    expect(vision.lastImage, isNull);
    expect(vision.lastCapture, isNull);
    expect(vision.isResultCurrent(oldResult!), isFalse);
    await switchStarted!.future;
    expect(await vision.analyzeCurrentFrame(), isNull);
    expect(camera.captures, 1);
    initializeGate!.complete();
    await switched;
    expect(vision.lastCapture, isNull);
    expect(vision.activeMode, DetectionMode.general22);
  });

  test(
    'analysis switches before camera initialization and blocks capture',
    () async {
      final camera = _TrackingCamera();
      final detector = LocalObjectDetectionService(assets: assets);
      final vision = VisionAnalysisService(
        camera: camera,
        objectDetectionService: detector,
        logger: fixtures.MemoryLogger(),
      );
      addTearDown(vision.dispose);
      addTearDown(camera.dispose);
      initializeGate = Completer<void>();
      switchStarted = Completer<void>();
      final switched = vision.switchDetectionMode(DetectionMode.general22);
      await switchStarted!.future;
      expect(vision.isSwitchingDetectionMode, isTrue);
      expect(await vision.analyzeCurrentFrame(), isNull);
      expect(camera.captures, 0);
      expect(camera.initializations, 0);
      initializeGate!.complete();
      await switched;
      expect(vision.activeMode, DetectionMode.general22);
      await vision.initialize();
      expect(camera.initializations, 1);
      expect(operations, ['initialize:complete']);
    },
  );
}
