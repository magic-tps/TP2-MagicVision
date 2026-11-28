import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:mi_app/core/config/campus_contract.dart';
import 'package:mi_app/core/config/detection_mode.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/services/cerm_detection_mapper.dart';
import 'package:mi_app/core/services/inference_exception.dart';
import 'package:mi_app/core/services/inference_image_processor.dart';
import 'package:mi_app/core/config/inference_image_config.dart';
import 'package:mi_app/core/services/local_object_detection_service.dart';
import 'package:mi_app/core/services/local_yolo_processing.dart';
import 'package:mi_app/core/services/object_detection_factory.dart';
import 'package:mi_app/core/services/risk_assessment_service.dart';
import 'package:mi_app/core/services/vision_analysis_service.dart';
import 'inference_test.dart' as fixtures;
import 'package:mi_app/camera/camera_pixel_frame.dart';

class PixelTestCamera extends fixtures.FakeCamera {
  PixelTestCamera({this.stale = false});
  final bool stale;
  int jpegCalls = 0;
  Completer<CameraPixelFrame?>? pendingPixels;
  final pixelRequested = Completer<void>();
  @override
  Future<Uint8List> captureFrame() async {
    jpegCalls++;
    return super.captureFrame();
  }

  @override
  Future<CameraPixelFrame?> capturePixels() async {
    if (!pixelRequested.isCompleted) pixelRequested.complete();
    if (pendingPixels != null) return pendingPixels!.future;
    return CameraPixelFrame(
      width: 2,
      height: 2,
      format: CameraPixelFormat.nv21,
      planes: [
        CameraPixelPlane(
          Uint8List.fromList([81, 81, 81, 81, 240, 90]),
          rowStride: 2,
        ),
      ],
      timestamp: DateTime.now().toUtc().subtract(
        Duration(minutes: stale ? 1 : 0),
      ),
    );
  }
}

class ModelAssets extends CachingAssetBundle {
  ModelAssets({
    this.labelsOverride,
    this.missing = false,
    this.disableEstimates = false,
  });
  final String? labelsOverride;
  final bool missing;
  final bool disableEstimates;
  @override
  Future<ByteData> load(String key) async {
    if (missing) throw const FileSystemException('Missing model config');
    var bytes = key.endsWith('labels.txt') && labelsOverride != null
        ? Uint8List.fromList(utf8.encode(labelsOverride!))
        : await File(key).readAsBytes();
    if (disableEstimates && key.endsWith('depth_config.json')) {
      final config = jsonDecode(utf8.decode(bytes)) as Map<String, dynamic>;
      config.remove('pretrained_metric_scale');
      bytes = Uint8List.fromList(utf8.encode(jsonEncode(config)));
    }
    return ByteData.sublistView(bytes);
  }
}

class NoNetwork extends HttpOverrides {
  @override
  HttpClient createHttpClient(SecurityContext? context) =>
      throw StateError('Network forbidden');
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const channel = MethodChannel('magicvision/local_inference');
  late LocalModelConfig config;
  late Uint8List imageBytes;
  late int initializations, inferences;
  Completer<void>? blockInference;
  PlatformException? runtimeFailure;
  bool wrongTensor = false;
  bool skipDepth = false, emptyOutput = false;
  final messenger =
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;

  Uint8List rows(List<List<double>> rows) {
    final data = ByteData(300 * 6 * 4);
    for (var row = 0; row < rows.length; row++) {
      for (var col = 0; col < 6; col++) {
        data.setFloat32((row * 6 + col) * 4, rows[row][col], Endian.little);
      }
    }
    return data.buffer.asUint8List();
  }

  setUp(() {
    config = LocalModelConfig.parse(
      File('assets/models/general22/model_config.json').readAsStringSync(),
      File('assets/models/general22/labels.txt').readAsStringSync(),
    );
    imageBytes = Uint8List.fromList(
      img.encodePng(img.Image(width: 640, height: 360)),
    );
    initializations = 0;
    inferences = 0;
    blockInference = null;
    runtimeFailure = null;
    wrongTensor = false;
    skipDepth = false;
    emptyOutput = false;
    messenger.setMockMethodCallHandler(channel, (call) async {
      if (call.method == 'initialize') {
        initializations++;
        if (runtimeFailure != null) throw runtimeFailure!;
        return {
          'model_sha256': config.modelHash,
          'mode_id': DetectionMode.general22.id,
          'model_asset': DetectionMode.general22.modelAsset,
          'detector_class_count': 22,
          'runtime': 'onnxruntime',
          'depth_model_sha256': jsonDecode(
            File('assets/models/depth_config.json').readAsStringSync(),
          )['onnx_sha256'],
          'depth_output_shape': [1, 1, 640, 640],
          'runtime_version': '1.23.2',
          'execution_provider': 'CPUExecutionProvider',
          'input_shape': config.inputShape,
          'output_shape': config.outputShape,
        };
      }
      if (call.method == 'infer') {
        inferences++;
        expect(
          (call.arguments['tensor'] as Uint8List).length,
          1 * 3 * 640 * 640 * 4,
        );
        if (blockInference != null) await blockInference!.future;
        if (runtimeFailure != null) throw runtimeFailure!;
        return {
          'request_id': call.arguments['request_id'],
          'model_sha256': config.modelHash,
          'mode_id': DetectionMode.general22.id,
          'output': wrongTensor
              ? Uint8List(4)
              : emptyOutput
              ? rows([])
              : rows([
                  [160, 280, 480, 500, .9, 6],
                ]),
          'output_shape': config.outputShape,
          'inference_ms': 10.0,
          'segmentation_ms': 0.0,
          if (!skipDepth)
            'depth_output':
                (ByteData(640 * 640 * 4)
                      ..buffer.asFloat32List().fillRange(0, 640 * 640, 2.0))
                    .buffer
                    .asUint8List(),
          'depth_output_shape': [1, 1, 640, 640],
          'depth_ms': skipDepth ? 0.0 : 12.0,
          'depth_skipped': skipDepth,
        };
      }
      return null;
    });
  });
  tearDown(() {
    messenger.setMockMethodCallHandler(channel, null);
  });

  test(
    'optional direct path bypasses JPEG capture and retains complete detector plus Depth',
    () async {
      final camera = PixelTestCamera();
      final service = VisionAnalysisService(
        camera: camera,
        objectDetectionService: LocalObjectDetectionService(
          mode: DetectionMode.general22,
          channel: channel,
          assets: ModelAssets(),
        ),
        logger: fixtures.MemoryLogger(),
      )..preferDirectFrames = true;
      final result = await service.analyzeCurrentFrame();
      expect(result, isNotNull);
      expect(camera.jpegCalls, 0);
      expect(inferences, 1);
      expect(service.lastCapture!.image.captureEncoding, 'nv21');
      expect(service.lastResponse!.performance!['depth_skipped'], isFalse);
      expect(result!.description, contains('2 metros estimados'));
      service.dispose();
      camera.dispose();
    },
  );
  test('stale direct frame is rejected before any inference', () async {
    final camera = PixelTestCamera(stale: true);
    final service = VisionAnalysisService(
      camera: camera,
      objectDetectionService: LocalObjectDetectionService(
        mode: DetectionMode.general22,
        channel: channel,
        assets: ModelAssets(),
      ),
      logger: fixtures.MemoryLogger(),
    )..preferDirectFrames = true;
    expect(await service.analyzeCurrentFrame(), isNull);
    expect(inferences, 0);
    expect(service.lastCapture, isNull);
    service.dispose();
    camera.dispose();
  });
  test(
    'cancelling direct capture never starts a fallback JPEG from the old camera',
    () async {
      final camera = PixelTestCamera()
        ..pendingPixels = Completer<CameraPixelFrame?>();
      final service = VisionAnalysisService(
        camera: camera,
        objectDetectionService: LocalObjectDetectionService(
          mode: DetectionMode.general22,
          channel: channel,
          assets: ModelAssets(),
        ),
        logger: fixtures.MemoryLogger(),
      )..preferDirectFrames = true;
      final pending = service.analyzeCurrentFrame();
      await camera.pixelRequested.future;
      service.cancelAnalysis();
      camera.pendingPixels!.complete(null);
      expect(await pending, isNull);
      expect(camera.jpegCalls, 0);
      expect(inferences, 0);
      service.dispose();
      camera.dispose();
    },
  );

  test('default factory is local without API_BASE_URL', () {
    final service = createObjectDetectionService();
    expect(service, isA<LocalObjectDetectionService>());
    service.dispose();
    expect(
      () => createObjectDetectionService(mode: 'invalid'),
      throwsArgumentError,
    );
  });

  test(
    'assets contain Campus22 FP32 graph, all 22 labels and tensor shapes',
    () {
      expect(
        File('assets/models/general22/best.onnx').lengthSync(),
        config.json['onnx_size_bytes'],
      );
      expect(config.labels, campusClassNames);
      expect(config.labels.length, 22);
      expect(config.labels.last, 'fire_extinguisher');
      expect(config.json['taxonomy'], campusTaxonomy);
      expect(
        config.json['source_checkpoint'],
        contains('campus22_yolo26m_20260924T095615105578Z'),
      );
      expect(config.inputShape, [1, 3, 640, 640]);
      expect(config.outputShape, [1, 300, 6]);
      expect(config.json['output']['requires_nms'], false);
      expect(
        () => LocalModelConfig.parse(
          jsonEncode({...config.json, 'num_classes': 10}),
          config.labels.join('\n'),
        ),
        throwsFormatException,
      );
    },
  );

  test(
    'config rejects partial, reordered and incompatible Campus22 labels',
    () {
      final partial = config.labels.take(10).toList();
      expect(
        () => LocalModelConfig.parse(
          jsonEncode({...config.json, 'num_classes': 10, 'labels': partial}),
          partial.join('\n'),
        ),
        throwsFormatException,
      );
      final reordered = config.labels.reversed.toList();
      expect(
        () => LocalModelConfig.parse(
          jsonEncode({...config.json, 'labels': reordered}),
          reordered.join('\n'),
        ),
        throwsFormatException,
      );
      expect(
        () => LocalModelConfig.parse(
          jsonEncode({...config.json, 'taxonomy': 'other'}),
          config.labels.join('\n'),
        ),
        throwsFormatException,
      );
    },
  );

  test(
    'preprocessor is RGB NCHW float32 with finite normalized pixels and padding',
    () {
      final image = img.Image(width: 640, height: 360)
        ..clear(img.ColorRgb8(255, 0, 0));
      final prepared = prepareLocalTensor((
        Uint8List.fromList(img.encodePng(image)),
        config,
      ));
      final tensor = ByteData.sublistView(prepared.tensorBytes);
      final plane = 640 * 640;
      expect(
        [prepared.width, prepared.height, prepared.padLeft, prepared.padTop],
        [640, 360, 0, 140],
      );
      expect(tensor.lengthInBytes, plane * 3 * 4);
      expect(tensor.getFloat32(0, Endian.little), closeTo(114 / 255, 1e-7));
      expect(tensor.getFloat32(140 * 640 * 4, Endian.little), 1);
      expect(tensor.getFloat32((plane + 140 * 640) * 4, Endian.little), 0);
      var valid = true;
      for (var index = 0; index < tensor.lengthInBytes; index += 4) {
        final value = tensor.getFloat32(index, Endian.little);
        valid = valid && value.isFinite && value >= 0 && value <= 1;
      }
      expect(valid, isTrue);
    },
  );

  test(
    'current EXIF preparation feeds oriented dimensions to local letterbox',
    () async {
      final image = img.Image(width: 40, height: 20);
      image.exif.imageIfd.orientation = 6;
      final prepared = await const InferenceImageProcessor(
        InferenceImageConfig(),
      ).prepare(Uint8List.fromList(img.encodeJpg(image)));
      expect([prepared.width, prepared.height], [20, 40]);
      final local = prepareLocalTensor((prepared.bytes, config));
      expect(
        [local.width, local.height, local.padLeft, local.padTop],
        [20, 40, 160, 0],
      );
    },
  );

  test(
    'postprocessor removes letterbox, normalizes boxes and retains class score',
    () {
      final image = prepareLocalTensor((imageBytes, config));
      final detections = decodeLocalDetections((
        rows([
          [160, 140, 480, 500, .9, 6],
        ]),
        image,
        config,
      ));
      final detection = detections.single;
      expect(detection.classId, 6);
      expect(detection.label, 'pothole');
      expect(detection.confidence, closeTo(.9, 1e-7));
      expect(detection.bbox.toJson(), {
        'left': .25,
        'top': 0.0,
        'right': .75,
        'bottom': 1.0,
      });
    },
  );

  test(
    'NMS-free output preserves overlapping detections and filters malformed rows',
    () {
      final image = prepareLocalTensor((imageBytes, config));
      final result = decodeLocalDetections((
        rows([
          [10, 150, 100, 250, .9, 0],
          [11, 151, 101, 251, .8, 0],
          [10, 150, 100, 250, .3, 0],
          [10, 150, 100, 250, 1.1, 0],
          [10, 150, 100, 250, .9, 22],
          [10, 150, 100, 250, .9, .5],
          [double.nan, 150, 100, 250, .9, 0],
          [10, double.infinity, 100, 250, .9, 0],
          [100, 150, 10, 250, .9, 0],
          [10, 0, 100, 10, .9, 0],
        ]),
        image,
        config,
      ));
      expect(result.length, 2);
      expect(
        () => decodeLocalDetections((Uint8List(4), image, config)),
        throwsA(
          isA<InferenceException>().having(
            (e) => e.code,
            'code',
            'unexpected_tensor',
          ),
        ),
      );
    },
  );

  test(
    'all 22 IDs retain canonical labels through DTO, CERM and risk assessment',
    () {
      final image = prepareLocalTensor((imageBytes, config));
      final detections = decodeLocalDetections((
        rows(
          List.generate(
            22,
            (id) => <double>[160, 280, 480, 500, .9, id.toDouble()],
          ),
        ),
        image,
        config,
      ));
      expect(
        detections.map((d) => d.classId).toSet(),
        List.generate(22, (id) => id).toSet(),
      );
      for (final detection in detections) {
        expect(detection.label, campusClassNames[detection.classId]);
        final response = DetectionResponse(
          requestId: 'class-${detection.classId}',
          processingTimeMs: 0,
          imageWidth: image.width,
          imageHeight: image.height,
          detections: [detection],
        );
        final mapped = const CermDetectionMapper().map(response);
        expect(mapped.detections.single.label, detection.label);
        final analysis = RiskAssessmentService().assess(
          mapped.detections,
          source: 'local_onnx',
        );
        expect(analysis.source, 'local_onnx');
        expect(analysis.speechText, isNotEmpty);
      }
    },
  );

  test(
    'initializes and warms the same native session once for repeated captures',
    () async {
      final service = LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(),
      );
      addTearDown(service.dispose);
      await Future.wait([service.ensureReady(), service.ensureReady()]);
      final first = await service.detect(imageBytes, requestId: 'first');
      await service.detect(imageBytes, requestId: 'second');
      expect(initializations, 1);
      expect(inferences, 2);
      expect(first.performance?['runtime'], 'onnxruntime');
      expect(first.performance?['image_height'], 360);
      expect(first.modelVersion, config.sourceHash);
      expect(first.detections.single.distanceRawM, 2);
      expect(first.detections.single.distanceM, isNull);
      expect(first.detections.single.depthStatus, 'estimated');
      expect(first.detections.single.approximateDistanceM, 2);
      expect(first.performance?['depth_ms'], 12);
      expect(first.performance?['depth_calibrated'], isFalse);
    },
  );

  test(
    'empty detections allow native to skip Depth without a dense map',
    () async {
      final service = LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(),
      );
      addTearDown(service.dispose);
      emptyOutput = true;
      skipDepth = true;
      final result = await service.detect(imageBytes);
      expect(result.detections, isEmpty);
      expect(result.performance?['depth_skipped'], isTrue);
      expect(result.performance?['depth_ms'], 0);
    },
  );

  test(
    'Depth cannot be skipped when this capture contains valid objects',
    () async {
      final service = LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(),
      );
      addTearDown(service.dispose);
      skipDepth = true;
      await expectLater(
        service.detect(imageBytes),
        throwsA(
          isA<InferenceException>().having(
            (error) => error.code,
            'code',
            'unexpected_tensor',
          ),
        ),
      );
    },
  );

  test(
    'a reused prepared tensor does not decode the preview JPEG again',
    () async {
      final service = LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(),
      );
      addTearDown(service.dispose);
      await service.ensureReady();
      final prepared = await const InferenceImageProcessor(
        InferenceImageConfig(),
      ).prepare(imageBytes, localModel: service.modelConfig);
      expect(prepared.localTensor, isNotNull);
      final previewWithoutEncodedPixels = PreparedInferenceImage(
        Uint8List(0),
        prepared.originalWidth,
        prepared.originalHeight,
        prepared.width,
        prepared.height,
        localTensor: prepared.localTensor,
      );
      final result = await service.detectPrepared(previewWithoutEncodedPixels);
      expect(result.detections.single.label, 'pothole');
      expect(
        [result.imageWidth, result.imageHeight],
        [prepared.width, prepared.height],
      );
    },
  );

  test(
    'missing pretrained scale metadata keeps raw Depth uncalibrated',
    () async {
      final service = LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(disableEstimates: true),
      );
      addTearDown(service.dispose);
      final result = await service.detect(imageBytes);
      expect(result.detections.single.distanceRawM, 2);
      expect(result.detections.single.depthStatus, 'uncalibrated');
      expect(result.detections.single.approximateDistanceM, isNull);
    },
  );

  test(
    'optimized letterbox retains every byte of the previous real-image tensor',
    () {
      final source = File(
        'tools/local_inference/artifacts/validation_image.jpg',
      ).readAsBytesSync();
      final reference = File(
        'tools/local_inference/artifacts/preprocess_reference_tensor.bin',
      ).readAsBytesSync();
      final actual = prepareLocalTensor((source, config)).tensorBytes;
      expect(actual.length, reference.length);
      var differences = 0;
      for (var index = 0; index < actual.length; index++) {
        if (actual[index] != reference[index]) differences++;
      }
      expect(differences, 0);
    },
  );

  test(
    'local DetectionResponse reaches unchanged CERM and AnalysisResult',
    () async {
      final service = LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(),
      );
      addTearDown(service.dispose);
      final response = await service.detect(imageBytes, requestId: 'cerm');
      final mapped = const CermDetectionMapper().map(response);
      final analysis = RiskAssessmentService().assess(
        mapped.detections,
        source: 'local_onnx',
      );
      expect(mapped.detections.single.label, 'pothole');
      expect(analysis.source, 'local_onnx');
      expect(analysis.riskLevel, 'alto');
      expect(analysis.speechText, isNotEmpty);
    },
  );

  test('local pipeline succeeds with HTTP clients forbidden', () async {
    final service = LocalObjectDetectionService(
      mode: DetectionMode.general22,
      assets: ModelAssets(),
    );
    addTearDown(service.dispose);
    await HttpOverrides.runWithHttpOverrides(() async {
      final response = await service.detect(imageBytes);
      expect(response.detections.single.label, 'pothole');
    }, NoNetwork());
  });

  test(
    'Vision preserves local timing logs and skips uploading state',
    () async {
      final camera = fixtures.FakeCamera();
      final logger = fixtures.MemoryLogger();
      final detector = LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(),
      );
      final vision = VisionAnalysisService(
        camera: camera,
        objectDetectionService: detector,
        logger: logger,
      );
      addTearDown(vision.dispose);
      final states = <InferenceState>[];
      vision.addListener(() => states.add(vision.state));
      final result = await vision.analyzeCurrentFrame();
      expect(result?.source, 'local_onnx');
      expect(states, isNot(contains(InferenceState.uploading)));
      final event = logger.events.single;
      for (final key in [
        'capture_ms',
        'preprocess_ms',
        'inference_ms',
        'postprocess_ms',
        'cerm_ms',
        'total_ms',
      ]) {
        expect(event[key], isA<num>());
      }
      expect(event['network_latency_ms'], isNull);
      expect(event['cloud_inference_ms'], isNull);
    },
  );

  test(
    'startup reports a disconnected USB camera after model warmup',
    () async {
      final camera = fixtures.FakeCamera(ready: false);
      final vision = VisionAnalysisService(
        camera: camera,
        objectDetectionService: LocalObjectDetectionService(
          mode: DetectionMode.general22,
          assets: ModelAssets(),
        ),
        logger: fixtures.MemoryLogger(),
      );
      addTearDown(camera.dispose);
      addTearDown(vision.dispose);
      await vision.initialize();
      expect(initializations, 1);
      expect(vision.state, InferenceState.cameraDisconnected);
    },
  );

  test('model startup failure leaves camera consumers available', () async {
    final camera = fixtures.FakeCamera();
    final vision = VisionAnalysisService(
      camera: camera,
      objectDetectionService: LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(),
      ),
      logger: fixtures.MemoryLogger(),
    );
    addTearDown(camera.dispose);
    addTearDown(vision.dispose);
    runtimeFailure = PlatformException(
      code: 'model_corrupt',
      message: 'corrupt model',
    );
    await vision.initialize();
    expect(vision.state, InferenceState.error);
    expect(await camera.captureFrame(), isNotEmpty);
  });

  test(
    'cancelled inference blocks overlap until native return and discards result',
    () async {
      final service = LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(),
      );
      addTearDown(service.dispose);
      await service.ensureReady();
      blockInference = Completer<void>();
      final action = service.detect(imageBytes);
      final failure = expectLater(
        action,
        throwsA(
          isA<InferenceException>().having((e) => e.code, 'code', 'cancelled'),
        ),
      );
      while (inferences == 0) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }
      service.cancel();
      await expectLater(
        service.detect(imageBytes),
        throwsA(
          isA<InferenceException>().having((e) => e.code, 'code', 'busy'),
        ),
      );
      blockInference!.complete();
      await failure;
      await service.detect(imageBytes);
      expect(initializations, 1);
    },
  );

  test(
    'missing assets and incorrect labels fail before native initialization',
    () async {
      for (final assets in [
        ModelAssets(missing: true),
        ModelAssets(labelsOverride: 'wrong'),
      ]) {
        final service = LocalObjectDetectionService(
          mode: DetectionMode.general22,
          assets: assets,
        );
        await expectLater(
          service.ensureReady(),
          throwsA(isA<InferenceException>()),
        );
        service.dispose();
      }
      expect(initializations, 0);
    },
  );

  test(
    'corrupt model, runtime error, invalid image and output surface failures',
    () async {
      final service = LocalObjectDetectionService(
        mode: DetectionMode.general22,
        assets: ModelAssets(),
      );
      addTearDown(service.dispose);
      runtimeFailure = PlatformException(
        code: 'model_corrupt',
        message: 'corrupt model',
      );
      await expectLater(
        service.ensureReady(),
        throwsA(
          isA<InferenceException>().having(
            (e) => e.code,
            'code',
            'model_corrupt',
          ),
        ),
      );
      runtimeFailure = null;
      await service.ensureReady();
      await expectLater(
        service.detect(Uint8List.fromList([1, 2])),
        throwsA(isA<InferenceException>()),
      );
      wrongTensor = true;
      await expectLater(
        service.detect(imageBytes),
        throwsA(
          isA<InferenceException>().having(
            (e) => e.code,
            'code',
            'unexpected_tensor',
          ),
        ),
      );
      wrongTensor = false;
      runtimeFailure = PlatformException(code: 'runtime_failure');
      await expectLater(
        service.detect(imageBytes),
        throwsA(
          isA<InferenceException>().having(
            (e) => e.code,
            'code',
            'runtime_failure',
          ),
        ),
      );
    },
  );

  test('PC real model output fixture maps to Flutter DTO and CERM', () {
    final artifacts = 'tools/local_inference/artifacts';
    final bytes = File('$artifacts/validation_image.jpg').readAsBytesSync();
    final image = prepareLocalTensor((bytes, config));
    final output = File('$artifacts/validation_output.bin').readAsBytesSync();
    final detections = decodeLocalDetections((output, image, config));
    expect(detections, isNotEmpty);
    final fixture =
        jsonDecode(
              File('$artifacts/validation_fixture.json').readAsStringSync(),
            )
            as Map<String, dynamic>;
    final expectedIds = (fixture['onnx'] as List)
        .map((row) => ((row as List)[5] as num).toInt())
        .toList();
    expect(detections.map((d) => d.classId).toList(), expectedIds);
    expect(detections.any((d) => d.classId >= 10), isTrue);
    expect(
      detections.every((d) => config.labels[d.classId] == d.label),
      isTrue,
    );
    // Fixture was inferred on PC, not through the mocked Android runtime.
    expect(detections.first.bbox.left, inInclusiveRange(0, 1));
    final response = DetectionResponse(
      requestId: 'real-pc-fixture',
      processingTimeMs: 0,
      imageWidth: image.width,
      imageHeight: image.height,
      detections: detections,
    );
    final mapped = const CermDetectionMapper().map(response);
    expect(
      RiskAssessmentService()
          .assess(mapped.detections, source: 'local_onnx')
          .speechText,
      isNotEmpty,
    );
  });
}
