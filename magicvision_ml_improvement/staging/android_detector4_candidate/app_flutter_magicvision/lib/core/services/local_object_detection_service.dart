import 'dart:async';
import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:uuid/uuid.dart';
import '../config/local_model_config.dart';
import '../config/detection_mode.dart';
import '../config/semantic_model_config.dart';
import '../models/detection_response.dart';
import '../models/semantic_segmentation.dart';
import 'inference_exception.dart';
import 'inference_readiness_service.dart';
import 'inference_image_processor.dart';
import 'local_yolo_processing.dart';
import 'local_depth_processing.dart';
import 'local_semantic_processing.dart';
import 'object_detection_service.dart';

class LocalObjectDetectionService
    implements ObjectDetectionService, InferenceReadinessService {
  LocalObjectDetectionService({
    MethodChannel? channel,
    AssetBundle? assets,
    DetectionMode mode = DetectionMode.priority4,
  }) : _channel = channel ?? const MethodChannel('magicvision/local_inference'),
       _assets = assets ?? rootBundle,
       _mode = mode;
  final MethodChannel _channel;
  final AssetBundle _assets;
  LocalModelConfig? _config;
  Map<String, dynamic>? _depthConfig;
  SemanticModelConfig? _semanticConfig;
  bool _allowDepthEstimates = false;
  Future<void>? _initializing;
  Future<void> _switchTail = Future<void>.value();
  Completer<void>? _inferenceIdle;
  int _pendingSwitches = 0;
  DetectionMode _mode;
  bool _disposed = false, _busy = false;
  int _generation = 0;
  LocalModelConfig? get modelConfig => _config;
  DetectionMode get activeMode => _mode;
  bool get isSwitching => _pendingSwitches > 0;

  @override
  Future<void> ensureReady() {
    if (_disposed) {
      return Future.error(
        const InferenceException('disposed', 'Detector cerrado'),
      );
    }
    if (isSwitching) {
      return _switchTail.then((_) {
        if (_disposed) {
          throw const InferenceException('disposed', 'Detector cerrado');
        }
        if (_config == null) {
          throw const InferenceException(
            'model_missing',
            'Detector no disponible',
          );
        }
      });
    }
    if (_config != null) return Future.value();
    return _initializing ??= _initialize(_mode).whenComplete(() {
      _initializing = null;
    });
  }

  /// Cancels delivery immediately, then waits for the serial native operation.
  /// At no point does a frame use one model's graph and another model's labels.
  Future<void> switchMode(DetectionMode mode) {
    if (_disposed) {
      return Future.error(
        const InferenceException('disposed', 'Detector cerrado'),
      );
    }
    if (!isSwitching && mode == _mode) return ensureReady();
    cancel();
    _pendingSwitches++;
    final operation = _switchTail.then((_) => _performSwitch(mode));
    // A failed switch must not prevent a subsequent selection from recovering.
    _switchTail = operation.then<void>(
      (_) {},
      onError: (Object _, StackTrace __) {},
    );
    return operation.whenComplete(() => _pendingSwitches--);
  }

  Future<void> _performSwitch(DetectionMode mode) async {
    await _inferenceIdle?.future;
    try {
      await _initializing;
    } catch (_) {
      // A new selection may recover from a failed initial load.
    }
    if (_disposed) {
      throw const InferenceException('disposed', 'Detector cerrado');
    }
    if (_config != null && mode == _mode) return;
    final previousMode = _mode;
    final hadPreviousModel = _config != null;
    try {
      await _initialize(mode);
    } catch (error, stack) {
      // Native also rolls back its session. Reconfirm it here so a mismatched
      // readiness response cannot leave Dart paired with another graph.
      if (hadPreviousModel && !_disposed) {
        try {
          await _initialize(previousMode);
        } catch (_) {
          _config = null;
          _depthConfig = null;
          _semanticConfig = null;
          _allowDepthEstimates = false;
          throw const InferenceException(
            'model_rollback_failed',
            'No se pudo restaurar el detector. Selecciona el modo de nuevo',
          );
        }
      }
      Error.throwWithStackTrace(error, stack);
    }
  }

  Future<void> _initialize(DetectionMode mode) async {
    try {
      final config = LocalModelConfig.parse(
        await _assets.loadString(mode.configAsset),
        await _assets.loadString(mode.labelsAsset),
      );
      if (!listEquals(config.canonicalClassIds, mode.classIds)) {
        throw const InferenceException(
          'model_contract',
          'El modelo no corresponde al modo seleccionado',
        );
      }
      if (_disposed) {
        throw const InferenceException('disposed', 'Detector cerrado');
      }
      final semanticConfig = mode == DetectionMode.priority4
          ? SemanticModelConfig.parse(
              await _assets.loadString(SemanticModelConfig.configAsset),
            )
          : null;
      if (semanticConfig != null &&
          !listEquals(semanticConfig.inputShape, config.inputShape)) {
        throw const InferenceException(
          'model_contract',
          'Entrada semantica incompatible',
        );
      }
      final depthConfig = Map<String, dynamic>.from(
        jsonDecode(await _assets.loadString('assets/models/depth_config.json'))
            as Map,
      );
      if (depthConfig['model_name'] != 'YOLO26m Depth' ||
          depthConfig['precision'] != 'FP32' ||
          depthConfig['runtime_version'] != '1.23.2' ||
          depthConfig['distance_units'] != 'uncalibrated' ||
          depthConfig['camera_calibration'] != null ||
          !listEquals(
            depthConfig['input']['shape'] as List?,
            config.inputShape,
          ) ||
          !listEquals(depthConfig['output']['shape'] as List?, [
            1,
            1,
            640,
            640,
          ]) ||
          !RegExp(
            r'^[a-f0-9]{64}$',
          ).hasMatch(depthConfig['onnx_sha256'] as String)) {
        throw const InferenceException(
          'model_contract',
          'Contrato Depth incompatible',
        );
      }
      final ready = await _channel
          .invokeMapMethod<String, dynamic>('initialize', {
            'mode_id': mode.id,
            'model_asset': mode.modelAsset,
            'config_asset': mode.configAsset,
            'labels_asset': mode.labelsAsset,
            'config': config.json,
            'depth_config': depthConfig,
            if (semanticConfig != null)
              'segmentation_config': semanticConfig.json,
          });
      if (_disposed) {
        throw const InferenceException('disposed', 'Detector cerrado');
      }
      if (ready?['model_sha256'] != config.modelHash ||
          ready?['mode_id'] != mode.id ||
          ready?['model_asset'] != mode.modelAsset ||
          ready?['detector_class_count'] != config.labels.length ||
          ready?['runtime'] != 'onnxruntime' ||
          ready?['runtime_version'] != config.json['runtime_version'] ||
          ready?['execution_provider'] != 'CPUExecutionProvider' ||
          !listEquals(ready?['input_shape'] as List?, config.inputShape) ||
          !listEquals(ready?['output_shape'] as List?, config.outputShape)) {
        throw const InferenceException(
          'model_contract',
          'Sesion local incompatible',
        );
      }
      if (ready?['depth_model_sha256'] != depthConfig['onnx_sha256'] ||
          !listEquals(ready?['depth_output_shape'] as List?, [
            1,
            1,
            640,
            640,
          ])) {
        throw const InferenceException(
          'model_contract',
          'Sesión Depth incompatible',
        );
      }
      if (semanticConfig != null) {
        if (ready?['segmentation_model_sha256'] != semanticConfig.modelHash ||
            !_sameSemanticShape(
              ready?['segmentation_output_shape'],
              semanticConfig.outputShape,
            )) {
          throw const InferenceException(
            'model_contract',
            'Sesion semantica incompatible',
          );
        }
      } else if (ready?['segmentation_model_sha256'] != null ||
          ready?['segmentation_output_shape'] != null) {
        throw const InferenceException(
          'model_contract',
          'Segmentacion inesperada en modo completo',
        );
      }
      _mode = mode;
      _config = config;
      _depthConfig = depthConfig;
      _semanticConfig = semanticConfig;
      final calibration = depthConfig['pretrained_calibration'];
      // Only the inspected checkpoint's baked global metric scale permits an
      // estimate. This does not mark the phone camera as calibrated.
      _allowDepthEstimates =
          depthConfig['pretrained_metric_scale'] == true &&
          depthConfig['distance_estimation'] == 'model_estimate' &&
          depthConfig['source_sha256'] ==
              'c0ff310571f0f159436e95a2a4fa3f8c40e1fbf36fac66a211347bd189990165' &&
          calibration is Map &&
          calibration['cal_a'] == 1.0 &&
          calibration['cal_b'] == 1.630859375;
    } on InferenceException {
      rethrow;
    } on PlatformException catch (error) {
      throw InferenceException(
        error.code,
        error.message ?? 'No se pudo cargar ONNX',
      );
    } on MissingPluginException {
      throw const InferenceException(
        'unsupported_platform',
        'ONNX local requiere Android',
      );
    } on FormatException {
      throw const InferenceException(
        'model_contract',
        'Modelo y etiquetas incompatibles',
      );
    } catch (_) {
      throw const InferenceException(
        'model_missing',
        'Modelo local ausente o ilegible',
      );
    }
  }

  void _check(int generation) {
    if (_disposed || generation != _generation) {
      throw const InferenceException('cancelled', 'Analisis cancelado');
    }
  }

  @override
  Future<DetectionResponse> detect(
    Uint8List imageBytes, {
    String? requestId,
    void Function()? onProcessing,
  }) => _detect(imageBytes, requestId: requestId, onProcessing: onProcessing);

  /// Uses pixels prepared from the same captured JPEG, without a second decode.
  Future<DetectionResponse> detectPrepared(
    PreparedInferenceImage image, {
    String? requestId,
    void Function()? onProcessing,
  }) => _detect(
    image.bytes,
    preparedTensor: image.localTensor,
    requestId: requestId,
    onProcessing: onProcessing,
  );

  Future<DetectionResponse> _detect(
    Uint8List imageBytes, {
    LocalTensorImage? preparedTensor,
    String? requestId,
    void Function()? onProcessing,
  }) async {
    if (isSwitching) {
      throw const InferenceException(
        'switching_model',
        'Cambiando detector. Espera un momento',
      );
    }
    if (_busy) {
      throw const InferenceException('busy', 'Analisis local en curso');
    }
    if (_disposed) {
      throw const InferenceException('disposed', 'Detector cerrado');
    }
    _busy = true;
    _inferenceIdle = Completer<void>();
    final generation = _generation;
    final id = requestId ?? const Uuid().v4();
    final total = Stopwatch()..start();
    try {
      await ensureReady();
      _check(generation);
      final config = _config!;
      final semanticConfig = _semanticConfig;
      onProcessing?.call();
      final preprocess = Stopwatch()..start();
      final LocalTensorImage image =
          preparedTensor ??
          await compute<(Uint8List, LocalModelConfig), LocalTensorImage>(
            prepareLocalTensor,
            (imageBytes, config),
          );
      preprocess.stop();
      _check(generation);
      final channelTime = Stopwatch()..start();
      final result = await _channel.invokeMapMethod<String, dynamic>('infer', {
        'request_id': id,
        'model_sha256': config.modelHash,
        'mode_id': _mode.id,
        'tensor': image.tensorBytes,
        'confidence_threshold': config.confidence,
        'image_width': image.width,
        'image_height': image.height,
        'gain': image.gain,
        'pad_left': image.padLeft,
        'pad_top': image.padTop,
        if (semanticConfig != null)
          'segmentation_model_sha256': semanticConfig.modelHash,
      });
      channelTime.stop();
      _check(generation);
      if (result == null ||
          result['request_id'] != id ||
          result['model_sha256'] != config.modelHash ||
          result['mode_id'] != _mode.id ||
          result['output'] is! Uint8List ||
          !listEquals(result['output_shape'] as List?, config.outputShape) ||
          result['inference_ms'] is! num ||
          !(result['inference_ms'] as num).isFinite ||
          result['inference_ms'] < 0) {
        throw const InferenceException(
          'unexpected_tensor',
          'Respuesta local incompatible',
        );
      }
      final postprocess = Stopwatch()..start();
      final semanticBytes = result['segmentation_output'];
      if (result['segmentation_ms'] is! num ||
          !(result['segmentation_ms'] as num).isFinite ||
          result['segmentation_ms'] < 0 ||
          (semanticConfig != null
              ? semanticBytes is! Uint8List ||
                    semanticBytes.lengthInBytes != semanticConfig.outputBytes ||
                    result['segmentation_model_sha256'] !=
                        semanticConfig.modelHash ||
                    !_sameSemanticShape(
                      result['segmentation_output_shape'],
                      semanticConfig.outputShape,
                    )
              : semanticBytes != null ||
                    result['segmentation_model_sha256'] != null ||
                    result['segmentation_output_shape'] != null ||
                    result['segmentation_ms'] != 0)) {
        throw const InferenceException(
          'unexpected_tensor',
          'Respuesta semantica incompatible',
        );
      }
      final depthSkipped = result['depth_skipped'] == true;
      if ((!depthSkipped &&
              (result['depth_output'] is! Uint8List ||
                  !listEquals(result['depth_output_shape'] as List?, [
                    1,
                    1,
                    640,
                    640,
                  ]))) ||
          result['depth_ms'] is! num ||
          !(result['depth_ms'] as num).isFinite ||
          result['depth_ms'] < 0 ||
          (depthSkipped && result['depth_ms'] != 0)) {
        throw const InferenceException(
          'unexpected_tensor',
          'Respuesta Depth incompatible',
        );
      }
      final fused = await compute(_decodeAndFuse, (
        result['output'] as Uint8List,
        depthSkipped ? null : result['depth_output'] as Uint8List,
        semanticConfig == null ? null : semanticBytes as Uint8List,
        // Postprocessing uses only the coordinate reference, not the 4.9 MB
        // input tensor. Keep that buffer out of the isolate message.
        LocalTensorImage(
          Uint8List(0),
          image.width,
          image.height,
          image.gain,
          image.padLeft,
          image.padTop,
        ),
        config,
        semanticConfig,
        _allowDepthEstimates,
      ));
      postprocess.stop();
      _check(generation);
      total.stop();
      return DetectionResponse(
        requestId: id,
        processingTimeMs: total.elapsedMicroseconds / 1000,
        imageWidth: image.width,
        imageHeight: image.height,
        detections: fused.detections,
        segmentation: fused.segmentation,
        modelVersion: config.sourceHash,
        performance: {
          'preprocess_ms': preprocess.elapsedMicroseconds / 1000,
          'inference_ms': result['inference_ms'],
          'depth_ms': result['depth_ms'],
          'segmentation_ms': result['segmentation_ms'],
          if (semanticConfig != null)
            'segmentation_onnx_sha256': semanticConfig.modelHash,
          'depth_skipped': depthSkipped,
          'depth_model': 'YOLO26m Depth',
          'depth_onnx_sha256': _depthConfig!['onnx_sha256'],
          'depth_calibrated': false,
          'depth_estimation': _allowDepthEstimates
              ? 'model_estimate'
              : 'unavailable',
          'postprocess_ms': postprocess.elapsedMicroseconds / 1000,
          'detector_total_ms': total.elapsedMicroseconds / 1000,
          'channel_roundtrip_ms': channelTime.elapsedMicroseconds / 1000,
          'image_width': image.width,
          'image_height': image.height,
          'model_input_width': config.width,
          'model_input_height': config.height,
          'detections_count': fused.detections.length,
          'model_name': config.modelName,
          'detector_mode': _mode.id,
          'detector_class_count': config.labels.length,
          'runtime': 'onnxruntime',
          'runtime_version': config.json['runtime_version'],
          'execution_provider': 'CPUExecutionProvider',
          'onnx_sha256': config.modelHash,
        },
      );
    } on PlatformException catch (error) {
      throw InferenceException(error.code, error.message ?? 'Fallo ONNX local');
    } on MissingPluginException {
      throw const InferenceException(
        'unsupported_platform',
        'ONNX local requiere Android',
      );
    } finally {
      // Cancellation invalidates delivery, but does not release the gate until
      // the native call/isolate has returned. A new capture cannot overlap it.
      _busy = false;
      _inferenceIdle?.complete();
      _inferenceIdle = null;
    }
  }

  @override
  void cancel() {
    _generation++;
  }

  @override
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    cancel();
    unawaited(_release());
  }

  Future<void> _release() async {
    try {
      await _channel.invokeMethod<void>('dispose');
    } catch (_) {
      debugPrint('No se pudo liberar la sesion ONNX local');
    }
  }
}

class _DecodedLocalResult {
  const _DecodedLocalResult(this.detections, this.segmentation);
  final List<Detection> detections;
  final SemanticSegmentation? segmentation;
}

bool _sameSemanticShape(Object? value, List<int> expected) =>
    value is List && listEquals(value, expected);

_DecodedLocalResult _decodeAndFuse(
  (
    Uint8List,
    Uint8List?,
    Uint8List?,
    LocalTensorImage,
    LocalModelConfig,
    SemanticModelConfig?,
    bool,
  )
  input,
) {
  final (
    output,
    depth,
    semanticBytes,
    image,
    config,
    semanticConfig,
    allowEstimates,
  ) = input;
  final detections = decodeLocalDetections((output, image, config));
  final segmentation = semanticConfig == null
      ? null
      : decodeLocalSemantic((semanticBytes!, image, semanticConfig));
  if (depth == null) {
    // Native may omit Depth only when this exact output has no valid objects.
    if (detections.isNotEmpty) {
      throw const InferenceException(
        'unexpected_tensor',
        'Falta distancia para los objetos detectados',
      );
    }
    return _DecodedLocalResult(detections, segmentation);
  }
  return _DecodedLocalResult(
    fuseLocalDepth((
      detections,
      depth,
      image,
    ), allowModelEstimates: allowEstimates),
    segmentation,
  );
}
