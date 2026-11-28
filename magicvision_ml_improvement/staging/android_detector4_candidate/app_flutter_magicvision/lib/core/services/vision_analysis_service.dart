import 'dart:async';
import 'package:flutter/foundation.dart';
import 'package:uuid/uuid.dart';
import '../../camera/camera_source.dart';
import '../config/inference_image_config.dart';
import '../config/detection_mode.dart';
import '../models/analysis_result.dart';
import '../models/detection_response.dart';
import 'object_detection_factory.dart';
import 'local_object_detection_service.dart';
import 'cerm_detection_mapper.dart';
import 'experimental_logger.dart';
import 'inference_exception.dart';
import 'inference_image_processor.dart';
import 'inference_readiness_service.dart';
import 'object_detection_service.dart';
import 'risk_assessment_service.dart';
import 'capture_archive.dart';
import 'frame_detection_service.dart';
import 'detection_policy.dart';

class AnalyzedCapture {
  const AnalyzedCapture({
    required this.image,
    required this.response,
    required this.analysis,
    required this.capturedAt,
    this.timings,
    this.rawResponse,
    this.detectionPolicy,
  });
  final PreparedInferenceImage image;
  final DetectionResponse response;
  final AnalysisResult analysis;
  final DateTime capturedAt;
  final Map<String, dynamic>? timings;
  final DetectionResponse? rawResponse;
  final Map<String, Object?>? detectionPolicy;
  String get id => response.requestId;
}

enum InferenceState {
  cameraDisconnected,
  cameraConnecting,
  cameraReady,
  preparing,
  capturing,
  uploading,
  processing,
  resultReady,
  error,
  cancelled,
}

class VisionAnalysisService extends ChangeNotifier {
  VisionAnalysisService({
    required this.camera,
    ObjectDetectionService? objectDetectionService,
    RiskAssessmentService? riskAssessmentService,
    InferenceImageConfig? config,
    DetectionMode detectionMode = DetectionMode.priority4,
    ExperimentalLogger? logger,
    CaptureArchive? captureArchive,
  }) : _detector =
           objectDetectionService ??
           createObjectDetectionService(
             config: config,
             detectionMode: detectionMode,
           ),
       _risk = riskAssessmentService ?? RiskAssessmentService(),
       _images = InferenceImageProcessor(
         config ?? InferenceImageConfig.environment(),
       ),
       _config = config ?? InferenceImageConfig.environment(),
       _logger = logger ?? FileExperimentalLogger(),
       _captureArchive = captureArchive ?? const CaptureArchive() {
    camera.addListener(_cameraChanged);
  }
  final CameraSource camera;
  final ObjectDetectionService _detector;
  final RiskAssessmentService _risk;
  final InferenceImageProcessor _images;
  final InferenceImageConfig _config;
  final ExperimentalLogger _logger;
  final CaptureArchive _captureArchive;
  bool preferDirectFrames = false;
  int _modeSwitches = 0;
  DetectionMode? get activeMode =>
      _detector is LocalObjectDetectionService ? _detector.activeMode : null;
  bool get isSwitchingDetectionMode => _modeSwitches > 0;

  /// Invalidates the complete capture/analysis delivery before changing graphs.
  Future<void> switchDetectionMode(DetectionMode mode) async {
    if (_disposed) {
      throw const InferenceException('disposed', 'Detector cerrado');
    }
    final detector = _detector;
    if (detector is! LocalObjectDetectionService) {
      throw const InferenceException(
        'unsupported_mode',
        'El cambio de detector requiere inferencia local',
      );
    }
    _modeSwitches++;
    _generation++;
    detector.cancel();
    lastCapture = null;
    lastResponse = null;
    lastImage = null;
    _lastAssessment = null;
    _resultAge = null;
    _serviceReady = false;
    errorMessage = null;
    _setState(InferenceState.preparing);
    try {
      await whenIdle;
      if (_disposed) {
        throw const InferenceException('disposed', 'Detector cerrado');
      }
      _setState(InferenceState.preparing);
      await detector.switchMode(mode);
      _serviceReady = true;
      errorMessage = null;
    } on InferenceException catch (error) {
      _serviceReady = detector.modelConfig != null;
      errorMessage = error.message;
      _setState(InferenceState.error);
      rethrow;
    } finally {
      _modeSwitches--;
      if (!_disposed && !isSwitchingDetectionMode && errorMessage == null) {
        _cameraChanged();
      }
    }
  }

  Set<int> _excludedClassIds = {};
  DetectionPolicy _detectionPolicy = DetectionPolicy();
  bool setDetectionPolicy(DetectionPolicy value) {
    if (_detectionPolicy.sameAs(value)) return false;
    _detectionPolicy = value;
    _generation++;
    _detector.cancel();
    lastCapture = null;
    lastResponse = null;
    lastImage = null;
    _lastAssessment = null;
    _resultAge = null;
    return true;
  }

  bool setExcludedClasses(Set<int> ids) {
    if (setEquals(ids, _excludedClassIds)) return false;
    _excludedClassIds = Set.unmodifiable(ids);
    _generation++;
    _detector.cancel();
    lastCapture = null;
    lastResponse = null;
    lastImage = null;
    _lastAssessment = null;
    _resultAge = null;
    return true;
  }

  AnalyzedCapture? lastCapture;
  InferenceState state = InferenceState.cameraDisconnected;
  String? errorMessage;
  DetectionResponse? lastResponse;
  PreparedInferenceImage? lastImage;
  bool isInferenceRunning = false;
  bool _disposed = false;
  bool _serviceReady = false;
  int _generation = 0;
  AnalysisResult? _lastAssessment;
  Stopwatch? _resultAge;
  Completer<void>? _idle;
  Future<void> get whenIdle => _idle?.future ?? Future<void>.value();

  bool isResultCurrent(AnalysisResult result) =>
      !_disposed &&
      camera.status == CameraStatus.ready &&
      identical(result, _lastAssessment) &&
      lastResponse != null &&
      _resultAge != null &&
      _resultAge!.elapsed <= _config.maxCaptureAge;

  void _setState(InferenceState value) {
    if (_disposed) return;
    state = value;
    notifyListeners();
  }

  Future<void> initialize() async {
    await camera.initialize();
    if (_disposed) return;
    // Load/warm up the local model once at startup; AWS retains lazy readiness.
    if (_detector is LocalObjectDetectionService) {
      if (!isInferenceRunning) _setState(InferenceState.preparing);
      try {
        await _detector.ensureReady();
        if (_disposed) return;
        _serviceReady = true;
        if (!isInferenceRunning) _cameraChanged();
      } on InferenceException catch (error) {
        if (_disposed) return;
        errorMessage = error.message;
        _setState(InferenceState.error);
        // OCR and other camera consumers remain available if YOLO fails to load.
      }
    }
  }

  void _cameraChanged() {
    if (camera.status != CameraStatus.ready) {
      _serviceReady = false;
      _generation++;
      _detector.cancel();
      lastResponse = null;
      lastImage = null;
      lastCapture = null;
    }
    errorMessage = camera.errorMessage;
    _setState(switch (camera.status) {
      CameraStatus.ready =>
        isInferenceRunning || isSwitchingDetectionMode
            ? state
            : InferenceState.cameraReady,
      CameraStatus.connecting => InferenceState.cameraConnecting,
      CameraStatus.error => InferenceState.error,
      CameraStatus.disconnected => InferenceState.cameraDisconnected,
    });
  }

  Future<AnalysisResult?> analyzeCurrentFrame() async {
    if (_disposed || isInferenceRunning || isSwitchingDetectionMode) {
      return null;
    }
    isInferenceRunning = true;
    _idle = Completer<void>();
    lastResponse = null;
    lastImage = null;
    lastCapture = null;
    errorMessage = null;
    _lastAssessment = null;
    final generation = _generation;
    final excludedClasses = _excludedClassIds;
    final detectionPolicy = _detectionPolicy;
    final id = const Uuid().v4();
    final total = Stopwatch()..start();
    final network = Stopwatch();
    final captureAge = Stopwatch();
    final preparation = Stopwatch();
    final captureTiming = Stopwatch();
    final imagePreparation = Stopwatch();
    final cerm = Stopwatch();
    final isLocal = _detector is LocalObjectDetectionService;
    final event = <String, Object?>{
      'request_id': id,
      'timestamp': DateTime.now().toUtc().toIso8601String(),
      'camera_source': camera.name,
      'excluded_class_ids': excludedClasses.toList()..sort(),
      'detection_policy': detectionPolicy.toJson(),
      'original_resolution': null,
      'inference_resolution': null,
      'jpeg_size_bytes': null,
      'network_latency_ms': null,
      'cloud_inference_ms': null,
      'total_processing_ms': null,
      'detections_count': null,
      'risk_level': null,
      'recommendation': null,
      'inference_mode': isLocal ? 'local' : 'aws',
      'capture_ms': null,
      'preprocess_ms': null,
      'inference_ms': null,
      'postprocess_ms': null,
      'cerm_ms': null,
      'total_ms': null,
    };
    PreparedInferenceImage? image;
    AnalysisResult? assessment;
    DateTime? capturedAt;
    DetectionResponse? rawDetections;
    try {
      _checkCurrent(generation);
      final detector = _detector;
      if (detector is InferenceReadinessService && !_serviceReady) {
        _setState(InferenceState.preparing);
        preparation.start();
        await (detector as InferenceReadinessService).ensureReady();
        preparation.stop();
        _checkCurrent(generation);
        _serviceReady = true;
      }
      event['service_preparation_ms'] = preparation.elapsedMilliseconds;
      _setState(InferenceState.capturing);
      captureAge.start();
      capturedAt = DateTime.now().toUtc();
      captureTiming.start();
      final pixels = isLocal && preferDirectFrames
          ? await camera.capturePixels()
          : null;
      _checkCurrent(generation);
      final bytes = pixels == null ? await camera.captureFrame() : null;
      captureTiming.stop();
      event['capture_ms'] = captureTiming.elapsedMicroseconds / 1000;
      _checkCurrent(generation);
      imagePreparation.start();
      image = pixels != null
          ? await _images.preparePixels(
              pixels,
              localModel:
                  (_detector as LocalObjectDetectionService).modelConfig!,
            )
          : await _images.prepare(
              bytes!,
              localModel: _detector is LocalObjectDetectionService
                  ? _detector.modelConfig
                  : null,
            );
      imagePreparation.stop();
      event['image_preparation_ms'] =
          imagePreparation.elapsedMicroseconds / 1000;
      event['decode_ms'] = image.decodeMs;
      event['tensor_preprocess_ms'] = image.tensorPreprocessMs;
      event['capture_encoding'] = image.captureEncoding;
      event['image_quality'] = image.quality?.toJson();
      if (pixels != null) {
        final pixelAge = DateTime.now().toUtc().difference(pixels.timestamp);
        if (pixelAge.isNegative || pixelAge > _config.maxCaptureAge) {
          throw const InferenceException(
            'stale_response',
            'El fotograma de cámara ya no es reciente',
          );
        }
      }
      _checkCurrent(generation);
      event.addAll({
        'original_resolution': {
          'width': image.originalWidth,
          'height': image.originalHeight,
        },
        'inference_resolution': {'width': image.width, 'height': image.height},
        'jpeg_size_bytes': image.bytes.length,
      });
      _setState(isLocal ? InferenceState.processing : InferenceState.uploading);
      network.start();
      void onProcessing() {
        if (!_disposed && generation == _generation) {
          _setState(InferenceState.processing);
        }
      }

      final rawResponse = _detector is LocalObjectDetectionService
          ? await _detector.detectPrepared(
              image,
              requestId: id,
              onProcessing: onProcessing,
            )
          : _detector is FrameDetectionService
          ? await (_detector as FrameDetectionService).detectFrame(
              image.bytes,
              requestId: id,
              capturedAt: capturedAt,
              cameraId:
                  const String.fromEnvironment('CAMERA_PROFILE_ID').isNotEmpty
                  ? const String.fromEnvironment('CAMERA_PROFILE_ID')
                  : camera.name,
              onProcessing: onProcessing,
            )
          : await _detector.detect(
              image.bytes,
              requestId: id,
              onProcessing: onProcessing,
            );
      network.stop();
      rawDetections = rawResponse;
      final localConfig = _detector is LocalObjectDetectionService
          ? _detector.modelConfig
          : null;
      if (detectionPolicy.modelSourceHash != null &&
          (localConfig != null
                  ? localConfig.sourceHash
                  : rawResponse.modelVersion) !=
              detectionPolicy.modelSourceHash) {
        throw const InferenceException(
          'model_contract',
          'Los umbrales no corresponden al modelo',
        );
      }
      final response = detectionPolicy.apply(rawResponse, excludedClasses);
      event['raw_detections_count'] = rawResponse.detections.length;
      event['raw_detections'] = rawResponse.detections
          .map((d) => d.toJson())
          .toList();
      event['filtered_detections_count'] =
          rawResponse.detections.length - response.detections.length;
      _checkCurrent(generation);
      _checkAge(captureAge);
      if (response.requestId != id ||
          response.imageWidth != image.width ||
          response.imageHeight != image.height) {
        throw const InferenceException(
          'invalid_response',
          'Respuesta incompatible con la captura',
        );
      }
      _setState(InferenceState.processing);
      cerm.start();
      final input = const CermDetectionMapper().map(response);
      final result = _risk.assess(
        input.detections,
        source: isLocal ? 'local_onnx' : 'aws_sagemaker',
      );
      cerm.stop();
      event['cerm_ms'] = cerm.elapsedMicroseconds / 1000;
      if (isLocal) {
        event.addAll(response.performance ?? {});
        event['preprocess_ms'] =
            imagePreparation.elapsedMicroseconds / 1000 +
            ((response.performance?['preprocess_ms'] as num?) ?? 0);
      }
      lastResponse = response;
      lastImage = image;
      try {
        await _captureArchive.record(
          captureId: id,
          original: bytes ?? image.bytes,
          detector: image.bytes,
          metadata: {
            'captured_at': capturedAt.toIso8601String(),
            'camera_source': camera.name,
            'excluded_class_ids': excludedClasses.toList()..sort(),
            'capture_encoding': image.captureEncoding,
            'original_is_prepared_copy': pixels != null,
            'original_resolution': event['original_resolution'],
            'original_resolution_reference': 'after_exif_orientation',
            'stored_original_resolution': {
              'width': image.encodedOriginalWidth,
              'height': image.encodedOriginalHeight,
            },
            'inference_resolution': event['inference_resolution'],
            'orientation': image.originalHeight > image.originalWidth
                ? 'portrait'
                : 'landscape',
            'exif_orientation': image.exifOrientation,
            'model_version': response.modelVersion,
            'frame_id': response.frameId,
            'camera_profile_id': response.cameraId,
            'depth_model_sha256': response.depthModelSha256,
            'pixel_sha256': response.pixelSha256,
            'performance': response.performance,
            'detections': response.detections.map((d) => d.toJson()).toList(),
          },
        );
      } catch (_) {
        debugPrint('No se pudo archivar la captura de investigacion');
      }
      event.addAll({
        // HTTP round trip includes backend overhead and cloud computation.
        'network_latency_ms': isLocal ? null : network.elapsedMilliseconds,
        'cloud_inference_ms': isLocal ? null : response.processingTimeMs,
        'detections_count': input.objectCount, 'risk_level': result.riskLevel,
        'recommendation': result.recommendation, 'status': 'success',
        'model_version': response.modelVersion,
        'captured_at': capturedAt.toIso8601String(),
        'detections': response.detections.map((d) => d.toJson()).toList(),
        'cerm_description': result.description,
        'cerm_speech_text': result.speechText,
      });
      assessment = result;
    } catch (error) {
      _serviceReady = false;
      final failure = error is InferenceException
          ? error
          : const InferenceException(
              'unexpected',
              'No se pudo analizar la imagen',
            );
      errorMessage = failure.message;
      event.addAll({'status': 'error', 'error_code': failure.code});
      if (!_disposed) {
        _setState(
          failure.code == 'cancelled'
              ? InferenceState.cancelled
              : camera.status == CameraStatus.disconnected
              ? InferenceState.cameraDisconnected
              : InferenceState.error,
        );
      }
      return null;
    } finally {
      network.stop();
      total.stop();
      event['total_processing_ms'] = total.elapsedMilliseconds;
      event['total_ms'] = total.elapsedMicroseconds / 1000;
      event['capture_age_ms'] = captureAge.elapsedMilliseconds;
      if (const bool.fromEnvironment('PROFILE_CAMERA_TIMING')) {
        debugPrint(
          'MV frame status=${event["status"]} error=${event["error_code"]} '
          'age=${captureAge.elapsedMilliseconds} segment=${event["segmentation_ms"]} '
          'detector=${event["inference_ms"]} depth=${event["depth_ms"]}',
        );
      }
      if (!isLocal && network.elapsedMicroseconds > 0) {
        event['network_latency_ms'] = network.elapsedMilliseconds;
      }
      try {
        await _logger.record(event, debugImage: image?.bytes);
      } catch (_) {
        debugPrint('No se pudo escribir el registro experimental');
      }
      isInferenceRunning = false;
      _idle?.complete();
      _idle = null;
      if (!_disposed) notifyListeners();
    }
    // Persistence is asynchronous too: a detach during logging must invalidate
    // delivery to the UI/TTS just like a detach during HTTP.
    if (_disposed ||
        generation != _generation ||
        camera.status != CameraStatus.ready ||
        captureAge.elapsed > _config.maxCaptureAge) {
      if (!_disposed &&
          generation == _generation &&
          camera.status == CameraStatus.ready) {
        lastResponse = null;
        lastImage = null;
        errorMessage = 'La captura caduco. Analiza de nuevo';
        _setState(InferenceState.error);
      }
      return null;
    }
    _lastAssessment = assessment;
    _resultAge = captureAge;
    lastCapture = AnalyzedCapture(
      image: image,
      response: lastResponse!,
      analysis: assessment,
      capturedAt: capturedAt,
      rawResponse: rawDetections,
      detectionPolicy: detectionPolicy.toJson(),
      timings: {
        ...?lastResponse?.performance,
        'capture_ms': event['capture_ms'],
        'decode_ms': event['decode_ms'],
        'tensor_preprocess_ms': event['tensor_preprocess_ms'],
        'image_preparation_ms': event['image_preparation_ms'],
        'total_ms': event['total_ms'],
      },
    );
    _setState(InferenceState.resultReady);
    return assessment;
  }

  void _checkCurrent(int generation) {
    if (_disposed || camera.status != CameraStatus.ready) {
      throw const InferenceException(
        'camera_disconnected',
        'Camara desconectada',
      );
    }
    if (generation != _generation) {
      throw const InferenceException('cancelled', 'Analisis cancelado');
    }
  }

  void _checkAge(Stopwatch age) {
    if (age.elapsed > _config.maxCaptureAge) {
      throw const InferenceException(
        'stale_response',
        'La captura caduco. Analiza de nuevo',
      );
    }
  }

  void cancelAnalysis() {
    if (!isInferenceRunning || _disposed) return;
    _generation++;
    _detector.cancel();
    lastResponse = null;
    lastImage = null;
    lastCapture = null;
    errorMessage = 'Analisis cancelado';
    _setState(InferenceState.cancelled);
  }

  Future<bool> recordVisualResult(
    AnalyzedCapture capture, {
    required String prompt,
    required String text,
    required String model,
    String? speechText,
  }) async {
    if (!isResultCurrent(capture.analysis)) return false;
    try {
      await _logger.record({
        'event': 'visual_description',
        'request_id': capture.id,
        'captured_at': capture.capturedAt.toIso8601String(),
        'timestamp': DateTime.now().toUtc().toIso8601String(),
        'model_version': capture.response.modelVersion,
        'generator': model,
        'prompt': prompt,
        'description': text,
        if (speechText != null) 'final_message': speechText,
        'delivery_status': 'generated_not_audio_confirmed',
      });
    } catch (_) {
      debugPrint('No se pudo registrar la descripcion visual');
    }
    return isResultCurrent(capture.analysis);
  }

  @override
  void dispose() {
    _disposed = true;
    lastCapture = null;
    lastImage = null;
    lastResponse = null;
    _generation++;
    camera.removeListener(_cameraChanged);
    _detector.dispose();
    super.dispose();
  }
}
