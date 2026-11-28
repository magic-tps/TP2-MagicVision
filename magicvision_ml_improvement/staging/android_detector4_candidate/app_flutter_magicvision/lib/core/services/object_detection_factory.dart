import '../config/inference_image_config.dart';
import '../config/detection_mode.dart';
import 'aws_object_detection_service.dart';
import 'local_object_detection_service.dart';
import 'object_detection_service.dart';

const inferenceMode = String.fromEnvironment(
  'INFERENCE_MODE',
  defaultValue: 'local',
);

ObjectDetectionService createObjectDetectionService({
  InferenceImageConfig? config,
  String mode = inferenceMode,
  DetectionMode detectionMode = DetectionMode.priority4,
}) => switch (mode) {
  'local' => LocalObjectDetectionService(mode: detectionMode),
  'aws' => AwsObjectDetectionService(config: config),
  _ => throw ArgumentError('INFERENCE_MODE debe ser local o aws'),
};
