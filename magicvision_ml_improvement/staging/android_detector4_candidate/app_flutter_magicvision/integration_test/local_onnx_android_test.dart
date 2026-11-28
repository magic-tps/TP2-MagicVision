import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:image/image.dart' as img;
import 'package:mi_app/core/config/campus_contract.dart';
import 'package:mi_app/core/config/detection_mode.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/services/local_object_detection_service.dart';
import 'package:mi_app/core/services/cerm_detection_mapper.dart';
import 'package:mi_app/core/services/risk_assessment_service.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  testWidgets('real Android detector switches offline with shared Depth', (
    tester,
  ) async {
    final detector = LocalObjectDetectionService();
    addTearDown(detector.dispose);
    final image = Uint8List.fromList(
      img.encodeJpg(img.Image(width: 640, height: 360)),
    );
    for (final mode in [
      DetectionMode.priority4,
      DetectionMode.general22,
      DetectionMode.priority4,
    ]) {
      final config = LocalModelConfig.parse(
        await rootBundle.loadString(mode.configAsset),
        await rootBundle.loadString(mode.labelsAsset),
      );
      expect(config.canonicalClassIds, mode.classIds);
      await detector.switchMode(mode);
      await detector.ensureReady();
      expect(detector.activeMode, mode);
      for (final suffix in ['1', '2']) {
        final id = '${mode.id}-$suffix';
        final response = await detector.detect(image, requestId: id);
        expect(response.requestId, id);
        expect(response.modelVersion, config.sourceHash);
        expect(
          response.detections.every(
            (d) =>
                mode.classIds.contains(d.classId) &&
                d.label == campusClassNames[d.classId],
          ),
          isTrue,
        );
        expect([response.imageWidth, response.imageHeight], [640, 360]);
        expect(
          response.performance?['execution_provider'],
          'CPUExecutionProvider',
        );
        expect(response.performance?['detector_mode'], mode.id);
        expect(
          response.performance?['detector_class_count'],
          mode.classIds.length,
        );
        expect(response.performance?['inference_ms'], isNonNegative);
        final mapped = const CermDetectionMapper().map(response);
        final analysis = RiskAssessmentService().assess(
          mapped.detections,
          source: 'local_onnx',
        );
        expect(analysis.source, 'local_onnx');
        expect(analysis.speechText, isNotEmpty);
      }
    }
  });
}
