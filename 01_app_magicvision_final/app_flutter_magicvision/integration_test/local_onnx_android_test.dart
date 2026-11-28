import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:image/image.dart' as img;
import 'package:mi_app/core/config/campus_contract.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/services/local_object_detection_service.dart';
import 'package:mi_app/core/services/cerm_detection_mapper.dart';
import 'package:mi_app/core/services/risk_assessment_service.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  testWidgets('real Android Campus22 ONNX session runs offline and reuses model', (tester) async {
    final config = LocalModelConfig.parse(
        await rootBundle.loadString('assets/models/model_config.json'),
        await rootBundle.loadString('assets/models/labels.txt'));
    expect(config.labels, campusClassNames);
    expect(config.labels.length, 22);
    final detector = LocalObjectDetectionService();
    addTearDown(detector.dispose);
    await detector.ensureReady();
    await detector.ensureReady();
    final image = Uint8List.fromList(img.encodeJpg(img.Image(width: 640, height: 360)));
    for (final id in ['android-offline-1', 'android-offline-2']) {
      final response = await detector.detect(image, requestId: id);
      expect(response.requestId, id);
      expect(response.modelVersion, config.sourceHash);
      expect(response.detections.every((d) => d.classId >= 0 && d.classId < 22 &&
          d.label == campusClassNames[d.classId]), isTrue);
      expect([response.imageWidth, response.imageHeight], [640, 360]);
      expect(response.performance?['execution_provider'], 'CPUExecutionProvider');
      expect(response.performance?['inference_ms'], isNonNegative);
      final mapped = const CermDetectionMapper().map(response);
      final analysis = RiskAssessmentService().assess(mapped.detections, source: 'local_onnx');
      expect(analysis.source, 'local_onnx');
      expect(analysis.speechText, isNotEmpty);
    }
  });
}
