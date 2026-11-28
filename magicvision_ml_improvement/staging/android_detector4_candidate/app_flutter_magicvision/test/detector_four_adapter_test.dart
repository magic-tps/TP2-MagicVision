import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/config/campus_contract.dart';
import 'package:mi_app/core/config/detector_class_contract.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/services/detection_policy.dart';
import 'package:mi_app/core/services/local_yolo_processing.dart';

Map<String, dynamic> candidateConfig() =>
    (jsonDecode(File('assets/models/model_config.json').readAsStringSync())
          as Map<String, dynamic>)
      ..['taxonomy'] = detectorFourTaxonomy
      ..['num_classes'] = 4
      ..['labels'] = detectorFourNames
      ..['canonical_taxonomy'] = campusTaxonomy
      ..['model_to_canonical_class_ids'] = detectorFourCanonicalIds;

LocalModelConfig parsed(Map<String, dynamic> data) => LocalModelConfig.parse(
  jsonEncode(data),
  '${detectorFourNames.join('\n')}\n',
);

Uint8List tensorRows(List<List<double>> rows) {
  final bytes = ByteData(300 * 6 * 4);
  for (var index = 0; index < rows.length; index++) {
    for (var column = 0; column < 6; column++) {
      bytes.setFloat32(
        (index * 6 + column) * 4,
        rows[index][column],
        Endian.little,
      );
    }
  }
  return bytes.buffer.asUint8List();
}

void main() {
  test('four model indices map before names, confidence and exclusions', () {
    final config = parsed(candidateConfig());
    final image = LocalTensorImage(Uint8List(0), 640, 640, 1, 0, 0);
    final detections = decodeLocalDetections((
      tensorRows([
        for (var index = 0; index < 4; index++)
          [10, 20, 100, 150, .9, index.toDouble()],
      ]),
      image,
      config,
    ));
    expect(
      {for (final d in detections) d.classId: d.label},
      {0: 'person', 10: 'trash_can', 5: 'stairs', 13: 'door'},
    );
    expect(detections.any((d) => d.classId == 14), isFalse);
    final response = DetectionResponse(
      requestId: 'adapter',
      modelVersion: 'synthetic',
      detections: detections,
      imageWidth: 640,
      imageHeight: 640,
      processingTimeMs: 0,
    );
    final policy = DetectionPolicy(thresholds: {'trash_can': .95});
    final filtered = policy.apply(response, {13});
    expect(filtered.detections.map((d) => d.label).toSet(), {
      'person',
      'stairs',
    });
  });

  test(
    'four-class decoder rejects invalid and already canonical raw indices',
    () {
      final config = parsed(candidateConfig());
      final image = LocalTensorImage(Uint8List(0), 640, 640, 1, 0, 0);
      expect(
        decodeLocalDetections((
          tensorRows([
            [10, 20, 100, 150, .9, 4],
            [10, 20, 100, 150, .9, 10],
            [10, 20, 100, 150, .9, -1],
            [10, 20, 100, 150, .9, 1.5],
          ]),
          image,
          config,
        )),
        isEmpty,
      );
    },
  );

  test(
    'wrong class order, glass door alias and metadata count fail closed',
    () {
      final wrongMap = candidateConfig()
        ..['model_to_canonical_class_ids'] = [0, 10, 5, 14];
      expect(() => parsed(wrongMap), throwsFormatException);
      final wrongOrder = candidateConfig()
        ..['labels'] = ['person', 'stairs', 'trash_can', 'door'];
      expect(
        () => LocalModelConfig.parse(
          jsonEncode(wrongOrder),
          'person\nstairs\ntrash_can\ndoor\n',
        ),
        throwsFormatException,
      );
      final wrongCount = candidateConfig()..['num_classes'] = 22;
      expect(() => parsed(wrongCount), throwsFormatException);
    },
  );

  test('stable22 fixture retains identity behavior in isolated copy', () {
    final config = LocalModelConfig.parse(
      File('assets/models/model_config.json').readAsStringSync(),
      File('assets/models/labels.txt').readAsStringSync(),
    );
    expect(config.canonicalIdForModel(10), 10);
    expect(config.canonicalLabelForModel(10), 'trash_can');
  });
}
