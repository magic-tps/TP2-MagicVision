import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/config/semantic_model_config.dart';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/models/semantic_segmentation.dart';
import 'package:mi_app/core/services/inference_exception.dart';
import 'package:mi_app/core/services/local_semantic_processing.dart';
import 'package:mi_app/core/services/local_yolo_processing.dart';
import 'package:mi_app/core/services/rgb_bilinear_resize.dart';

SemanticModelConfig semanticConfig({List<double>? thresholds}) {
  final data =
      jsonDecode(File(SemanticModelConfig.configAsset).readAsStringSync())
          as Map<String, dynamic>;
  if (thresholds != null) data['thresholds'] = thresholds;
  return SemanticModelConfig.parse(jsonEncode(data));
}

Uint8List logits(double Function(int channel, int y, int x) value) {
  final data = ByteData(4 * 80 * 80 * 4);
  for (var c = 0; c < 4; c++) {
    for (var y = 0; y < 80; y++) {
      for (var x = 0; x < 80; x++) {
        data.setFloat32(
          ((c * 80 + y) * 80 + x) * 4,
          value(c, y, x),
          Endian.little,
        );
      }
    }
  }
  return data.buffer.asUint8List();
}

LocalTensorImage reference(int width, int height) {
  final gain = math.min(640 / width, 640 / height);
  final nw = roundResizeDimension(width * gain),
      nh = roundResizeDimension(height * gain);
  return LocalTensorImage(
    Uint8List(0),
    width,
    height,
    gain,
    roundResizeDimension((640 - nw) / 2 - .1),
    roundResizeDimension((640 - nh) / 2 - .1),
  );
}

Detection detection(int id, double left, double right) => Detection(
  classId: id,
  label: detectionClassNames[id],
  confidence: .9,
  bbox: BoundingBox(left: left, top: 0, right: right, bottom: 1),
);

void main() {
  test(
    'config preserves four sigmoid channels and rejects incompatible contracts',
    () {
      final config = semanticConfig();
      expect(
        config.thresholds,
        orderedEquals(Float32List.fromList([.8, .1, .1, .1])),
      );
      for (final change in [
        {'activation': 'softmax'},
        {'background': 'fifth_channel'},
        {
          'labels': ['person', 'door', 'stairs', 'trash_can'],
        },
        {
          'canonical_class_ids': [0, 10, 5, 14],
        },
        {
          'thresholds': [.8, .1, 1.0, .1],
        },
        {
          'output': {
            'name': 'four_class_logits',
            'shape': [1, 5, 80, 80],
            'dtype': 'float32',
            'format': 'class_logits',
          },
        },
      ]) {
        final data =
            jsonDecode(File(SemanticModelConfig.configAsset).readAsStringSync())
                as Map<String, dynamic>;
        data.addAll(change);
        expect(
          () => SemanticModelConfig.parse(jsonEncode(data)),
          throwsFormatException,
        );
      }
    },
  );

  test(
    'sigmoid background, threshold equality, competition and first-channel ties',
    () {
      final config = semanticConfig(thresholds: [.5, .5, .5, .5]);
      final empty = decodeLocalSemantic((
        logits((c, y, x) => -20),
        reference(640, 360),
        config,
      ));
      expect(empty.width, 640);
      expect(empty.height, 360);
      expect(empty.classIds.any((id) => id != 0), isFalse);
      final tie = decodeLocalSemantic((
        logits((c, y, x) => c < 2 ? 0 : -20),
        reference(640, 360),
        config,
      ));
      expect(tie.classIds.every((id) => id == 1), isTrue);
      final conflict = decodeLocalSemantic((
        logits(
          (c, y, x) => c == 1
              ? 3
              : c == 0
              ? 2
              : -20,
        ),
        reference(640, 360),
        config,
      ));
      expect(conflict.classIds.every((id) => id == 2), isTrue);
    },
  );

  test('bilinear logits precede sigmoid and spatial class decisions', () {
    final result = decodeLocalSemantic((
      logits(
        (c, y, x) => c == 0
            ? (x == 0
                  ? -1
                  : x == 1
                  ? 8
                  : -20)
            : -20,
      ),
      reference(640, 640),
      semanticConfig(thresholds: [.5, .5, .5, .5]),
    ));
    // x5 samples raw x=.1875: logit .6875 is positive although interpolation
    // of sigmoid(-1) and sigmoid(8) would be below .5.
    expect(result.classIds[0], 0);
    expect(result.classIds[5], 1);
  });

  test(
    'removes padding, preserves odd letterbox geometry and source dimensions',
    () {
      final result = decodeLocalSemantic((
        logits((c, y, x) => c == 0 && y == 0 ? 20 : -20),
        reference(23, 13),
        semanticConfig(),
      ));
      expect((result.width, result.height), (640, 362));
      expect((result.imageWidth, result.imageHeight), (23, 13));
      expect(result.classIds.every((id) => id == 0), isTrue);
    },
  );

  test(
    'bad lengths, padding reference and nonfinite logits fail before rendering',
    () {
      final config = semanticConfig();
      for (final bytes in [
        Uint8List(4),
        logits((c, y, x) => c == 3 && y == 79 && x == 79 ? double.nan : -20),
      ]) {
        expect(
          () => decodeLocalSemantic((bytes, reference(640, 360), config)),
          throwsA(isA<InferenceException>()),
        );
      }
      expect(
        () => decodeLocalSemantic((
          logits((c, y, x) => -20),
          LocalTensorImage(Uint8List(0), 640, 360, 1, 0, 0),
          config,
        )),
        throwsA(isA<InferenceException>()),
      );
    },
  );

  test(
    'class choices hide only the excluded semantic pixels, even without boxes',
    () {
      final mask = SemanticSegmentation(
        width: 4,
        height: 2,
        imageWidth: 40,
        imageHeight: 20,
        classIds: Uint8List.fromList([1, 1, 2, 2, 0, 3, 4, 4]),
        modelHash: 'a' * 64,
      );
      final response = DetectionResponse(
        requestId: 'frame',
        processingTimeMs: 0,
        imageWidth: 40,
        imageHeight: 20,
        detections: [
          detection(0, 0, .25),
          detection(10, .5, 1),
          detection(13, .75, 1),
        ],
        segmentation: mask,
      );
      final filtered = response.excludingClasses({10});
      expect(
        filtered.segmentation!.classIds,
        orderedEquals([1, 1, 0, 0, 0, 3, 4, 4]),
      );
      expect(
        response.segmentation!.classIds,
        orderedEquals([1, 1, 2, 2, 0, 3, 4, 4]),
      );
      expect(
        filtered.withDetections([]).segmentation!.classIds,
        orderedEquals([1, 1, 0, 0, 0, 3, 4, 4]),
      );
      final json = filtered.toJson()['segmentation'] as Map;
      expect(json['pixel_data_included'], isFalse);
      expect(json.containsKey('classIds'), isFalse);
      expect(json['model_sha256'], 'a' * 64);
      expect(() => mask.classIds[0] = 4, throwsUnsupportedError);
      final background = SemanticSegmentation(
        width: 1,
        height: 1,
        imageWidth: 1,
        imageHeight: 1,
        classIds: Uint8List(1),
        modelHash: 'b' * 64,
      );
      expect(background.excludingClasses({0}).classIds.single, 0);
    },
  );

  test('real ONNX logits match the reference unpadded semantic mask', () {
    const directory = 'test/fixtures/semantic_reference';
    final metadata =
        jsonDecode(File('$directory/metadata.json').readAsStringSync())
            as Map<String, dynamic>;
    final mask = decodeLocalSemantic((
      File('$directory/logits.f32le').readAsBytesSync(),
      reference(
        metadata['image_width'] as int,
        metadata['image_height'] as int,
      ),
      semanticConfig(),
    ));
    final expected = File('$directory/expected.u8').readAsBytesSync();
    expect((mask.width, mask.height), (metadata['width'], metadata['height']));
    var agreement = 0;
    for (var index = 0; index < expected.length; index++) {
      if (mask.classIds[index] == expected[index]) agreement++;
    }
    expect(agreement / expected.length, greaterThanOrEqualTo(.99999));
  });
}
