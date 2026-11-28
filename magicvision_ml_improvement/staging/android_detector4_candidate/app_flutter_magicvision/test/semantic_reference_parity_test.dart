import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/config/semantic_model_config.dart';
import 'package:mi_app/core/services/local_semantic_processing.dart';
import 'package:mi_app/core/services/local_yolo_processing.dart';

void main() {
  test('Android decoder matches PyTorch reference on real ONNX logits', () {
    const fixture = 'test/fixtures/semantic_reference';
    final meta =
        jsonDecode(File('$fixture/metadata.json').readAsStringSync())
            as Map<String, dynamic>;
    final config = SemanticModelConfig.parse(
      File(SemanticModelConfig.configAsset).readAsStringSync(),
    );
    expect(config.modelHash, meta['model_sha256']);
    final watch = Stopwatch()..start();
    final mask = decodeLocalSemantic((
      File('$fixture/logits.f32le').readAsBytesSync(),
      LocalTensorImage(
        Uint8List(0),
        meta['image_width'] as int,
        meta['image_height'] as int,
        (meta['gain'] as num).toDouble(),
        meta['pad_left'] as int,
        meta['pad_top'] as int,
      ),
      config,
    ));
    watch.stop();
    final expected = File('$fixture/expected.u8').readAsBytesSync();
    expect(mask.width, meta['width']);
    expect(mask.height, meta['height']);
    expect(mask.classIds.length, expected.length);
    var differences = 0;
    final counts = List<int>.filled(5, 0);
    for (var index = 0; index < expected.length; index++) {
      if (mask.classIds[index] != expected[index]) differences++;
      counts[mask.classIds[index]]++;
    }
    expect(
      differences,
      0,
      reason: 'The phone decoder must reconstruct the actual reference mask.',
    );
    expect(counts, meta['class_pixel_counts']);
    Directory('build/semantic_review').createSync(recursive: true);
    File('build/semantic_review/decoder_parity.json').writeAsStringSync(
      const JsonEncoder.withIndent('  ').convert({
        'image_id': meta['id'],
        'model_sha256': config.modelHash,
        'pixels': expected.length,
        'different_pixels': differences,
        'class_pixel_counts': counts,
        'decoder_desktop_debug_ms': watch.elapsedMicroseconds / 1000,
        'scope':
            'Actual ONNX logits versus PyTorch reference; no phone FPS claim',
      }),
    );
  });
}
