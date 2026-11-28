import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/config/inference_image_config.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/services/inference_image_processor.dart';
import 'legacy_preprocessing/inference_image_processor.dart' as old;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test('prepare registered real video frames with both exact pipelines', () async {
    const root = '../../magicvision_ml_improvement/reports/integral_optimization_20261118/actual_detector_video';
    final plan = jsonDecode(File('$root/plan.json').readAsStringSync()) as Map;
    final config = LocalModelConfig.parse(
      File('assets/models/model_config.json').readAsStringSync(),
      File('assets/models/labels.txt').readAsStringSync(),
    );
    const baseline = old.InferenceImageProcessor(InferenceImageConfig());
    const candidate = InferenceImageProcessor(InferenceImageConfig());
    final records = <Map<String, Object?>>[];
    final out = Directory('$root/tensors')..createSync();
    for (final row in plan['frames'] as List) {
      final bytes = File(row['image'] as String).readAsBytesSync();
      final before = await baseline.prepare(bytes, localModel: config);
      final after = await candidate.prepare(bytes, localModel: config);
      // Preserved and current libraries intentionally have distinct Dart types.
      final pairs = <String, dynamic>{'before': before.localTensor!, 'after': after.localTensor!};
      for (final entry in pairs.entries) {
        final tensor = entry.value;
        final floats = Float32List.view(tensor.tensorBytes.buffer,
          tensor.tensorBytes.offsetInBytes, tensor.tensorBytes.lengthInBytes ~/ 4);
        final encoded = Uint8List(floats.length);
        for (var i = 0; i < floats.length; i++) {
          encoded[i] = (floats[i] * 255).round();
        }
        final file = File('${out.path}/${row['sequence']}__${row['frame']}__${entry.key}.u8');
        file.writeAsBytesSync(encoded);
        records.add({'sequence': row['sequence'], 'frame': row['frame'], 'variant': entry.key,
          'tensor_u8': file.absolute.path, 'width': tensor.width, 'height': tensor.height,
          'gain': tensor.gain, 'pad_left': tensor.padLeft, 'pad_top': tensor.padTop,
          'serialization': 'uint8 exact RGB NCHW levels; decode float32/255'});
      }
    }
    File('$root/prepared_pairs.json').writeAsStringSync(const JsonEncoder.withIndent('  ').convert(records));
    expect(records.length, 140);
  }, timeout: const Timeout(Duration(minutes: 5)));
}
