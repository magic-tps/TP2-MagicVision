import 'dart:convert';
import 'dart:io';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/config/inference_image_config.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/services/inference_image_processor.dart';
import 'legacy_preprocessing/inference_image_processor.dart' as old;

double percentile(List<double> values, double q) {
  final sorted = [...values]..sort();
  return sorted[((sorted.length - 1) * q).round()];
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test('measure equivalent full preprocessing scopes on the host', () async {
    final model = LocalModelConfig.parse(
      File('assets/models/model_config.json').readAsStringSync(),
      File('assets/models/labels.txt').readAsStringSync(),
    );
    const config = InferenceImageConfig();
    final baseline = old.InferenceImageProcessor(config);
    const candidate = InferenceImageProcessor(config);
    final results = <String, Object?>{};
    for (final name in ['odd_1280x853', 'ade_validation_photo', 'upscale_rgb']) {
      final bytes = File('test/fixtures/opencv_preprocessing/${name}_input.png')
          .readAsBytesSync();
      for (var i = 0; i < 3; i++) {
        await baseline.prepare(bytes, localModel: model);
        await candidate.prepare(bytes, localModel: model);
      }
      final times = {'before': <double>[], 'after': <double>[]};
      for (var i = 0; i < 12; i++) {
        for (final key in i.isEven ? ['before', 'after'] : ['after', 'before']) {
          final watch = Stopwatch()..start();
          if (key == 'before') {
            final value = await baseline.prepare(bytes, localModel: model);
            expect(value.localTensor!.tensorBytes.length, 4915200);
          } else {
            final value = await candidate.prepare(bytes, localModel: model);
            expect(value.localTensor!.tensorBytes.length, 4915200);
          }
          watch.stop();
          times[key]!.add(watch.elapsedMicroseconds / 1000);
        }
      }
      results[name] = {
        for (final entry in times.entries)
          entry.key: {'median_ms': percentile(entry.value, .5),
            'p95_ms': percentile(entry.value, .95)},
      };
    }
    final out = File('../../magicvision_ml_improvement/reports/integral_optimization_20261118/android_preprocessing_fair_host_benchmark.json');
    out.writeAsStringSync(const JsonEncoder.withIndent('  ').convert({
      'scope': 'Same encoded input, decode/orient, resize, EXIF clearing, tensor, JPEG encoding and quality assessment; Flutter test host, no Android device.',
      'baseline_source': 'Preserved source snapshot; only imports rewritten to isolate namespaces.',
      'interleaved_repetitions_per_case': 12,
      'warmup_per_variant': 3,
      'concurrent_gpu_training_host_load': true,
      'results': results,
      'android_device_tested': false,
    }));
  }, timeout: const Timeout(Duration(minutes: 3)));
}
