import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:mi_app/core/config/inference_image_config.dart';
import 'package:mi_app/core/config/local_model_config.dart';
import 'package:mi_app/core/services/inference_image_processor.dart';
import 'package:mi_app/core/services/local_yolo_processing.dart';
import 'package:mi_app/core/services/rgb_bilinear_resize.dart';

Map<String, Object> differences(LocalTensorImage actual, img.Image expected) {
  final data = ByteData.sublistView(actual.tensorBytes);
  var mismatches = 0, maximum = 0, sum = 0;
  const plane = 640 * 640;
  for (var y = 0; y < 640; y++) {
    for (var x = 0; x < 640; x++) {
      final pixel = expected.getPixel(x, y);
      final wanted = [pixel.r.toInt(), pixel.g.toInt(), pixel.b.toInt()];
      for (var channel = 0; channel < 3; channel++) {
        final value =
            (data.getFloat32(
                      (channel * plane + y * 640 + x) * 4,
                      Endian.little,
                    ) *
                    255)
                .round();
        final error = (value - wanted[channel]).abs();
        if (error != 0) mismatches++;
        maximum = math.max(maximum, error);
        sum += error;
      }
    }
  }
  return {
    'different_uint8_channels': mismatches,
    'maximum_uint8_error': maximum,
    'mean_uint8_error': sum / (3 * plane),
  };
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test(
    'full app preprocessing follows OpenCV including the initial resize',
    () async {
      final config = LocalModelConfig.parse(
        File('assets/models/model_config.json').readAsStringSync(),
        File('assets/models/labels.txt').readAsStringSync(),
      );
      final folder = Directory('test/fixtures/opencv_preprocessing');
      final manifest =
          jsonDecode(File('${folder.path}/manifest.json').readAsStringSync())
              as Map;
      final results = <Map<String, Object?>>[];
      for (final fixture in manifest['fixtures'] as List) {
        final bytes = File(
          '${folder.path}/${fixture['input']}',
        ).readAsBytesSync();
        final source = img.decodePng(bytes)!;
        final expected = img.decodePng(
          File('${folder.path}/${fixture['expected']}').readAsBytesSync(),
        )!;
        final oldScale = math.min(
          1.0,
          math.min(640 / source.width, 640 / source.height),
        );
        final watch = Stopwatch()..start();
        final previous = img.copyResize(
          source,
          width: math.max(1, (source.width * oldScale).round()),
          height: math.max(1, (source.height * oldScale).round()),
          interpolation: img.Interpolation.linear,
        );
        final oldTensor = prepareLocalTensorFromImage(previous, config);
        watch.stop();
        final oldMs = watch.elapsedMicroseconds / 1000;
        watch
          ..reset()
          ..start();
        final actual = await const InferenceImageProcessor(
          InferenceImageConfig(),
        ).prepare(bytes, localModel: config);
        watch.stop();
        final oldDiff = differences(oldTensor, expected);
        final newDiff = differences(actual.localTensor!, expected);
        if (fixture['name'] == 'ade_validation_photo') {
          final destination = Directory(
            '../../magicvision_ml_improvement/reports/integral_optimization_20261118/android_preprocessing_tensors',
          )..createSync(recursive: true);
          File(
            '${destination.path}/ade_before.f32',
          ).writeAsBytesSync(oldTensor.tensorBytes);
          File(
            '${destination.path}/ade_after.f32',
          ).writeAsBytesSync(actual.localTensor!.tensorBytes);
          final reference = Float32List(3 * 640 * 640);
          for (var y = 0; y < 640; y++) {
            for (var x = 0; x < 640; x++) {
              final pixel = expected.getPixel(x, y), i = y * 640 + x;
              reference[i] = pixel.r / 255;
              reference[640 * 640 + i] = pixel.g / 255;
              reference[2 * 640 * 640 + i] = pixel.b / 255;
            }
          }
          File(
            '${destination.path}/ade_opencv_reference.f32',
          ).writeAsBytesSync(reference.buffer.asUint8List());
        }
        expect(
          newDiff['maximum_uint8_error'],
          lessThanOrEqualTo(1),
          reason: fixture['name'] as String,
        );
        expect(newDiff['mean_uint8_error'], lessThan(.15));
        if (fixture['name'] == 'odd_1280x853') {
          expect(previous.height, 427);
          expect(actual.height, 426);
          expect(oldDiff['maximum_uint8_error'], greaterThan(20));
        }
        results.add({
          'name': fixture['name'],
          'before': oldDiff,
          'after': newDiff,
          'old_resize_and_tensor_ms_host_jit': oldMs,
          'new_full_decode_encode_quality_and_tensor_ms_host_jit':
              watch.elapsedMicroseconds / 1000,
          'timing_scope':
              'Different pipeline scopes; diagnostic host JIT timings are not Android latency.',
        });
      }
      final output = File(
        '../../magicvision_ml_improvement/reports/integral_optimization_20261118/android_preprocessing_parity.json',
      );
      output.parent.createSync(recursive: true);
      output.writeAsStringSync(
        const JsonEncoder.withIndent('  ').convert({
          'opencv_reference': manifest['reference'],
          'results': results,
          'android_device_tested': false,
        }),
      );
    },
  );
  test('nearest-even dimensions preserve OpenCV half-integer cases', () {
    expect(roundResizeDimension(426.5), 426);
    expect(roundResizeDimension(427.5), 428);
  });
}
