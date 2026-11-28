import 'dart:convert';
import 'package:flutter/foundation.dart';

class SemanticModelConfig {
  SemanticModelConfig._(this.json, this.thresholds);
  static const configAsset =
      'assets/models/priority4_segmentation/model_config.json';
  static const modelAsset =
      'assets/models/priority4_segmentation/semantic.onnx';
  static const labels = ['person', 'trash_can', 'stairs', 'door'];
  static const canonicalClassIds = [0, 10, 5, 13];
  final Map<String, dynamic> json;
  final List<double> thresholds;
  String get modelHash => json['onnx_sha256'] as String;
  String get sourceHash => json['source_sha256'] as String;
  List<int> get inputShape => List<int>.from(json['input']['shape'] as List);
  List<int> get outputShape => List<int>.from(json['output']['shape'] as List);
  int get outputBytes => 4 * 80 * 80 * 4;

  factory SemanticModelConfig.parse(String text) {
    try {
      final json = Map<String, dynamic>.from(jsonDecode(text) as Map);
      final input = json['input'] as Map;
      final output = json['output'] as Map;
      final preprocess = json['preprocess'] as Map;
      final values = (json['thresholds'] as List)
          .map((v) => (v as num).toDouble())
          .toList();
      final hash = RegExp(r'^[a-f0-9]{64}$');
      if (json['schema_version'] != 1 ||
          json['model_name'] != 'YOLO26x-Sem priority4' ||
          json['model_asset'] != modelAsset ||
          json['runtime'] != 'onnxruntime' ||
          json['runtime_version'] != '1.23.2' ||
          json['execution_provider'] != 'CPUExecutionProvider' ||
          json['precision'] != 'FP32' ||
          !hash.hasMatch(json['onnx_sha256'] as String) ||
          !hash.hasMatch(json['source_sha256'] as String) ||
          json['onnx_size_bytes'] is! int ||
          json['onnx_size_bytes'] <= 0 ||
          input['name'] != 'rgb_nchw_0_1' ||
          !listEquals(input['shape'] as List, [1, 3, 640, 640]) ||
          input['dtype'] != 'float32' ||
          input['layout'] != 'NCHW' ||
          input['channels'] != 'RGB' ||
          input['scale'] != 1 / 255 ||
          output['name'] != 'four_class_logits' ||
          !listEquals(output['shape'] as List, [1, 4, 80, 80]) ||
          output['dtype'] != 'float32' ||
          output['format'] != 'class_logits' ||
          json['activation'] != 'sigmoid' ||
          json['background'] != 'implicit' ||
          !listEquals(json['labels'] as List, labels) ||
          !listEquals(json['canonical_class_ids'] as List, canonicalClassIds) ||
          values.length != 4 ||
          values.any((v) => !v.isFinite || v <= 0 || v >= 1) ||
          preprocess['letterbox'] != true ||
          preprocess['auto'] != false ||
          preprocess['scale_up'] != true ||
          preprocess['padding_value'] != 114 ||
          preprocess['interpolation'] != 'bilinear' ||
          preprocess['exif'] != 'baked_by_flutter') {
        throw const FormatException('Contrato semantico incompatible');
      }
      return SemanticModelConfig._(
        Map.unmodifiable(json),
        List<double>.unmodifiable(Float32List.fromList(values)),
      );
    } on TypeError {
      throw const FormatException('Configuracion semantica invalida');
    }
  }
}
