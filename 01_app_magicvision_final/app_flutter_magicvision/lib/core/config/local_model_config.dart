import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'campus_contract.dart';

/// This baseline deliberately rejects graphs with a different tensor contract.
class LocalModelConfig {
  LocalModelConfig._(this.json, this.labels);
  final Map<String, dynamic> json;
  final List<String> labels;
  int get width => inputShape[3];
  int get height => inputShape[2];
  List<int> get inputShape => List<int>.from(json['input']['shape'] as List);
  List<int> get outputShape => List<int>.from(json['output']['shape'] as List);
  String get inputName => json['input']['name'] as String;
  String get outputName => json['output']['name'] as String;
  String get modelHash => json['onnx_sha256'] as String;
  String get sourceHash => json['source_sha256'] as String;
  String get modelName => json['model_name'] as String;
  double get confidence => (json['confidence_threshold'] as num).toDouble();
  int get maxDetections => json['max_detections'] as int;

  factory LocalModelConfig.parse(String text, String labelsText) {
    try {
      final json = Map<String, dynamic>.from(jsonDecode(text) as Map);
      final labels = const LineSplitter().convert(labelsText);
      final input = json['input'] as Map;
      final output = json['output'] as Map;
      final preprocess = json['preprocess'] as Map;
      final hash = RegExp(r'^[a-f0-9]{64}$');
      if (json['schema_version'] != 1 || json['model_name'] != 'YOLO26m' ||
          json['taxonomy'] != campusTaxonomy || json['num_classes'] != 22 ||
          json['precision'] != 'FP32' || json['runtime'] != 'onnxruntime' ||
          json['execution_provider'] != 'CPUExecutionProvider' ||
          !hash.hasMatch(json['onnx_sha256'] as String) ||
          !hash.hasMatch(json['source_sha256'] as String) ||
          json['onnx_size_bytes'] is! int || json['onnx_size_bytes'] <= 0 ||
          !listEquals(input['shape'] as List, [1, 3, 640, 640]) ||
          input['dtype'] != 'float32' || input['layout'] != 'NCHW' ||
          input['channels'] != 'RGB' || input['scale'] != 1 / 255 ||
          input['name'] != 'images' || output['name'] != 'output0' ||
          !listEquals(output['shape'] as List, [1, 300, 6]) ||
          output['dtype'] != 'float32' || output['format'] != 'xyxy_conf_class' ||
          output['coordinate_space'] != 'letterboxed_pixels' ||
          output['end2end'] != true || output['nms_in_graph'] != false ||
          output['requires_nms'] != false || preprocess['letterbox'] != true ||
          preprocess['auto'] != false || preprocess['scale_up'] != true ||
          preprocess['padding_value'] != 114 ||
          preprocess['interpolation'] != 'bilinear' ||
          preprocess['exif'] != 'baked_by_flutter' ||
          labels.isEmpty || labels.length != json['num_classes'] ||
          labels.length != campusClassNames.length ||
          !listEquals(labels, List<String>.from(json['labels'] as List)) ||
          !listEquals(labels, campusClassNames) ||
          json['confidence_threshold'] is! num ||
          !(json['confidence_threshold'] as num).isFinite ||
          json['confidence_threshold'] <= 0 || json['confidence_threshold'] >= 1 ||
          json['max_detections'] is! int ||
          json['max_detections'] < 1 || json['max_detections'] > 300) {
        throw const FormatException('Contrato local incompatible con modelo o etiquetas');
      }
      return LocalModelConfig._(json, List.unmodifiable(labels));
    } on TypeError {
      throw const FormatException('Configuracion local invalida');
    }
  }
}
