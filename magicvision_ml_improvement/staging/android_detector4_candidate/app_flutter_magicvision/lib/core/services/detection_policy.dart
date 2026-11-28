import 'dart:convert';
import 'package:flutter/foundation.dart';
import '../config/campus_contract.dart';
import '../models/detection_response.dart';

enum DetectionProfile { priorities, campus, indoors, all, custom }

extension DetectionProfileLabel on DetectionProfile {
  String get label => switch (this) {
    DetectionProfile.priorities => 'Prioridades',
    DetectionProfile.campus => 'Campus y exteriores',
    DetectionProfile.indoors => 'Interiores',
    DetectionProfile.all => 'Todas las clases',
    DetectionProfile.custom => 'Personalizado',
  };

  Set<int> get excluded => switch (this) {
    DetectionProfile.priorities => {
      1,
      2,
      3,
      4,
      6,
      7,
      8,
      9,
      11,
      12,
      15,
      16,
      17,
      18,
      19,
      20,
      21,
    },
    DetectionProfile.campus => {8, 9, 19, 21},
    DetectionProfile.indoors => {1, 2, 3, 4, 8, 9, 19, 21},
    _ => {},
  };
}

/// Explicit post-detection filter above the detector's original 0.30 floor.
/// IDs remain unchanged until a reduced candidate is trained and tested.
class DetectionPolicy {
  DetectionPolicy({
    this.id = 'baseline',
    this.modelSourceHash,
    this.defaultThreshold = .30,
    Map<String, double> thresholds = const {},
  }) : thresholds = Map.unmodifiable(thresholds) {
    for (final entry in thresholds.entries) {
      if (!campusClassNames.contains(entry.key)) {
        throw const FormatException('Clase de confianza desconocida');
      }
    }
    for (final value in [defaultThreshold, ...thresholds.values]) {
      if (!value.isFinite || value < .30 || value >= 1) {
        throw const FormatException('Umbral de confianza inválido');
      }
    }
  }

  final String id;
  final String? modelSourceHash;
  final double defaultThreshold;
  final Map<String, double> thresholds;

  factory DetectionPolicy.parse(String text) {
    final data = jsonDecode(text) as Map<String, dynamic>;
    if (data['schema_version'] != 1 ||
        data['taxonomy'] != campusTaxonomy ||
        !RegExp(
          r'^[a-f0-9]{64}$',
        ).hasMatch(data['model_source_sha256'] as String)) {
      throw const FormatException('Política incompatible');
    }
    return DetectionPolicy(
      id: data['status'] as String,
      modelSourceHash: data['model_source_sha256'] as String,
      defaultThreshold: (data['default_threshold'] as num).toDouble(),
      thresholds: (data['thresholds'] as Map).map(
        (key, value) => MapEntry(key as String, (value as num).toDouble()),
      ),
    );
  }

  double thresholdFor(Detection detection) =>
      thresholds[campusClassNames[detection.classId]] ?? defaultThreshold;

  bool accepts(Detection detection) =>
      detection.confidence > Float32List.fromList([thresholdFor(detection)])[0];

  DetectionResponse apply(DetectionResponse response, Set<int> excluded) =>
      response.withDetections(
        response.detections.where((d) {
          if (excluded.contains(d.classId)) return false;
          return accepts(d);
        }).toList(),
        excludedClasses: excluded,
      );

  bool sameAs(DetectionPolicy other) =>
      id == other.id &&
      modelSourceHash == other.modelSourceHash &&
      defaultThreshold == other.defaultThreshold &&
      mapEquals(thresholds, other.thresholds);

  Map<String, Object?> toJson() => {
    'id': id,
    'model_source_sha256': modelSourceHash,
    'default_threshold': defaultThreshold,
    'thresholds': thresholds,
  };
}
