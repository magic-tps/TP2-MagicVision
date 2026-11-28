import 'package:flutter/foundation.dart';
import 'campus_contract.dart';

const detectorFourTaxonomy = 'magicvision-priority4-detector-v1';
const detectorFourNames = ['person', 'trash_can', 'stairs', 'door'];
const detectorFourCanonicalIds = [0, 10, 5, 13];

/// Model channels and behavior IDs are different contracts. In particular,
/// detector door3 is campus door13, never glass_door14.
List<int> detectorClassMapping(Map<String, dynamic> json, List<String> labels) {
  if (json['taxonomy'] == campusTaxonomy &&
      json['num_classes'] == 22 &&
      listEquals(labels, campusClassNames)) {
    if (json.containsKey('model_to_canonical_class_ids')) {
      throw const FormatException('Legacy detector must retain identity IDs');
    }
    return List<int>.unmodifiable(List<int>.generate(22, (index) => index));
  }
  if (json['taxonomy'] == detectorFourTaxonomy &&
      json['num_classes'] == 4 &&
      json['canonical_taxonomy'] == campusTaxonomy &&
      listEquals(labels, detectorFourNames) &&
      listEquals(
        json['model_to_canonical_class_ids'] as List?,
        detectorFourCanonicalIds,
      )) {
    return List<int>.unmodifiable(detectorFourCanonicalIds);
  }
  throw const FormatException('Detector class mapping is incompatible');
}
