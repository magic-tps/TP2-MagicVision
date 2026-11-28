/// A detector is a distinct graph and class contract, not an output filter.
enum DetectionMode {
  priority4('essential', 'Esencial 4', 'priority4', [0, 10, 5, 13]),
  general22('complete', 'Completo 22', 'general22', [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
  ]);

  const DetectionMode(this.id, this.label, this.assetDirectory, this.classIds);

  final String id;
  final String label;
  final String assetDirectory;
  final List<int> classIds;

  String get modelAsset => 'assets/models/$assetDirectory/best.onnx';
  String get configAsset => 'assets/models/$assetDirectory/model_config.json';
  String get labelsAsset => 'assets/models/$assetDirectory/labels.txt';
  String get confidencePolicyAsset =>
      'assets/models/$assetDirectory/confidence_policy.json';

  static DetectionMode fromId(String? id) =>
      id == general22.id ? general22 : priority4;
}
