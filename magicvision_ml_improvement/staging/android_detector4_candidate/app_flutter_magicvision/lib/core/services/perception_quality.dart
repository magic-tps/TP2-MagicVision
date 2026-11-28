import 'package:image/image.dart' as img;

/// Heuristic capture diagnostics, not a calibrated accuracy or safety score.
class PerceptionQuality {
  const PerceptionQuality({
    required this.meanLuma,
    required this.clippedFraction,
    required this.edgeEnergy,
  });
  final double meanLuma, clippedFraction, edgeEnergy;
  bool get tooDark => meanLuma < 32;
  bool get tooBright => meanLuma > 235 && clippedFraction > .5;
  bool get lowDetail => edgeEnergy < 3;
  String? get warning => tooDark
      ? 'Poca luz: el reconocimiento puede omitir obstáculos.'
      : tooBright
      ? 'Imagen sobreexpuesta: el reconocimiento puede omitir obstáculos.'
      : lowDetail
      ? 'Poco detalle visible: la imagen puede estar borrosa o apuntar a una superficie uniforme.'
      : null;
  Map<String, Object?> toJson() => {
    'mean_luma': meanLuma,
    'clipped_fraction': clippedFraction,
    'edge_energy': edgeEnergy,
    'warning': warning,
  };
}

PerceptionQuality inspectPerceptionQuality(img.Image image) {
  final stepX = (image.width ~/ 64).clamp(1, image.width);
  final stepY = (image.height ~/ 64).clamp(1, image.height);
  var count = 0, clipped = 0;
  double total = 0, edges = 0;
  for (var y = 0; y < image.height; y += stepY) {
    double? previous;
    for (var x = 0; x < image.width; x += stepX) {
      final pixel = image.getPixel(x, y);
      final luma = .299 * pixel.r + .587 * pixel.g + .114 * pixel.b;
      total += luma;
      count++;
      if (luma < 8 || luma > 247) clipped++;
      if (previous != null) edges += (luma - previous).abs();
      previous = luma;
    }
  }
  return PerceptionQuality(
    meanLuma: total / count,
    clippedFraction: clipped / count,
    edgeEnergy: edges / count,
  );
}
