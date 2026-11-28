import 'dart:math' as math;
import 'dart:typed_data';
import 'package:image/image.dart' as img;

/// Python/OpenCV's destination dimensions use nearest-even rounding.
int roundResizeDimension(double value) {
  final floor = value.floor();
  final fraction = value - floor;
  return fraction == .5 ? (floor.isEven ? floor : floor + 1) : value.round();
}

/// RGB uint8 with half-pixel bilinear geometry and fixed-point weights.
/// OpenCV INTER_LINEAR may differ by one uint8 level in its final rounding.
/// Keeping this shared avoids a different sampler before the local letterbox.
img.Image resizeRgbBilinear(img.Image source, int width, int height) {
  if (width < 1 || height < 1) {
    throw ArgumentError('Resolución de imagen inválida');
  }
  final image =
      source.format == img.Format.uint8 &&
          source.numChannels == 3 &&
          !source.hasPalette
      ? source
      : source.convert(format: img.Format.uint8, numChannels: 3);
  if (width == image.width && height == image.height) return image;
  final pixels = image.toUint8List();
  final resized = Uint8List(width * height * 3);
  final xOffsets = Int32List(width);
  final xNextOffsets = Int32List(width);
  final xWeights = Int32List(width);
  for (var x = 0; x < width; x++) {
    final fx = ((x + .5) * image.width / width - .5)
        .clamp(0.0, (image.width - 1).toDouble())
        .toDouble();
    final x0 = fx.floor();
    xOffsets[x] = x0 * 3;
    xNextOffsets[x] = math.min(x0 + 1, image.width - 1) * 3;
    xWeights[x] = roundResizeDimension((fx - x0) * 2048);
  }
  for (var y = 0; y < height; y++) {
    final fy = ((y + .5) * image.height / height - .5)
        .clamp(0.0, (image.height - 1).toDouble())
        .toDouble();
    final y0 = fy.floor(), y1 = math.min(y0 + 1, image.height - 1);
    final by1 = roundResizeDimension((fy - y0) * 2048), by0 = 2048 - by1;
    final row0 = y0 * image.width * 3;
    final row1 = y1 * image.width * 3;
    for (var x = 0; x < width; x++) {
      final ax1 = xWeights[x], ax0 = 2048 - ax1;
      final a = row0 + xOffsets[x], b = row0 + xNextOffsets[x];
      final c = row1 + xOffsets[x], d = row1 + xNextOffsets[x];
      final offset = (y * width + x) * 3;
      for (var channel = 0; channel < 3; channel++) {
        resized[offset + channel] =
            ((pixels[a + channel] * ax0 * by0 +
                        pixels[b + channel] * ax1 * by0 +
                        pixels[c + channel] * ax0 * by1 +
                        pixels[d + channel] * ax1 * by1 +
                        (1 << 21)) >>
                    22)
                .clamp(0, 255);
      }
    }
  }
  return img.Image.fromBytes(
    width: width,
    height: height,
    bytes: resized.buffer,
    numChannels: 3,
    order: img.ChannelOrder.rgb,
  );
}
