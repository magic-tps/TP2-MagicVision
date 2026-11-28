/// Only call with a calibrated distance or an explicitly metric model estimate.
/// Never convert relative/unknown depth into invented metres.
String distancePhrase(double? metres, {bool estimated = false}) {
  if (metres == null || !metres.isFinite || metres <= 0) return '';
  if (metres < 1) {
    return estimated
        ? 'a menos de un metro estimado'
        : 'a menos de un metro, aproximadamente';
  }
  final rounded = metres.round();
  final units = rounded == 1 ? 'metro' : 'metros';
  return estimated
      ? 'a unos $rounded $units estimados'
      : 'a aproximadamente $rounded $units';
}
