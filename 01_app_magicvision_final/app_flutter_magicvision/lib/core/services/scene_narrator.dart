import 'walking_assist.dart';

/// Announces scene changes and periodically confirms an unchanged scene.
/// Tracking IDs are excluded so a long TTS response cannot create false changes.
class SceneNarrator {
  String? _signature;
  int? _lastSpokenAt;
  bool _previousDanger = false;

  String? describe(
    List<TrackedHazard> scene,
    int nowMs, {
    bool urgent = false,
    bool force = false,
    List<TrackedHazard> alerts = const [],
  }) {
    final ordered = [...scene]..sort((a, b) => b.score.compareTo(a.score));
    final danger = ordered.where((h) => riskRank(h.risk) >= 2).toList();
    final dangerLost = _previousDanger && danger.isEmpty;
    // Nearby hazards take voice priority; short messages leave time for new
    // warnings and voice commands while observations continue in parallel.
    final chosen = alerts.isNotEmpty
        ? alerts
        : (danger.isNotEmpty ? danger : ordered);
    final seenPeople = <String>{};
    final announced = chosen
        .where(
          (h) => h.detection.label != 'person' || seenPeople.add(h.direction),
        )
        .take(2)
        .toList();
    final signature =
        (announced
                .map(
                  (h) =>
                      '${h.detection.label}:${h.direction}:${h.risk}:${h.detection.label == 'person' ? 'group' : h.distanceApprox ?? "?"}',
                )
                .toList()
              ..sort())
            .join('|');
    final elapsed = _lastSpokenAt == null ? null : nowMs - _lastSpokenAt!;
    final onlyPeople =
        announced.isNotEmpty &&
        announced.every((h) => h.detection.label == 'person');
    if (!force &&
        !dangerLost &&
        !urgent &&
        elapsed != null &&
        (elapsed < 3000 ||
            (signature == _signature &&
                elapsed <
                    (onlyPeople
                        ? CampusAlertManager.personCooldownMs
                        : 12000)))) {
      return null;
    }
    _signature = signature;
    _lastSpokenAt = nowMs;
    _previousDanger = danger.isNotEmpty;
    if (ordered.isEmpty) {
      return dangerLost
          ? 'El peligro anterior ya no se ve. No puedo confirmar que haya desaparecido; verifica el entorno.'
          : 'No detecto objetos en esta captura. Esto no confirma que el camino esté libre.';
    }
    final message = groupedHazardMessages(announced, context: scene).join(' ');
    return dangerLost
        ? 'El peligro anterior ya no se ve; verifica el entorno. $message'
        : message;
  }

  void reset() {
    _signature = null;
    _lastSpokenAt = null;
    _previousDanger = false;
  }
}
