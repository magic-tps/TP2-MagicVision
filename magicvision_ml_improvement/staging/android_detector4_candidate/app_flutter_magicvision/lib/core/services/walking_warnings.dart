import 'dart:async';

import 'walking_assist.dart';

typedef _Obstacle = (int, String);
typedef WarningOutput =
    Future<bool> Function(
      List<TrackedHazard> selected,
      bool Function() isCurrent,
    );

/// Shares warning history between live masks and the slower depth analysis.
class WalkingWarnings {
  WalkingWarnings({required this.liveMaxAge, DateTime Function()? clock})
    : _now = clock ?? DateTime.now;

  final Duration liveMaxAge;
  final DateTime Function() _now;
  final _spoken = <_Obstacle, (DateTime, int, double?)>{};
  final _absentSince = <_Obstacle, DateTime>{};
  Set<_Obstacle> _visible = {};
  DateTime? _lastLiveAt, _lastLiveDanger, _lastLiveObject;
  Object? _pending;

  bool get hasFreshLiveFrame {
    final time = _lastLiveAt;
    if (time == null) return false;
    final age = _now().difference(time);
    return !age.isNegative && age < liveMaxAge;
  }

  bool _supersedesPhoto(DateTime capturedAt) =>
      (_lastLiveDanger != null && !capturedAt.isAfter(_lastLiveDanger!)) ||
      (_visible.isNotEmpty && hasFreshLiveFrame);

  /// True when priority speech takes precedence over routine narration.
  bool observe(
    List<TrackedHazard> scene,
    DateTime capturedAt, {
    required bool live,
    required bool Function() isCurrent,
    required WarningOutput speak,
  }) {
    if (!isCurrent()) return true;
    if (!live && _supersedesPhoto(capturedAt)) return true;
    final now = _now();
    final dangers = scene.where((h) => riskRank(h.risk) >= 2).toList()
      ..sort((a, b) => b.score.compareTo(a.score));
    if (!live &&
        dangers.isEmpty &&
        _lastLiveObject != null &&
        !capturedAt.isAfter(_lastLiveObject!)) {
      return true;
    }
    _Obstacle key(TrackedHazard h) => (h.detection.classId, h.direction);
    if (live) {
      final age = now.difference(capturedAt);
      if (age.isNegative ||
          age >= liveMaxAge ||
          (_lastLiveAt != null && !capturedAt.isAfter(_lastLiveAt!))) {
        return true;
      }
      _lastLiveAt = capturedAt;
      _visible = dangers.map(key).toSet();
      if (scene.isNotEmpty) _lastLiveObject = capturedAt;
      if (dangers.isNotEmpty) _lastLiveDanger = capturedAt;
      // A brief flicker keeps the cooldown. A new obstacle after a clear
      // interval should warn immediately, even for another person in front.
      _spoken.removeWhere((id, _) {
        if (_visible.contains(id)) {
          _absentSince.remove(id);
          return false;
        }
        final since = _absentSince.putIfAbsent(id, () => capturedAt);
        if (capturedAt.difference(since) < const Duration(seconds: 1)) {
          return false;
        }
        _absentSince.remove(id);
        return true;
      });
    }
    if (_pending != null || dangers.isEmpty) return _pending != null;
    final selected = <TrackedHazard>[];
    final keys = <_Obstacle>{};
    for (final h in dangers) {
      final id = key(h);
      if (!keys.add(id)) continue;
      final last = _spoken[id];
      final cooldown = h.detection.label == 'person'
          ? CampusAlertManager.personCooldownMs
          : campusPolicy['alerts']['cooldown_ms'] as int;
      if (last != null &&
          now.difference(last.$1).inMilliseconds < cooldown &&
          riskRank(h.risk) <= last.$2 &&
          !(last.$3 != null &&
              h.distance != null &&
              last.$3! - h.distance! >=
                  campusPolicy['alerts']['distance_change_m'])) {
        continue;
      }
      selected.add(h);
      if (selected.length >= campusPolicy['alerts']['max_per_cycle']) break;
    }
    if (selected.isEmpty) return true;
    final request = Object();
    _pending = request;
    bool current() =>
        identical(request, _pending) &&
        isCurrent() &&
        (live
            ? hasFreshLiveFrame &&
                  selected.every((h) => _visible.contains(key(h)))
            : !_supersedesPhoto(capturedAt));
    Future<void> deliver() async {
      try {
        if (await speak(selected, current) && identical(_pending, request)) {
          for (final h in selected) {
            _spoken[key(h)] = (now, riskRank(h.risk), h.distance);
          }
        }
      } finally {
        if (identical(_pending, request)) _pending = null;
      }
    }

    unawaited(deliver());
    return true;
  }

  void reset() {
    _pending = null;
    _lastLiveAt = _lastLiveDanger = _lastLiveObject = null;
    _visible = {};
    _spoken.clear();
    _absentSince.clear();
  }
}
