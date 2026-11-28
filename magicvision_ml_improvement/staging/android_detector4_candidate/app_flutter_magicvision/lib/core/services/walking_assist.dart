import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import '../config/campus_contract.dart';
import '../models/detection_response.dart';
import 'track_assignment.dart';
import 'distance_wording.dart';

final Map<String, dynamic> campusPolicy =
    jsonDecode(campusPolicyJson) as Map<String, dynamic>;
String campusName(String name) => name == 'trash_bin' ? 'trash_can' : name;
String campusDirection(double x) => x < campusPolicy['direction']['left_max']
    ? 'left'
    : x > campusPolicy['direction']['right_min']
    ? 'right'
    : 'center';
String campusPriority(String name) =>
    (campusPolicy['priorities'] as Map).entries
            .firstWhere((e) => (e.value as List).contains(campusName(name)))
            .key
        as String;
String campusSpanish(String name) =>
    campusPolicy['names_es'][campusName(name)] as String;

class TrackedHazard {
  TrackedHazard(
    this.detection, {
    this.trackId,
    this.distance,
    this.approaching = false,
  });
  final Detection detection;
  final int? trackId;
  final double? distance;
  final bool approaching;
  bool get distanceIsEstimated => detection.distanceIsEstimated;
  late String direction, risk, message;
  late double score;
  late bool inPath;
  int? distanceApprox;
}

class CampusRiskEngine {
  TrackedHazard assess(TrackedHazard h) {
    final d = h.detection, b = d.bbox;
    final name = campusName(d.label), priority = campusPriority(d.label);
    final area = (b.right - b.left) * (b.bottom - b.top);
    h.direction = campusDirection((b.left + b.right) / 2);
    h.inPath =
        h.direction == 'center' &&
        (b.bottom >= campusPolicy['geometry']['bottom_min'] ||
            ((name == 'person' || name == 'trash_can') &&
                area >= campusPolicy['geometry']['large_area']));
    h.risk = 'low';
    if (priority != 'contextual') {
      final geometryRisk =
          name == 'stairs' ||
              (h.inPath && ['critical', 'high'].contains(priority))
          ? 'high'
          : priority == 'critical' ||
                area >= campusPolicy['geometry']['near_area']
          ? 'medium'
          : 'low';
      if (h.distance != null) {
        for (final level in ['critical', 'high', 'medium']) {
          if (h.distance! < campusPolicy['distance_thresholds_m'][level]) {
            h.risk = level;
            break;
          }
        }
        if (h.direction != 'center' && h.risk == 'critical') h.risk = 'high';
      } else {
        h.risk = geometryRisk;
      }
      // A model estimate must not downgrade clear visual evidence of an
      // obstruction or stairs in the user's path solely because its scale
      // overestimates the range for this camera.
      if (h.distanceIsEstimated && riskRank(geometryRisk) > riskRank(h.risk)) {
        h.risk = geometryRisk;
      }
      if (['door', 'glass_door'].contains(name) &&
          h.direction == 'center' &&
          area >= campusPolicy['geometry']['large_area'] &&
          ['low', 'medium'].contains(h.risk)) {
        h.risk = 'high';
      }
    }
    h.distanceApprox = h.distance == null
        ? null
        : h.distance! < 1
        ? 0
        : (h.distance! + .5).floor();
    h.score =
        riskRank(h.risk) * 100.0 +
        {'contextual': 0, 'medium': 10, 'high': 20, 'critical': 30}[priority]!;
    h.score +=
        (h.direction == 'center' ? 20 : 0) +
        (h.approaching ? 10 : 0) +
        d.confidence +
        (h.distance == null ? 0 : 1 / (1 + h.distance!));
    h.message = hazardMessage(h);
    return h;
  }
}

String hazardMessage(
  TrackedHazard h, {
  int peopleCount = 1,
  bool first = true,
}) {
  final personGroup = h.detection.label == 'person' && peopleCount > 1;
  final label = personGroup
      ? 'Grupo de $peopleCount personas'
      : campusSpanish(h.detection.label);
  final uncertain = h.detection.confidence < .55
      ? 'Posible ${label.toLowerCase()}'
      : label;
  final distance = distancePhrase(h.distance, estimated: h.distanceIsEstimated);
  final direction = const {
    'left': 'a la izquierda',
    'center': 'al frente',
    'right': 'a la derecha',
  }[h.direction];
  return '${first && riskRank(h.risk) >= 2 ? 'Alto. ' : ''}$uncertain $direction${distance.isEmpty ? '' : ', ${personGroup ? 'la persona más cercana ' : ''}$distance'}.';
}

/// One message per direction for people, while preserving other hazard classes.
/// The nearest currently observed person supplies the group's distance.
List<String> groupedHazardMessages(
  List<TrackedHazard> selected, {
  List<TrackedHazard>? context,
}) {
  final peopleSpoken = <String>{};
  final messages = <String>[];
  for (final h in selected) {
    if (h.detection.label != 'person') {
      messages.add(hazardMessage(h, first: messages.isEmpty));
      continue;
    }
    if (!peopleSpoken.add(h.direction)) continue;
    final people = (context ?? selected)
        .where(
          (v) => v.detection.label == 'person' && v.direction == h.direction,
        )
        .toList();
    // Keep the representative's risk, and choose a matching distance provenance.
    final measured =
        people
            .where(
              (v) =>
                  v.distance != null &&
                  v.distanceIsEstimated == h.distanceIsEstimated,
            )
            .toList()
          ..sort((a, b) => a.distance!.compareTo(b.distance!));
    final nearest = measured.isEmpty ? h : measured.first;
    final group =
        TrackedHazard(
            nearest.detection,
            distance: nearest.distance,
            approaching: h.approaching,
          )
          ..direction = h.direction
          ..risk = h.risk;
    messages.add(
      hazardMessage(group, peopleCount: people.length, first: messages.isEmpty),
    );
  }
  return messages;
}

int riskRank(String risk) =>
    const {'low': 0, 'medium': 1, 'high': 2, 'critical': 3}[risk]!;

int _proximityRank(double distance) {
  for (final level in ['critical', 'high', 'medium']) {
    if (distance < campusPolicy['distance_thresholds_m'][level]) {
      return riskRank(level);
    }
  }
  return 0;
}

double _median(List<double> values) {
  final s = [...values]..sort();
  final n = s.length;
  return n.isOdd ? s[n ~/ 2] : (s[n ~/ 2 - 1] + s[n ~/ 2]) / 2;
}

double _iou(BoundingBox a, BoundingBox b) {
  final intersection =
      math.max(0.0, math.min(a.right, b.right) - math.max(a.left, b.left)) *
      math.max(0.0, math.min(a.bottom, b.bottom) - math.max(a.top, b.top));
  return intersection /
      ((a.right - a.left) * (a.bottom - a.top) +
          (b.right - b.left) * (b.bottom - b.top) -
          intersection);
}

class ObjectTrack {
  ObjectTrack(this.id, this.classId, this.firstSeen, this.lastSeen);
  final int id, classId, firstSeen;
  int lastSeen;
  int? lastAlertTime;
  final bboxHistory = <BoundingBox>[];
  final observationTimes = <int>[];
  final confidenceHistory = <double>[];
  final distanceHistory = <(int, double)>[];
  double? ema;
  bool? distanceIsEstimated;
}

class CampusTracker {
  CampusTracker({this.useMotionPrediction = false});

  /// Experimental association only; the original matching remains the default.
  /// A prediction is never emitted as a detection or range.
  final bool useMotionPrediction;
  final tracks = <int, ObjectTrack>{};
  int _next = 1;
  int? _lastTime;
  void reset() {
    tracks.clear();
    _lastTime = null; /* IDs never reused in a session. */
  }

  List<TrackedHazard> update(List<Detection> objects, int time) {
    if (_lastTime != null && time <= _lastTime!) {
      throw const FormatException('Fotograma repetido o fuera de orden');
    }
    _lastTime = time;
    final cfg = campusPolicy['tracking'];
    tracks.removeWhere((_, t) => time - t.lastSeen > cfg['max_gap_ms']);
    final candidates = tracks.values.toList();
    final predictions = [
      for (final track in candidates)
        useMotionPrediction ? _predictedBox(track, time) : null,
    ];
    final indices = assignTracks([
      for (final object in objects)
        [
          for (var index = 0; index < candidates.length; index++)
            candidates[index].classId == object.classId
                ? math.max(
                    _iou(object.bbox, candidates[index].bboxHistory.last),
                    predictions[index] == null
                        ? 0.0
                        : _iou(object.bbox, predictions[index]!),
                  )
                : 0.0,
        ],
    ], minimumIou: (cfg['iou_threshold'] as num).toDouble());
    final assigned = {
      for (final entry in indices.entries)
        entry.key: candidates[entry.value].id,
    };
    final result = <TrackedHazard>[];
    for (var i = 0; i < objects.length; i++) {
      final d = objects[i], id = assigned[i] ?? _next++;
      final t = tracks.putIfAbsent(
        id,
        () => ObjectTrack(id, d.classId, time, time),
      );
      t.lastSeen = time;
      t.bboxHistory.add(d.bbox);
      t.observationTimes.add(time);
      t.confidenceHistory.add(d.confidence);
      if (t.bboxHistory.length > cfg['history_size']) {
        t.bboxHistory.removeAt(0);
        t.observationTimes.removeAt(0);
        t.confidenceHistory.removeAt(0);
      }
      double? smooth;
      bool approaching = false;
      final distance = d.approximateDistanceM;
      if (t.distanceIsEstimated != d.distanceIsEstimated) {
        t.distanceHistory.clear();
        t.ema = null;
      }
      t.distanceIsEstimated = d.distanceIsEstimated;
      if (distance == null) {
        t.distanceHistory.clear();
        t.ema = null;
      } else {
        t.distanceHistory.add((time, distance));
        if (t.distanceHistory.length > cfg['history_size']) {
          t.distanceHistory.removeAt(0);
        }
        final alpha = (cfg['ema_alpha'] as num).toDouble();
        t.ema = t.ema == null
            ? distance
            : alpha * distance + (1 - alpha) * t.ema!;
        smooth = cfg['smoothing'] == 'rolling_median'
            ? _median(t.distanceHistory.map((v) => v.$2).toList())
            : t.ema;
        // Smoothing must not postpone a newly close hazard by several frames.
        // Retain the smoothed range within a band, but use the new measurement
        // for both risk and speech as soon as it crosses a nearer threshold.
        if (smooth != null &&
            _proximityRank(distance) > _proximityRank(smooth)) {
          smooth = distance;
        }
        approaching =
            t.distanceHistory.length >= cfg['approaching_min_samples'] &&
            time - t.distanceHistory.first.$1 >=
                cfg['approaching_min_span_ms'] &&
            t.distanceHistory.first.$2 - t.distanceHistory.last.$2 >=
                cfg['approaching_drop_m'];
      }
      result.add(
        TrackedHazard(
          d,
          trackId: id,
          distance: smooth,
          approaching: approaching,
        ),
      );
    }
    return result;
  }

  BoundingBox? _predictedBox(ObjectTrack track, int time) {
    final boxes = track.bboxHistory, times = track.observationTimes;
    if (boxes.length < 2 || times.length != boxes.length) return null;
    final previous = boxes[boxes.length - 2], last = boxes.last;
    final elapsed = times.last - times[times.length - 2];
    final future = time - times.last;
    // One short step only. Long gaps and abrupt camera motion retain the
    // original observed-box matching rule rather than extrapolating history.
    if (elapsed <= 0 || elapsed > 2500 || future <= 0 || future > 1500) {
      return null;
    }
    final width = last.right - last.left, height = last.bottom - last.top;
    final oldWidth = previous.right - previous.left;
    final oldHeight = previous.bottom - previous.top;
    if (width / oldWidth > 1.8 ||
        oldWidth / width > 1.8 ||
        height / oldHeight > 1.8 ||
        oldHeight / height > 1.8) {
      return null;
    }
    final dx = (last.left + last.right - previous.left - previous.right) / 2;
    final dy = (last.top + last.bottom - previous.top - previous.bottom) / 2;
    final shiftX = dx * future / elapsed, shiftY = dy * future / elapsed;
    if (shiftX.abs() > math.min(.2, width * .75) ||
        shiftY.abs() > math.min(.2, height * .75)) {
      return null;
    }
    final left = (last.left + shiftX).clamp(0.0, 1.0).toDouble();
    final top = (last.top + shiftY).clamp(0.0, 1.0).toDouble();
    final right = (last.right + shiftX).clamp(0.0, 1.0).toDouble();
    final bottom = (last.bottom + shiftY).clamp(0.0, 1.0).toDouble();
    return right > left && bottom > top
        ? BoundingBox(left: left, top: top, right: right, bottom: bottom)
        : null;
  }
}

class CampusAlertManager {
  final _last = <(int?, int), (int, int, double?)>{};
  final _peopleLast = <String, (int, int, double?)>{};
  static const personCooldownMs = 20000;
  void reset() {
    _last.clear();
    _peopleLast.clear();
  }

  List<TrackedHazard> select(List<TrackedHazard> objects, int time) {
    final cfg = campusPolicy['alerts'];
    _last.removeWhere((_, v) => time - v.$1 > 60000);
    _peopleLast.removeWhere((_, v) => time - v.$1 > 60000);
    final selected = <TrackedHazard>[];
    final personDirections = <String>{};
    for (final h in [...objects]..sort((a, b) => b.score.compareTo(a.score))) {
      final isPerson = h.detection.label == 'person';
      if (isPerson && !personDirections.add(h.direction)) continue;
      final key = (h.trackId, h.detection.classId);
      final old = isPerson ? _peopleLast[h.direction] : _last[key];
      final changed =
          old == null ||
          riskRank(h.risk) > old.$2 ||
          (h.distance != null &&
              old.$3 != null &&
              old.$3! - h.distance! >= cfg['distance_change_m']);
      if (old != null &&
          !changed &&
          time - old.$1 < (isPerson ? personCooldownMs : cfg['cooldown_ms'])) {
        continue;
      }
      if (h.risk == 'critical' && selected.any((v) => v.risk == 'critical')) {
        continue;
      }
      selected.add(h);
      if (isPerson) {
        _peopleLast[h.direction] = (time, riskRank(h.risk), h.distance);
      } else {
        _last[key] = (time, riskRank(h.risk), h.distance);
      }
      if (selected.length >= cfg['max_per_cycle']) break;
    }
    return selected;
  }
}

/// One capture at a time. A stop invalidates delivery even if HTTP completes later.
class WalkingAssistLoop {
  WalkingAssistLoop({
    required this.capture,
    required this.deliver,
    required this.cancel,
    required this.available,
    this.intervalMs = 1000,
    this.maxAgeMs = 3000,
    this.keepCapturingWhenLate,
    this.hasLiveObservation,
    this.onStopped,
    this.shouldCapture,
    this.onScene,
    this.canDeliver,
  });
  final Future<(List<Detection>, DateTime)?> Function() capture;
  final Future<void> Function(List<TrackedHazard>) deliver;
  final void Function() cancel;
  final bool Function() available;
  final void Function()? onStopped;
  final bool Function()? shouldCapture;
  final bool Function()? canDeliver;
  final Future<void> Function(
    List<TrackedHazard> scene,
    List<TrackedHazard> alerts,
  )?
  onScene;
  final bool Function()? keepCapturingWhenLate;
  final bool Function()? hasLiveObservation;
  final int intervalMs, maxAgeMs;
  final tracker = CampusTracker();
  final alerts = CampusAlertManager();
  final risk = CampusRiskEngine();
  Timer? _timer;
  bool running = false, _busy = false;
  int _generation = 0, _errors = 0;
  String? failureMessage;
  void start() {
    if (running) return;
    if (intervalMs < 200) throw ArgumentError('Intervalo minimo 200 ms');
    running = true;
    _errors = 0;
    failureMessage = null;
    _generation++;
    _tick();
  }

  void stop() {
    running = false;
    _generation++;
    _timer?.cancel();
    cancel();
    tracker.reset();
    alerts.reset();
    onStopped?.call();
  }

  Future<void> _tick() async {
    if (!running || _busy) return;
    if (!available()) {
      failureMessage = 'Camara no disponible';
      stop();
      return;
    }
    _busy = true;
    final gen = _generation;
    final watch = Stopwatch()..start();
    try {
      // Reading and a manual request are temporary pauses.
      // They must never count as failed frames or stop the continuous loop.
      if (shouldCapture != null && !shouldCapture!()) return;
      final result = await capture();
      if (!running || gen != _generation) return;
      if (result == null) {
        if (hasLiveObservation?.call() ?? false) {
          _errors = 0;
          return;
        }
        throw StateError('Captura no disponible');
      }
      final now = DateTime.now();
      final age = now.difference(result.$2).inMilliseconds;
      if (age > maxAgeMs && (keepCapturingWhenLate?.call() ?? false)) {
        _errors = 0;
        return;
      }
      if (age < 0 || age > maxAgeMs) {
        throw StateError('Captura caducada');
      }
      final hazards = tracker
          .update(result.$1, result.$2.millisecondsSinceEpoch)
          .map(risk.assess)
          .toList();
      final selected = (canDeliver?.call() ?? true)
          ? alerts.select(hazards, now.millisecondsSinceEpoch)
          : <TrackedHazard>[];
      if (onScene != null) {
        await onScene!(hazards, selected);
      } else if (selected.isNotEmpty) {
        for (final h in selected) {
          tracker.tracks[h.trackId]?.lastAlertTime = now.millisecondsSinceEpoch;
        }
        await deliver(selected);
      }
      _errors = 0;
    } catch (_) {
      if (running &&
          gen == _generation &&
          ++_errors >= campusPolicy['walking']['stop_after_errors']) {
        failureMessage =
            'No se pudo actualizar el entorno. Reanuda para reintentar.';
        stop();
      }
    } finally {
      _busy = false;
      if (running) {
        _timer = Timer(
          Duration(
            milliseconds: math.max(0, intervalMs - watch.elapsedMilliseconds),
          ),
          _tick,
        );
      }
    }
  }
}
