import 'dart:convert';
import 'dart:io';
import 'package:mi_app/core/models/detection_response.dart';
import 'package:mi_app/core/services/walking_assist.dart';

void main(List<String> arguments) {
  if (arguments.length != 2) {
    throw ArgumentError('input.json output.json');
  }
  final input = jsonDecode(File(arguments[0]).readAsStringSync()) as Map;
  final results = <String, Object?>{};
  for (final entry in (input['sequences'] as Map).entries) {
    final old = CampusTracker(useMotionPrediction: false),
        current = CampusTracker(useMotionPrediction: true);
    final oldRows = <Object?>[], newRows = <Object?>[];
    final oldAlerts = CampusAlertManager(), newAlerts = CampusAlertManager();
    final risk = CampusRiskEngine();
    var oldPersonAlerts = 0, newPersonAlerts = 0;
    var oldGeneric7s = 0, newGeneric7s = 0;
    final oldLastGeneric = <int?, int>{}, newLastGeneric = <int?, int>{};
    final oldUs = <int>[], newUs = <int>[];
    for (final frame in entry.value as List) {
      final objects = [
        for (final item in frame['detections'] as List)
          Detection.fromJson(Map<String, dynamic>.from(item)),
      ];
      final watch = Stopwatch()..start();
      final baseline = old.update(objects, frame['time_ms'] as int);
      watch.stop();
      oldUs.add(watch.elapsedMicroseconds);
      watch
        ..reset()
        ..start();
      final candidate = current.update(objects, frame['time_ms'] as int);
      watch.stop();
      newUs.add(watch.elapsedMicroseconds);
      final now = frame['time_ms'] as int;
      oldPersonAlerts += oldAlerts
          .select(baseline.map(risk.assess).toList(), now)
          .length;
      newPersonAlerts += newAlerts
          .select(candidate.map(risk.assess).toList(), now)
          .length;
      for (final h in baseline) {
        if (!oldLastGeneric.containsKey(h.trackId) ||
            now - oldLastGeneric[h.trackId]! >= 7000) {
          oldGeneric7s++;
          oldLastGeneric[h.trackId] = now;
        }
      }
      for (final h in candidate) {
        if (!newLastGeneric.containsKey(h.trackId) ||
            now - newLastGeneric[h.trackId]! >= 7000) {
          newGeneric7s++;
          newLastGeneric[h.trackId] = now;
        }
      }
      if (baseline.length != objects.length ||
          candidate.length != objects.length) {
        throw StateError(
          'Association must not add or remove observed detections',
        );
      }
      for (var i = 0; i < objects.length; i++) {
        if (!identical(candidate[i].detection, objects[i]) ||
            !identical(baseline[i].detection, objects[i])) {
          throw StateError('Association changed the current observation');
        }
      }
      oldRows.add({
        'frame': frame['frame'],
        'track_ids': baseline.map((h) => h.trackId).toList(),
      });
      newRows.add({
        'frame': frame['frame'],
        'track_ids': candidate.map((h) => h.trackId).toList(),
      });
    }
    oldUs.sort();
    newUs.sort();
    double percentile(List<int> values, double q) =>
        values[(q * (values.length - 1)).round()] / 1000;
    results[entry.key as String] = {
      'baseline': oldRows,
      'motion_association': newRows,
      'baseline_host_ms': {
        'p50': percentile(oldUs, .5),
        'p95': percentile(oldUs, .95),
        'max': oldUs.last / 1000,
      },
      'motion_host_ms': {
        'p50': percentile(newUs, .5),
        'p95': percentile(newUs, .95),
        'max': newUs.last / 1000,
      },
      'output_detections_unchanged': true,
      'actual_person_alerts_20s_by_direction': {
        'baseline': oldPersonAlerts,
        'motion': newPersonAlerts,
      },
      'theoretical_per_track_7s_counter': {
        'baseline': oldGeneric7s,
        'motion': newGeneric7s,
        'scope':
            'Diagnostic only: does not represent person speech, which already groups by direction. No voice or haptics executed.',
      },
    };
  }
  File(arguments[1]).writeAsStringSync(
    jsonEncode({
      'scope':
          'Dart host association only; no model inference or Android timing.',
      'sequences': results,
    }),
  );
}
