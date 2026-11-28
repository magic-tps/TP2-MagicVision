import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';
import '../config/campus_contract.dart';
import 'detection_policy.dart';

/// Persisted capture, presentation and post-detection filtering preferences.
class AssistancePreferences extends ChangeNotifier {
  static const key = 'assistance_preferences_v1';
  bool showBoxes = true, showLabels = true, showConfidence = true;
  bool haptics = true, concise = true, directFrames = false;
  bool keepScreenOn = true, continueScreenOff = true;
  double speechRate = .51;
  DetectionProfile detectionProfile = DetectionProfile.campus;
  bool reduceFalseAlarms = true;
  Map<String, double> _confidenceOverrides = {};
  Map<String, double> get confidenceOverrides =>
      Map.unmodifiable(_confidenceOverrides);
  Set<int> _excludedClassIds = DetectionProfile.campus.excluded;
  Set<int> get excludedClassIds => Set.unmodifiable(_excludedClassIds);
  int get enabledClassCount =>
      campusClassNames.length - _excludedClassIds.length;
  Future<void> _pendingSave = Future.value();

  Future<void> load() async {
    final prefs = await SharedPreferences.getInstance();
    showBoxes = prefs.getBool('$key.boxes') ?? true;
    showLabels = prefs.getBool('$key.labels') ?? true;
    showConfidence = prefs.getBool('$key.confidence') ?? true;
    haptics = prefs.getBool('$key.haptics') ?? true;
    concise = prefs.getBool('$key.concise') ?? true;
    directFrames = prefs.getBool('$key.directFrames') ?? false;
    keepScreenOn = prefs.getBool('$key.keepScreenOn') ?? true;
    continueScreenOff = prefs.getBool('$key.continueScreenOff') ?? true;
    speechRate = (prefs.getDouble('$key.speechRate') ?? .51).clamp(.35, .65);
    reduceFalseAlarms = prefs.getBool('$key.reduceFalseAlarms') ?? true;
    final profile = prefs.getString('$key.detectionProfile');
    detectionProfile = DetectionProfile.values.firstWhere(
      (p) => p.name == profile,
      orElse: () => prefs.containsKey('$key.excludedClasses')
          ? DetectionProfile.custom
          : DetectionProfile.campus,
    );
    final overrides = prefs.getStringList('$key.confidenceOverrides') ?? [];
    _confidenceOverrides = {};
    for (final item in overrides) {
      final parts = item.split(':');
      final value = parts.length == 2 ? double.tryParse(parts[1]) : null;
      if (value != null &&
          value.isFinite &&
          value >= .30 &&
          value < 1 &&
          campusClassNames.contains(parts[0])) {
        _confidenceOverrides[parts[0]] = value;
      }
    }
    _excludedClassIds =
        (prefs.getStringList('$key.excludedClasses') ??
                detectionProfile.excluded.map((id) => '$id').toList())
            .map(int.tryParse)
            .whereType<int>()
            .where((id) => id >= 0 && id < campusClassNames.length)
            .toSet();
    notifyListeners();
  }

  Future<void> update({
    bool? boxes,
    bool? labels,
    bool? confidence,
    bool? vibrate,
    bool? brief,
    bool? direct,
    double? rate,
    bool? awake,
    bool? screenOff,
    Set<int>? excludedClasses,
    DetectionProfile? profile,
    bool? fewerFalseAlarms,
    Map<String, double>? confidenceOverrides,
  }) {
    if (confidenceOverrides != null) {
      DetectionPolicy(thresholds: confidenceOverrides);
      _confidenceOverrides = Map.of(confidenceOverrides);
    }
    reduceFalseAlarms = fewerFalseAlarms ?? reduceFalseAlarms;
    if (profile != null && profile != DetectionProfile.custom) {
      detectionProfile = profile;
      _excludedClassIds = profile.excluded;
    }
    showBoxes = boxes ?? showBoxes;
    showLabels = labels ?? showLabels;
    showConfidence = confidence ?? showConfidence;
    haptics = vibrate ?? haptics;
    concise = brief ?? concise;
    directFrames = direct ?? directFrames;
    speechRate = (rate ?? speechRate).clamp(.35, .65);
    keepScreenOn = awake ?? keepScreenOn;
    continueScreenOff = screenOff ?? continueScreenOff;
    if (excludedClasses != null) {
      detectionProfile = DetectionProfile.custom;
      _excludedClassIds = excludedClasses
          .where((id) => id >= 0 && id < campusClassNames.length)
          .toSet();
    }
    notifyListeners();
    // Serialize rapid taps so an older write never overwrites the latest choice.
    final values = <String, bool>{
      'boxes': showBoxes,
      'labels': showLabels,
      'confidence': showConfidence,
      'haptics': haptics,
      'concise': concise,
      'directFrames': directFrames,
      'keepScreenOn': keepScreenOn,
      'continueScreenOff': continueScreenOff,
      'reduceFalseAlarms': reduceFalseAlarms,
    };
    final savedProfile = detectionProfile.name;
    final savedOverrides = _confidenceOverrides.entries
        .map((entry) => '${entry.key}:${entry.value}')
        .toList();
    final savedRate = speechRate;
    final savedClasses = (_excludedClassIds.toList()..sort())
        .map((id) => '$id')
        .toList();
    return _pendingSave = _pendingSave.catchError((Object _) {}).then((
      _,
    ) async {
      final prefs = await SharedPreferences.getInstance();
      for (final value in values.entries) {
        await prefs.setBool('$key.${value.key}', value.value);
      }
      await prefs.setDouble('$key.speechRate', savedRate);
      await prefs.setStringList('$key.excludedClasses', savedClasses);
      await prefs.setString('$key.detectionProfile', savedProfile);
      await prefs.setStringList('$key.confidenceOverrides', savedOverrides);
    });
  }
}
