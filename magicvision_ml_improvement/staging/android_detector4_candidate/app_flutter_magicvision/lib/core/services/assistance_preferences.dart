import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';
import '../config/campus_contract.dart';
import '../config/detection_mode.dart';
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
  final Map<String, int> _classRevisions = {};
  String? _detectorModeId;
  String get _detectionKey =>
      _detectorModeId == null ? key : '$key.$_detectorModeId';

  /// Class filters and confidence overrides belong to the selected model.
  /// Presentation, voice and runtime settings remain shared between modes.
  Future<void> selectDetectionMode(String modeId) {
    _validatedMode(modeId);
    // Mode loads share the write queue, rather than waiting on an old snapshot
    // while a later inactive-mode edit races the model's preference load.
    return _pendingSave = _pendingSave.catchError((Object _) {}).then((
      _,
    ) async {
      final prefs = await SharedPreferences.getInstance();
      _detectorModeId = modeId;
      _loadDetectionSettings(prefs, defaultProfile: DetectionProfile.all);
      notifyListeners();
    });
  }

  DetectionMode _validatedMode(String modeId) {
    for (final mode in DetectionMode.values) {
      if (mode.id == modeId) return mode;
    }
    throw ArgumentError.value(
      modeId,
      'modeId',
      'Expected essential or complete',
    );
  }

  Set<int> _availableExcluded(DetectionMode mode, Iterable<int> values) =>
      values.where(mode.classIds.contains).toSet();

  int _advanceClassRevision(String detectionKey) =>
      _classRevisions[detectionKey] = (_classRevisions[detectionKey] ?? 0) + 1;

  Future<void> _persist(Future<bool> write) async {
    if (!await write) {
      throw StateError('No se pudieron guardar las preferencias');
    }
  }

  /// Read a model's filter without selecting its graph or changing live state.
  Future<Set<int>> excludedClassesForMode(String modeId) async {
    final mode = _validatedMode(modeId);
    await _pendingSave.catchError((Object _) {});
    if (_detectorModeId == modeId) {
      return _availableExcluded(mode, _excludedClassIds);
    }
    final prefs = await SharedPreferences.getInstance();
    // A queued selection can finish while obtaining the shared store.
    if (_detectorModeId == modeId) {
      return _availableExcluded(mode, _excludedClassIds);
    }
    final detectionKey = '$key.$modeId';
    final savedProfile = prefs.getString('$detectionKey.detectionProfile');
    final profile = DetectionProfile.values.firstWhere(
      (profile) => profile.name == savedProfile,
      orElse: () => prefs.containsKey('$detectionKey.excludedClasses')
          ? DetectionProfile.custom
          : DetectionProfile.all,
    );
    final saved = prefs.getStringList('$detectionKey.excludedClasses');
    return _availableExcluded(
      mode,
      saved == null
          ? profile.excluded
          : saved.map(int.tryParse).whereType<int>(),
    );
  }

  /// Edit the captured target model without switching it or touching voice,
  /// display, confidence or false-alarm settings in an inactive namespace.
  Future<void> setExcludedClassesForMode(String modeId, Set<int> excluded) {
    final mode = _validatedMode(modeId);
    final normalized = _availableExcluded(mode, excluded);
    if (_detectorModeId == modeId) {
      return update(excludedClasses: normalized);
    }
    final detectionKey = '$key.$modeId';
    final revision = _advanceClassRevision(detectionKey);
    final saved = (normalized.toList()..sort()).map((id) => '$id').toList();
    return _pendingSave = _pendingSave.catchError((Object _) {}).then((
      _,
    ) async {
      final prefs = await SharedPreferences.getInstance();
      await _persist(
        prefs.setStringList('$detectionKey.excludedClasses', saved),
      );
      await _persist(
        prefs.setString(
          '$detectionKey.detectionProfile',
          DetectionProfile.custom.name,
        ),
      );
      // The target may have become active while its write was queued. Only
      // its latest class edit may refresh memory; older completions cannot
      // overwrite a newer immediate active-mode edit.
      _restoreSavedClasses(
        detectionKey,
        revision,
        normalized,
        DetectionProfile.custom,
      );
    });
  }

  void _restoreSavedClasses(
    String detectionKey,
    int revision,
    Set<int> excluded,
    DetectionProfile profile,
  ) {
    if (_detectionKey != detectionKey ||
        _classRevisions[detectionKey] != revision) {
      return;
    }
    if (setEquals(_excludedClassIds, excluded) && detectionProfile == profile) {
      return;
    }
    _excludedClassIds = Set.of(excluded);
    detectionProfile = profile;
    notifyListeners();
  }

  void _loadDetectionSettings(
    SharedPreferences prefs, {
    DetectionProfile defaultProfile = DetectionProfile.campus,
  }) {
    final detectionKey = _detectionKey;
    reduceFalseAlarms =
        prefs.getBool('$detectionKey.reduceFalseAlarms') ?? true;
    final profile = prefs.getString('$detectionKey.detectionProfile');
    detectionProfile = DetectionProfile.values.firstWhere(
      (p) => p.name == profile,
      orElse: () => prefs.containsKey('$detectionKey.excludedClasses')
          ? DetectionProfile.custom
          : defaultProfile,
    );
    final overrides =
        prefs.getStringList('$detectionKey.confidenceOverrides') ?? [];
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
        (prefs.getStringList('$detectionKey.excludedClasses') ??
                detectionProfile.excluded.map((id) => '$id').toList())
            .map(int.tryParse)
            .whereType<int>()
            .where((id) => id >= 0 && id < campusClassNames.length)
            .toSet();
  }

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
    _loadDetectionSettings(
      prefs,
      defaultProfile: _detectorModeId == null
          ? DetectionProfile.campus
          : DetectionProfile.all,
    );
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
    final detectionKey = _detectionKey;
    final classesChanged =
        excludedClasses != null ||
        (profile != null && profile != DetectionProfile.custom);
    final classRevision = classesChanged
        ? _advanceClassRevision(detectionKey)
        : null;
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
    };
    final savedReduceFalseAlarms = reduceFalseAlarms;
    final savedProfile = detectionProfile.name;
    final savedOverrides = _confidenceOverrides.entries
        .map((entry) => '${entry.key}:${entry.value}')
        .toList();
    final savedRate = speechRate;
    final savedClasses = (_excludedClassIds.toList()..sort())
        .map((id) => '$id')
        .toList();
    final savedClassSet = Set<int>.of(_excludedClassIds);
    final savedClassProfile = detectionProfile;
    return _pendingSave = _pendingSave.catchError((Object _) {}).then((
      _,
    ) async {
      final prefs = await SharedPreferences.getInstance();
      for (final value in values.entries) {
        await _persist(prefs.setBool('$key.${value.key}', value.value));
      }
      await _persist(prefs.setDouble('$key.speechRate', savedRate));
      await _persist(
        prefs.setBool(
          '$detectionKey.reduceFalseAlarms',
          savedReduceFalseAlarms,
        ),
      );
      await _persist(
        prefs.setStringList('$detectionKey.excludedClasses', savedClasses),
      );
      await _persist(
        prefs.setString('$detectionKey.detectionProfile', savedProfile),
      );
      await _persist(
        prefs.setStringList(
          '$detectionKey.confidenceOverrides',
          savedOverrides,
        ),
      );
      if (classRevision != null) {
        _restoreSavedClasses(
          detectionKey,
          classRevision,
          savedClassSet,
          savedClassProfile,
        );
      }
    });
  }
}
