import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/core/services/detection_policy.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() => SharedPreferences.setMockInitialValues({}));

  test(
    'mode filters stay isolated while voice and display stay shared',
    () async {
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await prefs.load();
      await prefs.selectDetectionMode('essential');
      expect(prefs.excludedClassIds, isEmpty);
      await prefs.update(
        excludedClasses: {13},
        confidenceOverrides: {'trash_can': .8},
        boxes: false,
        rate: .60,
      );
      await prefs.selectDetectionMode('complete');
      expect(prefs.detectionProfile, DetectionProfile.all);
      expect(prefs.excludedClassIds, isEmpty);
      expect(prefs.confidenceOverrides, isEmpty);
      expect(prefs.showBoxes, isFalse);
      expect(prefs.speechRate, .60);
      await prefs.update(excludedClasses: {1, 2}, fewerFalseAlarms: false);
      await prefs.selectDetectionMode('essential');
      expect(prefs.excludedClassIds, {13});
      expect(prefs.confidenceOverrides, {'trash_can': .8});
      expect(prefs.reduceFalseAlarms, isTrue);
      final restored = AssistancePreferences();
      addTearDown(restored.dispose);
      await restored.load();
      await restored.selectDetectionMode('complete');
      await restored.load();
      expect(restored.excludedClassIds, {1, 2});
      expect(restored.reduceFalseAlarms, isFalse);
      expect(restored.confidenceOverrides, isEmpty);
      expect(restored.showBoxes, isFalse);
    },
  );

  test('new complete mode keeps all 22 classes enabled after reload', () async {
    final prefs = AssistancePreferences();
    addTearDown(prefs.dispose);
    await prefs.selectDetectionMode('complete');
    await prefs.load();
    expect(prefs.detectionProfile, DetectionProfile.all);
    expect(prefs.enabledClassCount, 22);
    expect(prefs.confidenceOverrides, isEmpty);
  });

  test('mode changes wait for writes in the original namespace', () async {
    final prefs = AssistancePreferences();
    addTearDown(prefs.dispose);
    await prefs.selectDetectionMode('essential');
    final saved = prefs.update(excludedClasses: {5});
    await prefs.selectDetectionMode('complete');
    await saved;
    expect(prefs.excludedClassIds, isEmpty);
    await prefs.selectDetectionMode('essential');
    expect(prefs.excludedClassIds, {5});
  });
}
