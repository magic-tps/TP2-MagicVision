import 'dart:async';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
// Fault injection uses the implementation interface of the existing plugin.
// ignore: depend_on_referenced_packages
import 'package:shared_preferences_platform_interface/shared_preferences_platform_interface.dart';
import 'package:mi_app/core/services/assistance_preferences.dart';
import 'package:mi_app/core/services/detection_policy.dart';

class _ControlledStore extends InMemorySharedPreferencesStore {
  _ControlledStore() : super.empty();
  String? pausedSuffix, failedSuffix, falseSuffix;
  Completer<void>? started, release;

  @override
  Future<bool> setValue(String valueType, String key, Object value) async {
    if (falseSuffix != null && key.endsWith(falseSuffix!)) {
      falseSuffix = null;
      return false;
    }
    if (failedSuffix != null && key.endsWith(failedSuffix!)) {
      failedSuffix = null;
      throw StateError('Injected preference write failure');
    }
    if (pausedSuffix != null && key.endsWith(pausedSuffix!)) {
      pausedSuffix = null;
      started!.complete();
      await release!.future;
    }
    return super.setValue(valueType, key, value);
  }
}

Map<String, Object?> snapshot(SharedPreferences store) => {
  for (final key in store.getKeys()) key: store.get(key),
};

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() => SharedPreferences.setMockInitialValues({}));
  const key = AssistancePreferences.key;

  test(
    'inactive edit changes only its class keys and leaves active model and shared settings untouched',
    () async {
      SharedPreferences.setMockInitialValues({
        '$key.essential.reduceFalseAlarms': true,
        '$key.essential.confidenceOverrides': ['trash_can:0.8'],
      });
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await prefs.load();
      await prefs.selectDetectionMode('complete');
      await prefs.update(
        excludedClasses: {1, 14},
        fewerFalseAlarms: false,
        confidenceOverrides: {'person': .65},
        boxes: false,
        brief: false,
        rate: .62,
      );
      final store = await SharedPreferences.getInstance();
      final before = snapshot(store);
      var notifications = 0;
      prefs.addListener(() => notifications++);
      await prefs.setExcludedClassesForMode('essential', {-1, 0, 1, 5, 13, 22});
      expect(notifications, 0);
      expect(prefs.excludedClassIds, {1, 14});
      expect(prefs.detectionProfile, DetectionProfile.custom);
      expect(prefs.confidenceOverrides, {'person': .65});
      expect(prefs.reduceFalseAlarms, isFalse);
      expect(prefs.showBoxes, isFalse);
      expect(prefs.concise, isFalse);
      expect(prefs.speechRate, .62);
      expect(await prefs.excludedClassesForMode('essential'), {0, 5, 13});
      expect(notifications, 0);
      final after = snapshot(store);
      for (final changed in [
        '$key.essential.excludedClasses',
        '$key.essential.detectionProfile',
      ]) {
        before.remove(changed);
        after.remove(changed);
      }
      expect(after, before);
      expect(store.getString('$key.essential.detectionProfile'), 'custom');
      expect(store.getStringList('$key.essential.excludedClasses'), [
        '0',
        '5',
        '13',
      ]);
    },
  );

  test(
    'active edit is immediate and copies both input and returned sets',
    () async {
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await prefs.selectDetectionMode('essential');
      var notifications = 0;
      prefs.addListener(() => notifications++);
      final input = {0, 1, 10, 99};
      final saved = prefs.setExcludedClassesForMode('essential', input);
      expect(prefs.excludedClassIds, {0, 10});
      expect(prefs.detectionProfile, DetectionProfile.custom);
      expect(notifications, 1);
      input.add(13);
      await saved;
      final read = await prefs.excludedClassesForMode('essential');
      read.add(5);
      expect(prefs.excludedClassIds, {0, 10});
      expect(await prefs.excludedClassesForMode('essential'), {0, 10});
    },
  );

  test(
    'inactive read follows stored profile and all-enabled mode defaults without mutation',
    () async {
      SharedPreferences.setMockInitialValues({
        '$key.complete.detectionProfile': 'campus',
        '$key.essential.excludedClasses': ['0', '1', '5', 'bad', '-1', '22'],
      });
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await prefs.load();
      final legacy = prefs.excludedClassIds;
      expect(
        await prefs.excludedClassesForMode('complete'),
        DetectionProfile.campus.excluded,
      );
      expect(await prefs.excludedClassesForMode('essential'), {0, 5});
      expect(prefs.excludedClassIds, legacy);
      SharedPreferences.setMockInitialValues({});
      expect(await prefs.excludedClassesForMode('essential'), isEmpty);
      expect(await prefs.excludedClassesForMode('complete'), isEmpty);
    },
  );

  test(
    'both all-off and all-on model choices persist across preference restart',
    () async {
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await prefs.setExcludedClassesForMode('essential', {0, 10, 5, 13});
      await prefs.setExcludedClassesForMode(
        'complete',
        Set<int>.from(List.generate(22, (id) => id)),
      );
      final store = await SharedPreferences.getInstance();
      SharedPreferences.setMockInitialValues({
        for (final entry in snapshot(store).entries) entry.key: entry.value!,
      });
      final restored = AssistancePreferences();
      addTearDown(restored.dispose);
      await restored.load();
      expect(await restored.excludedClassesForMode('essential'), {
        0,
        10,
        5,
        13,
      });
      expect(
        await restored.excludedClassesForMode('complete'),
        Set<int>.from(List.generate(22, (id) => id)),
      );
      await restored.setExcludedClassesForMode('essential', {});
      await restored.selectDetectionMode('essential');
      expect(restored.excludedClassIds, isEmpty);
      expect(await restored.excludedClassesForMode('complete'), hasLength(22));
    },
  );

  test(
    'rapid writes and queued model changes preserve captured target namespaces',
    () async {
      final controlled = _ControlledStore();
      SharedPreferencesStorePlatform.instance = controlled;
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await prefs.selectDetectionMode('essential');
      await prefs.update(rate: .61, confidenceOverrides: {'trash_can': .8});
      controlled.pausedSuffix = '.complete.excludedClasses';
      controlled.started = Completer<void>();
      controlled.release = Completer<void>();
      final first = prefs.setExcludedClassesForMode('complete', {1});
      await controlled.started!.future;
      final mode = prefs.selectDetectionMode('complete');
      final lastComplete = prefs.setExcludedClassesForMode('complete', {2});
      final essential = prefs.setExcludedClassesForMode('essential', {5});
      var readCompleted = false;
      final read = prefs.excludedClassesForMode('complete').then((value) {
        readCompleted = true;
        return value;
      });
      await Future<void>.delayed(Duration.zero);
      expect(readCompleted, isFalse);
      controlled.release!.complete();
      await Future.wait([first, mode, lastComplete, essential]);
      expect(await read, {2});
      expect(prefs.excludedClassIds, {2});
      expect(await prefs.excludedClassesForMode('essential'), {5});
      expect(prefs.speechRate, .61);
      await prefs.selectDetectionMode('essential');
      expect(prefs.confidenceOverrides, {'trash_can': .8});
      expect(prefs.excludedClassIds, {5});
    },
  );

  test(
    'older inactive write completion cannot overwrite a newer active tap',
    () async {
      final controlled = _ControlledStore();
      SharedPreferencesStorePlatform.instance = controlled;
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await prefs.selectDetectionMode('essential');
      controlled.pausedSuffix = '.complete.excludedClasses';
      controlled.started = Completer<void>();
      controlled.release = Completer<void>();
      final select = prefs.selectDetectionMode('complete');
      final old = prefs.setExcludedClassesForMode('complete', {2});
      await controlled.started!.future;
      final latest = prefs.setExcludedClassesForMode('complete', {3});
      expect(prefs.excludedClassIds, {3});
      controlled.release!.complete();
      await Future.wait([select, old, latest]);
      expect(prefs.excludedClassIds, {3});
      expect(await prefs.excludedClassesForMode('complete'), {3});
    },
  );

  test(
    'a failed inactive save does not poison later writes or mode selection',
    () async {
      final controlled = _ControlledStore();
      SharedPreferencesStorePlatform.instance = controlled;
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await prefs.selectDetectionMode('essential');
      controlled.failedSuffix = '.complete.excludedClasses';
      await expectLater(
        prefs.setExcludedClassesForMode('complete', {1}),
        throwsStateError,
      );
      await prefs.setExcludedClassesForMode('complete', {2});
      await prefs.selectDetectionMode('complete');
      expect(prefs.excludedClassIds, {2});
      await prefs.setExcludedClassesForMode('essential', {13});
      expect(await prefs.excludedClassesForMode('essential'), {13});
    },
  );

  test(
    'new API rejects unknown modes while legacy unscoped update retains its contract',
    () async {
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await expectLater(
        prefs.excludedClassesForMode('invalid'),
        throwsArgumentError,
      );
      expect(
        () => prefs.setExcludedClassesForMode('invalid', {}),
        throwsArgumentError,
      );
      await prefs.update(excludedClasses: {-1, 0, 1, 10, 22});
      expect(prefs.excludedClassIds, {0, 1, 10});
      await prefs.setExcludedClassesForMode('essential', {0, 1, 10, 99});
      expect(prefs.excludedClassIds, {0, 1, 10});
      expect(await prefs.excludedClassesForMode('essential'), {0, 10});
    },
  );

  for (final active in [true, false]) {
    for (final suffix in ['excludedClasses', 'detectionProfile']) {
      test(
        '${active ? 'active' : 'inactive'} $suffix false result reports failure and a later class save succeeds',
        () async {
          final controlled = _ControlledStore();
          SharedPreferencesStorePlatform.instance = controlled;
          final prefs = AssistancePreferences();
          addTearDown(prefs.dispose);
          await prefs.selectDetectionMode('essential');
          await prefs.update(
            excludedClasses: {13},
            rate: .60,
            fewerFalseAlarms: false,
          );
          final target = active ? 'essential' : 'complete';
          controlled.falseSuffix = '.$target.$suffix';
          final failed = prefs.setExcludedClassesForMode(target, {0});
          // Preserve the existing optimistic contract without changing another
          // active model's filtering when the edit targets an inactive model.
          expect(prefs.excludedClassIds, active ? {0} : {13});
          await expectLater(failed, throwsStateError);
          expect(prefs.excludedClassIds, active ? {0} : {13});
          final persistedAfterFailure = await controlled.getAll();
          if (suffix == 'excludedClasses') {
            expect(
              persistedAfterFailure['flutter.$key.$target.excludedClasses'],
              active ? ['13'] : isNull,
            );
          }
          await prefs.setExcludedClassesForMode(target, {5});
          expect(await prefs.excludedClassesForMode(target), {5});
          expect(prefs.excludedClassIds, active ? {5} : {13});
          expect(prefs.speechRate, .60);
          expect(prefs.reduceFalseAlarms, isFalse);
          final persisted = await controlled.getAll();
          expect(persisted['flutter.$key.$target.excludedClasses'], ['5']);
          expect(persisted['flutter.$key.$target.detectionProfile'], 'custom');
          await prefs.selectDetectionMode(target);
          expect(prefs.excludedClassIds, {5});
        },
      );
    }
  }

  test(
    'active global boolean false result is surfaced and its write queue recovers',
    () async {
      final controlled = _ControlledStore();
      SharedPreferencesStorePlatform.instance = controlled;
      final prefs = AssistancePreferences();
      addTearDown(prefs.dispose);
      await prefs.selectDetectionMode('essential');
      controlled.falseSuffix = '.boxes';
      final failed = prefs.update(boxes: false);
      expect(prefs.showBoxes, isFalse);
      await expectLater(failed, throwsStateError);
      await prefs.update(boxes: true);
      expect(prefs.showBoxes, isTrue);
      expect((await controlled.getAll())['flutter.$key.boxes'], isTrue);
    },
  );
}
