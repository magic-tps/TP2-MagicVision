import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/services/speech_session.dart';

Future<void> settleAsync() => Future<void>.delayed(Duration.zero);

class FakeSpeech {
  final spoken = <String>[];
  final outputs = <Completer<void>>[];
  int stopCalls = 0;

  Future<void> cancelInput() async {}

  Future<void> speakOutput(String text) {
    spoken.add(text);
    final output = Completer<void>();
    outputs.add(output);
    return output.future;
  }

  Future<void> stopOutput() async {
    stopCalls++;
    // Mirrors native awaitSpeakCompletion: stop resolves the speak future
    // immediately, while its onCancel event is delivered separately later.
    if (outputs.isNotEmpty && !outputs.last.isCompleted) {
      outputs.last.complete();
    }
  }

  void finish(SpeechSession session) {
    outputs.last.complete();
    session.notifyStopped();
  }

  SpeechSession session({Duration? stopTimeout}) => SpeechSession(
    cancelInput: cancelInput,
    stopOutput: stopOutput,
    speakOutput: speakOutput,
    stopTimeout: stopTimeout ?? const Duration(seconds: 1),
  );
}

void main() {
  test(
    'native audio error frees the warning even without a speak reply',
    () async {
      final fake = FakeSpeech();
      final session = fake.session();
      final first = session.speak('Alto. Escalera al frente.');
      await settleAsync();
      session.notifyStopped(completed: false);
      expect(await first, isFalse);
      final next = session.speak('Alto. Persona al frente.');
      await settleAsync();
      expect(fake.spoken, hasLength(2));
      fake.finish(session);
      expect(await next, isTrue);
    },
  );

  test(
    'replacement waits for cancel ACK after old speak future resolves',
    () async {
      final fake = FakeSpeech();
      final session = fake.session();
      final first = session.speak('Primera');
      await settleAsync();
      final next = session.speak('Segunda');
      await settleAsync();
      expect(await first, isTrue);
      expect(fake.stopCalls, 1);
      expect(fake.spoken, ['Primera']);
      expect(session.active, isTrue);
      expect(session.stopping, isTrue);

      session.notifyStopped();
      // The UI must ignore this old cancellation while the barrier is active.
      expect(session.stopping, isTrue);
      await settleAsync();
      expect(fake.spoken, ['Primera', 'Segunda']);
      expect(session.stopping, isFalse);
      expect(session.active, isTrue);
      var completed = false;
      next.then((_) => completed = true);
      await settleAsync();
      expect(completed, isFalse);
      fake.finish(session);
      expect(await next, isTrue);
      expect(session.active, isFalse);
    },
  );

  test('two replacements share one stop and only the latest starts', () async {
    final fake = FakeSpeech();
    final session = fake.session();
    final first = session.speak('Inicial');
    await settleAsync();
    final older = session.speak('Obsoleta');
    await settleAsync();
    final latest = session.speak('Actual');
    await settleAsync();
    expect(fake.stopCalls, 1);
    expect(fake.spoken, ['Inicial']);
    session.notifyStopped();
    await settleAsync();
    expect(await older, isFalse);
    expect(fake.spoken, ['Inicial', 'Actual']);
    fake.finish(session);
    expect(await first, isTrue);
    expect(await latest, isTrue);
  });

  test(
    'stop supersedes a replacement waiting for the acknowledgement',
    () async {
      final fake = FakeSpeech();
      final session = fake.session();
      final first = session.speak('Inicial');
      await settleAsync();
      final replacement = session.speak('Descartada');
      await settleAsync();
      final stopped = session.stop();
      await settleAsync();
      expect(fake.stopCalls, 1);
      session.notifyStopped();
      await stopped;
      expect(await replacement, isFalse);
      expect(await first, isTrue);
      expect(fake.spoken, ['Inicial']);
      expect(session.active, isFalse);
      expect(session.stopping, isFalse);
    },
  );

  test(
    'freshness is checked after the asynchronous stop acknowledgement',
    () async {
      final fake = FakeSpeech();
      final session = fake.session();
      final first = session.speak('Inicial');
      await settleAsync();
      var fresh = true;
      final replacement = session.speak(
        'Captura vieja',
        isCurrent: () => fresh,
      );
      await settleAsync();
      fresh = false;
      session.notifyStopped();
      expect(await replacement, isFalse);
      expect(await first, isTrue);
      expect(fake.spoken, ['Inicial']);
      expect(session.active, isFalse);
    },
  );

  test(
    'missing native acknowledgement times out without starting replacement',
    () async {
      final fake = FakeSpeech();
      final session = fake.session(
        stopTimeout: const Duration(milliseconds: 20),
      );
      final first = session.speak('Inicial');
      await settleAsync();
      final replacement = session.speak('No iniciar');
      expect(await replacement, isFalse);
      expect(await first, isTrue);
      expect(fake.spoken, ['Inicial']);
      expect(session.stopping, isFalse);
      // The old output remains unconfirmed until its late native callback.
      expect(session.active, isTrue);
      session.notifyStopped();
      expect(session.active, isFalse);
    },
  );

  test(
    'stop invalidates a request still waiting for input cancellation',
    () async {
      final inputCancelled = Completer<void>();
      final spoken = <String>[];
      final session = SpeechSession(
        cancelInput: () => inputCancelled.future,
        stopOutput: () async {},
        speakOutput: (text) async => spoken.add(text),
      );
      final pending = session.speak('No iniciar');
      await session.stop();
      inputCancelled.complete();
      expect(await pending, isFalse);
      expect(spoken, isEmpty);
    },
  );
}
