import 'dart:async';

/// Serializes speech replacement around the native stop acknowledgement.
///
/// A TTS stop may resolve the old speak future before its cancellation event.
/// Starting another utterance in that gap would let the old event clear the
/// state of the new utterance. [stopping] stays true until that event arrives.
class SpeechSession {
  SpeechSession({
    required this.cancelInput,
    required this.stopOutput,
    required this.speakOutput,
    this.stopTimeout = const Duration(milliseconds: 1500),
  });

  final Future<void> Function() cancelInput;
  final Future<void> Function() stopOutput;
  final Future<void> Function(String) speakOutput;
  final Duration stopTimeout;

  int _request = 0;
  int? _activeRequest;
  Completer<bool>? _nativeOutcome;
  bool _active = false;
  _StopCycle? _stopCycle;

  bool get active => _active;
  bool get stopping => _stopCycle != null;

  /// Returns whether output was started, waiting for its completion if started.
  /// Only the latest request may start, and freshness is checked after waits.
  Future<bool> speak(String text, {bool Function()? isCurrent}) async {
    final request = ++_request;
    bool current() => request == _request && (isCurrent?.call() ?? true);
    if (text.trim().isEmpty || !current()) return false;
    try {
      await cancelInput();
      if (!current()) return false;
      final stopped = await _ensureStopped();
      if (!stopped || !current()) return false;
      _active = true;
      _activeRequest = request;
      // Some Android engines report an error or cancellation through the
      // handler without resolving the original speak method call.
      final outcome = Completer<bool>();
      _nativeOutcome = outcome;
      try {
        return await Future.any([
          speakOutput(text).then((_) => true),
          outcome.future,
        ]);
      } finally {
        if (identical(_nativeOutcome, outcome)) _nativeOutcome = null;
      }
    } catch (_) {
      // Failure of an old output must not clear the replacement's state.
      if (_activeRequest == request && !stopping) {
        _active = false;
        _activeRequest = null;
      }
      return false;
    }
  }

  /// Invalidates pending requests and coalesces concurrent native stops.
  Future<void> stop() async {
    ++_request;
    await _ensureStopped();
  }

  /// Call from native cancel, completion, and error handlers before UI updates.
  void notifyStopped({bool completed = true}) {
    final outcome = _nativeOutcome;
    if (outcome != null && !outcome.isCompleted) outcome.complete(completed);
    _active = false;
    _activeRequest = null;
    final cycle = _stopCycle;
    if (cycle != null && !cycle.acknowledged.isCompleted) {
      cycle.acknowledged.complete();
    }
  }

  Future<bool> _ensureStopped() {
    final pending = _stopCycle;
    if (pending != null) return pending.result;
    if (!_active) return Future.value(true);
    final cycle = _StopCycle();
    // Install the barrier before stopOutput, which may notify synchronously.
    _stopCycle = cycle;
    cycle.result = _stopAndWait(cycle);
    return cycle.result;
  }

  Future<bool> _stopAndWait(_StopCycle cycle) async {
    try {
      await Future.wait<void>([
        Future<void>.sync(stopOutput),
        cycle.acknowledged.future,
      ]).timeout(stopTimeout);
      return true;
    } catch (_) {
      // Without the native acknowledgement, do not start replacement audio.
      return false;
    } finally {
      if (identical(_stopCycle, cycle)) _stopCycle = null;
    }
  }
}

class _StopCycle {
  final acknowledged = Completer<void>();
  late final Future<bool> result;
}
