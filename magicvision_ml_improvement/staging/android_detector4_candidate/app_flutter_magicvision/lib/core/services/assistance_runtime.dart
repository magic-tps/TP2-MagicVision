import 'dart:async';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

class AssistanceRuntime extends ChangeNotifier {
  AssistanceRuntime({MethodChannel? channel, EventChannel? events})
    : _channel =
          channel ?? const MethodChannel('magicvision/assistance_runtime'),
      _events =
          events ?? const EventChannel('magicvision/assistance_runtime_events');
  final MethodChannel _channel;
  final EventChannel _events;
  StreamSubscription<dynamic>? _subscription;
  bool backgroundActive = false, stoppedByUser = false, _closed = false;
  String? errorMessage, _signature;
  Future<void> _pending = Future.value();
  int _generation = 0;

  void start() {
    _subscription ??= _events.receiveBroadcastStream().listen((event) {
      if (_closed || event is! Map) return;
      backgroundActive = event['background_active'] == true;
      stoppedByUser = event['reason'] == 'user_stop';
      final reason = event['reason'];
      if (reason is String &&
          reason != 'service_stopped' &&
          reason != 'user_stop') {
        errorMessage = reason;
      }
      if (backgroundActive) errorMessage = null;
      notifyListeners();
    }, onError: (_) {});
  }

  Future<void> configure({
    required bool keepScreenOn,
    required bool background,
    bool force = false,
  }) {
    if (_closed) return Future.value();
    final signature = '$keepScreenOn:$background';
    if (!force && signature == _signature) return _pending;
    _signature = signature;
    final generation = ++_generation;
    return _pending = _pending.catchError((Object _) {}).then((_) async {
      if (_closed || generation != _generation) return;
      try {
        final result = await _channel.invokeMapMethod<String, dynamic>(
          'configure',
          {'keep_screen_on': keepScreenOn, 'background': background},
        );
        if (_closed || generation != _generation) return;
        backgroundActive = result?['background_active'] == true;
        stoppedByUser = false;
        errorMessage = null;
      } on MissingPluginException {
        if (_closed) return;
        backgroundActive = false;
      } on PlatformException catch (error) {
        if (_closed || generation != _generation) return;
        backgroundActive = false;
        errorMessage =
            error.message ??
            'No se pudo activar la asistencia con pantalla bloqueada';
      }
      if (!_closed) notifyListeners();
    });
  }

  @override
  void dispose() {
    _closed = true;
    _generation++;
    unawaited(_subscription?.cancel());
    unawaited(
      _channel
          .invokeMethod<void>('configure', {
            'keep_screen_on': false,
            'background': false,
          })
          .catchError((Object _) {}),
    );
    super.dispose();
  }
}
