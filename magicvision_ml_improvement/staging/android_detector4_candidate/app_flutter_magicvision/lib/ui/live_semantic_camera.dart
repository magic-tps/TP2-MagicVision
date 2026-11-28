import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../core/models/semantic_segmentation.dart';
import '../core/models/detection_response.dart';
import '../core/services/detection_policy.dart';
import '../core/services/walking_assist.dart';

typedef LiveRegion = ({int classId, Rect rect, double confidence});

class LiveSemanticFrame {
  const LiveSemanticFrame(this.mask, this.regions, this.capturedAt);
  final SemanticSegmentation mask;
  final List<LiveRegion> regions;
  final DateTime capturedAt;
  static const maxAge = Duration(milliseconds: 500);

  List<TrackedHazard> walkingHazards(DetectionPolicy policy) {
    final engine = CampusRiskEngine();
    // A connected semantic region is evidence of a class, not a person count.
    final byDirection = <(int, String), TrackedHazard>{};
    for (final region in regions) {
      final id = SemanticSegmentation.canonicalClassIds[region.classId - 1];
      final rect = region.rect;
      final detection = Detection(
        classId: id,
        label: detectionClassNames[id],
        confidence: region.confidence,
        bbox: BoundingBox.fromPixels(
          left: rect.left,
          top: rect.top,
          right: rect.right,
          bottom: rect.bottom,
          width: mask.imageWidth,
          height: mask.imageHeight,
        ),
      );
      if (!policy.accepts(detection)) continue;
      final hazard = engine.assess(TrackedHazard(detection));
      final key = (id, hazard.direction);
      final previous = byDirection[key];
      if (previous == null || hazard.score > previous.score) {
        byDirection[key] = hazard;
      }
    }
    return byDirection.values.toList();
  }

  static const modelHash =
      '4b4ef313f587a6ee6f85945a3da36a41d5a1e2c02283f95ee199ee785de58eae';

  factory LiveSemanticFrame.fromEvent(Map event, Set<int> excluded) {
    final w = event['width'] as int, h = event['height'] as int;
    final aspect = event['aspect'] as double;
    final bytes = event['ids'] as Uint8List;
    final confidence = event['confidence'] as Uint8List;
    if (w < 1 ||
        h < 1 ||
        w > 160 ||
        h > 160 ||
        bytes.length != w * h ||
        confidence.length != bytes.length ||
        !aspect.isFinite ||
        aspect <= 0) {
      throw const FormatException('Fotograma de segmentación no válido');
    }
    final sourceW = aspect >= 1 ? 1280 : math.max(1, (1280 * aspect).round());
    final sourceH = aspect <= 1 ? 1280 : math.max(1, (1280 / aspect).round());
    final mask = SemanticSegmentation(
      width: w,
      height: h,
      imageWidth: sourceW,
      imageHeight: sourceH,
      classIds: bytes,
      modelHash: modelHash,
    ).excludingClasses(excluded);
    final ids = mask.classIds;
    final visited = Uint8List(ids.length);
    final queue = Int32List(ids.length);
    final regions = <LiveRegion>[];
    for (var i = 0; i < ids.length; i++) {
      final id = ids[i];
      if (id == 0 || visited[i] != 0) continue;
      var end = 1, total = 0;
      var left = w, top = h, right = 0, bottom = 0;
      visited[i] = 1;
      queue[0] = i;
      void add(int next) {
        if (ids[next] == id && visited[next] == 0) {
          visited[next] = 1;
          queue[end++] = next;
        }
      }

      for (var at = 0; at < end; at++) {
        final p = queue[at];
        final x = p % w, y = p ~/ w;
        left = math.min(left, x);
        top = math.min(top, y);
        right = math.max(right, x);
        bottom = math.max(bottom, y);
        total += confidence[p];
        if (x > 0) add(p - 1);
        if (x + 1 < w) add(p + 1);
        if (y > 0) add(p - w);
        if (y + 1 < h) add(p + w);
      }
      // Tiny regions still paint, but are too small to carry a readable label.
      if (end >= 12) {
        regions.add((
          classId: id,
          confidence: total / (255 * end),
          rect: Rect.fromLTRB(
            left * sourceW / w,
            top * sourceH / h,
            (right + 1) * sourceW / w,
            (bottom + 1) * sourceH / h,
          ),
        ));
      }
    }
    return LiveSemanticFrame(
      mask,
      regions,
      DateTime.fromMillisecondsSinceEpoch(
        event['captured_ms'] as int,
        isUtc: true,
      ),
    );
  }
}

typedef LivePreviewBuilder =
    Widget Function(Widget camera, LiveSemanticFrame? frame);

class LiveSemanticCamera extends StatefulWidget {
  const LiveSemanticCamera({
    super.key,
    required this.camera,
    required this.source,
    required this.excluded,
    required this.builder,
    this.onFrame,
    this.frames,
  });
  final Widget camera;
  final String? source;
  final Set<int> excluded;
  final LivePreviewBuilder builder;
  final ValueChanged<LiveSemanticFrame>? onFrame;
  final Stream<dynamic>? frames;

  @override
  State<LiveSemanticCamera> createState() => _LiveSemanticCameraState();
}

class _LiveSemanticCameraState extends State<LiveSemanticCamera> {
  static const channel = EventChannel('magicvision/live_semantic');
  StreamSubscription<dynamic>? subscription;
  Timer? expiry;
  LiveSemanticFrame? frame;
  bool failed = false;
  int generation = 0;

  @override
  void initState() {
    super.initState();
    _subscribe();
  }

  @override
  void didUpdateWidget(LiveSemanticCamera oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.source != oldWidget.source ||
        widget.frames != oldWidget.frames) {
      _subscribe();
    } else if (widget.excluded.length != oldWidget.excluded.length ||
        !widget.excluded.containsAll(oldWidget.excluded)) {
      frame = null;
    }
  }

  void _subscribe() {
    final token = ++generation;
    expiry?.cancel();
    frame = null;
    failed = false;
    subscription?.cancel();
    subscription = null;
    if (!mounted || token != generation || widget.source == null) return;
    final stream =
        widget.frames ?? channel.receiveBroadcastStream(widget.source);
    subscription = stream.listen(
      (event) {
        if (!mounted || token != generation) return;
        if (event == null) {
          expiry?.cancel();
          setState(() => frame = null);
          return;
        }
        final next = LiveSemanticFrame.fromEvent(event as Map, widget.excluded);
        final age = DateTime.now().toUtc().difference(next.capturedAt);
        if (age.isNegative ||
            age >= LiveSemanticFrame.maxAge ||
            (frame != null && !next.capturedAt.isAfter(frame!.capturedAt))) {
          return;
        }
        expiry?.cancel();
        setState(() {
          frame = next;
          failed = false;
        });
        widget.onFrame?.call(next);
        expiry = Timer(LiveSemanticFrame.maxAge - age, () {
          if (mounted && token == generation) setState(() => frame = null);
        });
      },
      onError: (Object error) {
        if (mounted && token == generation) {
          setState(() {
            frame = null;
            failed = true;
          });
        }
      },
    );
  }

  @override
  Widget build(BuildContext context) => Stack(
    fit: StackFit.expand,
    children: [
      widget.builder(widget.camera, frame),
      if (failed)
        const Align(
          alignment: Alignment.topCenter,
          child: Material(
            color: Colors.black87,
            child: Padding(
              padding: EdgeInsets.all(6),
              child: Text('Segmentación en vivo no disponible'),
            ),
          ),
        ),
    ],
  );

  @override
  void dispose() {
    generation++;
    expiry?.cancel();
    subscription?.cancel();
    super.dispose();
  }
}
