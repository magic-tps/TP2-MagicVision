import 'dart:convert';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mi_app/core/config/semantic_model_config.dart';
import 'package:mi_app/core/models/detection_response.dart' as data;
import 'package:mi_app/core/services/detection_policy.dart';
import 'package:mi_app/core/services/local_semantic_processing.dart';
import 'package:mi_app/core/services/local_yolo_processing.dart';
import 'package:mi_app/main.dart' show Detection, LiveDetectionPreview;
import 'package:mi_app/ui/magicvision_theme.dart';
import 'package:mi_app/ui/vision_workspace.dart';

void main() {
  testWidgets('renders actual model pixels after the deployed confidence policy', (
    tester,
  ) async {
    const fixture = 'test/fixtures/semantic_people';
    final meta =
        jsonDecode(File('$fixture/metadata.json').readAsStringSync())
            as Map<String, dynamic>;
    final width = meta['image_width'] as int;
    final height = meta['image_height'] as int;
    final config = SemanticModelConfig.parse(
      File(SemanticModelConfig.configAsset).readAsStringSync(),
    );
    final mask = decodeLocalSemantic((
      File('$fixture/logits.f32le').readAsBytesSync(),
      LocalTensorImage(
        Uint8List(0),
        width,
        height,
        (meta['gain'] as num).toDouble(),
        meta['pad_left'] as int,
        meta['pad_top'] as int,
      ),
      config,
    ));
    final raw = data.DetectionResponse(
      requestId: 'real-onnx-ui-review',
      processingTimeMs: 0,
      imageWidth: width,
      imageHeight: height,
      segmentation: mask,
      detections: (meta['raw_detector_detections'] as List)
          .map(
            (row) =>
                data.Detection.fromJson(Map<String, dynamic>.from(row as Map)),
          )
          .toList(),
    );
    final policy = DetectionPolicy.parse(
      File('assets/models/priority4/confidence_policy.json').readAsStringSync(),
    );
    final filtered = policy.apply(raw, {});
    expect(filtered.detections, isNotEmpty);
    expect(filtered.segmentation!.classIds.any((value) => value > 0), isTrue);
    for (var i = 0; i < mask.classIds.length; i++) {
      expect(
        filtered.segmentation!.classIds[i] == 0 ||
            filtered.segmentation!.classIds[i] == mask.classIds[i],
        isTrue,
        reason: 'Gating must never invent a semantic pixel.',
      );
    }
    final detections = filtered.detections
        .map(
          (d) => Detection(
            label: d.label,
            confidence: d.confidence,
            sourceSize: Size(width.toDouble(), height.toDouble()),
            rect: Rect.fromLTRB(
              d.bbox.left * width,
              d.bbox.top * height,
              d.bbox.right * width,
              d.bbox.bottom * height,
            ),
          ),
        )
        .toList();
    ui.Image? photo;
    await tester.runAsync(() async {
      final codec = await ui.instantiateImageCodec(
        File('$fixture/photo.png').readAsBytesSync(),
      );
      photo = (await codec.getNextFrame()).image;
      codec.dispose();
      const fontRoot =
          'C:/Users/User/Desktop/Tomas/Tesis/.android_tools/flutter/bin/cache/artifacts/material_fonts';
      if (File('$fontRoot/roboto-regular.ttf').existsSync()) {
        final loader = FontLoader('Roboto');
        for (final name in ['roboto-regular.ttf', 'roboto-bold.ttf']) {
          loader.addFont(
            Future.value(
              ByteData.sublistView(File('$fontRoot/$name').readAsBytesSync()),
            ),
          );
        }
        await loader.load();
      }
      final iconFont = File(
        'C:/Users/User/Desktop/Tomas/Tesis/.android_tools/flutter/bin/cache/artifacts/material_fonts/MaterialIcons-Regular.otf',
      );
      if (iconFont.existsSync()) {
        final loader = FontLoader('MaterialIcons')
          ..addFont(
            Future.value(ByteData.sublistView(iconFont.readAsBytesSync())),
          );
        await loader.load();
      }
    });
    addTearDown(() => photo?.dispose());
    final output = Directory('build/semantic_review')
      ..createSync(recursive: true);
    for (final size in [const Size(412, 915), const Size(915, 412)]) {
      tester.view.physicalSize = size;
      tester.view.devicePixelRatio = 1;
      await tester.pumpWidget(
        MaterialApp(
          theme: MagicVisionTheme.dark,
          home: RepaintBoundary(
            key: const Key('real-semantic-review'),
            child: VisionWorkspace(
              preview: LiveDetectionPreview(
                camera: ColoredBox(
                  color: Colors.black,
                  child: RawImage(image: photo, fit: BoxFit.contain),
                ),
                detections: detections,
                segmentation: filtered.segmentation,
                segmentationMode: true,
              ),
              ready: true,
              continuous: true,
              reading: false,
              busy: false,
              speaking: false,
              listening: false,
              status: 'Cámara lista',
              description: 'Personas frente a ti.',
              voiceStatus: '',
              lastWords: '',
              objects: const ['person'],
              highRisk: false,
              hasCurrentAnalysis: true,
              onToggle: () {},
              onDescribe: () {},
              onReading: () {},
              onStopSpeaking: () {},
              onReconnect: () {},
              onTool: (_) {},
              onSelectDetectorMode: (_) async {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      final boundary = tester.renderObject<RenderRepaintBoundary>(
        find.byKey(const Key('real-semantic-review')),
      );
      await tester.runAsync(() async {
        final image = await boundary.toImage();
        final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
        final name = size.width < size.height ? 'portrait' : 'landscape';
        File(
          '${output.path}/real_model_$name.png',
        ).writeAsBytesSync(bytes!.buffer.asUint8List());
        image.dispose();
      });
    }
    tester.view.resetPhysicalSize();
    tester.view.resetDevicePixelRatio();
    File('${output.path}/real_model_scope.json').writeAsStringSync(
      jsonEncode({
        'source': meta['id'],
        'photo_sha256': meta['source_sha256'],
        'semantic_model_sha256': config.modelHash,
        'accepted_detections': filtered.detections.length,
        'semantic_foreground_pixels': filtered.segmentation!.classIds
            .where((x) => x > 0)
            .length,
        'scope':
            'Real desktop ONNX model output in Flutter UI; not a live phone screenshot or independent accuracy evaluation',
      }),
    );
  });
}
