import 'dart:convert';
import 'dart:io';
import 'package:path_provider/path_provider.dart';
import 'capture_archive.dart';
import 'vision_analysis_service.dart';

class DetectionReviewRecord {
  const DetectionReviewRecord(this.image, this.metadata);
  final File image, metadata;
}

/// Saves only a frame explicitly reported by the user, in private app storage.
/// A reported mistake never establishes that the whole frame is a negative.
class DetectionReviewArchive {
  const DetectionReviewArchive({this.directory, this.maxCaptures = 200});
  final Directory? directory;
  final int maxCaptures;

  Future<DetectionReviewRecord> save({
    required AnalyzedCapture capture,
    required String sessionId,
    required String issue,
    required Set<int> suspectedIndices,
    String note = '',
  }) async {
    if (!RegExp(r'^[a-zA-Z0-9_-]{1,64}$').hasMatch(sessionId) ||
        !RegExp(r'^[a-zA-Z0-9-]{1,64}$').hasMatch(capture.id) ||
        !{'false_positive', 'wrong_class', 'missed_object'}.contains(issue) ||
        suspectedIndices.any(
          (i) => i < 0 || i >= capture.response.detections.length,
        )) {
      throw const FormatException('Datos de revisión inválidos');
    }
    final root =
        directory ??
        Directory(
          '${(await getApplicationSupportDirectory()).path}/detection_review',
        );
    await root.create(recursive: true);
    final target = Directory('${root.path}/${capture.id}');
    if (await target.exists()) {
      throw const FileSystemException('Esta captura ya fue guardada');
    }
    if (await root.list().where((e) => e is Directory).length >= maxCaptures) {
      throw const FileSystemException(
        'Límite de capturas alcanzado; exporta las anteriores',
      );
    }
    final staging = Directory('${root.path}/.${capture.id}.pending');
    await staging.create();
    final image = File('${staging.path}/${capture.id}.jpg');
    final metadata = File('${staging.path}/${capture.id}.json');
    try {
      await image.writeAsBytes(
        stripPrivateJpegMetadata(capture.image.bytes),
        flush: true,
      );
      await metadata.writeAsString(
        jsonEncode({
          'schema_version': 1,
          'capture_id': capture.id,
          'captured_at': capture.capturedAt.toUtc().toIso8601String(),
          'reported_at': DateTime.now().toUtc().toIso8601String(),
          'session_id': sessionId,
          'issue_type': issue,
          'suspected_detection_indices': suspectedIndices.toList()..sort(),
          'note': note.substring(0, note.length > 1000 ? 1000 : note.length),
          'image_width': capture.image.width,
          'image_height': capture.image.height,
          'model_version': capture.response.modelVersion,
          'detection_policy': capture.detectionPolicy,
          'detections': capture.response.detections
              .map((d) => d.toJson())
              .toList(),
          'raw_detections': (capture.rawResponse ?? capture.response).detections
              .map((d) => d.toJson())
              .toList(),
          'annotation_status': 'needs_review',
          'coverage_complete': false,
          'verified_negative': false,
          'explicit_user_save': true,
          'original_metadata_removed': true,
        }),
        flush: true,
      );
      await staging.rename(target.path);
    } catch (_) {
      if (await staging.exists()) await staging.delete(recursive: true);
      rethrow;
    }
    return DetectionReviewRecord(
      File('${target.path}/${capture.id}.jpg'),
      File('${target.path}/${capture.id}.json'),
    );
  }
}
