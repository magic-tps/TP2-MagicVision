import '../config/campus_contract.dart';
import 'walking_assist.dart' show campusSpanish;

enum AssistanceAction {
  cameraBack,
  cameraFront,
  cameraUsb,
  cameraPicker,
  settings,
  boxesOn,
  boxesOff,
  labelsOn,
  labelsOff,
  confidenceOn,
  confidenceOff,
  hapticsOn,
  hapticsOff,
  conciseOn,
  conciseOff,
}

String normalizeAssistanceCommand(String value) => value
    .toLowerCase()
    .replaceAll('á', 'a')
    .replaceAll('é', 'e')
    .replaceAll('í', 'i')
    .replaceAll('ó', 'o')
    .replaceAll('ú', 'u')
    .replaceAll(RegExp(r'[^a-z0-9 ]'), ' ')
    .replaceAll(RegExp(r'\s+'), ' ')
    .trim();

class DetectionClassCommand {
  const DetectionClassCommand(this.classId, this.enabled);
  final int classId;
  final bool enabled;
}

DetectionClassCommand? parseDetectionClassCommand(String value) {
  final match = RegExp(
    r'^(activar|incluir|detectar|desactivar|excluir|ignorar|quitar|silenciar) (?:la clase |clase )?(.+)$',
  ).firstMatch(normalizeAssistanceCommand(value));
  if (match == null) return null;
  final names = <String, int>{
    for (var id = 0; id < campusClassNames.length; id++)
      normalizeAssistanceCommand(campusSpanish(campusClassNames[id])): id,
    'personas': 0,
    'gente': 0,
    'peatones': 0,
    'autos': 1,
    'carros': 1,
    'motocicletas': 2,
    'autobuses': 3,
    'bicicletas': 4,
    'escaleras': 5,
    'huecos': 6,
    'postes': 7,
    'obstaculos': 9,
    'rampas': 11,
    'desniveles': 12,
    'puertas': 13,
    'sillas': 15,
    'mesas': 16,
    'mochilas': 17,
    'conos': 20,
  };
  final id = names[match.group(2)];
  return id == null
      ? null
      : DetectionClassCommand(
          id,
          const {'activar', 'incluir', 'detectar'}.contains(match.group(1)),
        );
}

/// Only explicit complete phrases are accepted, before generic "leer/describe".
AssistanceAction? parseAssistanceAction(String command) {
  final normalized = command
      .toLowerCase()
      .replaceAll('á', 'a')
      .replaceAll('é', 'e')
      .replaceAll('í', 'i')
      .replaceAll('ó', 'o')
      .replaceAll('ú', 'u')
      .replaceAll(RegExp(r'[^a-z0-9 ]'), ' ')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();
  const phrases = <String, AssistanceAction>{
    'usar camara trasera': AssistanceAction.cameraBack,
    'cambiar a camara trasera': AssistanceAction.cameraBack,
    'usar camara frontal': AssistanceAction.cameraFront,
    'cambiar a camara frontal': AssistanceAction.cameraFront,
    'usar camara usb': AssistanceAction.cameraUsb,
    'usar arducam': AssistanceAction.cameraUsb,
    'seleccionar camara': AssistanceAction.cameraPicker,
    'cambiar camara': AssistanceAction.cameraPicker,
    'ajustes de asistencia': AssistanceAction.settings,
    'mostrar cuadros': AssistanceAction.boxesOn,
    'ocultar cuadros': AssistanceAction.boxesOff,
    'mostrar etiquetas': AssistanceAction.labelsOn,
    'ocultar etiquetas': AssistanceAction.labelsOff,
    'mostrar porcentajes': AssistanceAction.confidenceOn,
    'ocultar porcentajes': AssistanceAction.confidenceOff,
    'activar vibracion': AssistanceAction.hapticsOn,
    'desactivar vibracion': AssistanceAction.hapticsOff,
    'respuestas breves': AssistanceAction.conciseOn,
    'respuestas detalladas': AssistanceAction.conciseOff,
  };
  return phrases[normalized];
}
