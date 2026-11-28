"""Build the evidence-based general MagicVision report without changing models."""
from pathlib import Path
import hashlib
import json
import sys
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(WORKSPACE / '.android_tools/report_packages'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, KeepTogether, Flowable,
)
from reportlab.pdfgen import canvas
import pypdfium2 as pdfium
from pypdf import PdfReader
from PIL import Image as PILImage, ImageOps, ImageDraw

RUN = ROOT / 'training/runs/priority4_detector100_20261121T060053Z_da6d56b2'
APP = ROOT / 'staging/android_detector4_candidate/app_flutter_magicvision'
REPORT = ROOT / 'reports/general_20261121'
OUT = ROOT / 'output/pdf'
QA = ROOT / 'tmp/pdfs/magicvision_general'
for directory in (REPORT, OUT, QA):
    directory.mkdir(parents=True, exist_ok=True)
PDF = OUT / 'MagicVision_Informe_General_20261121.pdf'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


result = read(RUN / 'result.json')
protocol = read(RUN / 'protocol.json')
history = read(RUN / 'history.json')
summary = read(RUN / 'evaluation/summary.json')
raw = {role: read(RUN / f'evaluation/raw_eval_{role}.json')
       for role in ('source22', 'init4', 'trained4')}
previous = read(ROOT / 'reports/four_class_detector_m_v1/raw_eval_trained4.json')
calibration = read(RUN / 'evaluation/calibration.json')
policy = read(APP / 'assets/models/priority4/confidence_policy.json')
export = read(RUN / 'export/export_report.json')
release = read(ROOT / 'staging/android_detector4_candidate/dual_release_verification.json')
seg = read(ROOT / 'reports/four_class_x_sigmoid_v1/summary.json')
seg_reference = read(ROOT / 'reports/four_class_x_sigmoid_v1/source_x_reference.json')['priority4']
seg_raw = read(ROOT / 'reports/four_class_x_sigmoid_v1/benchmark580_raw_0_5.json')
seg_cal = read(ROOT / 'reports/four_class_x_sigmoid_v1/benchmark580_frozen_thresholds.json')
integral = read(ROOT / 'reports/integral_optimization_20261118/summary.json')
names = ['person', 'trash_can', 'stairs', 'door']
spanish = dict(zip(names, ['Persona', 'Tacho', 'Escaleras', 'Puerta']))


def percent(value, digits=2):
    return f'{100 * value:.{digits}f}'.replace('.', ',')


def aggregate(classes):
    values = list(classes.values())
    tp = sum(v['tp'] for v in values)
    fp = sum(v['fp'] for v in values)
    fn = sum(v['fn'] for v in values)
    return dict(tp=tp, fp=fp, fn=fn,
                p_macro=sum(v['precision'] for v in values)/4,
                r_macro=sum(v['recall'] for v in values)/4,
                f1_macro=sum(v['f1'] for v in values)/4,
                p_micro=tp/(tp+fp) if tp+fp else 0,
                r_micro=tp/(tp+fn) if tp+fn else 0)


points = {key: aggregate(value['classes']) for key, value in raw.items()}
points['previous12'] = aggregate(previous['classes'])
points['app'] = aggregate(policy['selected_validation_points'])
points['precision90'] = aggregate({k: v['selected_validation_point']
                                   for k, v in calibration['classes'].items()})
evidence = dict(date='2026-11-21', detector_result=result,
                comparison_points=points, app_thresholds=policy['thresholds'],
                segmentation_summary={k: seg[k] for k in (
                    'source_priority4_miou_validation580',
                    'raw_0_5_priority4_miou_validation580',
                    'selected_threshold_priority4_miou_validation580',
                    'independent_evaluation', 'android_integrated')},
                release=release)
(REPORT / 'evidence.json').write_text(json.dumps(evidence, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

# Standalone figures use the recorded values and preserve each evaluation scope.
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(7.1, 2.7))
x = [row['epoch'] for row in history]
y = [row['fitness']*100 for row in history]
ax.plot(x, y, color='#126458', linewidth=1.4)
ax.axhline(result['initial_validation_fitness']*100, color='#657480',
           linestyle='--', linewidth=1, label='Candidato inicial de época 0')
best = next(row for row in history if row['epoch'] == result['best_epoch'])
ax.scatter([best['epoch']], [best['fitness']*100], color='#9c3d2a', s=36, zorder=4)
ax.annotate('Mejor checkpoint: época 95', (best['epoch'], best['fitness']*100),
            xytext=(48, 44.8), arrowprops=dict(arrowstyle='-', color='#9c3d2a'), fontsize=9)
ax.set(xlabel='Época del ciclo nuevo', ylabel='AP50:95 nativa (%)', xlim=(0, 102))
ax.grid(axis='y', alpha=.2)
ax.legend(loc='lower left', fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(REPORT / 'curva_detector100.png', dpi=190)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.1, 3.0))
datasets = [raw['source22'], raw['init4'], previous, raw['trained4']]
labels = ['Original 22', 'Inicial 4', 'Entrenado 12', 'Entrenado 100']
xx = list(range(4))
for delta, key, color, label in [(-.18, 'map50_over_four_classes', '#91bdb1', 'mAP50'),
                                 (.18, 'map50_95_over_four_classes', '#126458', 'mAP50:95')]:
    values = [data[key]*100 for data in datasets]
    bars = ax.bar([v+delta for v in xx], values, .34, color=color, label=label)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, value+.8, f'{value:.2f}',
                ha='center', va='bottom', fontsize=8)
ax.set(xticks=xx, xticklabels=labels, ylabel='AP de cajas (%)', ylim=(0, 68))
ax.grid(axis='y', alpha=.15)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, loc='upper left')
fig.tight_layout()
fig.savefig(REPORT / 'comparacion_detectores.png', dpi=190)
plt.close(fig)

FONTDIR = Path('C:/Windows/Fonts')
for family, filename in [('Arial', 'arial.ttf'), ('Arial-Bold', 'arialbd.ttf'),
                         ('Arial-Italic', 'ariali.ttf'), ('Arial-BoldItalic', 'arialbi.ttf')]:
    pdfmetrics.registerFont(TTFont(family, str(FONTDIR / filename)))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold',
                             italic='Arial-Italic', boldItalic='Arial-BoldItalic')
BLACK = colors.HexColor('#111111')
INK = colors.HexColor('#263238')
MUTED = colors.HexColor('#4e5b65')
GREEN = colors.HexColor('#e8f3ed')
LINE = colors.HexColor('#d6dde1')
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='ReportTitle', fontName='Arial-Bold', fontSize=27,
                         leading=32, spaceAfter=13, textColor=BLACK))
styles.add(ParagraphStyle(name='ReportSubtitle', fontName='Arial', fontSize=13,
                         leading=18, spaceAfter=13, textColor=BLACK))
styles.add(ParagraphStyle(name='SectionTitle', fontName='Arial-Bold', fontSize=19,
                         leading=23, spaceAfter=13, textColor=BLACK))
styles.add(ParagraphStyle(name='SubTitle', fontName='Arial-Bold', fontSize=11.4,
                         leading=15, spaceBefore=8, spaceAfter=6, textColor=BLACK))
styles.add(ParagraphStyle(name='ReportBody', fontName='Arial', fontSize=10.25,
                         leading=14.2, spaceAfter=7, textColor=INK))
styles.add(ParagraphStyle(name='ReportSmall', fontName='Arial', fontSize=8.7,
                         leading=11.7, spaceAfter=6, textColor=MUTED))
styles.add(ParagraphStyle(name='TableBody', fontName='Arial', fontSize=9.1,
                         leading=12.1, textColor=INK))
styles.add(ParagraphStyle(name='TableHead', fontName='Arial-Bold', fontSize=9.1,
                         leading=12.1, textColor=BLACK))
styles.add(ParagraphStyle(name='CodeBlock', fontName='Courier', fontSize=8.1,
                         leading=11.2, spaceAfter=8, textColor=BLACK,
                         wordWrap='CJK'))
styles.add(ParagraphStyle(name='Caption', fontName='Arial-Italic', fontSize=8.8,
                         leading=12, spaceAfter=8, textColor=MUTED))

story = []
page_titles = []
WIDTH = 504


def p(text, style='ReportBody'):
    return Paragraph(text, styles[style])


def para(text):
    story.append(p(text))


def sub(text):
    story.append(p(text, 'SubTitle'))


def note(text):
    story.append(p(text, 'ReportSmall'))


def code(text):
    story.append(p(escape(text).replace('\n', '<br/>'), 'CodeBlock'))


def table(rows, widths=None):
    widths = widths or [WIDTH/len(rows[0])]*len(rows[0])
    cell_rows = [[p(str(cell), 'TableHead' if i == 0 else 'TableBody')
                  for cell in row] for i, row in enumerate(rows)]
    item = Table(cell_rows, colWidths=widths, hAlign='LEFT', repeatRows=1)
    item.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), GREEN),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LINEBELOW', (0, 0), (-1, 0), .7, LINE),
        ('LINEBELOW', (0, 1), (-1, -1), .35, LINE),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 7),
        ('RIGHTPADDING', (0, 0), (-1, -1), 7),
    ]))
    story.extend([item, Spacer(1, 9)])


def page(title):
    if story:
        story.append(PageBreak())
    page_titles.append(title)
    story.append(p(title, 'SectionTitle'))


def sources(*ids):
    note('Evidencia local: ' + ', '.join(ids) + '. Las referencias completas están al final del informe.')


class Architecture(Flowable):
    def __init__(self):
        super().__init__()
        self.width, self.height = WIDTH, 142

    def draw(self):
        c = self.canv
        boxes = [(0, 85, 114, 40, 'Cámara', 'JPEG o fotograma'),
                 (150, 85, 185, 40, 'Detector activo', 'Esencial 4 o Completo 22'),
                 (370, 85, 134, 40, 'Depth compartido', 'Distancia estimada'),
                 (150, 7, 185, 46, 'Filtro y seguimiento', 'Riesgo, descripción y voz'),
                 (0, 7, 114, 46, 'OCR independiente', 'Lectura de texto')]
        for x0, y0, w, h, first, second in boxes:
            c.setFillColor(GREEN)
            c.setStrokeColor(LINE)
            c.roundRect(x0, y0, w, h, 6, fill=1, stroke=1)
            c.setFillColor(BLACK)
            c.setFont('Arial-Bold', 9.2)
            c.drawCentredString(x0+w/2, y0+h-15, first)
            c.setFont('Arial', 8.3)
            c.drawCentredString(x0+w/2, y0+11, second)
        c.setStrokeColor(MUTED)
        for x1,y1,x2,y2 in [(114,105,150,105),(335,105,370,105),(243,85,243,53),(437,85,437,30),(437,30,335,30)]:
            c.line(x1,y1,x2,y2)
        c.setFillColor(MUTED)
        c.setFont('Arial',8)
        c.drawString(0,132,'Flujo funcional del APK local 1.2.0')


# 1
page_titles.append('Estado general')
story.append(p('Informe general de MagicVision', 'ReportTitle'))
story.append(p('Entrenamiento evaluación e integración Android', 'ReportSubtitle'))
note('Fecha de corte: 21 de noviembre de 2026 · America/Lima<br/>Proyecto local de tesis · Informe basado en artefactos y código verificables')
sub('Resultado actual')
para('Se completó un nuevo ciclo de <b>100 épocas del detector YOLO26M de cuatro clases</b>. '
     'Su mejor checkpoint, elegido en la época 95, ya está incluido en <b>MagicVision Dual 1.2.0</b> '
     'como modo Esencial. El detector original de 22 clases sigue disponible en el modo Completo. '
     'La instalación anterior y sus pesos se conservaron.')
para('La comparación pública de validación mejora de <b>27,81% a 43,36% de mAP50:95</b> '
     'para las cuatro clases compartidas. La ganancia se concentra en tachos y puertas; '
     'persona y escaleras presentan regresiones en algunas métricas. No hay una mejora uniforme '
     'ni una prueba nueva de desempeño real en campus.')
table([
    ['Componente', 'Estado al cierre'],
    ['Detector Esencial de 4 clases', '100 épocas completas; mejor época 95; exportado e integrado al APK dual.'],
    ['Detector Completo de 22 clases', 'ONNX original conservado; selección desde la cámara.'],
    ['Segmentación de 4 clases', '12 épocas completas; mejor época 4; ONNX experimental fuera del APK.'],
    ['Aplicación e interfaz', 'APK ARM64 compilado; selector visible; ajustes separados por modo.'],
    ['Validación', '202 pruebas Flutter y 4 JVM aprobadas; prueba física de la nueva APK pendiente.'],
], [166,338])
para('Este documento reúne datos, entrenamiento, métricas, decisiones, software y pendientes. '
     'Los informes históricos describen sus respectivas etapas; las decisiones de no integración '
     'anteriores al APK dual no representan el estado actual del detector de 100 épocas.')
note('Lectura: arquitectura y datos, páginas 2–4; detector, páginas 5–8; segmentación, páginas 9–11; '
     'Android e interfaz, páginas 12–14; artefactos, reproducción y pendientes, páginas 15–18.')
sources('F01','F02','F03','F08','F13')

# 2
page('Arquitectura y alcance de cada modelo')
para('MagicVision combina tareas distintas. El detector devuelve cajas y clases; la segmentación '
     'clasifica píxeles; Depth estima profundidad; OCR reconoce texto. Una mejora de mIoU de un '
     'segmentador no demuestra por sí sola una mejora del detector instalado.')
story.extend([Architecture(), Spacer(1,9)])
table([
    ['Tarea', 'Modelo y salida', 'Situación'],
    ['Detección', 'YOLO26M · [1,300,6]<br/>xyxy, confianza e ID', 'Dos grafos disponibles; uno activo cada vez.'],
    ['Profundidad', 'YOLO26m Depth · [1,1,640,640]', 'Compartido; pesos conservados; estimación sin calibración de cámara.'],
    ['Segmentación', 'YOLO26X semántico · [1,4,80,80]<br/>Logits crudos; sigmoid al decodificar', 'Experimento exportado; no incluido en la APK dual.'],
    ['Texto', 'OCR mediante ML Kit', 'Flujo independiente de lectura de texto.'],
], [93,216,195])
sub('Las cuatro clases y sus identificadores')
para('El modelo reducido usa IDs propios 0, 1, 2 y 3 para persona, tacho, escalera y puerta. '
     'La aplicación los transforma a los IDs canónicos <b>0, 10, 5 y 13</b>. '
     'La clase puerta de vidrio mantiene el ID 14 en Completo y no se fusiona con puerta.')
sub('Clases disponibles en Completo')
para('Persona, automóvil, motocicleta, autobús, bicicleta, escaleras, bache, poste, señal de tránsito, '
     'obstáculo, tacho, rampa, desnivel o borde, puerta, puerta de vidrio, silla, mesa o escritorio, '
     'mochila, barrera de obra, pasamanos, cono y extintor. Son 22 categorías del contrato original.')
sources('F03','F04','F05','F09')

# 3
page('Política de datos y trazabilidad')
para('La restricción aplicada a los nuevos entrenamientos exige anotaciones públicas originales '
     'verificables. Para campus se exige geometría manual y aprobación humana explícita. '
     'Una fotografía pública o una propuesta visual no constituye por sí sola ground truth.')
table([
    ['Fuente o material', 'Uso comprobado'],
    ['ADE20K original', 'Máscaras humanas del archivo oficial, verificadas por hash y por píxeles; base del X semántico actual.'],
    ['LVIS original', 'Polígonos humanos y cobertura explícita; usados en el especialista previo de tachos y en la preparación del detector4.'],
    ['Open Images xclick', 'Anotaciones humanas originales para el detector4. No forman parte del X semántico de cuatro salidas.'],
    ['Campus exportado', '11 punteros auditados: pendientes y correcciones del asistente; 0 elegibles para el corpus estricto.'],
    ['Propuestas automáticas', '24.226 máscaras históricas de inspección; training_eligible:false; excluidas como supervisión.'],
    ['Trans10K de espejo', 'Excluido del flujo estricto posterior por linaje original no acreditado.'],
], [135,369])
para('La auditoría de los once punteros exportados no acredita que no exista trabajo manual '
     'sin exportar en CVAT. Acredita que los archivos revisados no cumplen la condición de '
     'incorporación. En los entrenamientos finales descritos aquí se registra <b>cero campus '
     'pendiente, cero etiquetas automáticas y cero correcciones del asistente usadas como GT</b>.')
para('El replay ADE limpio excluyó 28 imágenes de 14 grupos similares entre particiones, '
     '14 máscaras totalmente desconocidas y 63 imágenes de 32 grupos duplicados internos. '
     'De estas últimas, 62 tenían máscaras humanas contradictorias y una era redundante.')
note('La verificación estricta se refiere a la supervisión de las nuevas corridas. No constituye '
     'una auditoría completa del corpus histórico ni de todo el preentrenamiento del detector22 '
     'que se conserva como opción en la app.')
note('Mapillary no se incorporó en la etapa integral documentada por limitaciones de acceso o descarga. '
     'TACO se descartó como sustituto de tachos porque su anotación de residuos no representa la misma clase. '
     'Los avisos y licencias de las fuentes se conservan con sus artefactos; no se declara resuelta una licencia '
     'de distribución por el solo hecho de haber descargado datos.')
sources('F06','F07','F10','F11')

# 4
page('Datos del detector de cuatro clases')
para('El entrenamiento del detector utiliza <b>4.553 fotografías train y 290 val</b>. '
     'Train contiene 2.723 fotos LVIS y 1.830 Open Images; val contiene 257 y 33, respectivamente. '
     'Son conjuntos de detección con cobertura por clase explícita, distintos de las máscaras '
     'del entrenamiento semántico.')
table([
    ['Clase', 'Cajas train', 'Fotos positivas train', 'Cajas val', 'Fotos positivas val', 'Fotos val exhaustivas'],
    ['Persona','228','30','21','7','9'],
    ['Tacho','2.611','1.848','252','176','257'],
    ['Escaleras','1.870','1.549','38','31','31'],
    ['Puerta','491','336','6','5','5'],
    ['Total cajas','5.200','No sumable','317','No sumable','No sumable'],
], [87,67,98,63,91,98])
para('Las fotos por clase no forman grupos disjuntos; sumarlas no produce el número de fotos '
     'únicas. El desbalance es fuerte: persona dispone de 30 fotos positivas en train, '
     'y puerta solo tiene seis cajas de validación en cinco fotografías.')
sub('Cómo se tratan las anotaciones incompletas')
para('Una clase desconocida en una fotografía no se convierte en un negativo de clasificación '
     'ni genera falsos positivos de evaluación. Esto evita penalizar al modelo por objetos que '
     'la fuente no anotó. También limita el alcance: los falsos positivos reportados solo cubren '
     'las combinaciones foto y clase que sí tienen cobertura conocida.')
para('Cada época recorre el conjunto train de 4.553 imágenes con lotes y aumentos. Las 100 épocas '
     'reutilizan esas mismas fotografías: no equivalen a 455.300 fotografías independientes '
     'ni añaden diversidad de origen. Validación se utiliza para seleccionar el checkpoint; '
     'no actualiza los pesos mediante gradientes.')
note('Se preservan particiones protegidas de las fuentes; no se acredita exclusión de estas fotos '
     'respecto de todo el preentrenamiento del modelo original22. La comparación de 290 fotos es '
     'pareada y útil para este proyecto, pero no equivale a un test nuevo de campus.')
sources('F01','F02','F06')

# 5
page('Entrenamiento de cien épocas')
para('El ciclo final es <b>100 épocas adicionales</b> desde el mejor detector4 del ensayo previo '
     'de 12 épocas. Usa pesos de inicialización y un optimizador nuevo. Terminó por máximo '
     'programado; <b>patience=0</b> desactiva la parada temprana. El mejor checkpoint fue el '
     'de la <b>época 95</b>; la época 100 no lo superó.')
table([
    ['Parámetro efectivo', 'Valor'],
    ['Modelo / optimizador', 'YOLO26M de 4 clases / AdamW nuevo'],
    ['Imagen / batch / workers', '640 × 640 / 8 / 4'],
    ['LR clasificadores / cuello y cajas', '0,00005 / 0,000005'],
    ['Warmup / scheduler / LR final', '2 épocas / coseno / 5% de la tasa inicial'],
    ['Weight decay / AMP / semilla', '0,0001 / activado / 20261121'],
    ['Capas y BatchNorm', 'Capas anteriores a 10 y estadísticas BN congeladas'],
    ['Aumentos', 'HSV 0,01/0,20/0,20; traslación 0,03; escala 0,15; flip 0,5'],
    ['Mezcla de fotografías', 'Sin mosaic, mixup, cutmix ni copy-paste'],
], [230,274])
story.append(Image(str(REPORT/'curva_detector100.png'), width=504, height=191))
story.append(p('Curva nativa de validación del entrenamiento. No es la comparación AP101 personalizada '
               'de las páginas siguientes. Las fluctuaciones muestran por qué se conserva best.pt '
               'en lugar de asumir que last.pt es el mejor.', 'Caption'))
note('Se adaptaron los seis clasificadores finales de las ramas one2many y one2one a las cuatro '
     'clases reales. El checkpoint inicial participa como candidato de época 0; su evaluación '
     'no cuenta como una época entrenada. Torch 2.7.1+cu118; entrenamiento Ultralytics 8.4.159.')
sources('F01','F02','F12')

# 6
page('Comparación global de los detectores')
para('La comparación usa las mismas 290 fotos, anotaciones y cobertura por clase, imagen 640 '
     'y máximo global de 100 detecciones. En Original22 se aplica Top100 antes de proyectar '
     'a cuatro categorías. No se añade NMS. AP usa todos los scores cacheados; los puntos '
     'P/R usan confianza estrictamente mayor que float32(0,30) e IoU de emparejamiento 0,5.')
rows = [['Modelo', 'mAP50 %', 'mAP50:95 %', 'P macro %', 'R macro %']]
for title, data, key in [('Original 22',raw['source22'],'source22'),
                          ('Inicial 4 sin ajuste',raw['init4'],'init4'),
                          ('Entrenado 12',previous,'previous12'),
                          ('Entrenado 100',raw['trained4'],'trained4')]:
    rows.append([title,percent(data['map50_over_four_classes']),
                 percent(data['map50_95_over_four_classes']),
                 percent(points[key]['p_macro']),percent(points[key]['r_macro'])])
table(rows,[154,83,95,86,86])
story.append(Image(str(REPORT/'comparacion_detectores.png'), width=504, height=213))
para('Frente al detector original22, el modelo final gana <b>20,66 puntos de mAP50</b> y '
     '<b>15,55 puntos de mAP50:95</b>. Frente al ensayo de 12 épocas, mAP50:95 sube '
     'de 39,26% a 43,36%, una mejora adicional de 4,10 puntos. El control Inicial4 permite '
     'separar el efecto de retirar clases del efecto del ajuste posterior.')
note('Estas son métricas AP101 personalizadas del comparador del proyecto. La reevaluación nativa '
     'del mejor checkpoint registra mAP50=61,40% y mAP50:95=44,52%; usa otro recorrido y Top300. '
     'No debe reemplazar las cifras pareadas anteriores ni contarse como una época 101.')
sources('F02','F12')

# 7
page('Resultados por clase y falsas detecciones')
para('Las cifras siguientes corresponden al mismo punto operativo crudo de confianza >0,30. '
     'La mejora media no describe por igual a las cuatro categorías.')
rows = [['Clase', 'P original → nuevo %', 'R original → nuevo %', 'AP50:95 original → nuevo %']]
for name in names:
    old,new=raw['source22']['classes'][name],raw['trained4']['classes'][name]
    rows.append([spanish[name],f"{percent(old['precision'])} → {percent(new['precision'])}",
                 f"{percent(old['recall'])} → {percent(new['recall'])}",
                 f"{percent(old['ap50_95'])} → {percent(new['ap50_95'])}"])
table(rows,[91,133,135,145])
rows=[['Clase nueva','TP','FP','FN','Cajas reales']]
for name in names:
    c=raw['trained4']['classes'][name]
    rows.append([spanish[name],c['tp'],c['fp'],c['fn'],c['ground_truth_boxes']])
table(rows,[160,72,72,72,128])
para('<b>Tachos y puertas explican la mayor parte de la ganancia.</b> Tachos pasa de recuperar '
     '5,56% a 50,40% de las cajas. Puerta pasa de cero a tres aciertos de seis. Sin embargo, '
     'persona baja de 38,10% a 28,57% de recall y escaleras de 86,84% a 81,58%. '
     'Sus AP50:95 también retroceden ligeramente.')
sub('Qué significa la precisión media')
para('La precisión <b>macro</b> promedia las cuatro clases y sube de 55,11% a 76,67%. '
     'La precisión <b>micro</b> agrega todas las cajas y baja de 76,39% a 73,25%. '
     'El original suma 55 TP, 17 FP y 262 FN; el nuevo suma 167 TP, 61 FP y 150 FN. '
     'Se detectan muchos más objetos y también aparecen más falsos positivos en términos absolutos.')
note('Una precisión alta basada en tres o seis aciertos no ofrece una estimación estable de campo. '
     'No se presenta 76,67% como exactitud general del APK ni se afirma que las falsas alarmas '
     'se redujeron frente al original22 en el punto crudo.')
sub('Cómo leer las métricas')
para('<b>TP</b> es un acierto, <b>FP</b> una detección falsa y <b>FN</b> un objeto omitido. '
     '<b>Precisión</b>=TP/(TP+FP); <b>recall</b>=TP/(TP+FN). F1 equilibra ambas. '
     'AP resume la curva precisión y recall; mAP promedia clases. mAP50 usa IoU0,50 para '
     'comparar cajas y mAP50:95 promedia varios IoU de0,50 a0,95. El <b>mIoU semántico</b> '
     'promedia intersección sobre unión por clase en píxeles y pertenece a otra tarea.')
sources('F02')

# 8
page('Umbrales utilizados en la aplicación')
para('El entrenamiento y la app usan el mismo checkpoint, pero una política de confianza '
     'selecciona qué detecciones se muestran. Se evaluaron dos criterios con validación: '
     'precisión90 y máximo F0,5. <b>La APK dual usa F0,5</b>, que da más peso a precisión '
     'y mantiene mayor recuperación que el perfil precisión90 de este experimento.')
rows=[['Clase','Umbral app','TP / FP / FN','P app %','R app %','Umbral P90']]
for name in names:
    point=policy['selected_validation_points'][name]
    rows.append([spanish[name],str(policy['thresholds'][name]).replace('.',','),
                 f"{point['tp']} / {point['fp']} / {point['fn']}",
                 percent(point['precision']),percent(point['recall']),
                 str(calibration['thresholds'][name]).replace('.',',')])
table(rows,[89,75,113,73,73,81])
rows=[['Política del candidato','P macro %','P micro %','R macro %','TP / FP / FN']]
for label,key in [('Crudo >0,30','trained4'),('Precisión90','precision90'),('App F0,5','app')]:
    v=points[key]
    rows.append([label,percent(v['p_macro']),percent(v['p_micro']),percent(v['r_macro']),
                 f"{v['tp']} / {v['fp']} / {v['fn']}"])
table(rows,[134,86,86,86,112])
para('El umbral 0,925 de precisión90 para tachos consigue 91,67% de precisión en val, '
     'pero solo 4,37% de recall. En la app se usa 0,40: 77,40% de precisión y 44,84% '
     'de recall de validación. El compromiso es explícito; no se atribuye a la app el '
     '96,25% de precisión macro del perfil precisión90.')
para('La política automática de cada modo se vincula al SHA256 del checkpoint correspondiente. '
     'Los umbrales personalizados, las clases excluidas y la reducción de falsas alarmas se '
     'guardan por separado para Esencial y Completo. La política original de 22 clases '
     'se conserva sin trasladarle los valores calibrados para el nuevo detector.')
note('La selección F0,5 usa candidatos de la validación existente, con el menor umbral como '
     'desempate. No añade evidencia independiente. Si el usuario desactiva el filtro de confianza '
     'o cambia umbrales, el punto operativo deja de ser el de esta tabla.')
sources('F02','F03','F13')

# 9
page('Segmentación general y diagnóstico histórico')
para('La caída histórica de <b>51,45% a 51,36%</b> correspondía al segmentador S y al recorrido '
     'anterior de evaluación de prioridades. No era la mAP del detector del teléfono. '
     'La auditoría encontró problemas de entrenamiento, composición de datos y coherencia '
     'del decoder; no existe evidencia para atribuir la caída a una sola causa.')
table([
    ['Hallazgo', 'Implicación y corrección documentada'],
    ['Warmup de sesgos', 'lr0=1e-5 heredaba warmup_bias_lr=0,1. Se corrigió a cero y se probó; esa corrección aislada no recuperó toda la calidad.'],
    ['Orden de interpolación y agrupación', 'Predictor y validador procesaban las clases en orden diferente. Se unificó el recorrido nativo; no se cuenta un cambio de evaluador como mejora del modelo.'],
    ['Selección de negativos', 'La preparación anterior retenía 10% y reutilizaba hash de muestreo/división, sesgando negativos. Se preparó replay con negativos y aislamiento verificable.'],
], [142,362])
para('Con decoder nativo consistente, el S original y el ajuste fallido dan mIoU4 '
     '51,39% → 51,24%, y mIoU150 43,44% → 42,11%. Estas son las comparaciones pertinentes '
     'para ese recorrido; no se mezclan con el 51,45% del historial.')
rows=[['Modelo semántico original','Resolución','mIoU150 %','mIoU4 %']]
for model in integral['models']:
    if model['label'] in ['S original640','M original640','L original640','X original640']:
        rows.append([model['label'],'640',percent(model['native150_miou']),percent(model['priority4_miou'])])
table(rows,[211,81,106,106])
para('En las mismas 580 fotografías, X original es la referencia más fuerte evaluada '
     'para las cuatro prioridades: 58,31%. Son evaluaciones locales de pesos publicados, '
     'no cuatro entrenamientos nuevos locales. El modelo X reducido de la página siguiente '
     'emite solo cuatro canales y no hereda una métrica de 150 clases.')
sources('F08','F09')

# 10
page('Segmentación entrenada de cuatro clases')
para('Se completó un entrenamiento independiente del <b>YOLO26X semántico</b> con cuatro '
     'salidas sigmoid. Usa <b>20.119 fotografías ADE originales de train</b>, incluidas '
     '11.250 negativas para las prioridades, y 577 de validación interna. Se entrenó '
     'durante <b>12 épocas</b> y se eligió la <b>época 4</b>. No hay un ciclo de 100 '
     'épocas de este segmentador verificado en el cierre actual.')
para('Configuración: AdamW, imagen640, batch8, primera época solo clasificadores y once '
     'posteriores desde la capa10; BN congeladas. La pérdida combina BCE densa, Dice de '
     'las cuatro clases y BCE auxiliar×0,4. El fondo es implícito y el ID255 no aporta pérdida. '
     'El test reservado de 463 fotos no selecciona este checkpoint.')
rows=[['Variante en benchmark580','mIoU4 %']]
for label,value in [('X150 original proyectado',seg['source_priority4_miou_validation580']),
                     ('X4 entrenado, umbral0,5',seg['raw_0_5_priority4_miou_validation580']),
                     ('X4 entrenado, calibrado',seg['selected_threshold_priority4_miou_validation580'])]:
    rows.append([label,percent(value,3)])
table(rows,[367,137])
rows=[['Clase','IoU original %','IoU crudo %','IoU calibrado %']]
for name in names:
    rows.append([spanish[name],percent(seg_reference['classes'][name]['iou'],3),
                 percent(seg_raw['classes'][name]['iou'],3),percent(seg_cal['classes'][name]['iou'],3)])
table(rows,[115,129,130,130])
para('El calibrado mejora la media descriptiva en 1,30 puntos frente a X150, pero puerta '
     'pierde 3,57 puntos de IoU. Los umbrales elegidos son 0,8 para persona y 0,1 para '
     'las otras clases. La precisión de píxeles de tachos calibrada es 81,03%, no 90%.')
note('<b>Alcance decisivo:</b> las 577 fotos de selección están contenidas en las 580 del benchmark. '
     'No es un test independiente. El intervalo bootstrap95% de la diferencia calibrada '
     '[-2,40; +5,74] puntos tampoco corrige el sesgo de selección. El ONNX FP32 de 149.924.459 '
     'bytes está exportado y comprobado, pero no integrado en Android ni probado en teléfono.')
sources('F08','F09','F10')

# 11
page('Especialistas y experimentos no promovidos')
para('La investigación produjo candidatos útiles para diagnóstico, aunque varios no '
     'cumplieron todos los criterios. Sus métricas se conservan como resultados de '
     'experimentos distintos; no se trasladan al detector4 de la nueva APK.')
table([
    ['Línea de trabajo', 'Resultado y decisión'],
    ['Especialista binario LVIS de tachos', '10 épocas. 3.261 fotos originales: 2.723 train, 257 val, 281 test; 2.357 recortes train adicionales no son fotos independientes.'],
    ['Filtro congelado de ese especialista', 'Test281: precisión de píxeles 87,84% → 89,50%; recall 18,80% → 18,46%; FP píxeles 24.307 → 20.234. No llegó al objetivo90 y no se promovió.'],
    ['Filtro L posterior', 'En val257, ONNX real: P94,43%, R20,42%, umbral0,985. Alta precisión con cobertura baja; no es una nueva prueba positiva independiente.'],
    ['Fusión detector y segmentación', 'Se ensayaron veto semántico y NMS. Las variantes registradas no aprobaron el criterio completo de precisión, recall y FP. No se incorporaron.'],
    ['Alternativas de capacidad y cuantización', 'Se evaluaron S/M/L/X y grafos INT8 en investigación. No sustituyen automáticamente el runtime FP32 verificado del APK dual.'],
], [155,349])
sub('Negativos y automatización de máscaras')
para('La auditoría posterior del X4 sobre 481 fotos negativas fuera de selección contabiliza '
     'solo píxeles humanos conocidos. Encontró falsos positivos en las cuatro clases, '
     'especialmente puerta. Esa auditoría negativa no mide recall positivo ni precisión global.')
para('Las propuestas automáticas pueden servir para inspección y apoyo a una revisión humana. '
     'No se admitieron como GT por el simple hecho de ser generadas. La política actual '
     'mantiene fuera del entrenamiento las propuestas y las revisiones pendientes.')
note('SegFormer y DeepLab se documentaron como alternativas consultadas; no se presenta aquí '
     'un entrenamiento local de esas arquitecturas que no esté acreditado por los artefactos.')
sources('F07','F08','F09','F11')

# 12
page('Integración Android y cambio de modelos')
para('MagicVision Dual integra dos grafos de detección reales. Esencial no se implementa '
     'ocultando 18 categorías del modelo original: carga el ONNX entrenado de cuatro clases. '
     'Completo carga el ONNX original22. En la primera apertura se selecciona Esencial; '
     'las aperturas posteriores recuperan la última elección guardada.')
table([
    ['Aspecto', 'Implementación comprobada'],
    ['Assets por modo', 'Carpetas priority4 y general22 con ONNX, configuración, etiquetas y política de confianza separadas.'],
    ['Validación de contrato', 'SHA256, tamaño, etiquetas, metadata de clases, tensores, modo solicitado y proveedor CPU antes de aceptar la sesión.'],
    ['Cambio seguro de resultados', 'Pausa del bucle y la voz, cancelación de generaciones anteriores, espera de inferencia pendiente, limpieza de cajas y pistas.'],
    ['Sesiones nativas', 'Un trabajador serial y una sesión detector activa; Depth compartido permanece cargado durante el cambio.'],
    ['Recuperación', 'Ante fallo, se intenta restaurar el detector anterior y se informa. Si tampoco puede restaurarse, queda error visible.'],
    ['Preferencias', 'Filtros y confianza separados por modo; presentación, voz y ajustes de ejecución compartidos.'],
], [148,356])
sub('Preprocesado y tareas conservadas')
para('Se mantiene RGB, entrada NCHW640, división por255 y letterbox114 con interpolación '
     'alineada a la referencia. El detector end2end no requiere NMS adicional. OCR y selección '
     'de cámara siguen disponibles; las voces y el seguimiento consumen resultados del '
     'modelo activo. No se mantiene en pantalla una detección del modo anterior al cambiar.')
para('Depth conserva sus pesos y comparte el tensor de entrada. La cámara no está calibrada '
     'para distancia física. El runtime diferencia una estimación del modelo de una medición '
     'calibrada; el informe no acredita exactitud métrica de las distancias anunciadas.')
note('La corrección de preprocesado se heredó de la versión1.1.4. Sus pruebas redujeron en '
     'una fotografía el error máximo de tensor frente a OpenCV de24/255 a1/255; eso verifica '
     'fidelidad de la entrada, no una mejora universal de reconocimiento.')
sources('F03','F04','F05','F09','F13')

# 13
page('Interfaz de MagicVision Dual')
para('La pantalla prioriza el vídeo y las acciones principales. Arriba se ve el modo activo; '
     'en Esencial aparecen las cuatro clases. El selector permite pasar a Completo. '
     'Abajo se agrupan descripción, pausa y lectura; los controles secundarios están '
     'en Más opciones y Vista y último análisis.')
ui = APP / 'build/ui_review'
images = [Image(str(ui/'essential.png'),width=212,height=471),
          Image(str(ui/'selector.png'),width=212,height=471)]
image_table=Table([[images[0],images[1]]],colWidths=[252,252])
image_table.setStyle(TableStyle([('ALIGN',(0,0),(-1,-1),'CENTER'),
                                ('VALIGN',(0,0),(-1,-1),'TOP'),
                                ('LEFTPADDING',(0,0),(-1,-1),0),
                                ('RIGHTPADDING',(0,0),(-1,-1),0)]))
story.append(image_table)
story.append(Spacer(1,8))
story.append(p('Izquierda: Esencial y acciones principales. Derecha: selector de alcance. '
               '<b>Son capturas de pruebas deterministas con datos de ejemplo</b>; el fondo '
               'gris representa el área donde se muestra la cámara en uso real.', 'Caption'))
note('Se verificaron layouts estrechos, horizontal, texto ampliado, cámara ausente, controles '
     'y estados de cambio o error. La revisión visual de widgets no sustituye una prueba '
     'física de cámara, TalkBack, micrófono o interacción en el teléfono.')
sources('F13','F14')

# 14
page('Verificación y rendimiento medido')
table([
    ['Comprobación del cierre dual', 'Resultado'],
    ['Suite Flutter', '202 pruebas aprobadas; una integración remota TLS optativa omitida. El APK usa inferencia local.'],
    ['Análisis estático Flutter', 'Sin incidencias.'],
    ['Pruebas JVM Android', '4 aprobadas, 0 fallos. Compilación Kotlin/release correcta.'],
    ['APK final', 'Firma, identidad Android, actividad de entrada, ARM64 y assets verificados.'],
    ['Preservación', '126 archivos de la app estable auditados sin cambios; APK1.1.4 conservado por SHA256.'],
    ['Exportación detector4', 'ONNX checker y paridad de cuatro fotos: 7 detecciones emparejadas; error máximo de caja <0,000145 píxeles.'],
], [174,330])
sub('Latencia de red en CPU de escritorio')
table([
    ['Detector', 'Mediana ms', 'P95 ms', 'Alcance'],
    ['Nuevo4', '135,01', '137,09', '20 ejecuciones; 4 hilos CPU'],
    ['Original22', '133,67', '136,43', 'Mismos inputs y medición intercalada'],
], [124,97,97,186])
para('Estos tiempos excluyen cámara, preparación de imagen, decodificación, voz y planificación '
     'Android. <b>Reducir a cuatro clases no acreditó una aceleración</b>: ambos conservan '
     'la arquitectura M. No se convierten estas medianas en FPS del teléfono.')
para('Existe un registro histórico debug de diez capturas de octubre de2026: mediana total '
     '2.179,20ms, inferencia598,19ms y Depth777,70ms. Corresponde al detector anterior '
     'y otro estado de la app; no es un benchmark de la versión dual1.2.0 ni una '
     'comparación antes/después válida para esta entrega.')
note('No había dispositivo ADB conectado durante el cierre dual. No se han medido en esta '
     'versión latencia de extremo a extremo, RAM pico, consumo de batería, temperatura, '
     'errores de cámara o calidad de alertas en campus. No se activaron NNAPI/QNN/GPU '
     'Android por suposiciones de compatibilidad.')
sources('F03','F04','F15','F16')

# 15
page('Artefactos entregados y observaciones de trazabilidad')
para('La aplicación entregada es <b>MagicVision_1.2.0_DUAL.apk</b>, versión1.2.0+7, '
     'ID <b>com.example.mi_app.dualmode</b>. Se instala como MagicVision Dual y conserva '
     'la instalación anterior. Requiere Android7/API24 o superior y ARM64.')
table([
    ['Artefacto', 'Tamaño y ubicación'],
    ['APK dual', '273.902.081 bytes =273,90MB decimales ≈261,21MiB.<br/>01_app_magicvision_final/MagicVision_1.2.0_DUAL.apk'],
    ['Detector4 ONNX', '81.695.702 bytes; carpeta assets/models/priority4.'],
    ['Detector22 ONNX', '81.731.115 bytes; carpeta assets/models/general22.'],
    ['Depth ONNX', '88.385.057 bytes; compartido en assets/models.'],
    ['Segmentador4 experimental', '149.924.459 bytes; models/priority4_x_sigmoid_v1/semantic_four_class_fp32.onnx; fuera del APK.'],
    ['Código de la versión dual', 'magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision.'],
], [150,354])
sub('Identidad del APK y del nuevo detector')
note('Los valores siguientes son SHA256 completos; el reporte de verificación incluye '
     'además las configuraciones, etiquetas y políticas efectivamente empaquetadas.')
for label, value in [('APK dual',release['apk_sha256']),
                     ('Checkpoint detector4',result['best_checkpoint_sha256']),
                     ('ONNX detector4',export['onnx_sha256']),
                     ('ONNX original22',export['baseline_onnx_sha256'])]:
    note('<b>'+label+'</b>')
    code(value)
sub('Inconsistencia informativa detectada al hacer este informe')
para('El protocolo, la consola y el checkpoint prueban <b>Ultralytics8.4.159</b> en el '
     'entrenamiento. Dos campos informativos del JSON empaquetado de priority4 conservan '
     '8.4.56 por herencia del baseline. No son campos consumidos por el runtime, pero '
     'deben corregirse en la siguiente revisión de trazabilidad. El export usa torch.onnx.export; '
     'su versión exacta de Ultralytics no quedó registrada. Sí constan Torch2.7.1+cu118 '
     'y ONNX Runtime1.23.2. El presente informe no modifica los pesos ni el APK entregado.')
note('El APK usa la firma local Android Debug de las compilaciones del proyecto. La distribución '
     'formal requiere su gestión de firma de producción; no se acredita publicación en una tienda.')
sources('F01','F03','F04','F15','F17')

# 16
page('Uso y reproducción del trabajo')
sub('Probar la aplicación entregada')
para('Instalar el APK dual del directorio01_app_magicvision_final y abrir MagicVision Dual. '
     'Conceder cámara y, para los comandos, micrófono. La primera apertura prepara Esencial. '
     'Usar el selector superior para cambiar a Completo y comprobar que se limpian las '
     'detecciones previas. La prueba física debe registrar modo, cámara y versión exactos.')
sub('Recompilar la aplicación')
para('Desde magicvision_ml_improvement, ejecutar en PowerShell:')
code('.\\scripts\\build_dual_android.ps1 -RunChecks')
para('El script usa el SDK local, ejecuta pruebas y análisis, y genera '
     'build/app/outputs/flutter-apk/app-release.apk dentro de la app de staging. '
     'El build conserva la resolución de dependencias para regenerar el registro release '
     'después de las pruebas; omitirla dejaba una referencia generada al plugin de integración.')
sub('Ver o repetir el detector de cien épocas')
para('La corrida completada conserva console.log, history.json, fit/results.csv, '
     'protocol.json, result.json, fit/weights/best.pt, last.pt y el estado de reanudación. '
     'Para volver a experimentar, crear una salida nueva; no sobrescribir la corrida completada.')
code('.\\ENTRENAR_DETECTOR_4_CLASES_100.cmd --help\n'
     '.\\ENTRENAR_DETECTOR_4_CLASES_100.cmd --output "training\\runs\\detector4_100_nuevo"')
para('Para una interrupción de una corrida en curso, usar su carpeta completa:')
code('.\\REANUDAR_DETECTOR_4_CLASES_100.cmd "training\\runs\\MI_CORRIDA"')
para('La reanudación recupera modelo, optimizador y scheduler hasta completar el mismo '
     'objetivo de100. No añade otras100 ni utiliza best.pt como sustituto del estado completo '
     'del optimizador. Los checkpoints reducidos antiguos no sirven para esa recuperación.')
sub('Separar detector y segmentación')
para('ENTRENAR_4_CLASES.cmd corresponde a la segmentación anterior. '
     'ENTRENAR_DETECTOR_4_CLASES_100.cmd corresponde al entrenamiento de cajas descrito '
     'en este informe. Los archivos LEER_RESULTADOS.txt y la documentación específica '
     'explican los resultados de cada ejecución.')
sources('F01','F12','F17','F18')

# 17
page('Limitaciones y siguientes verificaciones')
para('El resultado actual permite experimentar con dos detectores desde una misma interfaz. '
     'La evidencia todavía no acredita funcionamiento fiable en campus ni mejora de todas '
     'las categorías. Los pendientes siguientes se derivan de los datos y pruebas ya revisados.')
table([
    ['Orden', 'Pendiente concreto', 'Evidencia que debe producir'],
    ['1', 'Evaluación manual independiente del campus, separada por ruta, sesión, ubicación y día.', 'Fotos y negativos difíciles revisados; particiones congeladas; ninguna imagen usada para elegir umbrales pasa al test.'],
    ['2', 'Aumentar soporte de personas y puertas y revisar regresiones de escaleras.', 'Más positivos diversos y cobertura negativa conocida; P/R/F1/AP por clase, no solo la media.'],
    ['3', 'Probar la APK dual en el teléfono de destino y comparar ambos modos.', 'Latencia P50/P95, RAM pico, batería, temperatura, cámara, micrófono, bloqueo de pantalla, errores y recuperación.'],
    ['4', 'Medir calidad de la asistencia temporal.', 'Falsas alertas por minuto, omisiones, repetición, estabilidad de pistas y antigüedad de las detecciones.'],
    ['5', 'Cerrar la evaluación del segmentador4 antes de integrarlo.', 'Prueba positiva independiente y negativos; revisión de puerta y bordes; coste móvil y contrato de máscaras.'],
    ['6', 'Corregir metadata informativa y preparar distribución formal.', 'Versiones de productor acreditadas, firma de producción y documentación del release coherentes con sus hashes.'],
], [50,226,228])
para('La validación de interfaz debe incluir TalkBack, texto ampliado, bajo contraste ambiental '
     'y gestos en un dispositivo real. La evaluación de distancias requiere calibración '
     'y referencia física; un mapa de Depth numéricamente coherente no demuestra metros exactos.')
para('Los umbrales de validación son puntos de operación provisionales. Cualquier ajuste '
     'posterior debe hacerse en calibración y congelarse antes de evaluar un test nuevo. '
     'La ausencia de detecciones no se interpreta como confirmación de paso libre.')
sources('F02','F03','F08','F13','F16')

# 18
page('Referencias primarias y ubicación de la evidencia')
note('Rutas relativas a magicvision_ml_improvement, salvo indicación. B designa '
     'training/runs/priority4_detector100_20261121T060053Z_da6d56b2. '
     'A designa staging/android_detector4_candidate/app_flutter_magicvision. '
     'Las rutas se conservan en el proyecto; este informe no incorpora datos privados nuevos.')
refs = [
 ('F01','B/result.json; B/protocol.json; B/history.json; B/fit/args.yaml; B/fit/results.csv; B/final_native_validation.json.'),
 ('F02','B/evaluation/protocol.json; summary.json; raw_eval_source22.json; raw_eval_init4.json; raw_eval_trained4.json; calibration.json; thresholds.json.'),
 ('F03','staging/android_detector4_candidate/dual_release_verification.json; dual_model_assets.json; source_preservation_before.json.'),
 ('F04','B/export/export_report.json; B/export/detector4_fp32.onnx; A/assets/models/priority4/model_config.json y confidence_policy.json.'),
 ('F05','A/lib/core/config/detection_mode.dart; local_model_config.dart; detector_class_contract.dart; A/assets/models/depth_config.json.'),
 ('F06','datasets/verified_detection4_v1/preparation.json; datasets/verified_priority4_sigmoid_v1/preparation.json; configs/verified_training_policy.json.'),
 ('F07','docs/DATOS_VERIFICADOS_20261118.md; datasets/verified_ade150_v1/campus_manual_audit.json; datasets/verified_ade150_replay_v2/within_train_duplicate_audit.json.'),
 ('F08','reports/four_class_x_sigmoid_v1/summary.json; source_x_reference.json; benchmark580_raw_0_5.json; benchmark580_frozen_thresholds.json; paired_bootstrap580.json.'),
 ('F09','docs/OPTIMIZACION_INTEGRAL_20261118.md; reports/integral_optimization_20261118/summary.json; audit_segmentation.md; verified_sources.md.'),
 ('F10','training/semantic_runs/priority4_x_sigmoid_v1/config.json, result.json e history.json; models/priority4_x_sigmoid_v1/export_report.json.'),
 ('F11','reports/verified_training_20261118/trash_test/comparison.json; reports/four_class_x_sigmoid_v1/background_audit481/report.json.'),
 ('F12','reports/four_class_detector_m_v1/raw_eval_trained4.json; B/compare_to_previous12.json; docs/ENTRENAMIENTO_AMBOS_4_CLASES_20261121.md.'),
 ('F13','A/lib/main.dart; core/services/{local_object_detection_service,vision_analysis_service,assistance_preferences,walking_assist,detection_policy}.dart; Android LocalInferenceBridge.kt.'),
 ('F14','A/lib/ui/{vision_workspace,detector_mode_sheet,assistance_settings_sheet}.dart; A/test/dual_mode_ui_test.dart; A/build/ui_review/.'),
 ('F15','A/tools/local_inference/artifacts/{dual_flutter_tests.log,dual_native_unit_tests.log,dual_release_build.log,dual_apk_badging.txt,dual_apk_signature.txt}.'),
 ('F16','../01_app_magicvision_final/app_flutter_magicvision/tools/local_inference/artifacts/phone_latency_before.json. Registro histórico debug, distinto del APK dual.'),
 ('F17','scripts/package_dual_detector_app.py; scripts/verify_dual_android_release.py; scripts/build_dual_android.ps1; ../01_app_magicvision_final/MAGICVISION_DUAL_1.2.0.md.'),
 ('F18','docs/EJECUTAR_DETECTOR_4_CLASES_100.md; training/four_class_detector_train100.py; scripts/build_general_report_20261121.py; reports/general_20261121/evidence.json.'),
]
for key, text in refs:
    story.append(p('<b>'+key+'</b> '+escape(text), 'ReportSmall'))
note('Este informe integra las etapas históricas y el release dual posterior. Los indicadores '
     'android_integrated:false de una exportación anterior describen aquel momento; la integración '
     'del detector100 se acredita con F03 y F15. Para el segmentador4 sigue vigente la falta '
     'de integración Android. Fecha de corte del cliente:21/11/2026.')


class NumberedCanvas(canvas.Canvas):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.states=[]

    def showPage(self):
        self.states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        count=len(self.states)
        for state in self.states:
            self.__dict__.update(state)
            self.setFillColor(MUTED)
            self.setFont('Arial',8)
            if self._pageNumber > 1:
                self.drawString(54,762,'MagicVision · Informe general · 21 noviembre 2026')
            self.drawString(54,30,'Evidencia local · No equivale a validación de campo')
            self.drawRightString(558,30,f'{self._pageNumber} / {count}')
            super().showPage()
        super().save()


doc=SimpleDocTemplate(str(PDF),pagesize=letter,rightMargin=54,leftMargin=54,
                      topMargin=49,bottomMargin=49,
                      title='Informe general de MagicVision',
                      author='Proyecto MagicVision',
                      subject='Entrenamiento evaluación e integración Android al 21 noviembre 2026')
doc.build(story,canvasmaker=NumberedCanvas)
reader=PdfReader(str(PDF))
assert len(reader.pages)==18, f'Expected18 pages, rendered{len(reader.pages)}'
for i,page_obj in enumerate(reader.pages):
    text=page_obj.extract_text()
    assert text and len(text)>200, f'Empty or sparse page{i+1}'
    assert '\ufffd' not in text, f'Broken glyph page{i+1}'
pdf=pdfium.PdfDocument(str(PDF))
for i in range(len(pdf)):
    bitmap=pdf[i].render(scale=1.55)
    bitmap.to_pil().save(QA/f'page-{i+1:02d}.png')
    bitmap.close()
pdf.close()
thumbs=[]
for i in range(18):
    im=PILImage.open(QA/f'page-{i+1:02d}.png').convert('RGB')
    im.thumbnail((306,396))
    panel=PILImage.new('RGB',(326,424),'#d9dee1')
    panel.paste(im,((326-im.width)//2,10))
    ImageDraw.Draw(panel).text((12,407),f'Página {i+1}',fill='black')
    thumbs.append(panel)
contact=PILImage.new('RGB',(978,2544),'white')
for i,panel in enumerate(thumbs): contact.paste(panel,((i%3)*326,(i//3)*424))
contact.save(QA/'contact-sheet.png')
with PDF.open('rb') as stream: pdf_sha=hashlib.file_digest(stream,'sha256').hexdigest()
(REPORT/'report_verification.json').write_text(json.dumps(dict(
    pdf=str(PDF),pages=18,sha256=pdf_sha,figures=[str(REPORT/'curva_detector100.png'),
    str(REPORT/'comparacion_detectores.png')],sources=refs,model_files_modified=False,
    apk_modified=False,visual_review_pending=True),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'pdf':str(PDF),'pages':18,'bytes':PDF.stat().st_size,
                  'sha256':pdf_sha,'qa':str(QA)},indent=2))
