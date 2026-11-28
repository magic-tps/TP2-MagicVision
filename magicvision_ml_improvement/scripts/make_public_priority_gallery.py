"""Show original public training annotations separately from model proposals."""
from pathlib import Path
import json
import random
from html import escape
import numpy as np
from PIL import Image, ImageDraw

from public_priority_segmentation import ROOT, NAMES, sha


def build():
    dataset = ROOT / 'datasets/priority4_public_v2'
    prep = json.loads((dataset / 'preparation.json').read_text(encoding='utf-8'))
    if sha(dataset / 'manifest.jsonl') != prep['manifest_sha256']:
        raise ValueError('Public data manifest changed')
    rows = [json.loads(line) for line in (dataset / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    rows = [r for r in rows if r['split'] == 'train']
    out = dataset / 'public_samples'
    out.mkdir(exist_ok=True)
    palette = np.array([[65, 65, 65], [235, 60, 80], [0, 210, 220], [255, 150, 0], [145, 100, 245]], dtype=np.uint8)
    sections = []
    selected = []
    used = set()
    labels = ['Otra region', 'Personas', 'Tachos de basura', 'Escaleras', 'Puertas comunes y de vidrio']
    for cls in range(1, 5):
        candidates = [r for r in rows if cls in r['classes'] and r['sha256'] not in used]
        random.Random(20261117 + cls).shuffle(candidates)
        if cls == 4:
            candidates = ([r for r in candidates if r['source'] == 'Trans10K-v2'][:4]
                          + [r for r in candidates if r['source'] == 'ADE20K'][:12])
        candidates = candidates[:16]
        cards = []
        for row in candidates:
            if sha(row['mask']) != row['mask_sha256'] or sha(row['image']) != row['sha256']:
                raise ValueError('Public sample changed')
            used.add(row['sha256'])
            rgb = np.array(Image.open(row['image']).convert('RGB'))
            mask = np.array(Image.open(row['mask']))
            colored = palette[np.minimum(mask, 4)]
            overlay = (.55 * rgb + .45 * colored).astype(np.uint8)
            overlay[mask == 255] = rgb[mask == 255]
            sheet = Image.new('RGB', (1000, 430), 'white')
            draw = ImageDraw.Draw(sheet)
            for index, (title, image) in enumerate((('Imagen de entrenamiento', rgb), ('Mascara publica adaptada', overlay))):
                panel = Image.fromarray(image)
                panel.thumbnail((492, 370))
                sheet.paste(panel, (index * 500 + 4, 28))
                draw.text((index * 500 + 4, 6), title, fill='black')
            draw.text((4, 405), row['source'] + ': ' + row['id'], fill='black')
            filename = row['sha256'] + '.jpg'
            sheet.save(out / filename, quality=92)
            cards.append('<article><p>' + escape(row['source'] + ' / ' + row['id']) + '</p><img loading="lazy" src="' + filename + '"></article>')
            selected.append({'id': row['id'], 'sha256': row['sha256'], 'class': NAMES[cls], 'split': 'train', 'mask_sha256': row['mask_sha256']})
        sections.append('<h2>' + labels[cls] + '</h2>' + ''.join(cards))
    (out / 'selection.json').write_text(json.dumps(selected, indent=2), encoding='utf-8')
    (out / 'index.html').write_text('<!doctype html><html lang="es"><meta charset="utf-8"><title>Mascaras publicas originales</title><style>body{font:16px system-ui;margin:28px;background:#131923;color:#eef2f8}article{margin:28px 0}img{max-width:100%}p{max-width:950px}h2{margin-top:55px}a{color:#79dcff}</style><h1>Datos publicos ya segmentados</h1><p>64 ejemplos del entrenamiento, con anotaciones humanas originales adaptadas a las cuatro prioridades. Estas imagenes no son propuestas de SAM ni del nuevo generador.</p><p>Rojo: personas. Turquesa: tachos. Naranja: escaleras. Violeta: puertas. Gris: otras regiones anotadas. Sin pintar: pixeles no supervisados. Fondo no significa camino libre.</p><p>ADE20K tiene anotacion densa. En Trans10K solo se usan los pixeles anotados como puerta; el resto se ignora para estas cuatro clases.</p>' + ''.join(sections) + '</html>', encoding='utf-8')
    print('Public training annotation examples:', len(selected))


if __name__ == '__main__':
    build()
