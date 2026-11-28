"""Separate semantic, instance proposal and historical hazard detector contracts."""
import yaml
from .common import read_rows, write_rows, sha, write_json
from .export_dataset import dataset_yaml


def initialize_layout(ctx):
    ctx.initialize()
    (ctx.root/"training/semantic_runs").mkdir(parents=True,exist_ok=True)
    (ctx.root/"training/semantic_runs/README.md").write_text(
        "# Ejecuciones semánticas futuras\n\nNo se inició entrenamiento. Separar mIoU/IoU/pixel accuracy de mAP de detección.\n",encoding="utf-8")
    (ctx.dataset/"dataset.yaml").write_text(yaml.safe_dump(dataset_yaml(ctx,ctx.dataset),sort_keys=False),encoding="utf-8")
    (ctx.dataset/"README.md").write_text(
        "# MagicVision Semantic v1 — candidato\n\n"+
        "Las imágenes piloto se referencian en manifests/pilot_300_manifest.jsonl y CSV.\n"+
        "annotations/auto contiene propuestas; annotations/reviewed contiene versiones importadas y recibos reales.\n"+
        "No existen máscaras aprobadas por el mero hecho de ejecutar el pipeline.\n"+
        "images/ y masks/ de esta raíz permanecen vacíos hasta una materialización explícita.\n"+
        "El dataset.yaml describe el formato pero todavía no es un release entrenable.\n"+
        "Los releases aprobados se exportan a releases/ con su propio YAML y test congelado.\n"+
        "255 significa desconocido/ignorado; 0 es indoor_floor. Los RGB de previews/CVAT no son máscaras de entrenamiento.\n\n"+
        "[Flujo y comandos](../../docs/semantic_preparation/README.md).\n",encoding="utf-8")
    hazards=ctx.root/"datasets/magicvision_hazards_v1"
    for name in ("images","labels","manifests"):(hazards/name).mkdir(parents=True,exist_ok=True)
    # Reuse the historical detection contract without relabelling or copying any source files.
    original=yaml.safe_load((ctx.source/"data.yaml").read_text(encoding="utf-8"))
    original["path"]=str(ctx.source)
    (hazards/"dataset.yaml").write_text(yaml.safe_dump(original,sort_keys=False),encoding="utf-8")
    rows=read_rows(ctx.source/"manifest.jsonl")
    write_rows(hazards/"manifests/source_references.jsonl",[
        {"id":r["id"],"image":r["image"],"label":r["label"],"sha256":r["sha256"],
         "label_sha256":r["input_label_sha256"],"split":r["split"],"source":r["source"],
         "annotation_usage":r["annotation_usage"],"format":"yolo_detection_bbox"} for r in rows])
    (hazards/"README.md").write_text(
        "# Detector de peligros: referencias históricas\n\n"+
        "Contrato separado YOLO detección Campus22 de 22 clases, sin máscaras semánticas ni polígonos SAM.\n"+
        "dataset.yaml referencia el dataset histórico verificado; images/labels locales no duplican sus ficheros.\n"+
        "Manifiesto con hashes en manifests/source_references.jsonl. No es una nueva revisión ni aprobación de las anotaciones heredadas.\n"+
        "No se cambiaron IDs ni splits y no se entrenó este detector. Un detector futuro con subconjunto de clases requiere conversión/versionado explícitos.\n"+
        "Peligros que permanecen especializados: ver specialized_detector_only en semantic_taxonomy_v1.yaml.\n"+
        "Métricas: precision, recall, mAP50, mAP50-95; no mezclar con mIoU semántico.\n",encoding="utf-8")
    return {"semantic":str(ctx.dataset),"hazards":str(hazards),"images_copied":0}
