"""Prepare a complete review queue and links to the two CVAT mask workflows."""
import json
import zipfile
from pathlib import Path
from collections import Counter

from .full_dataset import FullContext
from .common import read_rows, read_json, write_rows, write_json, now


def area_disagreements(ctx, review):
    """Compare class-map coverage with instance proposals; this is triage only."""
    instance_areas={}
    for archive in (ctx.dataset/"cvat").glob("*_instances_coco.zip"):
        with zipfile.ZipFile(archive) as z:
            coco=json.loads(z.read("annotations/instances_default.json"))
        images={r["id"]:Path(r["file_name"]).stem for r in coco["images"]}
        categories={r["id"]:r["name"] for r in coco["categories"]}
        for stem in images.values():
            instance_areas.setdefault(stem,{})
        for a in coco["annotations"]:
            stem=images[a["image_id"]]
            name=categories[a["category_id"]]
            instance_areas[stem][name]=instance_areas[stem].get(name,0)+a["area"]
    semantic_areas={}
    from .common import sha
    for path in (review/"tasks").glob("*_semantic.json"):
        task=read_json(path)
        if task.get("state")!="ready":
            continue
        matches=[p for p in (review/"working_annotations").glob(task["batch"]+"_*semantic_coco.zip")
                 if sha(p)==task["annotation_file_sha256"]]
        if not matches:
            continue
        with zipfile.ZipFile(matches[0]) as z:
            coco=json.loads(z.read("annotations/instances_default.json"))
        images={r["id"]:Path(r["file_name"]).stem for r in coco["images"]}
        categories={r["id"]:r["name"] for r in coco["categories"]}
        for stem in images.values():
            semantic_areas[stem]={}
        for a in coco["annotations"]:
            semantic_areas[images[a["image_id"]]][categories[a["category_id"]]]=a["area"]
    from PIL import Image
    for path in (ctx.dataset/"annotations/reviewed").glob("*.json"):
        meta=read_json(path)
        with Image.open(meta["mask"]) as image:
            counts=image.histogram()
        semantic_areas[meta["image_sha256"]]={cls["name"]:counts[cid] for cid,cls in ctx.classes.items() if counts[cid]}
    return instance_areas,semantic_areas


def build_queue(ctx):
    rows=ctx.pilot()
    validated={r["id"]:r for r in read_rows(ctx.reports/"completion_image_inventory.jsonl")}
    findings={r["id"]:r for p in (ctx.dataset/"annotations/assistant_findings").glob("*.json") for r in [read_json(p)]}
    corrected={r["id"]:r for p in (ctx.dataset/"annotations/reviewed").glob("*.json")
               for r in [read_json(p)] if r.get("kind")=="assistant_visual_correction"}
    review=ctx.reports/"cvat_review"
    instance_areas,semantic_areas=area_disagreements(ctx,review)
    links={}
    for path in (review/"tasks").glob("*.json"):
        task=read_json(path)
        frame_path=review/"frames"/f"{task['task_id']}.json"
        if task.get("state")!="ready" or not frame_path.exists():
            continue
        for frame in read_json(frame_path):
            job=next(j for j in task["jobs"] if j["start_frame"]<=frame["frame"]<=j["stop_frame"])
            links.setdefault(frame["sha256"],{})[task["kind"]]=job["url"]+f"?frame={frame['frame']}"
    priorities={"ramp":35,"stairs":25,"glass_door":35,"door":15,"pothole":20,"curb_step":25,
                "construction_barrier":15,"person":5}
    queue=[]
    for row in rows:
        flags=[]
        priority={"test":100,"val":70,"train":20}[row["split"]]
        priority+=max((priorities.get(c,0) for c in row["classes"]),default=0)
        if row["id"] in findings:
            flags.append("Plano/dibujo: revisar exclusion")
            priority+=500
        if row["id"] in corrected:
            flags.append("Correccion parcial del asistente: validar")
            priority+=70
        if "tiny_boxes" in row["warnings"]:
            flags.append("Objetos muy pequenos")
            priority+=15
        if "exif_orientation_requires_coordinate_review" in row["warnings"]:
            flags.append("Comprobar orientacion")
            priority+=30
        ignored=validated.get(row["id"],{}).get("ignored_fraction",0)
        if ignored>.7:
            flags.append("Gran parte sin etiqueta")
            priority+=25
        sam=read_json(ctx.annotation_dir("sam")/(row["sha256"]+".json"))
        scores=[i["sam_quality_score"] for i in sam["instances"] if "sam_quality_score" in i]
        if scores and min(scores)<.5:
            flags.append("SAM propone calidad baja: inspeccionar")
            priority+=15
        if "ramp" in row["classes"] or "glass_door" in row["classes"]:
            flags.append("Revisar superficie y limites visibles")
        sem=semantic_areas.get(row["sha256"])
        inst=instance_areas.get(row["sha256"],{})
        if sem is not None:
            for label,parts,title in (("ramp",("ramp",),"Rampa"),("stairs",("stairs",),"Escalera"),
                                      ("door",("door","glass_door"),"Puerta")):
                expected=sum(inst.get(name,0) for name in parts)
                if expected and sem.get(label,0)<.1*expected:
                    flags.append(title+" casi ausente en la mascara semantica: comprobar fusion")
                    priority+=45
            if sem.get("vehicle",0)>.25*row["width"]*row["height"] and not set(row["classes"]).intersection({"car","bus","motorcycle","bicycle"}):
                flags.append("Vehiculo muy extendido sin caja de referencia: comprobar escena")
                priority+=35
        queue.append({"id":row["id"],"sha256":row["sha256"],"split":row["split"],"classes":row["classes"],
            "priority":priority,"flags":flags,"semantic_url":links.get(row["sha256"],{}).get("semantic"),
            "instance_url":links.get(row["sha256"],{}).get("instances"),"state":"pending_human_review",
            "assistant_partial_correction":row["id"] in corrected})
    queue.sort(key=lambda r:(-r["priority"],r["id"]))
    write_rows(review/"review_queue.jsonl",queue)
    write_rows(review/"review_queue.csv",queue)
    summary={"created_at":now(),"images":len(queue),"semantic_links":sum(bool(r["semantic_url"]) for r in queue),
        "instance_links":sum(bool(r["instance_url"]) for r in queue),"assistant_partially_corrected_images":len(corrected),
        "non_photo_candidates":len(findings),"human_approved_images":0,"pending_human_review":len(queue),
        "splits":dict(Counter(r["split"] for r in rows)),
        "flag_counts":dict(Counter(flag for r in queue for flag in r["flags"])),
        "semantic_coverage_compared":len(semantic_areas),"instance_coverage_compared":len(instance_areas),
        "note":"Priority and SAM quality are review heuristics, not evidence that a mask is correct or incorrect."}
    write_json(review/"REVIEW_STATUS.json",summary)
    payload=json.dumps(queue,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    page='''<!doctype html><html lang="es"><meta charset="utf-8"><title>Revisar y corregir máscaras</title>
<style>body{font:16px system-ui;background:#f5f7fa;color:#172538;margin:32px}header{position:sticky;top:0;background:#f5f7fa;padding:12px 0;border-bottom:1px solid #ddd}input,select,button{padding:9px;margin:4px}table{width:100%;border-collapse:collapse;background:white}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:left}td:first-child{max-width:440px;overflow-wrap:anywhere}a{color:#1252a5}.note{font-size:14px;color:#526072}</style>
<header><h1>Revisar y corregir toda la data</h1><p>24 226 imágenes. Los enlaces abren cada imagen en CVAT para corregir superficies y objetos.</p>
<p class="note">Las correcciones del asistente son borradores parciales. Cada imagen sigue pendiente de revisión humana. El orden prioriza el conjunto de prueba, peligros y casos con señales de posible error.</p>
<label>Buscar <input id="search" placeholder="Imagen, clase o problema"></label><label>Partición <select id="split"><option value="">Todas</option><option>test</option><option>val</option><option>train</option></select></label>
<button id="prev">Anterior</button><button id="next">Siguiente</button><span id="count"></span></header>
<table><thead><tr><th>Imagen</th><th>Clases</th><th>Qué revisar</th><th>Superficies</th><th>Objetos</th></tr></thead><tbody id="rows"></tbody></table>
<script>const data='''+payload+''';let page=0;const size=50;const q=document.getElementById('search'),split=document.getElementById('split'),body=document.getElementById('rows');
function render(){const s=q.value.trim().toLowerCase();const rows=data.filter(r=>(!split.value||r.split===split.value)&&(!s||(r.id+' '+r.classes.join(' ')+' '+r.flags.join(' ')).toLowerCase().includes(s)));page=Math.max(0,Math.min(page,Math.max(0,Math.ceil(rows.length/size)-1)));body.replaceChildren();for(const r of rows.slice(page*size,(page+1)*size)){let tr=document.createElement('tr');for(const v of [r.id+' ['+r.split+']',r.classes.join(', '),r.flags.join('; ')||'Comprobar todas las clases']){let td=document.createElement('td');td.textContent=v;tr.append(td);}for(const k of ['semantic_url','instance_url']){let td=document.createElement('td');if(r[k]){let a=document.createElement('a');a.href=r[k];a.textContent='Corregir imagen';a.target='_blank';a.rel='noopener';td.append(a);}else td.textContent='Lote cargándose';tr.append(td);}body.append(tr);}document.getElementById('count').textContent='Página '+(page+1)+' / '+Math.max(1,Math.ceil(rows.length/size))+' · '+rows.length+' imágenes';}
q.oninput=split.onchange=()=>{page=0;render()};document.getElementById('prev').onclick=()=>{page--;render()};document.getElementById('next').onclick=()=>{page++;render()};render();</script></html>'''
    (review/"CORREGIR_IMAGENES.html").write_text(page,encoding="utf-8")
    return summary


if __name__=="__main__":
    print(json.dumps(build_queue(FullContext(Path(__file__).resolve().parents[2]/"configs/segmentation_full.yaml")),indent=2,ensure_ascii=False))
