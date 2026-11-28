"""Load the entire segmentation dataset into local CVAT, preserving review drafts.

Run with .venv_cvat_tools, which isolates the CVAT SDK from the training environment.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from html import escape
import io
import json
from pathlib import Path
import threading
import time
import zipfile

from PIL import Image
import numpy as np
from pycocotools import mask as coco_masks
from cvat_sdk import make_client, models
from cvat_sdk.core.proxies.tasks import ResourceType

WORKSPACE = Path(__file__).resolve().parents[3]
PROJECT = WORKSPACE / "magicvision_ml_improvement"
DATASET = PROJECT / "datasets/magicvision_segmentation_full_v1"
SOURCE = PROJECT / "datasets/campus22_full_existing_v1"
REPORTS = PROJECT / "reports/segmentation_full/cvat_review"
CREDENTIALS = WORKSPACE / "91_herramientas/cvat_config/admin_credentials.local.json"
LOCK = threading.RLock()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest_file(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.15)


def connect():
    credentials = read(CREDENTIALS)
    return make_client(credentials["url"], credentials=(credentials["username"], credentials["password"]))


def semantic_labels():
    return read(DATASET / "cvat/train_0001_labels.json")


def instance_labels():
    with zipfile.ZipFile(DATASET / "cvat/train_0001_instances_coco.zip") as z:
        coco = json.loads(z.read("annotations/instances_default.json"))
    return [{"name":c["name"], "type":"mask", "attributes":[]} for c in coco["categories"]]


def ensure_projects():
    result = {}
    with connect() as client:
        existing = {p.name:p for p in client.projects.list()}
        for kind, title, labels in (
            ("semantic", "MagicVision - Superficies (11 clases)", semantic_labels()),
            ("instances", "MagicVision - Objetos (22 clases)", instance_labels()),
        ):
            project = existing.get(title)
            if project is None:
                project = client.projects.create(models.ProjectWriteRequest(name=title, labels=labels))
            if {x.name for x in project.get_labels()} != {x["name"] for x in labels}:
                raise ValueError("Existing CVAT project has different classes")
            result[kind] = {"id":project.id,"name":title,"url":f"http://localhost:8080/projects/{project.id}"}
    write(REPORTS / "projects.json", result)
    return result


def prepare_semantic_annotations(batch, rows, overrides, frame_names):
    # COCO RLE stores only defined classes. Void (255) remains unannotated,
    # avoiding CVAT's Segmentation Mask importer treating black void as a label.
    masks = {}
    corrections = []
    for row in rows:
        path = DATASET / "annotations/reviewed" / (row["sha256"] + ".json")
        if path.exists():
            meta = read(path)
            if meta["image_sha256"] != row["sha256"]:
                raise ValueError("Corrected mask has a different source image")
            if digest_file(meta["mask"]) != meta["artifacts"][0]["sha256"]:
                raise ValueError("Corrected mask hash changed")
            corrections.append(row["sha256"])
        else:
            meta = read(DATASET / "annotations/auto/fused" / (row["sha256"] + ".json"))
        masks[row["sha256"]] = meta
    signature = sha256(json.dumps({"masks":{k:digest_file(v["mask"]) for k,v in masks.items()},
        "frame_names":frame_names},sort_keys=True).encode()).hexdigest()[:16]
    output = REPORTS / "working_annotations" / (batch["name"] + "_" + signature + "_semantic_coco.zip")
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        labels = semantic_labels()
        coco = {"info":{"description":"Semantic mask drafts; void 255 omitted"},"licenses":[],
            "images":[],"annotations":[],"categories":[{"id":i+1,"name":label["name"],"supercategory":"surface"} for i,label in enumerate(labels)]}
        for image_id,row in enumerate(rows,1):
            file_name = frame_names[row["sha256"]]
            coco["images"].append({"id":image_id,"file_name":file_name,"width":row["width"],"height":row["height"]})
            with Image.open(masks[row["sha256"]]["mask"]) as im:
                if im.mode != "L" or im.size != (row["width"],row["height"]):
                    raise ValueError("Semantic class map dimensions/mode differ")
                array = np.asarray(im)
            values = set(np.unique(array).tolist())
            if values - (set(range(len(labels)))|{255}):
                raise ValueError("Unknown semantic pixel ID")
            for cid in sorted(values-{255}):
                encoded = coco_masks.encode(np.asfortranarray(array==cid,dtype=np.uint8))
                area = int(coco_masks.area(encoded))
                bbox = coco_masks.toBbox(encoded).tolist()
                encoded["counts"] = encoded["counts"].decode("ascii")
                coco["annotations"].append({"id":len(coco["annotations"])+1,"image_id":image_id,
                    "category_id":cid+1,"segmentation":encoded,"area":area,"bbox":bbox,"iscrowd":0})
        temporary = output.with_suffix(".zip.tmp")
        with zipfile.ZipFile(temporary,"w",zipfile.ZIP_DEFLATED) as target:
            target.writestr("annotations/instances_default.json",json.dumps(coco,ensure_ascii=False))
            target.writestr("proposal_metadata.json",json.dumps({"human_reviewed":False,"void_id":255,
                "assistant_corrected_frames":corrections,"input_masks":{k:digest_file(v["mask"]) for k,v in masks.items()}}))
        temporary.replace(output)
    return output, corrections


def prepare_instance_annotations(batch, rows, overrides, frame_names):
    baseline = DATASET / "cvat" / (batch["name"] + "_instances_coco.zip")
    with zipfile.ZipFile(baseline) as source:
        original = json.loads(source.read("annotations/instances_default.json"))
    if all(image["file_name"] == frame_names[Path(image["file_name"]).stem] for image in original["images"]):
        return baseline
    signature = sha256(json.dumps(frame_names,sort_keys=True).encode()).hexdigest()[:16]
    output = REPORTS / "working_annotations" / (batch["name"] + "_" + signature + "_frame_names_instances.zip")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(baseline) as source, zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED) as target:
        for member in source.namelist():
            data = source.read(member)
            if member == "annotations/instances_default.json":
                coco = json.loads(data)
                for image in coco["images"]:
                    image["file_name"] = frame_names[Path(image["file_name"]).stem]
                data = json.dumps(coco,ensure_ascii=False).encode()
            target.writestr(member,data)
    return output


def publish_index():
    records = [read(p) for p in sorted((REPORTS / "tasks").glob("*.json"))]
    ready = [r for r in records if r.get("state") == "ready"]
    summary = {"total_tasks":196,"created_tasks":len(records),"ready_tasks":len(ready),
        "images_per_workflow":24226,"images_ready":sum(r["images"] for r in ready),
        "semantic_ready":sum(r["kind"]=="semantic" for r in ready),
        "instance_ready":sum(r["kind"]=="instances" for r in ready),
        "failures":[{"key":r["key"],"error":r["error"]} for r in records if r.get("error")],
        "human_reviewed_images":0,"all_data_loaded":len(ready)==196}
    write(REPORTS / "progress.json", summary)
    cards = []
    for r in records:
        cards.append(f'<tr><td>{escape(r["batch"])}</td><td>{"Superficies" if r["kind"]=="semantic" else "Objetos"}</td>'
            f'<td>{r["images"]}</td><td>{escape(r["state"])}</td><td><a href="http://localhost:8080/tasks/{r["task_id"]}">Abrir lote</a></td></tr>')
    page = '''<!doctype html><html lang="es"><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<title>Corrección de máscaras MagicVision</title><style>body{font:17px system-ui;margin:40px;background:#f6f7fa;color:#192638}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #d5dce6;text-align:left}a{color:#1352a4}</style>
<h1>Corrección de toda la data</h1><p>24 226 imágenes. Dos proyectos: superficies y objetos. Las máscaras importadas son propuestas pendientes de revisión.</p>'''
    page += f'<p><b>{len(ready)}/196 lotes cargados</b>. <a href="http://localhost:8080/projects">Abrir CVAT</a></p>'
    page += '<p>Corrige límites, etiquetas y objetos ausentes con pincel o polígonos. Conserva visibles solo los píxeles del objeto; las regiones desconocidas quedan sin etiqueta. Completa cada trabajo después de revisarlo.</p><table><tr><th>Lote</th><th>Tipo</th><th>Imágenes</th><th>Estado de carga</th><th>Editor</th></tr>' + ''.join(cards) + '</table></html>'
    path = REPORTS / "ABRIR_CORRECCION.html"
    temporary = path.with_suffix(".html.tmp")
    try:
        temporary.write_text(page,encoding="utf-8")
        temporary.replace(path)
    except PermissionError:
        pass
    return summary


def load_task(batch, kind, project, by_id, overrides):
    key = batch["name"] + "_" + kind
    state_path = REPORTS / "tasks" / (key + ".json")
    record = read(state_path) if state_path.exists() else None
    if record and record.get("state") == "ready":
        return record
    rows = [by_id[rid] for rid in batch["ids"]]
    title = batch["name"] + (" - Superficies" if kind == "semantic" else " - Objetos")
    with connect() as client:
        if record:
            task = client.tasks.retrieve(record["task_id"])
        else:
            matches = [t for t in client.tasks.list() if t.project_id == project["id"] and t.name == title]
            if len(matches) > 1:
                raise ValueError("Duplicate CVAT task names")
            task = matches[0] if matches else client.tasks.create(models.TaskWriteRequest(
                name=title,project_id=project["id"],subset=batch["split"],segment_size=50,overlap=0))
            record = {"key":key,"task_id":task.id,"batch":batch["name"],"kind":kind,"images":len(rows),
                "project_id":project["id"],"state":"created","human_reviewed":False}
        def save():
            with LOCK:
                record.pop("error",None)
                write(state_path,record)
                publish_index()
        try:
            save()
            task.fetch()
            if task.data is None:
                resources = [overrides[r["id"]]["server_file"] if r["id"] in overrides else
                    "campus22/" + Path(r["image"]).resolve().relative_to(SOURCE.resolve()).as_posix() for r in rows]
                record["state"] = "loading_images"
                save()
                task.upload_data(resources,resource_type=ResourceType.SHARE,
                    params={"image_quality":100,"copy_data":False,"use_cache":True,"chunk_size":25,"sorting_method":"lexicographical"},
                    status_check_period=2)
                task.fetch()
            frames = task.get_frames_info()
            if len(frames) != len(rows) or {Path(f.name).stem for f in frames} != {r["sha256"] for r in rows}:
                raise ValueError("CVAT frame identities differ from dataset manifest")
            dimensions = {r["sha256"]:(r["width"],r["height"]) for r in rows}
            if any((f.width,f.height) != dimensions[Path(f.name).stem] for f in frames):
                raise ValueError("CVAT frame dimensions differ; check orientation")
            frame_names = {Path(f.name).stem:f.name for f in frames}
            if kind == "semantic":
                annotations, corrected = prepare_semantic_annotations(batch,rows,overrides,frame_names)
                record["assistant_corrected_frames"] = corrected
                format_name = "COCO 1.0"
            else:
                annotations = prepare_instance_annotations(batch,rows,overrides,frame_names)
                format_name = "COCO 1.0"
            record["state"] = "importing_masks"
            save()
            task.import_annotations(format_name,annotations,conv_mask_to_poly=False,status_check_period=2)
            anns = task.get_annotations()
            if kind == "instances":
                expected = sum(r["objects"] for r in rows)
                if len(anns.shapes) != expected:
                    raise ValueError(f"Expected {expected} instance masks, imported {len(anns.shapes)}")
            if any(shape.type.value != "mask" for shape in anns.shapes):
                raise ValueError("Imported an unexpected shape type")
            jobs = task.get_jobs()
            write(REPORTS / "frames" / f"{task.id}.json",[
                {"frame":i,"sha256":Path(f.name).stem,"file_name":f.name,"width":f.width,"height":f.height}
                for i,f in enumerate(frames)])
            record.update(state="ready",annotation_file_sha256=digest_file(annotations),mask_shapes=len(anns.shapes),
                jobs=[{"id":j.id,"start_frame":j.start_frame,"stop_frame":j.stop_frame,
                    "url":f"http://localhost:8080/tasks/{task.id}/jobs/{j.id}"} for j in jobs])
            save()
            print(f"READY {key}: task {task.id}, {len(rows)} images, {len(anns.shapes)} masks",flush=True)
        except Exception as exc:
            record.update(state="failed",error=str(exc)[:800])
            with LOCK:
                write(state_path,record)
                publish_index()
            raise
    return record


def load_all(workers=2, limit=None):
    REPORTS.mkdir(parents=True,exist_ok=True)
    (REPORTS / "tasks").mkdir(exist_ok=True)
    rows = [json.loads(x) for x in (DATASET / "manifests/full_manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {r["id"]:r for r in rows}
    batches = read(DATASET / "manifests/batches.json")
    projects = ensure_projects()
    overrides_path = REPORTS / "image_overrides.json"
    overrides = read(overrides_path) if overrides_path.exists() else {}
    # Integration batch first, then test/validation, then the remaining training data.
    batches.sort(key=lambda b:(0 if b["name"]=="train_0001" else {"test":1,"val":2,"train":3}[b["split"]],b["name"]))
    queue = [(b,k) for b in batches for k in ("semantic","instances")]
    if limit:
        queue = queue[:limit]
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(load_task,b,k,projects[k],by_id,overrides):(b["name"],k) for b,k in queue}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                item = {"batch":futures[future],"error":str(exc)[:800]}
                failures.append(item)
                print("FAILED",json.dumps(item,ensure_ascii=False),flush=True)
    result = publish_index()
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if not failures else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("load","status"))
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    if args.command == "status":
        print(json.dumps(read(REPORTS / "progress.json"),indent=2,ensure_ascii=False))
        return 0
    return load_all(args.workers,args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
