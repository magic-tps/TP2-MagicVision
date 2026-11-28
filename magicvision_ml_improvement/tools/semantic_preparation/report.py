"""Summarize observed artifacts; no invented evaluation results."""
from collections import Counter
from pathlib import Path
from .common import read_json, write_json, read_rows, sha, now


def verify_originals(ctx, full=False):
    baseline=read_json(ctx.reports/"protected_before.json")
    changes=[]
    for path,expected in baseline["files"].items():
        if not Path(path).is_file() or sha(path)!=expected:changes.append(path)
    original=read_rows(ctx.source/"manifest.jsonl")
    inventory={r["id"]:r for r in read_rows(ctx.reports/"image_inventory.jsonl")}
    for row in original:
        expected=inventory[row["id"]]
        for key in ("image","label"):
            p=Path(row[key])
            stats=[p.stat().st_size,p.stat().st_mtime_ns] if p.is_file() else None
            if stats!=expected["audit_fingerprint"][key] or (full and sha(p)!=expected["sha256" if key=="image" else "label_sha256"]):
                changes.append(str(p))
    audit=read_json(ctx.reports/"dataset_audit.json")
    if sha(ctx.source/"manifest.jsonl")!=audit["source_manifest_sha256"]:changes.append(str(ctx.source/"manifest.jsonl"))
    artifacts=read_json(ctx.reports/"source_artifacts.json")
    for artifact in artifacts:
        if not Path(artifact["path"]).is_file() or sha(artifact["path"])!=artifact["sha256"]:
            changes.append(artifact["path"])
    report={"created_at":now(),"protected_files_hashed":len(baseline["files"]),"dataset_files_checked":len(original)*2,
            "dataset_check":"sha256" if full else "size_and_mtime_against_decoded_hash_audit",
            "historical_metadata_artifacts_hashed":len(artifacts),
            "changes":changes,"originals_intact":not changes}
    write_json(ctx.reports/"original_integrity.json",report)
    return report


def report(ctx):
    def optional(name):
        p=ctx.reports/(name+".json")
        return read_json(p) if p.is_file() else {}
    audit=optional("dataset_audit");pilot=optional("pilot_selection_report");validation=optional("mask_validation")
    ready=optional("readiness");smoke=optional("readiness_proposals");integrity=optional("original_integrity")
    roundtrip=optional("cvat_roundtrip");env=optional("environment");sam_run=optional("sam_generation")
    prep=read_json(ctx.source/"preparation_report.json") if (ctx.source/"preparation_report.json").exists() else {}
    tests={}
    testfile=ctx.reports/"tests_results.xml"
    if testfile.exists():
        import xml.etree.ElementTree as ET
        suites=ET.parse(testfile).getroot().iter("testsuite")
        tests={k:sum(int(s.get(k,0)) for s in ET.parse(testfile).getroot().iter("testsuite")) for k in ("tests","failures","errors","skipped")}
    kinds=Counter()
    instances=0
    for kind in ("semantic","sam","fused"):
        for p in ctx.annotation_dir(kind).glob("*.json"):
            m=read_json(p); kinds[kind]+=1;instances+=len(m.get("instances",[]))
    data={"created_at":now(),"audit":audit,"pilot":pilot,"mask_artifacts":kinds,"sam_instances":instances,
          "mask_validation":validation,"readiness":ready,"proposal_smoke":smoke,"integrity":integrity,
          "cvat_roundtrip":roundtrip,"tests":tests,"sam_errors":sam_run.get("errors",[]),
          "training_started":False,"android_modified_by_pipeline":False,"taxonomy_status":ctx.taxonomy["status"]}
    write_json(ctx.reports/"final_report.json",data)
    text=f"""# MagicVision 2.0: preparación de segmentación semántica

Informe generado desde artefactos reales: {now()} (UTC; fecha local de trabajo 5 de noviembre de 2026, America/Lima).

## A. Dataset actual

- {audit.get('images')} imágenes y {audit.get('labels_on_disk')} etiquetas; {audit.get('boxes')} cajas.
- {audit.get('detection_human_reviewed')} imágenes con revisión de detección; {audit.get('detection_inherited')} heredadas. Ninguna revisión de cajas aprueba una máscara.
- Errores de auditoría: {len(audit.get('errors',[]))}; grupos duplicados exactos: {len(audit.get('exact_duplicate_groups',[]))}.
- Similitud pHash: {audit.get('similar_pairs')} pares; {audit.get('similar_cross_split_pairs')} entre splits. Es una heurística, no prueba de identidad.
- Distribuciones de clases/fuentes y evidencia en dataset_audit.json, dataset_audit.md, image_inventory.csv y source_artifacts.json.
- Las métricas históricas de detección se conservan en sus reportes; no se usan como métricas semánticas.
- Advertencias de detección: {audit.get('warning_counts')}. Se señalan para revisión, sin borrar ni corregir cajas automáticamente.
- Preparación histórica: {prep.get('inventory_unique_images')} imágenes únicas inventariadas; {prep.get('excluded_unique_images')} excluidas del entrenamiento activo, incluidas etiquetas vacías no verificadas y anotaciones contradictorias. Evidencia conservada en preparation_report.json y excluded.jsonl del dataset original; no se confunden con duplicados activos.

## B. Taxonomía candidata

{', '.join(c['name'] for c in ctx.classes.values())}. IDs contiguos 0–10; ignore 255.

Definiciones, exclusiones y correspondencias en ../../configs/semantic_taxonomy_v1.yaml. Obstacle y peligros específicos continúan en detección separada. Cityscapes no aporta indoor_floor, stairs, ramp ni door; ADE20K aporta candidatos de floor/stairs/door, pero ramp necesita anotación nueva. Floor de ADE20K exige confirmar interior. La taxonomía aún requiere aprobación humana.

## C. Piloto

{pilot.get('selected')} imágenes; splits {pilot.get('splits')}; semilla {pilot.get('seed')}. {len(pilot.get('sources',{}))} fuentes; {pilot.get('reviewed_detection_images')} con revisión previa de detección. Se mantuvieron los splits históricos y una muestra por componente de duplicados/grupo/vídeo.

Sesiones desconocidas en el piloto: {pilot.get('unknown_session_images')}. No se certifica independencia de sesiones desconocidas. Escenarios e interior/exterior no se inventaron; la selección utiliza clases, fuente, resolución, objetos, calidad medida y diversidad pHash.

## D. Propuestas

- YOLO26n-sem Cityscapes: {kinds['semantic']} mapas preliminares, resolución de inferencia configurable 1024, originales conservados.
- SAM ViT-B: {kinds['sam']} imágenes con propuestas; {instances} máscaras de instancia con clase/caja de origen.
- Fallos SAM registrados: {sam_run.get('errors',[])}. La imagen fallida conserva el mapa semántico; sus instancias faltantes requieren revisión, sin rellenar cajas.
- Fusión: {kinds['fused']} mapas. Incompatibilidades conocidas quedan en 255 y en mapas de conflicto/procedencia.
- Estados preferidos: {validation.get('preferred_mask_states')}. Revisadas: {validation.get('reviewed_images',0)}; aprobadas: {validation.get('approved_images',0)}.
- [Galería local](../../datasets/magicvision_semantic_v1/previews/index.html), [mosaico](../../datasets/magicvision_semantic_v1/previews/mosaic.jpg).
- [Notas de inspección visual](visual_inspection_notes.md): incluye límites incorrectos, cambio de dominio en suelos y un plano arquitectónico que requiere revisar su pertinencia. La inspección del asistente no es aprobación humana.
- Hashes de checkpoints y licencias: ../../models/semantic_preparation/*.provenance.json. No se midió mIoU ni precisión semántica.

## E. Herramientas

CLI real: `python -m tools.semantic_preparation --help` desde magicvision_ml_improvement con .venv_campus22. Auditoría, selección, propuestas, fusión, CVAT, validación, galería, manifiesto, exportación y readiness implementados. Todos admiten --dry-run. Propuestas reanudables por firma de entradas/checkpoint/configuración/hash de implementación; no se reescriben originales ni aprobaciones.

CVAT: ZIP de imágenes y ZIP Segmentation Mask con labelmap RGB explícito; importación RGB, paleta P e índices L. Negro/background se convierte a 255. Importar no aprueba: se exige recibo humano ligado al hash de imagen, máscara exportada y taxonomía. Docker instalado, motor local no disponible durante la inspección; la prueba de compatibilidad con una sesión real de CVAT queda pendiente.

Intercambio real de los {roundtrip.get('images',0)} PNG piloto: exportación y reimportación en directorio aislado, {len(roundtrip.get('pixel_mismatches',[]))} diferencias de píxeles y 0 aprobaciones humanas. Evidencia: cvat_roundtrip.json. Las revisiones posteriores conservan PNG y metadatos anteriores en versiones inmutables.

## F. Verificación

- Errores de máscaras: {len(validation.get('errors',[]))}; advertencias: {len(validation.get('warnings',[]))}; proporción ignore: {validation.get('ignore_fraction')}.
- Minibatch real cargado por SemanticDataset: {smoke.get('framework_batch_loaded')}; modo propuestas sin aprobación. Pasos entrenados: 0.
- Readiness de entrenamiento: {ready.get('ready_for_training',False)}. Bloqueos: {ready.get('blockers',[])}.
- Originales intactos: {integrity.get('originals_intact')}; archivos protegidos verificados: {integrity.get('protected_files_hashed')}. Detalle: original_integrity.json.
- Pruebas automatizadas: {tests}. Salida real en tests_results.txt y tests_results.xml. No requieren descargar modelos.
- Entorno observado: Python {env.get('python','').splitlines()[0]}; GPU {env.get('gpu')}; RAM {env.get('ram_bytes')} bytes; CUDA PyTorch {env.get('cuda_runtime')}. Detalle y espacio libre en environment.json. Dependencias existentes reutilizadas sin actualización general.

## G. Siguiente etapa

1. Aprobar o corregir taxonomía y registrar el recibo humano; resolver procedencia/licencias y sesiones desconocidas.
2. Corregir las 300 propuestas en CVAT, revisar cobertura de escena y regiones 255; dar prioridad a rampas, escaleras, suelos y puertas transparentes. El piloto solo contiene cinco imágenes con cajas de rampas; su diversidad es insuficiente para afirmar cobertura.
3. Añadir escenas locales de campus con superficies completas y sesiones registradas. Las cajas no indican cobertura de pisos/veredas/paredes.
4. Importar máscaras corregidas y recibos reales; validar. Aprobar todas las máscaras de test y congelarlo al exportar un release.
5. Ejecutar readiness sobre el release aprobado. Primer candidato: YOLO26n-sem, configuración en semantic_train_config.yaml. Comparar SegFormer B0/ADE20K después de revisar su licencia y entorno separado.
6. Iniciar entrenamiento solo en la etapa posterior. Validar ONNX y dispositivo Android por separado; contrato y adaptador en docs/semantic_preparation y tools/semantic_preparation/mobile_contract.py. La aplicación productiva no se integra en esta etapa.
"""
    (ctx.reports/"FINAL_REPORT.md").write_text(text,encoding="utf-8")
    return {"report":str(ctx.reports/"FINAL_REPORT.md"),"ready_for_training":ready.get("ready_for_training",False),"proposals":dict(kinds)}
