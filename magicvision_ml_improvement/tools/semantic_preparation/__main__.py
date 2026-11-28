import argparse
import json
import logging
from pathlib import Path
import sys

from .common import Context, now, sha


def parser():
    p=argparse.ArgumentParser(description="MagicVision: preparación semántica local, sin entrenamiento")
    sub=p.add_subparsers(dest="command",required=True)
    commands={"init":"Preparar contratos separados sin copiar imágenes", "audit":"Auditar originales sin escribir en ellos", "select":"Seleccionar piloto estratificado",
              "propose":"Generar propuestas semánticas", "sam":"Usar cajas como prompts SAM",
              "fuse":"Fusionar propuestas y registrar conflictos", "export-cvat":"Crear ZIPs CVAT locales",
              "import-cvat":"Importar correcciones con paleta explícita", "validate":"Validar estructura y procedencia",
              "previews":"Generar galería HTML y mosaico", "manifest":"Construir manifiesto y YAML",
              "export":"Construir release aprobado y congelar test", "readiness":"Cargar minibatch, sin entrenar",
              "environment":"Inspeccionar entorno", "fetch-models":"Descargar pesos oficiales y registrar licencias",
              "verify-originals":"Verificar originales contra hashes iniciales", "report":"Generar informe desde evidencia"}
    parsers={}
    for name,description in commands.items():
        s=sub.add_parser(name,help=description)
        s.add_argument("--config",type=Path,help="YAML; rutas relativas a su root")
        s.add_argument("--dry-run",action="store_true",help="Mostrar operación sin escribir/descargar/inferir")
        parsers[name]=s
    parsers["audit"].add_argument("--workers",type=int,default=8)
    parsers["audit"].add_argument("--resume",action="store_true")
    parsers["select"].add_argument("--count",type=int,default=300)
    for name in ("propose","sam","export-cvat"):
        parsers[name].add_argument("--split",choices=("train","val","test"))
    for name in ("propose","sam","previews"):
        parsers[name].add_argument("--limit",type=int)
    parsers["export-cvat"].add_argument("--output",type=Path)
    parsers["import-cvat"].add_argument("archive",type=Path)
    parsers["import-cvat"].add_argument("--reviews",type=Path)
    parsers["validate"].add_argument("--require-all",action="store_true")
    parsers["export"].add_argument("--output",type=Path)
    parsers["readiness"].add_argument("--allow-proposals",action="store_true",help="Solo smoke test técnico; nunca habilita entrenamiento")
    parsers["fetch-models"].add_argument("--kind",choices=("all","semantic","sam"),default="all")
    parsers["verify-originals"].add_argument("--full",action="store_true",help="Volver a calcular SHA256 de imágenes y etiquetas")
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    ctx=Context(args.config)
    if getattr(args,"count",1)<1 or getattr(args,"limit",1) is not None and getattr(args,"limit",1)<1:
        raise ValueError("Count/limit must be positive")
    if args.dry_run:
        print(json.dumps({"dry_run":True,"command":args.command,"source":str(ctx.source),"dataset":str(ctx.dataset),
                          "reports":str(ctx.reports),"options":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}},indent=2))
        return 0
    ctx.reports.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=ctx.reports/"pipeline.log",level=logging.INFO,encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.info("command=%s config_sha256=%s",args.command,sha(ctx.config_file))
    try:
        if args.command=="init":
            from .initialize_layout import initialize_layout
            result=initialize_layout(ctx)
        elif args.command=="audit":
            from .audit_dataset import audit
            result=audit(ctx,args.workers,args.resume)
        elif args.command=="select":
            from .select_pilot import select
            result=select(ctx,args.count)
        elif args.command in {"propose","sam"}:
            if args.command=="propose" and ctx.cfg["semantic"].get("backend")=="segformer":
                from .segformer_adapter import propose
                result=propose(ctx,args.split,args.limit)
            else:
                from .generate_pseudomasks import propose
                result=propose(ctx,"sam" if args.command=="sam" else "semantic",args.split,args.limit)
        elif args.command=="fuse":
            from .generate_pseudomasks import fuse
            result=fuse(ctx)
        elif args.command=="export-cvat":
            from .import_cvat_annotations import export_cvat
            result=export_cvat(ctx,args.output,args.split)
        elif args.command=="import-cvat":
            from .import_cvat_annotations import import_cvat
            result=import_cvat(ctx,args.archive,args.reviews)
        elif args.command=="validate":
            from .validate_masks import validate
            result=validate(ctx,not args.require_all)
        elif args.command=="previews":
            from .generate_previews import previews
            result=previews(ctx,args.limit)
        elif args.command=="manifest":
            from .export_dataset import build_manifest
            result=build_manifest(ctx)
        elif args.command=="export":
            from .export_dataset import export_dataset
            result=export_dataset(ctx,args.output)
        elif args.command=="readiness":
            from .readiness import readiness
            result=readiness(ctx,args.allow_proposals)
        elif args.command=="environment":
            from .readiness import environment
            result=environment(ctx)
        elif args.command=="fetch-models":
            from .fetch_models import fetch
            result=fetch(ctx,args.kind)
        elif args.command=="verify-originals":
            from .report import verify_originals
            result=verify_originals(ctx,args.full)
        else:
            from .report import report
            result=report(ctx)
        logging.info("completed=%s",args.command)
        print(json.dumps(result,indent=2,ensure_ascii=False,default=str))
        if isinstance(result,dict) and (result.get("errors") or result.get("changes")):
            return 2
        if args.command=="readiness" and not args.allow_proposals and not result["ready_for_training"]:
            return 3
        return 0
    except Exception as exc:
        logging.exception("failed=%s",args.command)
        print(json.dumps({"command":args.command,"error":str(exc)},ensure_ascii=False),file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
