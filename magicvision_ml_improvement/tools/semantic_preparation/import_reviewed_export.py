"""Import a CVAT export, retaining pending status until actual human approval."""
from pathlib import Path
import argparse
import json

from .full_dataset import FullContext
from .import_cvat_annotations import import_cvat
from .import_instance_corrections import import_instances


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("semantic","instances"))
    parser.add_argument("archive",type=Path)
    parser.add_argument("--provenance",type=Path)
    args=parser.parse_args()
    ctx=FullContext(Path(__file__).resolve().parents[2]/"configs/segmentation_full.yaml")
    provenance=json.loads(args.provenance.read_text(encoding="utf-8")) if args.provenance else None
    result=import_cvat(ctx,args.archive) if args.kind=="semantic" else import_instances(ctx,args.archive,provenance=provenance)
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
