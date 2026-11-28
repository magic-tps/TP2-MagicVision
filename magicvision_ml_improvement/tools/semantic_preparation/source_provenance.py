"""Resolve historical Windows pointers without editing the historical manifests."""
from collections import Counter,defaultdict
from pathlib import Path
from .common import read_rows,write_json,sha,now


def source_provenance(ctx):
    rows=read_rows(ctx.source/"manifest.jsonl")
    refs=defaultdict(Counter)
    fields=("input_image","input_label","source_25_label","source_25_manifest","inventory_origin_manifest",
            "source_mask","source_archive","source_annotation","source_image_path")
    for r in rows:
        for field in fields:
            value=r.get(field)
            if isinstance(value,str) and (":\\" in value or ":/" in value) and not value.startswith(("http:","https:")):
                refs[value][field]+=1
    pointers=[]
    for value,uses in refs.items():
        normalized=value.replace("/","\\")
        oldroot="D:\\Escritorio\\Tesis\\"
        if normalized.lower().startswith(oldroot.lower()):
            resolved=ctx.root.parent/normalized[len(oldroot):].replace("\\","/")
            policy="rebase_readonly_D_Escritorio_Tesis"
        else:resolved=Path(value);policy="as_recorded"
        item={"original":value,"resolved":str(resolved),"policy":policy,"exists":resolved.is_file(),"uses":dict(uses)}
        if resolved.is_file() and resolved.suffix.lower() in {".jsonl",".json",".yaml",".csv"}:
            item["sha256"]=sha(resolved)
        pointers.append(item)
    bysource={}
    for source in sorted({r["source"] for r in rows}):
        group=[r for r in rows if r["source"]==source]
        bysource[source]={"images":len(group),"splits":dict(Counter(r["split"] for r in group)),
                          "license_status":dict(Counter(str(r.get("license_status","unknown")) for r in group)),
                          "annotation_licenses":dict(Counter(str(r.get("annotation_license","unknown")) for r in group)),
                          "original_manifests":sorted({r[k] for r in group for k in ("inventory_origin_manifest","source_25_manifest") if isinstance(r.get(k),str)}),
                          "human_reviewed_detection":sum(r.get("annotation_usage")=="human_reviewed" for r in group),
                          "unknown_sessions":sum(not r.get("session_known") for r in group)}
    result={"created_at":now(),"source_manifest_sha256":sha(ctx.source/"manifest.jsonl"),"sources":bysource,
            "historical_pointer_count":len(pointers),"resolved_pointer_count":sum(p["exists"] for p in pointers),
            "unresolved_pointer_count":sum(not p["exists"] for p in pointers),
            "pointers":pointers,"note":"Missing legacy pointers do not imply missing active images; active files were decoded and hashed separately. Historical manifests were not rewritten."}
    write_json(ctx.reports/"source_provenance.json",result)
    return {k:result[k] for k in ("historical_pointer_count","resolved_pointer_count","unresolved_pointer_count")}
