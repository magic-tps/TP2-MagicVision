"""Download only explicitly selected official artifacts, using verified HTTPS."""
from pathlib import Path
import ssl
import urllib.request
from .common import sha, now, read_json, write_json

ASSETS={
    "semantic":{"file":"yolo26n-sem.pt","url":"https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-sem.pt",
                "license":"AGPL-3.0","license_file":"ultralytics_license.txt","license_url":"https://raw.githubusercontent.com/ultralytics/ultralytics/main/LICENSE"},
    "sam":{"file":"sam_b.pt","url":"https://github.com/ultralytics/assets/releases/download/v8.4.0/sam_b.pt",
           "license":"SAM Apache-2.0; Ultralytics adapter AGPL-3.0","license_file":"sam_license.txt","license_url":"https://raw.githubusercontent.com/facebookresearch/segment-anything/main/LICENSE"}}


def fetch(ctx, kind="all"):
    dest=ctx.root/"models/semantic_preparation"
    dest.mkdir(parents=True,exist_ok=True)
    results=[]
    tls=ssl.create_default_context()  # Windows certificate store; never disable certificate validation.
    for name,entry in ASSETS.items():
        if kind not in {"all",name}:continue
        path=dest/entry["file"]
        downloaded=not path.exists()
        registry=path.with_suffix(".provenance.json")
        for url,target in ((entry["license_url"],dest/entry["license_file"]),(entry["url"],path)):
            if target.exists():continue
            temporary=target.with_name(target.name+".part")
            request=urllib.request.Request(url,headers={"User-Agent":"MagicVision-semantic-preparation/1.0"})
            with urllib.request.urlopen(request,context=tls,timeout=120) as response, temporary.open("wb") as f:
                while block:=response.read(1024*1024):f.write(block)
            temporary.replace(target)
        if registry.exists() and read_json(registry)["checkpoint_sha256"]!=sha(path):
            raise ValueError("Registered checkpoint changed")
        # Existing unregistered files are hashed as locally present; their authenticity is not inferred from hash alone.
        evidence={"model":name,**entry,"checkpoint":str(path),"checkpoint_sha256":sha(path),
                  "bytes":path.stat().st_size,"license_sha256":sha(dest/entry["license_file"]),
                  "recorded_at":now(),"verified_https":downloaded,
                  "origin_evidence":"downloaded by this command" if downloaded else "existing local file; consult prior acquisition evidence",
                  "note":"SHA records local artifact identity; upstream does not publish a separate signed checksum here."}
        if not registry.exists():write_json(registry,evidence)
        results.append(read_json(registry))
    return results
