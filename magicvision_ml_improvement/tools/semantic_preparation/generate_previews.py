"""Local comparison gallery; RGB visualizations never serve as training targets."""
import html
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .common import load_rgb, load_mask, read_json, write_json, now
from .import_cvat_annotations import preferred


def colorize(arr, classes):
    rgb=np.full((*arr.shape,3),35,dtype=np.uint8)
    for cid,c in classes.items():
        rgb[arr==cid]=c["color"]
    return Image.fromarray(rgb)


def previews(ctx, limit=None):
    rows=ctx.pilot()
    priorities={"ramp":8,"stairs":6,"door":3,"glass_door":3,"obstacle":2,"person":1,"car":1}
    rows.sort(key=lambda r:(-sum(priorities.get(c,0) for c in r["classes"]),r["id"]))
    if limit is not None:rows=rows[:limit]
    dest=ctx.dataset/"previews"
    dest.mkdir(parents=True,exist_ok=True)
    records=[]
    for row in rows:
        meta,_=preferred(ctx,row)
        if not meta:continue
        image=load_rgb(row["image"])
        proposal,_=preferred(ctx,row,reviewed=False)
        arr=load_mask((proposal or meta)["mask"],ctx.classes,image.size)
        colored=colorize(arr,ctx.classes)
        overlay=Image.blend(image,colored,.45)
        panels=[("A Original",image),("B Propuesta sin aprobar",colored),("D Overlay",overlay)]
        corrected=ctx.dataset/"annotations/reviewed"/(row["sha256"]+".json")
        if corrected.exists():
            review=read_json(corrected)
            target=load_mask(review["mask"],ctx.classes,image.size)
            panels.insert(2,("C Correccion: "+review["state"],colorize(target,ctx.classes)))
            difference=np.zeros((*arr.shape,3),dtype=np.uint8)
            difference[arr!=target]=[255,0,180]
            panels.append(("E Diferencias (no precision)",Image.fromarray(difference)))
        else:
            blank=Image.new("RGB",image.size,(235,235,235))
            panels.insert(2,("C Sin revision humana",blank))
        sheet=Image.new("RGB",(360*len(panels),330),"white")
        draw=ImageDraw.Draw(sheet)
        for i,(title,panel) in enumerate(panels):
            panel=ImageOps.contain(panel,(352,260))
            sheet.paste(panel,(360*i+4,32))
            draw.text((360*i+6,8),title,fill="black")
        draw.text((5,300),row["id"][:100]+" | "+row["split"]+" | "+meta["state"],fill="black")
        name=row["sha256"]+".jpg"
        sheet.save(dest/name,quality=85)
        records.append({"id":row["id"],"file":name,"split":row["split"],"state":meta["state"],"classes":row["classes"]})
    cards="\n".join(f'<article data-split="{r["split"]}"><h3>{html.escape(r["id"])}</h3><p>{r["split"]} · {r["state"]} · {html.escape(", ".join(r["classes"]))}</p><a href="{r["file"]}"><img loading="lazy" src="{r["file"]}" alt="Comparacion de mascaras para {html.escape(r["id"])}"></a></article>' for r in records)
    legend=" ".join(f'<span style="border-left:16px solid rgb{tuple(c["color"])};padding-left:5px">{c["id"]}: {c["name"]}</span>' for c in ctx.classes.values())
    page='''<!doctype html><html lang="es"><meta charset="utf-8"><title>MagicVision: revisión semántica</title>
<style>body{font:16px system-ui;background:#f4f5f7;color:#18212d;margin:24px}article{background:white;padding:16px;margin:18px 0}img{max-width:100%;height:auto}header{position:sticky;top:0;background:#f4f5f7;padding:12px}span{display:inline-block;margin:8px}</style>
<header><h1>MagicVision: propuestas para revisión</h1><p>Las propuestas no son ground truth. Gris oscuro: ignore 255. Sin métricas de precisión.</p><label>Split <select id="split"><option value="all">Todos</option><option>train</option><option>val</option><option>test</option></select></label></header>'''+legend+cards+'''<script>document.getElementById('split').addEventListener('change',e=>document.querySelectorAll('article').forEach(a=>a.hidden=e.target.value!=='all'&&a.dataset.split!==e.target.value))</script></html>'''
    (dest/"index.html").write_text(page,encoding="utf-8")
    (ctx.reports/"preview_gallery.md").write_text("# Galería de propuestas\n\n"+f"{len(records)} comparaciones. [Abrir galería](../../datasets/magicvision_semantic_v1/previews/index.html).\n\n"+
        "No existen correcciones humanas salvo que se importen con su procedencia. Colores de visualización distintos de los IDs de entrenamiento.\n",encoding="utf-8")
    # A compact contact sheet makes quick visual inspection possible.
    mosaic=Image.new("RGB",(1200,250*((min(len(records),24)+2)//3)),"white") if records else None
    if mosaic:
        by_id={r["id"]:r for r in rows}
        for i,r in enumerate(records[:24]):
            row=by_id[r["id"]]
            original=load_rgb(row["image"])
            meta,_=preferred(ctx,row)
            mask=load_mask(meta["mask"],ctx.classes,original.size)
            overlay=Image.blend(original,colorize(mask,ctx.classes),.45)
            left,top=(i%3)*400,(i//3)*250
            for j,panel in enumerate((original,overlay)):
                tile=ImageOps.contain(panel,(194,208))
                mosaic.paste(tile,(left+3+j*200,top+25))
            draw=ImageDraw.Draw(mosaic)
            draw.text((left+4,top+3),r["id"][:47],fill="black")
            draw.text((left+4,top+232),r["split"]+" | propuesta sin revisar",fill="black")
        mosaic.save(dest/"mosaic.jpg",quality=90)
    write_json(dest/"gallery.json",{"created_at":now(),"records":records})
    return {"comparisons":len(records),"gallery":str(dest/"index.html")}
