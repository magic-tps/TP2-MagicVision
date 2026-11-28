"""Loopback-only live review panel, automatic fusion sweep and native CVAT editing."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import secrets
import sqlite3
import sys
import threading
import time

WORKSPACE=Path(__file__).resolve().parents[3]
sys.path.append(str(WORKSPACE/".venv_cvat_tools/Lib/site-packages"))

import numpy as np
from PIL import Image,ImageDraw
from flask import Flask,Response,jsonify,request,send_file
from cvat_sdk import make_client,models
from cvat_sdk.masks import decode_mask,encode_mask
from cvat_sdk.core.proxies.annotations import AnnotationUpdateAction

from tools.semantic_preparation.full_dataset import FullContext
from tools.semantic_preparation.common import read_json,write_json,sha,digest,now,load_rgb,save_mask
from tools.semantic_preparation.automatic_revision import inspect_and_correct,POLICY,IMPLEMENTATION_SHA256
from tools.cvat_review.review_receipts import (geometry_fingerprint,persist_frame_review,metadata_path,
    invalidate_frame_review)

PROJECT=WORKSPACE/"magicvision_ml_improvement"


class Store:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.executescript('''PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS results(sha TEXT PRIMARY KEY,data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS holds(sha TEXT PRIMARY KEY,reason TEXT,created TEXT);
CREATE TABLE IF NOT EXISTS reviews(sha TEXT,mode TEXT,mask_hash TEXT,reviewer TEXT,created TEXT,PRIMARY KEY(sha,mode));
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,at TEXT,sha TEXT,actor TEXT,message TEXT);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);''')
    def connect(self):
        db=sqlite3.connect(self.path,timeout=20)
        db.execute('PRAGMA synchronous=NORMAL')
        return db
    def progress(self,**fields):
        with self.connect() as db:
            row=db.execute("SELECT value FROM settings WHERE key='progress'").fetchone()
            data=json.loads(row[0]) if row else {}
            data.update(fields,updated_at=now())
            db.execute("INSERT OR REPLACE INTO settings VALUES('progress',?)",(json.dumps(data),))
        return data
    def state(self):
        validator=getattr(self,'before_state',None)
        if validator:validator()
        with self.connect() as db:
            row=db.execute("SELECT value FROM settings WHERE key='progress'").fetchone()
            data=json.loads(row[0]) if row else {"state":"idle","processed":0}
            data['protected_images']=db.execute('SELECT count(*) FROM holds').fetchone()[0]
            data['reviewed_modes']=db.execute('SELECT count(*) FROM reviews').fetchone()[0]
            data['user_reviewed_images']=db.execute('SELECT count(*) FROM (SELECT sha FROM reviews GROUP BY sha HAVING count(*)=2)').fetchone()[0]
        return data
    def put(self,stem,data):
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO results VALUES(?,?)',(stem,json.dumps(data)))
    def get(self,stem):
        with self.connect() as db:
            row=db.execute('SELECT data FROM results WHERE sha=?',(stem,)).fetchone()
        return json.loads(row[0]) if row else None
    def held(self,stem):
        with self.connect() as db:return db.execute('SELECT 1 FROM holds WHERE sha=?',(stem,)).fetchone() is not None
    def invalidate_review(self,stem,kind,fingerprint):
        with self.connect() as db:
            db.execute('DELETE FROM reviews WHERE sha=? AND mode=? AND mask_hash<>?',(stem,kind,fingerprint))
    def hold(self,stem,reason):
        with self.connect() as db:db.execute('INSERT OR REPLACE INTO holds VALUES(?,?,?)',(stem,reason,now()))
    def event(self,stem,message,actor='automatic'):
        with self.connect() as db:db.execute('INSERT INTO events(at,sha,actor,message) VALUES(?,?,?,?)',(now(),stem,actor,message))
    def events(self,after=0):
        with self.connect() as db:
            rows=db.execute('SELECT id,at,sha,actor,message FROM events WHERE id>? ORDER BY id DESC LIMIT 30',(after,)).fetchall()
        return [dict(zip(('id','at','sha','actor','message'),r)) for r in reversed(rows)]


def shape_bitmap(shape,width,height):
    kind=shape.type.value if hasattr(shape.type,'value') else str(shape.type)
    rotation=float(getattr(shape,'rotation',0) or 0)%360
    if kind=='mask':
        if rotation:raise ValueError('Native RLE masks cannot have a rotation')
        return decode_mask(shape.points,image_width=width,image_height=height)
    image=Image.new('L',(width,height))
    points=list(shape.points)
    draw=ImageDraw.Draw(image)
    if not all(math.isfinite(p) for p in points):raise ValueError('Non-finite native coordinates')
    if kind=='polygon':
        if rotation or len(points)<6 or len(points)%2:raise ValueError('Unsupported native polygon geometry')
        draw.polygon(list(zip(points[::2],points[1::2])),fill=1)
    elif kind=='rectangle':
        if len(points)!=4:raise ValueError('Invalid rectangle coordinates')
        if rotation:
            x1,y1,x2,y2=points
            cx,cy=(x1+x2)/2,(y1+y2)/2
            angle=math.radians(rotation)
            corners=[(cx+(x-cx)*math.cos(angle)-(y-cy)*math.sin(angle),cy+(x-cx)*math.sin(angle)+(y-cy)*math.cos(angle))
                for x,y in ((x1,y1),(x2,y1),(x2,y2),(x1,y2))]
            draw.polygon(corners,fill=1)
        else:draw.rectangle(points,fill=1)
    else:raise ValueError('Unsupported shape type in frame: '+kind)
    return np.asarray(image)==1


def shape_fingerprint(shapes):
    return geometry_fingerprint(shapes)


class Bridge:
    def __init__(self,ctx,store):
        self.ctx,self.store=ctx,store
        credentials=read_json(WORKSPACE/'91_herramientas/cvat_config/admin_credentials.local.json')
        self.client=make_client(credentials['url'],credentials=(credentials['username'],credentials['password']))
        self.api_lock=threading.RLock()
        self.locks={}
        self.locations={}
        self.cache={}
        self.labels={}
        self.last_hash={}
        reports=ctx.reports/'cvat_review'
        self.task_records={}
        for path in (reports/'tasks').glob('*.json'):
            record=read_json(path)
            if record.get('state')!='ready':continue
            tid=record['task_id']
            self.task_records[tid]=record
            self.locks[tid]=threading.RLock()
            for frame in read_json(reports/'frames'/f'{tid}.json'):
                job=next(j for j in record['jobs'] if j['start_frame']<=frame['frame']<=j['stop_frame'])
                self.locations.setdefault(frame['sha256'],{})[record['kind']]={**frame,'task_id':tid,'url':job['url']+f"?frame={frame['frame']}"}
        if len(self.locations)!=24226 or any(len(x)!=2 for x in self.locations.values()):
            raise ValueError('All 24,226 images must be loaded in both CVAT projects')
        self.class_legends={}
        for kind in ('semantic','instances'):
            tid=next(iter(self.locations.values()))[kind]['task_id']
            labels=self.client.tasks.retrieve(tid).get_labels()
            self.labels[tid]=labels
            self.class_legends[kind]=[{'name':label.name,'color':list(bytes.fromhex(label.color.lstrip('#')))} for label in labels]
    def cookies(self):
        return {name:self.client.api_client.cookies[name].value for name in ('sessionid','csrftoken')}
    def task_data(self,tid,fresh=False):
        with self.api_lock:
            cached=self.cache.get(tid)
            if not fresh and cached and time.monotonic()-cached[0]<2:return cached[1:]
            task=self.client.tasks.retrieve(tid)
            anns=task.get_annotations()
            if tid not in self.labels:self.labels[tid]=task.get_labels()
            self.cache[tid]=(time.monotonic(),task,anns,self.labels[tid])
            return task,anns,self.labels[tid]
    def current(self,row,kind='semantic',fresh=False):
        location=self.locations[row['sha256']][kind]
        with self.locks[location['task_id']]:
            task,anns,labels=self.task_data(location['task_id'],fresh)
            shapes=[s for s in anns.shapes if s.frame==location['frame']]
            if getattr(anns,'tracks',[]):
                self.invalidate_confirmation(row,kind,shapes,'unsupported_native_tracks')
                raise ValueError('Convierte las pistas de CVAT a máscaras de imagen antes de registrar una revisión.')
            self.invalidate_confirmation(row,kind,shapes)
        return location,shapes,labels
    def invalidate_confirmation(self,row,kind,shapes,fingerprint=None):
        stem=row['sha256']
        fingerprint=fingerprint or shape_fingerprint(shapes)
        if invalidate_frame_review(self.ctx,row,kind,fingerprint):
            with self.store.connect() as db:db.execute('DELETE FROM reviews WHERE sha=? AND mode=?',(stem,kind))
            self.store.event(stem,'La máscara cambió: requiere una nueva revisión ('+kind+').','editor')
        self.store.invalidate_review(stem,kind,fingerprint)
    def validate_recorded_reviews(self):
        """Refresh reviewed native frames before reporting them as current reviews."""
        with self.store.connect() as db:
            recorded=db.execute('SELECT sha,mode FROM reviews').fetchall()
        grouped={}
        for stem,kind in recorded:
            if stem not in self.rows_by_sha:continue
            location=self.locations[stem][kind]
            grouped.setdefault(location['task_id'],[]).append((self.rows_by_sha[stem],kind,location))
        for tid,entries in grouped.items():
            with self.locks[tid]:
                task,anns,labels=self.task_data(tid,True)
                for row,kind,location in entries:
                    self.invalidate_confirmation(row,kind,[s for s in anns.shapes if s.frame==location['frame']],
                        'unsupported_native_tracks' if getattr(anns,'tracks',[]) else None)
    def capture(self,row,kind,**kwargs):
        """Capture fresh shapes, commit evidence, then recheck concurrent changes."""
        location=self.locations[row['sha256']][kind]
        with self.locks[location['task_id']]:
            location,shapes,labels=self.current(row,kind,True)
            meta=persist_frame_review(self.ctx,row,kind,location,shapes,labels,rasterize=shape_bitmap,**kwargs)
            location,checked,labels=self.current(row,kind,True)
            if shape_fingerprint(checked)!=meta['geometry_fingerprint']:
                raise ValueError('La máscara cambió durante la captura. Actualiza y revisa de nuevo.')
            if sha(row['image'])!=row['sha256']:
                self.invalidate_confirmation(row,kind,checked)
                raise ValueError('La imagen original cambió durante la captura.')
            saved=read_json(metadata_path(self.ctx,row,kind))
            if not meta['pointer_preserved'] and (saved.get('state')!=meta['state'] or saved.get('geometry_fingerprint')!=meta['geometry_fingerprint']):
                raise ValueError('La confirmación cambió durante la captura. Revisa de nuevo.')
            with self.store.connect() as db:
                if meta['state'] in ('reviewed','approved'):
                    review=meta['review']
                    db.execute('INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?)',
                        (row['sha256'],kind,meta['geometry_fingerprint'],review['reviewer'],review['reviewed_at']))
                elif not meta['pointer_preserved']:
                    db.execute('DELETE FROM reviews WHERE sha=? AND mode=?',(row['sha256'],kind))
            return meta
    def semantic(self,row,shapes,labels):
        by_name={c['name']:i for i,c in self.ctx.classes.items()}
        mapping={label.id:by_name[label.name] for label in labels}
        result=np.full((row['height'],row['width']),255,dtype=np.uint8)
        for shape in sorted(shapes,key=lambda s:s.z_order):
            result[shape_bitmap(shape,row['width'],row['height'])]=mapping[shape.label_id]
        return result
    def protect(self,row):
        for location in self.locations[row['sha256']].values():
            with self.locks[location['task_id']]:self.store.hold(row['sha256'],'opened_for_manual_editing')
        self.store.event(row['sha256'],'Imagen protegida para editar.','editor')
    def apply(self,tid,rows,results):
        if not any(r.get('changed_pixels') and not self.store.held(row['sha256']) for row,r in zip(rows,results)):return 0
        plans=[]
        with self.locks[tid]:
            task,anns,labels=self.task_data(tid,True)
            class_ids={c['name']:i for i,c in self.ctx.classes.items()}
            label_for={class_ids[label.name]:label.id for label in labels}
            for row,result in zip(rows,results):
                stem=row['sha256']
                if not result.get('changed_pixels') or self.store.held(stem):continue
                frame=self.locations[stem]['semantic']['frame']
                old=[s for s in anns.shapes if s.frame==frame]
                live=self.semantic(row,old,labels)
                with Image.open(result['previous_mask']) as im:before=np.array(im)
                with Image.open(result['mask']) as im:after=np.array(im)
                if np.array_equal(live,after):
                    result['applied_to_cvat']=True
                    self.store.put(stem,result)
                    continue
                if not np.array_equal(live,before):
                    self.store.hold(stem,'CVAT_changes_detected')
                    self.store.event(stem,'Se conservaron cambios existentes del editor.','editor')
                    continue
                plans.append((row,result,frame,old,after))
            if not plans:return 0
            # Recheck frame data immediately before writing; only these frames are edited.
            task,latest,labels=self.task_data(tid,True)
            stable=[]
            for row,result,frame,old,after in plans:
                current=[s for s in latest.shapes if s.frame==frame]
                if digest([s.to_dict() for s in current])!=digest([s.to_dict() for s in old]):
                    self.store.hold(row['sha256'],'concurrent_editor_change')
                elif not self.store.held(row['sha256']):stable.append((row,result,frame,old,after))
            plans=stable
            if not plans:return 0
            backup={'created_at':now(),'task_id':tid,'frames':[{'sha':r['sha256'],'frame':f,'shapes':[s.to_dict() for s in old]} for r,res,f,old,a in plans]}
            destination=self.ctx.reports/'live_review/backups'/f'{tid}_{time.time_ns()}.json'
            write_json(destination,backup)
            ids=[s.id for r,res,f,old,a in plans for s in old]
            shapes=[models.LabeledShapeRequest(type='mask',frame=frame,label_id=label_for[int(cid)],points=encode_mask(after==cid),source='auto',occluded=False,z_order=0,attributes=[])
                for row,result,frame,old,after in plans for cid in np.unique(after) if cid!=255]
            with self.api_lock:
                if ids:task.remove_annotations(ids=ids)
                try:
                    task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes),action=AnnotationUpdateAction.CREATE)
                    checked=task.get_annotations()
                    for row,result,frame,old,after in plans:
                        live=self.semantic(row,[s for s in checked.shapes if s.frame==frame],labels)
                        if not np.array_equal(live,after):raise ValueError('CVAT revision pixel mismatch')
                except Exception:
                    affected={p[2] for p in plans}
                    current=[s.id for s in task.get_annotations().shapes if s.frame in affected]
                    if current:task.remove_annotations(ids=current)
                    keys=set(models.LabeledShapeRequest.openapi_types)-{'id'}
                    restore=[models.LabeledShapeRequest(**{k:v for k,v in s.to_dict().items() if k in keys}) for r,res,f,old,a in plans for s in old]
                    task.update_annotations(models.PatchedLabeledDataRequest(shapes=restore),action=AnnotationUpdateAction.CREATE)
                    raise
                self.cache.pop(tid,None)
            for row,result,frame,old,after in plans:
                result['applied_to_cvat']=True
                result['applied_at']=now()
                self.store.put(row['sha256'],result)
                self.store.event(row['sha256'],f"Corrección aplicada y verificada: {result['changed_pixels']:,} píxeles.")
        return len(plans)


class Sweep:
    def __init__(self,ctx,rows,store,bridge):
        self.ctx,self.rows,self.store,self.bridge=ctx,rows,store,bridge
        self.by_id={r['id']:r for r in rows}
        self.thread=None
        self.pause_event=threading.Event()
    def start(self):
        if self.thread and self.thread.is_alive():return
        self.pause_event.clear()
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()
    def pause(self):self.pause_event.set()
    def analyze(self,row):
        cached=self.store.get(row['sha256'])
        if cached and not cached.get('error') and not cached.get('protected') and cached.get('policy')==POLICY and cached.get('implementation_sha256')==IMPLEMENTATION_SHA256:return cached
        if self.store.held(row['sha256']):return {'id':row['id'],'policy':POLICY,'changed_pixels':0,'flags':[],'protected':True,'instances_checked':0}
        try:return inspect_and_correct(self.ctx,row)
        except Exception as exc:return {'id':row['id'],'policy':POLICY,'changed_pixels':0,'flags':['processing_error'],'error':str(exc),'instances_checked':0}
    def run(self):
        started=time.monotonic()
        counts={'total':len(self.rows),'processed':0,'modified':0,'alerts':0,'errors':0,'applied_to_cvat':0,'instances_checked':0,'state':'running','started_at':now()}
        self.store.progress(**counts)
        try:
            with ThreadPoolExecutor(max_workers=4) as executor:
                for batch in read_json(self.ctx.dataset/'manifests/batches.json'):
                    if self.pause_event.is_set():break
                    rows=[self.by_id[rid] for rid in batch['ids']]
                    results=[]
                    for row,result in zip(rows,executor.map(self.analyze,rows)):
                        self.store.put(row['sha256'],result)
                        results.append(result)
                        counts['processed']+=1
                        counts['modified']+=bool(result.get('changed_pixels'))
                        counts['alerts']+=bool(result.get('flags'))
                        counts['errors']+=bool(result.get('error'))
                        counts['instances_checked']+=result.get('instances_checked',0)
                        counts.update(current_sha=row['sha256'],current_id=row['id'],elapsed_seconds=round(time.monotonic()-started,1))
                        if counts['processed']%10==0:self.store.progress(**counts)
                    tid=self.bridge.locations[rows[0]['sha256']]['semantic']['task_id']
                    self.bridge.apply(tid,rows,results)
                    counts['applied_to_cvat']+=sum(bool(result.get('applied_to_cvat')) for result in results)
                    self.store.progress(**counts)
                    self.store.event(rows[-1]['sha256'],f"Lote comprobado: {batch['name']}; {counts['processed']:,}/{len(self.rows):,} imágenes.")
                    print(f"SWEEP {counts['processed']}/{len(self.rows)}; changed={counts['modified']}; applied={counts['applied_to_cvat']}; errors={counts['errors']}",flush=True)
            counts['state']='paused' if self.pause_event.is_set() else ('completed_with_errors' if counts['errors'] else 'completed')
        except Exception as exc:
            counts.update(state='failed',error=str(exc))
            self.store.event('',str(exc),'system')
            raise
        finally:
            counts['elapsed_seconds']=round(time.monotonic()-started,1)
            self.store.progress(**counts)
            write_json(self.ctx.reports/'live_review/AUTOMATIC_SWEEP.json',counts)


def create_app(ctx=None,autostart=True):
    ctx=ctx or FullContext(PROJECT/'configs/segmentation_full.yaml')
    rows=ctx.pilot()
    by_sha={r['sha256']:r for r in rows}
    store=Store(ctx.reports/'live_review/review.sqlite3')
    bridge=Bridge(ctx,store)
    bridge.rows_by_sha=by_sha
    store.before_state=bridge.validate_recorded_reviews
    sweep=Sweep(ctx,rows,store,bridge)
    with store.connect() as db:
        saved=db.execute("SELECT value FROM settings WHERE key='editor_token'").fetchone()
        token=json.loads(saved[0]) if saved else secrets.token_urlsafe(24)
        db.execute("INSERT OR REPLACE INTO settings VALUES('editor_token',?)",(json.dumps(token),))
    app=Flask(__name__)
    app.config['MAX_CONTENT_LENGTH']=1024*1024
    app.extensions.update(review_store=store,review_bridge=bridge,review_sweep=sweep)
    overrides_path=ctx.reports/'cvat_review/image_overrides.json'
    overrides=read_json(overrides_path) if overrides_path.exists() else {}
    ui=Path(__file__).with_name('live_review.html')
    quality_cache={'stamp':None,'items':{}}
    def quality_items():
        path=ctx.reports/'training_quality/review_index.json'
        stamp=path.stat().st_mtime_ns if path.exists() else None
        if stamp!=quality_cache['stamp']:
            quality_cache.update(stamp=stamp,items=read_json(path) if stamp else {})
        return quality_cache['items']

    @app.before_request
    def local_only():
        if request.host.split(':')[0] not in ('localhost','127.0.0.1'):return jsonify(error='Host no permitido'),403
        if request.method=='POST' and request.headers.get('X-Review-Token')!=token:return jsonify(error='Token de edición inválido'),403
        if request.method=='POST' and request.headers.get('Origin') and request.headers['Origin']!=request.host_url.rstrip('/'):
            return jsonify(error='Origen no permitido'),403
    @app.after_request
    def headers(response):
        response.headers['Cache-Control']='no-store'
        response.headers['X-Content-Type-Options']='nosniff'
        return response
    def row_for(stem):
        if stem not in by_sha:raise KeyError('Imagen desconocida')
        return by_sha[stem]
    @app.errorhandler(Exception)
    def error(exc):
        return jsonify(error=str(exc)),400
    @app.get('/')
    def index():
        config=json.dumps({'token':token,'initial':rows[0]['sha256'],'total':len(rows)},ensure_ascii=False).replace('<','\\u003c')
        response=Response(ui.read_text(encoding='utf-8').replace('__CONFIG__',config),mimetype='text/html')
        for name,value in bridge.cookies().items():response.set_cookie(name,value,httponly=name=='sessionid',samesite='Lax',path='/')
        return response
    @app.get('/api/state')
    def state():return jsonify(store.state())
    @app.get('/api/quality')
    def quality():
        path=ctx.reports/'training_quality/QUALITY_REPORT.json'
        return jsonify(available=path.exists(),report=read_json(path) if path.exists() else None)
    @app.get('/api/events')
    def events():
        after=int(request.args.get('after',0))
        def stream():
            nonlocal after
            while True:
                items=store.events(after)
                if items:after=items[-1]['id']
                yield 'data: '+json.dumps({'state':store.state(),'events':items},ensure_ascii=False)+'\n\n'
                time.sleep(2)
        return Response(stream(),mimetype='text/event-stream',headers={'X-Accel-Buffering':'no'})
    @app.get('/api/items')
    def items():
        query=request.args.get('q','').lower()
        split=request.args.get('split','')
        offset=max(0,int(request.args.get('offset',0)))
        selected=[r for r in rows if (not split or r['split']==split) and (not query or query in (r['id']+' '+','.join(r['classes'])).lower())]
        priorities=quality_items()
        status=request.args.get('status','all')
        if status=='alerts':selected=[r for r in selected if priorities.get(r['sha256'],{}).get('flags')]
        elif status=='modified':selected=[r for r in selected if priorities.get(r['sha256'],{}).get('modified')]
        elif status=='pending':selected=[r for r in selected if not priorities.get(r['sha256'],{}).get('approved')]
        elif status not in ('','all'):raise ValueError('Filtro de estado desconocido')
        if request.args.get('sort')=='priority':selected.sort(key=lambda r:(-priorities.get(r['sha256'],{}).get('priority',0),r['id']))
        return jsonify(total=len(selected),items=[{'sha':r['sha256'],'id':r['id'],'split':r['split'],'classes':r['classes'],
            'result':store.get(r['sha256']),'protected':store.held(r['sha256']),
            'quality_flags':priorities.get(r['sha256'],{}).get('flags',[])} for r in selected[offset:offset+30]])
    @app.get('/api/image/<stem>/info')
    def info(stem):
        row=row_for(stem)
        return jsonify(sha=stem,id=row['id'],split=row['split'],classes=row['classes'],width=row['width'],height=row['height'],
            locations=bridge.locations[stem],result=store.get(stem),protected=store.held(stem),classes_by_kind=bridge.class_legends,
            review_contract_version=2)
    @app.get('/api/image/<stem>/original')
    def original(stem):
        row=row_for(stem)
        return send_file(overrides.get(row['id'],{}).get('path',row['image']),max_age=0)
    @app.get('/api/image/<stem>/overlay')
    def overlay(stem):
        row=row_for(stem)
        kind=request.args.get('kind','semantic')
        if kind not in ('semantic','instances'):raise ValueError('Tipo de máscara desconocido')
        location,shapes,labels=bridge.current(row,kind)
        image=load_rgb(row['image'])
        pixels=np.array(image).copy()
        alpha=min(.85,max(.1,float(request.args.get('alpha','.5'))))
        colors={label.id:tuple(bytes.fromhex(label.color.lstrip('#'))) for label in labels}
        for shape in sorted(shapes,key=lambda s:s.z_order):
            region=shape_bitmap(shape,row['width'],row['height'])
            pixels[region]=(pixels[region]*(1-alpha)+np.array(colors[shape.label_id])*alpha).astype(np.uint8)
        stamp=shape_fingerprint(shapes)
        store.invalidate_review(stem,kind,stamp)
        key=(stem,kind)
        previous=bridge.last_hash.get(key)
        if previous and previous!=stamp and store.held(stem):store.event(stem,'Máscara actualizada en CVAT: '+('superficies' if kind=='semantic' else 'objetos'),'editor')
        bridge.last_hash[key]=stamp
        rendered=Image.fromarray(pixels)
        rendered.thumbnail((1200,900))
        output=io.BytesIO()
        rendered.save(output,format='JPEG',quality=91)
        output.seek(0)
        return send_file(output,mimetype='image/jpeg',max_age=0)
    @app.post('/api/image/<stem>/protect')
    def protect(stem):
        row=row_for(stem)
        bridge.protect(row)
        return jsonify(ok=True,locations=bridge.locations[stem])
    @app.post('/api/control/<action>')
    def control(action):
        if action=='start':sweep.start()
        elif action=='pause':sweep.pause()
        else:raise ValueError('Acción desconocida')
        return jsonify(ok=True,state=store.state())
    @app.post('/api/image/<stem>/snapshot')
    def snapshot(stem):
        row=row_for(stem)
        bridge.protect(row)
        version=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        dest=ctx.dataset/'annotations/editor_snapshots'/stem/version
        dest.mkdir(parents=True,exist_ok=True)
        record={'id':row['id'],'image_sha256':stem,'created_at':now(),'actor_type':'interactive_editor','human_approved':False,'state':'pending_review','artifacts':[]}
        for kind in ('semantic','instances'):
            meta=bridge.capture(row,kind,decision='pending_review')
            record['artifacts'].append({'kind':kind,'path':meta['version_metadata'],'sha256':sha(meta['version_metadata']),
                'pointer_preserved':meta['pointer_preserved']})
        write_json(dest/'snapshot.json',record)
        store.event(stem,'Copia local de las correcciones guardada.','editor')
        return jsonify(ok=True,path=str(dest.resolve()))
    @app.post('/api/image/<stem>/review')
    def review(stem):
        row=row_for(stem)
        payload=request.get_json()
        kind=payload.get('kind')
        if kind not in ('semantic','instances') or payload.get('confirmed') is not True:raise ValueError('Confirma que revisaste todas las clases del modo seleccionado')
        decision=payload.get('decision','reviewed')
        if decision not in ('reviewed','approved'):raise ValueError('Decisión de revisión inválida')
        bridge.protect(row)
        meta=bridge.capture(row,kind,decision=decision,confirmed=payload['confirmed'],
            reviewer=payload.get('reviewer') or 'Usuario local',
            approve_for_training=payload.get('approve_for_training') is True,
            confirmed_negative=payload.get('confirmed_negative') is True)
        store.event(stem,('Aprobación explícita' if decision=='approved' else 'Revisión')+' guardada por el usuario: '+kind,'editor')
        return jsonify(ok=True,state=meta['state'],version_metadata=meta['version_metadata'],review_contract_version=2)
    if autostart:sweep.start()
    return app


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8766)
    parser.add_argument('--no-autostart',action='store_true')
    args=parser.parse_args()
    app=create_app(autostart=not args.no_autostart)
    app.run(host='127.0.0.1',port=args.port,debug=False,use_reloader=False,threaded=True)
