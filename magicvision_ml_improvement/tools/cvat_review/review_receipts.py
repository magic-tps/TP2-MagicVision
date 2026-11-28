"""Bind explicit local editor decisions to immutable CVAT frame artifacts.

Capturing a draft never approves it. Approval requires a separate explicit flag.
Old files and decisions are retained; changed native geometry invalidates the
current pointer until the user reviews that frame again.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import uuid

import numpy as np
import yaml

from tools.semantic_preparation.common import digest,now,read_json,save_mask,sha,write_json,review_valid


DECISIONS={'pending_review','reviewed','approved'}


def geometry_fingerprint(shapes):
    return digest([{k:s.to_dict().get(k) for k in
        ('type','points','rotation','label_id','z_order','occluded','attributes')} for s in shapes])


def metadata_path(ctx,row,kind):
    if kind not in ('semantic','instances'):
        raise ValueError('Unknown mask kind')
    folder='reviewed' if kind=='semantic' else 'instance_corrections'
    return ctx.dataset/'annotations'/folder/(row['sha256']+'.json')


def detection_names(ctx):
    names=yaml.safe_load((ctx.source/'data.yaml').read_text(encoding='utf-8'))['names']
    return {int(i):name for i,name in (names.items() if isinstance(names,dict) else enumerate(names))}


def _archive_pointer(path):
    if path.exists():
        history=path.parent/'history'/(path.stem+'.'+sha(path)+'.json')
        history.parent.mkdir(parents=True,exist_ok=True)
        if not history.exists():shutil.copy2(path,history)


def instance_review_valid(meta,row,ctx):
    """Check evidence and every binary artifact; a boolean field is not evidence."""
    if meta.get('state') not in ('reviewed','approved'):
        return False
    receipt=meta.get('review') or {}
    names=detection_names(ctx)
    try:
        instances=meta['instances']
        if not instances and not (meta.get('negative_status')=='verified_negative' and receipt.get('confirmed_negative') is True):return False
        if any(x['detection_class_id'] not in names or names[x['detection_class_id']]!=x['detection_class'] or sha(x['mask'])!=x['mask_sha256'] for x in instances):return False
        maskset=digest([(x['detection_class_id'],x['mask_sha256']) for x in instances])
        return bool(receipt.get('reviewer') and receipt.get('reviewed_at')
            and receipt.get('coverage_complete') is True
            and receipt.get('decision')==meta['state']
            and receipt.get('image_sha256')==meta.get('image_sha256')==row['sha256']==sha(row['image'])
            and receipt.get('instance_set_sha256')==meta.get('instance_set_sha256')==maskset
            and receipt.get('taxonomy_sha256')==meta.get('taxonomy_sha256')==ctx.taxhash
            and receipt.get('detection_taxonomy_sha256')==digest(names)
            and receipt.get('geometry_fingerprint')==meta.get('geometry_fingerprint'))
    except (KeyError,OSError,TypeError,ValueError,AttributeError):
        return False


def _metadata_valid(meta,row,ctx,kind):
    if kind=='instances':return instance_review_valid(meta,row,ctx)
    try:return review_valid(meta,row,meta['mask'],ctx.taxhash)
    except (KeyError,OSError,TypeError,ValueError,AttributeError):return False


def invalidate_frame_review(ctx,row,kind,fingerprint):
    """Invalidate only native-editor pointers, retaining their immutable history."""
    path=metadata_path(ctx,row,kind)
    if not path.exists():return False
    meta=read_json(path)
    if not meta.get('cvat_location') or not meta.get('geometry_fingerprint'):return False
    try:source_current=sha(row['image'])==row['sha256']==meta.get('image_sha256')
    except OSError:source_current=False
    evidence_current=meta.get('state') not in ('reviewed','approved') or _metadata_valid(meta,row,ctx,kind)
    if meta['geometry_fingerprint']==fingerprint and source_current and evidence_current:return False
    if meta.get('state')=='needs_correction' and meta.get('current_geometry_fingerprint')==fingerprint:return False
    _archive_pointer(path)
    meta.update(state='needs_correction',human_approved=False,human_review_valid_metadata=False,
        invalidated_at=now(),invalidation_reason='CVAT geometry, original image or review artifact changed',
        invalidated_review=meta.get('review'),review=None,current_geometry_fingerprint=fingerprint)
    write_json(path,meta)
    return True


def persist_frame_review(ctx,row,kind,location,shapes,labels,*,rasterize,
                         decision='pending_review',reviewer=None,confirmed=False,
                         approve_for_training=False,confirmed_negative=False):
    """Persist one fresh native frame; only explicit confirmations create receipts."""
    if decision not in DECISIONS:raise ValueError('Invalid review decision')
    if decision!='pending_review' and (confirmed is not True or not reviewer or not reviewer.strip()):
        raise ValueError('An explicit human confirmation and reviewer are required')
    if decision=='approved' and approve_for_training is not True:
        raise ValueError('Approval for training needs the additional explicit confirmation')
    if sha(row['image'])!=row['sha256']:raise ValueError('Original image hash changed')
    if location.get('sha256',row['sha256'])!=row['sha256'] or (location.get('width',row['width']),location.get('height',row['height']))!=(row['width'],row['height']):
        raise ValueError('CVAT frame identity or dimensions differ')
    if any(s.frame!=location['frame'] for s in shapes):raise ValueError('Shapes belong to another CVAT frame')
    path=metadata_path(ctx,row,kind)
    fingerprint=geometry_fingerprint(shapes)
    labels_by_id={label.id:label.name for label in labels}
    native=[s.to_dict() for s in shapes]
    # Validate all geometry before writing or replacing the current pointer.
    arrays=[]
    names=detection_names(ctx) if kind=='instances' else {i:c['name'] for i,c in ctx.classes.items()}
    by_name={name:i for i,name in names.items()}
    for shape in shapes:
        if shape.label_id not in labels_by_id or labels_by_id[shape.label_id] not in by_name:
            raise ValueError('Unknown native CVAT class')
        binary=np.asarray(rasterize(shape,row['width'],row['height']))
        if binary.shape!=(row['height'],row['width']) or np.any((binary!=0)&(binary!=1)) or not binary.any():
            raise ValueError('Invalid or empty native mask')
        arrays.append((shape,by_name[labels_by_id[shape.label_id]],binary.astype(bool)))
    if kind=='instances' and not arrays and decision!='pending_review' and confirmed_negative is not True:
        raise ValueError('An empty instance set requires explicit negative-image confirmation')
    version=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:10]
    dest=path.parent/'versions'/row['sha256']/version
    dest.mkdir(parents=True,exist_ok=False)
    native_path=dest/'native_cvat.json'
    write_json(native_path,native)
    artifacts=[{'path':str(native_path.resolve()),'sha256':sha(native_path)}]
    created=now()
    meta={'id':row['id'],'image_sha256':row['sha256'],'taxonomy_sha256':ctx.taxhash,
        'kind':'interactive_semantic_review' if kind=='semantic' else 'interactive_instance_review',
        'state':decision,'created_at':created,'cvat_location':dict(location),
        'geometry_fingerprint':fingerprint,'actor_type':'interactive_editor',
        'human_approved':decision=='approved','human_review_valid_metadata':False,'review':None,
        'native_annotations':str(native_path.resolve()),'artifacts':artifacts}
    receipt={'reviewer':reviewer,'reviewed_at':created,'coverage_complete':True,
        'decision':decision,'image_sha256':row['sha256'],'taxonomy_sha256':ctx.taxhash,
        'geometry_fingerprint':fingerprint,'cvat_location':dict(location),
        'source':'explicit_local_editor_confirmation'} if decision!='pending_review' else None
    if kind=='semantic':
        result=np.full((row['height'],row['width']),255,dtype=np.uint8)
        for shape,cid,binary in sorted(arrays,key=lambda x:x[0].z_order):result[binary]=cid
        if decision=='approved' and not (result!=255).any():
            raise ValueError('A semantic training mask needs supervised pixels; an all-ignore image cannot be approved for training')
        mask=dest/'semantic.png'
        save_mask(mask,result)
        maskhash=sha(mask)
        meta.update(mask=str(mask.resolve()),source_mask_sha256=maskhash,
            supervised_pixels=int((result!=255).sum()))
        artifacts.append({'path':str(mask.resolve()),'sha256':maskhash})
        if receipt:receipt['mask_sha256']=maskhash
    else:
        instances=[]
        for index,(shape,cid,binary) in enumerate(arrays):
            mask=dest/'instances'/f'{index:05d}.png'
            save_mask(mask,binary.astype(np.uint8))
            maskhash=sha(mask)
            instances.append({'detection_class_id':cid,'detection_class':names[cid],
                'mask':str(mask.resolve()),'mask_sha256':maskhash,'pixels':int(binary.sum()),
                'native_shape_id':getattr(shape,'id',None),'state':decision})
            artifacts.append({'path':str(mask.resolve()),'sha256':maskhash})
        maskset=digest([(x['detection_class_id'],x['mask_sha256']) for x in instances])
        meta.update(instances=instances,detection_classes=names,instance_set_sha256=maskset,
            detection_taxonomy_sha256=digest(names),
            negative_status=('not_negative' if instances else 'verified_negative' if receipt and confirmed_negative is True else 'pending_negative_verification'))
        if receipt:receipt.update(instance_set_sha256=maskset,detection_taxonomy_sha256=digest(names),confirmed_negative=confirmed_negative is True)
    meta['review']=receipt
    meta['human_review_valid_metadata']=_metadata_valid(meta,row,ctx,kind)
    version_meta=dest/'metadata.json'
    write_json(version_meta,meta)
    # Saving an identical draft copy need not erase an unchanged real review.
    existing=read_json(path) if path.exists() else None
    preserve=bool(decision=='pending_review' and existing and existing.get('geometry_fingerprint')==fingerprint and _metadata_valid(existing,row,ctx,kind))
    if not preserve:
        _archive_pointer(path)
        write_json(path,meta)
    return {**meta,'version_metadata':str(version_meta.resolve()),'pointer_preserved':preserve}
