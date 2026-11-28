"""Verify live native geometry before accepting editor approval for a release."""
from pathlib import Path
import sqlite3
import sys

from tools.semantic_preparation.common import now,read_json,sha,write_json
from .review_receipts import geometry_fingerprint,invalidate_frame_review


def verify_native_approvals(ctx,samples,client=None):
    """Fail closed when a saved editor decision is stale or CVAT is unavailable.

    samples contains (source_row, metadata, 'semantic'|'instances') tuples.
    No annotations are changed in CVAT. Stale local approval pointers are revoked.
    """
    samples=[s for s in samples if s[1].get('cvat_location')]
    if not samples:return {'checked':0,'current':True}
    owned=client is None
    if owned:
        workspace=Path(__file__).resolve().parents[3]
        sys.path.append(str(workspace/'.venv_cvat_tools/Lib/site-packages'))
        from cvat_sdk import make_client
        credentials=read_json(workspace/'91_herramientas/cvat_config/admin_credentials.local.json')
        client=make_client(credentials['url'],credentials=(credentials['username'],credentials['password']))
    report={'created_at':now(),'checked':0,'current':True,'records':[]}
    try:
        grouped={}
        for row,meta,kind in samples:
            for artifact in meta.get('artifacts',[]):
                if sha(artifact['path'])!=artifact['sha256']:raise ValueError('Reviewed artifact changed: '+row['id'])
            grouped.setdefault(meta['cvat_location']['task_id'],[]).append((row,meta,kind))
        for task_id,entries in grouped.items():
            annotations=client.tasks.retrieve(task_id).get_annotations()
            for row,meta,kind in entries:
                frame=meta['cvat_location']['frame']
                unsupported_tracks=bool(getattr(annotations,'tracks',None))
                shapes=[s for s in annotations.shapes if s.frame==frame]
                actual='unsupported_native_tracks' if unsupported_tracks else geometry_fingerprint(shapes)
                invalidated=invalidate_frame_review(ctx,row,kind,actual)
                current=not invalidated and actual==meta['geometry_fingerprint']
                report['checked']+=1
                report['records'].append({'id':row['id'],'kind':kind,'current':current,
                    'geometry_fingerprint':actual,'task_id':task_id,'frame':frame})
                if not current:
                    report['current']=False
                    database=ctx.reports/'live_review/review.sqlite3'
                    if database.exists():
                        with sqlite3.connect(database,timeout=20) as db:
                            db.execute('DELETE FROM reviews WHERE sha=? AND mode=?',(row['sha256'],kind))
        write_json(ctx.reports/'training_quality/native_release_check.json',report)
        if not report['current']:raise ValueError('CVAT masks changed after their review; review the changed frames again')
        return report
    finally:
        if owned:client.close()
