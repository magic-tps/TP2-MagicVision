"""Save completed CVAT jobs locally as unapproved, versioned corrections."""
from pathlib import Path
import subprocess
from datetime import datetime,timezone
import json

from manage import WORKSPACE, PROJECT, REPORTS, read, write, connect


def value(item):
    return item.value if hasattr(item,"value") else str(item)


def pull():
    saved=REPORTS/"saved_jobs.json"
    previous=read(saved) if saved.exists() else {}
    result={"exported_jobs":[],"unchanged_jobs":0,"unfinished_jobs":0,"errors":[]}
    with connect() as client:
        for path in sorted((REPORTS/"tasks").glob("*.json")):
            task=read(path)
            if task.get("state")!="ready":
                continue
            entity=client.tasks.retrieve(task["task_id"])
            for job in entity.get_jobs():
                if value(job.state)!="completed":
                    result["unfinished_jobs"]+=1
                    continue
                key=str(job.id)
                signature=str(job.updated_date)
                if previous.get(key,{}).get("job_updated_date")==signature:
                    result["unchanged_jobs"]+=1
                    continue
                stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                dest=REPORTS/"exports"/f"job_{job.id}_{stamp}"
                dest.mkdir(parents=True,exist_ok=True)
                archive=dest/(task["kind"]+".zip")
                format_name="Segmentation mask 1.1" if task["kind"]=="semantic" else "COCO 1.0"
                try:
                    job.export_dataset(format_name,archive,include_images=False,status_check_period=2)
                    provenance={"source":"local_cvat","job_id":job.id,"task_id":task["task_id"],
                        "kind":task["kind"],"job_updated_date":signature,"job_state":value(job.state),
                        "job_stage":value(job.stage),"human_approved":False}
                    write(dest/"provenance.json",provenance)
                    python=WORKSPACE/".venv_campus22/Scripts/python.exe"
                    command=[str(python),"-m","tools.semantic_preparation.import_reviewed_export",task["kind"],
                        str(archive.resolve()),"--provenance",str((dest/"provenance.json").resolve())]
                    run=subprocess.run(command,cwd=PROJECT,capture_output=True,text=True,encoding="utf-8")
                    if run.returncode:
                        raise RuntimeError(run.stderr[-1200:])
                    previous[key]={**provenance,"archive":str(archive.resolve())}
                    write(saved,previous)
                    result["exported_jobs"].append(job.id)
                    print(f"SAVED job {job.id} ({task['kind']}); pending approval",flush=True)
                except Exception as exc:
                    result["errors"].append({"job":job.id,"error":str(exc)})
    write(REPORTS/"pull_report.json",result)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if not result["errors"] else 2


if __name__=="__main__":
    raise SystemExit(pull())
