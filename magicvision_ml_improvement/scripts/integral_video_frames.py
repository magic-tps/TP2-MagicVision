"""Freeze a small paired real-detector video check before preprocessing/inference."""
import hashlib
import json
from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/integral_optimization_20261118/actual_detector_video'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    frames=[];sources=[]
    base=ROOT/'datasets/public_segmented_sources/mot17_temporal'
    for sequence,fps,step,width,height in [('MOT17-05-DPM',14,7,640,480),('MOT17-09-DPM',30,15,1920,1080)]:
        video=base/(sequence+'-raw.mp4');gt=base/sequence/'gt.txt'
        sources.append({'sequence':sequence,'video':str(video),'video_sha256':sha(video),'gt':str(gt),
            'gt_sha256':sha(gt),'source_fps':fps,'sample_step':step,'gt_width':width,'gt_height':height})
        wanted=set(1+i*step for i in range(35))
        cap=cv2.VideoCapture(str(video));number=0
        while cap.isOpened():
            ok,bgr=cap.read()
            if not ok:break
            number+=1
            if number in wanted:
                path=OUT/(sequence+'__'+str(number)+'.png')
                cv2.imwrite(str(path),bgr)
                frames.append({'sequence':sequence,'frame':number,'image':str(path),
                    'image_sha256':sha(path),'decoded_width':bgr.shape[1],'decoded_height':bgr.shape[0]})
            if number>=max(wanted):break
        cap.release()
        assert sum(r['sequence']==sequence for r in frames)==35
    plan={'scope':'Paired actual unchanged MagicVision detector on fixed public video frames; raw person class0 only.',
        'sources':sources,'frames':frames,'confidence_threshold':.30,'iou_threshold':.50,
        'human_gt':'Marked valid class1 pedestrian boxes; other classes treated as ignore where overlapping.',
        'maximum_frames_per_sequence':35,'selection_or_threshold_tuning_allowed':False,
        'android_device_tested':False,'campus_validated':False,'model_weights_changed':False}
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print('Registered video frames',len(frames))


if __name__=='__main__':main()
