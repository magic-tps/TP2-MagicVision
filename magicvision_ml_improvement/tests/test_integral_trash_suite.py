import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'evaluation'))
from integral_trash_suite import one,statistics,eligible,paired_interval,known_reference_pixels


def test_pixel_metrics_and_negative_photo_threshold_use_real_false_predictions():
    truth=np.array([[True,True],[False,False]])
    pred=np.array([[True,False],[True,False]])
    item=one(pred,truth,{'id':'positive','verified_negative':False})
    result=statistics([item])
    assert (result['tp_pixels'],result['fp_pixels'],result['fn_pixels'])==(1,1,1)
    assert result['precision']==.5 and result['recall']==.5 and result['iou']==1/3
    negative=one(np.ones((3,3),dtype=bool),np.zeros((3,3),dtype=bool),{'id':'negative','verified_negative':True})
    assert statistics([item,negative])['negative_image_positive_rate']==1


def test_calibration_cannot_win_by_erasing_all_foreground_or_increasing_false_area():
    baseline={'precision':.92,'recall':.4,'fp_pixels':20,'negative_image_positive_rate':0.0}
    assert not eligible({**baseline,'precision':1.0,'recall':.01,'fp_pixels':0},baseline)
    assert not eligible({**baseline,'precision':.95,'fp_pixels':21},baseline)
    assert not eligible({**baseline,'negative_image_positive_rate':.01},baseline)
    assert eligible({**baseline,'precision':.94,'fp_pixels':15},baseline)


def test_paired_bootstrap_of_identical_predictions_has_zero_delta():
    records=[{'id':str(i),'tp':20+i,'fp':2,'fn':5} for i in range(5)]
    result=paired_interval(records,records)
    assert result['precision_delta_95_percent']==[0.0,0.0]
    assert result['recall_delta_95_percent']==[0.0,0.0]


def test_ade_void_pixels_are_not_counted_as_verified_negative_predictions():
    prediction=np.ones((3,3),dtype=bool)
    target=np.full((3,3),255,dtype=np.uint8)
    target[1,1]=0  # Native ADE wall is known;255 is explicitly unknown.
    scored=known_reference_pixels(prediction,target)
    assert scored.sum()==1
    assert np.all(scored<=prediction)
