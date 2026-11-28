from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'evaluation'))
from integral_actual_detector_video import overlaps,score


def test_video_matching_accepts_serialized_boxes_and_counts_duplicates_as_false():
    gt={'f':np.array([[0,0,.5,.5]])};ignored={'f':np.zeros((0,4))}
    result=score({'f':[[0,0,.5,.5,.9],[0,0,.5,.5,.8]]},gt,ignored)
    assert (result['tp'],result['fp'],result['fn'])==(1,1,0)
    assert result['precision']==.5 and result['ap101']==1.0
    assert overlaps([0,0,.5,.5],gt['f']).tolist()==[1.0]


def test_video_distractors_are_ignored_without_hiding_real_unmatched_people():
    gt={'f':np.array([[0,0,.2,.2]])};ignored={'f':np.array([[.5,.5,1,1]])}
    result=score({'f':[[.5,.5,1,1,.9]]},gt,ignored)
    assert (result['tp'],result['fp'],result['fn'])==(0,0,1)


def test_video_ap_orders_confidence_and_does_not_require_a_predicted_box():
    gt={'f':np.array([[0,0,.5,.5]])};ignored={'f':np.zeros((0,4))}
    assert score({'f':[]},gt,ignored)['ap101']==0
    result=score({'f':[[.6,.6,1,1,.99],[0,0,.5,.5,.9]]},gt,ignored)
    assert result['ap101']==.5
