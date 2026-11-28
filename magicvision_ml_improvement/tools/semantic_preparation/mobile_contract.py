"""Model-independent camera/semantic tensor geometry for a future Android adapter."""
from dataclasses import dataclass
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FrameTransform:
    source_width: int
    source_height: int
    input_width: int
    input_height: int
    scaled_width: int
    scaled_height: int
    pad_left: int
    pad_top: int


def preprocess_rgb(rgb, size=(640,640)):
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError("Expected uint8 RGB HWC camera frame after rotation/mirroring correction")
    h,w=rgb.shape[:2]
    iw,ih=size
    if min(w,h,iw,ih)<=0:raise ValueError("Positive dimensions required")
    gain=min(iw/w,ih/h)
    sw,sh=round(w*gain),round(h*gain)
    left,top=(iw-sw)//2,(ih-sh)//2
    frame=np.full((ih,iw,3),114,dtype=np.uint8)
    frame[top:top+sh,left:left+sw]=np.asarray(Image.fromarray(rgb).resize((sw,sh),Image.Resampling.BILINEAR))
    tensor=np.ascontiguousarray(frame.transpose(2,0,1)[None],dtype=np.float32)/255.
    return tensor,FrameTransform(w,h,iw,ih,sw,sh,left,top)


def decode_logits(logits, transform, nclasses):
    if logits.ndim!=4 or logits.shape[0]!=1 or logits.shape[1]!=nclasses:
        raise ValueError("Expected float [1,C,H,W] class logits; verify exported model metadata")
    if not np.issubdtype(logits.dtype,np.floating) or not np.isfinite(logits).all():
        raise ValueError("Finite float logits required")
    # Resize continuous logits before argmax, then nearest-neighbor only for class maps.
    # This is a reference geometry contract, not a bit-exact parity claim against torch/OpenCV interpolation.
    fields=[]
    for channel in logits[0]:
        fields.append(np.asarray(Image.fromarray(channel.astype(np.float32)).resize(
            (transform.input_width,transform.input_height),Image.Resampling.BILINEAR)))
    dense=np.stack(fields).argmax(0).astype(np.uint8)
    dense=dense[transform.pad_top:transform.pad_top+transform.scaled_height,
                transform.pad_left:transform.pad_left+transform.scaled_width]
    return np.asarray(Image.fromarray(dense).resize((transform.source_width,transform.source_height),Image.Resampling.NEAREST))
