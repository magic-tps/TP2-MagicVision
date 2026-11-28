"""Materialize images in the raw pixel coordinates used by annotation masks.

OpenCV image loaders honor EXIF orientation, whereas our annotations describe
the encoded (unrotated) raster. Non-identity or invalid orientation tags require
an RGB PNG with no orientation metadata. Ordinary images are copied byte for byte.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import shutil
import uuid

from PIL import Image

from .common import sha


TRAINING_IMAGE_POLICY='raw_encoded_pixels_exif_safe_v2'


def prepare_training_image(row,output_dir):
    source=Path(row['image']).resolve()
    source_hash=sha(source)
    if source_hash!=row['sha256']:
        raise ValueError('Original image hash changed before training image preparation')
    payload=None
    with Image.open(source) as image:
        if image.size!=(row['width'],row['height']):
            raise ValueError('Original image dimensions changed')
        orientation=image.getexif().get(274)
        normalize=orientation not in (None,1)
        reason=('valid_exif_transform' if orientation in (2,3,4,5,6,7,8) else 'invalid_exif_orientation') if normalize else ('no_orientation_tag' if orientation is None else 'identity_orientation')
        if normalize:
            # Do not call exif_transpose: masks and annotations use raw pixels.
            rgb=image.convert('RGB')
            clean=Image.frombytes('RGB',rgb.size,rgb.tobytes())
            buffer=io.BytesIO()
            clean.save(buffer,format='PNG')
            payload=buffer.getvalue()
    suffix='.png' if normalize else source.suffix.lower()
    output_dir=Path(output_dir).resolve()
    target=output_dir/(source_hash+suffix)
    if target==source or (target.exists() and os.path.samefile(target,source)):
        raise ValueError('Training image preparation must not modify the original image')
    output_hash=hashlib.sha256(payload).hexdigest() if payload is not None else source_hash
    # Duplicate stems with different suffixes confuse framework image/mask pairing.
    if output_dir.exists() and any(p!=target for p in output_dir.glob(source_hash+'.*')):
        raise ValueError('Conflicting image suffix for training sample; use a fresh output directory')
    if target.exists():
        if sha(target)!=output_hash:
            raise ValueError('Existing training image differs; use a fresh output directory')
    else:
        output_dir.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp')
        if payload is None:shutil.copy2(source,temporary)
        else:temporary.write_bytes(payload)
        if sha(temporary)!=output_hash:raise ValueError('Training image copy hash mismatch')
        os.replace(temporary,target)
    if sha(source)!=source_hash:
        raise ValueError('Original image changed during training image preparation')
    return {'image':str(target),'sha256':output_hash,'image_sha256':output_hash,
        'original_image':str(source),'source_image_sha256':source_hash,
        'width':row['width'],'height':row['height'],
        'source_exif_orientation':orientation if isinstance(orientation,(int,float,str,bool,type(None))) else repr(orientation),
        'normalization_reason':reason,'image_preparation_policy':TRAINING_IMAGE_POLICY,
        'image_preparation':'raw_rgb_png_without_exif' if normalize else 'original_bytes_copy'}
