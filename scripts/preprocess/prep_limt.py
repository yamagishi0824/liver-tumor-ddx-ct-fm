"""Reorient LiMT CT volumes (arterial phase) to LAS and save as int16 NIfTI (input for RADAR and Merlin).
Usage: python prep_limt.py <LiMT ct dir> <out_dir>   (e.g. limt/data/ct limt/nii_las) -> <out_dir>/art/<name>.nii.gz
"""
import glob
import os
import sys

import nibabel as nib
import numpy as np
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

src, out = sys.argv[1], os.path.join(sys.argv[2], "art")
os.makedirs(out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(src, "*.nii"))):
    im = nib.load(f)
    o = nib.Nifti1Image(np.asarray(im.dataobj).astype(np.int16), im.affine)
    o = o.as_reoriented(ornt_transform(io_orientation(o.affine), axcodes2ornt(("L", "A", "S"))))
    nib.save(o, os.path.join(out, os.path.basename(f) + ".gz"))
print(len(os.listdir(out)), "volumes")
