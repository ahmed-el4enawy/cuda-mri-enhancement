"""
data.py - MRI data acquisition and preprocessing (Team 12).

Dataset: IXI brain MRI dataset (https://brain-development.org/ixi-dataset/),
~600 healthy subjects scanned at three London hospitals, distributed under the
Creative Commons CC BY-SA 3.0 licence. We use the T2-weighted volumes
(NIfTI, int16, 256 x 256 x ~130 axial slices, ~0.9 x 0.9 x 1.2 mm voxels).

The official archive IXI-T2.tar is 3.6 GiB. To avoid downloading the whole
dataset, download_ixi_subset() STREAMS the tar archive over HTTPS and stops
after the first `n_subjects` members (~6-7 MB each), so only ~20 MB are
transferred for three subjects.

Preprocessing (documented and reproducible - see to_uint8):
  1. take one axial slice (default: 55 % of the way through the volume,
     which shows the lateral ventricles),
  2. rotate it 90 degrees so anterior points up (radiological display),
  3. linearly rescale intensities to 8 bits: [0, p99.5] -> [0, 255] with
     clipping above the 99.5th percentile (removes a few hot voxels),
  4. round to uint8. The original NIfTI volumes are kept unchanged on disk.
"""

import json
import os
import tarfile
import urllib.request

import numpy as np

IXI_URLS = {
    "T2": "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T2.tar",
    "T1": "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar",
    "PD": "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-PD.tar",
}
IXI_LICENSE = "CC BY-SA 3.0 - IXI dataset, https://brain-development.org/ixi-dataset/"


def download_ixi_subset(dest_dir, n_subjects=3, modality="T2", timeout=120):
    """Stream the IXI tar archive and save only its first `n_subjects` NIfTI files.

    Already-downloaded files are reused. Returns the list of local paths."""
    os.makedirs(dest_dir, exist_ok=True)
    existing = sorted(f for f in os.listdir(dest_dir) if f.endswith(f"-{modality}.nii.gz"))
    if len(existing) >= n_subjects:
        return [os.path.join(dest_dir, f) for f in existing[:n_subjects]]
    paths = []
    with urllib.request.urlopen(IXI_URLS[modality], timeout=timeout) as response:
        # mode "r|" = sequential stream: members are read in archive order and
        # the rest of the 3.6 GiB archive is never requested once we stop.
        with tarfile.open(fileobj=response, mode="r|") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".nii.gz"):
                    continue
                path = os.path.join(dest_dir, os.path.basename(member.name))
                with archive.extractfile(member) as src, open(path, "wb") as dst:
                    dst.write(src.read())
                paths.append(path)
                if len(paths) >= n_subjects:
                    break
    return paths


def load_axial_slice(nifti_path, position=0.55):
    """Load one axial slice of a NIfTI volume as float32, display-oriented."""
    import nibabel as nib
    vol = nib.load(nifti_path)
    ornt = nib.aff2axcodes(vol.affine)
    data = np.asarray(vol.dataobj, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {data.shape}")
    z = int(round(position * (data.shape[2] - 1)))
    sl = np.rot90(data[:, :, z])            # anterior up for display
    meta = {
        "source_file": os.path.basename(nifti_path),
        "volume_shape": list(data.shape),
        "volume_dtype": str(vol.get_data_dtype()),
        "orientation": "".join(ornt),
        "voxel_size_mm": [round(float(v), 4) for v in vol.header.get_zooms()],
        "slice_index": z,
        "raw_min": float(sl.min()),
        "raw_max": float(sl.max()),
    }
    return np.ascontiguousarray(sl), meta


def to_uint8(img, high_percentile=99.5):
    """Rescale a non-negative MRI slice to uint8: [0, p_high] -> [0, 255]."""
    img = np.asarray(img, dtype=np.float32)
    lo = 0.0                                # MRI magnitude images are >= 0
    hi = float(np.percentile(img, high_percentile))
    if hi <= lo:
        hi = float(img.max()) if img.max() > lo else lo + 1.0
    scaled = np.clip((img - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return np.rint(scaled).astype(np.uint8), {"scale_low": lo, "scale_high": hi,
                                             "high_percentile": high_percentile}


def prepare_ixi_samples(raw_dir, sample_dir, n_subjects=3, modality="T2", position=0.55):
    """Download (stream) IXI volumes, extract one slice each, save PNG + JSON."""
    from PIL import Image
    os.makedirs(sample_dir, exist_ok=True)
    paths = download_ixi_subset(raw_dir, n_subjects, modality)
    samples = []
    for p in paths:
        sl, meta = load_axial_slice(p, position)
        u8, scale = to_uint8(sl)
        meta.update(scale)
        meta.update({"slice_shape": list(u8.shape), "slice_dtype": "uint8",
                     "modality": modality, "license": IXI_LICENSE})
        stem = os.path.basename(p).replace(".nii.gz", f"_axial{meta['slice_index']:03d}")
        Image.fromarray(u8).save(os.path.join(sample_dir, stem + ".png"))
        with open(os.path.join(sample_dir, stem + ".json"), "w") as f:
            json.dump(meta, f, indent=2)
        samples.append((stem, u8, meta))
    return samples


def load_samples(sample_dir):
    """Load previously prepared PNG slices (+ their JSON metadata)."""
    from PIL import Image
    out = []
    for f in sorted(os.listdir(sample_dir)):
        if f.endswith(".png"):
            stem = f[:-4]
            img = np.array(Image.open(os.path.join(sample_dir, f)).convert("L"), dtype=np.uint8)
            meta_path = os.path.join(sample_dir, stem + ".json")
            meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
            out.append((stem, img, meta))
    return out


def load_user_image(path, position=0.55):
    """Load an uploaded image (PNG/JPG/TIFF or NIfTI) as uint8 grayscale."""
    if path.endswith((".nii", ".nii.gz")):
        sl, _ = load_axial_slice(path, position)
        return to_uint8(sl)[0]
    from PIL import Image
    img = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    return img


def resize_uint8(img, size):
    """Resample a uint8 image to size x size (bicubic) for scalability tests.

    Interpolation only changes the number of pixels (the workload); it does
    NOT add anatomical information to the MRI."""
    from PIL import Image
    if img.shape == (size, size):
        return img.copy()
    return np.array(Image.fromarray(img).resize((size, size), Image.BICUBIC), dtype=np.uint8)
