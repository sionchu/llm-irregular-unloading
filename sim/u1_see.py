"""Find the items of the wall in one RGB-D image: SAM 2.1 splits the photo into pieces, the depth points of every piece give the
position, tilt and size of a box or tube. Nothing here reads the simulator state.

    python u1_see.py show <tNNN.npz> [out.jpg]        what it finds in one image
    python u1_see.py score <dir> [dir ...]            against the truth files of run.ps1 -Dump
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import u1_rgbd

MODEL = "facebook/sam2.1-hiera-large"
WALL_X, ROOF_Z, BACK_Y = 1.15, 2.69, 0.67  # empty container, known to the robot


def cargo(P):
    """Pixels that belong to the load: inside the container (or fallen out just in front of it), off its walls."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    with np.errstate(invalid="ignore"):
        return (np.abs(x) < WALL_X - 0.02) & (z > 0.025) & (z < ROOF_Z - 0.03) & (y < BACK_Y - 0.03) & (y > -1.2)


class Sam:
    def __init__(self, model=MODEL):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.t, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.m = Sam2Model.from_pretrained(model, dtype=torch.float16 if self.dev == "cuda" else torch.float32).to(self.dev).eval()
        self.p = Sam2Processor.from_pretrained(model)

    def masks(self, img, pts, size, batch=256):
        """Three nested masks per prompt point, at `size` (h, w) -> masks (n, h, w) bool, predicted IoU, stability."""
        t = self.t
        with t.inference_mode():
            x = self.p(images=img, return_tensors="pt").to(self.dev)
            emb = self.m.get_image_embeddings(x["pixel_values"].to(self.m.dtype))
            M, S, B = [], [], []
            for i in range(0, len(pts), batch):
                q = pts[i:i + batch]
                y = self.p(input_points=[[[p] for p in q.tolist()]], input_labels=[[[1]] * len(q)],
                           original_sizes=x["original_sizes"], return_tensors="pt").to(self.dev)
                o = self.m(input_points=y["input_points"].to(self.m.dtype), input_labels=y["input_labels"], image_embeddings=emb, multimask_output=True)
                lo = t.nn.functional.interpolate(o.pred_masks[0].float(), size=size, mode="bilinear", align_corners=False)
                a, b = (lo > 1).sum((-1, -2)), (lo > -1).sum((-1, -2)).clamp(min=1)
                M.append((lo > 0).flatten(0, 1).cpu().numpy())
                S.append(o.iou_scores[0].flatten().float().cpu().numpy())
                B.append((a / b).flatten().cpu().numpy())
        return np.concatenate(M), np.concatenate(S), np.concatenate(B)
