"""SIFT + RANSAC affine verification of candidate duplicate pairs.
verify(pathA, pathB) -> (n_inliers, spreadA, spreadB)
spread = area of the convex hull of the inlier keypoints / image area (guards against watermark-only matches)."""
import numpy as np, cv2
from functools import lru_cache
from PIL import Image, ImageOps

SIFT = cv2.SIFT_create(nfeatures=1500)
BF = cv2.BFMatcher(cv2.NORM_L2)
MAXS = 480


def strip_pad(a):
    g = a.mean(2) if a.ndim == 3 else a
    rows = np.where(g.max(1) > 12)[0]; cols = np.where(g.max(0) > 12)[0]
    if len(rows) < 8 or len(cols) < 8: return a
    return a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


@lru_cache(maxsize=6000)
def feats(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    a = strip_pad(np.asarray(im))
    im = Image.fromarray(a); im.thumbnail((MAXS, MAXS), Image.LANCZOS)
    g = np.asarray(im.convert("L"))
    kp, des = SIFT.detectAndCompute(g, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return pts, des, g.shape[0] * g.shape[1]


def verify(pa, pb):
    A, B = feats(pa), feats(pb)
    if A[1] is None or B[1] is None or len(A[0]) < 8 or len(B[0]) < 8: return 0, 0.0, 0.0
    best = (0, 0.0, 0.0)
    for flipB in (False, True):  # mirrored copies: SIFT is not mirror invariant -> also try flipped B
        if flipB:
            im = Image.open(pb).convert("RGB"); a = strip_pad(np.asarray(im)); im = Image.fromarray(a[:, ::-1].copy())
            im.thumbnail((MAXS, MAXS), Image.LANCZOS); g = np.asarray(im.convert("L"))
            kp, des = SIFT.detectAndCompute(g, None)
            if des is None or len(kp) < 8: continue
            Bp, Bd, Barea = np.float32([k.pt for k in kp]), des, g.shape[0] * g.shape[1]
        else:
            Bp, Bd, Barea = B
        m = BF.knnMatch(A[1], Bd, k=2)
        good = [x[0] for x in m if len(x) == 2 and x[0].distance < .75 * x[1].distance]
        if len(good) < 6: continue
        pa_ = np.float32([A[0][g.queryIdx] for g in good]); pb_ = np.float32([Bp[g.trainIdx] for g in good])
        M, inl = cv2.estimateAffine2D(pa_, pb_, method=cv2.RANSAC, ransacReprojThreshold=6.0, maxIters=3000)
        if M is None: continue
        inl = inl.ravel().astype(bool); n = int(inl.sum())
        if n < 3: continue
        sa = cv2.contourArea(cv2.convexHull(pa_[inl])) / A[2]; sb = cv2.contourArea(cv2.convexHull(pb_[inl])) / Barea
        if n > best[0]: best = (n, float(sa), float(sb))
    return best


def _gray(path, flip=False):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    a = strip_pad(np.asarray(im))
    if flip: a = a[:, ::-1]
    im = Image.fromarray(np.ascontiguousarray(a)); im.thumbnail((MAXS, MAXS), Image.LANCZOS)
    return np.asarray(im.convert("L"))


@lru_cache(maxsize=8000)
def _feat2(path, flip=False):
    g = _gray(path, flip)
    kp, des = SIFT.detectAndCompute(g, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return g, pts, des


def verify2(pa, pb, ratio=.8):
    """Returns (best_inliers, best_ncc, flipped). Affine from SIFT (ratio test + RANSAC), then image A is warped
    into B's frame and the normalised cross-correlation of the overlap (blurred greyscale) is measured."""
    gA, ptsA, dA = _feat2(pa)
    best = (0, -1.0, False)
    if dA is None or len(ptsA) < 4: return best
    for flip in (False, True):
        gB, ptsB, dB = _feat2(pb, flip)
        if dB is None or len(ptsB) < 4: continue
        m = BF.knnMatch(dA, dB, k=2)
        good = [x[0] for x in m if len(x) == 2 and x[0].distance < ratio * x[1].distance]
        if len(good) < 4: continue
        p1 = np.float32([ptsA[g.queryIdx] for g in good]); p2 = np.float32([ptsB[g.trainIdx] for g in good])
        M, inl = cv2.estimateAffine2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=5.0, maxIters=4000)
        if M is None: continue
        n = int(inl.sum())
        # reject degenerate transforms (collapse / extreme stretch)
        sv = np.linalg.svd(M[:, :2], compute_uv=False)
        if sv.min() < 1e-3 or sv.max() / sv.min() > 4: continue
        h, w = gB.shape
        wa = cv2.warpAffine(gA, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpAffine(np.ones_like(gA), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        mask &= gB > 12  # ignore black padding / fill
        if mask.mean() < .15: continue
        a = cv2.GaussianBlur(wa, (5, 5), 0)[mask].astype(np.float64); b = cv2.GaussianBlur(gB, (5, 5), 0)[mask].astype(np.float64)
        if a.std() < 1 or b.std() < 1: continue
        ncc = float(np.corrcoef(a, b)[0, 1])
        if ncc > best[1]: best = (n, ncc, flip)
    return best
