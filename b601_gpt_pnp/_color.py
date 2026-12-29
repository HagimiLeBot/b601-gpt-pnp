"""Color masks and local inpainting for a fixed B601 camera rig.

Only the policy's RGB copies are modified. The fixed projections and visibility
checks are not a tracker, a safety check, or a substitute for the raw camera.
"""
import cv2
import numpy as np

# The front limits are v1_act_scene.COLORS, wrist limits v4_smol_review.WRIST.
_HSV = {
    "front": {"blue": ((92, 100, 45), (132, 255, 255)), "orange": ((0, 110, 65), (24, 255, 255))},
    "side": {"blue": ((82, 75, 16), (137, 255, 255)), "orange": ((0, 100, 20), (26, 255, 255))},
}
_ROI = {"front": (144, 278, 300, 369), "side": (419, 154, 539, 307)}
# Left/right refer to the overhead view. The wrist sees the left block BELOW
# the right one. Areas include the measured chroma fringe on each camera.
_SITES = {
    "front": ((187, 327, 9, 1330, 1520), (259, 318, 9, 1170, 1270)),
    "side": ((465, 260, 17, 1710, 1810), (483, 205, 17, 2400, 2400)),
}
_SMALL = np.ones((3, 3), np.uint8)


def _detect(hsv, view):
    x0, y0, _, _ = _ROI[view]
    masks, info = {}, {}
    for color, bounds in _HSV[view].items():
        mask = cv2.morphologyEx(cv2.inRange(hsv, *bounds), cv2.MORPH_CLOSE, _SMALL)
        _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        ids = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 140) + 1
        if len(ids) != 1:
            info[color] = {"status": "not_visible_or_occluded" if not len(ids) else "ambiguous"}
            continue
        i = ids[0]
        cx, cy = map(float, centers[i] + (x0, y0))
        x, y, w, h, area = map(int, stats[i])
        blob = (labels == i).astype(np.uint8)
        hull = cv2.convexHull(cv2.findNonZero(blob))
        filled = cv2.fillConvexPoly(np.zeros_like(blob), hull, 1)
        detail = info[color] = dict(status="outside_start_pose", area=area,
                                     center=[round(cx, 2), round(cy, 2)],
                                     bbox=[x+x0, y+y0, w, h])
        for site, (sx, sy, tolerance, blue, orange) in enumerate(_SITES[view]):
            if max(abs(cx-sx), abs(cy-sy)) > tolerance:
                continue
            expected = blue if color == "blue" else orange
            detail["site"] = ("left", "right")[site]
            if (not .89 * expected <= area <= 1.14 * expected
                    or area < .88 * cv2.countNonZero(filled) or area < .69 * w * h):
                detail["status"] = "occluded_or_bad_shape"
                break
            detail["status"] = "visible"
            masks[color] = blob
            break
    meta = dict(status="skipped", blocks=info, removed_px=0, normalized_px=0, changed_px=0)
    if len(masks) != 2:
        meta["status"] = "incomplete_or_occluded"
    elif info["blue"]["site"] == info["orange"]["site"]:
        meta["status"] = "ambiguous_layout"
    else:
        meta["left_color"] = next(c for c in masks if info[c]["site"] == "left")
        meta["status"] = "ok"
    return masks, meta


def _blue_copy(rgb, hsv, masks, view, left):
    """Use V4-style local HSV transfer, calibrated on the same camera's blue cube."""
    # The front orange threshold also sees the cube's dim brown cast shadow.
    # Suppress this fringe while retaining texture and highlights on both faces.
    seed = masks["orange"] != 0
    fringe = (cv2.dilate(masks["orange"], _SMALL, iterations=2) != 0)
    warm = fringe & (hsv[..., 0] < 25) & (hsv[..., 1] >= 48)
    orange = (seed | warm) & (hsv[..., 2] >= (108 if view == "front" else 60))
    shadow = seed & ~orange
    # Neutralize warm light reflected in the adjacent cast shadow.
    rgb[shadow] = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[shadow, None]
    reference = hsv[masks["blue"] != 0].astype(np.float32)
    pixels = hsv[orange].astype(np.float32)
    if not len(pixels):
        return 0
    # Match the scene's shade range and median hue without copying shape or pose.
    ref_h, ref_s, _ = np.median(reference, axis=0)
    source = np.percentile(pixels[:, 2], (10, 50, 90))
    target = np.percentile(reference[:, 2], (10, 50, 90))
    # The right start is brighter, especially in the front view.
    offset = (18 if view == "front" else 6) * (-1 if left else 1)
    pixels[:, 0] = ref_h + np.clip((pixels[:, 0] - np.median(pixels[:, 0])) * .4, -3, 3)
    pixels[:, 1] += ref_s - np.median(pixels[:, 1])
    pixels[:, 2] = np.interp(pixels[:, 2], [0, *source, 255], [0, *(target+offset), 235])
    rgb[orange] = cv2.cvtColor(np.clip(pixels, 0, 255).astype(np.uint8)[None], cv2.COLOR_HSV2RGB)[0]
    return int(len(pixels) + np.count_nonzero(shadow))


def _edit(patch, hsv, masks, meta, view, color, normalize):
    keep = masks[color]
    other = masks["blue" if color == "orange" else "orange"]
    erase = cv2.dilate(other, _SMALL, iterations=3)
    # Include only dark pixels immediately left of the cube (its cast shadow).
    shift = 16 if view == "front" else 5
    nearby = cv2.dilate(other, np.ones((5, shift+1), np.uint8), anchor=(0, 2))
    shadow = nearby & (hsv[..., 2] < (180 if view == "front" else 130))
    erase |= cv2.dilate(shadow, _SMALL, iterations=2)
    guard = cv2.dilate(keep, _SMALL)
    erase[guard != 0] = 0
    # The mat/table boundary in the wrist view is almost horizontal. Continue
    # that edge using the local row median instead of blurring wood into mat.
    # Keep a small contribution from the smooth continuation of nearby detail.
    missing = erase | guard
    repair = cv2.inpaint(patch, missing, 3, cv2.INPAINT_NS)
    rows = np.flatnonzero(erase.any(axis=1))
    samples = patch[rows].astype(np.float32)
    samples[cv2.dilate(missing, _SMALL)[rows] != 0] = np.nan
    background = np.nanmedian(samples, axis=1, keepdims=True)
    repair[rows] = np.rint(.12 * repair[rows] + .88 * background)
    out = patch.copy()
    out[erase != 0] = repair[erase != 0]
    meta["removed_px"] = cv2.countNonZero(erase)
    if normalize and color == "orange":
        meta["normalized_px"] = _blue_copy(out, hsv, masks, view, meta["left_color"] == "orange")
    meta["changed_px"] = int(np.count_nonzero(np.any(out != patch, axis=2)))
    return out
