"""Motion Stitched using CV: the whole rope-climb pipeline in one file.

Turns the 12 photos of one rope climb into a single picture of the room with
every step of the climb on its own rope, side by side.

    Step 1   Line the photos up      Small camera movements are corrected so all 12 photos match exactly.
    Step 2   Make an empty room      The climber is removed to get a clean background of the gym.
    Step 3   Cut out the climber     AI models (Mask R-CNN, and DeepLabV3 for steps 11-12) trace the body's outline.
    Step 4   Place each climber      Each cut-out goes on its own rope, side by side, at its real height and size.
    Step 5   Fix the ropes           Each rope is joined and evened out so it looks like one continuous real rope.
    Step 6   Blend the edges         The edges are softened so each climber sits naturally in the room.
    Step 7   Zoom the feet           The feet at steps 4-10 are enlarged in place so the foot lock is easy to see.
    Step 8   Make a large version    The picture is enlarged 3x and sharpened for printing.
    Step 9   Add the skeleton        An AI model (Keypoint R-CNN) finds the joints; knee and hip angles are measured.

This is a short, standalone version of the rope-climb-gallery project's
pipeline (composite.py, cnn_masks.py, deeplab_masks.py, make_3x.py and
pose_overlay.py). It keeps each step's main method and the approved
settings, but leaves out the many small per-photo touch-ups made there
between these steps, so its picture is close to, but not identical to,
that project's final image.

Photos: the folder in IMAGE_DIR (set the IMAGE_DIR environment variable to
use another); files are found by their leading step number (1_..., 2_...).

Usage:  .venv/bin/python motion_stitched.py
Output: output/
"""

import os
import re
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from torchvision.models.detection import (
    KeypointRCNN_ResNet50_FPN_Weights,
    MaskRCNN_ResNet50_FPN_V2_Weights,
    keypointrcnn_resnet50_fpn,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights, deeplabv3_resnet101

register_heif_opener()

# ---------------------------------------------------------------------------
# Settings (the values approved in composite.py)
# ---------------------------------------------------------------------------

IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "/Users/divyanair/Downloads/CoachPhilRopeClimb/RopeClimbStepsSorted"))
OUT = Path(__file__).parent / "output"

PHOTOS = list(range(1, 13))     # all 12 photos (photo 1: standing beside the rope)
CLIMBERS = list(range(2, 13))   # the steps shown in the final picture
WORK_WIDTH = 1500               # photos are resized to this width while working
EDGE = 15                       # border left black by the alignment, cropped at the end

# Step 2: empty room
CLEAN_TOP_ROW = 1000            # above this row the room comes from photo 1 (nobody's hands up there)
BACKGROUND_ROPE_X = (780, 806)  # columns of photo 1's rope while it hangs straight
BACKGROUND_ROPE_END = 1660      # row where that rope reaches the floor
WALL_OBJECTS = [((1458, 1075, 1506, 1308), -80), ((1200, 1125, 1264, 1338), 100)]  # (box, dx): painted out
ROOM_WIDEN = 2500               # columns added on the right to fit 11 climbers
WIDEN_STRIP = (1230, 1485)      # plain wall repeated to widen the room
ROOM_OBJECTS = [((2668, 495, 2705, 1110), -42), ((2748, 495, 2772, 1110), 28)]  # in the widened part

# Step 3: cut out
DIFF_THRESHOLD = 20             # how different (0-255) from the empty room a pixel must be to be climber
DEEPLAB_STEPS = {11, 12}        # outlined by DeepLabV3 instead of Mask R-CNN
SKIN = ((0, 40, 70), (25, 180, 255))  # HSV range of skin

# Step 4: place
ROPE_X = {2: 260, 3: 560, 4: 905, 5: 1310, 6: 1625, 7: 1995, 8: 2335, 9: 2675, 10: 3015, 11: 3355, 12: 3695}
LIFT = {2: 0, 3: 0, 4: 0, 5: 0, 6: 84, 7: 115, 8: 104, 9: 115, 10: 251, 11: 197, 12: 67}
SCALE = 1.15                    # every climber drawn this much bigger, around their feet
TRIM_BELOW = {3: 1430, 4: 1270, 5: 1215, 6: 1235, 7: 1262, 8: 1258, 9: 1268, 10: 1405, 11: 1450, 12: 1568}

# Step 5: ropes
ROPE_FLOOR_ROW = 1640           # row where photo 1's rope reaches the floor and curves
ROPE_FLOOR_RIGHT = 792          # ...the curve stays left of this column
ROPE_GRIP = 15                  # the new rope reaches this many rows into the hands
ROPE_TUCK = 40                  # the rope below the feet starts this far up, under the climber's own rope
ROPE_SATURATION = 0.6           # how much colour the new rope keeps

# Step 6: blend / frame
FRAME = (120, 190, 3850, 1750)  # final crop (left, top, right, bottom)

# Step 7: feet zoom  {step: (zoom centre, zoom radius, rope highlight centre, highlight radii)}
FEET_ZOOM = {
    4: ((638, 798), 70, (650, 800), (60, 90)),
    5: ((1032, 792), 115, (1045, 800), (75, 110)),
    6: ((1478, 783), 115, (1460, 800), (70, 100)),
    7: ((1835, 795), 110, (1835, 800), (60, 75)),
    8: ((2100, 790), 110, (2075, 785), (75, 60)),
    9: ((2427, 796), 105, (2427, 800), (60, 70)),
    10: ((2661, 780), 110, (2661, 785), (80, 70)),
}
FEET_MAG = 1.8                  # how much bigger the feet are at the centre of each zoom

# Step 9: skeleton (COCO joints: 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees, 15/16 ankles)
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def find_step(step):
    """The photo whose filename starts with this step number."""
    for p in IMAGE_DIR.iterdir():
        m = re.match(r"(\d+)", p.name)
        if m and int(m.group(1)) == step:
            return p
    raise FileNotFoundError(f"No image for step {step} in {IMAGE_DIR}")


def load_full(step):
    """A photo, upright, at full resolution (BGR)."""
    with Image.open(find_step(step)) as img:
        return cv2.cvtColor(np.array(ImageOps.exif_transpose(img).convert("RGB")), cv2.COLOR_RGB2BGR)


def load(step):
    """A photo resized to WORK_WIDTH."""
    photo = load_full(step)
    h, w = photo.shape[:2]
    return cv2.resize(photo, (WORK_WIDTH, round(h * WORK_WIDTH / w)), interpolation=cv2.INTER_AREA)


def shift_x(image, dx):
    """Move an image right by dx pixels."""
    h, w = image.shape[:2]
    return cv2.warpAffine(np.ascontiguousarray(image), np.float32([[1, 0, dx], [0, 1, 0]]), (w, h))


def match_brightness(photo, reference):
    """Even out the phone's exposure changes between shots."""
    gain = np.median(reference, axis=(0, 1)) / np.median(photo, axis=(0, 1))
    return np.clip(photo * gain, 0, 255).astype(np.uint8)


def largest_piece(mask):
    """Keep only the largest connected white shape."""
    count, pieces, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return mask
    return np.where(pieces == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)


def difference_mask(photo, background):
    """The climber (with their rope): pixels clearly different from the empty room."""
    diff = cv2.absdiff(cv2.GaussianBlur(photo, (11, 11), 0), cv2.GaussianBlur(background, (11, 11), 0)).max(axis=2)
    mask = (diff > DIFF_THRESHOLD).astype(np.uint8) * 255
    mask[:EDGE], mask[-EDGE:], mask[:, :EDGE], mask[:, -EDGE:] = 0, 0, 0, 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    return largest_piece(mask)


def rope_column(mask):
    """Column of the rope above the climber's hands (the top of the cut-out)."""
    top = np.nonzero(mask.any(axis=1))[0].min()
    return float(np.median(np.nonzero(mask[top + 20 : top + 120])[1]))


def hands_top(photo, mask):
    """First row with skin on the rope: the top of the hands."""
    x = round(rope_column(mask))
    skin = (cv2.inRange(cv2.cvtColor(photo, cv2.COLOR_BGR2HSV), *SKIN) > 0) & (mask > 0)
    skin[:, : x - 15] = skin[:, x + 15 :] = False
    return int(np.argmax(np.count_nonzero(skin, axis=1) >= 10))


def light_rope(photo, background, mask):
    """The climber's own rope inside their cut-out: light, colourless, and different from the wall."""
    hsv = cv2.cvtColor(photo, cv2.COLOR_BGR2HSV)
    differs = np.abs(photo.astype(np.int16) - background.astype(np.int16)).max(axis=2) > 35
    rope = ((mask > 0) & (hsv[..., 1] < 60) & (hsv[..., 2] > 120) & differs).astype(np.uint8)
    rope = cv2.morphologyEx(rope, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(rope, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) & (mask > 0)


def matte(image, background, core, width=6, min_contrast=25):
    """Difference matting: how see-through each edge pixel is (alpha) and its colour without the old wall.

    An edge pixel mixes climber (F) and wall (B): image = a*F + (1-a)*B. B is the
    empty room, F the average colour of the solid core nearby, so a is how far
    the pixel has moved from B towards F. Paste with: foreground + (1-a) * new room.
    """
    image, background = image.astype(np.float32), background.astype(np.float32)
    core = (core > 0).astype(np.float32)
    ring = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1,) * 2)) - core
    size = (4 * width + 1,) * 2
    fore = cv2.blur(image * core[..., None], size) / np.maximum(cv2.blur(core, size), 1e-6)[..., None]
    towards = fore - background
    alpha = np.sum((image - background) * towards, axis=2) / np.maximum(np.sum(towards ** 2, axis=2), 1e-6)
    alpha = np.maximum(np.clip(alpha, 0, 1) * ring * (np.abs(towards).max(axis=2) >= min_contrast), core)
    foreground = np.clip(image - (1 - alpha[..., None]) * background, 0, alpha[..., None] * 255) * (alpha[..., None] > 0)
    return alpha, foreground


def cover_rope(room):
    """Paint out photo 1's rope with a copy of the wall just left of it."""
    cover = np.zeros(room.shape[:2], np.float32)
    cover[:BACKGROUND_ROPE_END, BACKGROUND_ROPE_X[0] - 4 : BACKGROUND_ROPE_X[1] + 4] = 1
    cover = cv2.GaussianBlur(cover, (9, 9), 0)[..., None]
    room = room.astype(np.float32)
    return (cover * shift_x(room, BACKGROUND_ROPE_X[1] - BACKGROUND_ROPE_X[0] + 12) + (1 - cover) * room).astype(np.uint8)


def remove_objects(room, objects):
    """Cover each (box, dx) with the bare wall dx columns beside it."""
    room = room.astype(np.float32)
    for (x0, y0, x1, y1), dx in objects:
        cover = np.zeros(room.shape[:2], np.float32)
        cover[y0:y1, x0:x1] = 1
        cover = cv2.GaussianBlur(cover, (9, 9), 0)[..., None]
        room = cover * shift_x(room, -dx) + (1 - cover) * room
    return room.astype(np.uint8)


# ---------------------------------------------------------------------------
# Step 1: Line the photos up
# ---------------------------------------------------------------------------

def step1_line_up(photos):
    """Warp every photo so its background lines up exactly with photo 1.

    ORB finds distinctive points (corners, edges) in both photos; they are
    matched, and RANSAC finds the one perspective transform (homography) most
    matches agree on, ignoring points on the climber, who moves.
    Returns ({step: aligned photo}, {step: homography}).
    """
    orb = cv2.ORB_create(5000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    reference = photos[1]
    kp_ref, desc_ref = orb.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)
    aligned, homographies = {1: reference}, {1: np.eye(3)}
    for step in PHOTOS[1:]:
        kp, desc = orb.detectAndCompute(cv2.cvtColor(photos[step], cv2.COLOR_BGR2GRAY), None)
        matches = sorted(matcher.match(desc, desc_ref), key=lambda m: m.distance)[:500]
        src = np.float32([kp[m.queryIdx].pt for m in matches])
        dst = np.float32([kp_ref[m.trainIdx].pt for m in matches])
        homographies[step], _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        aligned[step] = cv2.warpPerspective(photos[step], homographies[step], reference.shape[1::-1])
    return aligned, homographies


# ---------------------------------------------------------------------------
# Step 2: Make an empty room
# ---------------------------------------------------------------------------

def step2_empty_room(aligned):
    """A clean picture of the gym with nobody in it, widened to fit 11 climbers.

    1. Median of every pixel across all 12 photos: the climber is somewhere
       different in each one, so most photos agree on the wall behind.
    2. Above CLEAN_TOP_ROW, use photo 1 (the hands are up there in most photos).
    3. Remove the faint ghost of the climber: take the median again, this time
       only over the photos where that pixel is not covered by the climber.
    4. Left of the rope, use photo 1 directly (the climber stands right of it).
    5. Paint out photo 1's rope and the objects on the wall, and widen the room
       to the right by repeating a strip of plain wall.
    Returns (background at photo size, with photo 1's rope; the empty widened room).
    """
    matched = {s: match_brightness(p, aligned[1]) for s, p in aligned.items()}
    background = np.median(np.stack(list(matched.values())), axis=0).astype(np.uint8)
    rows = np.arange(background.shape[0])
    top = np.clip((CLEAN_TOP_ROW - rows) / 50, 0, 1)[:, None, None]
    background = (top * matched[1] + (1 - top) * background).astype(np.uint8)

    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    hidden = {s: cv2.dilate(difference_mask(p, background), grow) > 0 for s, p in matched.items()}
    ys, xs = np.nonzero(np.logical_or.reduce(list(hidden.values())))
    box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    stack = np.stack([np.where(hidden[s][box][..., None], np.nan, matched[s][box].astype(np.float32)) for s in matched])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(stack, axis=0)
    background[box] = np.where(np.isnan(median), background[box], median).astype(np.uint8)
    left = np.zeros(background.shape[:2], np.float32)
    left[: ROPE_FLOOR_ROW - 40, : BACKGROUND_ROPE_X[0] - 4] = 1
    left = cv2.GaussianBlur(left, (31, 31), 0)[..., None]
    background = (left * matched[1] + (1 - left) * background).astype(np.uint8)

    room = remove_objects(background, WALL_OBJECTS)
    strip, pieces, flip = room[:, WIDEN_STRIP[0] : WIDEN_STRIP[1]], [room[:, : WIDEN_STRIP[1]]], True
    while sum(p.shape[1] for p in pieces) < room.shape[1] + ROOM_WIDEN:
        pieces.append(strip[:, ::-1] if flip else strip)  # flipped every other time, so there is no seam
        flip = not flip
    room = np.hstack(pieces)[:, : room.shape[1] + ROOM_WIDEN]
    room = cover_rope(remove_objects(room, ROOM_OBJECTS))
    return background, room


# ---------------------------------------------------------------------------
# Step 3: Cut out the climber
# ---------------------------------------------------------------------------

def mask_rcnn_person(model, photo):
    """Mask R-CNN: the largest confidently found person (255 = person)."""
    tensor = torch.from_numpy(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        found = model([tensor])[0]
    people = [i for i in range(len(found["labels"])) if found["labels"][i] == 1 and found["scores"][i] > 0.5]
    best = max(people, key=lambda i: float((found["masks"][i, 0] > 0.5).sum()))
    return ((found["masks"][best, 0].numpy() > 0.5) * 255).astype(np.uint8)


def deeplab_person(model, photo, rough):
    """DeepLabV3: a finer, pixel-by-pixel person outline, snapped to the photo's edges by a guided filter.

    Only the piece overlapping Mask R-CNN's person (`rough`) is kept.
    """
    ys, xs = np.nonzero(rough)
    y0, y1 = max(ys.min() - 60, 0), min(ys.max() + 60, photo.shape[0])
    x0, x1 = max(xs.min() - 60, 0), min(xs.max() + 60, photo.shape[1])
    crop = photo[y0:y1, x0:x1]
    rgb = (cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    with torch.no_grad():
        out = model(torch.from_numpy(rgb.astype(np.float32)).permute(2, 0, 1)[None])["out"]
    person = out.softmax(1)[0, 15].numpy()  # class 15 = person
    _, pieces = cv2.connectedComponents((person > 0.5).astype(np.uint8))
    keep = max(range(1, pieces.max() + 1), key=lambda k: int(((rough[y0:y1, x0:x1] > 0) & (pieces == k)).sum()))
    person *= cv2.dilate((pieces == keep).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    # guided filter (He et al.): smooth the outline but keep the photo's edges
    r, eps = 3, 1e-4
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    image, src = crop.astype(np.float32) / 255, person.astype(np.float32)
    mean_i, mean_p = box(image), box(src)
    cov = box(image * src[..., None]) - mean_i * mean_p[..., None]
    var = np.empty(image.shape[:2] + (3, 3), np.float32)
    for i in range(3):
        for j in range(3):
            var[..., i, j] = box(image[..., i] * image[..., j]) - mean_i[..., i] * mean_i[..., j]
    a = np.linalg.solve(var + eps * np.eye(3, dtype=np.float32), cov[..., None])[..., 0]
    alpha = np.clip((box(a) * image).sum(axis=2) + box(mean_p - (a * mean_i).sum(axis=2)), 0, 1)
    alpha = np.clip((alpha - 0.3) / 0.4, 0, 1)
    mask = np.zeros(photo.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = (alpha > 0.5) * 255
    return mask


def remove_wall(mask, step, matched):
    """Drop wall that the comparison with the empty room picked up by mistake.

    The climber is somewhere different in every photo, so a climber pixel
    rarely matches other photos, while a wall pixel matches several. Bright
    orange is the wall stripe (the climber wears no orange).
    """
    blurred = {s: cv2.GaussianBlur(img, (11, 11), 0).astype(np.int16) for s, img in matched.items()}
    matches = sum((np.abs(blurred[step] - blurred[o]).max(axis=2) < 15).astype(np.uint8) for o in blurred if o != step)
    wall = cv2.morphologyEx((matches >= 3).astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    orange = cv2.inRange(cv2.cvtColor(matched[step], cv2.COLOR_BGR2HSV), (3, 150, 150), (22, 255, 255))
    wall |= cv2.dilate(orange, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask & ~wall, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return out


def step3_cut_out(aligned, matched, background):
    """Outline the climber in each photo.

    The AI model outlines the body from its shape, so dark clothes on the dark
    wall come out whole. It doesn't know the rope belongs to the climb, so the
    climber's own rope (light pixels that differ from the empty room) is added
    back, and above the hands (fingers on the rope) the outline found by
    comparing with the empty room is kept.
    Returns ({step: mask}, {step: mask from comparing with the empty room}).
    """
    rcnn = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).eval()
    deeplab = deeplabv3_resnet101(weights=DeepLabV3_ResNet101_Weights.DEFAULT).eval()
    masks, compared = {}, {}
    for step in CLIMBERS:
        photo = matched[step]
        compared[step] = remove_wall(difference_mask(photo, background), step, matched)
        body = mask_rcnn_person(rcnn, aligned[step])
        if step in DEEPLAB_STEPS:
            body = deeplab_person(deeplab, aligned[step], body)
        body = body > 0
        top = np.nonzero(compared[step].any(axis=1))[0].min()
        keep_above = max(hands_top(photo, compared[step]) + 40, top + 130)
        body[:keep_above] = compared[step][:keep_above] > 0
        joined = (body | (light_rope(photo, background, compared[step]) > 0)).astype(np.uint8) * 255
        masks[step] = largest_piece(joined)
        masks[step][:keep_above] = compared[step][:keep_above]
        print(f"  step {step}: outlined by {'DeepLabV3' if step in DEEPLAB_STEPS else 'Mask R-CNN'}")
    return masks, compared


# ---------------------------------------------------------------------------
# Step 4: Place each climber
# ---------------------------------------------------------------------------

def step4_place(room, matched, background, masks, compared):
    """Put each climber on their own rope (ROPE_X), at their photographed height (plus LIFT), SCALE bigger.

    One transform per climber: enlarge around the feet (so they stay put), lift,
    then slide sideways so the rope above their hands lands on ROPE_X. The empty
    room behind them in their photo moves along too, for step 6's matting.
    Returns ({step: (photo, mask, room behind)}, {step: 2x3 transform}).
    """
    h, w = room.shape[:2]
    behind = cover_rope(background)  # (in the climbers' photos, that rope is in their hands)
    placed, transforms = {}, {}
    for step in CLIMBERS:
        mask, anchor = masks[step].copy(), compared[step].copy()
        if step in TRIM_BELOW:  # the climber's own rope below their feet is replaced in step 5
            mask[TRIM_BELOW[step]:] = anchor[TRIM_BELOW[step]:] = 0
        ys, xs = np.nonzero(anchor)
        feet_x, feet_y = np.median(xs[ys == ys.max()]), ys.max()
        A = np.float32([[SCALE, 0, feet_x * (1 - SCALE)], [0, SCALE, feet_y * (1 - SCALE) - LIFT[step]]])
        A[0, 2] += ROPE_X[step] - rope_column(cv2.warpAffine(mask, A, (w, h)))
        transforms[step] = A
        placed[step] = tuple(cv2.warpAffine(img, A, (w, h)) for img in (matched[step], mask, behind))
    return placed, transforms


# ---------------------------------------------------------------------------
# Step 5: Fix the ropes
# ---------------------------------------------------------------------------

def cut_out_rope(photo1, background):
    """Photo 1's whole rope, from the ceiling to its end on the floor, matted against the wall behind it."""
    height, width = photo1.shape[:2]
    left, right = BACKGROUND_ROPE_X[0] - 8, BACKGROUND_ROPE_X[1] + 8
    hanging = ROPE_FLOOR_ROW + 20
    # what is behind the rope: on each row, a straight line between the wall either side
    behind = background.astype(np.float32)
    lw, rw = photo1[:hanging, left - 6 : left].mean(axis=1), photo1[:hanging, right : right + 6].mean(axis=1)
    t = np.linspace(0, 1, right - left)[None, :, None]
    behind[:hanging, left:right] = (1 - t) * lw[:, None] + t * rw[:, None]
    differs = np.abs(photo1.astype(np.float32) - behind).max(axis=2) > 35
    # hanging part: on each row, from the first to the last pixel that differs from the wall
    spans, span = np.zeros((hanging, 2)), (0, 0)
    for row in range(hanging):
        cols = np.nonzero(differs[row, left:right])[0]
        if len(cols):
            span = (left + cols.min(), left + cols.max() + 1)
        spans[row] = span
    widths = spans[:, 1] - spans[:, 0]
    good = widths <= np.median(widths) + 4  # wider rows picked up the rig's bars: fill from the rows around
    rows = np.arange(hanging)
    for e in range(2):
        spans[~good, e] = np.interp(rows[~good], rows[good], spans[good, e])
    rope = np.zeros((height, width), np.uint8)
    for row, (a, b) in enumerate(spans.round().astype(int)):
        rope[row, a:b] = 255
    # the end on the floor: bright pixels that differ from the empty floor, joined to the hanging part
    floor = np.zeros_like(rope)
    bright = cv2.cvtColor(photo1, cv2.COLOR_BGR2GRAY) > 175
    floor[ROPE_FLOOR_ROW:, :ROPE_FLOOR_RIGHT] = 255 * (differs & bright)[ROPE_FLOOR_ROW:, :ROPE_FLOOR_RIGHT]
    floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    _, labels = cv2.connectedComponents(rope | floor)
    rope |= (labels == labels[ROPE_FLOOR_ROW, sum(BACKGROUND_ROPE_X) // 2]).astype(np.uint8) * 255
    alpha, colour = matte(photo1, behind, rope)
    grey = colour @ np.array([0.114, 0.587, 0.299], np.float32)
    return alpha, grey[..., None] + ROPE_SATURATION * (colour - grey[..., None])  # less colour cast


def paint_rope(room, rope, alpha, rows, from_x, to_x):
    """Paint rows `rows` of the cut-out rope into the room, moved from column from_x to to_x."""
    rope, alpha = rope.copy(), alpha.copy()
    rope[: rows[0]] = rope[rows[1] :] = 0
    alpha[: rows[0]] = alpha[rows[1] :] = 0
    rope, alpha = shift_x(rope, to_x - from_x), shift_x(alpha, to_x - from_x)
    return rope + (1 - alpha[..., None]) * room


def rope_colour(rope, alpha, rows, x):
    """(mean, spread) of the solid rope's colour in these rows, near column x."""
    plain = rope / np.maximum(alpha, 1e-3)[..., None]
    cols = slice(round(x) - 4, round(x) + 5)
    solid = alpha[rows, cols] > 0.9
    pixels = plain[rows, cols][solid]
    return pixels.mean(axis=0), pixels.std(axis=0)


def tail_column(photo, mask, bottom):
    """Column of the climber's own rope where it was cut below the feet (the brightest column there)."""
    rows = slice(bottom - 10, bottom + 1)
    cols = np.nonzero(mask[rows].any(axis=0))[0]
    gray = cv2.cvtColor(photo[rows], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray[mask[rows] == 0] = 0
    profile = cv2.blur(gray.mean(axis=0)[cols.min() : cols.max() + 1][None, :], (15, 1))[0]
    return cols.min() + float(np.argmax(profile))


def step5_ropes(room, photo1, background, placed):
    """Give every climber one continuous rope of the same look.

    Each climber's own rope was photographed at a different height, so its
    thickness wouldn't match where they now hang. Instead, photo 1's rope
    (nobody on it) is cut out and copied onto every ROPE_X:
      - above the hands: from the ceiling into the grip (the climber's own
        rope above the hands is removed from their cut-out);
      - below a lifted climber's feet: from where their own rope leaves the
        feet down to the floor, mirrored so its end curves away from the
        climber standing there, and its colour matched to the rope above.
    """
    height, width = room.shape[:2]
    alpha, rope = cut_out_rope(photo1, background)
    alpha, rope = np.pad(alpha, ((0, 0), (0, width - alpha.shape[1]))), np.pad(rope, ((0, 0), (0, width - rope.shape[1]), (0, 0)))
    template_x = sum(BACKGROUND_ROPE_X) / 2
    target = rope_colour(rope, alpha, slice(300, 1100), template_x)
    flip_rope, flip_alpha, flip_x = rope[:, ::-1], alpha[:, ::-1], width - 1 - template_x
    room = room.astype(np.float32)
    for step in CLIMBERS:
        photo, mask, behind = placed[step]
        mask = mask.copy()
        hand_top = hands_top(photo, mask)
        # remove their own rope above the hands (and any white of it leaning outside that band)
        mask[:hand_top, ROPE_X[step] - 12 : ROPE_X[step] + 13] = 0
        white = cv2.inRange(cv2.cvtColor(photo[:hand_top], cv2.COLOR_BGR2HSV), (0, 0, 170), (180, 40, 255)) > 0
        mask[:hand_top][white] = 0
        mask = largest_piece(mask)
        room = paint_rope(room, rope, alpha, (0, hand_top + ROPE_GRIP), template_x, ROPE_X[step])
        if step in TRIM_BELOW:
            bottom = np.nonzero(mask.any(axis=1))[0].max()
            x = tail_column(photo, mask, bottom)
            mean, spread = rope_colour(flip_rope, flip_alpha, slice(bottom + 10, min(bottom + 310, BACKGROUND_ROPE_END - 100)), flip_x)
            scale = np.clip(target[1] / spread, 0.6, 1.4)
            offset = target[0] - scale * mean
            tail = np.clip(flip_rope * scale + flip_alpha[..., None] * offset, 50 * flip_alpha[..., None], 255 * flip_alpha[..., None])
            room = paint_rope(room, tail, flip_alpha, (bottom - ROPE_TUCK, height), flip_x, x)
        placed[step] = (photo, mask, behind)
    return np.clip(room, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Step 6: Blend the edges
# ---------------------------------------------------------------------------

def step6_blend(room, placed):
    """Paste each climber into the room with soft, clean edges, then crop to the frame.

    Matting (see matte) works out how see-through each edge pixel is and takes
    out the wall it was photographed against, so no light or dark ring comes
    along. Where a lifted climber's own rope was cut below the feet, it fades
    out over the new rope tucked under it, so the join doesn't show. Pasting in
    step order puts each climber in front of the previous one's rope.
    Returns (final picture, {step: the climber's opacity in it}).
    """
    result = room.astype(np.float32)
    inset = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    alphas = {}
    for step in CLIMBERS:
        photo, mask, behind = placed[step]
        alpha, foreground = matte(photo, behind, cv2.erode(mask, inset))
        if step in TRIM_BELOW:
            bottom = np.nonzero(mask.any(axis=1))[0].max()
            x = round(tail_column(photo, mask, bottom))
            fade = np.ones(alpha.shape, np.float32)
            fade[bottom - ROPE_TUCK : bottom + 1, x - 14 : x + 15] = np.linspace(1, 0, ROPE_TUCK + 1)[:, None]
            fade[bottom + 1 :, x - 14 : x + 15] = 0
            alpha, foreground = alpha * fade, foreground * fade[..., None]
        result = foreground + (1 - alpha[..., None]) * result
        alphas[step] = alpha
    left, top, right, bottom = FRAME
    crop = (slice(EDGE + top, EDGE + bottom), slice(EDGE + left, EDGE + right))
    return np.clip(result, 0, 255).astype(np.uint8)[crop], {s: a[crop] for s, a in alphas.items()}


# ---------------------------------------------------------------------------
# Step 7: Zoom the feet
# ---------------------------------------------------------------------------

def highlight_rope(image, room, centre, radii):
    """Make the rope inside an ellipse brighter, crisper and whiter (light, colourless pixels that aren't wall)."""
    region = np.zeros(image.shape[:2], np.uint8)
    cv2.ellipse(region, centre, radii, 0, 0, 360, 255, -1)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    differs = np.abs(image.astype(np.int16) - room.astype(np.int16)).max(axis=2) > 30
    rope = ((hsv[..., 1] < 60) & (hsv[..., 2] > 120) & differs & (region > 0)).astype(np.uint8) * 255
    rope = cv2.morphologyEx(rope, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    rope = cv2.GaussianBlur(rope.astype(np.float32) / 255, (5, 5), 0)[..., None]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[..., 0] + 1.2 * (lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), 2))  # sharpen
    lab[..., 0] = 1.15 * lightness + 10                                                    # brighten
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 0.3                                         # whiten
    white = cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    return (rope * white + (1 - rope) * image).astype(np.uint8)


def step7_zoom_feet(final, room, alphas, transforms, homographies):
    """Enlarge the feet at steps 4-10 in place (FEET_MAG at the centre, fading to 1x at the edge), then highlight the rope.

    Enlarging the finished picture would make the feet soft, so on the climber
    the zoom reads from their full-resolution photo instead: each final pixel
    is traced back through the crop, the placement (step 4) and the alignment
    (step 1). Its colours are matched to the composite there.
    """
    left, top = FRAME[:2]
    to_room = np.array([[1, 0, EDGE + left], [0, 1, EDGE + top], [0, 0, 1]], np.float64)
    result = final.copy()
    for step, (centre, radius, hl_centre, hl_radii) in FEET_ZOOM.items():
        # where each zoomed pixel reads from: 1/FEET_MAG of the way out at the centre, unchanged at the edge
        ys, xs = np.mgrid[centre[1] - radius : centre[1] + radius + 1, centre[0] - radius : centre[0] + radius + 1].astype(np.float32)
        dx, dy = xs - centre[0], ys - centre[1]
        f = 1 - (1 - 1 / FEET_MAG) * np.clip(1 - (dx ** 2 + dy ** 2) / radius ** 2, 0, 1) ** 2
        src_x, src_y = centre[0] + dx * f, centre[1] + dy * f
        soft = cv2.remap(final, src_x, src_y, cv2.INTER_CUBIC).astype(np.float32)
        weight = cv2.remap(alphas[step], src_x, src_y, cv2.INTER_LINEAR)[..., None]

        full = load_full(step)
        unplace = np.vstack([cv2.invertAffineTransform(transforms[step]), [0, 0, 1]])
        to_full = np.diag([full.shape[1] / WORK_WIDTH] * 2 + [1])
        to_photo = to_full @ np.linalg.inv(homographies[step]) @ unplace @ to_room
        p = np.stack([src_x, src_y, np.ones_like(src_x)], axis=-1) @ to_photo.T
        sharp = cv2.remap(full, (p[..., 0] / p[..., 2]).astype(np.float32), (p[..., 1] / p[..., 2]).astype(np.float32),
                          cv2.INTER_CUBIC).astype(np.float32)
        on = weight[..., 0] > 0.9
        for c in range(3):
            gain, offset = np.polyfit(sharp[..., c][on], soft[..., c][on], 1)
            sharp[..., c] = gain * sharp[..., c] + offset
        result[centre[1] - radius : centre[1] + radius + 1, centre[0] - radius : centre[0] + radius + 1] = (
            weight * sharp + (1 - weight) * soft).clip(0, 255).astype(np.uint8)
        result = highlight_rope(result, room, hl_centre, tuple(round(r * 1.2) for r in hl_radii))
        print(f"  step {step}: feet enlarged {FEET_MAG}x")
    return result


# ---------------------------------------------------------------------------
# Step 8: Make a large version
# ---------------------------------------------------------------------------

def step8_large(final):
    """3x bigger for printing: remove JPEG grain, enlarge (Lanczos), then sharpen only real edges."""
    clean = cv2.fastNlMeansDenoisingColored(final, None, 4, 4, 7, 21)
    big = cv2.resize(clean, None, fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    blurred = cv2.GaussianBlur(big, (0, 0), 2.0)
    gray = cv2.cvtColor(big.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    edges = cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.5), cv2.CV_32F)), (0, 0), 2)
    weight = np.clip(edges / 12, 0, 1)[..., None]  # flat areas such as skin stay smooth
    return (big + 0.6 * weight * (big - blurred)).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Step 9: Add the skeleton
# ---------------------------------------------------------------------------

def angle(a, b, c):
    """Angle at joint b (degrees; 180 = straight)."""
    u, v = np.subtract(a, b), np.subtract(c, b)
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6), -1, 1))))


def label(image, lines, anchor):
    """White text on a dark panel, centred above `anchor`."""
    font, size, thick = cv2.FONT_HERSHEY_DUPLEX, 0.8, 2
    w = max(cv2.getTextSize(t, font, size, thick)[0][0] for t in lines) + 20
    h = 30 * len(lines) + 10
    x = int(np.clip(anchor[0] - w // 2, 5, image.shape[1] - w - 5))
    y = int(np.clip(anchor[1] - h - 15, 5, image.shape[0] - h - 5))
    image[y : y + h, x : x + w] = (image[y : y + h, x : x + w] * 0.35).astype(np.uint8)
    for k, t in enumerate(lines):
        cv2.putText(image, t, (x + 10, y + 30 * (k + 1) - 2), font, size, (255, 255, 255), thick, cv2.LINE_AA)


def step9_skeleton(final, aligned, transforms):
    """Find each climber's joints in their own photo (Keypoint R-CNN), move them to where the climber
    now is (step 4's transform, then the crop), draw the skeleton, and write the knee and hip angles."""
    model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).eval()
    out = final.copy()
    left, top = FRAME[:2]
    for step in CLIMBERS:
        tensor = torch.from_numpy(cv2.cvtColor(aligned[step], cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            found = model([tensor])[0]
        if not len(found["scores"]) or found["scores"][0] < 0.5:
            print(f"  step {step}: no pose found")
            continue
        joints = found["keypoints"][0][:, :2].numpy()
        points = joints @ transforms[step][:, :2].T + transforms[step][:, 2] - [EDGE + left, EDGE + top]
        scores = found["keypoints_scores"][0].numpy()
        seen = scores > 1.0
        for a, b in BONES:
            if seen[a] and seen[b]:
                cv2.line(out, tuple(np.int32(points[a])), tuple(np.int32(points[b])), (0, 255, 255), 3, cv2.LINE_AA)
        for i in range(5, 17):
            if seen[i]:
                cv2.circle(out, tuple(np.int32(points[i])), 6, (0, 0, 255), -1, cv2.LINE_AA)
        notes = []
        for name, joint in {"knee": (11, 13, 15), "hip": (5, 11, 13)}.items():
            sides = [s for s in (joint, tuple(j + 1 for j in joint)) if seen[list(s)].all()]
            if sides:  # the side the model is more sure of
                best = max(sides, key=lambda s: scores[list(s)].sum())
                notes.append(f"{name} {angle(*points[list(best)]):.0f}")
        head = points[seen][np.argmin(points[seen][:, 1])] if seen.any() else (ROPE_X[step] - left, 60)
        label(out, [f"step {step}"] + notes, (int(head[0]), int(head[1])))
        print(f"  step {step}: " + ", ".join(notes))
    return out


# ---------------------------------------------------------------------------
# Pictures saved to show what steps 1, 3 and 4 produce
# ---------------------------------------------------------------------------

def contact_sheet(photos, columns=6, width=500):
    """All photos in one grid (6 across), each labelled with its photo number."""
    tiles = []
    for s, photo in sorted(photos.items()):
        tile = cv2.resize(photo, (width, round(photo.shape[0] * width / photo.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"photo {s}", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 5)
        cv2.putText(tile, f"photo {s}", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        tiles.append(tile)
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % columns)
    return np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])


def cutout_sheet(photos, masks, size=(450, 600)):
    """Each climber's cut-out: the photo cropped around the climber, everything outside the outline faded."""
    tiles = {}
    for s, mask in masks.items():
        photo = photos[s]
        ys, xs = np.nonzero(mask)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        h = max(ys.max() - ys.min(), (xs.max() - xs.min()) * size[1] / size[0]) * 1.15
        w = h * size[0] / size[1]
        y0, x0 = int(np.clip(cy - h / 2, 0, photo.shape[0] - h)), int(np.clip(cx - w / 2, 0, photo.shape[1] - w))
        faded = np.where(mask[..., None] > 0, photo, (photo * 0.25 + 255 * 0.75).astype(np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(faded, contours, -1, (60, 200, 60), 3)
        tiles[s] = cv2.resize(faded[y0 : y0 + int(h), x0 : x0 + int(w)], size, interpolation=cv2.INTER_AREA)
    return contact_sheet(tiles, width=size[0])


def placement_sheet(room, placed):
    """The empty room with each climber dropped on their rope spot (not yet blended), outlined and numbered."""
    sheet = room.copy()
    for step, (photo, mask, _) in placed.items():
        x = ROPE_X[step]
        for y in range(0, sheet.shape[0], 40):  # dashed line: the rope spot
            cv2.line(sheet, (x, y), (x, y + 20), (27, 100, 232), 3)
        sheet[mask > 0] = photo[mask > 0]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(sheet, contours, -1, (60, 200, 60), 4)
        for colour, thick in (((255, 255, 255), 10), ((0, 0, 0), 4)):
            cv2.putText(sheet, str(step), (x - 25, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.2, colour, thick)
    return sheet


# ---------------------------------------------------------------------------

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save = lambda name, img: cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print("Step 1: lining the photos up")
    aligned, homographies = step1_line_up({s: load(s) for s in PHOTOS})
    save("step1_aligned.jpg", contact_sheet(aligned))

    print("Step 2: making an empty room")
    background, room = step2_empty_room(aligned)
    save("step2_empty_room.jpg", room)

    print("Step 3: cutting out the climber")
    matched = {s: match_brightness(p, background) for s, p in aligned.items()}
    masks, compared = step3_cut_out(aligned, matched, background)
    save("step3_cutouts.jpg", cutout_sheet(matched, masks))

    print("Step 4: placing each climber")
    placed, transforms = step4_place(room, matched, background, masks, compared)
    save("step4_placed.jpg", placement_sheet(room, placed))

    print("Step 5: fixing the ropes")
    room_with_ropes = step5_ropes(room, matched[1], background, placed)
    save("step5_ropes.jpg", room_with_ropes)

    print("Step 6: blending the edges")
    final, alphas = step6_blend(room_with_ropes, placed)
    save("step6_blended.jpg", final)

    print("Step 7: zooming the feet")
    left, top, right, bottom = FRAME
    clean_room = room[EDGE + top : EDGE + bottom, EDGE + left : EDGE + right]
    final = step7_zoom_feet(final, clean_room, alphas, transforms, homographies)
    save("step7_final.jpg", final)

    print("Step 8: making a large version")
    cv2.imwrite(str(OUT / "step8_final_3x.jpg"), step8_large(final), [cv2.IMWRITE_JPEG_QUALITY, 95])

    print("Step 9: adding the skeleton")
    save("step9_skeleton.jpg", step9_skeleton(final, aligned, transforms))
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
