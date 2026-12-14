"""Tiled instance-segmentation inference for wormYOLO on large gut-colonization images.

Images are far larger than the model's training tile size (928 px), so we run
inference on overlapping tiles and merge worm masks that get split across tile
boundaries back into single instances.
"""

import colorsys
import warnings

import numpy as np
import cv2


def normalize_percentile(gray, low_pct=1, high_pct=99):
    """Rescale a grayscale image to 8-bit using a percentile-clipped range, not the true min/max.

    `cv2.normalize(..., cv2.NORM_MINMAX, ...)` anchors its 0-255 scale to the single darkest and
    single brightest pixel in the image -- a single dead/hot sensor pixel, a saturated bright
    speck, or (in this project's images) the shadowed rim of a microfluidic device's circular
    wells is enough to set that anchor. That compresses all the real biological content (worms,
    background) into a narrow slice of the 0-255 output, making the image look far lower-contrast
    than it actually is. Clipping to the `low_pct`/`high_pct` percentiles first (default 1st/99th)
    makes the rescale robust to that handful of extreme-outlier pixels, at the cost of clipping
    genuinely rare bright/dark real signal that happens to fall in that tail.
    """
    lo, hi = np.percentile(gray, [low_pct, high_pct])
    if hi <= lo:
        return np.zeros(gray.shape, dtype=np.uint8)
    # float32 (not float64) and in-place ops keep peak extra memory to ~1x the image size instead of
    # ~4x -- this project's raw composite images are large enough (up to ~270M px) that a naive
    # float64-with-intermediate-copies implementation can exhaust memory outright.
    out = gray.astype(np.float32)
    np.clip(out, lo, hi, out=out)
    out -= lo
    out *= (255.0 / (hi - lo))
    return out.astype(np.uint8)


def compute_tile_origins(dim, tile_size, overlap):
    """Top-left origins (along one axis) for overlapping tiles covering `dim`.

    Always includes an origin flush with the far edge so the last tile isn't
    short, which can otherwise leave a sliver of the image uncovered.
    """
    if dim <= tile_size:
        return [0]

    stride = tile_size - overlap
    origins = list(range(0, dim - tile_size, stride))
    origins.append(dim - tile_size)
    return sorted(set(origins))


def _edge_sides(bx0, by0, bx1, by1, th, tw, margin):
    """Which of a tile's four borders a tile-local bbox comes within `margin` px of.

    0.17's training-side rule (`polygon_touches_edge`, edge_margin_px=2) uses `w - 1 - margin`,
    one px tighter than the `tw - margin` used here; the two rules are meant to mirror each other,
    so the difference matters only if a margin ever has to be exact.
    """
    return {'left':  bx0 <= margin,      'top':    by0 <= margin,
            'right': bx1 >= tw - margin, 'bottom': by1 >= th - margin}


def _rescale_instance(mask, bbox, factor):
    """Downscale a bbox-cropped mask and its full-image bbox by `factor`.

    Same INTER_AREA + >127 rule and round(coord / factor) bbox math as 0.18's `downsample_mask` /
    `downsample_instances_from_mask`, so predictions downscaled here and ground truth downsampled
    there get identical treatment and their IoUs stay comparable.
    """
    x0, y0 = bbox[0], bbox[1]
    h, w = mask.shape
    dw, dh = max(1, round(w / factor)), max(1, round(h / factor))
    small = cv2.resize(mask.astype(np.uint8) * 255, (dw, dh), interpolation=cv2.INTER_AREA) > 127
    dx0, dy0 = round(x0 / factor), round(y0 / factor)
    return small, (dx0, dy0, dx0 + dw, dy0 + dh)


def detect_tiled(model, img, tile_size=928, overlap=300, conf=0.25, device='cuda', edge_tol=2, imgsz=None,
                  output_scale=None):
    """Run YOLO-seg instance segmentation over an image in overlapping tiles.

    `model.predict()` does *not* infer at the resolution of the tile you hand it -- it always
    resizes to the model's own `imgsz` (loaded from the checkpoint's saved train_args, which can be
    completely different from `tile_size`; e.g. the BBC010 checkpoint defaults to 256 regardless of
    what size tile it's given). Pass `imgsz` explicitly to make the network actually see the tile at
    (approximately) its cropped resolution instead of silently shrinking it further.

    `output_scale` (e.g. 1 / DOWNSAMPLE_FACTOR) rescales each instance's mask and bbox to a coarser
    grid *inside* the tile loop, so the full-resolution masks are freed tile by tile. That matters
    when tiling a native-resolution image: at a 4137 px tile a single worm's retina mask is several
    MB and every worm is detected in several overlapping tiles. Default None keeps native output.
    Tile geometry (`tile_origin`/`tile_shape`/`tile_bbox`) is always reported in `img`'s own
    coordinates, unscaled, so edge tests stay exact regardless of `output_scale`.

    Returns a flat list of instances, each a dict with:
        tile_id          : which tile the instance came from (fragments of the
                            same worm in different tiles will share an
                            overlapping bbox but different tile_id)
        bbox             : (x0, y0, x1, y1) in full-image pixel coordinates
        mask             : boolean mask cropped to bbox
        score            : detection confidence
        touches_tile_edge: whether the mask reaches within `edge_tol` px of its
                           originating tile's border, i.e. whether the tile
                           crop may have truncated the object
        edge_sides       : per-side form of the above, at `edge_tol`
        tile_origin      : (x0, y0) of the originating tile, in `img` coordinates
        tile_shape       : (th, tw) of the originating tile (short at the image edge)
        tile_bbox        : the instance's bbox in tile-local `img`-scale coordinates.
                           With tile_shape, this lets a caller re-derive edge contact
                           at any margin without re-running inference.
    """
    h, w = img.shape[:2]
    y_origins = compute_tile_origins(h, tile_size, overlap)
    x_origins = compute_tile_origins(w, tile_size, overlap)

    predict_kwargs = {'conf': conf, 'device': device, 'retina_masks': True, 'verbose': False}
    if imgsz is not None:
        predict_kwargs['imgsz'] = imgsz

    instances = []
    tile_id = 0
    for y0 in y_origins:
        for x0 in x_origins:
            tile = img[y0:y0 + tile_size, x0:x0 + tile_size]
            th, tw = tile.shape[:2]
            results = model.predict(tile, **predict_kwargs)[0]

            if results.masks is not None:
                masks = results.masks.data.cpu().numpy().astype(bool)
                boxes = results.boxes.xyxy.cpu().numpy()
                scores = results.boxes.conf.cpu().numpy()

                for mask, box, score in zip(masks, boxes, scores):
                    bx0, by0 = int(np.floor(box[0])), int(np.floor(box[1]))
                    bx1, by1 = int(np.ceil(box[2])), int(np.ceil(box[3]))
                    sides = _edge_sides(bx0, by0, bx1, by1, th, tw, edge_tol)
                    inst_mask = mask[by0:by1, bx0:bx1]
                    inst_bbox = (x0 + bx0, y0 + by0, x0 + bx1, y0 + by1)
                    if output_scale is not None:
                        inst_mask, inst_bbox = _rescale_instance(inst_mask, inst_bbox, 1 / output_scale)
                    instances.append({
                        'tile_id': tile_id,
                        'bbox': inst_bbox,
                        'mask': inst_mask,
                        'score': float(score),
                        'touches_tile_edge': any(sides.values()),
                        'edge_sides': sides,
                        'tile_origin': (x0, y0),
                        'tile_shape': (th, tw),
                        'tile_bbox': (bx0, by0, bx1, by1),
                    })

            tile_id += 1

    return instances


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[ri] = rj


def _mask_overlap_fraction(inst_a, inst_b):
    """Fraction of the smaller mask's area (restricted to the shared bbox
    region) that overlaps with the other mask.

    We use containment rather than IoU because two fragments of the same worm
    only share the overlap strip between tiles -- their full masks won't be
    similar in extent, but within the shared region they should coincide.
    """
    ax0, ay0, ax1, ay1 = inst_a['bbox']
    bx0, by0, bx1, by1 = inst_b['bbox']

    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix0 >= ix1 or iy0 >= iy1:
        return 0.0

    a_sub = inst_a['mask'][iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
    b_sub = inst_b['mask'][iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]

    inter = np.logical_and(a_sub, b_sub).sum()
    if inter == 0:
        return 0.0

    denom = min(a_sub.sum(), b_sub.sum())
    return inter / denom if denom > 0 else 0.0


def merge_tiled_instances(instances, overlap_frac_thresh=0.3):
    """Merge worm fragments detected in different (overlapping) tiles.

    Fragments are grouped with union-find so a worm crossing 3+ tiles is
    reassembled in one pass, not just pairwise. Each group's masks are OR'd
    together into a single mask over the group's combined bounding box.

    Mask overlap alone can't tell "the same worm continuing across a tile
    seam" apart from "two different worms that happen to touch or cross" --
    at a touching point, two distinct worms' masks genuinely do overlap. So we
    additionally require both instances to touch their own tile's edge: a
    worm fully contained within one tile is already a complete detection and
    should never be merged into another one, even if their masks overlap.
    """
    n = len(instances)
    uf = _UnionFind(n)

    for i in range(n):
        for j in range(i + 1, n):
            if instances[i]['tile_id'] == instances[j]['tile_id']:
                continue  # per-tile NMS already deduped these

            if not (instances[i]['touches_tile_edge'] and instances[j]['touches_tile_edge']):
                continue  # at least one is a complete, non-truncated detection

            ax0, ay0, ax1, ay1 = instances[i]['bbox']
            bx0, by0, bx1, by1 = instances[j]['bbox']
            if ax0 >= bx1 or bx0 >= ax1 or ay0 >= by1 or by0 >= ay1:
                continue  # bboxes don't even overlap

            if _mask_overlap_fraction(instances[i], instances[j]) >= overlap_frac_thresh:
                uf.union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)

    merged = []
    for members in groups.values():
        insts = [instances[m] for m in members]
        x0 = min(inst['bbox'][0] for inst in insts)
        y0 = min(inst['bbox'][1] for inst in insts)
        x1 = max(inst['bbox'][2] for inst in insts)
        y1 = max(inst['bbox'][3] for inst in insts)

        canvas = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for inst in insts:
            ix0, iy0, ix1, iy1 = inst['bbox']
            canvas[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] |= inst['mask']

        merged.append({
            'bbox': (x0, y0, x1, y1),
            'mask': canvas,
            'score': max(inst['score'] for inst in insts),
            'n_fragments': len(insts),
            'fragments': insts,  # per-tile masks that were OR'd together, kept for QC visualization
        })

    return merged


def segment_large_image(model, img, tile_size=928, overlap=300, conf=0.25, device='cuda',
                         overlap_frac_thresh=0.3, imgsz=None):
    """Detect + merge worm instances across a full large image in one call."""
    raw_instances = detect_tiled(model, img, tile_size=tile_size, overlap=overlap,
                                  conf=conf, device=device, imgsz=imgsz)
    return merge_tiled_instances(raw_instances, overlap_frac_thresh=overlap_frac_thresh)


def plan_whole_tiling(img_shape, tile_size, max_object_extent=None, overlap_frac=None, margin=2,
                       warn_n_tiles=500):
    """Tiling plan for the whole-object scheme, from either an overlap fraction or an object extent.

    The scheme rejects any detection touching its tile's border, so an object is only ever recovered
    from a tile that contains it with `margin` px to spare. Along an axis of length D, with tile T
    and an object spanning [a, a+L], such a tile's origin o must satisfy
    `a + L + m - T <= o <= a - m`, a window of width `T - L - 2m`. `compute_tile_origins` emits
    origins whose consecutive gaps are all exactly `stride` except the flush-to-edge one (which can
    only be shorter), and always includes both 0 and D - T, so an admissible origin exists for every
    object iff

        stride <= tile_size - max_object_extent - 2 * margin

    Since `stride = tile_size - overlap`, that rearranges to `max_object_extent <= overlap - 2 * m`:
    **the overlap band is the guarantee**. Give `overlap_frac` and the plan reports the largest
    object it covers (`guaranteed_extent`); give `max_object_extent` and it solves for the overlap
    that covers it. Objects longer than `guaranteed_extent` are not necessarily lost -- they are
    recovered whenever they happen to fall clear of a seam -- they just are not guaranteed, so their
    recall depends on where they sit. `_edge_sides` rejects at exactly `margin` (`<=`/`>=`), so the
    realized guarantee is conservative by one px.

    Objects touching the true image border are the one exception -- origins are clamped to
    [0, D - T], so no tile can clear them. `filter_whole_instances` exempts them rather than
    dropping them.

    Raises rather than returning a degenerate plan: `compute_tile_origins` does not check the sign
    of its stride, and `range(0, D - T, negative)` is empty, so a non-positive stride would
    silently collapse the grid to a single tile per axis.
    """
    if (max_object_extent is None) == (overlap_frac is None):
        raise ValueError("pass exactly one of max_object_extent or overlap_frac")

    h, w = img_shape[:2]
    if overlap_frac is not None:
        overlap = round(overlap_frac * tile_size)
    else:
        overlap = max_object_extent + 2 * margin   # one whole object wide, plus margins
    stride = tile_size - overlap
    guaranteed_extent = overlap - 2 * margin

    if stride <= 0:
        raise ValueError(
            f"tile_size={tile_size} leaves stride={stride} at overlap={overlap} "
            f"(overlap_frac={overlap_frac}, max_object_extent={max_object_extent}, margin={margin}). "
            f"Largest object this tile can ever hold is {tile_size - 2 * margin - 1} px; use a "
            f"smaller overlap, or a larger tile_size with imgsz scaled to match so objects stay at "
            f"their training pixel scale."
        )

    x_origins = compute_tile_origins(w, tile_size, overlap)
    y_origins = compute_tile_origins(h, tile_size, overlap)
    n_tiles = len(x_origins) * len(y_origins)
    if n_tiles > warn_n_tiles:
        # Tile count grows as 1/stride^2, so a modest bump in overlap gets costly fast.
        warnings.warn(f"{n_tiles} tiles at tile_size={tile_size}, stride={stride} "
                      f"(overlap={overlap}, margin={margin})", stacklevel=2)

    return {'tile_size': tile_size, 'margin': margin, 'overlap': overlap,
            'overlap_frac': overlap / tile_size, 'stride': stride,
            'guaranteed_extent': guaranteed_extent, 'max_object_extent': max_object_extent,
            'x_origins': x_origins, 'y_origins': y_origins, 'n_tiles': n_tiles,
            'img_shape': (h, w)}


def filter_whole_instances(instances, img_shape, margin=2, keep_image_edge=True, return_rejected=False):
    """Keep only detections the model saw *whole*: interior to their own tile by >= `margin` px.

    The inference-time mirror of 0.17's `polygon_touches_edge` filter, which built the
    whole-worm-only (`edge_clean`) training set the model was fine-tuned on. Rejecting truncated
    detections here asks the model for exactly the kind of object it was trained to predict, instead
    of reassembling fragments across seams the way `merge_tiled_instances` does.

    Edge contact is re-derived from each instance's stored `tile_bbox`/`tile_shape` rather than read
    off its `edge_sides`, so `margin` can be swept without re-running inference. Those keys are
    always in the coordinates of the image handed to `detect_tiled`, whatever `output_scale` was
    used, so `margin` and `img_shape` are in those coordinates too.

    A tile border that is also the image border can't be cleared by any tile, so contact there is
    exempt: those instances are kept (unless `keep_image_edge=False`) and flagged
    `touches_image_edge`.
    """
    h, w = img_shape[:2]
    kept, rejected = [], []
    for inst in instances:
        x0, y0 = inst['tile_origin']
        th, tw = inst['tile_shape']
        bx0, by0, bx1, by1 = inst['tile_bbox']
        sides = _edge_sides(bx0, by0, bx1, by1, th, tw, margin)
        is_image_border = {'left': x0 == 0, 'top': y0 == 0,
                           'right': x0 + tw >= w, 'bottom': y0 + th >= h}
        truncated = any(hit and not is_image_border[side] for side, hit in sides.items())
        inst = dict(inst, touches_image_edge=any(hit and is_image_border[side]
                                                 for side, hit in sides.items()))
        if truncated or (inst['touches_image_edge'] and not keep_image_edge):
            rejected.append(inst)
        else:
            kept.append(inst)

    return (kept, rejected) if return_rejected else kept


def instance_iou(a, b):
    """Mask IoU of two instances, each a dict with a full-image `bbox` and a bbox-cropped `mask`."""
    ax0, ay0, ax1, ay1 = a['bbox']
    bx0, by0, bx1, by1 = b['bbox']
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix0 >= ix1 or iy0 >= iy1:
        return 0.0

    a_sub = a['mask'][iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
    b_sub = b['mask'][iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
    inter = np.logical_and(a_sub, b_sub).sum(dtype=np.int64)
    if inter == 0:
        return 0.0

    union = a['mask'].sum(dtype=np.int64) + b['mask'].sum(dtype=np.int64) - inter
    return inter / union


def _as_final(inst, core_owner):
    return {
        'bbox': inst['bbox'],
        'mask': inst['mask'],
        'score': inst['score'],
        'n_detections': 1,        # how many tiles saw this object -- a free QC signal
        'tile_ids': [inst['tile_id']],
        'touches_image_edge': inst.get('touches_image_edge', False),
        'core_owner': core_owner,  # False = kept by the NMS fallback; None = NMS-only run
        'duplicates': [],          # near-identical copies suppressed by IoU, kept for QC
        'absorbed': [],            # clipped pieces of this object folded in by containment
        'n_fragments': 1,          # always whole here; present so merge-output consumers work
        # Winning copy's tile geometry, so QC can still ask how close to its tile border this
        # detection sat -- the difference between "the model saw a whole worm" and "the margin was
        # too small to notice it was cut".
        'tile_origin': inst['tile_origin'],
        'tile_shape': inst['tile_shape'],
        'tile_bbox': inst['tile_bbox'],
    }


def border_gap(inst):
    """Distance from a detection's bbox to the nearest border of its own tile, in `img` px.

    A large gap means the tile crop can't have clipped the object; a gap of a px or two means the
    detection stops right at the seam, i.e. the model was looking at a cut worm. Returns None when
    the instance carries no tile geometry.
    """
    if 'tile_bbox' not in inst:
        return None
    bx0, by0, bx1, by1 = inst['tile_bbox']
    th, tw = inst['tile_shape']
    return min(bx0, by0, tw - bx1, th - by1)


def mask_containment(a, b):
    """Intersection over the *smaller* mask's full area -- how much of one lies inside the other.

    Unlike IoU this doesn't punish a piece for being small, so a clipped fragment scores ~1 against
    a complete copy of the same object where its IoU would be only the fraction it covers.
    """
    ax0, ay0, ax1, ay1 = a['bbox']
    bx0, by0, bx1, by1 = b['bbox']
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix0 >= ix1 or iy0 >= iy1:
        return 0.0

    inter = np.logical_and(a['mask'][iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0],
                           b['mask'][iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]).sum(dtype=np.int64)
    if inter == 0:
        return 0.0

    denom = min(a['mask'].sum(dtype=np.int64), b['mask'].sum(dtype=np.int64))
    return inter / denom if denom else 0.0


def _is_clipped(inst, clipped_gap):
    gap = border_gap(inst)
    return gap is not None and gap <= clipped_gap


def _nms_into(kept, candidates, iou_thresh, core_owner=False, containment_thresh=None,
              clipped_gap=17):
    """Fold `candidates` into an existing `kept` list by IoU, and optionally by containment.

    Two different overlaps mean two different things here. Near-identical masks from adjacent tiles
    are duplicates and IoU catches them. A mask the tile crop cut in half is a *piece* of an object
    whose IoU against a complete copy is only the fraction it covers -- `containment_thresh` catches
    those instead, gated so it can only ever absorb a clipped detection into an unclipped one. That
    gate is what keeps containment safe: on its own it would also swallow a small worm lying across
    a large coiled one (containment ~1 for the small mask), but such a worm is only at risk if it is
    itself sitting against its tile's border, where it is not a valid whole-object detection anyway.

    Candidates are ordered unclipped-first, then by score, so a complete detection always becomes the
    winner before any piece of it is considered -- absorption only ever runs piece -> whole.
    """
    ordered = sorted(candidates, key=lambda i: (_is_clipped(i, clipped_gap), -i['score']))
    for inst in ordered:
        ax0, ay0, ax1, ay1 = inst['bbox']
        inst_clipped = _is_clipped(inst, clipped_gap)
        for winner in kept:
            bx0, by0, bx1, by1 = winner['bbox']
            if ax0 >= bx1 or bx0 >= ax1 or ay0 >= by1 or by0 >= ay1:
                continue  # bboxes don't even overlap
            if instance_iou(inst, winner) >= iou_thresh:
                winner['n_detections'] += 1
                winner['tile_ids'].append(inst['tile_id'])
                winner['duplicates'].append(inst)
                break
            if (containment_thresh is not None and inst_clipped
                    and not _is_clipped(winner, clipped_gap)
                    and inst['mask'].sum(dtype=np.int64) < winner['mask'].sum(dtype=np.int64)
                    and mask_containment(inst, winner) >= containment_thresh):
                winner['absorbed'].append(inst)
                winner['tile_ids'].append(inst['tile_id'])
                break
        else:
            kept.append(_as_final(inst, core_owner))

    return kept


def dedup_instances(instances, iou_thresh=0.7, containment_thresh=None, clipped_gap=17):
    """Reduce repeat detections of the same object across overlapping tiles to one instance each.

    Greedy IoU NMS, unclipped detections first and then by score. IoU is the right statistic for the
    ordinary case -- two tiles seeing the same whole worm produce near-identical masks -- and it
    avoids union-find's transitivity, which can chain A-B-C into one instance even when A and C
    share nothing.

    IoU alone cannot relate a *piece* of a worm to a complete copy of it, though: a mask covering
    40% of a worm scores ~0.4 however perfectly it sits inside. Set `containment_thresh` to fold
    those in as well, gated on the piece being clipped by its tile (see `_nms_into` for why that
    gate is what makes containment safe). `clipped_gap` is in the same px as the image handed to
    `detect_tiled`; one model input pixel is a sensible floor, below which a gap is not measurable.

    Keeps the highest-scoring copy, not the largest: "largest" would systematically prefer a mask
    that ran two touching worms together. See `dedup_by_tile_core` for a threshold-free alternative.
    """
    return _nms_into([], instances, iou_thresh, core_owner=None,
                     containment_thresh=containment_thresh, clipped_gap=clipped_gap)


def _core_bounds(origins, tile_size, dim):
    """Each tile's exclusive ownership interval along one axis.

    Boundaries sit at the midpoint of each adjacent pair's overlap band, so the cores partition
    [0, dim) exactly -- including where `compute_tile_origins`' flush-to-edge origin leaves the last
    gap shorter than the stride (that pair just overlaps more, and the midpoint still splits it).
    """
    bounds = []
    for i, o in enumerate(origins):
        lo = 0 if i == 0 else (origins[i - 1] + tile_size + o) / 2
        hi = dim if i == len(origins) - 1 else (o + tile_size + origins[i + 1]) / 2
        bounds.append((lo, hi))
    return bounds


def dedup_by_tile_core(instances, plan, iou_thresh=0.7, containment_thresh=None,
                        clipped_gap=17):
    """Keep one copy of each object: the one detected by the tile that *owns* its location.

    Every tile owns an exclusive core (see `_core_bounds`), the cores partition the image, so
    "keep the detection whose bbox centre lies in its own tile's core" leaves exactly one copy per
    object by construction -- no IoU threshold, no pairwise comparison, and two genuinely distinct
    worms that touch or cross are never even compared against each other.

    Choosing the owner by a midpoint boundary makes it the tile with the most clearance around the
    object: for a centre in tile i's core, tile i's distance to its own nearest border is at least
    any other tile's. So the owner sees the object whole whenever *any* tile does -- ownership never
    discards a whole detection in favour of a tile that truncated it. In particular an object whose
    extent is at most `guaranteed_extent` (= `overlap - 2 * margin`) always clears its owner's border
    by `margin`, which is the same guarantee `plan_whole_tiling` reports.

    The NMS fallback is therefore not about geometry but about the model: the owning tile may simply
    have missed the object, or scored it below `conf`, leaving only a neighbour's whole copy. Losing
    that worm would be worse than a stray duplicate, so unowned detections are run through greedy IoU
    NMS against the owned ones -- folded in as duplicates if they match, kept and flagged
    `core_owner=False` if nothing matches. A high count of those is a QC signal in itself.
    """
    x_bounds = dict(zip(plan['x_origins'], _core_bounds(plan['x_origins'], plan['tile_size'],
                                                        plan['img_shape'][1])))
    y_bounds = dict(zip(plan['y_origins'], _core_bounds(plan['y_origins'], plan['tile_size'],
                                                        plan['img_shape'][0])))

    owned, unowned = [], []
    for inst in instances:
        # Tile-local geometry, so this is exact whatever `output_scale` the detection ran with.
        bx0, by0, bx1, by1 = inst['tile_bbox']
        x0, y0 = inst['tile_origin']
        cx, cy = x0 + (bx0 + bx1) / 2, y0 + (by0 + by1) / 2
        xlo, xhi = x_bounds[x0]
        ylo, yhi = y_bounds[y0]
        (owned if (xlo <= cx < xhi and ylo <= cy < yhi) else unowned).append(inst)

    kept = [_as_final(inst, core_owner=True) for inst in owned]
    return _nms_into(kept, unowned, iou_thresh, containment_thresh=containment_thresh,
                     clipped_gap=clipped_gap)


def segment_large_image_whole_only(model, img, tile_size, max_object_extent=None, overlap_frac=None,
                                    margin=2, conf=0.25, device='cuda', imgsz=None, output_scale=None,
                                    dedup='core', iou_thresh=0.7, containment_thresh=None,
                                    clipped_gap=17, keep_image_edge=True, return_plan=False):
    """Detect worms with a sliding window, keeping only the ones seen whole -- no seam reassembly.

    The alternative to `segment_large_image`: instead of stitching truncated fragments back
    together, step a window over `img` with an overlap band at least one object long, drop every
    detection touching its tile's border, and deduplicate what survives. Every returned instance is
    one coherent prediction rather than a union of partial ones.

    `img` is the image at the resolution the model's training tiles were cut at -- for the wormYOLO
    checkpoints that is the *native* image (whole-image `normalize_percentile`, then BGR), tiled at
    `round(256 * DOWNSAMPLE_FACTOR)` with `imgsz=None` so Ultralytics resizes each crop to the
    checkpoint's own 256 exactly as it did during training (0.17's export path).

    Size the overlap band either as a fraction of the tile (`overlap_frac`) or from the largest
    object you expect (`max_object_extent`, in `img` pixels). They are two views of one number --
    an object is guaranteed to be seen whole iff its bbox extent is at most `overlap - 2 * margin`
    -- so `overlap_frac` trades coverage of the biggest objects against tile count. Check the
    returned plan's `guaranteed_extent` against a measured size distribution rather than assuming.

    A wide overlap means every object is detected by several tiles, so `dedup` decides which copy
    survives: 'core' (tile ownership, with IoU NMS as the fallback for oversized objects) or 'nms'
    (IoU NMS alone).
    """
    plan = plan_whole_tiling(img.shape[:2], tile_size, max_object_extent=max_object_extent,
                             overlap_frac=overlap_frac, margin=margin)
    raw = detect_tiled(model, img, tile_size=tile_size, overlap=plan['overlap'], conf=conf,
                       device=device, edge_tol=margin, imgsz=imgsz, output_scale=output_scale)
    kept = filter_whole_instances(raw, img.shape[:2], margin=margin, keep_image_edge=keep_image_edge)
    if dedup == 'core':
        instances = dedup_by_tile_core(kept, plan, iou_thresh=iou_thresh,
                                       containment_thresh=containment_thresh,
                                       clipped_gap=clipped_gap)
    elif dedup == 'nms':
        instances = dedup_instances(kept, iou_thresh=iou_thresh,
                                    containment_thresh=containment_thresh,
                                    clipped_gap=clipped_gap)
    else:
        raise ValueError(f"dedup must be 'core' or 'nms', got {dedup!r}")
    return (instances, plan) if return_plan else instances



def _instance_color(i):
    """BGR color for instance index `i`.

    Hues are spaced by the golden angle so consecutive indices land far apart on the color
    wheel, keeping colors visually distinct across an arbitrary, unknown-in-advance instance
    count (unlike cycling a short fixed palette, which repeats and reintroduces ambiguity).
    """
    hue = (i * 0.6180339887) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))


def _mask_contours(bbox, mask):
    x0, y0, _, _ = bbox
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        c[:, 0, 0] += x0
        c[:, 0, 1] += y0
    return contours


def draw_instances(img, instances, thickness=1, alpha=0.45, outline_color=(20, 20, 20),
                    highlight=None, highlight_color=(0, 0, 255)):
    """Draw instance masks on a copy of `img` for QC.

    Fill color is what distinguishes one worm from another (see `_instance_color`); outlines
    are drawn in a single neutral `outline_color` and, for merged instances, drawn per-fragment
    (from each instance's stored `fragments`, one per tile it was detected in) rather than
    around the merged silhouette -- so the tile-seam boundaries inside a reassembled worm stay
    visible instead of being smoothed away into one outline.

    `highlight`, if given, must be one of the dicts in `instances` (matched by identity) and is
    drawn on top in `highlight_color` (fill and outline) so it stands out from the rest.
    """
    base = img.copy()
    overlay = base.copy()

    fill_contours = [(inst, _mask_contours(inst['bbox'], inst['mask'])) for inst in instances]
    fragment_contours = [
        (inst, [_mask_contours(frag['bbox'], frag['mask']) for frag in inst.get('fragments', [inst])])
        for inst in instances
    ]

    for i, (inst, contours) in enumerate(fill_contours):
        if inst is not highlight:
            cv2.drawContours(overlay, contours, -1, _instance_color(i), -1)
    if highlight is not None:
        for inst, contours in fill_contours:
            if inst is highlight:
                cv2.drawContours(overlay, contours, -1, highlight_color, -1)
                break

    vis = cv2.addWeighted(overlay, alpha, base, 1 - alpha, 0)

    for inst, frag_contour_sets in fragment_contours:
        color = highlight_color if inst is highlight else outline_color
        w = thickness + 1 if inst is highlight else thickness
        for contours in frag_contour_sets:
            cv2.drawContours(vis, contours, -1, color, w)

    return vis


def draw_tile_grid(img, x_origins, y_origins, tile_size, offset=(0, 0), color=(0, 255, 255), thickness=3):
    """Draw each tile's boundary rectangle on a copy of `img`, for QC.

    Tiles overlap, so two adjacent tiles' edges show up as a pair of parallel lines `overlap`
    pixels apart -- that gap between lines *is* the overlap band, visible without any extra
    shading. `offset` is the (x, y) full-image coordinate of `img`'s own top-left corner (e.g. a
    QC crop's origin), subtracted from each tile edge so the grid lines land in `img`'s local
    coordinates; OpenCV clips rectangles that fall outside the image, so tiles only partially in
    view are handled for free.

    `thickness` defaults higher than a typical outline because QC crops get displayed in a
    fixed-size matplotlib figure -- a large crop (e.g. one spanning a bad, far-flung merge) gets
    downsampled a lot on render, and a 1px line is exactly the kind of thin feature that
    anti-aliased downsampling smooths away to invisibility while thicker filled regions survive.
    """
    vis = img.copy()
    ox, oy = offset
    for x0 in x_origins:
        for y0 in y_origins:
            top_left = (x0 - ox, y0 - oy)
            bottom_right = (x0 - ox + tile_size, y0 - oy + tile_size)
            cv2.rectangle(vis, top_left, bottom_right, color, thickness)
    return vis
