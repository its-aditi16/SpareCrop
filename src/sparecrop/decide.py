import numpy as np

LEAVE, SPRAY, UNSURE = 0, 1, 2


def cells(a, size):
    """Cut an H x W map into square cells: returns (rows, cols, size*size)."""
    h, w = a.shape[0] // size, a.shape[1] // size
    a = a[: h * size, : w * size]
    return a.reshape(h, size, w, size).swapaxes(1, 2).reshape(h, w, -1)


def decide(p_crop, p_weed, cell=32, weed_min=0.05, crop_limit=0.2, margin=1):
    """One decision per sprayer cell from per-pixel crop and weed probabilities.
    A cell with weeds is sprayed only if the crop risk in it, and in its neighbours, is low."""
    has_weed = (cells(p_weed, cell) > 0.5).mean(-1) >= weed_min
    risk = np.percentile(cells(p_crop, cell), 99, axis=-1)
    if margin:  # spray drifts, so a nearby crop also counts
        padded = np.pad(risk, margin, mode="edge")
        shifts = range(2 * margin + 1)
        risk = np.max([padded[i:i + risk.shape[0], j:j + risk.shape[1]] for i in shifts for j in shifts], axis=0)
    action = np.full(risk.shape, LEAVE)
    action[has_weed & (risk <= crop_limit)] = SPRAY
    action[has_weed & (risk > crop_limit)] = UNSURE
    return action


def score(action, semantics, instances, cell=32, crop_hit=0.10, weed_hit=0.50):
    """Farmer's numbers for one image. semantics: 1 or 3 = crop, 2 or 4 = weed."""
    h, w = action.shape[0] * cell, action.shape[1] * cell
    sprayed = np.kron(action == SPRAY, np.ones((cell, cell), bool))
    sem, inst = semantics[:h, :w], instances[:h, :w]
    out = {"cells": action.size, "sprayed": int((action == SPRAY).sum()), "unsure": int((action == UNSURE).sum())}
    for name, labels, limit in (("crop", (1, 3), crop_hit), ("weed", (2, 4), weed_hit)):
        mask = np.isin(sem, labels)
        ids = np.unique(inst[mask])
        ids = ids[ids > 0]
        covered = [sprayed[mask & (inst == i)].mean() for i in ids]
        out[f"{name}s"] = len(ids)
        out[f"{name}s_hit"] = int(sum(c >= limit for c in covered))
    return out


def summary(rows):
    t = {k: sum(r[k] for r in rows) for k in rows[0]}
    return {"crops lost %": 100 * t["crops_hit"] / max(t["crops"], 1),
            "weeds treated %": 100 * t["weeds_hit"] / max(t["weeds"], 1),
            "spray saved %": 100 * (1 - t["sprayed"] / t["cells"]),
            "unsure %": 100 * t["unsure"] / t["cells"]}


def choose_limit(images, max_crops_lost=1.0, limits=np.linspace(0, 1, 21), **kw):
    """images: list of (p_crop, p_weed, semantics, instances) from CALIBRATION data only.
    Returns the crop_limit that treats the most weeds while keeping crop losses under the target."""
    best = None
    for limit in limits:
        s = summary([score(decide(c, w, crop_limit=limit, **kw), sem, ins) for c, w, sem, ins in images])
        if s["crops lost %"] <= max_crops_lost and (best is None or s["weeds treated %"] > best[1]["weeds treated %"]):
            best = (float(limit), s)
    return best  # None means no limit is safe enough: improve the model first
