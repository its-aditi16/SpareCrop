"""The fast evaluation must agree exactly with the verified code in decide.py."""
import numpy as np
import pytest

from sparecrop.data import field_passes, group_of, make_split, three_classes
from sparecrop.decide import SPRAY, choose_limit, decide, score
from sparecrop.evaluate import LIMITS, best_limit, confusion, count, curve, digest, dose, iou, spray_cells


def noisy_field(seed: int):
    """A made-up field with round plants and an imperfect model."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((256, 256))
    semantics, instances = np.zeros((256, 256), int), np.zeros((256, 256), int)
    for label in (1, 2, 3, 4):
        for number in range(1, 5):
            r, c, radius = rng.integers(0, 256), rng.integers(0, 256), rng.integers(6, 28)
            plant = (y - r) ** 2 + (x - c) ** 2 < radius ** 2
            semantics[plant], instances[plant] = label, number + 10 * (label > 2)
    blur = np.kron(rng.random((32, 32)), np.ones((8, 8)))
    p_crop = np.clip(0.75 * np.isin(semantics, (1, 3)) + 0.3 * blur, 0, 1)
    p_weed = np.clip(0.8 * np.isin(semantics, (2, 4)) + 0.2 * blur, 0, 1 - p_crop)
    return p_crop, p_weed, semantics, instances


@pytest.mark.parametrize("margin", [0, 1])
def test_fast_counts_equal_verified_code(margin):
    for seed in range(4):
        c, w, sem, inst = noisy_field(seed)
        d = digest(c, w, sem, inst)
        for limit in LIMITS:
            action = decide(c, w, crop_limit=limit, margin=margin)
            sprayed, unsure = spray_cells(d, limit, margin, 0.05)
            assert (sprayed == (action == SPRAY)).all()
            assert count(d, sprayed, unsure) == score(action, sem, inst)


@pytest.mark.parametrize("missing", [(1, 3), (2, 4), (1, 2, 3, 4)])
def test_field_without_crops_or_weeds(missing):
    c, w, sem, inst = noisy_field(0)
    gone = np.isin(sem, missing)
    sem, inst = np.where(gone, 0, sem), np.where(gone, 0, inst)
    d = digest(c, w, sem, inst)
    assert count(d, *spray_cells(d, 0.5, 1, 0.05)) == score(decide(c, w, crop_limit=0.5), sem, inst)


@pytest.mark.parametrize("target", [0, 1, 10, 30])
def test_chosen_limit_equals_verified_code(target):
    images = [noisy_field(s) for s in range(4)]
    expected = choose_limit(images, max_crops_lost=target)
    found = best_limit(curve([digest(*i) for i in images], margin=1), target)
    assert found == (None if expected is None else expected[0])


def test_no_safe_limit_returns_none():
    assert best_limit([{"crop_limit": 0.0, "crops lost %": 5.0, "weeds treated %": 90.0}], 1.0) is None


def test_iou_of_a_perfect_and_a_wrong_model():
    truth = np.array([[0, 1], [2, 2]])
    assert iou(confusion((truth == 1) * 1.0, (truth == 2) * 1.0, truth)) == {"soil": 100, "crop": 100, "weed": 100}
    assert iou(confusion((truth == 2) * 1.0, (truth == 1) * 1.0, truth)) == {"soil": 100, "crop": 0, "weed": 0}


def test_partial_plants_keep_their_class():
    assert three_classes(np.array([0, 1, 2, 3, 4])).tolist() == [0, 1, 2, 1, 2]


def test_split_keeps_calibration_plants_out_of_training():
    crops = {"05-15_00001_PA.png": {1, 2}, "06-05_00001_PB.png": {2, 3}, "06-05_00002_PB.png": {4},
             "05-15_00001_PC.png": {1}}  # PC is elsewhere: its number 1 is another plant
    split = make_split(crops, ["05-15/PA"], ["06-05/PB"])
    assert split == {"train": ["05-15_00001_PC.png", "06-05_00002_PB.png"],
                     "calibration": ["05-15_00001_PA.png"], "dropped": ["06-05_00001_PB.png"]}
    assert group_of("05-15_00001_PA.png") == "05-15/PA"


def test_drift_reaches_only_touching_cells_and_can_lose_a_crop():
    sprayed = np.zeros((4, 4), bool)
    sprayed[1, 1] = True
    landed = dose(sprayed, 0.1)
    assert landed[1, 1] == 1 and landed[1, 2] == landed[2, 2] == 0.1 and landed[1, 3] == 0
    assert dose(np.ones((3, 3), bool), 0.2).max() == 1

    sem = np.zeros((128, 128), int)
    sem[32:64, 64:96] = 1  # a crop filling the cell next to the sprayed one
    d = digest((sem == 1) * 1.0, sem * 0.0, sem, sem)
    lost = [count(d, sprayed, ~sprayed, drift=x)["crops_hit"] for x in (0, 0.05, 0.1)]
    assert lost == [0, 0, 1]


def test_robot_never_drives_over_the_same_ground_twice():
    tiles = [r * 21 + c for r in range(2, 7) for c in range(3, 8) if (r, c) != (4, 3)]
    passes = field_passes([f"05-15_{i:05d}_PA.png" for i in tiles])
    route = [divmod(int(n.split("_")[1]), 21) for strip in passes for n in strip]
    assert len(route) == len(set(route)) == 8
    assert all(r % 2 == 0 and c % 2 == 1 for r, c in route)  # tiles two apart touch but do not overlap
    assert [len(p) for p in passes] == [1, 1, 3, 3]  # the missing tile splits the first strip
