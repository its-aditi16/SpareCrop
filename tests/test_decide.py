"""The eight tests from section 9 of the spec. The small made-up fields live only here."""
import numpy as np
import pytest

from sparecrop.decide import LEAVE, SPRAY, UNSURE, decide, score, summary

CELL = 32
SIZE = 4 * CELL  # a field of 4 x 4 cells


def empty_field():
    """Return (p_crop, p_weed) for bare soil."""
    return np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))


def cell_area(row, col):
    """Return the pixels of one cell."""
    return slice(row * CELL, (row + 1) * CELL), slice(col * CELL, (col + 1) * CELL)


def labelled_field():
    """One crop and one weed, in opposite corners, both with instance number 1."""
    semantics = np.zeros((SIZE, SIZE), int)
    instances = np.zeros((SIZE, SIZE), int)
    semantics[cell_area(0, 0)] = 1
    semantics[cell_area(3, 3)] = 2
    instances[semantics > 0] = 1
    return semantics, instances


def test_bare_soil_is_left_alone():
    assert (decide(*empty_field()) == LEAVE).all()


def test_weed_everywhere_is_sprayed_everywhere():
    p_crop, p_weed = empty_field()
    p_weed[:] = 1
    assert (decide(p_crop, p_weed) == SPRAY).all()


@pytest.mark.parametrize("margin, expected", [(1, UNSURE), (0, SPRAY)])
def test_weed_cell_next_to_crop_cell(margin, expected):
    p_crop, p_weed = empty_field()
    p_crop[cell_area(1, 1)] = 1
    p_weed[cell_area(1, 2)] = 1
    assert decide(p_crop, p_weed, margin=margin)[1, 2] == expected


def test_blanket_spraying_loses_every_crop_and_saves_nothing():
    result = summary([score(np.full((4, 4), SPRAY), *labelled_field())])
    assert result["crops lost %"] == 100
    assert result["spray saved %"] == 0


def test_never_spraying_loses_nothing_and_treats_nothing():
    result = summary([score(np.full((4, 4), LEAVE), *labelled_field())])
    assert result["crops lost %"] == 0
    assert result["weeds treated %"] == 0
    assert result["spray saved %"] == 100


def test_raising_crop_limit_never_sprays_fewer_cells():
    rng = np.random.default_rng(0)
    # Risk varies from cell to cell, so different limits really give different answers.
    p_crop = np.kron(rng.random((8, 8)), np.ones((CELL, CELL)))
    p_weed = np.ones_like(p_crop)
    limits = np.linspace(0, 1, 21)
    sprayed = [(decide(p_crop, p_weed, crop_limit=x, margin=0) == SPRAY).sum() for x in limits]
    assert (np.diff(sprayed) >= 0).all()
    assert sprayed[0] < sprayed[-1]


def test_crop_and_weed_with_same_number_are_two_plants():
    result = score(np.full((4, 4), LEAVE), *labelled_field())
    assert result["crops"] == 1
    assert result["weeds"] == 1
