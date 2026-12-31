"""Tests of the beam/kick builders and of the profiling helpers built on them."""

import pytest
import torch

from scno.data.generate import _build_beam, _build_kick
from scno.utils.profiling import ProfiledSpaceChargeKick, probe_space_charge, profile_track

COMMON = {"n_particles": 1000, "energy": 2.5e8, "total_charge": 1e-8}
SIGMAS = {"sigma_x": 1e-3, "sigma_y": 1e-3, "sigma_tau": 1e-3}
ELLIPSOID = {**COMMON, "radius_x": 1e-3, "radius_y": 1e-3, "radius_tau": 1e-3}


@pytest.mark.parametrize(
    "kind, params",
    [
        ("from_parameters", {**COMMON, **SIGMAS}),
        ("make_linspaced", {**COMMON, **SIGMAS}),
        ("uniform_3d_ellipsoid", ELLIPSOID),
        ("from_twiss", {**COMMON, "beta_x": 5.0, "beta_y": 5.0, "sigma_tau": 1e-3}),
    ],
)
def test_build_beam_kinds(kind, params):
    beam = _build_beam(params, kind)
    assert beam.particles.shape == (1, 1000, 7)
    assert beam.particles.isfinite().all()


def test_profiled_kick_matches_cheetah():
    """Guards the mirrored ``_solve_poisson_equation`` and the block-wise probe."""
    beam = _build_beam(ELLIPSOID, "uniform_3d_ellipsoid")
    kick = _build_kick(0.1, grid_shape=(16, 16, 16))
    profiled = _build_kick(0.1, ProfiledSpaceChargeKick, grid_shape=(16, 16, 16))
    assert torch.equal(profiled.track(beam).particles, kick.track(beam).particles)

    probe = probe_space_charge(kick, beam)
    xp = probe["xp_coordinates"].clone()
    xp[..., [1, 3, 5]] += probe["forces"] * probe["dt"][..., None, None]
    assert torch.allclose(xp, kick.track(beam).to_xyz_pxpypz(), rtol=1e-4)


def test_profile_track_times_every_block():
    beam = _build_beam(ELLIPSOID, "uniform_3d_ellipsoid")
    row, _ = profile_track(beam, 0.1, (16, 16, 16))
    assert all(ms > 0 for ms in row.values()), row
