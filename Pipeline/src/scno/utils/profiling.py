"""Helpers of ``exec/profiler.ipynb``: time and memory of Cheetah's ``SpaceChargeKick``,
block by block. Beams and kicks come from ``scno.data.generate`` (``_build_beam``,
``_build_kick``) and always have the batch dim ``(1,)``.
"""

from __future__ import annotations

import gc
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from cheetah.accelerator import SpaceChargeKick
from cheetah.particles import ParticleBeam
from cheetah.utils.cloud_in_cell import cloud_in_cell_charge_deposition
from scipy.constants import epsilon_0, speed_of_light
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.benchmark import Timer

from scno.data.generate import _build_kick, _grid

BLOCKS = ["B4-5 Deposition", "B6 Green-Aufbau", "B7 FFT-Faltung",
          "B8 Differenzen", "B9 Interpolation"]


def probe_space_charge(kick: SpaceChargeKick, beam: ParticleBeam) -> dict[str, torch.Tensor]:
    """Calls the blocks of ``SpaceChargeKick.track`` one by one and records everything.

    None of it is rebuilt: these are the original methods of the installed Cheetah, only
    called in data-flow order instead of nested.

    :param beam: Beam with batch dim ``(1,)``: particles ``(1, num_particles, 7)``.
    """
    # Block 2: grid geometry and time step
    grid_dimensions, cell_size = _grid(beam, kick)
    dt = kick.effect_length / (speed_of_light * beam.relativistic_beta)

    # Block 3: fixed s -> fixed t
    xp_coordinates = beam.to_xyz_pxpypz()

    # Blocks 4-9
    charge_grid = cloud_in_cell_charge_deposition(
        positions=xp_coordinates[..., [0, 2, 4]],
        bins=kick.grid_shape,
        extent=torch.stack([-grid_dimensions, grid_dimensions], dim=-1),
        charges=beam.particle_charges * beam.survival_probabilities,
    )
    rho_padded = kick._array_rho(beam, xp_coordinates, cell_size, grid_dimensions)
    green = kick._integrated_green_function(beam, cell_size)
    phi = kick._solve_poisson_equation(beam, xp_coordinates, cell_size, grid_dimensions)
    grad_x, grad_y, grad_tau = kick._E_plus_vB_field(
        beam, xp_coordinates, cell_size, grid_dimensions
    )
    forces = kick._compute_forces(beam, xp_coordinates, cell_size, grid_dimensions)

    nx, ny, ntau = kick.grid_shape
    return {
        "xp_coordinates": xp_coordinates,
        "grid_dimensions": grid_dimensions,
        "cell_size": cell_size,
        "dt": dt,
        "charge_grid": charge_grid,
        "rho_padded": rho_padded,
        "rho": rho_padded[..., :nx, :ny, :ntau],  # physical octant
        "green": green,
        "phi": phi,
        "grad_x": grad_x,
        "grad_y": grad_y,
        "grad_tau": grad_tau,
        "forces": forces,
        "gamma": beam.relativistic_gamma,
        "beta": beam.relativistic_beta,
    }


class ProfiledSpaceChargeKick(SpaceChargeKick):
    """``SpaceChargeKick`` with a ``record_function`` mark around each of its blocks.

    ``_solve_poisson_equation`` is rebuilt line by line, because deposition, Green's
    function setup and FFT would otherwise sit in a single method and could not be told
    apart. ``test_profiling.py`` fails if Cheetah's version changes.
    """

    def _array_rho(self, beam, xp, cell_size, grid_dimensions):
        with record_function("B4-5 Deposition"):
            return super()._array_rho(beam, xp, cell_size, grid_dimensions)

    def _integrated_green_function(self, beam, cell_size):
        with record_function("B6 Green-Aufbau"):
            return super()._integrated_green_function(beam, cell_size)

    # ponytail: mirrors SpaceChargeKick._solve_poisson_equation
    def _solve_poisson_equation(self, beam, xp, cell_size, grid_dimensions):
        charge_density = self._array_rho(beam, xp, cell_size, grid_dimensions)
        green = self._integrated_green_function(beam, cell_size)
        with record_function("B7 FFT-Faltung"):
            rho_ft = torch.fft.rfftn(charge_density, dim=[1, 2, 3])
            green_ft = torch.fft.rfftn(green, dim=[1, 2, 3])
            potential = (1.0 / (4 * torch.pi * epsilon_0)) * torch.fft.irfftn(
                rho_ft * green_ft, dim=[1, 2, 3]
            ).real
            return potential[
                ...,
                : charge_density.shape[-3] // 2,
                : charge_density.shape[-2] // 2,
                : charge_density.shape[-1] // 2,
            ]

    def _E_plus_vB_field(self, beam, xp, cell_size, grid_dimensions):
        with record_function("B8 Differenzen"):
            return super()._E_plus_vB_field(beam, xp, cell_size, grid_dimensions)

    def _compute_forces(self, beam, xp, cell_size, grid_dimensions):
        with record_function("B9 Interpolation"):
            return super()._compute_forces(beam, xp, cell_size, grid_dimensions)

    def track(self, incoming):
        with record_function("track gesamt"):
            return super().track(incoming)


def profile_track(
    beam: ParticleBeam, effect_length: torch.Tensor, grid: tuple[int, int, int]
) -> tuple[dict[str, float], profile]:
    """Time in ms per block of one forward and backward pass, on the device of ``beam``.

    :param beam: Beam with batch dim ``(1,)``: particles ``(1, num_particles, 7)``.
    :param effect_length: Length of the kick in m.
    """
    device = beam.particles.device
    cuda = device.type == "cuda"
    beam.particles.requires_grad_(True)
    kick = _build_kick(effect_length, ProfiledSpaceChargeKick, device, grid_shape=grid)

    kick.track(beam).sigma_x.backward()  # warm-up run, not counted
    beam.particles.grad = None

    activities = [ProfilerActivity.CPU]
    if cuda:
        activities.append(ProfilerActivity.CUDA)
        torch.cuda.synchronize()

    with profile(activities=activities, profile_memory=True) as prof:
        with record_function("VORWAERTS"):
            loss = kick.track(beam).sigma_x
            if cuda:
                torch.cuda.synchronize()
        with record_function("RUECKWAERTS"):
            loss.backward()
            if cuda:
                torch.cuda.synchronize()
    beam.particles.grad = None  # the caller may profile the same beam again

    events = {e.key: e for e in prof.key_averages()}

    def ms(key):
        e = events.get(key)
        if e is None:
            return float("nan")
        return (e.device_time_total if cuda else e.cpu_time_total) / 1e3

    dep, green, fft, diff, interp = (ms(b) for b in BLOCKS)
    return {
        "Deposition": dep,
        "Green-Aufbau": green,
        "FFT-Faltung": fft,
        "Differenzen": diff - dep - green - fft,
        "Interpolation": interp - diff,
        "Koordinaten + Kick": ms("track gesamt") - interp,
        "vorwaerts": ms("VORWAERTS"),
        "rueckwaerts": ms("RUECKWAERTS"),
    }, prof


def bench_block(label, fn, inputs, min_run_time=1.0) -> tuple[float, float]:
    """Forward and backward wall time in ms of a single block."""
    for t in inputs:
        t.requires_grad_(True)

    t_fwd = Timer(stmt="fn()", globals={"fn": fn}) \
        .blocked_autorange(min_run_time=min_run_time).median * 1e3

    out = fn()
    scalar = out.sum() if torch.is_tensor(out) else sum(o.sum() for o in out)
    t_bwd = Timer(
        stmt="torch.autograd.grad(scalar, inputs, retain_graph=True)",
        globals={"torch": torch, "scalar": scalar, "inputs": inputs},
    ).blocked_autorange(min_run_time=min_run_time).median * 1e3

    print(f"{label:22s} vorwaerts {t_fwd:8.2f} ms   rueckwaerts {t_bwd:8.2f} ms"
          f"   Verhaeltnis {t_bwd / t_fwd:5.2f}")
    return t_fwd, t_bwd


def peak_memory_cuda(fn) -> float:
    """Peak memory in MiB of all tensors on the GPU during one call of ``fn``."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20


def _track_peak_rss(beam, effect_length, grid) -> float:
    beam.particles.requires_grad_(True)
    _build_kick(effect_length, grid_shape=grid).track(beam).sigma_x.backward()
    # Not resource.ru_maxrss: Linux carries that over from the parent process, so it would
    # report the notebook's own peak. VmHWM starts at zero in every new process.
    status = Path("/proc/self/status").read_text()
    return int(re.search(r"VmHWM:\s+(\d+) kB", status)[1]) / 1024


def peak_memory_cpu(
    beam: ParticleBeam, effect_length: torch.Tensor, grid: tuple[int, int, int]
) -> float:
    """Peak memory in MiB of a fresh process (Linux only) that tracks ``beam`` forward and
    backward once. Includes Python and the imported libraries, unlike ``peak_memory_cuda``.
    """
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(_track_peak_rss, beam, effect_length, grid).result()
