"""Vectorized Sim(3) residuals for the same fixed-gauge sparse least squares."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import Array

if TYPE_CHECKING:
    from .graph import PoseGraph


def _phi(z: Array) -> Array:
    """Integral of exp(t*z) from zero to one, including the removable singularity."""
    return np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)


def tangent_translation(v: Array, omega: Array, sigma: Array, *, inverse: bool = False) -> Array:
    """Apply the Sim(3) V matrix or its inverse without building matrix exponentials.

    Along the axis of rotation the generator is scalar sigma. On its normal
    plane it acts as complex multiplication by sigma + i*theta. For zero
    angle the two factors agree and the cross product vanishes.
    """
    theta = np.linalg.norm(omega, axis=1)
    axis = np.divide(omega, theta[:, None], out=np.zeros_like(omega), where=theta[:, None] != 0)
    along = _phi(sigma)
    plane = _phi(sigma + 1j * theta)
    if inverse:
        along, plane = 1 / along, 1 / plane
    parallel = axis * np.sum(axis * v, axis=1, keepdims=True)
    return (
        plane.real[:, None] * v
        + (along - plane.real)[:, None] * parallel
        + plane.imag[:, None] * np.cross(axis, v)
    )


def _apply(rot: Array, vectors: Array) -> Array:
    return (rot @ vectors[:, :, None])[:, :, 0]


class GraphObjective:
    """Snapshot constant inputs once per solve. Node zero stays fixed."""

    def __init__(self, graph: PoseGraph) -> None:
        self.dof = 6 if graph.metric else 7
        self.huber = graph.huber
        self.scale = np.array([n.scale for n in graph.nodes])
        self.rot = np.stack([n.rotation for n in graph.nodes])
        self.trans = np.stack([n.translation for n in graph.nodes])
        self.i = np.array([e.i for e in graph.edges])
        self.j = np.array([e.j for e in graph.edges])
        self.meas_rot_inv = np.stack([e.measurement.rotation.T for e in graph.edges])
        self.meas_trans = np.stack([e.measurement.translation for e in graph.edges])
        self.meas_scale = np.array([e.measurement.scale for e in graph.edges])
        self.weights = np.sqrt([e.weight for e in graph.edges])
        self.baselines = (
            np.maximum(np.linalg.norm(self.meas_trans, axis=1), graph.baseline_floor)
            if graph.whiten
            else np.ones(len(graph.edges))
        )

    def __call__(self, x: Array) -> Array:
        dx = np.zeros((len(self.scale), 7))
        dx[1:, : self.dof] = x.reshape(-1, self.dof)
        v, w, sigma = dx[:, :3], dx[:, 3:6], dx[:, 6]
        scale = self.scale * np.exp(sigma)
        rot = self.rot @ Rotation.from_rotvec(w).as_matrix()
        trans = self.trans + self.scale[:, None] * _apply(
            self.rot, tangent_translation(v, w, sigma)
        )
        i, j = self.i, self.j
        # Log of measurement^-1 * node_i^-1 * node_j.
        ri = rot[i].swapaxes(1, 2)
        relative = _apply(ri, trans[j] - trans[i]) / scale[i, None]
        shift = _apply(self.meas_rot_inv, relative - self.meas_trans) / self.meas_scale[:, None]
        omega = Rotation.from_matrix(self.meas_rot_inv @ ri @ rot[j]).as_rotvec()
        logscale = np.log(scale[j] / scale[i] / self.meas_scale)
        delta = tangent_translation(shift, omega, logscale, inverse=True) / self.baselines[:, None]
        residual = np.column_stack((delta, omega, logscale)) * self.weights[:, None]
        norms = np.linalg.norm(residual, axis=1)
        mask = norms > self.huber
        n = norms[mask]
        residual[mask] *= np.sqrt((2 * self.huber * n - self.huber**2) / n**2)[:, None]
        return residual.ravel()
