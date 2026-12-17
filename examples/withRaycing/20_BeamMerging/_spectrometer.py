"""Geometry and source sampling shared by the two spectrometer examples."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from xrt.backends import raycing
from xrt.backends.raycing import materials, oes, screens, sources


ENERGY = 8046  # eV
CRYSTAL_HALF_SIZE = 25  # mm
CRYSTAL_SPACING = 60  # mm, center to center
BEND_RADIUS = 1000  # mm
DEFAULT_GEOMETRY = 'von-hamos'
GEOMETRIES = {
    'von-hamos': (oes.ToroidMirror, {'R': 1e12, 'r': BEND_RADIUS}),
    'johann': (oes.JohannToroid, {'Rm': BEND_RADIUS}),
    'johansson': (oes.JohanssonToroid, {'Rm': BEND_RADIUS / 2}),
}


def build_spectrometer(geometry=DEFAULT_GEOMETRY):
    """Place the 3-by-3 Si(444) analyzer array and its common detector."""
    try:
        crystal_type, radii = GEOMETRIES[geometry]
    except KeyError:
        choices = ', '.join(GEOMETRIES)
        raise ValueError(
            f'Unknown geometry {geometry!r}. Choose from {choices}.') from None

    beamline = raycing.BeamLine(alignE=ENERGY)
    silicon = materials.CrystalSi(hkl=(4, 4, 4), t=5)
    bragg = (silicon.get_Bragg_angle(ENERGY) -
             silicon.get_dtheta_symmetric_Bragg(ENERGY))
    distance = BEND_RADIUS * np.sin(bragg)
    if geometry != 'von-hamos':
        radii = {**radii, 'Rs': distance * np.sin(bragg)}

    sin_2bragg, cos_2bragg = np.sin(2 * bragg), np.cos(2 * bragg)
    detector_center = distance * np.array([sin_2bragg, 1 + cos_2bragg, 0])
    detector_axis = detector_center / np.linalg.norm(detector_center)
    limits = (-CRYSTAL_HALF_SIZE, CRYSTAL_HALF_SIZE)

    for row in (-1, 0, 1):
        for column in (-1, 0, 1):
            offset = np.arctan2(column * CRYSTAL_SPACING, distance)
            center = distance * np.array([np.sin(offset), np.cos(offset), 0])
            lever_arm = np.linalg.norm(np.cross(center, detector_axis))
            roll = np.arctan2(row * CRYSTAL_SPACING, lever_arm)
            center = Rotation.from_rotvec(roll * detector_axis).apply(center)
            crystal_type(
                beamline, name=f'Crystal {column + 2},{row + 2}',
                center=center.tolist(), material=silicon, shape='rect',
                limPhysX=limits, limPhysY=limits,
                limOptX=limits, limOptY=limits, pitch=bragg + offset,
                positionRoll=np.pi / 2, extraRoll=roll, **radii)

    beamline.detector = screens.Screen(
        beamline, name='Detector', center=detector_center.tolist(),
        x=[cos_2bragg, -sin_2bragg, 0], z=[0, 0, 1])
    return beamline


def crystal_directions(crystal):
    """Find the directions from the sample to the crystal's four corners."""
    corners = sources.Beam(4)
    x, y = np.meshgrid(crystal.limPhysX, crystal.limPhysY)
    corners.x[:], corners.y[:] = x.ravel(), y.ravel()
    corners.z[:] = crystal.local_z(corners.x, corners.y)
    crystal.local_to_global(corners)
    directions = np.column_stack((corners.x, corners.y, corners.z))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def make_source(beamline, name, nrays, directions, *, pitch=0, yaw=0):
    """Sample an angular window covering the given directions."""
    local = directions.copy()
    raycing.rotate_xyz(*local.T, rotationSequence='-RzRyRx',
                       pitch=-pitch, yaw=-yaw)
    # For these small angles, GeometricSource samples direction cosines.
    dxprime, dzprime = 2.1 * np.max(np.abs(local[:, [0, 2]]), axis=0)
    return sources.GeometricSource(
        beamline, name=name, nrays=nrays, dx=0.150 / 2.35, dz=0.05 / 2.35,
        distxprime='flat', dxprime=dxprime, distzprime='flat', dzprime=dzprime,
        pitch=pitch, yaw=yaw, distE='flat',
        energies=(ENERGY - 0.4, ENERGY + 0.4))


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--geometry', choices=GEOMETRIES,
                        default=DEFAULT_GEOMETRY,
                        help='Analyzer geometry (default: %(default)s).')
    parser.add_argument('--no-gui', action='store_true',
                        help='Trace once and print the ray counts.')
    return parser.parse_args()


def print_ray_counts(beamline, detector):
    generated = sum(source.nrays for source in beamline.sources)
    reflected = np.count_nonzero((detector.state == 1) | (detector.state == 2))
    print(f'Generated rays: {generated:,}')
    print(f'Merged rays: {len(detector.state):,}')
    print(f'Reflected rays at the detector: {reflected:,}')
