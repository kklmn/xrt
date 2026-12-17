"""Crystal scan geometry shared by the bent crystal and reflectivity GUIs."""
import re

import numpy as np


def parse_hkl(text):
    """Read compact indices such as 1-11 or three separated integers."""
    text = text.strip().strip('()[]').strip()
    parts = re.split(r'[,;\s]+', text)
    if len(parts) == 1:
        parts = re.findall(r'[+-]?\d', text)
        if ''.join(parts) != text:
            return []
    if len(parts) == 3 and all(re.fullmatch(r'[+-]?\d+', p) for p in parts):
        return tuple(map(int, parts))
    return []


def direction_cosines(geometry, theta, asymmetry):
    """Return incident, diffracted and incident-to-plane direction cosines."""
    if geometry.startswith('Bragg'):
        gamma0 = -np.sin(theta+asymmetry)
        gammah = np.sin(theta-asymmetry)
    else:
        gamma0 = -np.cos(theta+asymmetry)
        gammah = -np.cos(theta-asymmetry)
    return gamma0, gammah, -np.sin(theta)


def prepare_tt(name, crystal, asymmetry, rotation, rm, rs, constant, offsets, unit):
    """Prepare pyTTE inputs. Radii are in metres, angles in radians."""
    from xrt.backends.raycing.pyTTE_x import TTcrystal, TTscan, Quantity
    from xrt.backends.raycing.pyTTE_x.pyTTE_rkpy_qt import TakagiTaupin

    phi = asymmetry if crystal.geom.startswith('Bragg') else asymmetry + np.pi/2
    sample = TTcrystal(crystal=name, hkl=crystal.hkl,
                       thickness=Quantity(crystal.t, 'mm'), debye_waller=1,
                       xrt_crystal=crystal, Rx=Quantity(rm, 'm'), Ry=Quantity(rs, 'm'),
                       asymmetry=Quantity(phi, 'rad'),
                       in_plane_rotation=Quantity(rotation, 'rad'))
    scan = TTscan(constant=Quantity(constant, 'rad' if unit == 'eV' else 'eV'),
                  scan=Quantity(offsets, unit), polarization='sigma')
    return TakagiTaupin(sample, scan).prepare_arrays()
