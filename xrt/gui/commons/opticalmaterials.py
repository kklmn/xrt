"""Material names, formula input and single-pass plate transmission."""
from inspect import signature
import re

import numpy as np

from xrt.backends.raycing import materials as rm
from xrt.backends.raycing.materials import elemental, compounds
from xrt.backends.raycing.materials.element import elementsList


def _catalogue():
    # Read the presets without constructing hundreds of scattering tables.
    catalogue = {}
    for module in (elemental, compounds):
        for key in module.__all__:
            cls = getattr(module, key)
            params = signature(cls).parameters
            entry = cls, params['rho'].default
            catalogue[key] = entry
            name = params['name'].default.strip()
            if name:
                catalogue.setdefault(name, entry)
    catalogue['Diamond'] = catalogue['CVDDiamond']
    return catalogue


CATALOGUE = _catalogue()
DENSITY = {
    'Substrate': 'Density (g/cm³)', 'Coating': 'Coating ρ (g/cm³)',
    'Top layer': 'Top ρ (g/cm³)', 'Bottom layer': 'Bottom ρ (g/cm³)',
    'Zone material': 'Zone ρ (g/cm³)', 'Support': 'Support ρ (g/cm³)'}


def density(name):
    if name in CATALOGUE:
        return str(CATALOGUE[name][1])
    return '8.902' if name == 'Ni2O3' else 'auto'


def parse_compound(text):
    """Return element amounts, also supporting grouped and fractional formulas."""
    try:
        from XAFSmass.XAFSmassCalc import parse_compound as parse
    except ImportError:
        parse = None
    if parse:
        result = parse(text)
        if isinstance(result, str):
            raise ValueError(result)
        return result[0]

    # Standalone xrt installations do not require XAFSmass.
    groups = [{}]
    pos = 0
    while pos < len(text):
        if text[pos] == '(':
            groups.append({})
            pos += 1
            continue
        if text[pos] == ')' and len(groups) > 1 and groups[-1]:
            term = groups.pop()
            pos += 1
        else:
            symbol = re.match(r'[A-Z][a-z]?', text[pos:])
            if not symbol or symbol[0] not in elementsList:
                raise ValueError(f'Invalid chemical formula near {text[pos:]!r}.')
            term = {symbol[0]: 1.}
            pos += len(symbol[0])
        number = re.match(r'\d+(?:\.\d*)?|\.\d+', text[pos:])
        scale = float(number[0]) if number else 1.
        if not 0 < scale < np.inf:
            raise ValueError('Formula coefficients must be positive and finite.')
        if number:
            pos += len(number[0])
        for key, count in term.items():
            groups[-1][key] = groups[-1].get(key, 0.) + count*scale
    if len(groups) != 1 or not groups[0]:
        raise ValueError(f'Incomplete compound formula {text!r}.')
    return list(groups[0].items())


def medium(name, rho='auto', table='Chantler total', kind='mirror'):
    """Resolve presets first. In stack lists Formula@density is also accepted."""
    if '@' in name:
        name, rho = name.rsplit('@', 1)
    if rho.lower() == 'auto':
        rho = density(name)
    if name not in CATALOGUE:
        elements, quantities = zip(*parse_compound(name))
    if rho == 'auto':
        raise ValueError(f'Enter a density in g/cm³ for {name}.')
    rho = float(rho)
    if not 0 < rho < np.inf:
        raise ValueError(f'Density for {name} must be positive and finite.')
    if name in CATALOGUE:
        cls, _ = CATALOGUE[name]
        return cls(rho=rho, kind=kind, table=table)
    return rm.Material(elements, quantities, name=name, rho=rho, kind=kind, table=table)


def plate_transmission(material, energy, normal, thickness):
    """Parallel faces, thickness in mm. Follow Plate.double_refract's direct ray."""
    n = material.get_refractive_index(energy).real
    cos2 = 1 - (1-normal**2)/n**2
    valid = (cos2 > 0) & (normal > 0)
    fields = np.zeros((2, len(energy)), complex)
    if valid.any():
        inside = np.sqrt(cos2[valid])
        e = energy[valid]
        front = material.get_amplitude(e, normal[valid])
        rear = material.get_amplitude(e, inside, fromVacuum=False)
        path_cm = 0.1*thickness/inside
        propagation = np.exp((1j*rear[3] - 0.5*rear[2])*path_cm)
        fields[:, valid] = np.asarray(front[:2])*np.asarray(rear[:2])*propagation
    return fields
