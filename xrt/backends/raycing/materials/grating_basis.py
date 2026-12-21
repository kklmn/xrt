"""Per-ray Bethe estimates shared by the NumPy and OpenCL grating solvers.

The thresholds match xrtReflectivityWeb/gratingBasis.js. They are empirical
convergence margins. All predictions use the unrounded incident geometry
and susceptibilities, before batching rays or converting them to FP32.
"""

import numpy as np


def _incidence(normal, tangent, step, harmonic):
    # Orient the grating vector along the incident projection. The cutoff
    # r = (1 - cos(theta))/step needs a cancellation-free grazing form.
    order = np.where(tangent[:, None] < 0, -harmonic, harmonic)
    t = abs(tangent[:, None])
    z = normal[:, None]
    step = step[:, None]
    return z, t, step, order, z*z/((1+t)*step)


def reduced_widths(normal, tangent, step, harmonic, contrast, aspect, angles):
    """Number of explicit orders, excluding both perturbative quartets."""
    z, t, step, order, r = _incidence(normal, tangent, step, harmonic)
    shift = order*step
    # Factor D_j - D_(j+1) near both incident and outgoing waves. Keep
    # the envelope as well as the first harmonic for narrow grooves.
    spacing = np.maximum(0., 2*np.minimum(t, t+shift)-step)*step
    envelope = np.divide(contrast[:, None], np.pi*spacing,
                         out=np.full_like(spacing, np.inf), where=spacing > 0)
    if angles is None:
        coupling = envelope*np.sin(np.pi*aspect)
        tolerance = np.where(order == 0, .17, np.where(order == -1, .24, .5))
        narrow = (r < .95) | ((coupling < tolerance) & (envelope < .65))
        width = np.select([coupling > 2.5, narrow, (r > 4) & (envelope > 1.2)],
                          [16, 8, 16], default=12)
    else:
        front, back = np.tan(angles)
        aspect = front/(front+back)
        # Cover the Fourier peaks on both facets and account for the
        # mixed derivative in the translated height coordinate.
        exit_wave = np.sqrt(np.maximum(0., z*z-shift*(2*t+shift)))
        larger = np.maximum(z, exit_wave)
        coupling = np.sin(np.pi*aspect)*np.maximum(
            envelope, larger*(front+back)/(np.pi*step))
        extent = larger*max(front, back)/step + 2*np.maximum(0, abs(order)-1)
        width = np.select([
            r >= 9, (abs(order) <= 1) & (r < .7) & (coupling < 2),
            (extent < 12) & (coupling < 2.85),
            (extent < 14) & (coupling < 3.2),
            (extent < 16.5) & (coupling < 3.9)],
            [28, 8, 12, 16, 20], default=24)
    return np.where((order > r+1e-8) | (aspect == 1), 8, width)


def stack_widths(normal, tangent, step, harmonic, k, aspect, bottom, top,
                 bottom_width, top_width, pairs, etched, transmit, lossless=False):
    """Symmetric Fourier half-width for a periodic bilayer grating."""
    z, t, step, order, r = _incidence(normal, tangent, step, harmonic)
    extent = np.maximum(r, r-order)
    contrast = np.maximum(abs(bottom), abs(top))[:, None]
    # Sum squared Bethe ratios from both sources to the first omitted
    # orders. Accumulate one harmonic at a time for large ray batches.
    d = np.arange(16+np.max(abs(order), initial=0))
    harmonics = abs(aspect*np.sinc(aspect*d))
    tail = np.zeros_like(order, dtype=float)
    for source in (0, order):
        for n in range(8, 16):
            for q in (-n, n):
                spacing = abs((q-source)*step*(2*t+(q+source)*step))
                coupling = contrast*harmonics[abs(q-source)]
                ratio = np.divide(coupling, spacing, out=np.ones_like(spacing),
                                  where=spacing != 0)
                tail += ratio**2
    tail = np.sqrt(tail)

    # Refracted incidence and exit in bilayer Bragg units. Both the
    # thicknesses and the inverse wave number are in angstroms here.
    period = bottom_width+top_width
    mean = (bottom_width*bottom.real + top_width*top.real)[:, None]/period
    if etched:
        mean *= aspect
    scale = period*k[:, None]/np.pi
    shift = order*step
    incident = scale*np.sqrt(np.maximum(0., z*z+mean))
    exit_wave = scale*np.sqrt(np.maximum(0., z*z-shift*(2*t+shift)+mean))
    peak = np.maximum(1., np.floor((incident+exit_wave)/2+.5))
    margin = .06+1/pairs
    high = np.maximum(incident, exit_wave)
    bragg = (np.minimum(incident, exit_wave) < peak+margin) & (high > peak-margin)
    first = np.divide(contrast*harmonics[1], 2*step*t,
                      out=np.full_like(t, np.inf), where=t != 0)
    # A lossless stack must use one Fourier space for reflection and
    # transmission. Take the larger of the two predictions for both.
    through = (transmit | lossless) & etched
    reflect = (not transmit) | lossless
    wide = extent >= 7
    width = np.select([
        (wide & bragg & (peak > 1)) | (through & (extent >= 5) & (tail > .016)),
        (reflect & bragg & ((not etched) | wide)) |
        (through & (extent >= 4)) | (abs(order) >= 5),
        through & ((high > .75) | (first > .4)),
        (wide & (tail > .04)) | (bragg & (tail > .018)) | (tail > .095)],
        [15, 11, 9, 8], default=7)
    return np.where((order > r+1e-8) | (aspect == 1), 7, width)


def groups(active, widths):
    """Group equal predictions, preserving ray and output-column indices."""
    for width in np.unique(widths[active]) if widths is not None else (None,):
        keep = active if width is None else active & (widths == width)
        rows = np.flatnonzero(keep.any(axis=1))
        if rows.size:
            yield width, rows, keep[rows]
