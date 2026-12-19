"""Paired focal spot comparison for 04_sagittal_bending.py."""
import argparse
import csv
from pathlib import Path

import numpy as np


def trace_volume(bl, beam, mode, seed):
    plate = bl.lauePlate02
    plate.material.volumetricDiffraction = mode
    np.random.seed(seed)
    reflected, local = plate.reflect(beam)
    folded, _ = bl.Mirror02.reflect(reflected)
    near = bl.screen02n.expose(folded)
    far = bl.screen02f.expose(folded)
    good = (near.state == 1) & (far.state == 1)
    weight = (far.Jss + far.Jpp)[good]
    if not weight.sum() > 0:
        raise ValueError('No reflected beam on the two screens')
    # Continue the rays in free space from the far screen. Transverse
    # positions are in micrometres and propagation distances are in mm.
    pos = np.array([far.x[good], far.z[good]])*1e3
    slope = np.array([far.a[good], far.c[good]])*1e3/far.b[good]
    centered = pos - np.average(pos, axis=1, weights=weight)[:, None]
    delta = slope - np.average(slope, axis=1, weights=weight)[:, None]
    far_y = bl.screen02f.center[1]-plate.center[1]
    waist = far_y - ((centered*delta) @ weight)/((delta*delta) @ weight)
    return dict(weight=weight, depth=local.laueDepth[good]*1e3,
                near=np.array([near.x[good], near.z[good]])*1e3,
                position=pos, slope=slope, far_y=far_y, waist=waist)


def spot(trace, distance):
    return trace['position'] + (distance-trace['far_y'])*trace['slope']


def widths(values, weight):
    center = np.average(values, axis=1, weights=weight)
    return np.sqrt(np.average((values-center[:, None])**2, axis=1, weights=weight))


def compare(build_beamline, count, radius, energy):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--rays', type=int, default=count)
    parser.add_argument('--radius', type=float, default=radius,
                        help='Magnitude of negative meridional radius in mm')
    parser.add_argument('--target', default=None, help='OpenCL target, default NumPy')
    parser.add_argument('--precision', choices=('float32', 'float64'), default='float32')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output', type=Path, default=Path('sagittal_spots'))
    args = parser.parse_args()
    if args.rays < 2 or args.radius <= 0:
        parser.error('Choose at least two rays and a positive radius magnitude')
    np.random.seed(args.seed)
    bl = build_beamline(args.rays, args.radius, args.target, args.precision)
    bl.alignE = energy
    beam = bl.geometricSource02.shine()
    modes = ('uniform', 'uniform-reduced', 'reduced')
    traces = []
    for mode in modes:
        traces.append(trace_volume(bl, beam, mode, args.seed+1))
        bl.autoAlignEnabled = False

    # Keep the two original screens and find the two distinct waists
    # of the matched uniform control by minimizing the weighted variance.
    plate = bl.lauePlate02
    planes = dict(near=bl.screen02n.center[1]-plate.center[1], far=traces[1]['far_y'],
                  sagittal=traces[1]['waist'][0], meridional=traces[1]['waist'][1])
    with args.output.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['mode', 'plane', 'distance_mm', 'flux_per_incident_ray',
                         'rms_x_um', 'rms_z_um', 'rms_depth_um',
                         'own_x_waist_mm', 'own_z_waist_mm'])
        for mode, trace in zip(modes, traces):
            weight = trace['weight']
            depth = widths(trace['depth'][None, :], weight)[0]
            for name, distance in planes.items():
                coords = trace['near'] if name == 'near' else spot(trace, distance)
                x, z = widths(coords, weight)
                writer.writerow([mode, name, distance, weight.sum()/args.rays,
                                 x, z, depth, *trace['waist']])
                print(f'{mode:16s} {name:12s} {distance:9.2f} mm'
                      f'   RMS x {x:9.5f} um   RMS z {z:9.5f} um')
    plot(traces, planes, plate, args.rays, args.output.with_suffix('.png'))


def plot(traces, planes, plate, count, filename):
    from matplotlib.figure import Figure
    from matplotlib.colors import PowerNorm
    from scipy.ndimage import gaussian_filter

    titles = ('Uniform · local reflectivity', 'Uniform · reduced reflectivity',
              'Branch depth · reduced reflectivity')
    fig = Figure(figsize=(13, 11), layout='constrained')
    axes = fig.subplots(4, 3, gridspec_kw=dict(height_ratios=[0.55, 1, 1, 1]))
    fig.suptitle(f'Si(111) at 30 keV   /   {count:,} incident rays   /   '
                 f'Rm = {plate.Rm/1000:g} m   /   Rs = {plate.Rs/1000:g} m', fontsize=16)
    for ax, trace, title in zip(axes[0], traces, titles):
        ax.set_title(f'{title}\n{trace["weight"].sum()/count:.2%} of incident flux',
                     fontsize=11, pad=9)
        ax.hist(trace['depth'], bins=60, range=(0., plate.material.t*1e3),
                weights=trace['weight']/trace['weight'].sum()*100, color='#236988')
        ax.set(xlabel='Effective depth (µm)', xlim=(0., plate.material.t*1e3))
    axes[0, 0].set_ylabel('Flux per bin (%)')
    ymax = max(a.get_ylim()[1] for a in axes[0])
    for ax in axes[0]:
        ax.set_ylim(0, ymax)
    for row, plane in enumerate(('far', 'sagittal', 'meridional'), start=1):
        distance = planes[plane]
        spots = [spot(trace, distance) for trace in traces]
        sizes = [widths(s, t['weight']) for s, t in zip(spots, traces)]
        # A single origin and common scales for all models in the same row.
        center = np.average(spots[1], axis=1, weights=traces[1]['weight'])
        scale = np.array([1000. if plane == 'sagittal' else 1., 1.])
        unit = 'nm' if plane == 'sagittal' else 'µm'
        bounds = 3.5*np.max(sizes, axis=0)*scale
        histograms = []
        for positions, trace in zip(spots, traces):
            x, z = (positions-center[:, None])*scale[:, None]
            hist, xe, ze = np.histogram2d(x, z, bins=140, weights=trace['weight'],
                                          range=[(-b, b) for b in bounds])
            histograms.append(gaussian_filter(hist.T, 1.2))
        norm = PowerNorm(0.5, vmin=0., vmax=np.max(histograms))
        for ax, hist, size in zip(axes[row], histograms, sizes):
            ax.imshow(hist, extent=[xe[0], xe[-1], ze[0], ze[-1]], origin='lower',
                      aspect='auto', cmap='magma', norm=norm)
            ax.set_title(f'RMS x {size[0]*scale[0]:.2f} {unit}   ·   '
                         f'RMS z {size[1]:.2f} µm', fontsize=10)
            ax.set_xlabel(f'x ({unit})')
        axes[row, 0].set_ylabel(f'{plane.capitalize()} · {distance/1000:.3f} m\nz (µm)')
    fig.savefig(filename, dpi=150)
