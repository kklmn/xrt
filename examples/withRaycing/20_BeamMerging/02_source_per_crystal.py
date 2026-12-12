"""Concatenate reflections from independent sources on one detector."""

import numpy as np

if __package__:
    from . import _spectrometer as spectrometer
else:
    import _spectrometer as spectrometer

from xrt.backends.raycing import run as rrun


def build_beamline(rays_per_crystal=6_000, *,
                   geometry=spectrometer.DEFAULT_GEOMETRY):
    beamline = spectrometer.build_spectrometer(geometry)
    for crystal in beamline.oes:
        x, y, z = crystal.center
        # These angles rotate the source's local +Y axis toward the crystal.
        pitch = np.arctan2(z, y)
        yaw = -np.arctan2(x, np.hypot(y, z))
        spectrometer.make_source(
            beamline, f'{crystal.name} source', rays_per_crystal,
            spectrometer.crystal_directions(crystal), pitch=pitch, yaw=yaw)
    rrun.run_process = run_process
    return beamline


def run_process(beamline):
    reflected = []
    beams = {}
    for source, crystal in zip(beamline.sources, beamline.oes):
        incident = source.shine()
        beams[source.name] = incident
        reflected.append(crystal.reflect(beam=incident)[0])

    # Each source samples its own rays. The detector concatenates the
    # reflections in the input order.
    beams['beamDetector'] = beamline.detector.expose(
        beam=reflected, onlyPositivePath=True)
    return beams


def main():
    args = spectrometer.parse_args(__doc__)
    bl = build_beamline(geometry=args.geometry)
    if args.no_gui:
        detector = run_process(bl)['beamDetector']
        spectrometer.print_ray_counts(bl, detector)
    else:
        bl.explore()


if __name__ == '__main__':
    main()
