"""Merge reflections from a single source by ray index on one detector."""

import numpy as np

if __package__:
    from . import _spectrometer as spectrometer
else:
    import _spectrometer as spectrometer

from xrt.backends.raycing import run as rrun


def build_beamline(nrays=100_000, *, geometry=spectrometer.DEFAULT_GEOMETRY):
    beamline = spectrometer.build_spectrometer(geometry)
    directions = np.concatenate([spectrometer.crystal_directions(crystal)
                                 for crystal in beamline.oes])
    spectrometer.make_source(beamline, 'Shared source', nrays, directions)
    rrun.run_process = run_process
    return beamline


def run_process(beamline):
    # Shine once so every crystal sees the same rays in the same order.
    incident = beamline.sources[0].shine()
    reflected = [crystal.reflect(beam=incident)[0] for crystal in beamline.oes]

    # Each ray can hit at most one crystal in this geometry. The detector
    # receives one result per original ray index.
    detected = beamline.detector.expose(beam=reflected, onlyPositivePath=True)
    return {'beamSource': incident, 'beamDetector': detected}


def main():
    args = spectrometer.parse_args(__doc__)
    bl = build_beamline(geometry=args.geometry)
    bl = build_beamline(geometry='johansson')  # 'von-hamos', 'johann', 'johansson'
    if args.no_gui:
        detector = run_process(bl)['beamDetector']
        spectrometer.print_ray_counts(bl, detector)
    else:
        # Each branch also carries rays that pass over its crystal. Start
        # with the rays that hit so the branch and its footprint line up.
        bl.explore(sceneSettings={'rayFlag': [1, 2]})


if __name__ == '__main__':
    main()
