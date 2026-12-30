"""Regression tests for movable screens on a shared beam."""
import unittest

from numpy.testing import assert_array_equal

from xrt.backends import raycing
from xrt.backends.raycing.apertures import RectangularAperture
from xrt.backends.raycing.detectors import DetectorScreen
from xrt.backends.raycing.screens import Screen
from xrt.backends.raycing.sources import Beam, GeometricSource
from xrt.backends.raycing.stages import LinearStage


class ScreenFlowTest(unittest.TestCase):
    def test_detector_records_hits_and_only_the_frame_blocks_rays(self):
        bl = raycing.BeamLine()
        stage = LinearStage(bl=bl, axis='x', center=(0, 10, 0),
                            positionMin=0, positionMax=50)
        frame = RectangularAperture(
            bl, mount=stage,
            blades=dict(left=-7.5, right=7.5, bottom=-5, top=5),
            outerLimits=dict(left=-10.5, right=10.5, bottom=-8, top=8))
        detector = DetectorScreen(bl, mount=stage, limPhysX=[-7.5, 7.5],
                                  limPhysY=[-5, 5])
        incoming = Beam(8)
        incoming.state[:] = [1, 2, 3, 1, 3, 1, 3, -17]
        incoming.x[:] = [-7.5, 0, 7.5, 8, 11, 0, 0, 0]
        incoming.z[:] = [-5, 0, 5, 0, 0, 6, -9, 0]
        for position, hits, blocked in ((0, 3, [3, 5]), (5, 4, [5]),
                                        (50, 0, []), (0, 3, [3, 5])):
            stage.position = position
            beam = Beam(copyFrom=incoming)
            frame.propagate(beam)
            detector.expose(beam, withHistogram=True)
            self.assertEqual(detector.image.sum(), hits)
            expected = incoming.state.copy()
            expected[blocked] = frame.lostNum
            assert_array_equal(beam.state, expected)

    def test_static_glow_keeps_shared_detector_input(self):
        model = raycing.BeamLine()
        source = GeometricSource(model, 'source', nrays=2, dx=0, dz=0)
        first = DetectorScreen(model, 'first', center=(50, 10, 0),
                               limPhysX=[-7.5, 7.5], limPhysY=[-5, 5])
        second = Screen(model, 'second', center=(0, 20, 0))
        model.flowU[source.uuid] = {'shine': {}}
        model.flowU[first.uuid] = {'expose': {
            'beam': source.uuid, 'withHistogram': True}}
        model.flowU[second.uuid] = {'expose': {'beam': source.uuid}}

        bl = raycing.BeamLine()
        bl.deserialize(model.export_to_json())
        bl.beamNamesDict.update(incident=(source.uuid, 'beamGlobal'),
                                first=(first.uuid, 'beamLocal'),
                                second=(second.uuid, 'beamLocal'))
        outDict = raycing.run_process_from_file(bl)
        bl.prepare_flow()
        paths, beams, _ = bl.export_to_glow()
        self.assertEqual([p[1] for p in paths[1:]], ['incident', 'incident'])
        self.assertEqual(bl.oesDict[first.uuid][0].image.sum(), 0)
        assert_array_equal(beams['firsttoGlobal'].state,
                           outDict['incident'].state)
        assert_array_equal(beams['secondtoGlobal'].state,
                           outDict['incident'].state)

    def test_repeated_flow_sorts_keep_coincident_elements_in_order(self):
        bl = raycing.BeamLine()
        source = GeometricSource(bl, 'source')
        frame = RectangularAperture(bl, 'frame', center=(0, 10, 0))
        screen = Screen(bl, 'screen', center=(0, 10, 0))
        bl.flowU[source.uuid] = {'shine': {}}
        bl.flowU[frame.uuid] = {'propagate': {'beam': source.uuid}}
        bl.flowU[screen.uuid] = {'expose': {'beam': source.uuid}}
        for _ in range(3):
            bl.sort_flow()
            self.assertEqual(list(bl.flowU),
                             [source.uuid, frame.uuid, screen.uuid])
