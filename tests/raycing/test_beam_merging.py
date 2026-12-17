import unittest

import numpy as np
from numpy.testing import assert_array_equal

from xrt.backends import raycing
from xrt.backends.raycing.apertures import RectangularAperture
from xrt.backends.raycing.screens import Screen
from xrt.backends.raycing.sources import Beam, GeometricSource
from xrt.backends.raycing.sources.beams import merge_beams


class BeamMergingTest(unittest.TestCase):
    def test_aligned_branches_choose_whole_rays(self):
        first = Beam(6, withAmplitudes=True)
        second = Beam(copyFrom=first)
        first.state[:] = [2, -1, 3, -1, -1, -1]
        second.state[:] = [-2, 3, 3, -2, -2, -2]
        first.path[:] = [1, 2, 3, 4, 5, 6]
        second.path[:] = [11, 12, 13, 14, 5, 1]
        first.x[:] = first.Es[:] = 1
        second.x[:] = second.Es[:] = 2
        first.parentId = 'first'
        second.parentId = 'second'

        merged, mapping = merge_beams([first, second])

        assert_array_equal(merged.state, [2, 3, 3, -1, -1, -2])
        assert_array_equal(merged.path, [1, 12, 13, 4, 5, 1])
        assert_array_equal(merged.x, [1, 2, 2, 1, 1, 2])
        assert_array_equal(merged.Es, [1, 2, 2, 1, 1, 2])
        assert_array_equal(mapping[0][1], [0, 3, 4])
        assert_array_equal(mapping[1][1], [1, 2, 5])
        self.assertIsNone(merged.parentId)

    def test_good_and_out_at_same_index_trigger_concatenation(self):
        first = Beam(2, forceState=1)
        second = Beam(copyFrom=first, forceState=2)
        second.x[:] = 13
        second.theta = np.array([0.5, 1.5])

        merged, mapping = merge_beams([first, second])

        assert_array_equal(merged.state, [1, 1, 2, 2])
        assert_array_equal(merged.x, [0, 0, 13, 13])
        assert_array_equal(merged.theta, [0, 0, 0.5, 1.5])
        self.assertEqual(mapping[1], (slice(None), slice(2, 4)))

    def test_independent_or_reordered_inputs_concatenate(self):
        first = Beam(2)
        first.state[:] = [1, -1]
        other = Beam(2)
        other.state[:] = [-2, 1]
        reordered = Beam(copyFrom=first).filter_by_index([1, 0])

        for second in (other, reordered):
            with self.subTest(second=second):
                merged, _ = merge_beams([first, second])
                assert_array_equal(merged.state, [1, -1, second.state[0], 1])

    def test_qook_alignment_does_not_replace_the_first_merged_ray(self):
        bl = raycing.BeamLine()
        bl.flowSource = 'Qook'

        def auto_align(element, beam):
            beam.state[0] = 1

        bl.auto_align = auto_align
        screen = Screen(bl, name='screen', center=(0, 20, 0))
        first = Beam(2)
        second = Beam(copyFrom=first)
        first.state[:] = [-1, 1]
        second.state[:] = [-2, -2]
        second.path[0] = 1

        result = screen.expose(beam=[first, second])

        assert_array_equal(result.state, [-1, 1])

    def test_screen_flow_sorts_and_preserves_concatenated_parent_slices(self):
        bl = raycing.BeamLine()
        first = GeometricSource(bl, name='first', nrays=2, dx=0, dz=0)
        second = GeometricSource(bl, name='second', nrays=3, dx=0, dz=0)
        screen = Screen(bl, name='screen', center=(0, 10, 0))
        sources = [second.uuid, first.uuid]
        bl.flowU.update([
            (screen.uuid, {'expose': {'beam': sources}}),
            (first.uuid, {'shine': {}}),
            (second.uuid, {'shine': {}}),
        ])

        bl.sort_flow()
        for element_id, operations in bl.flowU.items():
            for method, kwargs in operations.items():
                getattr(bl.oesDict[element_id][0], method)(**kwargs)

        result = bl.beamsDictU[screen.uuid]['beamLocal']
        self.assertEqual(list(bl.flowU)[-1], screen.uuid)
        self.assertEqual(bl.flowU[screen.uuid]['expose']['beam'], sources)
        self.assertEqual(len(result.state), 5)
        self.assertEqual(result._inputRayIndices, {
            second.uuid: (slice(None), slice(0, 3)),
            first.uuid: (slice(None), slice(3, 5)),
        })

    def test_aperture_branch_preserves_surviving_states_and_shared_input(self):
        bl = raycing.BeamLine()
        source = GeometricSource(bl, name='source', nrays=5)
        aperture = RectangularAperture(
            bl, name='aperture', center=(0, 10, 0),
            blades={'left': -1})
        screen = Screen(bl, name='screen', center=(0, 20, 0))
        incoming = Beam(5)
        incoming.parentId = source.uuid
        incoming.x[:] = [-2, 0, 5, 6, 7]
        incoming.state[:] = [1, 2, 2, 3, -91]
        bl.beamsDictU[source.uuid] = {'beamGlobal': incoming}
        bl.flowU[aperture.uuid] = {'propagate': {
            'beam': source.uuid, 'needNewGlobal': True}}
        bl.flowU[screen.uuid] = {'expose': {'beam': source.uuid}}

        limits = {'left': -3, 'right': 2, 'bottom': -1, 'top': 1}
        hint = raycing.get_argument_editor_hint(aperture, 'outerLimits')
        for bounds in (limits, {'x': [-3, 2], 'z': [-1, 1]}):
            with self.subTest(bounds=bounds):
                serialized = raycing.serialize_editor_value(bounds, hint)
                self.assertEqual(raycing.parametrize(serialized), limits)
                aperture.outerLimits = bounds
                self.assertEqual(aperture.outerLimits, limits)
                traveling, footprint = aperture.propagate(
                    beam=source.uuid, needNewGlobal=True)

                assert_array_equal(incoming.state, [1, 2, 2, 3, -91])
                assert_array_equal(
                    traveling.state, [aperture.lostNum, 2, 2, 3, -91])
                self.assertEqual(footprint.state[2], 3)

        aperture.outerLimits = {'left': -3, 'right': 2, 'bottom': None}
        incoming.z[1] = 5
        _, footprint = aperture.propagate(beam=source.uuid, needNewGlobal=True)
        self.assertEqual(footprint.state[1], 2)

        aperture.outerLimits = dict.fromkeys(limits)
        self.assertIsNone(aperture.outerLimits)
        self.assertEqual(
            raycing.serialize_editor_value(dict.fromkeys(limits), hint), 'None')

    def test_legacy_aperture_filters_a_shared_beam_before_auto_alignment(self):
        bl = raycing.BeamLine()
        bl.flowSource = 'Qook'
        source = GeometricSource(bl, name='source', nrays=2)
        aperture = RectangularAperture(
            bl, name='aperture', center=(0, 10, 0), blades={'left': 1})
        screen = Screen(bl, name='screen', center=(0, 20, 'auto'))
        beam = Beam(2, forceState=1)
        beam.parentId = source.uuid
        bl.beamsDictU[source.uuid] = {'beamGlobal': beam}
        bl.flowU[aperture.uuid] = {'propagate': {'beam': source.uuid}}
        bl.flowU[screen.uuid] = {'expose': {'beam': source.uuid}}

        aperture.propagate(beam=source.uuid)
        result = screen.expose(beam=source.uuid)

        assert_array_equal(beam.state, [aperture.lostNum, aperture.lostNum])
        assert_array_equal(result.state, beam.state)

    def test_merge_waits_for_in_place_slits_on_both_inputs(self):
        bl = raycing.BeamLine()
        bl.flowSource = 'Qook'
        for channel in ('first', 'second'):
            source = GeometricSource(bl, name=channel, nrays=2, dx=0, dz=0)
            slit = RectangularAperture(
                bl, name=channel + ' slit', center=(0, 10, 0),
                blades={'left': 100})
            bl.flowU[source.uuid] = {'shine': {}}
            bl.flowU[slit.uuid] = {'propagate': {'beam': source.uuid}}
        screen = Screen(bl, name='screen', center=(0, 20, 'auto'))
        sources = [bl.oenamesToUUIDs[name] for name in ('first', 'second')]
        bl.flowU[screen.uuid] = {'expose': {'beam': sources}}

        bl.sort_flow()
        for element_id, operations in bl.flowU.items():
            for method, kwargs in operations.items():
                getattr(bl.oesDict[element_id][0], method)(**kwargs)

        result = bl.beamsDictU[screen.uuid]['beamLocal']
        self.assertEqual(list(bl.flowU)[-1], screen.uuid)
        self.assertFalse(np.any(result.state > 0))
