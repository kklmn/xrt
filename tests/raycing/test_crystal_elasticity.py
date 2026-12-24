"""Bent crystal defaults and explicit isotropic overrides."""
import unittest

import numpy as np

from xrt.backends.raycing.materials import crystals
from xrt.backends.raycing.materials.crystal import isPyTTE


@unittest.skipUnless(isPyTTE, 'pyTTE is unavailable')
class CrystalElasticityTests(unittest.TestCase):
    def test_default_laue_asymmetry(self):
        # Bent Laue elements pass alpha=None when no asymmetry is specified.
        crystal = crystals.Si(hkl=(1, 1, 1), t=.1, geom='Laue reflected')
        crystal.set_OE_properties(0., Rm=10000.)
        symmetric = crystal.djparams
        crystal.set_OE_properties(None, Rm=10000.)
        np.testing.assert_array_equal(crystal.djparams, symmetric)

    def test_fixed_shape_matches_wafer_frame(self):
        from xrt.backends.raycing.pyTTE_x.deformation import anisotropic_plate_fixed_shape
        from xrt.backends.raycing.pyTTE_x.elastic_tensors import (
            elastic_matrices, rotate_elastic_matrix)
        from xrt.backends.raycing.pyTTE_x.rotation_matrix import (
            inplane_rotation, rotate_asymmetry)

        # Solve the plane-stress problem directly, without a torque angle.
        # At unit z the imposed in-plane strain is (-1/Rm, -1/Rs, 0).
        for name in ('Si', 'Ge', 'GaAs'):
            base = .01*elastic_matrices(name)[1]
            for angle in (0., 23., 45., 90., -67.):
                rotation = inplane_rotation(angle) @ rotate_asymmetry(31.)
                S = rotate_elastic_matrix(base, 'S', rotation)
                for km, ks in ((.1, .1), (.1, -.1), (-.3, 0.), (.25, -.07)):
                    with self.subTest(crystal=name, angle=angle, km=km, ks=ks):
                        radii = [1e6/k if k else np.inf for k in (km, ks)]
                        actual = anisotropic_plate_fixed_shape(*radii, S, 500.)[-1]
                        compliance = S[:, [0, 1, 5]]
                        strain = np.array([-km, -ks, 0.])*1e-6
                        stress = np.linalg.solve(compliance[[0, 1, 5]], strain)
                        expected = (compliance @ stress)[[2, 4, 3]]
                        np.testing.assert_allclose(np.array(actual)[[0, 1, 3]],
                                                   expected, rtol=1e-12, atol=1e-21)

    def test_catalogue_uses_tabulated_tensors(self):
        from xrt.backends.raycing.pyTTE_x import Quantity, TTcrystal
        from xrt.backends.raycing.pyTTE_x.elastic_tensors import CRYSTALS

        for name in crystals.__all__:
            c = getattr(crystals, name)(hkl=(1, 1, 1), t=.1, geom='Laue reflected')
            if c.name not in CRYSTALS:
                continue
            with self.subTest(crystal=name):
                self.assertIsNone(c.nu)
                # Independently ask pyTTE for its default anisotropic solution.
                ref = TTcrystal(
                    crystal=name, xrt_crystal=c, hkl=c.hkl,
                    thickness=Quantity(100., 'um'),
                    asymmetry=Quantity(np.pi/2 + .07, 'rad'),
                    in_plane_rotation=Quantity(.3, 'rad'),
                    Rx=Quantity(5., 'm'), Ry=Quantity(-8., 'm'))
                self.assertEqual(ref.isotropy, 'anisotropic')
                c.set_OE_properties(.07, 5000., -8000., .3)
                np.testing.assert_allclose(c.djparams, ref.djparams,
                                           rtol=1e-12, atol=1e-20)

    def test_explicit_isotropic_override(self):
        for nu in (0., .27):
            with self.subTest(nu=nu):
                c = crystals.GaAs(nu=nu, t=.1)
                c.set_OE_properties(.07, 5000., -8000., .3)
                mer, sag = 1/5e6, -1/8e6
                expected = [nu/(1-nu)*(mer+sag), 0., mer, 0., sag]
                np.testing.assert_allclose(c.djparams, expected, rtol=1e-12)

    def test_no_implicit_isotropic_fallback(self):
        c = crystals.GaSb(t=.1)
        self.assertIsNone(c.nu)
        with self.assertRaisesRegex(NotImplementedError, 'Elastic constants'):
            c.set_OE_properties(0., 5000., None)
