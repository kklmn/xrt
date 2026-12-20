"""Bent crystal defaults and explicit isotropic overrides."""
import unittest

import numpy as np

from xrt.backends.raycing.materials import crystals
from xrt.backends.raycing.materials.crystal import isPyTTE


@unittest.skipUnless(isPyTTE, 'pyTTE is unavailable')
class CrystalElasticityTests(unittest.TestCase):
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
