"""Direct substrate transmission and the top interface in the OpenCL recursion."""
import unittest

import numpy as np

from xrt.backends.raycing import materials as rm, myopencl as mcl
from xrt.backends.raycing.physconsts import CHBAR


class TestMultilayerTransmission(unittest.TestCase):
    def test_uniform_slab(self):
        # Matching the layers and substrate leaves two vacuum interfaces.
        n = 0.995
        m = rm.Material('Si', rho=2.33, refractiveIndex=n + 0j)
        plate = rm.Multilayer(m, 25., m, 15., 3, m, geom='transmitted',
                              substThickness=70.)
        energy = np.linspace(500, 700, 11)
        normal = np.full_like(energy, .4)
        q = np.sqrt(normal**2 + 2*(n-1))
        p = np.exp(1j*energy/CHBAR*q*(70 + 3*40))
        direct = plate.get_amplitude(energy, normal, singlePass=True)
        coherent = plate.get_amplitude(energy, normal)
        for i, y in enumerate((q, q/n**2)):
            r = (normal-y)/(normal+y)
            expected = (1-r**2)*p
            np.testing.assert_allclose(direct[i], expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(coherent[i], expected/(1-r**2*p**2),
                                       atol=1e-12, rtol=0)

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_opencl_keeps_top_layer(self):
        from xrt.backends.raycing.materials import elemental
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not getattr(ucl, 'cl_program', ()):
            self.skipTest('No OpenCL device')
        plate = rm.Multilayer(elemental.C(), 52.5, elemental.Cr(), 52.5, 5,
                              elemental.Si(), geom='transmitted', substThickness=130.)
        energy = np.linspace(750, 1050, 17)
        normal = np.linspace(.4, .9, len(energy))
        for single in (True, False):
            expected = plate.get_amplitude(energy, normal, singlePass=single)
            actual = plate.get_amplitude(energy, normal, singlePass=single, ucl=ucl)
            np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)


if __name__ == '__main__':
    unittest.main()
