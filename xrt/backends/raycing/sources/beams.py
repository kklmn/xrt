# -*- coding: utf-8 -*-
__author__ = "Konstantin Klementiev", "Roman Chernikov"
__date__ = "21 Jun 2022"

import numpy as np
import pickle
from uuid import uuid4
from ... import raycing

defaultEnergy = 9.0e3
allArguments = ('bl', 'name', 'center', 'pitch', 'roll', 'yaw', 'nrays',
                'eE', 'eI', 'eEspread', 'eSigmaX', 'eSigmaZ',
                'eEpsilonX', 'eEpsilonZ', 'betaX', 'betaZ',
                'distx', 'dx', 'disty', 'dy', 'distz', 'dz',
                'distxprime', 'dxprime', 'distzprime', 'dzprime',
                'w0',
                'xPrimeMax', 'zPrimeMax', 'minxprime', 'maxxprime',
                'minzprime', 'maxzprime',
                'xPrimeMaxAutoReduce', 'zPrimeMaxAutoReduce',
                'distE', 'energies', 'targetE', 'eMin', 'eMax', 'eN',
                'B0', 'rho', 'K', 'Kx', 'Ky', 'B0x', 'B0y', 'period',
                'n', 'phaseDeg', 'taper', 'R0',
                'polarization', 'filamentBeam',
                'uniformRayDensity', 'nx', 'nz', 'withCentralRay',
                'autoAppendToBL', 'customField', 'gp', 'gIntervals', 'nRK',
                'targetOpenCL', 'precisionOpenCL', 'fileName', 'totalFlux')


class BeamProxy(object):
    """An empty object to attach fields to it. With a simple instance of
    object() this is impossible but doable with an empty class."""
    basicAttrs = ['x', 'y', 'z', 'a', 'b', 'c', 'state', 'E', 'path',
                  'Es', 'Ep', 'Jss', 'Jpp', 'Jsp']
    # farAttrs = ['a', 'b', 'c', 'state', 'E', 'path',
    #             'Es', 'Ep', 'Jss', 'Jpp', 'Jsp']

    def __init__(self, copyFrom=None):
        self.parentId = None
        if copyFrom is None:
            return
        for attr in self.basicAttrs:
            setattr(self, attr, np.copy(getattr(copyFrom, attr)))

    # def filter_by_index(self, indarr):
    #     for attr in self.farAttrs:
    #         setattr(self, attr, np.copy(getattr(self, attr))[indarr])


class Beam(object):
    """Container for beam arrays and variables, see `listOfAttrs`.

    *x*, *y*, *z*: float
        Starting points of the rays.

    *a*, *b*, *c*: float
        Normalized vectors of ray directions (the source is responsible for
        the normalization).

    *E*: float
        Energy.

    *state*: int
        Per-ray propagation state. See :ref:`raycing-beam-categories`.

    *Jss*, *Jpp*, *Jsp*: float, float, complex
        Components of the coherency matrix.

    *Es*, *Ep*: complex
        S- and p-polarized field amplitudes (not always used).

    *path*: float
        Total path length from the source to the last impact point.

    *theta*: float
        Incidence angle.

    *order*: int
        Order of grating diffraction.

    If multiple reflections are considered:

    *nRefl*: int
        Number of reflections,

    *elevationD*: float
        Maximum elevation distance between the rays and the
        surface as the ray travels from one impact point to the next one,

    *elevationX*, *elevationY*, *elevationZ*: float
        Coordinates of the highest elevation points.

    If an OE uses a parametric representation:

    *s*, *phi*, *r*: float
        Arrays storing the impact points in the parametric coordinates.


    """
    listOfAttrs = ['x', 'y', 'z', 'sourceSIGMAx', 'sourceSIGMAz',
                   'filamentDX', 'filamentDZ', 'filamentDtheta',
                   'filamentDpsi', 'filamentDgamma',
                   'state', 'a', 'b', 'c', 'path',
                   'E', 'Jss', 'Jpp', 'Jsp', 'elevationD',
                   'elevationX', 'elevationY', 'elevationZ', 's',
                   'phi', 'r', 'theta', 'order', 'accepted',
                   'acceptedE', 'seeded', 'seededI', 'Es', 'Ep',
                   # 'area',
                   'nRefl', 'sourceWeight']

    def __init__(self, nrays=raycing.nrays, copyFrom=None, forceState=False,
                 withNumberOfReflections=False, withAmplitudes=False,
                 xyzOnly=False, bl=None):
        # Copies share their sampling identity. Filtering records the indices
        # in that original layout.
        self._rayLayoutId = (
            getattr(copyFrom, '_rayLayoutId', None) or str(uuid4()))
        self._rayIndices = getattr(copyFrom, '_rayIndices', None)
        # if type(copyFrom) == type(self):
        if hasattr(copyFrom, 'a') and hasattr(copyFrom, 'x'):
            try:
                for attr in self.listOfAttrs:
                    if hasattr(copyFrom, attr):
                        setattr(self, attr, np.copy(getattr(copyFrom, attr)))
                self.parentId = getattr(copyFrom, 'parentId', None)
#                if not withNumberOfReflections and hasattr(self, 'nRefl'):
#                    delattr(self, 'nRefl')
            except Exception as e:
                print(e)
                print("Can't copy beam from", copyFrom)
                copyFrom = None
        elif isinstance(copyFrom, raycing.basestring):
            try:
                if copyFrom.endswith('mat'):
                    import scipy.io as io
                    self.__dict__.update(io.loadmat(copyFrom))
                elif copyFrom.endswith('npy'):
                    self.__dict__.update(np.load(
                            copyFrom, allow_pickle=True).item())
                else:
                    pickleFile = open(copyFrom, 'rb')
                    self.__dict__.update(pickle.load(pickleFile))
                    pickleFile.close()
                for key in ['fromOE', 'toOE', 'parentId']:
                    if hasattr(self, key):
                        if bl is not None:
                            try:
                                setattr(self, key, bl.oesDict[getattr(
                                    self, key)][0])
                            except Exception as e:
                                print(e)
                                print("OEs cannot be resolved. This can cause "
                                      "errors in wave propagation routine.")
                                continue
                        else:
                            print(getattr(self, key), "cannot be resolved. Please provide the beamLine instance.")  # analysis:ignore

            except Exception as e:
                print(e)
                print("Can't load beam object from", copyFrom)
                copyFrom = None
                raise
        elif copyFrom is None:
            # coordinates of starting points
            nrays = np.int64(nrays)
            self.x = np.zeros(nrays)
            self.y = np.zeros(nrays)
            self.z = np.zeros(nrays)
            if not xyzOnly:
                self.sourceSIGMAx = 0.
                self.sourceSIGMAz = 0.
                self.filamentDtheta = 0.
                self.filamentDpsi = 0.
                self.filamentDgamma = 0.
                self.filamentDX = 0.
                self.filamentDZ = 0.
                self.state = np.zeros(nrays, dtype=np.int32)
                # components of direction
                self.a = np.zeros(nrays)
                self.b = np.ones(nrays)
                self.c = np.zeros(nrays)
                # total ray path
                self.path = np.zeros(nrays)
                # energy
                self.E = np.ones(nrays) * defaultEnergy
                # components of coherency matrix
                self.Jss = np.ones(nrays)
                self.Jpp = np.zeros(nrays)
                self.Jsp = np.zeros(nrays, dtype=complex)
                if withAmplitudes:
                    self.Es = np.zeros(nrays, dtype=complex)
                    self.Ep = np.zeros(nrays, dtype=complex)
        if isinstance(forceState, int) and not isinstance(forceState, bool):
            self.state[:] = forceState
        if not hasattr(self, 'parentId'):
            self.parentId = None

    def export_beam(self, fileName, fformat='npy'):
        """Saves the *beam* to a binary file. File format can be Numpy 'npy',
        Matlab 'mat' or python 'pickle'. Matlab format should not be used for
        future imports in xrt as it does not allow correct load."""
        outputDict = dict()
        outputDict.update(self.__dict__)
        for key in ['fromOE', 'toOE', 'parentId']:
            if hasattr(self, key):
                try:
                    outputDict[key] = getattr(self, key).name
                except Exception as e:
                    print(e)
                    continue

        if str(fformat).lower() in ['npy', 'np', 'numpy']:  # numpy compress
            try:
                if not fileName.endswith('npy'):
                    fileName += '.npy'
                np.save(fileName, outputDict)
            except Exception as e:
                print(e)
                print("Can't save the beam to", str(fileName))
        elif str(fformat).lower() in ['mat', 'matlab']:  # Matlab *.mat
            try:
                import scipy.io as io
                if not fileName.endswith('mat'):
                    fileName += '.mat'
                io.savemat(fileName, outputDict)
            except Exception as e:
                print(e)
                print("Can't save the beam to", str(fileName))
        else:  # pickle
            try:
                if not fileName.endswith('pickle'):
                    fileName += '.pickle'
                f = open(fileName, 'wb')
                pickle.dump(outputDict, f, protocol=2)
                f.close()
            except Exception as e:
                print(e)
                print("Can't save the beam to", str(fileName))

    def concatenate(self, beam):
        """Adds *beam* to *self*. Useful when more than one source is
        presented."""
        nself = len(self.x)
        if nself == 0:
            self.parentId = beam.parentId
            self._rayLayoutId = (
                getattr(beam, '_rayLayoutId', None) or str(uuid4()))
            self._rayIndices = getattr(beam, '_rayIndices', None)
        elif len(beam.x):
            self._rayLayoutId = str(uuid4())
            self._rayIndices = None
            if self.parentId != beam.parentId:
                # A merged beam has no unique producer for alignment.
                self.parentId = None

        self.state = np.concatenate((self.state, beam.state))
        self.x = np.concatenate((self.x, beam.x))
        self.y = np.concatenate((self.y, beam.y))
        self.z = np.concatenate((self.z, beam.z))
        self.a = np.concatenate((self.a, beam.a))
        self.b = np.concatenate((self.b, beam.b))
        self.c = np.concatenate((self.c, beam.c))
        self.path = np.concatenate((self.path, beam.path))
        self.E = np.concatenate((self.E, beam.E))
        self.Jss = np.concatenate((self.Jss, beam.Jss))
        self.Jpp = np.concatenate((self.Jpp, beam.Jpp))
        self.Jsp = np.concatenate((self.Jsp, beam.Jsp))

        if hasattr(self, 'nRefl') and hasattr(beam, 'nRefl'):
            self.nRefl = np.concatenate((self.nRefl, beam.nRefl))
        if hasattr(self, 'elevationD') and hasattr(beam, 'elevationD'):
            self.elevationD = np.concatenate(
                (self.elevationD, beam.elevationD))
            self.elevationX = np.concatenate(
                (self.elevationX, beam.elevationX))
            self.elevationY = np.concatenate(
                (self.elevationY, beam.elevationY))
            self.elevationZ = np.concatenate(
                (self.elevationZ, beam.elevationZ))
        if hasattr(self, 's') and hasattr(beam, 's'):
            self.s = np.concatenate((self.s, beam.s))
        if hasattr(self, 'phi') and hasattr(beam, 'phi'):
            self.phi = np.concatenate((self.phi, beam.phi))
        if hasattr(self, 'r') and hasattr(beam, 'r'):
            self.r = np.concatenate((self.r, beam.r))
        if hasattr(self, 'theta') and hasattr(beam, 'theta'):
            self.theta = np.concatenate((self.theta, beam.theta))
        if hasattr(self, 'order') and hasattr(beam, 'order'):
            self.order = np.concatenate((self.order, beam.order))
        if hasattr(self, 'sourceWeight') and hasattr(beam, 'sourceWeight'):
            nbeam = len(beam.x)
            if np.ndim(self.sourceWeight) == 0 and\
                    np.ndim(beam.sourceWeight) == 0:
                if self.sourceWeight == beam.sourceWeight:
                    pass
                else:
                    self.sourceWeight = np.concatenate((
                        np.full(nself, self.sourceWeight),
                        np.full(nbeam, beam.sourceWeight),
                    ))
            else:
                self.sourceWeight = np.concatenate((
                    np.broadcast_to(self.sourceWeight, nself),
                    np.broadcast_to(beam.sourceWeight, nbeam),
                ))
#            seeded = self.seeded + beam.seeded
#            self.accepted = (self.accepted / self.seeded +
#                             beam.accepted / beam.seeded) * seeded
#            self.acceptedE = (self.acceptedE / self.seeded +
#                              beam.acceptedE / beam.seeded) * seeded
#            self.seeded = seeded
#            self.seededI = self.seededI + beam.seededI
        if hasattr(self, 'Es') and hasattr(beam, 'Es'):
            self.Es = np.concatenate((self.Es, beam.Es))
            self.Ep = np.concatenate((self.Ep, beam.Ep))

    def filter_by_index(self, indarr):
        rayIndices = getattr(self, '_rayIndices', None)
        if rayIndices is None:
            rayIndices = np.arange(len(self.x))
        self._rayIndices = rayIndices[indarr]
        self.state = self.state[indarr]
        self.x = self.x[indarr]
        self.y = self.y[indarr]
        self.z = self.z[indarr]
        self.a = self.a[indarr]
        self.b = self.b[indarr]
        self.c = self.c[indarr]
        self.path = self.path[indarr]
        self.E = self.E[indarr]
        self.Jss = self.Jss[indarr]
        self.Jpp = self.Jpp[indarr]
        self.Jsp = self.Jsp[indarr]
        if hasattr(self, 'nRefl'):
            self.nRefl = self.nRefl[indarr]
        if hasattr(self, 'elevationD'):
            self.elevationD = self.elevationD[indarr]
            self.elevationX = self.elevationX[indarr]
            self.elevationY = self.elevationY[indarr]
            self.elevationZ = self.elevationZ[indarr]
        if hasattr(self, 's'):
            self.s = self.s[indarr]
        if hasattr(self, 'phi'):
            self.phi = self.phi[indarr]
        if hasattr(self, 'r'):
            self.r = self.r[indarr]
        if hasattr(self, 'theta'):
            self.theta = self.theta[indarr]
        if hasattr(self, 'order'):
            self.order = self.order[indarr]
        if hasattr(self, 'Es'):
            self.Es = self.Es[indarr]
            self.Ep = self.Ep[indarr]
        if hasattr(self, 'sourceWeight') and np.ndim(self.sourceWeight) > 0:
            self.sourceWeight = self.sourceWeight[indarr]
        return self

    def replace_by_index(self, indarr, beam):
        self.state[indarr] = beam.state[indarr]
        self.x[indarr] = beam.x[indarr]
        self.y[indarr] = beam.y[indarr]
        self.z[indarr] = beam.z[indarr]
        self.a[indarr] = beam.a[indarr]
        self.b[indarr] = beam.b[indarr]
        self.c[indarr] = beam.c[indarr]
        self.path[indarr] = beam.path[indarr]
        self.E[indarr] = beam.E[indarr]
        self.Jss[indarr] = beam.Jss[indarr]
        self.Jpp[indarr] = beam.Jpp[indarr]
        self.Jsp[indarr] = beam.Jsp[indarr]
        if hasattr(self, 'nRefl') and hasattr(beam, 'nRefl'):
            self.nRefl[indarr] = beam.nRefl[indarr]
        if hasattr(self, 'elevationD') and hasattr(beam, 'elevationD'):
            self.elevationD[indarr] = beam.elevationD[indarr]
            self.elevationX[indarr] = beam.elevationX[indarr]
            self.elevationY[indarr] = beam.elevationY[indarr]
            self.elevationZ[indarr] = beam.elevationZ[indarr]
        if hasattr(self, 's') and hasattr(beam, 's'):
            self.s[indarr] = beam.s[indarr]
        if hasattr(self, 'phi') and hasattr(beam, 'phi'):
            self.phi[indarr] = beam.phi[indarr]
        if hasattr(self, 'r') and hasattr(beam, 'r'):
            self.r[indarr] = beam.r[indarr]
        if hasattr(self, 'theta') and hasattr(beam, 'theta'):
            self.theta[indarr] = beam.theta[indarr]
        if hasattr(self, 'order') and hasattr(beam, 'order'):
            self.order[indarr] = beam.order[indarr]
        if hasattr(self, 'Es') and hasattr(beam, 'Es'):
            self.Es[indarr] = beam.Es[indarr]
        if hasattr(self, 'Ep') and hasattr(beam, 'Ep'):
            self.Ep[indarr] = beam.Ep[indarr]
        return self

    def filter_good(self):
        return self.filter_by_index(self.state == 1)

    def absorb_intensity(self, inBeam, sign=1):
        self.Jss = (inBeam.Jss - self.Jss) * sign
        self.Jpp = (inBeam.Jpp - self.Jpp) * sign
        self.Jsp = (inBeam.Jsp - self.Jsp) * sign
        self.displayAsAbsorbedPower = True

    def add_wave(self, wave, sign=1):
        self.Es += sign*wave.Es
        self.Ep += sign*wave.Ep
        self.Jss = (self.Es * self.Es.conjugate()).real
        self.Jpp = (self.Ep * self.Ep.conjugate()).real
        self.Jsp = self.Es * self.Ep.conjugate()

    def project_energy_to_band(self, EnewMin, EnewMax):
        """Uniformly projects the energy array self.E to a new band determined
        by *EnewMin* and *EnewMax*. This function is useful for simultaneous
        ray tracing of white beam and monochromatic beam parts of a beamline.
        """
        EoldMin = np.min(self.E)
        EoldMax = np.max(self.E)
        if EoldMin >= EoldMax:
            return
        self.E[:] = EnewMin +\
            (self.E-EoldMin) / (EoldMax-EoldMin) * (EnewMax-EnewMin)

    def make_uniform_energy_band(self, EnewMin, EnewMax):
        """Makes a uniform energy distribution. This function is useful for
        simultaneous ray tracing of white beam and monochromatic beam parts of
        a beamline.
        """
        self.E[:] = np.random.uniform(EnewMin, EnewMax, len(self.E))

    def diffract(self, wave):
        from .. import waves as rw
        return rw.diffract(self, wave)


def merge_beams(beams):
    """Merge a nonempty sequence of beams in a common coordinate frame.

    Return the new :class:`~xrt.backends.raycing.sources.Beam` and a list of
    index pairs that map each input to its contribution to the output.

    **Choosing the merge mode**

    The function creates one output ray per index when all four conditions
    hold.

    1. Every beam has the same ray layout ID. The ID identifies the original
       ray sampling and is inherited by beam copies.
    2. Every beam has the same number of rays.
    3. Every beam has the same original ray indices in the same order.
       ``Beam.filter_by_index`` records the original indices. An
       unfiltered beam uses the index sequence ``0, 1, ...``.
    4. At each index, at most one input is ``good`` (state 1) or ``out``
       (state 2). Both states count toward the same overlap check.

    If any condition fails, the function concatenates every ray from every
    beam in input order, including dead rays and any rays at overlapping
    indices. A single overlap switches the whole merge to concatenation.
    The concatenated beam has a new ray layout ID.

    **Selecting a ray at each index**

    When the inputs can be merged by index, the following criteria apply in
    order. See :ref:`raycing-beam-categories` for the ray state definitions.

    1. Take the ``good`` or ``out`` ray, if present.
    2. Otherwise, take the ``over`` ray (state 3) with the longest ``path``,
       if present.
    3. Otherwise, take the dead ray (negative state) with the shortest
       ``path``, if present.
    4. For all other states, including ``undefined`` (state 0), take the ray
       from the earliest input.

    Equal paths within the same priority keep the earliest input. Path
    comparisons are strict, so a comparison involving NaN also keeps the
    current candidate. The output keeps the selected ray's exact state and
    copies its per-ray fields together. For example, aligned inputs with
    states ``[1, -2, 3]`` and ``[-4, 2, 3]`` produce ``[1, 2, 3]`` with
    the longer path at index 2. If the second input also had state 2 at
    index 0, all six rays would be concatenated.

    **Output fields and ray correspondence**

    Per-ray fields come from :attr:`~xrt.backends.raycing.sources.Beam.listOfAttrs`.
    If at least one input has a field with one value per ray, missing or
    mis-sized values in other inputs are filled with zeros. If any input
    provides ``sourceWeight``, scalar weights are broadcast and missing
    weights are filled with 1. Beam-wide values copied by the constructor
    come from the first input. The output has a ``parentId`` of ``None`` when
    input parent IDs differ.

    Each returned ``(input_index, output_index)`` pair corresponds to one
    input beam, in input order. For a merge by index, both arrays contain
    the indices selected from that input. For concatenation, the pair maps
    the entire input to its contiguous output slice. Glow uses these pairs
    to connect the corresponding rays through the merge.
    """
    first = beams[0]
    counts = [len(beam.state) for beam in beams]
    layout = getattr(first, '_rayLayoutId', None)
    aligned = layout is not None and all(
        getattr(beam, '_rayLayoutId', None) == layout and
        len(beam.state) == counts[0] for beam in beams[1:])
    if aligned and any(
            getattr(beam, '_rayIndices', None) is not None for beam in beams):
        indices = [getattr(beam, '_rayIndices', None) for beam in beams]
        indices = [np.arange(count) if index is None else index
                   for index, count in zip(indices, counts)]
        aligned = all(np.array_equal(indices[0], index) for index in indices[1:])

    good = [(beam.state == 1) | (beam.state == 2) for beam in beams]
    concatenate = not aligned or np.any(np.count_nonzero(good, axis=0) > 1)
    result = Beam(copyFrom=first)
    if concatenate:
        result._rayLayoutId = str(uuid4())
        result._rayIndices = None
        offsets = np.cumsum([0] + counts)
        mapping = [(slice(None), slice(start, stop))
                   for start, stop in zip(offsets[:-1], offsets[1:])]
    else:
        winner = np.zeros(counts[0], dtype=np.intp)
        bestPath = first.path.copy()

        def priority(state, isGood):
            return np.select([isGood, state == 3, state < 0], [3, 2, 1])

        bestPriority = priority(first.state, good[0])
        for i, (beam, isGood) in enumerate(zip(beams[1:], good[1:]), 1):
            rank = priority(beam.state, isGood)
            take = (rank > bestPriority) | ((rank == bestPriority) & (
                ((rank == 2) & (beam.path > bestPath)) |
                ((rank == 1) & (beam.path < bestPath))))
            winner[take] = i
            bestPath[take] = beam.path[take]
            bestPriority[take] = rank[take]
        mapping = [(indices, indices) for indices in
                   (np.flatnonzero(winner == i) for i in range(len(beams)))]

    for attr in Beam.listOfAttrs:
        fields = [getattr(beam, attr, None) for beam in beams]
        exemplar = next((np.asarray(field) for field, count in zip(fields, counts)
                         if np.ndim(field) and len(field) == count), None)
        if exemplar is None and attr != 'sourceWeight':
            continue
        if all(field is None for field in fields):
            continue
        if attr == 'sourceWeight':
            fields = [np.broadcast_to(1 if field is None else field, count)
                      for count, field in zip(counts, fields)]
        else:
            fields = [
                np.zeros((count,) + exemplar.shape[1:], dtype=exemplar.dtype)
                if not np.ndim(field) or len(field) != count
                else np.asarray(field)
                for count, field in zip(counts, fields)]
        if concatenate:
            value = np.concatenate(fields)
        else:
            value = np.empty_like(fields[0], dtype=np.result_type(*fields))
            for field, (source, target) in zip(fields, mapping):
                value[target] = field[source]
        setattr(result, attr, value)

    if any(beam.parentId != first.parentId for beam in beams[1:]):
        result.parentId = None
    return result, mapping


def copy_beam(
        beamTo, beamFrom, indarr, includeState=False, includeJspEsp=True):
    """Copies arrays of *beamFrom* to arrays of *beamTo*. The slicing of the
    arrays is given by *indarr*."""
    beamTo.x[indarr] = beamFrom.x[indarr]
    beamTo.y[indarr] = beamFrom.y[indarr]
    beamTo.z[indarr] = beamFrom.z[indarr]
    beamTo.a[indarr] = beamFrom.a[indarr]
    beamTo.b[indarr] = beamFrom.b[indarr]
    beamTo.c[indarr] = beamFrom.c[indarr]
    beamTo.path[indarr] = beamFrom.path[indarr]
    beamTo.E[indarr] = beamFrom.E[indarr]
    if includeState:
        beamTo.state[indarr] = beamFrom.state[indarr]
    if hasattr(beamFrom, 'nRefl') and hasattr(beamTo, 'nRefl'):
        beamTo.nRefl[indarr] = beamFrom.nRefl[indarr]
    if hasattr(beamFrom, 'order'):
        beamTo.order = beamFrom.order
    if hasattr(beamFrom, 'elevationD') and hasattr(beamTo, 'elevationD'):
        beamTo.elevationD[indarr] = beamFrom.elevationD[indarr]
        beamTo.elevationX[indarr] = beamFrom.elevationX[indarr]
        beamTo.elevationY[indarr] = beamFrom.elevationY[indarr]
        beamTo.elevationZ[indarr] = beamFrom.elevationZ[indarr]
    if hasattr(beamFrom, 'accepted'):
        beamTo.accepted = beamFrom.accepted
        beamTo.acceptedE = beamFrom.acceptedE
        beamTo.seeded = beamFrom.seeded
        beamTo.seededI = beamFrom.seededI
    if hasattr(beamTo, 'area'):
        beamTo.area = beamFrom.area
    if includeJspEsp:
        beamTo.Jss[indarr] = beamFrom.Jss[indarr]
        beamTo.Jpp[indarr] = beamFrom.Jpp[indarr]
        beamTo.Jsp[indarr] = beamFrom.Jsp[indarr]
        if hasattr(beamFrom, 'Es') and hasattr(beamTo, 'Es'):
            beamTo.Es[indarr] = beamFrom.Es[indarr]
            beamTo.Ep[indarr] = beamFrom.Ep[indarr]


def rotate_coherency_matrix(beam, indarr, roll):
    r"""Rotates the coherency matrix :math:`J`:

    .. math::

        J = \left( \begin{array}{ccc}
        J_{ss} & J_{sp} \\
        J^*_{sp} & J_{pp}\end{array} \right)

    by angle :math:`\phi` around the beam direction as :math:`J' = R_{\phi}
    J R^{-1}_{\phi}` with the rotation matrix :math:`R_{\phi}` defined as:

    .. math::

        R_{\phi} = \left( \begin{array}{ccc}
        \cos{\phi} & \sin{\phi} \\
        -\sin{\phi} & \cos{\phi}\end{array} \right)
    """
#    if (roll == 0).all():
#        return beam.Jss[indarr], beam.Jpp[indarr], beam.Jsp[indarr]
    c = np.cos(roll)
    s = np.sin(roll)
    c2 = c**2
    s2 = s**2
    cs = c * s
    JssN = beam.Jss[indarr]*c2 + beam.Jpp[indarr]*s2 +\
        2*beam.Jsp[indarr].real*cs
    JppN = beam.Jss[indarr]*s2 + beam.Jpp[indarr]*c2 -\
        2*beam.Jsp[indarr].real*cs
    JspN = (beam.Jpp[indarr]-beam.Jss[indarr])*cs +\
        beam.Jsp[indarr].real*(c2-s2) + beam.Jsp[indarr].imag*1j
    return JssN, JppN, JspN
