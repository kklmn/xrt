"""Optional WebGPU compute runner for raycing.

Install with ``pip install "xrt[wgpu]"``. Reuse one runner per scan worker::

    gpu = XRT_WGPU()
    rs, rp, mu, k = mirror.get_amplitude(energy, sin_theta, ucl=gpu)
    rs, rp = multilayer.get_amplitude(energy, sin_theta, ucl=gpu)
    s, p = crystal.get_amplitude_pytte_wgpu(energy, -sin_theta, Ry=250., ucl=gpu)
    s, p = grating.get_amplitude(energy, sin_theta, rho=800., depth=85e-6,
                                 aspect=0.6, order=[0, -1], ucl=gpu)

Pass a key from list_all_devices() as targetWGPU to select an adapter,
or supply an existing wgpu.GPUDevice. Importing this module does not
initialize any graphics API.
"""
from pathlib import Path

import numpy as np


def _wgpu():
    try:
        import wgpu
    except ImportError as exc:
        raise ImportError('Install the optional xrt[wgpu] dependency.') from exc
    return wgpu


def list_all_devices():
    """Distinguish devices with the same name exposed by different backends."""
    devices = {}
    for adapter in _wgpu().gpu.enumerate_adapters_sync():
        info = adapter.info
        name = f"{info['device']} ({info['backend_type']})"
        devices[name] = adapter
    return devices


def _batch_limit(limits, workgroup, stride, shared_bytes):
    binding = min(limits['max-buffer-size'],
                  limits['max-storage-buffer-binding-size'])
    if shared_bytes > binding or stride > binding:
        raise ValueError('Input exceeds the WebGPU storage binding limit.')
    return min(binding // stride,
               limits['max-compute-workgroups-per-dimension'] * workgroup)


# Two complex amplitudes, a u32 status and padding to vec2f alignment.
_RESULT = np.dtype([('s', '<c8'), ('p', '<c8'), ('status', '<u4'), ('pad', 'V4')])
_LAYER = np.dtype([('land', '<c8'), ('groove', '<c8'), ('optical_length', '<f4'),
                   ('pad', 'V4')])
_GRATING_RAY = np.dtype([('normal', '<f4'), ('tangent', '<f4'), ('step', '<f4'),
                         ('incident', '<f4'), ('substrate', '<c8'),
                         ('layers', _LAYER, 3)])
_STACK_LAYER = np.dtype([('width', '<f4'), ('land', '<u4'), ('groove', '<u4'),
                         ('repeats', '<u4')])


class XRT_WGPU:
    """Synchronous FP32 material solver. Buffers are reused between calls."""

    cl_precisionF = np.float32
    cl_precisionC = np.complex64

    def __init__(self, targetWGPU='auto', *, device=None, workgroup_size=None,
                 batch_size=262144):
        wgpu = _wgpu()
        if device is None:
            if targetWGPU == 'auto':
                adapter = wgpu.gpu.request_adapter_sync(
                    power_preference='high-performance')
            else:
                adapter = list_all_devices().get(targetWGPU)
            if adapter is None:
                raise RuntimeError(f'No WebGPU adapter for {targetWGPU!r}.')
            device = adapter.request_device_sync()
        self.device = device
        limits = device.limits
        maximum = min(limits['max-compute-invocations-per-workgroup'],
                      limits['max-compute-workgroup-size-x'])
        # Independent rays use 64 lanes. A grating group cooperates on
        # one matrix, with at most one lane per entry up to the core limit.
        self._matrix_lanes = min(256, maximum) if workgroup_size is None else workgroup_size
        self.workgroup_size = min(64, maximum) if workgroup_size is None else workgroup_size
        if not 1 <= self.workgroup_size <= maximum or batch_size < 1:
            raise ValueError(f'Use 1..{maximum} threads and a positive batch size.')
        self.batch_size = batch_size
        self._modules = {}
        self._pipelines = {}
        self._buffers = {}

    def _pipeline(self, name, **constants):
        constants.setdefault('workgroup_size_x', self.workgroup_size)
        key = name, tuple(sorted(constants.items()))
        if key not in self._pipelines:
            if name not in self._modules:
                path = Path(__file__).with_name('wgpu')
                sources = [name]
                if name in ('zone_plate', 'grating_multilayer'):
                    sources.insert(0, 'grating_slab')
                elif name in ('planar', 'multilayer'):
                    sources.insert(0, 'fresnel')
                code = '\n'.join((path / (s + '.wgsl')).read_text(encoding='utf-8')
                                 for s in sources)
                self._modules[name] = self.device.create_shader_module(
                    label=name, code=code)
            self._pipelines[key] = self.device.create_compute_pipeline(
                label=name, layout='auto', compute=dict(
                    module=self._modules[name], entry_point='main',
                    constants=constants))
        return self._pipelines[key]

    def _binding(self, index, size, *, output=False):
        key = index, output
        buffer = self._buffers.get(key)
        if buffer is None or buffer.size < size:
            usage = _wgpu().BufferUsage
            flags = usage.COPY_SRC if output else usage.COPY_DST
            buffer = self.device.create_buffer(size=size, usage=usage.STORAGE | flags)
            self._buffers[key] = buffer
        # Bind only the active range. arrayLength must shrink on a tail batch.
        return dict(binding=index, resource=dict(buffer=buffer, size=size))

    def _dispatch(self, pipeline, inputs, count, dtype, *, groups=None, scratch=0):
        device = self.device
        entries = []
        for i, data in enumerate(inputs):
            entries.append(self._binding(i, data.nbytes))
            device.queue.write_buffer(entries[-1]['resource']['buffer'], 0, data)
        size = count * dtype.itemsize
        entries.append(self._binding(len(inputs), size, output=True))
        output = entries[-1]['resource']['buffer']
        if scratch:
            entries.append(self._binding(len(entries), scratch))
        group = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0), entries=entries)
        encoder = device.create_command_encoder()
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(pipeline)
        compute.set_bind_group(0, group)
        if groups is None:
            groups = (count-1) // self.workgroup_size + 1
        compute.dispatch_workgroups(groups)
        compute.end()
        device.queue.submit([encoder.finish()])
        data = device.queue.read_buffer(output, 0, size)
        return np.frombuffer(data, dtype=dtype)

    def run_fresnel(self, n, normal, *, from_vacuum=True, transmit=False,
                    film=None, plate=None):
        """Single interface, thin mirror (k*d) or direct two-face plate ray."""
        n = np.asarray(n, dtype=np.complex128)
        cosine = abs(np.asarray(normal, dtype=np.float64))
        # Form Snell's radicand before rounding. Near the critical angle
        # the two terms can agree to more than seven significant digits.
        ratio = 1. / n if from_vacuum else n
        beta2 = 1. - ratio**2 * np.maximum(0., 1. - cosine**2)
        fields = (n - 1., cosine, beta2)
        if film is not None:
            q = np.sqrt(beta2) * (n if from_vacuum else 1.)
            exponent = 2j * film * q
            # Bound the exponential, including the growing-wave convention.
            # expm1 retains the numerator of a nearly transparent film.
            invert = exponent.real > 0
            bounded = np.where(invert, -exponent, exponent)
            # Divide both sides of the film formula by q near cutoff.
            # At q=0 the limiting derivative replaces the removable 0/0.
            scaled = np.full_like(bounded, 2j * film)
            np.divide(np.expm1(bounded), q, out=scaled, where=q != 0)
            fields = (n - 1., cosine + 1j*invert, beta2,
                      np.exp(bounded), scaled)
        elif plate is not None:
            inside, propagation = plate
            rear2 = 1. - n**2 * (1. - inside**2)
            fields = (n - 1., cosine + 1j*inside, beta2, rear2, propagation)
        return self._run_fields('planar', fields, None, reverse=not from_vacuum,
                                transmit=transmit, film=film is not None,
                                plate=plate is not None)

    def run_multilayer(self, top, bottom, wavevectors, offsets, k28, roughness,
                       *, substrate=None, single_pass=False):
        """Pass normal wavevectors and n-1 to the shared Fresnel shader."""
        if not len(top):
            raise ValueError('WebGPU multilayers require at least one pair.')
        widths = np.empty((len(top)+1, 2), dtype=np.float32)
        widths[0] = roughness
        widths[1:, 0], widths[1:, 1] = top, bottom
        q, qt, qb, qs = wavevectors
        fields = (q + 1j*k28, qt, qb, qs, *offsets)
        uniform = np.all(top == top[0]) and np.all(bottom == bottom[0])
        if uniform:
            # Large phases can lose many radians in FP32. Evaluate each
            # distinct phase once, before conversion, even for a single film.
            fields += (np.exp(0.5j * (qt * top[0])),
                       np.exp(0.5j * (qb * bottom[0])))
        if substrate is not None:
            if not np.isfinite(substrate):
                raise ValueError('Transmission requires finite substThickness.')
            phase = np.exp(0.5j * (qs * substrate))
            rear = 0. if single_pass else phase**2
            if not uniform:
                # Factor the graded one-way phase out of the recursion.
                angle = 0.5 * (qt.real * top.sum() + qb.real * bottom.sum())
                phase = phase * np.exp(1j * angle)
            fields += (rear, phase)
        return self._run_fields('multilayer', fields, widths,
                                transmit=substrate is not None,
                                fixed_width=bool(uniform))

    def run_pytte_reduced(self, d0, gradient, cb, ch, polarization, phases,
                          thickness, laue, transmitted, coefficients):
        """One 40-byte ray record and one shared table per batch."""
        params = np.empty(1 + len(coefficients), dtype=np.float32)
        params[0], params[1:] = thickness, coefficients
        fields = (d0, cb, ch, gradient + 1j*polarization, phases)
        return self._run_fields('pytte_reduced', fields, params,
                                laue=laue, transmitted=transmitted)

    def _run_fields(self, name, fields, shared, **constants):
        """Batch complex pairs and return both polarizations in input order."""
        if shared is not None and not np.isfinite(shared).all():
            raise ValueError(f'Nonfinite WebGPU {name} parameters.')
        fields = np.broadcast_arrays(*fields)
        shape = fields[0].shape
        n = fields[0].size
        stride = len(fields) * np.dtype(np.complex64).itemsize
        batch = min(self.batch_size, _batch_limit(
            self.device.limits, self.workgroup_size, max(stride, _RESULT.itemsize),
            0 if shared is None else shared.nbytes))
        pipeline = self._pipeline(name, **constants)
        s = np.empty(n, dtype=np.complex64)
        p = np.empty_like(s)
        for start in range(0, n, batch):
            stop = min(n, start+batch)
            rays = np.empty((stop-start, len(fields)), dtype=np.complex64)
            for i, field in enumerate(fields):
                rays[:, i] = field.flat[start:stop]
            if not np.isfinite(rays).all():
                raise ValueError(f'Nonfinite WebGPU {name} input.')
            inputs = (rays,) if shared is None else (rays, shared)
            result = self._dispatch(pipeline, inputs, stop-start, _RESULT)
            failed = np.flatnonzero(result['status'])
            if failed.size:
                status = result['status'][failed[0]]
                reason = (f'Singular {name} denominator' if status == 1 else
                          f'{name} FP32 overflow')
                raise FloatingPointError(f'{reason} at ray {start + failed[0]}.')
            s[start:stop], p[start:stop] = result['s'], result['p']
        return s.reshape(shape), p.reshape(shape)

    def run_grating_reduced(self, rays, contrast, selected, physical, mask,
                            weights, polarizations, spectrum, k, profile,
                            half_space, min_ratio):
        """One workgroup per ray. Keep the three sweep matrices local.

        Park the two loads and spare increment in storage when the full
        workspace would exceed the device limit. The same slots hold the
        layer matrices during doubling. Return a per-ray FP64 retry mask.
        """
        n, modes = len(mask), len(weights)
        nn = n*n
        fixed = 3*nn + physical + (n-physical)**2 + 16 + max(8*n, modes)
        # Allow for three separately aligned workgroup scalars and padding.
        capacity = (self.device.limits['max-compute-workgroup-storage-size'] - 48)//8
        if fixed > capacity:
            raise ValueError('Reduced grating workspace exceeds WebGPU workgroup memory.')
        compact = fixed + 3*nn > capacity
        scratch = 3*nn*8 if compact else 0
        workspace = fixed if compact else fixed + 3*nn
        pipeline = self._pipeline(
            'grating_reduced', n=n, physical=physical, modes=modes,
            workgroup_size_x=min(nn, self._matrix_lanes),
            workspace=workspace, compact=compact, half_space=half_space,
            layer_count=len(profile), first_pol=polarizations[0],
            pol_count=len(polarizations))
        tables = [mask.ravel(), weights.ravel()]
        if spectrum is not None:
            tables.append(spectrum.ravel())
        tables.append([min_ratio])
        table = np.concatenate(tables).astype(np.float32)
        width = physical*len(polarizations) + 1  # status follows the fields
        stride = max(_GRATING_RAY.itemsize, modes*4, width*8, scratch)
        batch = min(self.batch_size, _batch_limit(
            self.device.limits, 1, stride, table.nbytes), (64*1024**2)//stride)
        result = np.empty((len(rays), len(polarizations), selected.shape[1]),
                          dtype=np.complex64)
        retry = np.empty(len(rays), bool)
        m = np.arange(modes, dtype=float) - modes//2
        for start in range(0, len(rays), batch):
            rows = slice(start, start+batch)
            normal, linear, quadratic, tangent, step = rays[rows].T
            size = len(normal)
            # Subtractions at Rayleigh cutoffs and at the mean critical
            # angle must be done before rounding the inputs to FP32.
            b2 = normal[:, None]**2 + m*(linear[:, None] + m*quadratic[:, None])
            packed = np.zeros(size, dtype=_GRATING_RAY)
            packed['normal'], packed['tangent'], packed['step'] = normal, tangent, step
            packed['incident'] = normal**2 + contrast[rows].real*mask[0, 0]
            packed['substrate'] = contrast[rows]
            for j, (length, land, groove) in enumerate(profile):
                layer = packed['layers'][:, j]
                layer['land'] = land[rows]
                layer['groove'] = groove[rows] if np.ndim(groove) else groove
                layer['optical_length'] = k[rows]*length
            packed = packed.view(np.float32)
            b2 = b2.astype(np.float32)
            if not np.isfinite(packed).all() or not np.isfinite(b2).all():
                raise ValueError('Nonfinite WebGPU grating input.')
            data = self._dispatch(
                pipeline, (packed, table, b2), size*width, np.dtype(np.complex64),
                groups=size, scratch=max(8, scratch*size)).reshape(size, width)
            retry[rows] = data[:, -1].real != 0
            fields = data[:, :-1].reshape(size, len(polarizations), physical)
            result[rows] = np.take_along_axis(fields, selected[rows, None, :], axis=2)
        return result, retry

    def run_grating_blazed(self, rays, contrast, selected, geometry, polarizations,
                           coating, length, rotation, trace_tol, sign_tol):
        """Return amplitudes, retry mask and vacuum/substrate Newton counts."""
        from .materials.grating_blazed import _wgpu_inputs

        blocks, projected = geometry[-1]
        n, orders = len(projected), selected.shape[1]
        coated = coating is not None
        packed = n*(2*n+1)
        sweep = packed + 16*n + 16
        # The previous iterate and boundary system have disjoint lifetimes.
        # Preserve the packed film operator through both polarizations.
        system = 2*packed if coated else n*(n+1)
        vectors = (packed if coated else 0) + 3*n + 2
        capacity = (self.device.limits['max-compute-workgroup-storage-size'] - 32)//8
        workspace = max(sweep+packed, vectors+system)
        compact = workspace > capacity
        if compact:
            workspace = max(sweep, vectors)
            if workspace > capacity:
                raise ValueError('Blazed grating exceeds WebGPU workgroup memory.')
        scratch = 8*(2*n*n + (max(packed, system) if compact else 0))
        pipeline = self._pipeline(
            'grating_blazed', n=n, workgroup_size_x=min(n*n, self._matrix_lanes),
            workspace=workspace, compact=compact, coated=coated, orders=orders,
            first_pol=polarizations[0], pol_count=len(polarizations))
        table = np.r_[blocks.ravel(), np.linalg.norm(blocks[0]), rotation.real,
                      rotation.imag, trace_tol, sign_tol].astype(np.float32)
        width = orders*len(polarizations) + 2  # status and iteration counts
        stride = max(scratch, 8*n*(orders+1), width*8)
        batch = min(self.batch_size, _batch_limit(
            self.device.limits, 1, stride, table.nbytes),
            max(1, (64*1024**2)//max(stride, 64*len(geometry[2]))))
        result = np.empty((len(rays), len(polarizations), orders), np.complex64)
        retry = np.empty(len(rays), bool)
        steps = np.empty((len(rays), 2), np.int32)
        for start in range(0, len(rays), batch):
            rows = slice(start, start+batch)
            size = len(rays[rows])
            media = np.zeros((size, 3), np.complex64)
            media[:, 0] = contrast[rows]
            if coated:
                media[:, 1], media[:, 2] = coating[rows], length[rows]
            diagonal, weights = _wgpu_inputs(rays[rows], selected[rows], geometry)
            inputs = media, table, diagonal, weights
            if not all(np.isfinite(a).all() for a in inputs):
                raise ValueError('Nonfinite WebGPU blazed grating input.')
            data = self._dispatch(
                pipeline, inputs, size*width, np.dtype(np.complex64),
                groups=size, scratch=scratch*size).reshape(size, width)
            result[rows] = data[:, :-2].reshape(size, len(polarizations), orders)
            retry[rows] = data[:, -2].real != 0
            steps[rows, 0], steps[rows, 1] = data[:, -1].real, data[:, -1].imag
        return result, retry, steps

    def run_zone_plate(self, rays, chi, depth, selected, pols, modes, center,
                       mask, spectrum, carrier, support, reflect):
        """Propagate one binary slab per workgroup in the selected basis."""
        from .materials.zone_plate import _wgpu_inputs

        n = len(modes)
        tables = [mask.ravel()]
        if spectrum is not None:
            # Signed harmonics use the same spectrum for both derivatives.
            blocks = spectrum[:1] if center else spectrum
            tables.extend(a.ravel() for block in blocks for a in block)
        table = np.concatenate(tables).astype(np.float32)
        # Six matrix slots and the pivot row, column and permutation.
        # The iterative interface match reuses the last three matrices.
        workspace = max(6*n*n + 3*n, 3*n*n + 7*n)
        limits = self.device.limits
        spill = workspace*8 + 32 > limits['max-compute-workgroup-storage-size']
        scratch = workspace*8 if spill else 0
        width = n*len(pols) + 1
        stride = max(scratch, 48, 24*n*len(pols), width*8)
        batch = min(self.batch_size, _batch_limit(limits, 1, stride, table.nbytes),
                    max(1, (64*1024**2)//stride))
        pipeline = self._pipeline(
            'zone_plate', n=n, center=center, pol_count=len(pols),
            workgroup_size_x=min(n*n, self._matrix_lanes),
            workspace=1 if spill else workspace, spill=spill)
        result = np.empty((len(rays), len(pols), selected.shape[1]), np.complex64)
        retry = np.empty(len(rays), bool)
        for start in range(0, len(rays), batch):
            rows = slice(start, start+batch)
            size = len(rays[rows])
            inputs = _wgpu_inputs(
                rays[rows], chi[rows], depth, modes, carrier[rows],
                None if support is None else support[rows], pols, reflect)
            if not all(np.isfinite(a).all() for a in inputs):
                raise ValueError('Nonfinite WebGPU zone plate input.')
            data = self._dispatch(
                pipeline, (*inputs, table), size*width, np.dtype(np.complex64),
                groups=size, scratch=max(8, scratch*size)).reshape(size, width)
            fields = data[:, :-1].reshape(size, len(pols), n)
            retry[rows] = (data[:, -1].real != 0) | ~np.isfinite(fields).all(axis=(1, 2))
            result[rows] = np.take_along_axis(fields, selected[rows, None, :], axis=2)
        return result, retry

    def run_grating_multilayer(self, rays, chi, layers, selected, pols, mask,
                               spectrum, support, transmit):
        """Compose the compact bottom-to-top stack without expanding repeats."""
        from .materials.grating_multilayer import _wgpu_inputs

        n = len(mask)
        modes = np.arange(n)-n//2
        table = [mask.ravel()]
        if spectrum is not None:
            table.extend(v.ravel() for v in spectrum)
        table = np.concatenate(table).astype(np.float32)
        plan = np.array(layers, dtype=_STACK_LAYER)
        if not np.isfinite(plan['width']).all():
            raise ValueError('Nonfinite WebGPU multilayer grating thickness.')
        # If the entire stack cannot fit, keep the six slab matrices and
        # pivot data local. Larger truncations run entirely in storage.
        limits = self.device.limits
        capacity = (limits['max-compute-workgroup-storage-size'] - 32)//8
        slab = 6*n*n + 3*n
        track_exit = transmit or bool(np.any(np.all(chi.imag == 0, axis=1)))
        total = slab + (4+track_exit)*n*n
        local = total if total <= capacity else slab if slab <= capacity else 0
        scratch = 8*(total-local)
        width = n*len(pols)+1
        stride = max(scratch, 16*n, 8*n*len(pols)*(1+track_exit), width*8, 8*chi.shape[1])
        batch = min(self.batch_size, _batch_limit(
            limits, 1, stride, max(table.nbytes, plan.nbytes)),
            max(1, (64*1024**2)//stride))
        pipeline = self._pipeline(
            'grating_multilayer', n=n, center=n//2, pol_count=len(pols),
            first_pol=pols[0], transmit=transmit, track_exit=track_exit,
            workspace=max(1, local), spill=bool(scratch),
            workgroup_size_x=min(n*n, self._matrix_lanes))
        result = np.empty((len(rays), len(pols), selected.shape[1]), np.complex64)
        retry = np.empty(len(rays), bool)
        for start in range(0, len(rays), batch):
            rows = slice(start, start+batch)
            size = len(rays[rows])
            inputs = _wgpu_inputs(
                rays[rows], chi[rows], modes, pols,
                None if support is None else support[rows], transmit, track_exit)
            media = np.ascontiguousarray(chi[rows], dtype=np.complex64)
            if not all(np.isfinite(v).all() for v in (*inputs, media)):
                raise ValueError('Nonfinite WebGPU multilayer grating input.')
            data = self._dispatch(
                pipeline, (*inputs, table, media, plan), size*width, np.dtype(np.complex64),
                groups=size, scratch=max(8, scratch*size)).reshape(size, width)
            fields = data[:, :-1].reshape(size, len(pols), n)
            retry[rows] = (data[:, -1].real != 0) | ~np.isfinite(fields).all(axis=(1, 2))
            result[rows] = np.take_along_axis(fields, selected[rows, None, :], axis=2)
        return result, retry
