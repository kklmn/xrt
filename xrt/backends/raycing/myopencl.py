# -*- coding: utf-8 -*-
r"""
Initialization code of pyopencl.
"""
__author__ = "Konstantin Klementiev, Roman Chernikov"
__date__ = "19 Mar 2017"
import numpy as np
import os
import time
from collections import OrderedDict
from .. import raycing
import pickle
# import zlib
import sys
try:
    # solves "sqlite3.ProgrammingError" by cl invoker_cache on python>=3.12.4:
    os.environ['PYOPENCL_NO_CACHE'] = '1'
    os.environ['PYOPENCL_COMPILER_OUTPUT'] = '1'
    import pyopencl as cl
    cl_platforms = cl.get_platforms()
    isOpenCL = True
except Exception:
    isOpenCL = False

try:
    import zmq
    isZMQ = True
except ImportError:
    isZMQ = False

PYVERSION = int(sys.version[0])

__fdir__ = os.path.dirname(__file__)
_DEBUG = 20
_ZMQ_CONNECT_TIMEOUT_MS = 5000
_ZMQ_PING_KERNEL = '__xrt_ping__'


def list_all_devices():
    allDevices = OrderedDict()
    allDevices['None'] = None
    if isOpenCL:
        iDeviceCPU = []
        iDeviceGPU = []
        CPUdevices = []
        GPUdevices = []
        for platform in cl_platforms:
            try:  # old pyopencl versions:
                CPUdevices =\
                    platform.get_devices(
                        device_type=cl.device_type.CPU)
                GPUdevices =\
                    platform.get_devices(
                        device_type=cl.device_type.GPU)
            except cl.RuntimeError:
                pass
            if len(CPUdevices) > 0:
                if len(iDeviceCPU) > 0:
                    if CPUdevices[0].vendor == \
                            CPUdevices[0].platform.vendor:
                        iDeviceCPU = CPUdevices
                else:
                    iDeviceCPU.extend(CPUdevices)
            iDeviceGPU.extend(GPUdevices)

        if len(iDeviceCPU) > 0:
            allDevices['CPU'] = 'CPU'
        if len(iDeviceGPU) > 0:
            allDevices['GPU'] = 'GPU'
        if len(allDevices) > 1:
            allDevices['auto'] = 'auto'

        iDeviceCPU.extend(iDeviceGPU)

        for iplatform, platform in enumerate(cl_platforms):
            for idevice, device in enumerate(platform.get_devices()):
                if device in iDeviceCPU:
#                    oclDev = '({0}, {1})'.format(iplatform, idevice)
                    allDevices[device.name] = (iplatform, idevice)
    return allDevices


ALL_CL_DEVICES = list_all_devices()


class XRT_CL(object):
    def __init__(self, filename=None, targetOpenCL=raycing.targetOpenCL,
                 precisionOpenCL=raycing.precisionOpenCL, kernelsource=None):
        self.kernelsource = kernelsource
        self.cl_filename = filename
        self.lastTargetOpenCL = None
        self.lastPrecisionOpenCL = None
        self.lastOpenCLError = None
        self.autoTune = True  # TODO: to be set in set_cl
        self.targetTimePerRun = 1.
        self.set_cl(targetOpenCL, precisionOpenCL)
        self.cl_is_blocking = True

    def send_zipped_pickle(self, socket, obj, flags=0, protocol=2):
        """Pickle an object, and zip the pickle before sending it.
           From pyzmq docs"""
        p = pickle.dumps(obj, protocol)
#        z = zlib.compress(p, 0)
        return socket.send(p, flags=flags)

    def recv_zipped_pickle(self, socket, flags=0, protocol=2):
        """inverse of send_zipped_pickle. From pyzmq docs"""
        z = socket.recv(flags)
        kw = {}
        if PYVERSION > 2:  # Python 2 compatibility. Do we need it?
            kw['encoding'] = 'bytes'
#        p = zlib.decompress(z)
        return pickle.loads(z, **kw)

    def _disable_cl(self, reason, strict=False,
                    errorClass=EnvironmentError):
        zmqSocket = getattr(self, 'ZMQsocket', None)
        if zmqSocket is not None:
            try:
                zmqSocket.close(0)
            except Exception:
                pass
        zmqContext = getattr(self, 'ZMQcontext', None)
        if zmqContext is not None:
            try:
                zmqContext.term()
            except Exception:
                pass
        self.useZMQ = False
        self.lastTargetOpenCL = None
        self.lastPrecisionOpenCL = None
        self.lastOpenCLError = reason
        self.cl_queue = []
        self.cl_ctx = []
        self.cl_program = []
        self.cl_mf = None
        self.cl_precisionF = None
        self.cl_precisionC = None
        self.ZMQcontext = None
        self.ZMQsocket = None
        print(reason)
        if strict:
            raise errorClass(reason)

    def _run_zmq_ping(self):
        if hasattr(zmq, 'RCVTIMEO'):
            self.ZMQsocket.setsockopt(
                zmq.RCVTIMEO, _ZMQ_CONNECT_TIMEOUT_MS)
        self.send_zipped_pickle(
            self.ZMQsocket, {'kernelName': _ZMQ_PING_KERNEL,
                             'scalarArgs': []})
        self.recv_zipped_pickle(self.ZMQsocket)
        if hasattr(zmq, 'RCVTIMEO'):
            self.ZMQsocket.setsockopt(zmq.RCVTIMEO, -1)

    def set_cl(self, targetOpenCL=raycing.targetOpenCL,
               precisionOpenCL=raycing.precisionOpenCL, strict=False):
        if isinstance(targetOpenCL, str):
            targetOpenCL = ALL_CL_DEVICES.get(targetOpenCL, targetOpenCL)
        if (targetOpenCL == self.lastTargetOpenCL) and\
                (precisionOpenCL == self.lastPrecisionOpenCL):
            return
        self.lastTargetOpenCL = targetOpenCL
        self.lastPrecisionOpenCL = precisionOpenCL
        self.lastOpenCLError = None
        try:
            if isinstance(targetOpenCL, str) and ':' in targetOpenCL:
                if not isZMQ:
                    self._disable_cl(
                        "ZMQ is not available. Remote OpenCL disabled",
                        strict)
                    return
                self.address, self.port = targetOpenCL.rsplit(':', 1)
                if not self.address.startswith('tcp://'):
                    self.address = 'tcp://' + self.address
                self.ZMQendpoint = "{0}:{1}".format(self.address, self.port)
                self.ZMQcontext = zmq.Context()
                self.ZMQsocket = self.ZMQcontext.socket(zmq.REQ)
                self.ZMQsocket.setsockopt(zmq.LINGER, 0)
                if hasattr(zmq, 'IMMEDIATE'):
                    self.ZMQsocket.setsockopt(zmq.IMMEDIATE, 1)
                if hasattr(zmq, 'SNDTIMEO'):
                    self.ZMQsocket.setsockopt(
                        zmq.SNDTIMEO, _ZMQ_CONNECT_TIMEOUT_MS)
                self.ZMQsocket.connect(self.ZMQendpoint)
                self._run_zmq_ping()
                self.useZMQ = True
                print("Remote OpenCL endpoint is available: {0}".format(
                    self.ZMQendpoint))
                self.lastTargetOpenCL = targetOpenCL
            else:
                self.useZMQ = False
        except zmq.error.Again:
            self._disable_cl(
                "Remote OpenCL endpoint {0} did not respond within {1} ms. "
                "OpenCL disabled".format(
                    getattr(self, 'ZMQendpoint', targetOpenCL),
                    _ZMQ_CONNECT_TIMEOUT_MS), strict)
            return
        except Exception as e:
            self._disable_cl(
                "Remote OpenCL endpoint {0} is not usable: {1}. "
                "OpenCL disabled".format(
                    getattr(self, 'ZMQendpoint', targetOpenCL), e), strict)
            return
#        print("useZMQ:", self.useZMQ)

        if isOpenCL and not self.useZMQ:
            try:
                cl_platforms = cl.get_platforms()
            except:
                targetOpenCL = None
                self._disable_cl("Unknown error. OpenCL disabled", strict)
                return
            if isinstance(targetOpenCL, (tuple, list)):
                iDevice = []
                targetOpenCL = list(targetOpenCL)
                if isinstance(targetOpenCL[0], int):
                    nPlatform, nDevice = targetOpenCL
                    platform = cl_platforms[nPlatform]
                    try:
                        dev = platform.get_devices()[nDevice]
                        iDevice.extend([dev])
                    except:
                        pass
                else:
                    for target in targetOpenCL:
                        if isinstance(target, (tuple, list)):
                            target = list(target)
                            if len(target) > 1:
                                nPlatform, nDevice = target
                                platform = cl_platforms[nPlatform]
                                try:
                                    iDevice.extend(
                                        [platform.get_devices()[nDevice]])
                                except:
                                    pass
                            else:
                                nPlatform = target[0]
                                platform = cl_platforms[nPlatform]
                                try:
                                    iDevice.extend(platform.get_devices())
                                except:
                                    pass
            elif isinstance(targetOpenCL, int):
                nPlatform = targetOpenCL
                platform = cl_platforms[nPlatform]
                try:
                    iDevice = platform.get_devices()
                except:
                    pass
            elif isinstance(targetOpenCL, str):
                iDeviceCPU = []
                iDeviceGPU = []
                iDeviceAcc = []
                iDevice = []
                for platform in cl_platforms:
                    if 'mesa' in platform.vendor.lower():
                        continue  # for new Linuxes Mesa provides OpenCL 1.1
                    CPUdevices = []
                    GPUdevices = []
                    AccDevices = []
                    try:  # at old pyopencl versions:
                        CPUdevices =\
                            platform.get_devices(
                                device_type=cl.device_type.CPU)
                        GPUdevices =\
                            platform.get_devices(
                                device_type=cl.device_type.GPU)
                        AccDevices =\
                            platform.get_devices(
                                device_type=cl.device_type.ACCELERATOR)
                    except cl.RuntimeError:
                        pass

                    if len(CPUdevices) > 0:
                        if len(iDeviceCPU) > 0:
                            if CPUdevices[0].vendor == \
                                    CPUdevices[0].platform.vendor:
                                try:
                                    tmpctx = cl.Context(devices=CPUdevices)
                                    iDeviceCPU = CPUdevices
                                except:
                                    pass
                        else:
                            try:
                                tmpctx = cl.Context(devices=CPUdevices)
                                iDeviceCPU.extend(CPUdevices)
                            except:
                                pass
                    for GPUDevice in GPUdevices:
                        try:
                            if (_DEBUG > 10 and
                                'graphics' in GPUDevice.name.lower() and
                                    'intel' in GPUDevice.vendor.lower()):
                                red = raycing.colorama.Fore.RED
                                reset = raycing.colorama.Fore.RESET
                                print("OpenCL: {0}{1} {2} GPU is ignored as "
                                      "inadequate{3}".format(
                                          red, GPUDevice.vendor,
                                          GPUDevice.name, reset))
                                continue
                            tmpctx = cl.Context(devices=[GPUDevice])
                            if GPUDevice.double_fp_config > 0:
                                iDeviceGPU.extend([GPUDevice])
                        except:
                            pass
                    iDeviceAcc.extend(AccDevices)
                if _DEBUG > 10:
                    green = raycing.colorama.Fore.GREEN
                    red = raycing.colorama.Fore.RED
                    reset = raycing.colorama.Fore.RESET
                    print("OpenCL: bulding {0} ...".format(self.cl_filename))
                    print("OpenCL: found {0}{1}{2} CPU{3}".format(
                          green if len(iDeviceCPU) > 0 else red,
                          len(iDeviceCPU) if len(iDeviceCPU) > 0 else 'none',
                          reset, 's' if len(iDeviceCPU) > 1 else ''))
                    print("OpenCL: found {0}{1}{2} GPU{3}".format(
                          green if len(iDeviceGPU) > 0 else red,
                          len(iDeviceGPU) if len(iDeviceGPU) > 0 else 'none',
                          reset, 's' if len(iDeviceGPU) > 1 else ''))
                    print("OpenCL: found {0}{1}{2} other accelerator{3}".format(
                          green if len(iDeviceAcc) > 0 else red,
                          len(iDeviceAcc) if len(iDeviceAcc) > 0 else 'none',
                          reset, 's' if len(iDeviceAcc) > 1 else ''))

                    if len(iDeviceCPU)+len(iDeviceGPU)+len(iDeviceAcc) == 0:
                        print("{0}Calculations with OpenCL are impossible: no "
                              "suitable devices found!{1}".format(red, reset))

                if targetOpenCL.upper().startswith('GPU'):
                    iDevice.extend(iDeviceGPU)
                elif targetOpenCL.upper().startswith('CPU'):
                    iDevice.extend(iDeviceCPU)
                elif targetOpenCL.upper().startswith('ALL'):
                    iDevice.extend(iDeviceGPU)
                    iDevice.extend(iDeviceCPU)
                    iDevice.extend(iDeviceAcc)
                else:  # auto
                    if len(iDeviceGPU) > 0:
                        iDevice = iDeviceGPU
                    elif len(iDeviceAcc) > 0:
                        iDevice = iDeviceAcc
                    else:
                        iDevice = iDeviceCPU
                if len(iDevice) == 0:
                    targetOpenCL = None
                    self._disable_cl(
                        "No suitable OpenCL devices found!", strict)
                    return
            else:  # None
                targetOpenCL = None
                self.lastTargetOpenCL = targetOpenCL
        elif not self.useZMQ:
            self._disable_cl(
                "Neither pyopencl nor ZMQ are available!", strict)
            return

        if targetOpenCL is not None:
            if _DEBUG > 10 and not self.useZMQ:
                autoStr = "Autos" if isinstance(targetOpenCL, str) else "S"
                for idn, idv in enumerate(iDevice):
                    print("OpenCL for {0}: {1}elected device {2}: {3}".format(
                        self.cl_filename, autoStr, idn, idv.name))

            if self.kernelsource is None:
                cl_file = os.path.join(os.path.dirname(__file__), 'cl',
                                       self.cl_filename)
                with open(cl_file, 'r') as f:
                    kernelsource = f.read()
            else:
                kernelsource = self.kernelsource
            if precisionOpenCL == 'auto':
                if self.useZMQ:  # TODO: server can work with 32-bit tasks now
                    precisionOpenCL = 'float64'
                else:
                    try:
                        for device in iDevice:
                            if device.double_fp_config == 63:
                                precisionOpenCL = 'float64'
                            else:
                                raise AttributeError
                    except AttributeError:
                        precisionOpenCL = 'float32'
            if _DEBUG > 10:
                print('precisionOpenCL = {0}'.format(precisionOpenCL))
            if precisionOpenCL == 'float64':
                self.cl_precisionF = np.float64
                self.cl_precisionC = np.complex128
                kernelsource = kernelsource.replace('float', 'double')
            elif precisionOpenCL == 'float32':
                self.cl_precisionF = np.float32
                self.cl_precisionC = np.complex64
            else:
                self._disable_cl("Unknown precision", strict, ValueError)
                return
            self.cl_queue = []
            self.cl_ctx = []
            self.cl_program = []
#            self.devices = []
            self.cl_mf = None
            self.run_parallel = self.run_parallel_max
            if not self.useZMQ:
                for device in iDevice:
                    cl_ctx = cl.Context(devices=[device])
                    self.cl_queue.extend([cl.CommandQueue(cl_ctx, device)])
                    self.cl_program.extend(
                        [cl.Program(cl_ctx, kernelsource).build(
                            options=['-I', os.path.join(__fdir__, 'cl')])])
                    self.cl_ctx.extend([cl_ctx])
                self.cl_mf = cl.mem_flags
                if self.autoTune and len(self.cl_ctx) < 2 and\
                        os.name.endswith('nt'):
                    self.run_parallel = self.run_parallel_desktop

    def _work_group_launch(self, ctx, buffers, pointCount, workGroupSize,
                           workGroupsPerPoint, scratchBytesPerPoint,
                           localMemoryBytes):
        """Append device-only kernel arguments and size a grouped launch."""
        if scratchBytesPerPoint:
            buffers.append(cl.Buffer(
                ctx, self.cl_mf.READ_WRITE,
                size=int(pointCount)*scratchBytesPerPoint))
        if localMemoryBytes:
            buffers.append(cl.LocalMemory(localMemoryBytes))
        return ((int(pointCount)*workGroupsPerPoint*workGroupSize,),
                (workGroupSize,))

    def run_parallel_max(self, kernelName='', scalarArgs=None,
                         slicedROArgs=None, nonSlicedROArgs=None,
                         slicedRWArgs=None, nonSlicedRWArgs=None, dimension=0,
                         complexity=0, signal=None, *, workGroupSize=None,
                         workGroupsPerPoint=1, scratchBytesPerPoint=0,
                         localMemoryBytes=0):

        """Run one work-item per point, or a fixed number of work-groups.

        Sliced arguments are indexed by point in both cases. A grouped
        kernel can take device scratch and local memory after its normal
        buffer arguments.
        """

        if self.useZMQ:
            outgoing_dict = {'kernelName': kernelName,
                             'scalarArgs': scalarArgs,
                             'slicedROArgs': slicedROArgs,
                             'nonSlicedROArgs': nonSlicedROArgs,
                             'slicedRWArgs': slicedRWArgs,
                             'nonSlicedRWArgs': nonSlicedRWArgs,
                             'dimension': dimension,
                             'complexity': complexity}
            if workGroupSize is not None:
                outgoing_dict.update(
                    workGroupSize=workGroupSize,
                    workGroupsPerPoint=workGroupsPerPoint,
                    scratchBytesPerPoint=scratchBytesPerPoint,
                    localMemoryBytes=localMemoryBytes)
#            self.ZMQsocket.send_pyobj(outgoing_dict, protocol=0)
            self.send_zipped_pickle(self.ZMQsocket, outgoing_dict)
            #  Get the reply.
            ret = self.recv_zipped_pickle(self.ZMQsocket)

            if "ERROR" in ret:
                print("Remote server returned error:\n", ret[1])
        else:
            ka_offset = len(scalarArgs) if scalarArgs is not None else 0
            ro_offset = len(slicedROArgs) if slicedROArgs is not None else 0
            ns_offset = len(nonSlicedROArgs) if nonSlicedROArgs is not None else 0
            rw_offset = len(slicedRWArgs) if slicedRWArgs is not None else 0
            rw_pos = ka_offset + ro_offset + ns_offset
            nsrw_pos = ka_offset + ro_offset + ns_offset + rw_offset

            kernel_bufs = []
            global_size = []
            ev_h2d = []
            ev_run = []
            nCU = []
            ndstart = []
            ndslice = []
            ndsize = []
            minWGS = 1e20

            for ictx, ctx in enumerate(self.cl_ctx):
                nCUw = 1
                nCU.extend([nCUw])
                tmpWGS = ctx.devices[0].max_work_group_size
                if tmpWGS < minWGS:
                    minWGS = tmpWGS
                # nCU.extend([ctx.devices[0].max_compute_units*nCUw])

            totalCUs = np.sum(nCU)
            minWGS = 256
            divider = minWGS * totalCUs
            n2f = np.remainder(dimension, divider)
            needResize = False
            # odd dimension performance fix
            if workGroupSize is None and n2f != 0 and dimension > divider:
                oldSize = dimension
                dimension = (np.trunc(dimension/divider) + 1) * divider
                nDiff = int(dimension - oldSize)
                needResize = True

            work_cl_ctx = self.cl_ctx if dimension > totalCUs else [self.cl_ctx[0]]
            nctx = len(work_cl_ctx)

            for ictx, ctx in enumerate(work_cl_ctx):
                ev_h2d.extend([[]])
                kernel_bufs.extend([[]])
                if scalarArgs is not None:
                    kernel_bufs[ictx].extend(scalarArgs)
                ndstart.extend([sum(ndsize)])

                if dimension > 0:
                    if ictx < nctx - 1:
                        ndsize.extend([np.floor(dimension*nCU[ictx]/totalCUs)])
                    else:
                        ndsize.extend([dimension-ndstart[ictx]])
                    ndslice.extend([slice(ndstart[ictx],
                                          ndstart[ictx]+ndsize[ictx])])
                else:
                    ndslice.extend([0])
    # In case each photon has an array of input/output data we define a second
    # dimension
                if slicedROArgs is not None and dimension > 0:
                    for iarg, arg in enumerate(slicedROArgs):
                        # A sliced input may become scalar for one point.
                        arg = np.atleast_1d(arg)
                        newArg = np.concatenate([arg, arg[:nDiff]]) if needResize\
                            else arg

                        secondDim = np.int32(len(newArg) / dimension)
                        iSlice = slice(int(ndstart[ictx]*secondDim),
                                       int((ndstart[ictx]+ndsize[ictx])*secondDim))
                        kernel_bufs[ictx].extend([cl.Buffer(
                            self.cl_ctx[ictx], self.cl_mf.READ_ONLY |
                            self.cl_mf.COPY_HOST_PTR, hostbuf=newArg[iSlice])])

                if nonSlicedROArgs is not None:
                    for iarg, arg in enumerate(nonSlicedROArgs):
                        kernel_bufs[ictx].extend([cl.Buffer(
                            self.cl_ctx[ictx], self.cl_mf.READ_ONLY |
                            self.cl_mf.COPY_HOST_PTR, hostbuf=arg)])

                if slicedRWArgs is not None:
                    for iarg, arg in enumerate(slicedRWArgs):
                        newArg = np.concatenate([arg, arg[:nDiff]]) if needResize\
                            else arg

                        secondDim = np.int32(len(newArg) / dimension)
                        iSlice = slice(int(ndstart[ictx]*secondDim),
                                       int((ndstart[ictx]+ndsize[ictx])*secondDim))
                        kernel_bufs[ictx].extend([cl.Buffer(
                            self.cl_ctx[ictx], self.cl_mf.READ_WRITE |
                            self.cl_mf.COPY_HOST_PTR, hostbuf=newArg[iSlice])])

                    global_size.extend([(np.int32(ndsize[ictx]),)])

                if nonSlicedRWArgs is not None:
                    for iarg, arg in enumerate(nonSlicedRWArgs):
                        kernel_bufs[ictx].extend([cl.Buffer(
                            self.cl_ctx[ictx], self.cl_mf.READ_WRITE |
                            self.cl_mf.COPY_HOST_PTR, hostbuf=arg)])
                    global_size.extend([np.array([1]).shape])

            for ictx, ctx in enumerate(work_cl_ctx):
                if workGroupSize is None:
                    globalSize, local_size = global_size[ictx], None
                else:
                    globalSize, local_size = self._work_group_launch(
                        ctx, kernel_bufs[ictx], ndsize[ictx], workGroupSize,
                        workGroupsPerPoint, scratchBytesPerPoint, localMemoryBytes)
                kernel = getattr(self.cl_program[ictx], kernelName)
                ev_run.extend([kernel(
                    self.cl_queue[ictx],
                    globalSize,
                    local_size,
                    *kernel_bufs[ictx])])

            for iev, ev in enumerate(ev_run):
                status = cl.command_execution_status.to_string(
                    ev.command_execution_status)
                if _DEBUG > 20:
                    print("ctx status {0} {1}".format(iev, status))

            ret = ()

            if slicedRWArgs is not None:
                for ictx, ctx in enumerate(work_cl_ctx):
                    for iarg, arg in enumerate(slicedRWArgs):
                        newArg = np.concatenate([arg, arg[:nDiff]]) if needResize\
                            else arg

                        secondDim = np.int32(len(newArg) / dimension)

                        iSlice = slice(int(ndstart[ictx]*secondDim),
                                       int((ndstart[ictx]+ndsize[ictx])*secondDim))
                        cl.enqueue_copy(self.cl_queue[ictx],
                                        slicedRWArgs[iarg][iSlice],
                                        kernel_bufs[ictx][iarg + rw_pos],
                                        is_blocking=self.cl_is_blocking)
                if needResize:
                    for arg in slicedRWArgs:
                        arg = arg[:oldSize]
                ret += tuple(slicedRWArgs)

            if nonSlicedRWArgs is not None:
                for ictx, ctx in enumerate(work_cl_ctx):
                    for iarg, arg in enumerate(nonSlicedRWArgs):
                        cl.enqueue_copy(self.cl_queue[ictx],
                                        nonSlicedRWArgs[iarg],
                                        kernel_bufs[ictx][iarg + nsrw_pos],
                                        is_blocking=self.cl_is_blocking)
                if needResize:
                    for arg in nonSlicedRWArgs:
                        arg = arg[:oldSize]
                ret += tuple(nonSlicedRWArgs)
        # print("Total CL execution time:", time.time() - t0, "s")
        return ret

    def run_parallel_desktop(self, kernelName='', scalarArgs=None,
                             slicedROArgs=None, nonSlicedROArgs=None,
                             slicedRWArgs=None, nonSlicedRWArgs=None,
                             dimension=0, complexity=0, signal=None, *, workGroupSize=None,
                             workGroupsPerPoint=1, scratchBytesPerPoint=0,
                             localMemoryBytes=0):

        """Run the same point-based launch in GUI-friendly batches."""
        # print("Complexity", int(complexity), "; Dimension", dimension)

        if self.useZMQ:
            outgoing_dict = {'kernelName': kernelName,
                             'scalarArgs': scalarArgs,
                             'slicedROArgs': slicedROArgs,
                             'nonSlicedROArgs': nonSlicedROArgs,
                             'slicedRWArgs': slicedRWArgs,
                             'nonSlicedRWArgs': nonSlicedRWArgs,
                             'dimension': dimension,
                             'complexity': complexity}
            if workGroupSize is not None:
                outgoing_dict.update(
                    workGroupSize=workGroupSize,
                    workGroupsPerPoint=workGroupsPerPoint,
                    scratchBytesPerPoint=scratchBytesPerPoint,
                    localMemoryBytes=localMemoryBytes)
#            self.ZMQsocket.send_pyobj(outgoing_dict, protocol=0)
            self.send_zipped_pickle(self.ZMQsocket, outgoing_dict)
            #  Get the reply.
            ret = self.recv_zipped_pickle(self.ZMQsocket)
            if "ERROR" in ret:
                print("Remote server returned error:\n", ret[1])
        else:
            ka_offset = len(scalarArgs) if scalarArgs is not None else 0
            ro_offset = len(slicedROArgs) if slicedROArgs is not None else 0
            ns_offset = len(nonSlicedROArgs) if nonSlicedROArgs is not None else 0
            rw_offset = len(slicedRWArgs) if slicedRWArgs is not None else 0
            rw_pos = ka_offset + ro_offset + ns_offset
            nsrw_pos = ka_offset + ro_offset + ns_offset + rw_offset

            kernel_bufs = []
            global_size = []
#            ev_h2d = []
            ev_run = []
            nCU = []
            ndstart = []
#            ndslice = []
            ndsize = []
            minWGS = 1e20

            for ictx, ctx in enumerate(self.cl_ctx):
                nCUw = 1
                nCU.extend([nCUw])
                tmpWGS = ctx.devices[0].max_work_group_size
                if tmpWGS < minWGS:
                    minWGS = tmpWGS

            totalCUs = np.sum(nCU)
            minWGS = 256
            divider = minWGS * totalCUs
            n2f = np.remainder(dimension, divider)
            needResize = False
            # odd dimension performance fix
            if workGroupSize is None and n2f != 0 and dimension > divider:
                oldSize = dimension
                dimension = (np.trunc(dimension/divider) + 1) * divider
                nDiff = int(dimension - oldSize)
                needResize = True

            nsRObuf = []
            nsRWbuf = []

            if nonSlicedROArgs is not None:
                for arg in nonSlicedROArgs:
                    nsRObuf.extend([cl.Buffer(
                        self.cl_ctx[0], self.cl_mf.READ_ONLY |
                        self.cl_mf.COPY_HOST_PTR, hostbuf=arg)])

            if nonSlicedRWArgs is not None:
                for arg in nonSlicedRWArgs:
                    nsRWbuf.extend([cl.Buffer(
                        self.cl_ctx[0], self.cl_mf.READ_WRITE |
                        self.cl_mf.COPY_HOST_PTR, hostbuf=arg)])
                global_size.extend([np.array([1]).shape])

            ret = ()

            # new variable - number of chunks
#            startM = 128 if complexity < 1000 else 32
            startM = np.ceil(32/np.log2(complexity)) if complexity > 0 else 128
            chunksize = int(minWGS*startM)
            ndstart = 0
            isFirstRun = True

            while ndstart < dimension:
                kernel_bufs = []
                global_size = []
                ev_run = []
                nCU = []
                t0 = time.time()

                if scalarArgs is not None:
                    kernel_bufs.extend(scalarArgs)

                if dimension > 0:
                    if ndstart + chunksize < dimension:
                        ndsize = chunksize
                    else:
                        ndsize = dimension - ndstart
#                    ndslice = slice(ndstart, ndstart + ndsize)
                else:
                    break

    # In case each photon has an array of input/output data we define a second
    # dimension
                if slicedROArgs is not None and dimension > 0:
                    for iarg, arg in enumerate(slicedROArgs):
                        # A sliced input may become scalar for one point.
                        arg = np.atleast_1d(arg)
                        newArg = np.concatenate([arg, arg[:nDiff]]) if needResize\
                            else arg
                        secondDim = np.int32(len(newArg) / dimension)
                        iSlice = slice(int(ndstart*secondDim),
                                       int((ndstart+ndsize)*secondDim))
                        kernel_bufs.extend([cl.Buffer(
                            self.cl_ctx[0], self.cl_mf.READ_ONLY |
                            self.cl_mf.COPY_HOST_PTR, hostbuf=newArg[iSlice])])

                if nonSlicedROArgs is not None:
                    for buf in nsRObuf:
                        kernel_bufs.extend([buf])

                if slicedRWArgs is not None:
                    for iarg, arg in enumerate(slicedRWArgs):
                        newArg = np.concatenate([arg, arg[:nDiff]]) if needResize\
                            else arg
                        secondDim = np.int32(len(newArg) / dimension)
                        iSlice = slice(int(ndstart*secondDim),
                                       int((ndstart+ndsize)*secondDim))
                        kernel_bufs.extend([cl.Buffer(
                            self.cl_ctx[0], self.cl_mf.READ_WRITE |
                            self.cl_mf.COPY_HOST_PTR, hostbuf=newArg[iSlice])])
                    global_size.extend([(np.int32(ndsize),)])

                if nonSlicedRWArgs is not None:
                    for buf in nsRWbuf:
                        kernel_bufs.extend([buf])
                    global_size.extend([np.array([1]).shape])
                t1 = time.time()

                if workGroupSize is None:
                    globalSize, local_size = global_size[0], None
                else:
                    globalSize, local_size = self._work_group_launch(
                        self.cl_ctx[0], kernel_bufs, ndsize, workGroupSize,
                        workGroupsPerPoint, scratchBytesPerPoint, localMemoryBytes)
                kernel = getattr(self.cl_program[0], kernelName)

                ev_run.extend([kernel(
                    self.cl_queue[0],
                    globalSize,
                    local_size,
                    *kernel_bufs)])

                for iev, ev in enumerate(ev_run):
                    status = cl.command_execution_status.to_string(
                        ev.command_execution_status)
                    if _DEBUG > 20:
                        print("ctx status {0} {1}".format(iev, status))

                if slicedRWArgs is not None:
                    for iarg, arg in enumerate(slicedRWArgs):
                        newArg = np.concatenate([arg, arg[:nDiff]]) if needResize\
                            else arg
                        secondDim = np.int32(len(newArg) / dimension)
                        iSlice = slice(int(ndstart*secondDim),
                                       int((ndstart+ndsize)*secondDim))
                        cl.enqueue_copy(self.cl_queue[0],
                                        slicedRWArgs[iarg][iSlice],
                                        kernel_bufs[iarg + rw_pos],
                                        is_blocking=self.cl_is_blocking)
                    if needResize:
                        for arg in slicedRWArgs:
                            arg = arg[:oldSize]
                    # ret += tuple(slicedRWArgs)

                if nonSlicedRWArgs is not None:
                    for iarg, arg in enumerate(nonSlicedRWArgs):
                        cl.enqueue_copy(self.cl_queue[0],
                                        nonSlicedRWArgs[iarg],
                                        kernel_bufs[iarg + nsrw_pos],
                                        is_blocking=self.cl_is_blocking)
                    if needResize:
                        for arg in nonSlicedRWArgs:
                            arg = arg[:oldSize]
                    # ret += tuple(nonSlicedRWArgs)

                ndstart += chunksize
                if complexity > 0:
                    pStat = 100 * ndstart / dimension if dimension > ndstart\
                        else 100
                    pStatStr = "{:.2f}% done".format(pStat)
                    if signal is not None:
                        signal.emit((pStatStr, pStat))
                    print(pStatStr)
                t1 = time.time()
                if isFirstRun:
                    tpr = t1 - t0 if t1 > t0 else .1  # protection for div by 0
                    chunksize = int(minWGS * np.ceil(
                            self.targetTimePerRun * startM / tpr))
                    isFirstRun = False

        if slicedRWArgs is not None:
            ret += tuple(slicedRWArgs)

        if nonSlicedRWArgs is not None:
            ret += tuple(nonSlicedRWArgs)
        # print("Total CL execution time:", time.time() - t0, "s")
        return ret
