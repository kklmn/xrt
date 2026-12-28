"""Cached directional shadow map for Qt Glow mechanical assemblies."""
import numpy as np

from ...commons import gl as backend, qt

if backend.isOpenGL:
    from OpenGL import GL as gl


_VERTEX = """
#version 410 core
layout(location = 0) in vec3 position;
uniform mat4 lightFromLocal;
void main() {
    gl_Position = lightFromLocal * vec4(position, 1.0);
}
"""
_FRAGMENT = """
#version 410 core
void main() {}
"""


def _light_matrices(parts):
    # Fit the light in physical space, independent of camera and axis scales.
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for _, mesh, index, pose in parts:
        a, b = mesh.surfaceBounds[index]
        center = pose[:3, :3] @ ((a + b) / 2) + pose[:3, 3]
        radius = np.abs(pose[:3, :3]) @ ((b - a) / 2)
        lo = np.minimum(lo, center - radius)
        hi = np.maximum(hi, center + radius)

    # WebGlow fits 6000 units inside a 10600-unit orthographic light volume.
    half = max(float(np.max(hi - lo)), 1e-6) * (5300. / 6000.)
    light = np.eye(4)
    light[:3, :3] = np.array([[.80, .60, 0.],
                              [-.48, .64, .60],
                              [-.36, .48, -.80]]) / half
    light[:3, 3] = -light[:3, :3] @ ((lo + hi) / 2)
    return {key: qt.QMatrix4x4(*(light @ pose).ravel())
            for key, _, _, pose in parts}


class AssemblyShadows:
    """Use the existing mesh VAOs in a depth-only pass before paintGL draws."""
    size = 2048

    def __init__(self):
        self.texture = self.fbo = 0
        self.program = self.previous = None
        self.signature = ()
        self.matrices = {}
        self.disabled = False

    def _allocate(self):
        program = qt.QOpenGLShaderProgram()
        if not (program.addShaderFromSourceCode(qt.QOpenGLShader.Vertex, _VERTEX)
                and program.addShaderFromSourceCode(qt.QOpenGLShader.Fragment,
                                                    _FRAGMENT)
                and program.link()):
            raise RuntimeError(program.log())
        self.program = program
        self.texture = gl.glGenTextures(1)
        target = gl.GL_TEXTURE_2D
        gl.glBindTexture(target, self.texture)
        gl.glTexImage2D(target, 0, gl.GL_DEPTH_COMPONENT24, self.size, self.size,
                        0, gl.GL_DEPTH_COMPONENT, gl.GL_UNSIGNED_INT, None)
        gl.glTexParameteri(target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(target, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(target, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(target, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(target, gl.GL_TEXTURE_COMPARE_MODE,
                           gl.GL_COMPARE_REF_TO_TEXTURE)
        gl.glTexParameteri(target, gl.GL_TEXTURE_COMPARE_FUNC, gl.GL_LEQUAL)

        self.fbo = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT,
                                  target, self.texture, 0)
        gl.glDrawBuffer(gl.GL_NONE)
        gl.glReadBuffer(gl.GL_NONE)
        status = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)
        if status != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Incomplete shadow framebuffer")

    def _render(self, parts, matrices):
        # QOpenGLWidget renders into its own framebuffer, often nonzero.
        draw = gl.glGetIntegerv(gl.GL_DRAW_FRAMEBUFFER_BINDING)
        read = gl.glGetIntegerv(gl.GL_READ_FRAMEBUFFER_BINDING)
        viewport = gl.glGetIntegerv(gl.GL_VIEWPORT)
        program = gl.glGetIntegerv(gl.GL_CURRENT_PROGRAM)
        vao = gl.glGetIntegerv(gl.GL_VERTEX_ARRAY_BINDING)
        mask = gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK)
        offset = gl.glIsEnabled(gl.GL_POLYGON_OFFSET_FILL)
        factor = gl.glGetFloatv(gl.GL_POLYGON_OFFSET_FACTOR)
        units = gl.glGetFloatv(gl.GL_POLYGON_OFFSET_UNITS)
        try:
            if not self.fbo:
                self._allocate()
            else:
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
            gl.glViewport(0, 0, self.size, self.size)
            gl.glDepthMask(gl.GL_TRUE)
            gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
            gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
            gl.glPolygonOffset(2., 4.)
            if not self.program.bind():
                raise RuntimeError(self.program.log())
            for key, mesh, index, _ in parts:
                self.program.setUniformValue("lightFromLocal", matrices[key])
                mesh.vao[index].bind()
                count = mesh.arrLengths[index]
                if mesh.ibo[index] is None:
                    gl.glDrawArrays(gl.GL_TRIANGLES, 0, count)
                else:
                    gl.glDrawElements(gl.GL_TRIANGLES, count,
                                      gl.GL_UNSIGNED_INT, None)
        finally:
            gl.glBindVertexArray(vao)
            gl.glUseProgram(program)
            gl.glPolygonOffset(factor, units)
            if not offset:
                gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
            gl.glDepthMask(mask)
            gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, draw)
            gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, read)
            gl.glViewport(*viewport)

    def prepare(self, casters):
        if self.disabled:
            return {}
        parts = list(casters)
        if not parts:
            if self.fbo:
                self.destroy()
            return {}
        active = gl.glGetIntegerv(gl.GL_ACTIVE_TEXTURE)
        gl.glActiveTexture(gl.GL_TEXTURE2)
        try:
            self.previous = gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D)
            # A mesh upload replaces its vertex buffer. Retain its identity
            # along with the visible parts and their individual world poses.
            signature = tuple((key, mesh.vbo_vertices[index], pose.tobytes())
                              for key, mesh, index, pose in parts)
            if signature != self.signature:
                matrices = _light_matrices(parts)
                self._render(parts, matrices)
                self.matrices = matrices
                self.signature = signature
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture)
            return self.matrices
        except Exception as exc:
            self.destroy()
            self.disabled = True
            print("Glow shadows disabled:", exc)
            return {}
        finally:
            gl.glActiveTexture(active)

    def release(self):
        if self.previous is not None:
            active = gl.glGetIntegerv(gl.GL_ACTIVE_TEXTURE)
            gl.glActiveTexture(gl.GL_TEXTURE2)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.previous)
            gl.glActiveTexture(active)
            self.previous = None

    def destroy(self):
        self.release()
        if self.fbo:
            gl.glDeleteFramebuffers(1, [self.fbo])
        if self.texture:
            gl.glDeleteTextures([self.texture])
        self.texture = self.fbo = 0
        self.program = None
        self.signature = ()
        self.matrices.clear()
        self.disabled = False
