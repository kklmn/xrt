# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 13:23:24 2026

"""

import copy
import inspect
from ctypes import c_void_p
import numpy as np

from .._utils import create_qt_buffer, update_qt_buffer
from .._utils import (is_oe, is_dcm, is_plate, is_aperture, is_screen)
from ...commons.render_materials import (
    AUTO_MATERIALS, SELECTED_AMBIENT, get_render_material)

from ...commons import qt
from ...commons import gl

from ....backends import raycing
from ....backends.raycing import oes as roes
from ....backends.raycing import apertures as rapts
from ....backends.raycing import materials as rmats
from ....backends.raycing import sources as rsources
from ....backends.raycing import stages as rst
from ....backends.raycing.sources import Beam

try:
    from stl import mesh
    isSTLsupported = True
except ImportError:
    isSTLsupported = False

__author__ = "Roman Chernikov, Konstantin Klementiev"
__date__ = "27 Jan 2026"


def _set_surface_material(shader, material, isSelected, uniform="frontMaterial"):
    ambient = SELECTED_AMBIENT if isSelected else material.ambient
    shader.setUniformValue(f"{uniform}.ambient", qt.QVector4D(*ambient, 1.))
    shader.setUniformValue(f"{uniform}.diffuse",
                           qt.QVector4D(*material.diffuse, 1.))
    shader.setUniformValue(f"{uniform}.specular",
                           qt.QVector4D(*material.specular, 1.))
    shader.setUniformValue(f"{uniform}.shininess", material.shininess)


def contour_segments(paths, closed=False):
    """Convert physical edge paths to independent GL_LINES segments."""
    segments = []
    for path in paths:
        path = np.asarray(path)
        if closed and len(path) > 1 and not np.allclose(path[0], path[-1]):
            path = np.vstack((path, path[0]))
        if len(path) > 1:
            segments.append(np.stack((path[:-1], path[1:]), axis=1))
    return np.concatenate(segments).reshape(-1, 3).astype(np.float32)\
        if segments else np.empty((0, 3), dtype=np.float32)


def mesh_contour_segments(vertices, indices=None, creaseAngle=30.):
    """Find boundaries and creases, excluding triangle diagonals and seams."""
    vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    if not len(vertices):
        return np.empty((0, 3), dtype=np.float32)
    # Generated face meshes and STL files duplicate vertices at shared edges.
    extent = np.max(np.ptp(vertices, axis=0))
    tolerance = max(extent * 1e-7, np.finfo(float).eps)
    keys = np.rint((vertices - vertices.min(axis=0)) / tolerance).astype(
        np.int64)
    _, representatives, welded = np.unique(
        keys, axis=0, return_index=True, return_inverse=True)
    triangles = np.arange(len(vertices)) if indices is None else\
        np.asarray(indices)
    triangles = triangles.reshape(-1, 3)
    points = vertices[triangles]
    normals = np.cross(points[:, 1] - points[:, 0],
                       points[:, 2] - points[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    edges = {}
    for triangle, normal, length in zip(welded[triangles], normals, lengths):
        if length <= tolerance**2 or len(set(triangle)) < 3:
            continue
        normal = normal / length
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((triangle[a], triangle[b])))
            edges.setdefault(edge, []).append(normal)
    threshold = np.cos(np.radians(creaseAngle))
    selected = [edge for edge, normals in edges.items()
                if len(normals) == 1 or any(
                    abs(np.dot(normals[0], normal)) < threshold
                    for normal in normals[1:])]
    return vertices[representatives[np.asarray(selected, dtype=int)]].reshape(
        -1, 3).astype(np.float32) if selected else\
        np.empty((0, 3), dtype=np.float32)


class Beam3D():

    vertex_source = '''
    #version 410 core

    layout(location = 0) in vec3 position_start;
    layout(location = 3) in vec3 position_end;

    layout(location = 1) in float colorAxis;
    layout(location = 2) in float intensity;

    uniform sampler1D hsvTexture;

    uniform float opacity;
    uniform float iMax;
    uniform float cutoffI;
    uniform vec2 colorMinMax;
    uniform vec2 colorSelMinMax;
    uniform int useColorSelection;

    uniform mat4 mPV;
    uniform mat4 modelStart;
    uniform mat4 modelEnd;

    uniform vec4 gridMask;
    uniform vec4 gridProjection;

    out vec4 vs_out_start;
    out vec4 vs_out_end;
    out vec4 vs_out_color;
    out float vs_out_selected;

    float hue;
    float normalized_intensity;
    float intensity_v;
    vec4 hrgb;

    void main()
    {

     vs_out_start = mPV * (gridMask * (modelStart * vec4(position_start, 1.0))+
                           gridProjection);
     vs_out_end = mPV * (gridMask * (modelEnd * vec4(position_end, 1.0)) +
                         gridProjection);

     hue = (colorAxis - colorMinMax.x) / (colorMinMax.y - colorMinMax.x);
     normalized_intensity = iMax > 0.0 ? intensity/iMax : 0.0;
     intensity_v = opacity*normalized_intensity;
     hrgb = vec4(texture(hsvTexture, hue*0.85).rgb, intensity_v);

     vs_out_color = hrgb;
     vs_out_selected = 1.0;
     if (useColorSelection != 0 &&
         (colorAxis < colorSelMinMax.x || colorAxis > colorSelMinMax.y)) {
         vs_out_selected = 0.0;
     }
     if (normalized_intensity <= cutoffI) {
         vs_out_selected = 0.0;
     }

    }
    '''

    geometry_source = '''
    #version 410 core

    layout(points) in;
    layout(line_strip, max_vertices = 2) out;

    in vec4 vs_out_start[];
    in vec4 vs_out_end[];
    in vec4 vs_out_color[];
    in float vs_out_selected[];

    uniform float pointSize;

    out vec4 gs_out_color;

    void main() {

        if (vs_out_selected[0] < 0.5) {
            return;
        }

        gl_Position = vs_out_start[0];
        gl_PointSize = pointSize;
        gs_out_color = vs_out_color[0];
        EmitVertex();

        gl_Position = vs_out_end[0];
        gs_out_color = vs_out_color[0];
        EmitVertex();

        EndPrimitive();
    }
    '''

    compute_source = '''
    #version 430

    layout(local_size_x = 32) in;

    layout(std430, binding = 0) buffer VertexBuffer {
        vec3 position[];
    };

    layout(std430, binding = 1) buffer ColorBuffer {
        float color[];
    };

    layout(std430, binding = 2) buffer StateBuffer {
        float state[];
    };

    layout(std430, binding = 3) buffer IntensityBuffer {
        float intensity[];
    };

    layout(std430, binding = 4) buffer RedBuffer {
        int red[];
    };

    layout(std430, binding = 5) buffer GreenBuffer {
        int green[];
    };

    layout(std430, binding = 6) buffer BlueBuffer {
        int blue[];
    };

    layout(std430, binding = 7) buffer IndexBuffer {
        uint ind_out[];
    };

    uniform sampler1D hsvTexture;

    uniform vec2 numBins;
    uniform vec4 bounds; // Min and max for X,Y as [[xmin, ymin], [xmax, ymax]]
    uniform vec2 colorMinMax;
    uniform float iMax;

    vec3 rgb_color;

    void main(void) {
        uint idx = gl_GlobalInvocationID.x;

        vec2 normalized = (position[idx].xy - bounds.xy) /
            (bounds.zw - bounds.xy);
        vec2 binIndex = vec2(normalized.x * numBins.x,
                             normalized.y * numBins.y);
        uint flatIndex = uint(binIndex.x) + uint(binIndex.y * numBins.x);

        float hue = (color[idx] - colorMinMax.x) /
            (colorMinMax.y - colorMinMax.x);
        if (state[idx] > 0) {
                rgb_color =  intensity[idx] / iMax * 10000. *
                texture(hsvTexture, hue*0.85).rgb;
        } else {
                rgb_color = vec3(0, 0, 0);
        };

        atomicAdd(red[flatIndex], int(rgb_color.x));
        atomicAdd(green[flatIndex], int(rgb_color.y));
        atomicAdd(blue[flatIndex], int(rgb_color.z));
        ind_out[idx] = flatIndex;
    }
    '''

    fragment_source = '''
    #version 410 core

    in vec4 gs_out_color;

    out vec4 fragColor;

    void main()
    {
      fragColor = gs_out_color;
    }
    '''

    vertex_source_point = '''
    #version 410 core

    layout(location = 0) in vec3 position_start;
    layout(location = 1) in float colorAxis;
    layout(location = 2) in float intensity;

    uniform sampler1D hsvTexture;

    uniform float opacity;
    uniform float iMax;
    uniform float cutoffI;
    uniform int isLost;
    uniform vec2 colorMinMax;
    uniform vec2 colorSelMinMax;
    uniform int useColorSelection;

    uniform mat4 mPV;
    uniform mat4 modelStart;

    uniform float pointSize;
    uniform vec4 gridMask;
    uniform vec4 gridProjection;

    out vec4 vs_out_color;
    out float vs_out_selected;

    float hue;
    vec4 hrgb;
    float normalized_intensity;
    float intensity_v;

    void main()
    {

     gl_Position = mPV * (gridMask * (modelStart * vec4(position_start, 1.0)) +
                          gridProjection);
     gl_PointSize = pointSize;

     hue = (colorAxis - colorMinMax.x) / (colorMinMax.y - colorMinMax.x);
     normalized_intensity = iMax > 0.0 ? intensity/iMax : 0.0;
     intensity_v = opacity*normalized_intensity;
     hrgb = vec4(texture(hsvTexture, hue*0.85).rgb, intensity_v);

     vs_out_color = hrgb;
     vs_out_selected = 1.0;
     if (useColorSelection != 0 &&
         (colorAxis < colorSelMinMax.x || colorAxis > colorSelMinMax.y)) {
         vs_out_selected = 0.0;
     }
     if (normalized_intensity <= cutoffI) {
         vs_out_selected = 0.0;
     }

    }
    '''

    fragment_source_point = '''
    #version 410 core

    in vec4 vs_out_color;
    in float vs_out_selected;

    out vec4 fragColor;

    void main()
    {

      if (vs_out_selected < 0.5) {
        discard;
      }

      fragColor = vs_out_color;

    }
    '''


class OEMesh3D():
    """Container for an optical element mesh"""

    vertex_source = '''
    #version 410 core
    layout(location = 0) in vec3 position;
    layout(location = 1) in vec3 normals;

    out vec4 w_position;  // position of the vertex in world space
    out vec3 varyingNormalDirection;  // surface normal vector in world space
    out vec3 localPos;

    uniform mat4 model;
    uniform mat4 projection;
    uniform mat4 view;

    uniform mat3 m_3x3_inv_transp;
    //varying vec2 texUV;

    void main()
    {
      localPos = position;
      w_position = model * vec4(position, 1.);
      varyingNormalDirection = normalize(m_3x3_inv_transp * normals);

      //mat4 mvp = projection*view*model;
      gl_Position = projection*view*model * vec4(position, 1.);

    }
    '''

    fragment_source = '''
    #version 410 core

    in vec4 w_position;  // position of the vertex in world space
    in vec3 varyingNormalDirection;  // surface normal vector in world space
    in vec3 localPos;

    uniform mat4 projection;
    uniform mat4 v_inv;
    uniform vec2 texlimitsx;
    uniform vec2 texlimitsy;
    uniform sampler2D u_texture;
    uniform int useCoatingMask;
    uniform sampler2D beamHistogram;
    uniform int useBeamTexture;
    uniform vec2 beamLimitsX;
    uniform vec2 beamLimitsY;
    uniform vec2 beamLimitsZ;
    uniform float histogramOpacity;
    uniform float surfOpacity;

    uniform mat4 localFrame;
    uniform mat4 lightFromLocal;
    uniform sampler2DShadow shadowMap;
    uniform int hasShadow;
    const vec3 keyLight = vec3(0.36, -0.48, 0.80);

    float visibility(vec3 worldNormal)
    {
      if (hasShadow == 0)
        return 1.0;

      // Match WebGlow's two-unit normal bias in its 6000-unit assembly.
      vec3 p = (lightFromLocal * vec4(localPos, 1.0)).xyz;
      p += (2.0 / 5300.0) * vec3(dot(worldNormal, vec3(0.8, 0.6, 0.0)),
                                  dot(worldNormal, vec3(-0.48, 0.64, 0.6)),
                                  -dot(worldNormal, keyLight));
      // Both passes use OpenGL clip coordinates, including depth.
      vec3 uvz = p * 0.5 + 0.5;
      vec2 pixel = 1.0 / vec2(textureSize(shadowMap, 0));
      float lit = 0.0;
      for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
          lit += texture(shadowMap, uvz + vec3(vec2(x, y) * pixel, 0.0));
      return lit / 9.0;
    }

    out vec4 fragColor;

    const int lightCount = 8;
    const vec3 lightDirections[8] = vec3[8](
      vec3( 1.0,  1.0,  1.0),
      vec3( 1.0,  1.0, -1.0),
      vec3( 1.0, -1.0,  1.0),
      vec3( 1.0, -1.0, -1.0),
      vec3(-1.0,  1.0,  1.0),
      vec3(-1.0,  1.0, -1.0),
      vec3(-1.0, -1.0,  1.0),
      vec3(-1.0, -1.0, -1.0)
    );
    const vec3 lightDiffuse = vec3(0.45, 0.45, 0.45);
//    const vec3 lightDiffuse = vec3(0.35, 0.35, 0.35);
    const vec3 lightSpecular = vec3(1.0, 1.0, 1.0);
    const float diffuseScale = 0.22;
    const float specularScale = 0.75;
    const float fresnelScale = 0.25;
    vec4 scene_ambient = vec4(0.28, 0.28, 0.28, 1.0);
//    vec4 scene_ambient = vec4(0.48, 0.48, 0.48, 1.0);

    struct material
    {
      vec4 ambient;
      vec4 diffuse;
      vec4 specular;
      float shininess;
    };

    uniform material frontMaterial;
    uniform material coatingMaterial;

    void main()
    {
      material surface = frontMaterial;
      if (useCoatingMask != 0)
        {
          vec2 uv = (localPos.xy - vec2(texlimitsx.x, texlimitsy.x)) /
                    vec2(texlimitsx.y - texlimitsx.x, texlimitsy.y - texlimitsy.x);
          if (texture(u_texture, uv).r > 0.5)
            surface = coatingMaterial;
        }
      vec3 normalDirection = normalize(varyingNormalDirection);
      // In orthographic mode every fragment sees the same eye direction.
      vec3 viewDirection = projection[3][3] == 0.0
        ? normalize(v_inv[3].xyz - w_position.xyz) : v_inv[2].xyz;
      normalDirection = faceforward(normalDirection, -viewDirection,
                                    normalDirection);

      vec3 ambientLighting = vec3(scene_ambient) * vec3(surface.ambient);

      vec3 diffuseReflection = vec3(0.0, 0.0, 0.0);
      vec3 specularReflection = vec3(0.0, 0.0, 0.0);
      float gloss = max(surface.shininess * 1.6, 1.0);
      for (int i = 0; i < lightCount; ++i)
        {
          vec3 lightDirection = normalize(lightDirections[i]);
          float normalLight = max(0.0, dot(normalDirection, lightDirection));
          diffuseReflection += lightDiffuse * vec3(surface.diffuse) *
            normalLight;
          if (normalLight > 0.0)
            {
              specularReflection += lightSpecular *
                vec3(surface.specular) *
                pow(max(0.0, dot(reflect(-lightDirection, normalDirection),
                                 viewDirection)), gloss);
            }
        }
      diffuseReflection *= diffuseScale;
      specularReflection *= specularScale;
      specularReflection += vec3(surface.specular) * fresnelScale *
        pow(clamp(1.0 - dot(normalDirection, viewDirection), 0.0, 1.0), 5.0);

      vec3 worldNormal = normalize(transpose(mat3(localFrame)) * normalDirection);
      float direct = max(0.0, dot(worldNormal, keyLight));
      vec3 sky = reflect(-viewDirection, normalDirection);
      float panel = smoothstep(0.1, 0.9, sky.z) +
                    0.45 * pow(max(0.0, sky.x), 12.0);
      vec3 metal = (ambientLighting + diffuseReflection) *
                   (0.60 + 0.32 * normalDirection.z) +
                   specularReflection + 0.23 * panel * surface.specular.rgb +
                   surface.ambient.rgb * (0.12 + 0.36 * direct);
      vec3 shaded = metal * (0.64 + 0.36 * visibility(worldNormal));
      fragColor = vec4(shaded * vec3(0.97, 1.0, 1.07), surfOpacity);
      if (useBeamTexture != 0)
        {
          vec2 uv = (localPos.xy - vec2(beamLimitsX.x, beamLimitsY.x)) /
                    vec2(beamLimitsX.y - beamLimitsX.x, beamLimitsY.y - beamLimitsY.x);
          if (all(greaterThan(uv, vec2(0.0))) &&
              all(lessThan(uv, vec2(1.0))) &&
              localPos.z >= beamLimitsZ.x && localPos.z <= beamLimitsZ.y)
            fragColor.rgb += texture(beamHistogram, uv).rgb * histogramOpacity;
        }
    }
    '''

    vertex_source_flat = '''
    #version 410 core

    struct Material {
        vec3 ambient;
        vec3 diffuse;
        vec3 specular;
        float shininess;
    };

    struct Light {
        vec3 position;
        vec3 ambient;
        vec3 diffuse;
        vec3 specular;
    };

    layout(location = 0) in vec3 position;
    layout(location = 1) in vec3 normals;

    uniform mat4 model;
    uniform mat4 projection;
    uniform mat4 view;

    uniform vec2 texlimitsx;
    uniform vec2 texlimitsy;
    //uniform vec2 texlimitsz;

    uniform vec3 lightPos;
    uniform vec3 viewPos;
    uniform Material material;
    uniform Light light;
    uniform float surfOpacity;

    //uniform vec3 lightColor;

    out vec4 color_out;
    out vec2 texUV;


    void main()
    {
        vec4 worldCoord = model * vec4(position, 1.0);
        gl_Position = projection * view * worldCoord;

        vec3 ambient = light.ambient * material.ambient;
        vec3 norm = vec3(model * vec4(normals, 0));
        vec3 lightDir = vec3(0, 0, -1);
        //vec3 lightDir = normalize(lightPos - worldCoord.xyz);

        float diff = max(dot(norm, -lightDir), 0.0);
        vec3 diffuse = light.diffuse * (diff * material.diffuse);

        vec3 viewDir = normalize(viewPos - worldCoord.xyz);
        vec3 reflectDir = reflect(lightDir, norm);
        float spec = pow(max(dot(viewDir, reflectDir), 0.0),
                         material.shininess);
        vec3 specular = light.specular * (spec * material.specular);
        //vec3 result = ambient + diffuse + specular;
        vec3 result = ambient + specular;
        color_out = vec4(result, surfOpacity);

        texUV = vec2((position.x-texlimitsx.x)/(texlimitsx.y-texlimitsx.x),
                     (position.y-texlimitsy.x)/(texlimitsy.y-texlimitsy.x));
    }
    '''

    fragment_source_flat = '''
    #version 410 core

    in vec4 color_out;
    in vec2 texUV;

    uniform sampler2D u_texture;
    uniform float opacity;
    vec4 histColor;

    out vec4 fragColor;

    void main()
    {

     if (texUV.x>0 && texUV.x<1 && texUV.y>0 && texUV.y<1)
         histColor = texture(u_texture, texUV);
     else
         histColor = vec4(0, 0, 0, 0);

     //gl_FragColor = vec4(color_out+histColor);
     fragColor = color_out;
    }
    '''

    vertex_contour = '''
    #version 410 core
    layout(location = 0) in vec3 position;

    uniform mat4 model;
    uniform mat4 projection;
    uniform mat4 view;
    uniform vec3 cScale;
    uniform float depthBias;

    void main()
    {
        vec3 rPos = position*cScale;
        gl_Position = projection*view*model*vec4(rPos, 1.);
        gl_Position.z -= depthBias * gl_Position.w;
    }
    '''

    fragment_contour = '''
    #version 410 core
    uniform vec4 cColor;
    out vec4 fragColor;

    void main()
    {
        fragColor = cColor;
    }
    '''

    vertex_magnet = """
    #version 410 core
    layout (location = 0) in vec3 inPosition;
    layout (location = 1) in vec3 inNormal;
    layout (location = 2) in vec3 instancePosition;
    layout (location = 3) in vec3 instanceColor;

    uniform mat4 model;
    uniform mat4 view;
    uniform mat4 projection;
    uniform mat4 scale;
    uniform mat3 m_3x3_inv_transp;

    out vec4 w_position;
    out vec3 varyingNormalDirection;
    out vec3 DiffuseColor;

    void main()
    {
        vec4 scaledPos = vec4(inPosition, 1.0) * scale;
        w_position = model * vec4(scaledPos.xyz + instancePosition, 1.0);

        gl_Position = projection * view * w_position;

        varyingNormalDirection = normalize(m_3x3_inv_transp * inNormal);
        DiffuseColor = instanceColor;


    }
    """

    fragment_magnet = """
    #version 410 core

    in vec4 w_position;
    in vec3 varyingNormalDirection;
    in vec3 DiffuseColor;
    out vec4 fragColor;

    uniform mat4 v_inv;

    const int lightCount = 8;
    const vec3 lightDirections[8] = vec3[8](
      vec3( 1.0,  1.0,  1.0),
      vec3( 1.0,  1.0, -1.0),
      vec3( 1.0, -1.0,  1.0),
      vec3( 1.0, -1.0, -1.0),
      vec3(-1.0,  1.0,  1.0),
      vec3(-1.0,  1.0, -1.0),
      vec3(-1.0, -1.0,  1.0),
      vec3(-1.0, -1.0, -1.0)
    );
    const vec3 lightDiffuse = vec3(0.35, 0.35, 0.35);
    const vec3 lightSpecular = vec3(1.0, 1.0, 1.0);
    const float diffuseScale = 0.08;
    const float specularScale = 0.55;
    const float fresnelScale = 0.20;
    vec4 scene_ambient = vec4(0.28, 0.28, 0.28, 1.0);

    struct material
    {
      vec4 ambient;
      vec4 diffuse;
      vec4 specular;
      float shininess;
    };

    uniform material frontMaterial;

    void main()
    {

      vec3 normalDirection = normalize(varyingNormalDirection);
      vec3 viewDirection = normalize(vec3(v_inv * vec4(0.0, 0.0, 0.0, 1.0) -
                                          w_position));

      vec3 ambientLighting = DiffuseColor * vec3(frontMaterial.ambient);

      vec3 diffuseReflection = vec3(0.0, 0.0, 0.0);
      vec3 specularReflection = vec3(0.0, 0.0, 0.0);
      float gloss = max(frontMaterial.shininess * 1.6, 1.0);
      for (int i = 0; i < lightCount; ++i)
        {
          vec3 lightDirection = normalize(lightDirections[i]);
          float normalLight = max(0.0, dot(normalDirection, lightDirection));
          diffuseReflection += lightDiffuse * vec3(frontMaterial.diffuse) *
            DiffuseColor * normalLight;
          if (normalLight > 0.0)
            {
              specularReflection += lightSpecular *
                vec3(frontMaterial.specular) *
                pow(max(0.0, dot(reflect(-lightDirection, normalDirection),
                                 viewDirection)), gloss);
            }
        }
      diffuseReflection *= diffuseScale;
      specularReflection *= specularScale;
      specularReflection += vec3(frontMaterial.specular) * fresnelScale *
        pow(1.0 - max(0.0, dot(normalDirection, viewDirection)), 5.0);

        fragColor = vec4(ambientLighting + diffuseReflection +
                         specularReflection, 1.0);

    }
    """

    vertex_trajectory = """
    #version 410 core
    layout (location = 0) in vec3 inPosition;
    layout (location = 1) in vec3 instanceShift;
    layout (location = 2) in vec3 instanceAxisX;
    layout (location = 3) in vec3 instanceAxisZ;

    uniform mat4 model;
    uniform mat4 view;
    uniform mat4 projection;
    uniform int renderEnvelope;
    uniform vec2 envelopeRadii;

    vec3 localPosition;

    void main()
    {
        if (renderEnvelope == 0)
            localPosition = inPosition + instanceShift;
        else
            localPosition = instanceShift +
                envelopeRadii.x * inPosition.x * instanceAxisX +
                envelopeRadii.y * inPosition.y * instanceAxisZ;

        gl_Position = projection * view * model * vec4(localPosition, 1.0);
    }
    """

    fragment_trajectory = """
    #version 410 core

    uniform vec4 trajectoryColor;

    out vec4 fragColor;

    void main()
    {
        fragColor = trajectoryColor;
    }
    """

    def __init__(self, parentOE, parentWidget):
        self.oe = parentOE
        self.parent = parentWidget
        self.isStl = False
        self.shader = {}
        self.shader_c = {}
        self.vao = {}
        self.vao_c = {}
        self.ibo = {}
        self.opticalFaces = {}
        self.coatingTextures = {}
        self.beamTexture = {}
        self.beamLimits = {}
        self.transMatrix = {}
        self.arrLengths = {}

        self.vbo_vertices = {}
        self.vbo_normals = {}
        self.vbo_positions = {}
        self.vbo_colors = {}

        self.vbo_contour = {}
        self.contourLengths = {}
        self.contourVertices = {}
        self.surfaceBounds = {}
        self._firstPlateEdges = None
        self.trajectory = None
        self.trajectory_vao = None
        self.trajectory_vbo_vertices = None
        self.trajectory_vbo_shifts = None
        self.trajectory_vertex_count = 0
        self.trajectory_instance_count = 0
        self.envelope_vao = None
        self.envelope_vbo_vertices = None
        self.envelope_vbo_centers = None
        self.envelope_vbo_axes_x = None
        self.envelope_vbo_axes_z = None
        self.envelope_vertex_count = 0
        self.envelope_instance_count = 0
        self.envelope_step = None

        self.sync_rendering_settings()
        self.showLocalAxes = False
        self.isEnabled = False
        self.stencilNum = 0

        self.cube_vertices = np.array([
            # Positions           Normals
            # Front face
            -0.5, -0.5,  0.5,  0.0,  0.0,  1.0,
            0.5, -0.5,  0.5,  0.0,  0.0,  1.0,
            0.5,  0.5,  0.5,  0.0,  0.0,  1.0,
            0.5,  0.5,  0.5,  0.0,  0.0,  1.0,
            -0.5,  0.5,  0.5,  0.0,  0.0,  1.0,
            -0.5, -0.5,  0.5,  0.0,  0.0,  1.0,

            # Back face
            -0.5, -0.5, -0.5,  0.0,  0.0, -1.0,
            -0.5,  0.5, -0.5,  0.0,  0.0, -1.0,
            0.5,  0.5, -0.5,  0.0,  0.0, -1.0,
            0.5,  0.5, -0.5,  0.0,  0.0, -1.0,
            0.5, -0.5, -0.5,  0.0,  0.0, -1.0,
            -0.5, -0.5, -0.5,  0.0,  0.0, -1.0,

            # Left face
            -0.5,  0.5,  0.5, -1.0,  0.0,  0.0,
            -0.5,  0.5, -0.5, -1.0,  0.0,  0.0,
            -0.5, -0.5, -0.5, -1.0,  0.0,  0.0,
            -0.5, -0.5, -0.5, -1.0,  0.0,  0.0,
            -0.5, -0.5,  0.5, -1.0,  0.0,  0.0,
            -0.5,  0.5,  0.5, -1.0,  0.0,  0.0,

            # Right face
            0.5,  0.5,  0.5,  1.0,  0.0,  0.0,
            0.5, -0.5,  0.5,  1.0,  0.0,  0.0,
            0.5, -0.5, -0.5,  1.0,  0.0,  0.0,
            0.5, -0.5, -0.5,  1.0,  0.0,  0.0,
            0.5,  0.5, -0.5,  1.0,  0.0,  0.0,
            0.5,  0.5,  0.5,  1.0,  0.0,  0.0,

            # Bottom face
            -0.5, -0.5, -0.5,  0.0, -1.0,  0.0,
            0.5, -0.5, -0.5,  0.0, -1.0,  0.0,
            0.5, -0.5,  0.5,  0.0, -1.0,  0.0,
            0.5, -0.5,  0.5,  0.0, -1.0,  0.0,
            -0.5, -0.5,  0.5,  0.0, -1.0,  0.0,
            -0.5, -0.5, -0.5,  0.0, -1.0,  0.0,

            # Top face
            -0.5,  0.5, -0.5,  0.0,  1.0,  0.0,
            -0.5,  0.5,  0.5,  0.0,  1.0,  0.0,
            0.5,  0.5,  0.5,  0.0,  1.0,  0.0,
            0.5,  0.5,  0.5,  0.0,  1.0,  0.0,
            0.5,  0.5, -0.5,  0.0,  1.0,  0.0,
            -0.5,  0.5, -0.5,  0.0,  1.0,  0.0,
        ], dtype=np.float32)

    def sync_rendering_settings(self):
        if self.parent is None:
            self.oeThickness = 5
            self.apertureThickness = 0.1
            self.apertureBladeWidth = 5
            self.apertureDefaultSpan = 10
            self.slitThicknessFraction = 50
            self.tiles = [25, 25]
        else:
            self.oeThickness = self.parent.oeThickness
            self.apertureBladeWidth = self.parent.apertureBladeWidth
            self.apertureDefaultSpan = self.parent.apertureDefaultSpan
            self.apertureThickness = self.parent.apertureThickness
            self.slitThicknessFraction = self.parent.slitThicknessFraction
            self.tiles = self.parent.tiles

        options = getattr(self.oe, 'renderOptions', None) or {}
        self.apertureStyle = options.get('style') or getattr(
            self.oe, 'renderStyle', None)
        if is_aperture(self.oe):
            legacySizes = getattr(self.oe, 'renderSize', None) or {}
            for attrName, key in (
                    ('slitThicknessFraction', 'slitThicknessFraction'),
                    ('apertureBladeWidth', 'apertureBladeWidth'),
                    ('apertureDefaultSpan', 'apertureDefaultSpan'),
                    ('apertureThickness', 'thickness')):
                value = options.get(key)
                if value is None:
                    value = legacySizes.get(attrName)
                if value is not None:
                    setattr(self, attrName, value)

    def get_aperture_frame_width(self, renderStyle=None):
        if renderStyle != 'mask':
            return self.apertureBladeWidth
        try:
            scale = float(self.slitThicknessFraction) / 50.
        except (TypeError, ValueError):
            scale = 1.
        return self.apertureBladeWidth * scale

    def update_surface_mesh(self, is2ndXtal=False):
        pass

    @staticmethod
    def _contains_auto(value):
        if isinstance(value, str):
            return 'auto' in value.lower()
        if isinstance(value, (list, tuple)):
            return any(OEMesh3D._contains_auto(v) for v in value)
        return False

    @staticmethod
    def _is_unresolved_angle(value):
        return raycing.is_auto_align_value(value)

    @staticmethod
    def _has_unresolved_auto(oe):
        if hasattr(oe, 'center') and OEMesh3D._contains_auto(oe.center):
            return True

        for attr in ('pitch', 'roll', 'yaw', 'positionRoll',
                     'extraPitch', 'extraRoll', 'extraYaw', 'alpha',
                     'bragg', 'braggOffset', 'cryst1roll', 'cryst2roll',
                     'cryst2pitch', 'cryst2finePitch'):
            if hasattr(oe, attr) and \
                    OEMesh3D._is_unresolved_angle(getattr(oe, attr)):
                return True
        return False

    def update_transformation_matrix(self):
        for elIndex in range(len(self.transMatrix)):
            self.transMatrix[elIndex] = self.get_loc2glo_transformation_matrix(
                    self.oe, is2ndXtal=bool(elIndex))

    @staticmethod
    def get_loc2glo_transformation_matrix(oe, is2ndXtal=False):

        if hasattr(oe, 'local_to_global'):  # all OEs except Sources
            if OEMesh3D._has_unresolved_auto(oe):
                return qt.QMatrix4x4()
            lb = Beam(nrays=4)
            lb.x[1] = lb.y[2] = lb.z[3] = 1.

            if isinstance(oe, rst.OneXStage) and not is_dcm(oe):
                lb.x += oe.dx

            try:
                if is_screen(oe):
                    gb = Beam(copyFrom=lb)
                    gb.x, gb.y, gb.z = oe.local_to_global(lb.x, lb.y, lb.z)
                else:
                    gb = oe.local_to_global(lb, returnBeam=True,
                                            is2ndXtal=is2ndXtal)
            except Exception as e:
                print(e)
                return qt.QMatrix4x4()
            tr = np.array([gb.x[0], gb.y[0], gb.z[0]])

            rot = []
            for i in range(3):
                rot.append(np.array([gb.x[i+1], gb.y[i+1], gb.z[i+1]]) - tr)
            orientation = qt.QMatrix4x4(rot[0][0], rot[1][0], rot[2][0], tr[0],
                                        rot[0][1], rot[1][1], rot[2][1], tr[1],
                                        rot[0][2], rot[1][2], rot[2][2], tr[2],
                                        0.0, 0.0, 0.0, 1.0)
        else:
            if OEMesh3D._has_unresolved_auto(oe):
                return qt.QMatrix4x4()

            lb = Beam(nrays=4)
            lb.x[1] = lb.y[2] = lb.z[3] = 1.

            pitch = getattr(oe, 'pitch', 0)
            roll = getattr(oe, 'roll', 0)
            yaw = getattr(oe, 'yaw', 0)
            if pitch or roll or yaw:
                raycing.rotate_beam(
                    lb, pitch=pitch, roll=roll, yaw=yaw, skip_abc=True)

            center = getattr(oe, 'center', None)
            beamLine = getattr(oe, 'bl', None)
            if beamLine is not None:
                raycing.virgin_local_to_global(
                    beamLine, lb, center, skip_abc=True)
            elif center is not None:
                lb.x += center[0]
                lb.y += center[1]
                lb.z += center[2]

            tr = np.array([lb.x[0], lb.y[0], lb.z[0]])

            rot = []
            for i in range(3):
                rot.append(np.array(
                    [lb.x[i+1], lb.y[i+1], lb.z[i+1]]) - tr)
            orientation = qt.QMatrix4x4(rot[0][0], rot[1][0], rot[2][0], tr[0],
                                        rot[0][1], rot[1][1], rot[2][1], tr[1],
                                        rot[0][2], rot[1][2], rot[2][2], tr[2],
                                        0.0, 0.0, 0.0, 1.0)

        return orientation

    def siemens_star(self, radius, nSpokes, phi0, thickness):
        def append_mesh(v_all, n_all, i_all, v, n, i):
            offset = len(v_all)
            v_all.extend(v)
            n_all.extend(n)
            i_all.extend((i + offset).tolist())

        vertices_all = []
        normals_all = []
        indices_all = []

        edges = (
            np.linspace(0, 2*np.pi, nSpokes * 2, endpoint=False) -
            np.pi/nSpokes/2 - phi0
        )

        spoke_edges = edges.reshape(nSpokes, 2)

        for phimin, phimax in spoke_edges:
            v, n, i = self.generate_disk_ring_segment(
                rmin=0.0,
                rmax=radius,
                phimin=phimin,
                phimax=phimax,
                thickness=thickness,
                radial_steps=1,
                angular_steps=1
            )
            append_mesh(vertices_all, normals_all, indices_all, v, n, i)

        return (
            np.asarray(vertices_all, dtype=np.float32),
            np.asarray(normals_all, dtype=np.float32),
            np.asarray(indices_all, dtype=np.uint32),
        )

    @staticmethod
    def generate_disk_ring_segment(
            rmin=0, rmax=10, phimin=0, phimax=2*np.pi,
            thickness=0.1, radial_steps=5, angular_steps=60,
            center_z=0.0, dtype=np.float32, chordOffset=None):
        """Build a cylinder sector or a solid section closed by y=chordOffset."""
        if chordOffset is not None:
            if rmin != 0 or not -rmax < chordOffset < rmax:
                raise ValueError('The chord must cross a solid disk')
            half_arc = np.arccos(chordOffset / rmax)
            phimin, phimax = np.pi / 2 - half_arc, np.pi / 2 + half_arc

        dphi = phimax - phimin
        if dphi <= 0:
            print("phimax must be > phimin")

        full_circle = np.isclose(dphi, 2*np.pi)

        z0 = center_z - thickness / 2.0
        z1 = center_z + thickness / 2.0

        vertices = []
        normals = []
        indices = []

        def add_face_grid(vgrid, ngrid):
            """
            Add a structured quad grid as two triangles per cell.

            vgrid, ngrid: shape (nr, na, 3)
            """
            base = len(vertices)
            nr, na, _ = vgrid.shape

            vertices.extend(vgrid.reshape(-1, 3))
            normals.extend(ngrid.reshape(-1, 3))

            for i in range(nr - 1):
                for j in range(na - 1):
                    a = base + i * na + j
                    b = a + 1
                    c = base + (i + 1) * na + j
                    d = c + 1

                    indices.extend([a, c, b])
                    indices.extend([b, c, d])

        phis = np.linspace(phimin, phimax, angular_steps + 1)
        if chordOffset is not None:
            # Each convex cap follows the arc and closes along its chord.
            arc = rmax * np.column_stack((np.cos(phis), np.sin(phis)))
            for z, face, normal in ((z1, arc, 1.), (z0, arc[::-1], -1.)):
                start = len(vertices)
                vertices.extend(np.column_stack((face, np.full(len(face), z))))
                normals.extend([(0., 0., normal)] * len(face))
                for i in range(1, len(face) - 1):
                    indices.extend((start, start + i, start + i + 1))
        else:
            # Top and bottom faces
            rs = np.linspace(rmin, rmax, radial_steps + 1)
            rr, pp = np.meshgrid(rs, phis, indexing='ij')

            x = rr * np.cos(pp)
            y = rr * np.sin(pp)

            # Top
            vtop = np.stack([x, y, np.full_like(x, z1)], axis=-1)
            ntop = np.zeros_like(vtop)
            ntop[..., 2] = 1.0
            add_face_grid(vtop, ntop)

            # Bottom
            # Reverse angular direction to keep outward normal
            # consistent with winding
            vbot = np.stack([x[:, ::-1], y[:, ::-1],
                             np.full_like(x[:, ::-1], z0)], axis=-1)
            nbot = np.zeros_like(vbot)
            nbot[..., 2] = -1.0
            add_face_grid(vbot, nbot)

        # Outer cylindrical wall
        zz = np.linspace(z0, z1, 2)
        pp2, zz2 = np.meshgrid(phis, zz, indexing='ij')

        xo = rmax * np.cos(pp2)
        yo = rmax * np.sin(pp2)

        vouter = np.stack([xo, yo, zz2], axis=-1).transpose(1, 0, 2)
        nouter = np.stack([np.cos(pp2), np.sin(pp2), np.zeros_like(pp2)],
                          axis=-1).transpose(1, 0, 2)
        if chordOffset is not None:
            vouter, nouter = vouter[:, ::-1], nouter[:, ::-1]
        add_face_grid(vouter, nouter)

        # Inner cylindrical wall
        if rmin > 0:
            xi = rmin * np.cos(pp2)
            yi = rmin * np.sin(pp2)

            # Reverse angular order so the winding remains outward
            vinner = np.stack([xi[::-1], yi[::-1], zz2[::-1]],
                              axis=-1).transpose(1, 0, 2)
            ninner = np.stack([-np.cos(pp2[::-1]), -np.sin(pp2[::-1]),
                               np.zeros_like(pp2[::-1])],
                              axis=-1).transpose(1, 0, 2)
            add_face_grid(vinner, ninner)

        if chordOffset is not None:
            ends = rmax * np.cos(phis[[0, -1]])
            x, z = np.meshgrid(ends, (z0, z1))
            chord = np.stack((x, np.full_like(x, chordOffset), z), axis=-1)
            chord_normals = np.zeros_like(chord)
            chord_normals[..., 1] = -1.
            add_face_grid(chord, chord_normals)
        elif not full_circle:
            # Radial side walls for an open sector.
            rs_side = np.linspace(rmin, rmax, radial_steps + 1)
            zz = np.linspace(z0, z1, 2)
            rr2, zz2 = np.meshgrid(rs_side, zz, indexing='ij')

            # Side at phi = phimin
            c0 = np.cos(phimin)
            s0 = np.sin(phimin)
            x0 = rr2 * c0
            y0 = rr2 * s0
            vphi0 = np.stack([x0, y0, zz2], axis=-1)

            # outward normal for lower angular boundary
            n0 = np.zeros_like(vphi0)
            n0[..., 0] = s0
            n0[..., 1] = -c0
            add_face_grid(vphi0, n0)

            # Side at phi = phimax
            c1 = np.cos(phimax)
            s1 = np.sin(phimax)
            x1 = rr2 * c1
            y1 = rr2 * s1

            # reverse radial order to keep winding outward
            vphi1 = np.stack([x1[::-1], y1[::-1], zz2[::-1]], axis=-1)

            n1 = np.zeros_like(vphi1)
            n1[..., 0] = -s1
            n1[..., 1] = c1
            add_face_grid(vphi1, n1)

        return (
            np.asarray(vertices, dtype=dtype),
            np.asarray(normals, dtype=dtype),
            np.asarray(indices, dtype=np.uint32),
        )

    def get_grid_intervals(self):
        cells = self.get_grid_cells()
        xIntervals = sorted({(cell[0], cell[1]) for cell in cells})
        zIntervals = sorted({(cell[2], cell[3]) for cell in cells})
        return xIntervals, zIntervals

    def get_grid_cells(self):
        oe = self.oe
        if hasattr(oe, 'get_render_cells'):
            return oe.get_render_cells()
        nx, nz = int(getattr(oe, 'nx', 0)), int(getattr(oe, 'nz', 0))
        dx, dz = getattr(oe, 'dx', 0), getattr(oe, 'dz', 0)
        px, pz = getattr(oe, 'px', 0), getattr(oe, 'pz', 0)
        xCenters = np.linspace(-1, 1, 2*nx+1) * px * nx
        zCenters = np.linspace(-1, 1, 2*nz+1) * pz * nz
        return [(xc - 0.5*dx, xc + 0.5*dx,
                 zc - 0.5*dz, zc + 0.5*dz)
                for xc in xCenters for zc in zCenters]

    def get_grid_limits(self, nsIndex):
        part = str(nsIndex).split(':')
        xIntervals, zIntervals = self.get_grid_intervals()
        xmin, xmax = xIntervals[0][0], xIntervals[-1][1]
        zmin, zmax = zIntervals[0][0], zIntervals[-1][1]
        bt = self.get_aperture_frame_width(self.apertureStyle)

        if part[0] == 'gridFrame' and len(part) == 2:
            if part[1] == 'left':
                return [xmin - bt, xmin], [zmin, zmax]
            if part[1] == 'right':
                return [xmax, xmax + bt], [zmin, zmax]
            if part[1] == 'bottom':
                return [xmin - bt, xmax + bt], [zmin - bt, zmin]
            if part[1] == 'top':
                return [xmin - bt, xmax + bt], [zmax, zmax + bt]
        elif part[0] == 'gridVBar' and len(part) == 2:
            ix = int(part[1])
            xLimits = [xIntervals[ix][1], xIntervals[ix+1][0]]
            return (xLimits, [zmin, zmax]) if xLimits[1] > xLimits[0] else None
        elif part[0] == 'gridHBar' and len(part) == 3:
            ix, iz = int(part[1]), int(part[2])
            yLimits = [zIntervals[iz][1], zIntervals[iz+1][0]]
            return (list(xIntervals[ix]), yLimits) if yLimits[1] >\
                yLimits[0] else None
        elif part[0] == 'gridCell' and len(part) == 2:
            cell = self.get_grid_cells()[int(part[1])]
            return [cell[0], cell[1]], [cell[2], cell[3]]
        elif part[0] == 'gridCell' and len(part) == 3:
            ix, iz = int(part[1]), int(part[2])
            return list(xIntervals[ix]), list(zIntervals[iz])

    def get_limits(self, nsIndex, is2ndXtal=False, autoSize=False):
        yDim = 1
        optX = getattr(self.oe, 'limOptX', None)
        optY = getattr(self.oe, 'limOptY', None)

        isScreen = is_screen(self.oe)
        isAperture = is_aperture(self.oe)
        isFZP = isinstance(self.oe, (roes.NormalFZP,
                                     roes.GeneralFZP))
        if isFZP and abs(np.sin(self.oe.pitch)) > abs(np.cos(self.oe.pitch)):
            yDim = 2

        if isScreen:
            options = getattr(self.oe, 'renderOptions', None) or {}
            width, height = options.get('width'), options.get('height')
            autoSizedX = False
            autoSizedY = False
            if width is not None:
                xLimits = [-0.5 * width, 0.5 * width]
            elif self.oe.limPhysX is not None and np.sum(np.abs(
                    self.oe.limPhysX)) > 0:
                xLimits = self.oe.limPhysX if isinstance(
                    self.oe.limPhysX, list) else self.oe.limPhysX.tolist()
            elif autoSize and hasattr(self.oe, 'footprint') and len(
                    self.oe.footprint) > 0:
                xLimits = self.oe.footprint[nsIndex][:, 0]
                autoSizedX = True
            else:
                xLimits = [-10, 10]

            if height is not None:
                yLimits = [-0.5 * height, 0.5 * height]
            elif self.oe.limPhysY is not None and np.sum(np.abs(
                    self.oe.limPhysY)) > 0:
                yLimits = self.oe.limPhysY if isinstance(
                    self.oe.limPhysY, list) else self.oe.limPhysY.tolist()
            elif autoSize and hasattr(self.oe, 'footprint') and len(
                    self.oe.footprint) > 0:
                yLimits = self.oe.footprint[nsIndex][:, 2]
                autoSizedY = True
            else:
                yLimits = [-10, 10]

            if autoSizedX and autoSizedY:
                xCenter = 0.5 * (min(xLimits) + max(xLimits))
                yCenter = 0.5 * (min(yLimits) + max(yLimits))
                halfSize = 0.5 * max(max(xLimits) - min(xLimits),
                                     max(yLimits) - min(yLimits))
                xLimits = [xCenter - halfSize, xCenter + halfSize]
                yLimits = [yCenter - halfSize, yCenter + halfSize]

            if hasattr(self.oe, 'R'):
                xLimits = [max(-self.oe.R, min(xLimits)),
                           min(self.oe.R, max(xLimits))]
                yLimits = [max(-self.oe.R, min(yLimits)),
                           min(self.oe.R, max(yLimits))]

            yDim = 2
        elif isAperture:
            renderStyle = self.apertureStyle or 'mask'
            blades = getattr(self.oe, 'blades', {})
            defaultSpan = self.apertureDefaultSpan
            defaultHalfSpan = 0.5 * defaultSpan
            if isinstance(self.oe, rapts.GridAperture) and\
                    str(nsIndex).startswith('grid'):
                gridLimits = self.get_grid_limits(nsIndex)
                if gridLimits is None:
                    self.isEnabled = False
                    return
                xLimits, yLimits = gridLimits
                yDim = 2
            elif isinstance(self.oe, rapts.DoubleSlit) and\
                    str(nsIndex) in ('shade', 'bottomSlit', 'topSlit'):
                if len(set(blades) & {'bottom', 'top'}) < 2:
                    self.isEnabled = False
                    return

                bottom, top = blades['bottom'], blades['top']
                shadeMin = 0.5 * (1 - self.oe.shadeFraction)
                shadeMax = shadeMin + self.oe.shadeFraction
                shadeBottom = bottom + (top - bottom) * shadeMin
                shadeTop = bottom + (top - bottom) * shadeMax

                if len(set(blades) & {'left', 'right'}) > 1:
                    left, right = blades['left'], blades['right']
                else:
                    center = 0
                    left, right = (center-defaultHalfSpan,
                                   center+defaultHalfSpan)

                if str(nsIndex) == 'shade':
                    if len(set(blades) & {'left', 'right'}) > 1:
                        width = abs(right - left)
                        bt = self.get_aperture_frame_width(renderStyle)
                        center = 0.5 * (left + right)
                        halfWidth = 0.5*width + bt if renderStyle == 'mask'\
                            else 0.5*max(width, defaultSpan)
                        xLimits = [center - halfWidth, center + halfWidth]
                    else:
                        xLimits = [left, right]
                    yLimits = [shadeBottom, shadeTop]
                elif str(nsIndex) == 'bottomSlit':
                    xLimits = [left, right]
                    yLimits = [bottom, shadeBottom]
                else:
                    xLimits = [left, right]
                    yLimits = [shadeTop, top]
                yDim = 2
            elif isinstance(self.oe, rapts.RectangularBeamStop) and\
                    nsIndex in (0, '0'):
                if len(set(blades) & {'left', 'right'}) > 1:
                    xLimits = [blades['left'], blades['right']]
                elif 'left' in blades:
                    xLimits = [blades['left'] - defaultSpan, blades['left']]
                elif 'right' in blades:
                    xLimits = [blades['right'], blades['right'] + defaultSpan]
                else:
                    xLimits = [-defaultHalfSpan, defaultHalfSpan]

                if len(set(blades) & {'top', 'bottom'}) > 1:
                    yLimits = [blades['bottom'], blades['top']]
                elif 'bottom' in blades:
                    yLimits = [blades['bottom'] - defaultSpan,
                               blades['bottom']]
                elif 'top' in blades:
                    yLimits = [blades['top'], blades['top'] + defaultSpan]
                else:
                    yLimits = [-defaultHalfSpan, defaultHalfSpan]
                yDim = 2
            elif not isinstance(self.oe, rapts.RectangularAperture) and\
                    nsIndex in (0, '0'):
                xLimits = list(self.oe.limOptX)
                yLimits = list(self.oe.limOptY)
                yDim = 2
            elif str(nsIndex) not in blades and nsIndex not in blades:
                self.isEnabled = False
                return
            else:
                btX = self.apertureBladeWidth
                btY = self.apertureBladeWidth

                if len(set(blades) & {'left', 'right'}) > 1:
                    awidth = np.abs(blades['left'] - blades['right'])
                    acenterX = 0.5 * (blades['left'] + blades['right'])
                    btX = self.get_aperture_frame_width(renderStyle) if\
                        renderStyle == 'mask' else self.apertureBladeWidth
                    awidth = 0.5*awidth + btX if renderStyle == 'mask' else\
                        0.5*max(awidth, defaultSpan)
                else:
                    if isinstance(
                            self.oe,
                            rapts.SetOfRectangularAperturesOnZActuator) and\
                            self.oe.dXs:
                        btX = self.get_aperture_frame_width(renderStyle)
                        btY = self.get_aperture_frame_width(renderStyle)
                        awidth = 0.5 * max(
                            abs(dx) for dx in self.oe.dXs) + btX
                    else:
                        awidth = defaultHalfSpan
                    acenterX = 0.

                if len(set(blades) & {'top', 'bottom'}) > 1:
                    aheight = np.abs(blades['top'] - blades['bottom'])
                    acenterY = 0.5 * (blades['top'] + blades['bottom'])
                    btY = self.get_aperture_frame_width(renderStyle) if\
                        renderStyle == 'mask' else self.apertureBladeWidth
                    aheight = 0.5*aheight if renderStyle == 'mask' else\
                        0.5*max(aheight, defaultSpan)
                else:
                    aheight = defaultHalfSpan
                    acenterY = 0.

                # Finite mask edges can be asymmetric. Use the configured
                # blade width for slits and for any unbounded mask edges.
                outer = getattr(self.oe, 'outerLimits', None)
                edges = {}
                if renderStyle == 'mask' and outer:
                    edges = {k: v for k, v in outer.items() if np.isfinite(v)}

                side = str(nsIndex)
                edge = blades[side]
                if side in ('left', 'right'):
                    if side == 'left':
                        xLimits = [edges.get(side, edge - btX), edge]
                    else:
                        xLimits = [edge, edges.get(side, edge + btX)]
                    yLimits = [acenterY - aheight, acenterY + aheight]
                else:
                    xLimits = [edges.get('left', acenterX - awidth),
                               edges.get('right', acenterX + awidth)]
                    if side == 'bottom':
                        yLimits = [edges.get(side, edge - btY), edge]
                    else:
                        yLimits = [edge, edges.get(side, edge + btY)]
                yDim = 2
        elif is2ndXtal:
            xLimits = list(getattr(
                self.oe, 'surfPhysX2', self.oe.limPhysX2))
            yLimits = list(getattr(
                self.oe, 'surfPhysY2', self.oe.limPhysY2))
            optX = getattr(self.oe, 'surfOptX2', self.oe.limOptX2)
            optY = getattr(self.oe, 'surfOptY2', self.oe.limOptY2)
        else:
            xLimits = list(getattr(
                self.oe, 'surfPhysX', self.oe.limPhysX))
            yLimits = list(getattr(
                self.oe, 'surfPhysY', self.oe.limPhysY))
            optX = getattr(self.oe, 'surfOptX', self.oe.limOptX)
            optY = getattr(self.oe, 'surfOptY', self.oe.limOptY)

        if np.all(np.abs(xLimits) == raycing.maxHalfSizeOfOE):
            if autoSize and hasattr(self.oe, 'footprint') and len(
                    self.oe.footprint) > 0:
                xLimits = self.oe.footprint[nsIndex][:, 0]
            elif optX is not None and not np.all(
                    np.abs(optX) == raycing.maxHalfSizeOfOE):
                xLimits = list(optX)
        if np.all(np.abs(yLimits) == raycing.maxHalfSizeOfOE):
            if autoSize and hasattr(self.oe, 'footprint') and len(
                    self.oe.footprint) > 0:
                yLimits = self.oe.footprint[nsIndex][:, yDim]
            elif optY is not None and not np.all(
                    np.abs(optY) == raycing.maxHalfSizeOfOE):
                yLimits = list(optY)

        return xLimits, yLimits

    def generate_surface_local_f(self, nsIndex, is2ndXtal, xLimits, yLimits):

        def get_thickness():
            thsrc = self.parent or self
            forced = getattr(thsrc, 'oeThicknessForce', None)
            if forced is not None:
                return forced
            thickness = thsrc.oeThickness

            if isScreen or isAperture:
                return 0
            options = getattr(self.oe, 'renderOptions', None) or {}
            if options.get('thickness') is not None:
                return options['thickness']
            if isPlate:
                if self.oe.t is not None:
                    thickness = self.oe.t
                    if hasattr(self.oe, 'zmax'):
                        if self.oe.zmax is not None:
                            thickness += self.oe.zmax
                            if isinstance(self.oe,
                                          roes.DoubleParaboloidLens):
                                thickness += self.oe.zmax
                    return thickness
            if hasattr(self.oe, "material"):
                if self.oe.material is not None:
                    material = self.oe.material
                    if raycing.is_sequence(material):
                        material = material[self.oe.curSurface]
                    thickness = self.oeThickness
                    if hasattr(material, "t"):
                        if material.t is not None:
                            thickness = material.t
                        elif getattr(material, 'kind', None) == 'FZP':
                            thickness = 0
                    elif isinstance(material, rmats.Multilayer):
                        if material.substrate is not None:
                            if hasattr(material.substrate, 't'):
                                if material.substrate.t is not None:
                                    thickness = material.substrate.t

            return thickness

        def screen_z(x, y):
            R = getattr(self.oe, 'R', None)
            z = np.zeros_like(x) if R is None else np.sqrt(R**2 - x**2 - y**2)
            return z

        def screen_n(x, y):
            R = getattr(self.oe, 'R', None)
            if R is None or R == 0:
                return [0, 0, 1]
            else:
                z = np.sqrt(R**2 - x**2 - y**2)
                return x/R, y/R, z/R

        def triangulate_grid(ns, nphi, isClosed=False):
            if ns < 2 or nphi < 2:
                return np.empty(0, dtype=np.uint32)

            idx = np.arange(nphi * ns, dtype=np.uint32).reshape(nphi, ns)

            if isClosed:
                row0 = idx
                row1 = np.roll(idx, -1, axis=0)
            else:
                row0 = idx[:-1]
                row1 = idx[1:]

            tra = row0[:, :-1]
            trb = row0[:, 1:]
            trc = row1[:, :-1]
            trd = row1[:, 1:]

            triangles = np.empty(
                (len(row0), ns - 1, 2, 3), dtype=np.uint32)
            triangles[:, :, 0, :] = np.stack((tra, trc, trb), axis=-1)
            triangles[:, :, 1, :] = np.stack((trb, trc, trd), axis=-1)

            return triangles.ravel()

        def triangulate_polar_grid(ns, nphi):
            if ns < 2 or nphi < 2:
                return np.empty(0, dtype=np.uint32)

            idx = np.arange(nphi * ns, dtype=np.uint32).reshape(nphi, ns)

            # All vertices in the first column coincide at the disk center.
            # Use one triangle per center cell to avoid degenerate facets.
            center = np.full(nphi - 1, idx[0, 0], dtype=np.uint32)
            centerTriangles = np.stack(
                (idx[:-1, 1], center, idx[1:, 1]), axis=-1)

            if ns == 2:
                return centerTriangles.ravel()

            row0 = idx[:-1, 1:]
            row1 = idx[1:, 1:]
            tra = row0[:, :-1]
            trb = row0[:, 1:]
            trc = row1[:, :-1]
            trd = row1[:, 1:]

            triangles = np.empty(
                (nphi - 1, ns - 2, 2, 3), dtype=np.uint32)
            triangles[:, :, 0, :] = np.stack((tra, trc, trb), axis=-1)
            triangles[:, :, 1, :] = np.stack((trb, trc, trd), axis=-1)

            return np.hstack((centerTriangles.ravel(), triangles.ravel()))

        def triangulate_strip(npoints):
            if npoints < 2:
                return np.empty(0, dtype=np.uint32)

            top0 = np.arange(npoints - 1, dtype=np.uint32)
            top1 = top0 + 1
            bottom0 = 2 * npoints - 1 - top0
            bottom1 = bottom0 - 1

            triangles = np.empty((npoints - 1, 2, 3), dtype=np.uint32)
            triangles[:, 0, :] = np.stack(
                (top0, bottom0, top1), axis=-1)
            triangles[:, 1, :] = np.stack(
                (top1, bottom0, bottom1), axis=-1)

            return triangles.ravel()

        def get_surface_edges(surface):
            surfaceGrid = surface.reshape(
                localTiles[1], localTiles[0], 3)
            if oeShape == 'round':
                return [surfaceGrid[:, -1].copy()]
            return [surfaceGrid[:, 0].copy(),
                    surfaceGrid[:, -1].copy(),
                    surfaceGrid[0, :].copy(),
                    surfaceGrid[-1, :].copy()]

        def transform_points(surface, matrix):
            transformed = []
            for point in surface:
                qpoint = matrix * qt.QVector3D(
                    float(point[0]), float(point[1]), float(point[2]))
                transformed.append((qpoint.x(), qpoint.y(), qpoint.z()))
            return np.asarray(transformed)

        def align_open_edge(firstEdge, secondEdge):
            if len(firstEdge) != len(secondEdge):
                return None, np.inf
            errorForward = np.mean(np.sum(
                (firstEdge[:, :2] - secondEdge[:, :2])**2, axis=1))
            errorReverse = np.mean(np.sum(
                (firstEdge[::-1, :2] - secondEdge[:, :2])**2, axis=1))
            if errorReverse < errorForward:
                return firstEdge[::-1].copy(), errorReverse
            return firstEdge, errorForward

        def align_closed_edge(firstEdge, secondEdge):
            firstClosed = np.allclose(firstEdge[0, :2], firstEdge[-1, :2])
            secondClosed = np.allclose(
                secondEdge[0, :2], secondEdge[-1, :2])
            firstCore = firstEdge[:-1] if firstClosed else firstEdge
            secondCore = secondEdge[:-1] if secondClosed else secondEdge
            if len(firstCore) != len(secondCore):
                return None

            bestEdge = None
            bestError = np.inf
            for candidate in (firstCore, firstCore[::-1]):
                for shift in range(len(candidate)):
                    shifted = np.roll(candidate, shift, axis=0)
                    error = np.mean(np.sum(
                        (shifted[:, :2] - secondCore[:, :2])**2,
                        axis=1))
                    if error < bestError:
                        bestEdge = shifted
                        bestError = error
            if secondClosed:
                bestEdge = np.vstack((bestEdge, bestEdge[0]))
            return bestEdge

        def align_rect_edges(firstEdges, secondEdges):
            remaining = list(firstEdges)
            aligned = []
            for secondEdge in secondEdges:
                candidates = []
                for edgeIndex, firstEdge in enumerate(remaining):
                    candidate, error = align_open_edge(
                        firstEdge, secondEdge)
                    candidates.append((error, edgeIndex, candidate))
                error, edgeIndex, candidate = min(
                    candidates, key=lambda item: item[0])
                if not np.isfinite(error):
                    return None
                aligned.append(candidate)
                del remaining[edgeIndex]
            return aligned

        def make_side_strip(firstEdge, secondEdge, outward=None):
            middle = 0.5 * (firstEdge + secondEdge)
            tangent = np.empty_like(middle)
            tangent[0] = middle[1] - middle[0]
            tangent[-1] = middle[-1] - middle[-2]
            tangent[1:-1] = middle[2:] - middle[:-2]
            span = secondEdge - firstEdge
            normals = np.cross(tangent, span)

            if outward is None:
                centerPoints = middle[:-1] if np.allclose(
                    middle[0], middle[-1]) else middle
                center = np.mean(centerPoints, axis=0)
                outward = middle - center
                outward[:, 2] = 0
            else:
                outward = np.tile(np.asarray(outward), (len(middle), 1))

            flip = np.einsum('ij,ij->i', normals, outward) < 0
            normals[flip] *= -1
            normalLength = np.linalg.norm(normals, axis=1)
            invalid = normalLength <= np.finfo(float).eps
            if np.any(invalid):
                normals[invalid] = outward[invalid]
                normalLength = np.linalg.norm(normals, axis=1)
            valid = normalLength > np.finfo(float).eps
            normals[valid] /= normalLength[valid, np.newaxis]

            stripPoints = np.vstack((firstEdge, secondEdge[::-1]))
            stripNormals = np.vstack((normals, normals[::-1]))
            return stripPoints, stripNormals, triangulate_strip(len(firstEdge))

        isPlate = is_plate(self.oe)
        isScreen = is_screen(self.oe)
        isAperture = is_aperture(self.oe)
        oeMaterial = getattr(self.oe, 'material', None)
        isCrystalPlate = not isPlate and not isinstance(
            oeMaterial, rmats.Multilayer) and\
            getattr(oeMaterial, 'kind', None) == 'crystal'
        useShapedBack = isPlate or isCrystalPlate
        oeShape = getattr(self.oe, 'shape', 'rect')
        isOeParametric = getattr(self.oe, 'isParametric', False)
        isCRLStack = isinstance(self.oe, roes.ParaboloidFlatLens) and \
            self.oe.nCRL > 1
        renderPlateSides = getattr(self.parent, 'renderPlateSides', True)
        useTruePlateSides = renderPlateSides and isPlate and \
            oeShape in ('rect', 'round')

        tiles = self.parent.tiles if self.parent is not None else self.tiles
        localTiles = np.array(tiles)

        isClosedSurface = isinstance(self.oe, roes.SurfaceOfRevolution) or\
            getattr(self.oe, 'isClosed', False)

        thickness = get_thickness()
        try:
            if not np.isfinite(thickness):
                thickness = self.oeThickness
        except TypeError:
            thickness = self.oeThickness

        if oeShape == 'round':
            rX = np.abs((xLimits[1] - xLimits[0]))*0.5
            rY = np.abs((yLimits[1] - yLimits[0]))*0.5
            cX = (xLimits[1] + xLimits[0])*0.5
            cY = (yLimits[1] + yLimits[0])*0.5
            xLimits = [0, 1.]
            yLimits = [0, 2*np.pi]
            localTiles[1] *= 3

        if isClosedSurface:
            # Physical y limits must be mapped to the axial parameter s.
            # For example, EllipticalMirrorParam offsets and tilts its axis.
            xLimits = yLimits
            if isOeParametric:
                axisY0 = self.oe.param_to_xyz(0., 0., 0.)[1]
                axisY1 = self.oe.param_to_xyz(1., 0., 0.)[1]
                axisYStep = axisY1 - axisY0
                if np.isfinite(axisYStep) and\
                        abs(axisYStep) > np.finfo(float).eps:
                    xLimits = (np.asarray(yLimits) - axisY0) / axisYStep
            yLimits = [0, 2*np.pi]  # phi
            localTiles[1] *= 3

        xGridOe = np.linspace(xLimits[0], xLimits[1], localTiles[0])
        yGridOe = np.linspace(yLimits[0], yLimits[1], localTiles[1],
                              endpoint=not isClosedSurface)

        xv, yv = np.meshgrid(xGridOe, yGridOe)

        sideL = np.vstack((xv[:, 0], yv[:, 0])).T
        sideR = np.vstack((xv[:, -1], yv[:, -1])).T
        sideF = np.vstack((xv[0, :], yv[0, :])).T
        sideB = np.vstack((xv[-1, :], yv[-1, :])).T

        if oeShape == 'round':
            xv, yv = rX*xv*np.cos(yv)+cX, rY*xv*np.sin(yv)+cY

        xv = xv.ravel()
        yv = yv.ravel()

        if is2ndXtal:
            zExt = '2'
        else:
            zExt = '1' if hasattr(self.oe, 'local_z1') else ''

        if isScreen:
            local_n = screen_n
            local_z = screen_z
        elif isAperture:
            apThick = self.apertureThickness
            local_n = lambda x, y: [0, 0, 1]
            renderStyle = self.apertureStyle or 'mask'
            if str(nsIndex) in ['left', 'right'] and renderStyle != 'mask':
                local_z = lambda x, y: 0 * np.ones_like(x)  # actual thickness
                thickness = -apThick  # Inverted position of the back side
            else:
                zsurf = apThick*0.5 if renderStyle == 'mask' else 0
                local_z = lambda x, y: zsurf * np.ones_like(x)
                thickness = apThick*0.5 if renderStyle == 'mask' else apThick
        else:
            local_z = getattr(self.oe, 'local_r{}'.format(zExt)) if\
                self.oe.isParametric else getattr(self.oe,
                                                  'local_z{}'.format(zExt))
            local_n = getattr(self.oe, 'local_n{}'.format(zExt))

        xv = np.copy(xv)
        yv = np.copy(yv)
        zv = np.zeros_like(xv)
        if isinstance(self.oe, roes.SurfaceOfRevolution):
            # at z=0 (axis of rotation) phi is undefined, therefore:
            zv -= 100.

        if isOeParametric and not isClosedSurface:
            xv, yv, zv = self.oe.xyz_to_param(xv, yv, zv)

        zv = np.array(local_z(xv, yv))
        nv = np.array(local_n(xv, yv)[-3:]).T

        if len(nv) == 3:  # flat
            nv = np.ones_like(zv)[:, np.newaxis] * np.array(nv)

        if isOeParametric:
            if isClosedSurface:
                outerXYZ = self.oe.param_to_xyz(xv, yv, 1.1 * zv)
                closedOuterPoints = np.column_stack(outerXYZ)
            xv, yv, zv = self.oe.param_to_xyz(xv, yv, zv)

#        zmax = np.max(zv)
#        zmin =
#        self.bBox[:, 1] = yLimit

        points = np.vstack((xv, yv, zv)).T
        flatBackZ = min(0., np.nanmin(points[:, 2])) - thickness
        if isCRLStack and is2ndXtal:
            # The regular Plate transform positions the second surface of the
            # first lenslet. Move it by the remaining lenslet pitches.
            points[:, 2] += (self.oe.nCRL - 1) * thickness

        plateEdges = get_surface_edges(points) if useTruePlateSides else None
        if isPlate and not is2ndXtal:
            self._firstPlateEdges = None
            if useTruePlateSides:
                self._firstPlateEdges = {
                    'shape': oeShape,
                    'edges': plateEdges}

        def surface_contour(surface):
            grid = surface.reshape(localTiles[1], localTiles[0], 3)
            if isClosedSurface:
                return contour_segments([grid[:, 0], grid[:, -1]], closed=True)
            return contour_segments(get_surface_edges(surface),
                                    closed=oeShape == 'round')

        contours = [surface_contour(points)]

        if oeShape == 'round':
            # Reuse the evaluated outer ring. Re-evaluating it here would
            # pass Cartesian x and y to local_r() as parametric s and phi.
            contour = points.reshape(localTiles[1], localTiles[0], 3)[:, -1]
            xC, yC, zC = contour.T

        if isClosedSurface:
            allIndices = triangulate_grid(*localTiles, isClosed=True)
        elif oeShape == 'round':
            allIndices = triangulate_polar_grid(*localTiles)
        else:
            allIndices = triangulate_grid(*localTiles)
        faceIndexCount = allIndices.size

        if not isPlate:
            bottomPoints = points.copy()
            if isScreen:
                bottomNormals = -1 * nv.copy()

            if isClosedSurface:
                if isOeParametric:
                    bottomPoints = closedOuterPoints
                else:
                    bottomPoints[:, [0, 2]] *= 1.1

            if isScreen or isClosedSurface:
                bottomNormals = -1 * nv.copy()
            elif isCrystalPlate:
                bottomPoints[:, 2] -= thickness
                bottomNormals = -1 * nv.copy()
            else:
                bottomNormals = np.zeros((len(points), 3))
                bottomPoints[:, 2] = flatBackZ
                bottomNormals[:, 2] = -1

        # side: x, y
        zs = []
        xs = []
        ys = []

        for elSide in (sideL, sideR, sideF, sideB):
            tmpx, tmpy, tmpz =\
                elSide[:, 0], elSide[:, -1], np.zeros_like(elSide[:, 0])
            if isOeParametric and not isClosedSurface:
                tmpx, tmpy, tmpz = self.oe.xyz_to_param(tmpx, tmpy, tmpz)
            tmpz = np.array(local_z(tmpx, tmpy))
            if isOeParametric and not isClosedSurface:
                tmpx, tmpy, tmpz = self.oe.param_to_xyz(tmpx, tmpy, tmpz)
            xs.append(tmpx)
            ys.append(tmpy)
            zs.append(tmpz)

        zL = zs[0]
        zR = zs[1]
        zF = zs[2]
        zB = zs[3]

        tL = np.vstack((xs[0], ys[0], np.ones_like(zL)*thickness))
        bottomLine = zL - thickness if useShapedBack else\
            np.ones_like(zL)*flatBackZ
        tL = np.hstack((tL, np.vstack((np.flip(xs[0]), np.flip(ys[0]),
                                       bottomLine)))).T
        normsL = np.zeros((len(zL)*2, 3))
        normsL[:, 0] = -1
        triLR = triangulate_strip(len(zL))
        useLR = len(triLR) > 0
        tL[:len(zL), 2] = zL
        tL[len(zL):, 2] = bottomLine

        tR = np.vstack((xs[1], ys[1], zR))
        bottomLine = zR - thickness if useShapedBack else\
            np.ones_like(zR)*flatBackZ
        tR = np.hstack((tR, np.vstack((np.flip(xs[1]), np.flip(ys[1]),
                                       bottomLine)))).T
        normsR = np.zeros((len(zR)*2, 3))
        normsR[:, 0] = 1

        tF = np.vstack((xs[2], ys[2], np.ones_like(zF)*thickness))
        bottomLine = zF - thickness if useShapedBack else\
            np.ones_like(zF)*flatBackZ
        tF = np.hstack((tF, np.vstack((np.flip(xs[2]), np.flip(ys[2]),
                                       bottomLine)))).T
        normsF = np.zeros((len(zF)*2, 3))
        normsF[:, 1] = -1
        triFB = triangulate_strip(len(zF))
        useFB = len(triFB) > 0
        tF[:len(zF), 2] = zF

        if oeShape == 'round':
            tB = np.vstack((xC, yC, zC))
            bottomLine = zC - thickness if useShapedBack else\
                np.ones_like(zC)*flatBackZ
            tB = np.hstack((tB, np.vstack((np.flip(xC), np.flip(yC),
                                           np.flip(bottomLine))))).T
            normsB = np.vstack((tB[:, 0], tB[:, 1], np.zeros_like(tB[:, 0]))).T
            norms = np.linalg.norm(normsB, axis=1, keepdims=True)
            normsB /= norms
        else:
            tB = np.vstack((xs[3], ys[3], zB))
            bottomLine = zB - thickness if useShapedBack else\
                np.ones_like(zB)*flatBackZ
            tB = np.hstack((tB, np.vstack((np.flip(xs[3]), np.flip(ys[3]),
                                           bottomLine)))).T
            normsB = np.zeros((len(zB)*2, 3))
            normsB[:, 1] = 1

        allSurfaces = points
        allNormals = nv
#        allIndices = triS.simplices.flatten()
        indArrOffset = len(points)

        # Bottom Surface, use is2ndXtal for plates
        if not (isPlate):  # or isScreen or isAperture):
            if not isScreen:
                contours.append(surface_contour(bottomPoints))
                if oeShape != 'round' and not isClosedSurface:
                    cornerIndices = [0, localTiles[0]-1,
                                     len(points)-localTiles[0], len(points)-1]
                    contours.append(contour_segments([
                        [points[i], bottomPoints[i]] for i in cornerIndices]))
            allSurfaces = np.vstack((allSurfaces, bottomPoints))
            allNormals = np.vstack((nv, bottomNormals))
            allIndices = np.hstack((allIndices, allIndices + indArrOffset))
            indArrOffset += len(points)

        # Join the inner and outer surfaces at both ends of a closed tube.
        if isClosedSurface and not isPlate:
            inner = points.reshape(localTiles[1], localTiles[0], 3)
            outer = bottomPoints.reshape(localTiles[1], localTiles[0], 3)
            axis = np.mean(inner[:, -1] - inner[:, 0], axis=0)
            axis /= np.linalg.norm(axis)
            nphi = localTiles[1]
            ring = np.arange(nphi, dtype=np.uint32)
            nextRing = (ring + 1) % nphi

            for column, direction in ((0, -1), (-1, 1)):
                capPoints = np.vstack((inner[:, column],
                                       outer[:, column]))
                capNormals = np.tile(direction * axis, (2 * nphi, 1))
                capTriangles = np.stack((
                    np.stack((ring, ring + nphi, nextRing), axis=-1),
                    np.stack((nextRing, ring + nphi,
                              nextRing + nphi), axis=-1)), axis=1)
                if direction < 0:
                    capTriangles = capTriangles[..., ::-1]

                allSurfaces = np.vstack((allSurfaces, capPoints))
                allNormals = np.vstack((allNormals, capNormals))
                allIndices = np.hstack((
                    allIndices, capTriangles.ravel() + indArrOffset))
                indArrOffset += len(capPoints)

        if useTruePlateSides and is2ndXtal:
            firstPlateEdges = self._firstPlateEdges
            if firstPlateEdges is not None and \
                    firstPlateEdges['shape'] == oeShape and \
                    len(firstPlateEdges['edges']) == len(plateEdges):
                toSecond, invertible = self.transMatrix[1].inverted()
                if invertible and 0 in self.transMatrix:
                    firstToSecond = toSecond * self.transMatrix[0]
                    firstEdges = [transform_points(edge, firstToSecond)
                                  for edge in firstPlateEdges['edges']]
                    if oeShape == 'round':
                        firstEdges = [align_closed_edge(
                            firstEdges[0], plateEdges[0])]
                    else:
                        firstEdges = align_rect_edges(firstEdges, plateEdges)
                    if firstEdges is None or any(
                            edge is None for edge in firstEdges):
                        firstEdges = []
                    outwardDirections = [None] if oeShape == 'round' else [
                        (-1, 0, 0), (1, 0, 0),
                        (0, -1, 0), (0, 1, 0)]
                    for edgeIndex, (firstEdge, secondEdge, outward) in enumerate(
                            zip(firstEdges, plateEdges, outwardDirections)):
                        if len(firstEdge) != len(secondEdge):
                            continue
                        sidePoints, sideNormals, sideIndices = \
                            make_side_strip(firstEdge, secondEdge, outward)
                        if oeShape != 'round' and edgeIndex < 2:
                            contours.append(contour_segments([
                                [firstEdge[i], secondEdge[i]] for i in (0, -1)]))
                        allSurfaces = np.vstack((allSurfaces, sidePoints))
                        allNormals = np.vstack((allNormals, sideNormals))
                        allIndices = np.hstack((
                            allIndices, sideIndices + indArrOffset))
                        indArrOffset += len(sidePoints)

        # Synthetic sides for meshes without paired Plate surfaces.
        if not (isPlate or isScreen or isClosedSurface):
            if oeShape == 'round':  # Side surface
                if useLR:
                    allSurfaces = np.vstack((allSurfaces, tB))
                    allNormals = np.vstack((allNormals, normsB))
                    allIndices = np.hstack((allIndices,
                                            triLR + indArrOffset))
            else:
                if useLR:
                    allSurfaces = np.vstack((allSurfaces, tL, tR))
                    allNormals = np.vstack((allNormals, normsL, normsR))
                    allIndices = np.hstack((allIndices,
                                            triLR + indArrOffset,
                                            triLR + indArrOffset+len(tL)))
                    indArrOffset += len(tL)*2
                if useFB:
                    allSurfaces = np.vstack((allSurfaces, tF, tB))
                    allNormals = np.vstack((allNormals, normsF, normsB))
                    allIndices = np.hstack((allIndices,
                                            triFB + indArrOffset,
                                            triFB + indArrOffset+len(tF)))

        contourPoints = np.concatenate(contours)
        if isScreen or isAperture:
            if hasattr(self.oe, 'R'):
                allSurfaces[:, [0, 1, 2]] = allSurfaces[:, [2, 1, 0]]
                contourPoints = contourPoints[:, [2, 1, 0]]
                allNormals[:, [0, 1, 2]] = allNormals[:, [2, 1, 0]]
            else:
                allSurfaces[:, [1, 2]] = allSurfaces[:, [2, 1]]
                contourPoints = contourPoints[:, [0, 2, 1]]
                allNormals[:, [1, 2]] = allNormals[:, [2, 1]]
        self.contourVertices[nsIndex] = contourPoints
        return allSurfaces, allNormals, allIndices, faceIndexCount

    def prepare_surface_mesh(self, nsIndex=0, updateMesh=False,
                             autoSize=False):

        self.sync_rendering_settings()
        gl.glGetError()
        self.opticalFaces.pop(nsIndex, None)

        is2ndXtal = False

        if is_oe(self.oe):
            is2ndXtal = bool(nsIndex)

        self.transMatrix[int(is2ndXtal)] =\
            self.get_loc2glo_transformation_matrix(
                self.oe, is2ndXtal=is2ndXtal)

        self.isStl = (
            getattr(self.oe, 'stl_mesh', None) is not None and
            getattr(self.oe, 'points', None) is not None and
            getattr(self.oe, 'normals', None) is not None)
        if self.isStl:
            self._upload_surface(nsIndex, self.oe.points, self.oe.normals,
                                 updateMesh=updateMesh)
            self.prepare_contour(nsIndex, mesh_contour_segments(self.oe.points))
            return

        if isinstance(self.oe, rapts.RoundAperture):
            if self.oe.isBeamStop:
                rmin = 0
                rmax = self.oe.r
            else:
                rmin = self.oe.r
                rmax = self.oe.r+self.get_aperture_frame_width(
                    self.apertureStyle)
            allSurfaces, allNormals, allIndices =\
                self.generate_disk_ring_segment(
                    rmin=rmin, rmax=rmax, thickness=self.apertureThickness)
            faces = allIndices.reshape(-1, 3)
            capFaces = faces[np.all(np.abs(allNormals[faces, 2]) > 0.5,
                                    axis=1)]
            self.contourVertices[nsIndex] = mesh_contour_segments(
                allSurfaces, capFaces.ravel())[:, [0, 2, 1]]
            allSurfaces[:, [1, 2]] = allSurfaces[:, [2, 1]]
        elif isinstance(self.oe, rapts.SiemensStar):
            radius = self.oe.rx
            nSpokes = self.oe.nSpokes
            phi0 = self.oe.phi0 + 0.5*np.pi
            allSurfaces, allNormals, allIndices =\
                self.siemens_star(radius, nSpokes, phi0,
                                  thickness=self.apertureThickness)
            allSurfaces[:, [1, 2]] = allSurfaces[:, [2, 1]]
            self.contourVertices[nsIndex] = mesh_contour_segments(
                allSurfaces, allIndices)
        else:
            xLimits, yLimits = self.get_limits(nsIndex, is2ndXtal, autoSize)
            self.xLimits = copy.deepcopy(xLimits)
            self.yLimits = copy.deepcopy(yLimits)
            allSurfaces, allNormals, allIndices, faceCount = \
                self.generate_surface_local_f(nsIndex, is2ndXtal,
                                              xLimits, yLimits)
            if is_oe(self.oe):
                self.opticalFaces[nsIndex] = (
                    faceCount, tuple(xLimits), tuple(yLimits))

        self.allSurfaces = allSurfaces
        self.allNormals = allNormals
        self.allIndices = allIndices

        # Qt needs contiguous vertex data, including for transposed face arrays.
        self._upload_surface(nsIndex, allSurfaces.copy(), allNormals.copy(),
                             allIndices, updateMesh=updateMesh)
        self.prepare_contour(nsIndex, self.contourVertices.pop(nsIndex))

    def _upload_surface(self, nsIndex, points, normals, indices=None,
                        updateMesh=False):
        if updateMesh:
            # Glow iterates the VAO keys while refreshing surfaces.
            for buffers in (self.vao, self.vbo_vertices, self.vbo_normals,
                            self.ibo):
                old = buffers.get(nsIndex)
                if old is not None:
                    old.destroy()
                    buffers[nsIndex] = None

        vao = self.vao.get(nsIndex)
        if vao is None:
            vao = qt.QOpenGLVertexArrayObject()
            vao.create()

        self.vbo_vertices[nsIndex] = create_qt_buffer(points)
        self.vbo_normals[nsIndex] = create_qt_buffer(normals)
        self.arrLengths[nsIndex] = len(points if indices is None else indices)
        self.ibo[nsIndex] = (None if indices is None else
                             create_qt_buffer(indices, isIndex=True))

        vao.bind()
        for field, buffer in enumerate((self.vbo_vertices[nsIndex],
                                        self.vbo_normals[nsIndex])):
            buffer.bind()
            gl.glVertexAttribPointer(field, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
            gl.glEnableVertexAttribArray(field)
            buffer.release()
        if self.ibo[nsIndex] is not None:
            self.ibo[nsIndex].bind()
        vao.release()
        self.vao[nsIndex] = vao

        self.surfaceBounds.pop(nsIndex, None)
        if self.oe is None or getattr(self.oe, 'mount', None) is not None:
            finite = points[np.isfinite(points).all(axis=1)]
            if len(finite):
                self.surfaceBounds[nsIndex] = np.array((
                    finite.min(axis=0), finite.max(axis=0)))

    def prepare_stage_plate(self, index):
        """Upload a unit box, disk or chord-cut cylinder for stage rendering."""
        if isinstance(index, tuple):
            points, normals, indices = self.generate_disk_ring_segment(
                rmax=0.5, thickness=1., chordOffset=index[1])
        elif index == 1:
            points, normals, indices = self.generate_disk_ring_segment(
                rmax=0.5, thickness=1., radial_steps=1)
        else:
            cube = self.cube_vertices.reshape(-1, 6)
            points = np.ascontiguousarray(cube[:, :3])
            normals = np.ascontiguousarray(cube[:, 3:])
            indices = np.arange(len(points), dtype=np.uint32)
        self._upload_surface(index, points, normals, indices)
        self.prepare_contour(index, mesh_contour_segments(points, indices))
        self.transMatrix[index] = qt.QMatrix4x4()

    def discard_unused_cradles(self, active):
        for index in tuple(self.vao):
            if isinstance(index, tuple) and index not in active:
                self.delete_contour(index)
                for store in (self.vao, self.vbo_vertices, self.vbo_normals,
                              self.ibo):
                    store.pop(index).destroy()
                self.arrLengths.pop(index)
                self.transMatrix.pop(index)
                self.surfaceBounds.pop(index, None)

    def delete_contour(self, nsIndex):
        for store in (self.vao_c, self.vbo_contour):
            resource = store.pop(nsIndex, None)
            if resource is not None:
                resource.destroy()
        self.contourLengths.pop(nsIndex, None)

    def prepare_contour(self, nsIndex, vertices):
        self.delete_contour(nsIndex)
        vertices = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 3)
        self.contourLengths[nsIndex] = len(vertices)
        if not len(vertices):
            return
        vao = qt.QOpenGLVertexArrayObject()
        vao.create()
        buffer = create_qt_buffer(vertices)
        vao.bind()
        buffer.bind()
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
        gl.glEnableVertexAttribArray(0)
        buffer.release()
        vao.release()
        self.vao_c[nsIndex] = vao
        self.vbo_contour[nsIndex] = buffer

    def render_contour(self, model, view, projection, shader, oeIndex=0,
                       scale=None, isSelected=False):
        vao = self.vao_c.get(oeIndex)
        if vao is None:
            return
        shader.bind()
        vao.bind()
        try:
            shader.setUniformValue("model", model)
            shader.setUniformValue("view", view)
            shader.setUniformValue("projection", projection)
            shader.setUniformValue("cScale", scale or qt.QVector3D(1, 1, 1))
            if isSelected:
                color = qt.QVector4D(*self.parent.textColor, 1.)
            elif is_aperture(self.oe):
                brightness = 0.5 if self.parent.invertColors else 2.
                copper = qt.QVector3D(*AUTO_MATERIALS['Cu'].ambient)
                color = qt.QVector4D(copper * brightness, 1.)
            else:
                color = qt.QVector4D(*self.parent.lineColor, 1.)
            shader.setUniformValue("cColor", color)
            shader.setUniformValue("depthBias", 1e-5)
            gl.glDrawArrays(gl.GL_LINES, 0, self.contourLengths[oeIndex])
        finally:
            vao.release()
            shader.release()

    def delete_mesh(self):
        for nsIndex in list(self.vao_c):
            self.delete_contour(nsIndex)
        self.contourLengths.clear()
        self.contourVertices.clear()
        self.surfaceBounds.clear()
        for nsIndex in self.vao.keys():
            vao = self.vao[nsIndex]

            oldVBOpoints = self.vbo_vertices[nsIndex] if\
                nsIndex in self.vbo_vertices.keys() else None
            oldVBOnorms = self.vbo_normals[nsIndex] if\
                nsIndex in self.vbo_normals.keys() else None
            oldIBO = self.ibo[nsIndex] if nsIndex in self.ibo.keys() else None
            oldVBOcolors = self.vbo_colors[nsIndex] if\
                nsIndex in self.vbo_colors.keys() else None
            oldVBOpositions = self.vbo_positions[nsIndex] if\
                nsIndex in self.vbo_positions.keys() else None

            if oldVBOpoints is not None:
                oldVBOpoints.destroy()
                gl.glGetError()
            if oldVBOnorms is not None:
                oldVBOnorms.destroy()
                gl.glGetError()
            if oldIBO is not None:
                oldIBO.destroy()
                gl.glGetError()
            if oldVBOcolors is not None:
                oldVBOcolors.destroy()
                gl.glGetError()
            if oldVBOpositions is not None:
                oldVBOpositions.destroy()
                gl.glGetError()
            oldVBOpoints, oldVBOnorms, oldIBO = None, None, None
            oldVBOcolors, oldVBOpositions = None, None

            self.vbo_vertices[nsIndex] = None
            self.vbo_normals[nsIndex] = None
            self.ibo[nsIndex] = None
            self.vbo_colors[nsIndex] = None
            self.vbo_positions[nsIndex] = None
            if vao is not None:
                vao.destroy()
            gl.glGetError()
            self.vao[nsIndex] = None

        for _, texture in self.coatingTextures.values():
            texture.destroy()
        self.coatingTextures.clear()
        self.opticalFaces.clear()
        for texture in self.beamTexture.values():
            if texture is not None:
                texture.destroy()
        self.beamTexture.clear()
        self.beamLimits.clear()
        self.transMatrix.clear()
        self._firstPlateEdges = None
        self.arrLengths.clear()

        grid_vbo = getattr(self, 'grid_vbo', None)
        if grid_vbo is not None:
            grid_vertices = grid_vbo.get('vertices')
            if grid_vertices is not None:
                grid_vertices.destroy()
            self.grid_vbo = None

        self._destroy_trajectory_buffers()

    def _destroy_trajectory_buffers(self):
        for bufferName in ('trajectory_vbo_vertices',
                           'trajectory_vbo_shifts',
                           'envelope_vbo_vertices',
                           'envelope_vbo_centers',
                           'envelope_vbo_axes_x',
                           'envelope_vbo_axes_z'):
            buffer = getattr(self, bufferName, None)
            if buffer is not None:
                buffer.destroy()
                gl.glGetError()
            setattr(self, bufferName, None)

        if self.trajectory_vao is not None:
            self.trajectory_vao.destroy()
            gl.glGetError()
            self.trajectory_vao = None

        if self.envelope_vao is not None:
            self.envelope_vao.destroy()
            gl.glGetError()
            self.envelope_vao = None

        self.trajectory = None
        self.trajectory_vertex_count = 0
        self.trajectory_instance_count = 0
        self.envelope_vertex_count = 0
        self.envelope_instance_count = 0
        self.envelope_step = None

    def _call_zero_arg_trajectory_builder(self):
        builder = getattr(self.oe, 'build_trajectory', None)
        if not callable(builder):
            return None

        try:
            signature = inspect.signature(builder)
        except (TypeError, ValueError):
            return None

        requiredArgs = [
            param for param in signature.parameters.values()
            if param.default is inspect.Parameter.empty and
            param.kind in (inspect.Parameter.POSITIONAL_ONLY,
                           inspect.Parameter.POSITIONAL_OR_KEYWORD,
                           inspect.Parameter.KEYWORD_ONLY)]
        if requiredArgs:
            return None

        return builder()

    def _trajectory_points_from_source(self):
        trajectory = self._call_zero_arg_trajectory_builder()
        if trajectory is None:
            trajectory = getattr(self.oe, 'trajectory', None)
        if trajectory is None or len(trajectory) != 3:
            return None

        try:
            trajx, trajy, trajz = [
                np.asarray(axis, dtype=np.float32).ravel()
                for axis in trajectory]
        except (TypeError, ValueError):
            return None

        nPoints = min(len(trajx), len(trajy), len(trajz))
        if nPoints < 2:
            return None

        points = np.column_stack(
            (trajx[:nPoints], trajz[:nPoints], trajy[:nPoints])).astype(
                np.float32)
        points = points[np.all(np.isfinite(points), axis=1)]
        if len(points) < 2:
            return None
        return points

    def prepare_trajectory(self, updateMesh=False):
        points = self._trajectory_points_from_source()
        if points is None:
            self._destroy_trajectory_buffers()
            return

        if updateMesh or self.trajectory_vao is not None:
            self._destroy_trajectory_buffers()

        self.trajectory = points
        self.trajectory_vertex_count = len(points)
        self.trajectory_instance_count = 1

        self.trajectory_vbo_vertices = create_qt_buffer(points.copy())
        self.trajectory_vbo_shifts = create_qt_buffer(
            np.zeros((1, 3), dtype=np.float32))

        self.trajectory_vao = qt.QOpenGLVertexArrayObject()
        self.trajectory_vao.create()
        self.trajectory_vao.bind()

        self.trajectory_vbo_vertices.bind()
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
        self.trajectory_vbo_vertices.release()

        self.trajectory_vbo_shifts.bind()
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(1, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
        gl.glVertexAttribDivisor(1, 1)
        self.trajectory_vbo_shifts.release()

        self.trajectory_vao.release()

    @staticmethod
    def _trajectory_envelope_basis(tangent):
        tangent = np.asarray(tangent, dtype=np.float64)
        tangentNorm = np.linalg.norm(tangent)
        if tangentNorm <= 0:
            return None, None
        tangent /= tangentNorm

        verticalRef = np.array([0., 0., 1.])
        verticalAxis = verticalRef - np.dot(verticalRef, tangent) * tangent
        verticalNorm = np.linalg.norm(verticalAxis)
        if verticalNorm < 1e-12:
            verticalRef = np.array([1., 0., 0.])
            verticalAxis = verticalRef - np.dot(verticalRef, tangent) * tangent
            verticalNorm = np.linalg.norm(verticalAxis)
        if verticalNorm < 1e-12:
            return None, None
        verticalAxis /= verticalNorm

        horizontalAxis = np.cross(tangent, verticalAxis)
        horizontalNorm = np.linalg.norm(horizontalAxis)
        if horizontalNorm < 1e-12:
            return None, None
        horizontalAxis /= horizontalNorm
        return horizontalAxis, verticalAxis

    def _trajectory_envelope_instances(self, step):
        points = self.trajectory
        if points is None or len(points) < 2:
            return None

        deltas = np.diff(points, axis=0).astype(np.float64)
        segmentLengths = np.linalg.norm(deltas, axis=1)
        valid = segmentLengths > 1e-12
        if not np.any(valid):
            return None

        starts = points[:-1][valid].astype(np.float64)
        deltas = deltas[valid]
        segmentLengths = segmentLengths[valid]
        cumulative = np.concatenate(([0.], np.cumsum(segmentLengths)))
        totalLength = cumulative[-1]
        if totalLength <= 0:
            return None

        samples = np.arange(0., totalLength, step)
        if len(samples) == 0 or not np.isclose(samples[-1], totalLength):
            samples = np.append(samples, totalLength)

        centers = []
        axesX = []
        axesZ = []
        for distance in samples:
            idx = np.searchsorted(cumulative, distance, side='right') - 1
            idx = min(max(idx, 0), len(segmentLengths)-1)
            frac = (distance - cumulative[idx]) / segmentLengths[idx]
            center = starts[idx] + frac * deltas[idx]
            tangent = deltas[idx] / segmentLengths[idx]
            axisX, axisZ = self._trajectory_envelope_basis(tangent)
            if axisX is None:
                continue
            centers.append(center)
            axesX.append(axisX)
            axesZ.append(axisZ)

        if len(centers) == 0:
            return None

        return (np.asarray(centers, dtype=np.float32),
                np.asarray(axesX, dtype=np.float32),
                np.asarray(axesZ, dtype=np.float32))

    def prepare_trajectory_envelope(self, step):
        try:
            step = abs(float(step))
        except (TypeError, ValueError):
            return False
        if step <= 0:
            return False

        if self.envelope_step == step and self.envelope_instance_count > 0:
            return True

        instances = self._trajectory_envelope_instances(step)
        if instances is None:
            self.envelope_instance_count = 0
            self.envelope_step = None
            return False
        centers, axesX, axesZ = instances

        if self.envelope_vao is None:
            phi = np.linspace(0., 2*np.pi, 65, dtype=np.float32)
            unitCircle = np.column_stack(
                (np.cos(phi), np.sin(phi), np.zeros_like(phi))).astype(
                    np.float32)
            self.envelope_vertex_count = len(unitCircle)
            self.envelope_vbo_vertices = create_qt_buffer(unitCircle)
            self.envelope_vbo_centers = create_qt_buffer(centers)
            self.envelope_vbo_axes_x = create_qt_buffer(axesX)
            self.envelope_vbo_axes_z = create_qt_buffer(axesZ)

            self.envelope_vao = qt.QOpenGLVertexArrayObject()
            self.envelope_vao.create()
            self.envelope_vao.bind()

            self.envelope_vbo_vertices.bind()
            gl.glEnableVertexAttribArray(0)
            gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
            self.envelope_vbo_vertices.release()

            for attr, buffer in ((1, self.envelope_vbo_centers),
                                 (2, self.envelope_vbo_axes_x),
                                 (3, self.envelope_vbo_axes_z)):
                buffer.bind()
                gl.glEnableVertexAttribArray(attr)
                gl.glVertexAttribPointer(
                    attr, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
                gl.glVertexAttribDivisor(attr, 1)
                buffer.release()

            self.envelope_vao.release()
        else:
            update_qt_buffer(self.envelope_vbo_centers, centers)
            update_qt_buffer(self.envelope_vbo_axes_x, axesX)
            update_qt_buffer(self.envelope_vbo_axes_z, axesZ)

        self.envelope_instance_count = len(centers)
        self.envelope_step = step
        return True

    def _resolve_magnet_shape(self, magnetShape):
        if magnetShape:
            return magnetShape
        if self.parent is not None:
            parentShape = getattr(self.parent, 'magnetShape', None)
            if parentShape:
                return parentShape
        return {}

    def _magnet_dimensions(self, magnetShape):
        mag_dx = float(magnetShape.get('dx', 40))
        mag_dy = self._magnet_pole_pitch(magnetShape) * 0.75
        mag_dz = float(magnetShape.get('dz', 10))
        gap = float(magnetShape.get('gap', 10))
        if self._has_crossed_periodic_magnet_arrays():
            mag_dx = min(abs(mag_dx), abs(gap) * 0.75)
        if isinstance(self.oe, rsources.BendingMagnet) and\
                not getattr(self.oe, 'isMPW', False):
            bm_dy = self._bending_magnet_length_from_acceptance()
            if bm_dy is not None:
                mag_dy = bm_dy
        return mag_dx, mag_dy, mag_dz, gap

    def _magnet_pole_pitch(self, magnetShape):
        period = float(getattr(self.oe, 'period',
                               magnetShape.get('period', 40)))
        num_poles = float(getattr(self.oe, 'n', 0.5)) * 2.0
        return 0.5 * period if num_poles > 1.0 else period

    def _magnet_period(self, magnetShape):
        return float(getattr(self.oe, 'period',
                             magnetShape.get('period', 40)))

    def _bending_magnet_length_from_acceptance(self):
        rho = getattr(self.oe, 'rho', None)
        if rho is None:
            rho = getattr(self.oe, 'ro', None)
        if rho is None or rho == 0:
            return None

        xPrimeMax = getattr(self.oe, 'xPrimeMax', None)
        if xPrimeMax is None:
            return None

        if isinstance(xPrimeMax, (tuple, list, np.ndarray)):
            if len(xPrimeMax) < 2:
                angle_span = abs(float(xPrimeMax[0])) * 2e-3
            else:
                angle_span = abs(float(xPrimeMax[-1]) -
                                 float(xPrimeMax[0])) * 1e-3
        else:
            angle_span = abs(float(xPrimeMax)) * 2e-3

        if angle_span <= 0:
            return None
        return abs(float(rho)) * 1e3 * angle_span

    def _uses_bending_magnet_arc(self, num_poles):
        return isinstance(self.oe, rsources.BendingMagnet) and\
            not getattr(self.oe, 'isMPW', False) and\
            np.isclose(num_poles, 1.0)

    def _magnet_component_value(self, component=None):
        if component == 'x':
            attrNames = ('B0x', 'Kx')
        elif component == 'y':
            attrNames = ('B0y', 'Ky', 'K', 'B0', 'B', 'rho', 'ro')
        else:
            attrNames = ('B0', 'B', 'B0y', 'Ky', 'K', 'rho', 'ro')
        for attrName in attrNames:
            try:
                value = float(getattr(self.oe, attrName))
            except (AttributeError, TypeError, ValueError):
                continue
            if value != 0:
                return value
        return 0.0

    def _magnet_polarity_sign(self, component=None):
        value = self._magnet_component_value(component)
        return 1.0 if value >= 0 else -1.0

    def _is_periodic_magnet_source(self, num_poles):
        return num_poles > 1.0 and hasattr(self.oe, 'period') and not\
            isinstance(self.oe, rsources.SourceFromField)

    def _has_crossed_periodic_magnet_arrays(self):
        num_poles = float(getattr(self.oe, 'n', 0.5)) * 2.0
        return self._is_periodic_magnet_source(num_poles) and\
            self._magnet_component_value('x') != 0 and\
            self._magnet_component_value('y') != 0

    def _magnet_array_defs(self, num_poles, magnetShape):
        useBmArc = self._uses_bending_magnet_arc(num_poles)
        if self._is_periodic_magnet_source(num_poles):
            arrays = []
            if self._magnet_component_value('y') != 0:
                arrays.append(dict(
                    nsIndex=0, component='y', roll=0.0, phaseShift=0.0,
                    polaritySign=self._magnet_polarity_sign('y'),
                    useBmArc=False))
            if self._magnet_component_value('x') != 0:
                phase = float(getattr(self.oe, 'phase', 0.0))
                phaseShift = -phase / (2*np.pi) *\
                    self._magnet_period(magnetShape)
                arrays.append(dict(
                    nsIndex=1, component='x', roll=90.0,
                    phaseShift=phaseShift,
                    polaritySign=self._magnet_polarity_sign('x'),
                    useBmArc=False))
            if arrays:
                return arrays

        return [dict(
            nsIndex=0, component='y', roll=0.0, phaseShift=0.0,
            polaritySign=self._magnet_polarity_sign(), useBmArc=useBmArc)]

    def generate_bending_magnet_mesh(self, magnetShape):
        mag_dx, mag_dy, mag_dz, _ = self._magnet_dimensions(magnetShape)
        rho = getattr(self.oe, 'rho', None)
        if rho is None:
            rho = getattr(self.oe, 'ro', None)
        if rho is None or rho == 0:
            print("Bending magnet radius is not defined")

        radius = abs(float(rho)) * 1e3  # rho is in meters, scene is in mm.
        if radius <= 0:
            print("Bending magnet radius must be positive")

        half_width = abs(mag_dx) * 0.5
        rmin = max(radius - half_width, radius * 1e-9)
        rmax = radius + half_width
        arc_angle = abs(mag_dy) / radius
        if arc_angle <= 0:
            print("Bending magnet arc length must be positive")

        angular_steps = max(8, min(96, int(abs(mag_dy) / 2.) + 1))
        vertices, normals, indices = self.generate_disk_ring_segment(
            rmin=rmin, rmax=rmax,
            phimin=-0.5*arc_angle, phimax=0.5*arc_angle,
            thickness=abs(mag_dz),
            radial_steps=1, angular_steps=angular_steps,
            dtype=np.float64)

        bend_sign = 1.0 if float(rho) >= 0 else -1.0
        vertices[:, 0] = bend_sign * (radius - vertices[:, 0])
        normals[:, 0] *= -bend_sign

        return (vertices[indices].astype(np.float32),
                normals[indices].astype(np.float32))

    def generate_instance_data(self, num, magnetShape, phaseShift=0.0,
                               polaritySign=None):
        magnetShape = self._resolve_magnet_shape(magnetShape)
        polePitch = self._magnet_pole_pitch(magnetShape)
        _, _, mag_dz, gap = self._magnet_dimensions(magnetShape)
        taperGapDelta = None
        taper = getattr(self.oe, 'taper', None)
        if isinstance(taper, (tuple, list, np.ndarray)) and len(taper) == 2:
            try:
                taperGapDelta = float(taper[0])
                gap = float(taper[1])
            except (TypeError, ValueError):
                taperGapDelta = None

        instancePositions = np.zeros((int(num*2), 3), dtype=np.float32)
        instanceColors = np.zeros((int(num*2), 3), dtype=np.float32)
        polaritySign = self._magnet_polarity_sign() if polaritySign is None\
            else polaritySign

        for n in range(int(num)):
            pos_x = 0
            dy = n - 0.5*num if num > 1 else 0
            pos_y = polePitch * dy + phaseShift
            poleGap = gap
            if taperGapDelta is not None and num > 1:
                poleGap += taperGapDelta * (n / (num - 1.) - 0.5)

            poleCenterZ = 0.5 * (poleGap + mag_dz)
            instancePositions[2*n] = (pos_x, pos_y, poleCenterZ)
            instancePositions[2*n+1] = (pos_x, pos_y, -poleCenterZ)
            topIsRed = ((n % 2) == 0) == (polaritySign > 0)
            instanceColors[2*n] = (1.0, 0.0, 0.0) if topIsRed else\
                (0.0, 0.0, 1.0)
            instanceColors[2*n+1] = (0.0, 0.0, 1.0) if topIsRed else\
                (1.0, 0.0, 0.0)

        return instancePositions, instanceColors

    def _destroy_magnet_buffers(self, nsIndex, destroyBase=True):
        self.delete_contour(nsIndex)
        if self.vbo_positions.get(nsIndex) is not None:
            self.vbo_positions[nsIndex].destroy()
            self.vbo_positions[nsIndex] = None
            gl.glGetError()
        if self.vbo_colors.get(nsIndex) is not None:
            self.vbo_colors[nsIndex].destroy()
            self.vbo_colors[nsIndex] = None
            gl.glGetError()
        if destroyBase:
            if self.vbo_vertices.get(nsIndex) is not None:
                self.vbo_vertices[nsIndex].destroy()
                self.vbo_vertices[nsIndex] = None
                gl.glGetError()
            if self.vbo_normals.get(nsIndex) is not None:
                self.vbo_normals[nsIndex].destroy()
                self.vbo_normals[nsIndex] = None
                gl.glGetError()
            if self.vao.get(nsIndex) is not None:
                self.vao[nsIndex].destroy()
                self.vao[nsIndex] = None
                gl.glGetError()

    def prepare_magnets(self, shape={}, updateMesh=False):
        shape = self._resolve_magnet_shape(shape)
        self.transMatrix[0] = self.get_loc2glo_transformation_matrix(
            self.oe, is2ndXtal=False)

        num_poles = getattr(self.oe, 'n', 0.5) * 2
        magnetArrays = self._magnet_array_defs(num_poles, shape)
        self.magnet_arrays = magnetArrays
        activeIndices = {arrayDef['nsIndex'] for arrayDef in magnetArrays}

        baseIsArc = getattr(self, 'magnet_base_is_arc', {})
        if not isinstance(baseIsArc, dict):
            baseIsArc = {0: baseIsArc}
        self.magnet_base_is_arc = baseIsArc
        self.magnet_vertex_counts = getattr(self, 'magnet_vertex_counts', {})
        self.magnet_instance_counts = getattr(
            self, 'magnet_instance_counts', {})
        self.magnet_scale_in_shader = getattr(
            self, 'magnet_scale_in_shader', {})
        if not isinstance(self.magnet_scale_in_shader, dict):
            self.magnet_scale_in_shader = {0: self.magnet_scale_in_shader}

        for oldIndex in set(self.vao.keys()) - activeIndices:
            self._destroy_magnet_buffers(oldIndex)

        for arrayDef in magnetArrays:
            nsIndex = arrayDef['nsIndex']
            useBmArc = arrayDef['useBmArc']
            baseWasArc = self.magnet_base_is_arc.get(nsIndex)
            rebuildBase = (not updateMesh) or useBmArc or\
                baseWasArc != useBmArc or\
                self.vbo_vertices.get(nsIndex) is None

            if updateMesh:
                self._destroy_magnet_buffers(
                    nsIndex, destroyBase=rebuildBase)
            elif rebuildBase:
                self._destroy_magnet_buffers(nsIndex)

            if rebuildBase:
                if useBmArc:
                    vertices, normals = self.generate_bending_magnet_mesh(
                        shape)
                    self.vbo_vertices[nsIndex] = create_qt_buffer(vertices)
                    self.vbo_normals[nsIndex] = create_qt_buffer(normals)
                    self.magnet_vertex_counts[nsIndex] = len(vertices)
                    self.magnet_scale_in_shader[nsIndex] = False
                else:
                    self.vbo_vertices[nsIndex] = create_qt_buffer(
                            self.cube_vertices.reshape(-1, 6)[:, :3].copy())
                    self.vbo_normals[nsIndex] = create_qt_buffer(
                            self.cube_vertices.reshape(-1, 6)[:, 3:].copy())
                    self.magnet_vertex_counts[nsIndex] = 36
                    self.magnet_scale_in_shader[nsIndex] = True
                self.magnet_base_is_arc[nsIndex] = useBmArc

            instancePositions, instanceColors = self.generate_instance_data(
                    num_poles, shape,
                    phaseShift=arrayDef.get('phaseShift', 0.0),
                    polaritySign=arrayDef.get('polaritySign'))
            self.magnet_instance_counts[nsIndex] = len(instancePositions)

            self.vbo_positions[nsIndex] = create_qt_buffer(
                    instancePositions.copy())
            self.vbo_colors[nsIndex] = create_qt_buffer(instanceColors.copy())

            if self.vao.get(nsIndex) is None:
                self.vao[nsIndex] = qt.QOpenGLVertexArrayObject()
                self.vao[nsIndex].create()

            self.vao[nsIndex].bind()

            self.vbo_vertices[nsIndex].bind()
            gl.glEnableVertexAttribArray(0)
            gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
            self.vbo_vertices[nsIndex].release()
            # Normal attribute
            self.vbo_normals[nsIndex].bind()
            gl.glEnableVertexAttribArray(1)
            gl.glVertexAttribPointer(1, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
            self.vbo_normals[nsIndex].release()
            # Instance arrays
            self.vbo_positions[nsIndex].bind()
            gl.glEnableVertexAttribArray(2)
            gl.glVertexAttribPointer(2, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
            gl.glVertexAttribDivisor(2, 1)
            self.vbo_positions[nsIndex].release()
            self.vbo_colors[nsIndex].bind()
            gl.glEnableVertexAttribArray(3)
            gl.glVertexAttribPointer(3, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
            gl.glVertexAttribDivisor(3, 1)
            self.vbo_colors[nsIndex].release()
            self.vao[nsIndex].release()
            baseVertices = vertices if useBmArc else\
                self.cube_vertices.reshape(-1, 6)[:, :3]
            # Contours are small; expanding instances here keeps their draw
            # path shared with ordinary surface contours.
            lines = mesh_contour_segments(baseVertices)
            if not useBmArc:
                lines *= np.asarray(self._magnet_dimensions(shape)[:3])
            contour = (lines[np.newaxis, :, :] +
                       instancePositions[:, np.newaxis, :]).reshape(-1, 3)
            self.prepare_contour(nsIndex, contour)
        self.num_poles = num_poles

        try:
            self.prepare_trajectory(updateMesh=updateMesh)
        except Exception as e:
            print(e)
            self._destroy_trajectory_buffers()

    def surface_orientation(self, oeIndex):
        rotOffsets = qt.QMatrix4x4()
        if is_screen(self.oe):
            phiOffset = getattr(self.oe, 'phiOffset', 0)
            thetaOffset = getattr(self.oe, 'thetaOffset', 0)
            rotOffsets.rotate(np.degrees(phiOffset), 0, 0, 1)
            rotOffsets.rotate(-np.degrees(thetaOffset), 0, 1, 0)
        return self.transMatrix[0] if is_aperture(self.oe) else\
            self.transMatrix[oeIndex]*rotOffsets

    def _coating_texture(self, index, physX, physY):
        """Cache the coating mask for the active optical limits."""
        suffix = '2' if index == 1 else ''
        optX = getattr(self.oe, f'surfOptX{suffix}', None)
        optY = getattr(self.oe, f'surfOptY{suffix}', None)

        optX = physX if optX is None else tuple(optX)
        optY = physY if optY is None else tuple(optY)
        key = physX, physY, optX, optY
        previous, texture = self.coatingTextures.get(index, (None, None))
        if key == previous:
            return texture

        size = 256
        u = (np.arange(size) + 0.5) / size
        x = physX[0] + u * (physX[1] - physX[0])
        y = physY[0] + u * (physY[1] - physY[0])
        insideX = (x >= optX[0]) & (x <= optX[1])
        insideY = (y >= optY[0]) & (y <= optY[1])
        mask = (insideY[:, None] & insideX).astype(np.uint8) * 255

        Tex = qt.QOpenGLTexture
        if texture is None:
            texture = Tex(Tex.Target2D)
            texture.setSize(size, size)
            texture.setFormat(Tex.R8_UNorm)
            texture.setMipLevels(1)
            texture.setMinificationFilter(Tex.Nearest)
            texture.setMagnificationFilter(Tex.Nearest)
            texture.setWrapMode(Tex.ClampToEdge)
            texture.allocateStorage(Tex.Red, Tex.UInt8)
        texture.setData(Tex.Red, Tex.UInt8, mask.tobytes())
        self.coatingTextures[index] = key, texture
        return texture

    def render_surface(self, mMod, mView, mProj, oeIndex=0,
                       isSelected=False, shader=None, material=None,
                       lightMatrix=None):

        vao = self.vao[oeIndex]
        options = getattr(self.oe, 'renderOptions', None) or {}
        surfOpacity = 1.0
        if is_screen(self.oe):
            opacity = options.get('opacity')
            surfOpacity = 0.75 if opacity is None else opacity
        elif is_plate(self.oe):
            surfOpacity = 0.85

        oeOrientation = self.surface_orientation(oeIndex)

        arrLen = self.arrLengths[oeIndex]

        shader.bind()
        vao.bind()

        model = mMod*oeOrientation
        shader.setUniformValue("model", model)
        shader.setUniformValue("view", mView)
        shader.setUniformValue("projection", mProj)

#        mvp = mMod*oeOrientation*mView
        shader.setUniformValue("m_3x3_inv_transp", model.normalMatrix())
        shader.setUniformValue("v_inv", mView.inverted()[0])
        shader.setUniformValue("localFrame", self.parent.mModLocal)
        # Reserve a distinct sampler unit even when shadows are disabled.
        shader.setUniformValue("shadowMap", 2)
        shader.setUniformValue("hasShadow", int(lightMatrix is not None))
        if lightMatrix is not None:
            shader.setUniformValue("lightFromLocal", lightMatrix)

        if self.oe is None:
            default = 'Steel'
        elif is_aperture(self.oe):
            default = 'Cu'
        elif is_screen(self.oe):
            default = 'Screen'
        elif is_plate(self.oe):
            default = 'Quartz'
        else:
            default = 'Si'
        if material is None:
            material = options.get('color')
            if material is None:
                material = getattr(self.oe, 'renderColor', 'auto')
        opticalMaterial = None
        if isinstance(material, str) and material == 'auto' and is_oe(self.oe):
            opticalMaterial = (
                self.oe.material2 if oeIndex == 1 and is_dcm(self.oe)
                else self.oe.material)
            if raycing.is_sequence(opticalMaterial):
                try:
                    opticalMaterial = opticalMaterial[self.oe.curSurface]
                except (IndexError, TypeError):
                    opticalMaterial = None
        layered = isinstance(opticalMaterial, rmats.Multilayer)
        substrate = opticalMaterial.substrate if layered else opticalMaterial
        _set_surface_material(
            shader, get_render_material(material, default, substrate),
            isSelected)
        shader.setUniformValue("surfOpacity", float(surfOpacity))
        shader.setUniformValue("useCoatingMask", 0)

        histogram = self.beamTexture.get(oeIndex)
        histogramLimits = self.beamLimits.get(oeIndex)
        useHistogram = histogram is not None and histogramLimits is not None
        shader.setUniformValue("useBeamTexture", int(useHistogram))
        if useHistogram:
            for axis, limits in zip('XYZ', np.asarray(histogramLimits).T):
                shader.setUniformValue(
                    f"beamLimits{axis}", qt.QVector2D(*limits))
            pointOpacity = getattr(self.parent, 'pointOpacity', 0.5)
            shader.setUniformValue("histogramOpacity", float(2 * pointOpacity))
            shader.setUniformValue("beamHistogram", 0)
            histogram.bind(0)

        if self.isStl:
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, arrLen)
        else:
            faceCount = 0
            if layered and oeIndex in self.opticalFaces:
                count, physX, physY = self.opticalFaces[oeIndex]
                if count and physX[0] < physX[1] and physY[0] < physY[1]:
                    layer = (opticalMaterial.coating
                             if isinstance(opticalMaterial, rmats.Coated)
                             else opticalMaterial.tLayer)
                    _set_surface_material(
                        shader, get_render_material('auto', default, layer),
                        isSelected, uniform="coatingMaterial")
                    texture = self._coating_texture(oeIndex, physX, physY)
                    shader.setUniformValue("texlimitsx", qt.QVector2D(*physX))
                    shader.setUniformValue("texlimitsy", qt.QVector2D(*physY))
                    textureUnit = int(useHistogram)
                    shader.setUniformValue("u_texture", textureUnit)
                    texture.bind(textureUnit)
                    shader.setUniformValue("useCoatingMask", 1)
                    try:
                        gl.glDrawElements(gl.GL_TRIANGLES, count,
                                          gl.GL_UNSIGNED_INT, None)
                    finally:
                        texture.release(textureUnit)
                        shader.setUniformValue("useCoatingMask", 0)
                    faceCount = count

            if arrLen > faceCount:
                offset = c_void_p(faceCount * np.dtype(np.uint32).itemsize)
                gl.glDrawElements(gl.GL_TRIANGLES, arrLen - faceCount,
                                  gl.GL_UNSIGNED_INT, offset)
        if useHistogram:
            histogram.release(0)
        shader.release()
        vao.release()

    def render_trajectory(self, mMod, mView, mProj, shifts=None,
                          envelopeRadii=None, envelopeStep=None,
                          shader=None):
        if shader is None:
            return
        if self.trajectory is None:
            self.prepare_trajectory(updateMesh=True)
        if self.trajectory is None or self.trajectory_vao is None:
            return

        shifts = [] if shifts is None else shifts
        try:
            shifts = np.asarray(shifts, dtype=np.float32).reshape(-1, 3)
        except (TypeError, ValueError):
            shifts = np.zeros((0, 3), dtype=np.float32)
        shifts = np.vstack((np.zeros((1, 3), dtype=np.float32), shifts))
        update_qt_buffer(self.trajectory_vbo_shifts, shifts)
        self.trajectory_instance_count = len(shifts)

        oeOrientation = self.transMatrix.get(0)
        if oeOrientation is None:
            oeOrientation = self.get_loc2glo_transformation_matrix(
                self.oe, is2ndXtal=False)
            self.transMatrix[0] = oeOrientation

        shader.bind()
        self.trajectory_vao.bind()

        shader.setUniformValue("model", mMod*oeOrientation)
        shader.setUniformValue("view", mView)
        shader.setUniformValue("projection", mProj)
        shader.setUniformValue("renderEnvelope", 0)
        shader.setUniformValue("envelopeRadii", qt.QVector2D(0., 0.))
        shader.setUniformValue("trajectoryColor",
                               qt.QVector4D(1.0, 0.9, 0.0, 0.95))

        gl.glDrawArraysInstanced(
            gl.GL_LINE_STRIP, 0, self.trajectory_vertex_count,
            self.trajectory_instance_count)
        self.trajectory_vao.release()

        if envelopeRadii is not None and envelopeStep is not None:
            sigmaX, sigmaZ = [float(v) for v in envelopeRadii]
            if sigmaX > 0 and sigmaZ > 0 and\
                    self.prepare_trajectory_envelope(envelopeStep):
                self.envelope_vao.bind()
                shader.setUniformValue("renderEnvelope", 1)
                shader.setUniformValue(
                    "envelopeRadii", qt.QVector2D(sigmaX, sigmaZ))
                shader.setUniformValue(
                    "trajectoryColor", qt.QVector4D(1.0, 0.75, 0.0, 0.55))
                gl.glDrawArraysInstanced(
                    gl.GL_LINE_STRIP, 0, self.envelope_vertex_count,
                    self.envelope_instance_count)
                self.envelope_vao.release()

        shader.release()

    def render_magnets(self, mMod, mView, mProj, shape={},
                       isSelected=False, shader=None):
        if shader is None:
            return
        shape = self._resolve_magnet_shape(shape)

        shader.bind()
        if not self.vao:
            return

        shader.setUniformValue("view", mView)
        shader.setUniformValue("projection", mProj)

        shader.setUniformValue("v_inv", mView.inverted()[0])

        _set_surface_material(shader, AUTO_MATERIALS['Si'], isSelected)

        magnetArrays = getattr(
            self, 'magnet_arrays',
            [dict(nsIndex=0, roll=0.0)])
        vertexCounts = getattr(self, 'magnet_vertex_counts', {})
        instanceCounts = getattr(self, 'magnet_instance_counts', {})
        scaleInShader = getattr(self, 'magnet_scale_in_shader', {})
        if not isinstance(scaleInShader, dict):
            scaleInShader = {0: scaleInShader}

        for arrayDef in magnetArrays:
            nsIndex = arrayDef['nsIndex']
            vao = self.vao.get(nsIndex)
            if vao is None:
                continue

            arrayRoll = qt.QMatrix4x4()
            arrayRoll.rotate(arrayDef.get('roll', 0.0), 0, 1, 0)
            oeOrientation = self.transMatrix[0] * arrayRoll

            vao.bind()

            model = mMod*oeOrientation
            shader.setUniformValue("model", model)
            mModScale = qt.QMatrix4x4()
            mModScale.setToIdentity()
            if scaleInShader.get(nsIndex, True):
                mag_dx, mag_dy, mag_dz, _ = self._magnet_dimensions(shape)
                mModScale.scale(*(np.array([mag_dx, mag_dy, mag_dz])))
            shader.setUniformValue("scale", mModScale)

#            mvp = mMod*mView
            shader.setUniformValue("m_3x3_inv_transp", model.normalMatrix())

            vertex_count = vertexCounts.get(
                nsIndex, getattr(self, 'magnet_vertex_count', 36))
            instance_count = instanceCounts.get(
                nsIndex, int(self.num_poles*2))
            gl.glDrawArraysInstanced(
                gl.GL_TRIANGLES, 0, vertex_count, instance_count)
            vao.release()
        shader.release()

    def export_stl(self, filename):
        if isSTLsupported and hasattr(self, 'allSurfaces'):
            try:
                triangleIndices = self.allIndices.reshape(-1, 3)
                triangles = self.allSurfaces[triangleIndices].copy()
                outwardNormals = self.allNormals[triangleIndices].sum(axis=1)
                facetNormals = np.cross(
                    triangles[:, 1] - triangles[:, 0],
                    triangles[:, 2] - triangles[:, 0])
                flip = np.einsum(
                    'ij,ij->i', facetNormals, outwardNormals) < 0
                triangles[flip] = triangles[flip, ::-1]

                m = mesh.Mesh(np.zeros(triangles.shape[0],
                                       dtype=mesh.Mesh.dtype))
                m.vectors[:] = triangles
                m.update_normals()
                normalLengths = np.linalg.norm(m.normals, axis=1)
                if np.any(normalLengths == 0) or not np.all(
                        np.isfinite(normalLengths)):
                    print("STL export error: mesh has non-finite or "
                          "degenerate triangles")
                    return
                m.normals[:] /= normalLengths[:, np.newaxis]
                m.save(filename, update_normals=False)
            except Exception as e:
                print(e)

    def prepare_geometric_source(self, shape={}, updateMesh=False):
        nsIndex = 0  # to unify syntax
        self.transMatrix[nsIndex] = self.get_loc2glo_transformation_matrix(
            self.oe, is2ndXtal=False)

        objShape = shape.get('shape', 2.0)

        if objShape == 'sphere':
            radius = shape.get('radius', 1.0)
            stacks = shape.get('stacks', 8)
            slices = shape.get('slices', 12)
            thetaMax = shape.get('thetaMax', np.pi)
            vertices = []
            indices = []

            for i in range(stacks + 1):
                theta = thetaMax * i / stacks
                sinTheta = np.sin(theta)
                cosTheta = np.cos(theta)

                for j in range(slices + 1):
                    phi = 2.0 * np.pi * j / slices
                    sinPhi = np.sin(phi)
                    cosPhi = np.cos(phi)

                    x = radius * sinTheta * cosPhi
                    y = radius * cosTheta
                    z = radius * sinTheta * sinPhi

                    vertices.append((x, y, z))

            row = slices + 1
            isBottomPole = np.isclose(thetaMax, np.pi)

            for i in range(stacks):
                for j in range(slices):
                    a = i * row + j
                    b = a + 1
                    c = (i + 1) * row + j
                    d = c + 1

                    if i != 0:
                        indices.append((a, c, b))
                    if not (isBottomPole and i == stacks - 1):
                        indices.append((b, c, d))

            vertices = np.array(vertices, dtype=np.float32)
            indices = np.array(indices, dtype=np.uint32).reshape(-1)
#            normals = vertices / np.linalg.norm(vertices, axis=1,
#                                                keepdims=True)

        else:  # defaults to dodecahedron //if objShape == 'sddh':
            spikeScale = shape.get('spikeScale', 2.0)
            phi = (1 + np.sqrt(5)) / 2
            invphi = 1 / phi

            vertices = np.array([
                [phi, 0, invphi],    # V0
                [phi, 0, -invphi],    # V1
                [-phi, 0, invphi],    # V2
                [-phi, 0, -invphi],    # V3
                [0, invphi, phi],    # V4
                [0, -invphi, phi],    # V5
                [0, invphi, -phi],    # V6
                [0, -invphi, -phi],    # V7
                [invphi, phi, 0],     # V8
                [-invphi, phi, 0],     # V9
                [invphi, -phi, 0],     # V10
                [-invphi, -phi, 0],    # V11
                [1, 1, 1],       # V12
                [1, 1, -1],       # V13
                [1, -1, 1],       # V14
                [1, -1, -1],       # V15
                [-1, 1, 1],       # V16
                [-1, 1, -1],       # V17
                [-1, -1, 1],       # V18
                [-1, -1, -1],       # V19
            ])

            face_polygons = [
                    [0, 12, 4, 5, 14],
                    [2, 16, 4, 5, 18],
                    [16, 9, 8, 12, 4],
                    [5, 14, 10, 11, 18],
                    [2, 3, 19, 11, 18],
                    [14, 10, 15, 1, 0],
                    [15, 7, 6, 13, 1],
                    [19, 11, 10, 15, 7],
                    [17, 9, 8, 13, 6],
                    [19, 7, 6, 17, 3],
                    [16, 9, 17, 3, 2],
                    [1, 0, 12, 8, 13]]

            triangles = []
            for face in face_polygons:
                coords = np.stack([vertices[i] for i in face])
                center = np.average(coords, axis=0)
                vertices = np.vstack([vertices, center * spikeScale])
                for ivert in range(len(face)):
                    inext = ivert+1 if ivert < len(face) - 1 else 0
                    triangles.append([face[ivert], face[inext],
                                      len(vertices)-1])

            vertices = np.array(vertices, dtype=np.float32)
            indices = np.array(triangles, dtype=np.uint32).reshape(-1)

        if updateMesh:
            oldVertices = self.vbo_vertices.get(nsIndex)
            oldIndices = self.ibo.get(nsIndex)
            oldVAO = self.vao.get(nsIndex)
            if oldVertices is not None:
                oldVertices.destroy()
            if oldIndices is not None:
                oldIndices.destroy()
            if oldVAO is not None:
                oldVAO.destroy()

        self.vbo_vertices[nsIndex] = create_qt_buffer(vertices.copy())
#        self.vbo_normals[nsIndex] = create_qt_buffer(normals.copy())
        self.ibo[nsIndex] = create_qt_buffer(indices, isIndex=True)
        self.arrLengths[nsIndex] = len(indices)
        self.prepare_contour(nsIndex, mesh_contour_segments(vertices, indices))

        vao = qt.QOpenGLVertexArrayObject()
        vao.create()
        vao.bind()

        self.vbo_vertices[nsIndex].bind()
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
        gl.glEnableVertexAttribArray(0)
        self.vbo_vertices[nsIndex].release()

        self.ibo[nsIndex].bind()

#        self.vbo_normals[nsIndex].bind()
#        gl.glVertexAttribPointer(1, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
#        gl.glEnableVertexAttribArray(1)
#        self.vbo_normals[nsIndex].release()

        vao.release()

        self.vao[nsIndex] = vao
#        self.ibo[nsIndex] = None

    def geometric_source_scale(self, scale, shape):
        maxScale = max(
            shape.get('minSize', 1.),
            2 * max(np.max(np.abs(np.atleast_1d(value)))
                    for value in (getattr(self.oe, 'dx', 0),
                                  getattr(self.oe, 'dy', 0),
                                  getattr(self.oe, 'dz', 0))))
        return qt.QVector3D(*(1./scale * maxScale * np.max(scale)).tolist())

    def render_geometric_source(self, mMod, mView, mProj, scale,
                                shape={}, oeIndex=0,
                                isSelected=False, shader=None):
        vao = self.vao[oeIndex]

        oeOrientation = self.transMatrix[oeIndex]
        arrLen = self.arrLengths[oeIndex]

        compScale = self.geometric_source_scale(scale, shape)

        shader.bind()
        vao.bind()

        faceColor = shape.get('faceColor', [0.1, 0.9, 0.9, 1])
        if isSelected:
            faceColor = [0.7, 0.7, 0.1, 1]

        edgeColor = shape.get('edgeColor', [1, 0, 1, 1])

        shader.setUniformValue("model", mMod*oeOrientation)
        shader.setUniformValue("view", mView)
        shader.setUniformValue("projection", mProj)
        shader.setUniformValue("cScale", compScale)
        shader.setUniformValue("depthBias", 0.)
        shader.setUniformValue("cColor", qt.QVector4D(*faceColor))
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
        gl.glDrawElements(gl.GL_TRIANGLES, arrLen,
                          gl.GL_UNSIGNED_INT, [])
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE)
        shader.setUniformValue("cColor", qt.QVector4D(*edgeColor))
        gl.glDrawElements(gl.GL_TRIANGLES, arrLen,
                          gl.GL_UNSIGNED_INT, [])
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)

        shader.release()
        vao.release()
