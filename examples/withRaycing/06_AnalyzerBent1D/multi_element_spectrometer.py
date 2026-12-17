# -*- coding: utf-8 -*-
"""
Created on Mon Sep 17 23:49:25 2018

@author: roman
"""
import sys
#sys.path.append("/home/roman/xrt")
sys.path.append("c:/github/xrt")
import numpy as np
import matplotlib as mpl
#mpl.use('agg')
import os, sys; sys.path.append(os.path.join('..', '..', '..'))  # analysis:ignore
import xrt.backends.raycing.sources as rsources
import xrt.backends.raycing.screens as rscreens
import xrt.backends.raycing.materials as rmats
import xrt.backends.raycing.oes as roes
import xrt.backends.raycing.apertures as rapts
import xrt.backends.raycing.run as rrun
import xrt.backends.raycing as raycing
import xrt.plotter as xrtplot
import xrt.runner as xrtrun

targetE = 8046


crystalCount = [3, 3]  # [horizontalCount, verticalCount]
isSpherical = True  # crystal positioning, not shape. Otherwise Cylindrical
crystalHKL = [4, 4, 4]
crystalSize = [50, 50]  # [height, width] MIND THE 90deg ROLL 
crystalDisplacement = [60, 60]  # [horizontal, vertical]
#crystalShape = 'round'  # or 'rect'
crystalShape = 'rect'
#Rm = 500
#Rs = 500
R=500
#if isJohansson:
#    Rm = R
#else:
#    Rm = 2. * R

crystalMat = rmats.CrystalSi(hkl=crystalHKL, t=5)  # t[mm] for crystal thickness
targetBragg = crystalMat.get_Bragg_angle(targetE)-crystalMat.get_dtheta_symmetric_Bragg(targetE)
analyzerType = 'vonHamos'
#analyzerType = 'Johann'
#analyzerType = 'Johannson'

if analyzerType == 'vonHamos':
    crystalOE = roes.ToroidMirror
    Rs = 2. * R * np.sin(targetBragg)**2
    kwArgs = {'R': 1e12, 'r': 2*R}
elif analyzerType == 'Johann':
    crystalOE = roes.JohannToroid
    Rm = 2*R
    Rs = 2. * R * np.sin(targetBragg)**2
#    Rs = 2*Rm*np.sin(targetBragg)**2
#    print("")
    kwArgs = {'Rm': Rm, 'Rs': Rs}
elif analyzerType == 'Johannson':
    crystalOE = roes.JohanssonToroid
    Rm = R
    Rs = 2*R*np.sin(targetBragg)**2
    kwArgs = {'Rm': Rm, 'Rs': Rs}
else:
    raise

#print(f"Rm, Rs: {Rm:.3f}, {Rs:.3f}")

nrays = 1e6
beamV = 0.05/2.35  # vertical beam size
beamH = 0.150/2.35  # horizontal beam size


xMax = [0]
zMax = [0]
yMin = [1000]

#yCR = Rs / np.sin(targetBragg)

centers = []  # np.zeros((tuple(crystalCount, 3)))
deltaPitch = []  # np.zeros_like(centers)
deltaRoll = []  # np.zeros_like(centers)

sinTheta = np.sin(targetBragg)



yCr = 2 * R * sinTheta
q = 2 * R * sinTheta
#Rs = 2*Rm*np.sin(targetBragg)**2
#q = yCr * Rs / (2*yCr*sinTheta - Rs)
xD = q * np.sin(2*targetBragg)
yD = yCr + q*np.cos(2*targetBragg)

def quatMult(qf, qt):
    return [qf[0]*qt[0]-qf[1]*qt[1]-qf[2]*qt[2]-qf[3]*qt[3],
            qf[0]*qt[1]+qf[1]*qt[0]+qf[2]*qt[3]-qf[3]*qt[2],
            qf[0]*qt[2]-qf[1]*qt[3]+qf[2]*qt[0]+qf[3]*qt[1],
            qf[0]*qt[3]+qf[1]*qt[2]-qf[2]*qt[1]+qf[3]*qt[0]]


def create_analyzer_array():

    for x in range(crystalCount[0]):
        alpha = np.arctan2((-0.5*(crystalCount[0] - 1) + x) *\
            crystalDisplacement[0], yCr)
        pCr = yCr * np.array([np.sin(alpha), np.cos(alpha), 0])
#        pDet = pCr + q * np.array([np.sin(2*targetBragg + alpha),
#                                   np.cos(2*targetBragg + alpha),
#                                   0])
        pDet = np.array([xD, yD, 0])

        vDet = pDet / np.linalg.norm(pDet)
        dL = np.linalg.norm(np.cross((pDet-pCr), vDet))
        centers.append([])
        deltaPitch.append([])
        deltaRoll.append([])
        for z in range(crystalCount[1]):
            dH = (-0.5*(crystalCount[1] - 1) + z) * crystalDisplacement[1]
            gamma = np.arctan2(dH, dL)
            sinGamma2, cosGamma2 = np.sin(gamma*0.5), np.cos(gamma*0.5)
            q1 = np.insert(vDet*sinGamma2, 0, cosGamma2)
            q1r = np.array([q1[0], -q1[1], -q1[2], -q1[3]]) / np.linalg.norm(q1)**2
            q2 = np.insert(pCr, 0, 0)
            rCr = quatMult(q1, q2)
            rCr = quatMult(rCr, q1r)[1:]
            centers[x].append(rCr)
            deltaPitch[x].append(alpha)
            deltaRoll[x].append(gamma)
    xMax[0] = (np.abs(centers[0][0][0]) + crystalSize[1]*0.5) * 1.1
    zMax[0] = (np.abs(dH) + crystalSize[0]*0.5) * 1.1
    yMin[0] = np.abs(centers[0][0][1])
#    print(xMax[0], zMax[0], yMin[0])

def build_beamline():
    beamLine = raycing.BeamLine()
    beamLine.alignmentSlits = []
    beamLine.analyzerCrystals = []
    beamLine.detectors = []

    create_analyzer_array()

    rsources.GeometricSource(
        beamLine, 'GeometricSource', nrays=nrays, dx=beamH, dy=0,
        dz=beamV,
        dxprime = np.arctan2(xMax[0], yMin[0]) * 2.55,
        dzprime = np.arctan2(zMax[0], yMin[0]) * 2.55,
        distxprime='flat', distzprime='flat',
#        distE='normal', energies=(targetE, 0.3)
        distE='flat', energies=(targetE-0.4, targetE+0.4)
        )
    print("Source dx, dz: {0:.5f}, {1:.5f}".format(beamH, beamV))
    print("Source dxprime, dzprime: {0:.5f}, {1:.5f}".format(np.arctan2(xMax[0], yMin[0]) * 2.55,
          np.arctan2(zMax[0], yMin[0])))
    for z in range(crystalCount[1]):
        for x in range(crystalCount[0]):
            print(x, z, f"{centers[x][z][0]:.3f}, {centers[x][z][1]:.3f}, {centers[x][z][2]:.3f}")
            print("pitch {:.5f} deg".format(np.degrees(targetBragg+deltaPitch[x][z])))
            print("roll {:.5f} deg".format(np.degrees(deltaRoll[x][z])))
            beamLine.analyzerCrystals.append(crystalOE(
                beamLine,
                rotationSequence='RzRyRx',
                name="Crystal_{0}_{1}".format(x, z),
                center=centers[x][z],
                material=crystalMat,
                limPhysX=(-0.5*crystalSize[0], 0.5*crystalSize[0]),
                limOptX=(-0.5*crystalSize[0], 0.5*crystalSize[0]),
                limPhysY=(-0.5*crystalSize[1], 0.5*crystalSize[1]),
                limOptY=(-0.5*crystalSize[1], 0.5*crystalSize[1]),
                positionRoll = 0.5*np.pi,
                shape=crystalShape,
                extraRoll=deltaRoll[x][z],
#                extraYaw=deltaYaw[z][x],
                pitch=targetBragg+deltaPitch[x][z], **kwArgs))
#            scrX = [np.cos(2*targetBragg), np.sin(2*targetBragg), 0]
            beamLine.detectors.append(rscreens.Screen(
                beamLine,
                name="Det_{0}_{1}".format(x, z),
                center=[xD, yD, 0],   # =detR*detVec,
                x=[np.cos(2*targetBragg), -np.sin(2*targetBragg), 0],
                z=[0, 0, 1]))
            print("Detector center ({0:.3f}, {1:.3f}, 0)".format(xD, yD))
            print("Detector x ({0:.5f}, {0:.5f}, 0)".format(
                    np.cos(2*targetBragg), -np.sin(2*targetBragg)))
#    for crstl in beamLine.analyzerCrystals:
#        print(crstl.Rm, crstl.Rs)
    return beamLine


def run_process(beamLine):

    outDict = {}
#    beamSlits = []
    beamAnalyzer = []
    beamDetector = []
    beamSourceGood = None
    beamSource = beamLine.sources[0].shine()
    outDict.update({'beamSource': beamSource})
    for n in range(crystalCount[0]*crystalCount[1]):
#        beamSource = beamLine.sources[0].shine()
#        beamSlits.append(beamLine.alignmentSlits[n].propagate(beamSource))
        beamSourceGood = np.logical_or(beamSourceGood, beamSource.state == 1)\
            if beamSourceGood is not None else beamSource.state == 1
        beamAnalyzer.append(beamLine.analyzerCrystals[n].reflect(beamSource))
        beamDetector.append(beamLine.detectors[n].expose(beamAnalyzer[n][0]))
        outDict.update({'beamAnalyzerGlobal'+str(n+1) : beamAnalyzer[n][0],
                        'beamAnalyzerLocal'+str(n+1) : beamAnalyzer[n][1],
                        'beamDetectors'+str(n+1) : beamDetector[n]})
        beamSource.state[:] = 1
    beamSource.state[:] = -100
    beamSource.state[beamSourceGood] = 1
    outDict.update({'beamSource': beamSource})

    beamLine.prepare_flow()
    return outDict

rrun.run_process = run_process


def main():
    beamLine = build_beamline()
    beamLine.glow()


if __name__ == '__main__':
    main()

