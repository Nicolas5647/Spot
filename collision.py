from modules.common.header import addHeader, addSolvers
from modules.spot.spot import setupRobot
from modules.spot.animation import loadAnimations, feetAt
from modules.spot.collision import addSpotPhysics, GaitController, addFloor
import numpy as np


def createScene(rootnode):
    settings, modelling, simulation = addHeader(rootnode, inverse=False, withCollision=True, friction=0.8)
    rootnode.LocalMinDistance.alarmDistance = 0.05
    rootnode.LocalMinDistance.contactDistance = 0.005
    rootnode.LocalMinDistance.angleCone = 0.01

    addSolvers(simulation, rayleighStiffness=0.01)
    rootnode.VisualStyle.displayFlags = ["showVisual"]

    robot, cloud = setupRobot(rootnode, simulation)
    animations = loadAnimations()
    stand = feetAt(animations["stand"], [0.], 0.)
    offset = np.array([stand[:, 0].mean(), 0., 0.])
    addSpotPhysics(simulation, stand, offset)
    rootnode.addObject(GaitController(robot, animations, offset, start="walk"))

    addFloor(rootnode)
