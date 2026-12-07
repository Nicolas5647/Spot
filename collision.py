from modules.common.header import addHeader, addSolvers
from modules.spot.spot import setupRobot
from modules.spot.collision import addSpotPhysics, addFloor, createPhantom, addPhantomDisplay, PhantomStepper


def createScene(rootnode):
    settings, modelling, simulation = addHeader(rootnode, inverse=False, withCollision=True, friction=0.8)
    rootnode.LocalMinDistance.alarmDistance = 0.1
    rootnode.LocalMinDistance.contactDistance = 0.005
    rootnode.LocalMinDistance.angleCone = 0.01

    addSolvers(simulation, rayleighMass=1, rayleighStiffness=0.01)
    rootnode.VisualStyle.displayFlags = ["showVisual", "showCollision"]

    robot, cloud = setupRobot(rootnode, simulation, position=[0, 0, 0.4, 0, 0, 0, 1])
    addSpotPhysics(simulation)

    phantomPosition = [0, 2, 0, 0, 0, 0, 1]
    phantom = createPhantom(rootnode.dt.value, phantomPosition, fixed=True)
    addPhantomDisplay(rootnode, phantom, phantomPosition)
    robot.dofs.rest_position.setParent(phantom.Simulation.Phantom.Robot.dofs.position)
    rootnode.addObject(PhantomStepper(phantom))

    addFloor(rootnode)
