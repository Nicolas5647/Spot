from modules.common.header import addHeader, addSolvers
from modules.spot.spot import setupRobot
from modules.spot.collision import addFloor, setupInverse
from modules.common.cloud import Cloud
from modules.spot.inverse import AnimationController
from splib3 import animation



def createScene(rootnode):
    settings, modelling, simulation = addHeader(rootnode, inverse=True, withCollision=True, friction=0.8)
    rootnode.LocalMinDistance.alarmDistance = 0.2
    rootnode.LocalMinDistance.contactDistance = 0.01
    rootnode.LocalMinDistance.angleCone = 0.01
    manager = animation.AnimationManager(rootnode)
    rootnode.addObject(manager)

    addSolvers(simulation, rayleighMass=1, rayleighStiffness=0.01)
    rootnode.VisualStyle.displayFlags = ["showVisual", "showCollision"]


    rootnode.addObject("InteractiveCamera", name="camera")
    rootnode.addObject("PointCloudRenderer", name="renderer", camera=rootnode.camera.linkpath)

    robot, cloud = setupRobot(rootnode, simulation, position=[0, 0, 0.4, 0, 0, 0, 1], withCollision=True)
    goals = setupInverse(rootnode, simulation)
    rootnode.addObject(AnimationController(None, goals, manager, fixed=True))

    addFloor(rootnode)
    #rootnode.addChild(Cloud("test", "splats/Industrial-style_room_with_various_equipment.ply", max_sh_degree=0))
