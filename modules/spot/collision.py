import Sofa
import Sofa.Simulation

from modules.spot.inverse import *


JOINT_STIFFNESS = 1000
URDF_FILE = "data/model.urdf"


def setupInverse(rootnode, simulation, name="SpotRobot"):
    spot = simulation.getChild(name)
    robot = spot.Robot
    joints = robot.Joints

    addJointActuator(robot)
    addSliddingActuator(spot.RootJoint)
    robot.addObject('RestShapeSpringsForceField', name="jointSprings", template="Vec1", stiffness=JOINT_STIFFNESS)

    goals = addGoals(spot.RootJoint)
    addRootJointEffector(robot.Joints.root_joint, spot.RootJoint.getObject("Free-Flyer"))

    addEffector(robot, goals)
    return goals


def addFloor(rootnode, position=[0., 0., -0.45], rotation=[90., 0., 0.], scale=0.1):
    # Creating the floor object
    floor = rootnode.addChild("floor")

    floor.addObject('MechanicalObject', name="mstate", template="Rigid3", translation2=position, rotation2=rotation, showObjectScale=scale)
    floor.addObject('UniformMass', name="mass", totalMass=10)

    #### Collision subnode for the floor
    floorCollis = floor.addChild('collision')
    floorCollis.addObject('MeshOBJLoader', name="loader", filename="mesh/floor.obj", triangulate="true", scale=scale)
    floorCollis.addObject('MeshTopology', src="@loader")
    floorCollis.addObject('MechanicalObject')
    floorCollis.addObject('TriangleCollisionModel', moving=False, simulated=False)
    floorCollis.addObject('LineCollisionModel', moving=False, simulated=False)
    floorCollis.addObject('PointCollisionModel', moving=False, simulated=False)
    floorCollis.addObject('RigidMapping')

    #### Visualization subnode for the floor
    floorVisu = floor.addChild("VisualModel")
    floorVisu.loader = floorVisu.addObject('MeshOBJLoader', name="loader", filename="mesh/floor.obj")
    floorVisu.addObject('OglModel', name="model", src="@loader", scale3d=[scale]*3, color=[1., 1., 1.], updateNormals=False)
    floorVisu.addObject('RigidMapping')


