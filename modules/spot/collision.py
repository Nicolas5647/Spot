import Sofa
import Sofa.Simulation

from modules.common.header import addHeader, addSolvers
from modules.spot.animation import LEGS
from modules.spot.inverse import setupInverse, AnimationController
from modules.spot.spot import setupRobot
from splib3 import animation


JOINT_STIFFNESS = 3000
URDF_FILE = "data/model.urdf"

def addSpotPhysics(simulation, name="SpotRobot", massFactor=1, balanceStiffness=2000):
    spot = simulation.getChild(name)
    robot = spot.Robot
    rootJoint = spot.RootJoint
    joints = robot.Joints

    for node in joints.children:
        if node.name.value == "universe":
            continue
        for mass in node.objects:
            if mass.getClassName() == "UniformMass":
                mass.totalMass = mass.totalMass.value * massFactor

    robot.addObject('RestShapeSpringsForceField', name="jointSprings", template="Vec1", stiffness=JOINT_STIFFNESS)
    #rootJoint.addObject('RestShapeSpringsForceField', name="balance", template="Rigid3",
    #                        stiffness=[0], angularStiffness=[balanceStiffness])
    
    for leg in LEGS:
        foot = joints.getChild(leg + ".kn").addChild("FootCollision")
        foot.addObject('MechanicalObject', template='Vec3', position=[0, 0, -0.35], showObject=True, showObjectScale=0.1)
        foot.addObject('SphereCollisionModel', radius=0.05)
        foot.addObject('RigidMapping')

    body = joints.root_joint.addChild("BodyCollision")
    body.addObject('MechanicalObject', template='Vec3', position=[0, 0, 0], showObject=True, showObjectScale=0.1)
    body.addObject('SphereCollisionModel', radius=0.1)
    body.addObject('RigidMapping')


def createPhantom(dt, position=[0, 0, 0, 0, 0, 0, 1], fixed=False):
    phantom = Sofa.Core.Node("PhantomRoot")
    settings, modelling, simulation = addHeader(phantom, inverse=True)
    phantom.ConstraintSolver.epsilon = 1e-3
    phantom.dt = dt
    manager = animation.AnimationManager(phantom)
    phantom.addObject(manager)
    addSolvers(simulation, rayleighStiffness=0)
    setupRobot(phantom, simulation, position=position, name="Phantom", withCloud=False)
    target, goals = setupInverse(phantom, simulation, position=position, name="Phantom", fixed=fixed)
    phantom.addObject(AnimationController(target, goals, manager, fixed=fixed))
    Sofa.Simulation.init(phantom)
    return phantom


def addPhantomDisplay(rootnode, phantom, position=[0, 0, 0, 0, 0, 0, 1]):
    display = rootnode.addChild("PhantomDisplay")
    setupRobot(rootnode, display, position=position, name="Phantom", withCloud=False)
    source, copy = phantom.Simulation.Phantom, display.Phantom
    copy.Robot.dofs.position.setParent(source.Robot.dofs.position)
    copy.RootJoint.getObject("Free-Flyer").position.setParent(source.RootJoint.getObject("Free-Flyer").position)
    return copy

class PhantomStepper(Sofa.Core.Controller):
    def __init__(self, phantom, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "PhantomStepper"
        self.phantom = phantom

    def onKeypressedEvent(self, event):
        self.phantom.AnimationController.onKeypressedEvent(event)

    def onAnimateBeginEvent(self, event):
        Sofa.Simulation.animate(self.phantom, self.phantom.dt.value)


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


