import Sofa
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from urchin import URDF

from modules.spot.animation import LEGS, feetAt, keyframeTimes



JOINT_STIFFNESS = 3000
MAX_ANGLE_STEP = 0.06
BALANCE_STIFFNESS = 2000
URDF_FILE = "data/model.urdf"


def transform(origin, axis=None, angle=0.):
    T = np.array(origin, dtype=float)
    if axis is not None:
        Rq = np.eye(4)
        Rq[:3, :3] = R.from_rotvec(np.asarray(axis) * angle).as_matrix()
        T = T @ Rq
    return T


def loadGeometry(filename=URDF_FILE):
    urdf = URDF.load(filename, lazy_load_meshes=True)
    legs = {}
    for leg in LEGS:
        joints = [urdf.joint_map[leg + suffix] for suffix in (".hx", ".hy", ".kn")]
        footCollision = min(urdf.link_map[joints[-1].child].collisions, key=lambda c: c.origin[2, 3])
        legs[leg] = {"joints": [(j.origin, j.axis) for j in joints],
                     "foot": footCollision.origin[:3, 3],
                     "limits": ([j.limit.lower for j in joints], [j.limit.upper for j in joints])}
    footGeometry = footCollision.geometry
    footRadius = footGeometry.sphere.radius if footGeometry.sphere is not None else footGeometry.cylinder.radius

    body = urdf.link_map[urdf.joint_map[LEGS[0] + ".hx"].parent].collisions[0]
    length, width, height = body.geometry.box.size
    radius = height / 2
    xs = np.linspace(-(length / 2 - radius), length / 2 - radius, int(np.ceil((length - 2 * radius) / radius)) + 1)
    ys = [-(width / 2 - radius), width / 2 - radius] if width / 2 > radius else [0.]
    bodySpheres = [(body.origin @ [x, y, 0., 1.])[:3].tolist() for x in xs for y in ys]
    return {"legs": legs, "footRadius": footRadius, "bodySpheres": bodySpheres, "bodyRadius": radius}


GEOMETRY = loadGeometry()


def footPosition(leg, q):
    chain = GEOMETRY["legs"][leg]
    T = np.eye(4)
    for (origin, axis), angle in zip(chain["joints"], q):
        T = T @ transform(origin, axis, angle)
    return (T @ np.append(chain["foot"], 1.))[:3]


def legAngles(leg, foot, q0=(0., 0.9, -1.6)):
    lower, upper = GEOMETRY["legs"][leg]["limits"]
    q0 = np.clip(q0, np.array(lower) + 1e-6, np.array(upper) - 1e-6)
    return least_squares(lambda q: footPosition(leg, q) - foot, x0=q0, bounds=(lower, upper)).x


class GaitController(Sofa.Core.Controller):
    def __init__(self, robot, animations, offset, start="walk", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "GaitController"
        self.robot = robot
        self.animations = animations
        self.names = list(animations)
        self.index = self.names.index(start)
        self.offset = offset
        self.time = 0.
        self.angles = np.array(robot.dofs.position.value).reshape(4, 3)

    def onKeypressedEvent(self, event):
        self.index = (self.index + 1) % len(self.names)
        self.time = 0.
        print(f"{self.names[self.index]} animation")

    def onAnimateBeginEvent(self, event):
        anim = self.animations[self.names[self.index]]
        duration = anim["duration"]
        factor = (self.time % duration) / duration if duration else 0.
        self.time += self.robot.getRoot().dt.value

        feet = feetAt(anim, keyframeTimes(anim), factor) - self.offset
        for i, leg in enumerate(LEGS):
            wanted = legAngles(leg, feet[i], self.angles[i])
            self.angles[i] += np.clip(wanted - self.angles[i], -MAX_ANGLE_STEP, MAX_ANGLE_STEP)
        self.robot.dofs.rest_position = self.angles.reshape(-1, 1).tolist()


def addSpotPhysics(simulation, stand, offset):
    robot = simulation.SpotRobot.Robot
    rootJoint = simulation.SpotRobot.RootJoint
    joints = robot.Joints

    angles = np.array([legAngles(leg, foot - offset) for leg, foot in zip(LEGS, stand)]).reshape(-1, 1).tolist()
    robot.dofs.position = angles
    robot.dofs.rest_position = angles
    robot.addObject('RestShapeSpringsForceField', name="jointSprings", template="Vec1", stiffness=JOINT_STIFFNESS)

    freeFlyer = rootJoint.getObject("Free-Flyer")
    for data in (freeFlyer.position, freeFlyer.rest_position):
        with data.writeableArray() as w:
            w[0][:3] += offset

    for leg in LEGS:
        foot = joints.getChild(leg + ".kn").addChild("FootCollision")
        foot.addObject('MechanicalObject', template='Vec3', position=[GEOMETRY["legs"][leg]["foot"].tolist()])
        foot.addObject('SphereCollisionModel', radius=GEOMETRY["footRadius"])
        foot.addObject('RigidMapping')

    body = joints.root_joint.addChild("BodyCollision")
    body.addObject('MechanicalObject', template='Vec3', position=GEOMETRY["bodySpheres"])
    body.addObject('SphereCollisionModel', radius=GEOMETRY["bodyRadius"])
    body.addObject('RigidMapping')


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


