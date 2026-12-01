from modules.robot import SpotRobot
from modules.robotconfigurations import spot_ctrl_joint_infos as spotInitConfiguration
from modules.cloud import Cloud
from modules.miniskinning import SplatAssignment
from math import pi
try:
    import Sofa.ImGui as MyGui
except:
    MyGui = None
import numpy as np
import json
import os

FOLDER = "data/animation/reverse"
LEGS = ["fl", "fr", "hl", "hr"]


def LinearRamp(beginValue=0.0, endValue=1.0, scale=0.5):
    begin = np.asarray(beginValue, dtype=float)
    end = np.asarray(endValue, dtype=float)
    return (end - begin) * scale + begin


def findKeyframes(dt, factor):
    i = 0
    while i < len(dt) - 1 and dt[i + 1] <= factor:
        i += 1
    j = i + 1 if i < len(dt) - 1 else 0
    span = (dt[j] if j > i else 1.0) - dt[i]
    local = (factor - dt[i]) / span if span > 0 else 0.0
    return i, j, min(max(local, 0.0), 1.0)


def loadAnimations(folder=FOLDER):
    animations = {}
    for name in os.listdir(folder):
        with open(os.path.join(folder, name), "r", encoding="UTF-8") as file:
            animations[name[:-5]] = json.load(file)
    return animations


def keyframeTimes(anim):
    duration = anim["duration"]
    return [f["t"] / duration if duration != 0 else f["t"] for f in anim["frames"]]


def feetAt(anim, dt, factor):
    # Positions des pieds (fl, fr, hl, hr) dans le repère du root
    i, j, local = findKeyframes(dt, factor)
    return np.array([LinearRamp(anim["frames"][i][leg], anim["frames"][j][leg], local) for leg in LEGS])


def setupRobot(rootnode, simulation, position=[0, 0, 0, 0, 0, 0, 1], withConstraint=False):
    rootnode.addObject("InteractiveCamera", name="camera")
    rootnode.addObject("PointCloudRenderer", name="renderer", camera=rootnode.camera.linkpath)

    simulation.addChild(SpotRobot("data/model.urdf", freeFlyer=True))
    robot = simulation.SpotRobot.Robot
    robot.Joints.universe.activated = False
    jointNodes = [n for n in robot.Joints.children if n.name.value not in ("universe", "root_joint")]
    positions = np.copy(robot.dofs.position.value)
    constraints = addJointConstraint(robot, jointNodes, positions)

    zero = np.copy(robot.dofs.position.value)
    robot.dofs.position = positions.tolist()
    cloud = addCloud(rootnode, robot)
    robot.dofs.position = zero

    if not withConstraint:
        removeConstraint(robot, constraints)
    disableVisual(robot)

    freeFlyer = simulation.SpotRobot.RootJoint.getObject("Free-Flyer")
    freeFlyer.position = [position]
    freeFlyer.rest_position = [position]
    return robot, cloud


def addJointConstraint(robot, jointNodes, positions):
    constraints = []
    for i in range(len(positions)):
        jointName = jointNodes[i].name.value
        value = 0 if jointName not in spotInitConfiguration else spotInitConfiguration[jointName].pos_desired
        positions[i] = value
        joint = robot.addObject('JointConstraint', template='Vec1', name=jointName, index=i,
                                valueType="displacement", value=value)
        constraints.append(joint)
        if MyGui is not None:
            MyGui.MyRobotWindow.addSetting(jointName, joint.value, -pi, pi)
    return constraints


def removeConstraint(robot, constraints):
    for c in constraints:
        robot.removeObject(c)


def disableVisual(robot):
    for link in robot.Joints.children:
        if hasattr(link, 'Visual'):
            for vis in link.Visual.children:
                vis.visualModel.enable.value = False


def addCloud(rootnode, robot, filename="splats/spot_export.ply"):
    cloud = rootnode.addChild(Cloud("cloud", filename))
    rootnode.init()
    rootnode.addObject(SplatAssignment(robot, cloud))

    rootnode.cloud.visual.frames.setParent(robot.Joints.jointsDof.position)
    rootnode.cloud.visual.initFrames.value = robot.Joints.jointsDof.position.value
    rootnode.cloud.visual.frameIndices.setParent(rootnode.SplatAssignment.idx)
    return cloud
