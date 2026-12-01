from math import cos
from math import sin
from splib3.numerics import Vec3, Quat
from splib3.animation import AnimationManager
from modules.cloud import Cloud
from scipy.spatial import cKDTree  
from scipy.spatial.transform import Rotation as R, Slerp


import os
import Sofa
import numpy as np
path = os.path.dirname(os.path.abspath(__file__))+'/data/meshes/'
dirPath = os.path.dirname(os.path.abspath(__file__))+'/'


def effectorTarget(parentNode, position=[0., 0., 0]):
    target = parentNode.addChild('Target')
    target.addObject('EulerImplicitIntegrationScheme', firstOrder=True)
    target.addObject('CGLinearSolver')
    target.addObject('MechanicalObject', name='dofs', position=position, showObject=True, showObjectScale=8, drawMode=2, showColor=[1., 1., 1., 1.])
    target.addObject('UncoupledConstraintCorrection', defaultCompliance=1e-5)
    return target


class Trunk:
    """ This prefab is implementing a soft robot inspired by the elephant's trunk.
        The robot is entirely soft and actuated with 8 cables.

        The prefab is composed of:
        - a visual model
        - a collision model
        - a mechanical model for the deformable structure

        The prefab has the following parameters:
        - youngModulus
        - poissonRatio
        - totalMass

        Example of use in a Sofa scene:

        def createScene(root):
            ...
            trunk = Trunk(root)

            ## Direct access to the components
            trunk.displacements = [0., 0., 0., 0., 5., 0., 0., 0.]
    """

    def __init__(self, parentNode, youngModulus=450, poissonRatio=0.45, totalMass=0.042, inverseMode=False):

        self.inverseMode = inverseMode
        self.node = parentNode.addChild('Trunk')

        self.node.addObject('MeshVTKLoader', name='loader', filename=path+'trunk.vtk')
        self.node.addObject('MeshTopology', src='@loader', name='container')

        self.node.addObject('MechanicalObject', name='dofs', template='Vec3')
        self.node.addObject('UniformMass', totalMass=totalMass)
        self.node.addObject('TetrahedronFEMForceField', template='Vec3', name='FEM', method='large', poissonRatio=poissonRatio,  youngModulus=youngModulus)

        self.__addCables()

    def __addCables(self):
        length1 = 10.
        length2 = 2.
        lengthTrunk = 195.

        pullPoint = [[0., length1, 120], [-length1, 0., 120.], [0., -length1, 120.], [length1, 0., 120]]
        direction = Vec3(0., length2-length1, lengthTrunk)
        direction.normalize()

        nbCables = 4
        for i in range(0, nbCables):
            theta = 1.57*i
            q = Quat(0., 0., sin(theta/2.), cos(theta/2.))

            position = [[0., 0., 0.]]*10
            for k in range(0, 10, 2):
                v = Vec3(direction[0], direction[1]*17.5*(k/2)+length1, pullPoint[i][2] - (direction[2]*17.5*(k/2)+21))
                position[k] = v.rotateFromQuat(q)
                v = Vec3(direction[0], direction[1]*17.5*(k/2)+length1, pullPoint[i][2] - (direction[2]*17.5*(k/2)+27))
                position[k+1] = v.rotateFromQuat(q)

            cableL = self.node.addChild('cableL'+str(i))
            cableL.addObject('MechanicalObject', name='dofs',
                                position=pullPoint[i]+[pos.toList() for pos in position])
            cableL.addObject('CableConstraint' if not self.inverseMode else 'CableActuator', template='Vec3', name='cable',
                                hasPullPoint='0',
                                indices=list(range(0, 11)),
                                maxPositiveDisp='70',
                                maxDispVariation='1',
                                minForce=0)
            cableL.addObject('BarycentricMapping', name='mapping',  mapForces=False, mapMasses=False)

        for i in range(0, nbCables):
            theta = 1.57*i
            q = Quat(0., 0., sin(theta/2.), cos(theta/2.))

            position = [[0., 0., 0.]]*10
            for k in range(0, 9, 2):
                v = Vec3(direction[0], direction[1]*17.5*(k/2)+length1, pullPoint[i][2] - (direction[2]*17.5*(k/2)+21))
                position[k] = v.rotateFromQuat(q)
                v = Vec3(direction[0], direction[1]*17.5*(k/2)+length1, pullPoint[i][2] - (direction[2]*17.5*(k/2)+27))
                position[k+1] = v.rotateFromQuat(q)

            cableS = self.node.addChild('cableS'+str(i))
            cableS.addObject('MechanicalObject', name='dofs',
                                position=pullPoint[i]+[pos.toList() for pos in position])
            cableS.addObject('CableConstraint' if not self.inverseMode else 'CableActuator', template='Vec3', name='cable',
                                hasPullPoint='0',
                                indices=list(range(0, 10)),
                                maxPositiveDisp='40',
                                maxDispVariation='1',
                                minForce=0)
            cableS.addObject('BarycentricMapping', name='mapping',  mapForces=False, mapMasses=False)

    def addVisualModel(self, color=[1., 1., 1., 1.]):
        trunkVisu = self.node.addChild('VisualModel')
        trunkVisu.addObject('MeshSTLLoader', filename=path+'trunk.stl') 
        trunkVisu.addObject('OglModel', color=color)
        trunkVisu.addObject('BarycentricMapping')

    def addCollisionModel(self, selfCollision=False):
        trunkColli = self.node.addChild('CollisionModel')
        for i in range(2):
            part = trunkColli.addChild('Part'+str(i+1))
            part.addObject('MeshSTLLoader', name='loader', filename=path+'trunk_colli'+str(i+1)+'.stl')
            part.addObject('MeshTopology', src='@loader')
            part.addObject('MechanicalObject')
            part.addObject('TriangleCollisionModel', group=1 if not selfCollision else i)
            part.addObject('LineCollisionModel', group=1 if not selfCollision else i)
            part.addObject('PointCollisionModel', group=1 if not selfCollision else i)
            part.addObject('BarycentricMapping')

    def fixExtremity(self):
        self.node.addObject('BoxROI', name='boxROI', box=[[-20, -20, 100], [20, 20, 120]], drawBoxes=False)
        self.node.addObject('PartialFixedProjectiveConstraint', fixedDirections=[1, 1, 1], indices='@boxROI.indices')

    def addEffectors(self, target, position=[0., 0., 0.]):
        effectors = self.node.addChild('Effectors')
        effectors.addObject('MechanicalObject', position=position)
        effectors.addObject('PositionEffector', indices=list(range(len(position))), effectorGoal=target)
        effectors.addObject('BarycentricMapping', mapForces=False, mapMasses=False)

def quatFromNormals(n0, n, eps=1e-6):
    """Quaternions [qx, qy, qz, qw] (ordre SOFA) qui amènent n0 sur n.
       Accepte des vecteurs (3,) ou des tableaux (N, 3)."""
    single = np.ndim(n) == 1
    n0 = np.atleast_2d(np.asarray(n0, dtype=float))
    n = np.atleast_2d(np.asarray(n, dtype=float))

    # Normalisation ligne par ligne
    n0 = n0 / np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-12)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    d = np.einsum('ij,ij->i', n0, n)                  # produit scalaire par ligne
    q = np.hstack([np.cross(n0, n), (1. + d)[:, None]])

    # Normales opposées : 180° autour d'un axe orthogonal à n0
    opp = d < -1. + eps
    if np.any(opp):
        axis = np.cross(n0[opp], [1., 0., 0.])
        bad = np.linalg.norm(axis, axis=1) < eps     # n0 parallèle à x
        axis[bad] = np.cross(n0[opp][bad], [0., 1., 0.])
        q[opp] = np.hstack([axis, np.zeros((len(axis), 1))])

    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q[0] if single else q

def vertexNormals(pos, tris):
    """Normales par sommet = moyenne des normales des faces adjacentes
       (pondérée par l'aire)."""
    pos = np.asarray(pos, dtype=float)
    tris = np.asarray(tris, dtype=int)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)

    normals = np.zeros_like(pos)
    for k in range(3):
        np.add.at(normals, tris[:, k], fn)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

class SplatSections(Sofa.Core.Controller):
    """Skinning par sections le long de l'axe du trunk.
       Seuls les splats proches du trunk bougent ; le reste (support, décor) reste fixe."""

    def __init__(self, robot, cloud, nSections=30, axis=2,
                 radiusFactor=1.3, margin=5., *args, **kwargs):
        kwargs.setdefault('name', 'SplatSections')
        Sofa.Core.Controller.__init__(self, *args, **kwargs)
        self.robot, self.cloud = robot, cloud

        x0 = np.array(robot.dofs.position.value, dtype=float, copy=True)
        splats = np.array(cloud.container.positions.value, dtype=float, copy=True)
        n = len(splats)
        radial = [a for a in range(3) if a != axis]

        # --- Sections le long de l'axe ---
        zmin, zmax = x0[:, axis].min(), x0[:, axis].max()
        self.zc = np.linspace(zmin, zmax, nSections)
        dz = self.zc[1] - self.zc[0]

        self.groups = [np.where(np.abs(x0[:, axis] - z) <= dz)[0] for z in self.zc]
        for k, g in enumerate(self.groups):
            if len(g) < 4:
                raise RuntimeError(f"Section {k} : seulement {len(g)} nœuds, diminue nSections")
        self.c0 = np.array([x0[g].mean(0) for g in self.groups])
        self.P0 = [x0[g] - c for g, c in zip(self.groups, self.c0)]

        s = np.clip((splats[:, axis] - zmin) / dz, 0., nSections - 1 - 1e-9)
        i = np.floor(s).astype(int)
        t = (s - i)[:, None]

        # --- Sélection des splats du trunk ---
        axisCenter = x0[:, radial].mean(0)
        rMax = np.linalg.norm(x0[:, radial] - axisCenter, axis=1).max()
        center = (1. - t) * self.c0[i] + t * self.c0[i + 1]          # centre de l'axe à la hauteur du splat
        r = np.linalg.norm((splats - center)[:, radial], axis=1)
        z = splats[:, axis]
        self.moving = (r <= radiusFactor * rMax) & (z >= zmin - margin) & (z <= zmax + margin)

        Sofa.msg_info(self, f"{self.moving.sum()} / {n} splats rattachés au trunk "
                            f"(rayon max = {radiusFactor * rMax:.1f})")

        # Données réduites aux splats mobiles
        self.splats = splats[self.moving]
        self.i, self.t = i[self.moving], t[self.moving]

        # Repères de repos pour tous les splats (les fixes ne changeront jamais)
        self.rest = np.hstack([splats, np.tile([0., 0., 0., 1.], (n, 1))])

        self.addData(name='idx', type='vector<int>', value=list(range(n)),
                     help='Un repère par splat', group='Skinning')

    def sections(self):
        """Repère rigide (rotation, centre) de chaque section — Kabsch."""
        x = np.asarray(self.robot.dofs.position.value)
        Rs = np.empty((len(self.zc), 3, 3))
        cs = np.empty((len(self.zc), 3))
        for k, (g, P0) in enumerate(zip(self.groups, self.P0)):
            c = x[g].mean(0)
            U, _, Vt = np.linalg.svd(P0.T @ (x[g] - c))
            if np.linalg.det(Vt.T @ U.T) < 0:
                Vt[-1] *= -1
            Rs[k], cs[k] = Vt.T @ U.T, c
        return Rs, cs

    def frames(self):
        out = self.rest.copy()
        if not self.moving.any():
            return out

        Rs, cs = self.sections()
        i, j, t = self.i, self.i + 1, self.t

        pA = np.einsum('nab,nb->na', Rs[i], self.splats - self.c0[i]) + cs[i]
        pB = np.einsum('nab,nb->na', Rs[j], self.splats - self.c0[j]) + cs[j]
        pos = (1. - t) * pA + t * pB

        q = R.from_matrix(Rs).as_quat()
        qA, qB = q[i], q[j]
        sign = np.where(np.einsum('na,na->n', qA, qB) < 0, -1., 1.)[:, None]
        quat = (1. - t) * qA + t * sign * qB
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)

        out[self.moving, :3] = pos
        out[self.moving, 3:] = quat
        return out

    def onAnimateEndEvent(self, event):
        self.cloud.visual.frames.value = self.frames()

def createScene(rootNode):

    # Choose your resolution mode
    # 1- inverseMode=True, solve the inverse problem and control the end effectors
    # 2- inverseMode=False, solve the direct problem and set the cable displacements by hand
    inverseMode = True

    rootNode.addObject('RequiredPlugin', name='SoftRobots')
    rootNode.addObject('RequiredPlugin', name='SofaPython3')
    rootNode.addObject('RequiredPlugin', pluginName=[
                            "Sofa.Component.AnimationLoop",  # Needed to use components FreeMotionAnimationLoop
                            "Sofa.Component.Constraint.Lagrangian.Correction",  # Needed to use components GenericConstraintCorrection
                            "Sofa.Component.Constraint.Lagrangian.Solver",  # Needed to use components BlockGaussSeidelConstraintSolver
                            "Sofa.Component.Constraint.Projective",  # Needed to use components PartialFixedProjectiveConstraint
                            "Sofa.Component.Engine.Select",  # Needed to use components BoxROI
                            "Sofa.Component.IO.Mesh",  # Needed to use components MeshSTLLoader, MeshVTKLoader
                            "Sofa.Component.LinearSolver.Direct",  # Needed to use components SparseLDLSolver
                            "Sofa.Component.LinearSolver.Iterative",  # Needed to use components ShewchukPCGLinearSolver
                            "Sofa.Component.Mass",  # Needed to use components UniformMass
                            "Sofa.Component.IntegrationScheme.Backward",  # Needed to use components EulerImplicitIntegrationScheme
                            "Sofa.Component.SolidMechanics.FEM.Elastic",  # Needed to use components TetrahedronFEMForceField
                            "Sofa.Component.Topology.Container.Constant",  # Needed to use components MeshTopology
                            "Sofa.Component.Visual",  # Needed to use components VisualStyle
                            "Sofa.GL.Component.Rendering3D",  # Needed to use components OglModel
                            "Sofa.PointCloud"
                        ])
    AnimationManager(rootNode)
    rootNode.addObject("InteractiveCamera", name="camera")
    rootNode.addObject('DefaultVisualManagerLoop')
    rootNode.addObject('VisualStyle', displayFlags='showInteractionForceFields')
    rootNode.gravity = [0., -9810., 0.]

    rootNode.addObject('FreeMotionAnimationLoop')
    if inverseMode:
        # For inverse resolution, i.e control of effectors position
        rootNode.addObject('RequiredPlugin', name='SoftRobots.Inverse')
        rootNode.addObject('QPInverseProblemSolver', epsilon=1e-1)
    else:
        # For direct resolution, i.e direct control of the cable displacement
        rootNode.addObject('BlockGaussSeidelConstraintSolver', maxIterations=100, tolerance=1e-5)

    simulation = rootNode.addChild('Simulation')

    simulation.addObject('EulerImplicitIntegrationScheme', name='odesolver', firstOrder=False, rayleighMass=0.1, rayleighStiffness=0.1)
    simulation.addObject('SparseLDLSolver', name='precond')
    simulation.addObject('GenericConstraintCorrection')

    trunk = Trunk(simulation, inverseMode=inverseMode)
    trunk.addVisualModel(color=[1., 1., 1., 0.8])
    trunk.fixExtremity()

    if inverseMode:
        # For inverse resolution, set a constraint for the effector and a target
        target = effectorTarget(rootNode)
        trunk.addEffectors(target=target.dofs.getData('position').getLinkPath(), position=[[0., 0., 0.]])
    
    rootNode.addObject("PointCloudRenderer", name="renderer", camera=rootNode.camera.linkpath)    
    cloud = rootNode.addChild(Cloud("cloud", "splats/trompe_scale.ply"))
    rootNode.init()    
    ogl = simulation.Trunk.VisualModel.OglModel

    skin = rootNode.addObject(SplatSections(simulation.Trunk, cloud, nSections=30))
    rest = skin.frames()
    rootNode.cloud.visual.initFrames.value = rest
    rootNode.cloud.visual.frames.value = rest
    rootNode.cloud.visual.frameIndices.setParent(skin.idx)

    ogl.enable.value = False