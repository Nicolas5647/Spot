import Sofa
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

IDENTITY = [0., 0., 0., 0., 0., 0., 1.]


class SplatAssignment(Sofa.Core.Controller):
    """Rattache chaque splat d'un Cloud à un repère du robot et met à jour les repères à chaque pas.

    frames      : Data des repères du robot (Rigid3 ou Vec3), ou fonction qui renvoie les repères.
    anchors     : fonction qui renvoie une liste de (sommets, triangles ou None, indice du repère) ;
                  chaque splat prend le repère de l'ancre la plus proche. Par défaut : les repères eux-mêmes.
    maxDistance : au-delà, le splat reste fixe.
    """

    def __init__(self, cloud, frames, anchors=None, maxDistance=None, *args, **kwargs):
        kwargs.setdefault('name', 'SplatAssignment')
        Sofa.Core.Controller.__init__(self, *args, **kwargs)
        self.cloud = cloud
        self.source = (frames, anchors, maxDistance)
        self.addData(name='idx', type='vector<int>', value=[0] * len(cloud.container.positions.value),
                     help='Indice du repère de chaque splat', group='Skinning')
        self.ready = False

    def currentFrames(self):
        frames, _, maxDistance = self.source
        f = np.asarray(frames.value if hasattr(frames, 'value') else frames(), dtype=float)
        if f.shape[1] == 3:
            f = np.hstack([f, np.tile(IDENTITY[3:], (len(f), 1))])
        if maxDistance is not None:
            f = np.vstack([f, IDENTITY])
        return f

    def closestAnchor(self, splats, frames):
        anchors = self.source[1]
        if anchors is None:
            dist, idx = cKDTree(frames[:, :3]).query(splats, k=1)
            return idx, dist

        anchors = anchors()
        if all(t is not None and len(t) for _, t, _ in anchors):
            scene = o3d.t.geometry.RaycastingScene()
            owner = {}
            for v, t, index in anchors:
                gid = scene.add_triangles(o3d.core.Tensor(np.asarray(v, dtype=np.float32)),
                                          o3d.core.Tensor(np.asarray(t, dtype=np.uint32)))
                owner[gid] = index
            res = scene.compute_closest_points(o3d.core.Tensor(splats.astype(np.float32)))
            lookup = np.zeros(max(owner) + 1, dtype=int)
            for gid, index in owner.items():
                lookup[gid] = index
            dist = np.linalg.norm(res['points'].numpy() - splats, axis=1)
            return lookup[res['geometry_ids'].numpy()], dist

        pts = np.vstack([np.asarray(v, dtype=float) for v, _, _ in anchors])
        owner = np.concatenate([[index] * len(v) for v, _, index in anchors])
        dist, nearest = cKDTree(pts).query(splats, k=1)
        return owner[nearest], dist

    def setup(self):
        if self.ready:
            return
        self.ready = True
        frames = self.currentFrames()
        splats = np.asarray(self.cloud.container.positions.value, dtype=float)
        idx, dist = self.closestAnchor(splats, frames)
        maxDistance = self.source[2]
        if maxDistance is not None:
            idx = np.where(dist > maxDistance, len(frames) - 1, idx)
            Sofa.msg_info(self, f"{(dist <= maxDistance).sum()} / {len(splats)} splats rattachés au robot")

        visual = self.cloud.visual
        visual.initFrames.value = frames
        visual.frames.value = frames
        with self.idx.writeableArray() as w:
            w[:] = idx
        visual.frameIndices.value = self.idx.value

    def onSimulationInitDoneEvent(self, event):
        self.setup()

    def onAnimateEndEvent(self, event):
        self.setup()
        self.cloud.visual.frames.value = self.currentFrames()
