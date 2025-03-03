from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from typing import TYPE_CHECKING
from lib.geometry import Plane, BoundingBox, isect_line_plane_3d

if TYPE_CHECKING:
    from lib.river import CurvedRiver

class DetectorPlane(Plane):
    def __init__(self, pos, normal, bounding_box:BoundingBox):
        super().__init__(pos, normal)
        self.bounding_box = bounding_box
        self._hits = []

    @classmethod
    def from_grid(cls, j:int, r: 'CurvedRiver', i:int=0):
        # calculate normal
        imax, _ = np.shape(r.grid_x)
        imax -= 1
        x1 = r.grid_x[i,j]
        x2 = r.grid_x[i+1,j] if i<imax else r.grid_x[i-1,j]
        y1 = r.grid_y[i,j]
        y2 = r.grid_y[i+1,j] if i<imax else r.grid_y[i-1,j]
        n = np.array([y2-y1, x1-x2, 0])
        n /= np.linalg.norm(n)
        # determine bounding box
        xmin, ymin = r.grid_x[0, j], r.grid_y[0, j]
        xmax, ymax = r.grid_x[imax, j], r.grid_y[imax, j]
        return cls(
            pos=(x1, y1, 0),
            normal=n,
            bounding_box=BoundingBox(xmin, xmax, ymin, ymax)
        )

    @property
    def hits(self):
        if len(self._hits) > 0:
            return np.vstack(self._hits)
        else:
            return None

    def measure(self, old_pos, new_pos):
        """
        :param old_pos: np.array of dim=(n, 3), with n: number of particles
        :param new_pos: np.array of dim=(n, 3), with n: number of particles
        """
        # filter for particles which trajectories intersect with the bounding box of the detector (for efficiency)
        b_isec_bb = np.logical_or(self.bounding_box.within(old_pos), self.bounding_box.within(new_pos))
        b_crosses_bb = np.logical_or(
            (old_pos[:,0] < self.bounding_box.xmin) & (new_pos[:,0] > self.bounding_box.xmax),
            (old_pos[:,1] < self.bounding_box.ymin) & (new_pos[:,1] > self.bounding_box.ymax),
            # ignore z
        )
        b_inspect = np.logical_or(b_isec_bb, b_crosses_bb)
        if any(b_inspect):
            # calculate intersection with detector plane
            intersection, factor, _ = isect_line_plane_3d(old_pos[b_inspect, :], new_pos[b_inspect,:], self)
            # only segments with a 0<=factor<=1 do intersect with the plane
            b_isec_plane = (factor > 0) & (factor <= 1)
            if any(b_isec_plane):
                self._hits.append(intersection[b_isec_plane])
            """
            idx = np.where(b_isec_bb)[0]
            try:
                for id in idx:
                    xi, yi, _ = old_pos[id,:]
                    xf, yf, _ = new_pos[id,:]
                    plt.plot((xi, xf), (yi,yf), 'r')
            except TypeError:
                xi, yi, _ = old_pos[idx,:]
                xf, yf, _ = new_pos[idx,:]
                plt.plot((xi, xf), (yi,yf), 'r')
            """

    def project_xy(self):
        if self.hits is None:
            return
        e_x = np.array([[1,0,0]])
        e_y = np.array([[0,1,0]])
        e_z = np.array([[0,0,1]])
        angle_n2x = np.arccos(np.vdot(self.n, e_x))
        angle_n2z = np.arccos(np.vdot(self.n, e_z))
        r1 = Rotation.from_rotvec(-angle_n2x * e_z)  # rot around e_z leaves angle_n2z untouched
        r2 = Rotation.from_rotvec(-angle_n2z * e_y)
        r3 = Rotation.from_rotvec(-np.pi/2*e_z)  # switches z->y and y->x
        hits = r3.apply(r2.apply(r1.apply(self.hits-self.pos)))
        # limits
        xmin, ymin, zmin = self.bounding_box.xmin, self.bounding_box.ymin, self.bounding_box.zmin
        xmax, ymax, zmax = self.bounding_box.xmax, self.bounding_box.ymax, self.bounding_box.zmax
        xyz_min = r3.apply(r2.apply(r1.apply(np.array([[xmin, ymin, zmin]]) - self.pos ))).flatten()
        xyz_max = r3.apply(r2.apply(r1.apply(np.array([[xmax, ymax, zmax]]) - self.pos ))).flatten()
        bb = BoundingBox(xyz_min[0], xyz_max[0], xyz_min[1], xyz_max[1], xyz_min[2], xyz_max[2])
        return hits, bb

    def plot(self, resolution=500, neighbours=64, b_scatter=False, fig=None, ax=None, **kwargs):
        """
        Source: https://stackoverflow.com/a/59920744
        """
        def data_coord2view_coord(p, resolution, pmin, pmax):
            dp = pmax - pmin
            dv = (p - pmin) / dp * resolution
            return dv

        def kNN2DDens(xv, yv, resolution, neighbours, dim=2):
            # Create the tree
            tree = cKDTree(np.array([xv, yv]).T)
            # Find the closest nnmax-1 neighbors (first entry is the point itself)
            grid = np.mgrid[0:resolution, 0:resolution].T.reshape(resolution ** 2, dim)
            dists = tree.query(grid, neighbours)
            # Inverse of the sum of distances to each grid point.
            inv_sum_dists = 1. / dists[0].sum(1)

            # Reshape
            im = inv_sum_dists.reshape(resolution, resolution)
            return im

        if self.hits is None:
            return
        data3d, bb = self.project_xy()
        xs, ys = data3d[:, 0], data3d[:, 1]

        extent = [bb.xmin, bb.xmax, bb.ymin, bb.ymax]
        xv = data_coord2view_coord(xs, resolution, extent[0], extent[1])
        yv = data_coord2view_coord(ys, resolution, extent[2], extent[3])
        im = kNN2DDens(xv, yv, resolution, neighbours)

        if fig is None or ax is None:
            fig, ax = plt.subplots()
        # ax.imshow(im, origin='lower', extent=extent, cmap=cm.Blues)
        # ax.imshow(im, origin='lower', extent=extent, cmap=cm.viridis, alpha=1)
        img = ax.imshow(im, origin='lower', extent=extent, **kwargs)
        # ax.imshow(im, origin='lower', extent=extent, cmap=cm.bwr, alpha=1)
        # ax.imshow(im, origin='lower', extent=extent, cmap=cm.coolwarm, alpha=1)
        # ax.imshow(im, origin='lower', extent=extent, cmap=cm.brg, alpha=1)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        if b_scatter:
            ax.plot(xs, ys, 'r.', markersize=1)
        ax.axis('auto')
        # plt.colorbar(img)
        # plt.show()
        return fig, ax, img
