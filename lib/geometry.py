import numpy as np


class Plane:
    def __init__(self, pos, normal):
        """
        Hesse-Normal Form
        :param pos: np.array, Stützpunkt, dim=(3,)
        :param normal: np.array, Normalvektor, dim=(3,)
        """
        pos = np.asarray(pos)
        normal = np.asarray(normal)
        if pos.shape == (3,):
            pos = pos[np.newaxis, :]
        if normal.shape == (3,):
            normal = normal[np.newaxis, :]
        self.pos = pos
        self.n = normal / np.linalg.norm(normal)


class LineSegment:
    def __init__(self, p0: np.array, p1: np.array):
        """
        :param p0: np.array, line start, dim=(3,)
        :param p1: np.array, line stop, dim=(3,)
        """
        self.p0 = p0
        self.p1 = p1


def isect_line_plane_3d(p0, p1, plane: Plane, epsilon=1e-6):
    """
    Compute intersections of multiple line segments with a plane.

    Parameters:
    -----------
    p0 : np.ndarray, shape (n, 3)
        Start points of line segments
    p1 : np.ndarray, shape (n, 3)
        End points of line segments
    plane : Plane
        Plane object with attributes 'n' (normal vector) and 'pos' (point on plane)
    epsilon : float, optional
        Tolerance for considering dot product close to zero

    Returns:
    --------
    tuple or None:
        - intersections : np.ndarray, shape (n, 3)
          Intersection points for each line segment
        - factors : np.ndarray, shape (n,)
          Parametric factors along each line segment where intersection occurs
        - mask : np.ndarray, shape (n,)
          Boolean mask indicating which line segments intersect the plane

    Taken from: https://stackoverflow.com/a/18543221 and vectorised for multiple line segments
    """
    if p1.shape == (3,):
        p1 = p1[np.newaxis, :]
    if p0.shape == (3,):
        p0 = p0[np.newaxis, :]
    # Compute line segment vectors
    u = p1 - p0
    # Compute dot product of plane normal with line segment vectors
    dot = np.sum(u*plane.n, axis=1)
    # Mask for valid intersections (where dot product is not close to zero)
    valid_mask = np.abs(dot) > epsilon
    # Compute w (vector from plane point to line start points)
    w = p0 - plane.pos
    # Compute intersection factors
    fac = np.zeros_like(dot)
    fac[valid_mask] = -np.sum(w[valid_mask]*plane.n, axis=1) / dot[valid_mask]
    # Compute intersection points
    intersections = p0.astype(float).copy()
    intersections[valid_mask] += u[valid_mask] * fac[valid_mask][:, np.newaxis]
    return intersections, fac, valid_mask


def line_intersection(l1_xi, l1_xf, l1_yi, l1_yf, l2_xi, l2_xf, l2_yi, l2_yf):
    """
    See https://stackoverflow.com/a/565282 and Obsidian notes from 2024-11-26 for explanation.
    p = (l1_xi, l1_yi)
    q = (l2_xi, l2_yi)
    r = (l1_xf, l1_yf) - (l1_xi, l1_yi) = (l1_xf-l1_xi, l1_yf-l1_yi)
    s = (l2_xf, l2_yf) - (l2_xi, l2_yi) = (l2_xf-l2_xi, l2_yf-l2_yi)
    Intersection = p+tr = q+us
    t = ((q-p) x s) / (r x s)
    u = ((q-p) x r / (r x s)
    If r x s = 0 and (q-p) x r = 0 -> co-linear. Maybe overlapping (ignored)
    If r x s = 0 abd (q-p) x r ≠ 0 -> parallel and not overlapping
    If r x s ≠ 0 -> lines intersect at p+tr.

    Note: 2D cross product: v x w = v_x * w_y - v_y * w_x
    """
    tol = 1e-6  # define tolerance for floating point
    # calc r x s
    rxs = (l1_xf-l1_xi) * (l2_yf-l2_yi) - (l1_yf-l1_yi) * (l2_xf-l2_xi)
    if abs(rxs) > tol:
        t = ((l2_xi-l1_xi) * (l2_yf-l2_yi) - (l2_yi-l1_yi) * (l2_xf-l2_xi)) / rxs
        u = ((l2_xi-l1_xi) * (l1_yf-l1_yi) - (l2_yi-l1_yi) * (l1_xf-l1_xi)) / rxs
        if t>=0 and t<=1 and u>=0 and u<=1:
            return (l1_xi+t*(l1_xf-l1_xi), l1_yi+t*(l1_yf-l1_yi))
        else:
            return (np.inf, np.inf)
    else:
        return (np.inf, np.inf)


class BoundingBox:
    def __init__(self, xmin, xmax, ymin, ymax, zmin=0, zmax=1):
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
        self.zmin = zmin
        self.zmax = zmax

    def __str__(self):
        return ", ".join(f"{attr}: {value:.2f}" for attr, value in self.__dict__.items())

    @classmethod
    def from_flow_solution(cls, flow_solution):
        return cls(
            np.min(flow_solution.grid_x),
            np.max(flow_solution.grid_x),
            np.min(flow_solution.grid_y),
            np.max(flow_solution.grid_y),
        )

    @property
    def length(self):
        return self.xmax - self.xmin

    @property
    def width(self):
        return self.ymax - self.ymin

    @property
    def height(self):
        return self.zmax - self.zmin

    def within(self, pos):
        """
        Check if positions are within the bounding box.

        :param pos: np.array, dim (n, 2) or (n, 3)
        :return: np.array of bool, indicating whether each position is within the box
        """
        # Ensure pos is a numpy array
        pos = np.asarray(pos)
        # Check for correct dimensionality
        if pos.ndim != 2 or pos.shape[1] not in (2, 3):
            raise ValueError("Input must be a 2D numpy array with 2 or 3 columns")
        # For 2D positions (x, y)
        if pos.shape[1] == 2:
            return np.logical_and.reduce([
                pos[:, 0] >= self.xmin,
                pos[:, 0] <= self.xmax,
                pos[:, 1] >= self.ymin,
                pos[:, 1] <= self.ymax
            ])
        # For 3D positions (x, y, z)
        return np.logical_and.reduce([
            pos[:, 0] >= self.xmin,
            pos[:, 0] <= self.xmax,
            pos[:, 1] >= self.ymin,
            pos[:, 1] <= self.ymax,
            pos[:, 2] >= self.zmin,
            pos[:, 2] <= self.zmax
        ])
