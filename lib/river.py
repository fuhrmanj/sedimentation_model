from __future__ import annotations
import h5py
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import warnings
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import CloughTocher2DInterpolator
import plotly.graph_objects as go
from lib.particles import Particles
from lib.geometry import line_intersection, BoundingBox
from lib.plotting import plot_grid_with_indices
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from lib.detector import DetectorPlane

"""
Ideas for future improvements: 
- implement parallelization
- put calculations on gpu
- read out diffusion strength from iric flow sol
- optimize move function: only calc displacement for non sedimented particles: should be faster, because the velocity interpol is
 the most expensive step and reducing it to non sedimented particles reduces the number of interpolations
- 
"""


class FlowSolution:
    """
    Container for flow solution: provides velocity field.
    """
    def __init__(self, x, y, ux, uy, Dx=None, Dy=None):
        self.grid_x = x
        self.grid_y = y
        self.grid_ux = ux
        self.grid_uy = uy
        self.D_x = Dx
        self.D_y = Dy

        # interpolate velocity
        grid_nodes = np.column_stack((x.ravel(), y.ravel()))
        self.ux = CloughTocher2DInterpolator(grid_nodes, ux.ravel())
        self.uy = CloughTocher2DInterpolator(grid_nodes, uy.ravel())


    @classmethod
    def init_from_iric(cls, PATH2CGN):
        # import grid from iRIC case
        case_file = h5py.File(PATH2CGN)
        # read solution time values
        t_solutions = case_file['iRIC/BaseIterativeData/TimeValues/ data'][:]
        solcount = len(t_solutions)
        try:
            return cls(
                x=case_file['iRIC/iRICZone/GridCoordinates/CoordinateX/ data'][:],
                y=case_file['iRIC/iRICZone/GridCoordinates/CoordinateY/ data'][:],
                ux=case_file[f'iRIC/iRICZone/FlowSolution{solcount}/VelocityX/ data'][:],
                uy=case_file[f'iRIC/iRICZone/FlowSolution{solcount}/VelocityY/ data'][:],
            )
        except KeyError as error_msg:
            return case_file, error_msg

    @property
    def cell_centers(self):
        """
        :return: cell centers as meshgrid for x, y and z
        """
        def cs_mean(grid):
            return np.mean(sliding_window_view(grid, (2, 2)), axis=(2, 3))
        return np.column_stack((cs_mean(self.grid_x).ravel(), cs_mean(self.grid_y).ravel()))

    def u(self, coords):
        """
        :param coords: (n, 2)
        :return:
        """
        return np.sqrt(np.square(self.ux(coords)) + np.square(self.uy(coords)))  # velocity magnitude at grid points

    def plot_field(self, fig=None, ax=None, b_quiver=True, **kwargs):
        if fig is None or ax is None:
            fig, ax = plt.subplots(figsize=[16,10])
        ny, nx = self.grid_x.shape
        im = ax.pcolormesh(self.grid_x, self.grid_y, self.u(self.cell_centers).reshape((ny - 1, nx - 1)), **kwargs)  # velocity magnitude
        # plt.colorbar(im)
        if b_quiver:
            ax.quiver(self.grid_x, self.grid_y, self.grid_ux, self.grid_uy)  # velocity vector field
        ax.axis("equal")
        fig.tight_layout()
        ax.set_title("River Velocity Field and Magnitude.")
        return fig, ax, im

    def plot_grid(self):
        plot_grid_with_indices(self.grid_x, self.grid_y)



class Boundary:
    """Wrapper around numpy.interp"""
    def __init__(self, xp, yp, side: str):
        """
        xp: 1-D sequence of floats, The x-coordinates of the data points, must be increasing if argument period is not
         specified. Otherwise, xp is internally sorted after normalizing the periodic boundaries with xp = xp % period.
        yp: 1-D sequence of float or complex, The y-coordinates of the data points, same length as xp.
        side: 'left' or 'right', has impact on normal vector direction (always points inwards)
        """
        warnings.warn("Only holds for Sine-generated curves with a max direction angle less than 90 degrees.")
        if not np.all(np.diff(xp) > 0):
            raise ValueError("xp must be increasing!")
        self.xp = xp
        self.yp = yp
        self.side = side
        self._n = None

    @classmethod
    def from_FlowSolution(cls, fs: FlowSolution, side: str):
        """
        Extract xp and yp from grid data of a FlowSolution Object.
        :param fs: Object of type FlowSolution
        :param side: 'left' or 'right'
        :return: Boundary
        """
        if side == 'left':
            return cls(fs.grid_x[-1, :], fs.grid_y[-1, :], side='left')
        if side == 'right':
            return cls(fs.grid_x[0, :], fs.grid_y[0, :], side='right')

    def _left_neighbour_(self, x):
        """
        :param x: float or array
        :return: int or array of ints
        """
        return np.searchsorted(self.xp, x, side='right') - 1  # right: a[i-1] <= v < a[i]

    def y(self, x):
        return np.interp(x, self.xp, self.yp)

    def nn(self, x):
        """Nearest neighbor
        :returns (x_k, x_k+1), (y_k, y_k+1), (k, k+1)
        """
        nn_idx = self._left_neighbour_(x)
        return (self.xp[nn_idx], self.xp[nn_idx+1]), (self.yp[nn_idx], self.yp[nn_idx+1]), (nn_idx, nn_idx+1)

    def normal(self, x):
        """Calc from (-y_k+1-y_k, x_k+1-x_k) for all k using np.diff(self.xp) and np.diff(yp) and use peacewise interpol"""
        if self._n is None:
            # calc the normals n_k = (y_k+1-y_k, -x_k+1+x_k)
            if self.side == 'left':
                self._n = np.column_stack((np.diff(self.yp), -np.diff(self.xp)))
            if self.side == 'right':
                self._n = np.column_stack((-np.diff(self.yp), np.diff(self.xp)))
            self._n /= np.linalg.norm(self._n, axis=1)[:, np.newaxis]
        node_idx = self._left_neighbour_(x)
        return self._n[node_idx, :]

    # ToDo: vectorise intersection if possible
    def intersection(self, xi, xf, yi, yf):
        """Intersection with line segment from A=(xi, yi) to B=(x_f, yf)."""
        # first determine boundary segments in question
        k_min = self._left_neighbour_(min(xi, xf))
        k_max = min(self._left_neighbour_(max(xi, xf)) + 1, len(self.xp)-1)
        segments = [(self.xp[k], self.xp[k+1], self.yp[k], self.yp[k+1]) for k in range(k_min, k_max)]  # include k_max
        for x0, x1, y0, y1 in segments:
            sx, sy = line_intersection(xi, xf, yi, yf, x0, x1, y0, y1)
            if sx < np.inf and sy < np.inf:
                # check that (sx, sy) -> (xf, yf) points outwards (see Obsidian notes from 2024-12-02)
                nx, ny = self.normal(sx)  # get normal at sx
                proj = (xf-sx) * nx + (yf-sy) * ny  # projection of (sx,sy) -> (xf, yf) on normal
                if proj < 0:  # points outwards -> reflection point
                    return sx, sy

    def in_domain(self, x, y):
        if self.side == 'right':
            return y >= self.y(x)
        if self.side == 'left':
            return y <= self.y(x)

    def apply_bc(self, xi, xf, yi, yf):
        """Particles get reflected at boundary"""
        while not self.in_domain(xf, yf):
            # get intersection
            try:
                xi, yi = self.intersection(xi, xf, yi, yf)
            except TypeError:
                # xi, yi = self.intersection(xi, xf, yi, yf)
                return xi, yi  # don't move particle
            # normal vector at intersection
            nx, ny = self.normal(xi)
            # reflection
            projection = abs(nx * (xf - xi) + ny * (yf - yi))
            xf = xf + 2 * projection * nx
            yf = yf + 2 * projection * ny
        return xf, yf


class CurvedRiver(FlowSolution):
    def __init__(self, x, y, ux, uy, Dx=None, Dy=None, rng=None):
        super().__init__(x, y, ux, uy, Dx, Dy)
        # initialise boundaries
        self.left_boundary = Boundary.from_FlowSolution(self, 'left')
        self.right_boundary = Boundary.from_FlowSolution(self, 'right')
        self.bounding_box = BoundingBox.from_flow_solution(self)
        # initialise particles
        self.particles = Particles(
            xpos=np.zeros(1_000_000),
            ypos=np.zeros(1_000_000),
            zpos=np.ones(1_000_000),
            epot=np.zeros(1_000_000),
            b_sed=np.zeros(1_000_000, dtype=bool),
            size=np.ones(1_000_000),
            capacity=1_000_000,
            n=0
        )
        self.particle_history = []
        self.times = []
        # Lane & Prandle
        self.Kz = 0.01  # diffusion constant in z
        self.Kxy = 0.01  # diffusion constant in xy
        self.gamma = 1  # erosion factor
        self.w_s = -0.01  # fall velocity
        self.bed_friction = 0.0158*abs(self.w_s)**(1/4)  # see Lane & Prandle Table 3
        # random numbers
        self.rng = rng if rng else np.random.default_rng()
        # detectors
        self.detectors = []

    def erosion_potential(self, coords) -> np.array:
        """See Lane & Prandle eq (2)"""
        return self.gamma * self.bed_friction * (self.u(coords) ** 2 + self.w_s ** 2)  # rho = 1

    def move_particles(self, delta_t: float, dt=0.1):
        current_time = 0
        n_p = self.particles.n_p  # number of particles
        diff_len_z = np.sqrt(2 * self.Kz * dt)
        diff_len_xy = np.sqrt(2 * self.Kxy * dt)
        # advance time
        while current_time < delta_t:
            # get current xy pos
            pos_xy = np.column_stack((self.particles.xpos, self.particles.ypos))
            if len(self.detectors) > 0:
                pos_z = self.particles.zpos.copy()
            # update erosion potential of sediment particles
            self.particles.epot += self.erosion_potential(pos_xy) * self.particles.b_sed.astype(float) * dt
            # activate particles with erosion potentials higher than their mass
            activation_mask = self.particles.epot > self.particles.mass
            if any(activation_mask):
                self.particles.b_sed[activation_mask] = False
                # self.particles.epot[activation_mask] -= self.particles.mass[activation_mask]  # reset erosion pot
                self.particles.epot[activation_mask] = 0
                self.particles.zpos[activation_mask] = np.abs(
                    self.rng.normal(loc=0, scale=1, size=(activation_mask.sum(),))
                ) * diff_len_z

            # particle movement by advection; velocity is only in x direction
            advection_xy = np.column_stack((self.ux(pos_xy), self.uy(pos_xy))) * dt  # Fixme: if pos_xy is outside of self.ux's Definitionsbereich, dann wird nan returned
            advection_z = self.w_s * dt

            # turbulent diffusion displacement
            diffusion_xy = self.rng.normal(loc=0, scale=1, size=(n_p, 2)) * diff_len_xy
            diffusion_z = self.rng.normal(loc=0, scale=1, size=(n_p,)) * diff_len_z

            # calculate new xy position
            move_factor = (~self.particles.b_sed).astype(float)
            new_pos_xy = pos_xy + (advection_xy + diffusion_xy) * move_factor[:, np.newaxis]
            # apply boundary conditions
            # check left boundary
            b_out_of_bounds = (new_pos_xy[:, 1] - self.left_boundary.y(new_pos_xy[:, 0])) > 0  # particles above left side
            for idx in np.where(b_out_of_bounds)[0]:
                new_pos_xy[idx, 0], new_pos_xy[idx, 1] = self.left_boundary.apply_bc(pos_xy[idx, 0], new_pos_xy[idx, 0], pos_xy[idx, 1], new_pos_xy[idx, 1])
            """
            For debugging:
            xi, yi = pos_xy[999,:]
            xf, yf = new_pos_xy[999,:]
            self.plot(b_quiver=False)
            plt.plot((xi,xf),(yi,yf))
            """
            # check right boundary
            b_out_of_bounds = (new_pos_xy[:, 1] - self.right_boundary.y(new_pos_xy[:, 0])) < 0  # particles above left side
            for idx in np.where(b_out_of_bounds)[0]:
                new_pos_xy[idx, 0], new_pos_xy[idx, 1] = self.right_boundary.apply_bc(pos_xy[idx, 0], new_pos_xy[idx, 0], pos_xy[idx, 1], new_pos_xy[idx, 1])
            # update position
            self.particles.xpos = new_pos_xy[:, 0]
            self.particles.ypos = new_pos_xy[:, 1]

            # now calculate z update
            # split advection and diffusion for z component
            self.particles.zpos += advection_z * move_factor
            # particles below 0 settle:
            below_zero = self.particles.zpos < 0
            self.particles.b_sed[below_zero] = True
            self.particles.zpos[below_zero] = 0
            # now apply diffusion for z with elastic scattering
            move_factor = (~self.particles.b_sed).astype(float)
            self.particles.zpos += diffusion_z * move_factor
            # apply elastic scattering
            np.abs(self.particles.zpos, out=self.particles.zpos)  # elastic scattering at z=0
            out_of_bounds = self.particles.zpos > 1
            self.particles.zpos[out_of_bounds] = 2 - self.particles.zpos[out_of_bounds]

            # detector
            for detector in self.detectors:
                detector.measure(
                    old_pos=np.column_stack((pos_xy, pos_z)),
                    new_pos=np.column_stack((self.particles.xpos, self.particles.ypos, self.particles.zpos))
                )

            # update current time and pos
            current_time += dt

    def inflow(self, size=1, n=1, xpos=0, ypos=0, zpos=1):
        """
        Inflow from bridge over river.
        Each time the function is called, n particles of size=size flow in at (x=0, y=uniformly distributed, z=1).
        """
        self.particles.n_p += n
        self.particles.size[-n:] = size
        self.particles.xpos[-n:] = xpos
        self.particles.ypos[-n:] = ypos
        self.particles.zpos[-n:] = zpos

    def capture(self, time=None):
        self.particle_history.append(self.particles.copy())
        if time is not None:
            self.times.append(time)

    def remove_out_of_bounds(self, xlim=None):
        xlim = xlim if xlim else self.bounding_box.xmax
        b_out_of_bounds = self.particles.xpos > xlim
        if np.sum(b_out_of_bounds) > 0:
            self.particles.remove(b_out_of_bounds)

    def advance(self, n_times, delta_t=0.1, **kwargs):
        b_verbose = kwargs.pop('b_verbose', True)
        for idx in range(n_times):
            # move particles
            self.move_particles(delta_t)  # / 10)
            # particle inflow
            self.inflow(**kwargs)
            # remove particles out of bound to speed up computation
            if idx % 100 == 0:
                self.capture(time=idx * delta_t)
                self.remove_out_of_bounds()
                if b_verbose:
                    print(idx)

    def add_detector(self, *detectors:DetectorPlane):
        self.detectors.extend(detectors)

    def plot_particles(self, domain='all', idx=-1, plane='xy&xz'):
        """
        Plot particles in specified planes.

        :param domain: 'all', 'water', or 'sediment'
        :param idx: index of particle history to plot (-1 for latest)
        :param plane: 'xy', 'xz', or 'xy&xz' (default)
        :return: (fig, axes)
        """
        from IPython.display import display

        plane = plane.lower()
        plot_xy = 'xy' in plane
        plot_xz = 'xz' in plane

        if not (plot_xy or plot_xz):
            raise ValueError("At least one plane (xy or xz) must be selected")

        # --- Create figure & axes deterministically ---
        if plot_xy and plot_xz:
            fig, axarr = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
            axes = [axarr[0], axarr[1]]
        else:
            fig, ax = plt.subplots(1, 1, figsize=(20, 5))
            axes = [ax, None] if plot_xy else [None, ax]

        # --- Prepare particle data ---
        ph = self.particle_history[idx]
        b_sed = ph.b_sed
        x = ph.xpos
        y = ph.ypos
        z = ph.zpos

        # --- XY plane ---
        if axes[0] is not None:
            ax = axes[0]

            self.plot_field(fig=fig, ax=ax, b_quiver=False)

            if domain in ('all', 'water'):
                ax.plot(x[~b_sed], y[~b_sed], 'o',
                        color='blue', markersize=3, label='water')
            if domain in ('all', 'sediment'):
                ax.plot(x[b_sed], y[b_sed], 'x',
                        color='red', markersize=1, label='sediment')

            margin = min(self.bounding_box.width,
                         self.bounding_box.length) / 10
            ax.set_xlim(self.bounding_box.xmin - margin,
                        self.bounding_box.xmax + margin)
            ax.set_ylim(self.bounding_box.ymin - margin,
                        self.bounding_box.ymax + margin)

            ax.set_xlabel('x-direction')
            ax.set_ylabel('y-direction')
            ax.set_title('XY Plane')
            ax.legend()

        # --- XZ plane ---
        if axes[1] is not None:
            ax = axes[1]

            if domain in ('all', 'water'):
                ax.plot(x[~b_sed], z[~b_sed], 'o',
                        color='blue', markersize=3, label='water')
            if domain in ('all', 'sediment'):
                ax.plot(x[b_sed], z[b_sed], 'x',
                        color='red', markersize=1, label='sediment')

            margin = self.bounding_box.height
            ax.set_xlim(self.bounding_box.xmin - margin,
                        self.bounding_box.xmax + margin)
            ax.set_ylim(self.bounding_box.zmin - margin,
                        self.bounding_box.zmax + margin)

            ax.set_xlabel('x-direction')
            ax.set_ylabel('z-direction')
            ax.set_title('XZ Plane')
            ax.legend()

        fig.tight_layout()
        return fig, axes

    def animate(self, margin=0.1, asgif=False, **kwargs):
        fig, ax = plt.subplots()
        ax.set_xlim(self.bounding_box.xmin - margin, self.bounding_box.xmax + margin)
        ax.set_ylim(self.bounding_box.ymin-margin, self.bounding_box.ymax + margin)
        xy_blue, = ax.plot([], [], 'o', color='blue', markersize=1)
        xy_red, = ax.plot([], [], 'x', color='red', markersize=1)
        # Text annotation for frame number
        frame_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)

        def frame(i):
            x, y = self.particle_history[i].xpos, self.particle_history[i].ypos
            b_sed = self.particle_history[i].b_sed
            xblue, yblue = x[~b_sed], y[~b_sed]
            xred, yred = x[b_sed], y[b_sed]
            xy_blue.set_data(xblue, yblue)
            xy_red.set_data(xred, yred)
            # Update frame text
            frame_text.set_text('Frame: {}'.format(i))
            return xy_blue, xy_red, frame_text

        self.plot_field(fig, ax, b_quiver=False)
        ani = FuncAnimation(fig, frame, frames=len(self.particle_history), blit=True)
        fig.tight_layout()
        if asgif:
            # Save as GIF
            fps = kwargs.pop('fps', 1)
            ani.save('river_animation.gif', writer='pillow', fps=fps)
            plt.close()
            from IPython.display import Image as IPImage
            return IPImage('river_animation.gif')
        else:
            return ani
