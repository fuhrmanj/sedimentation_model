import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import pandas as pd


def update_rcParams(**params):
    tex_fonts = {
        # Use LaTeX to write all text
        "text.usetex": True,
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": "medium",
        "axes.titlesize": "medium",
        "figure.labelsize": "medium",
        "figure.titlesize": "medium",
        # Make the legend/label fonts a little smaller
        "legend.fontsize": "medium",
        "legend.title_fontsize": "medium",
        "xtick.labelsize": "medium",
        "ytick.labelsize": "medium",
    }
    params.update(tex_fonts)
    plt.rcParams.update(params)


def plot_grid_with_indices(grid_x, grid_y):
    imax, jmax = grid_x.shape
    grid_i, grid_j = np.mgrid[0:imax, 0:jmax]
    # store data in DataFrame
    df = pd.DataFrame({'x': grid_x.ravel(), 'y': grid_y.ravel(), 'i': grid_i.ravel(), 'j': grid_j.ravel()})
    # Create a scatter plot which shows each grid point and displays its (i,j)-Index Information
    fig = px.scatter(df, x='x', y='y', hover_data={'x':True, 'y': True, 'i': True, 'j': True})
    # set x-y axis ratio to equal
    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1,
    )
    fig.show()
    return fig

# matplotlib version:
# def plot_grid_with_indices(grid_x, grid_y):
#     """
#     Plot a 2D grid with hover functionality to show node indices.
#
#     Parameters:
#     -----------
#     grid_x : numpy.ndarray
#         2D array of x-coordinates of grid nodes (shape: ny x nx)
#     grid_y : numpy.ndarray
#         2D array of y-coordinates of grid nodes (shape: ny x nx)
#     """
#     # Validate input shapes
#     assert grid_x.shape == grid_y.shape, "grid_x and grid_y must have the same shape"
#
#     # Create the figure and axis
#     fig, ax = plt.subplots(figsize=(10, 8))
#
#     # Plot grid nodes
#     scatter = ax.scatter(grid_x, grid_y, color='blue', s=50, zorder=2)
#
#     # Plot grid lines
#     for i in range(grid_x.shape[0]):
#         ax.plot(grid_x[i, :], grid_y[i, :], color='gray', linewidth=0.5, zorder=1)
#     for j in range(grid_x.shape[1]):
#         ax.plot(grid_x[:, j], grid_y[:, j], color='gray', linewidth=0.5, zorder=1)
#
#     # Annotation for displaying indices
#     annot = ax.annotate("", xy=(0, 0), xytext=(10, 10), textcoords="offset points",
#                         bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8),
#                         arrowprops=dict(arrowstyle="->"))
#     annot.set_visible(False)
#
#     def hover(event):
#         # Check if the event is within the axes
#         if event.inaxes == ax:
#             # Find the closest point to the cursor
#             cont, ind = scatter.contains(event)
#             if cont:
#                 # Get the index of the point
#                 i, j = np.unravel_index(ind['ind'][0], grid_x.shape)
#
#                 # Update annotation text
#                 annot.xy = (grid_x[i, j], grid_y[i, j])
#                 annot.set_text(f"Index: ({i}, {j})\n(x,y): ({grid_x[i, j]:.2f}, {grid_y[i, j]:.2f})")
#                 annot.set_visible(True)
#                 fig.canvas.draw_idle()
#             else:
#                 # Hide annotation if not hovering over a point
#                 annot.set_visible(False)
#                 fig.canvas.draw_idle()
#
#     # Connect the hover event
#     fig.canvas.mpl_connect("motion_notify_event", hover)
#
#     # Set labels and title
#     ax.set_xlabel('X coordinate')
#     ax.set_ylabel('Y coordinate')
#     ax.set_title('2D Grid with Node Indices')
#
#     # Adjust plot to show full grid
#     ax.set_aspect('equal')
#     plt.tight_layout()
#     plt.show()