"""Renders a motion as a stick figure video."""
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

COLORS = ('red', 'blue', 'black', 'red', 'blue')


def save_video(path, joints, info, title=''):
    """joints: (frames, joints, 3). info is an entry of DATASETS."""
    if not FFMpegWriter.isAvailable():
        print(f'Skipped {path}, because ffmpeg is not installed')
        return
    joints = np.array(joints, dtype=float)
    joints[..., 1] -= joints[..., 1].min()
    low, high = joints.min(axis=(0, 1)), joints.max(axis=(0, 1))
    path_xz = joints[:, 0, [0, 2]].copy()
    joints[..., [0, 2]] -= path_xz[:, None]  # the camera follows the root
    radius = info.plot_radius

    fig = plt.figure(figsize=(6, 6))
    fig.suptitle(textwrap.fill(title, 60), fontsize=12)
    ax = fig.add_axes([0, 0, 1, 0.92], projection='3d')
    ax.computed_zorder = False  # draw in order, so that the floor stays behind the body

    def draw(frame):
        ax.cla()
        ax.set_axis_off()
        ax.view_init(elev=120, azim=-90)
        ax.set_xlim(-radius / 2, radius / 2)
        ax.set_ylim(0, radius)
        ax.set_zlim(-radius / 2, radius / 2)
        x, z = path_xz[frame]
        floor = [(low[0] - x, 0, low[2] - z), (low[0] - x, 0, high[2] - z),
                 (high[0] - x, 0, high[2] - z), (high[0] - x, 0, low[2] - z)]
        ax.add_collection3d(Poly3DCollection([floor], facecolor=(0.5, 0.5, 0.5, 0.5)))
        trail = path_xz[:frame + 1] - path_xz[frame]
        ax.plot(trail[:, 0], np.zeros(len(trail)), trail[:, 1], linewidth=1, color='blue')
        for chain, color in zip(info.chains, COLORS):
            ax.plot(*joints[frame, list(chain)].T, linewidth=3, color=color)

    FuncAnimation(fig, draw, frames=len(joints)).save(path, writer=FFMpegWriter(fps=info.fps))
    plt.close(fig)
