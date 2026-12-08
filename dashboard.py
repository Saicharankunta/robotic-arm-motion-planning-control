"""dashboard.py - live joint-torque graph, drawn frame by frame while the robot moves.

The graph stays on screen after the motion ends. Click "Replay" (or press Enter in the
MuJoCo window) to clear it and run the pick-and-place again.
"""

import matplotlib.pyplot as plt
from matplotlib.widgets import Button

from config import IRB120_PARAMS

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']


class LiveTorquePlot:
    def __init__(self, plan, sim):
        self.t, self.tau = plan['t'], sim['tau']
        self.restart = False
        limit = max(IRB120_PARAMS['torque_limits'])
        plt.ion()
        self.fig, ax = plt.subplots(figsize=(8, 5.5))
        self.fig.subplots_adjust(bottom=0.2)
        self.fig.canvas.manager.set_window_title("Joint torques")
        ax.set_xlim(self.t[0], self.t[-1])
        ax.set_ylim(-1.1 * limit, 1.1 * limit)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Applied joint torque (Nm)")
        ax.grid(True, ls='--', alpha=0.4)
        for s in (-1, 1):
            ax.axhline(s * IRB120_PARAMS['torque_limits'][0], color='r', ls=':', lw=0.8)
        for p in plan['phases']:
            if p['payload']:
                ax.axvspan(p['t_start'], p['t_end'], color='orange', alpha=0.12)
        self.ax = ax
        self.lines = [ax.plot([], [], color=COLORS[j], lw=1.8, label=f"J{j + 1}")[0] for j in range(6)]
        ax.legend(ncol=6, loc='upper center', fontsize=8)
        self.cursor = ax.axvline(self.t[0], color='k', lw=0.8)

        self.button = Button(self.fig.add_axes([0.40, 0.04, 0.2, 0.08]), "Replay")
        self.button.on_clicked(lambda _: setattr(self, 'restart', True))
        plt.show(block=False)
        self.reset()

    def _animated(self, flag):
        for artist in (*self.lines, self.cursor):
            artist.set_animated(flag)

    def reset(self):
        """Clear the curves and prepare for a new run."""
        for line in self.lines:
            line.set_data([], [])
        self.cursor.set_xdata([self.t[0], self.t[0]])
        self._animated(True)                        # blitting: drawn only by update()
        self.fig.canvas.draw()
        self.background = self.fig.canvas.copy_from_bbox(self.ax.bbox)
        self.fig.canvas.flush_events()

    def update(self, k):
        for j, line in enumerate(self.lines):
            line.set_data(self.t[:k + 1], self.tau[:k + 1, j])
        self.cursor.set_xdata([self.t[k], self.t[k]])
        canvas = self.fig.canvas
        canvas.restore_region(self.background)
        for artist in (*self.lines, self.cursor):
            self.ax.draw_artist(artist)
        canvas.blit(self.ax.bbox)
        canvas.flush_events()

    def finish(self):
        """Motion done: draw the complete graph normally so it stays on screen."""
        for j, line in enumerate(self.lines):
            line.set_data(self.t, self.tau[:, j])
        self.cursor.set_xdata([self.t[-1], self.t[-1]])
        self._animated(False)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def idle(self):
        plt.pause(0.05)                             # keeps the Replay button responsive

    def take_restart(self):
        flag, self.restart = self.restart, False
        return flag
