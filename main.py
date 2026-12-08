import argparse

import numpy as np

from config import DEFAULT_PICK, DEFAULT_PLACE
from demo import run_pick_and_place_demo


def ask(prompt, default):

    s = input(f"{prompt} [default {' '.join(map(str, default))}]: ").strip()
    return np.array([float(v) for v in s.replace(',', ' ').split()]) if s else np.array(default, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pick', type=float, nargs=3)
    ap.add_argument('--place', type=float, nargs=3)
    
    ap.add_argument('--mass', type=float)
    ap.add_argument('--obstacle', type=float, nargs=4, metavar=('X', 'Y', 'Z', 'R'))
    ap.add_argument('--no-obstacle', action='store_true')
    a = ap.parse_args()

    pick = np.array(a.pick) if a.pick else ask("Pick position  x y z (m)", DEFAULT_PICK)
    place = np.array(a.place) if a.place else ask("Place position x y z (m)", DEFAULT_PLACE)
    mass = a.mass if a.mass is not None else float(input("Load mass (kg) [default 0.5]: ").strip() or 0.5)

    obstacle, radius = 'auto', 0.05
    if a.no_obstacle:
        obstacle = None
    elif a.obstacle:
        obstacle, radius = a.obstacle[:3], a.obstacle[3]
    run_pick_and_place_demo(pick, place, mass, obstacle, radius)


if __name__ == "__main__":
    main()
