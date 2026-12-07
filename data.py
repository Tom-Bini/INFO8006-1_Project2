import pickle

import torch
from torch.utils.data import Dataset
from collections import deque

ACTIONS = ["North", "South", "East", "West"]
DIRECTIONS = {"North": (0, 1), "South": (0, -1),
              "East": (1, 0), "West": (-1, 0)}
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}
MAX_GHOSTS = 2 # Dans le fichier des data sur quoi on train il y a que 1 ou 2 ghost

def bfs_distances(walls, sources):
    """Distance (en cases, murs contournés) de chaque case à la source."""
    dist = {}
    queue = deque()
    for s in sources:
        dist[s] = 0
        queue.append(s)
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS.values():
            nxt = (x + dx, y + dy)
            if (0 <= nxt[0] < walls.width and 0 <= nxt[1] < walls.height
                    and not walls[nxt[0]][nxt[1]] and nxt not in dist):
                dist[nxt] = dist[(x, y)] + 1
                queue.append(nxt)
    return dist

def state_to_tensor(state):
    """
    Build the input of your network.
    We encourage you to do some clever feature engineering here!

    Returns:
        A tensor of features representing the state

    Arguments:
        state: a GameState object
    """

    walls = state.getWalls()
    food = state.getFood()
    width, height = walls.width, walls.height
    px, py = state.getPacmanPosition()
    legal = state.getLegalPacmanActions()

    features = []

    # Actions légales (4) + mur et nourriture dans chaque case voisine (8)
    for a in ACTIONS:
        dx, dy = DIRECTIONS[a]
        features.append(float(a in legal))
        features.append(float(walls[px + dx][py + dy]))
        features.append(float(food[px + dx][py + dy]))

    # Fantômes triés par distance : présence (1) + distance BFS vers la case
    # voisine dans chaque direction (4), pour 2 fantomes (10)
    max_dist = walls.width + walls.height
    ghosts = sorted(state.getGhostPositions(),
                    key=lambda g: abs(g[0] - px) + abs(g[1] - py))
    for i in range(MAX_GHOSTS):
        if i < len(ghosts):
            gx, gy = ghosts[i]
            ghost_dist = bfs_distances(walls, [(int(gx), int(gy))])
            features.append(1.0)  # presence
            for a in ACTIONS:
                dx, dy = DIRECTIONS[a]
                d = ghost_dist.get((px + dx, py + dy), max_dist)
                features.append(d / max_dist) # normalise pour garder l'input de l'ordre de 1
        else:
            features += [0.0] + [1.0] * len(ACTIONS)
    # Nourriture la plus proche : position normaliser (2)
    foods = food.asList()
    if foods:
        fx, fy = min(foods, key=lambda f: abs(f[0] - px) + abs(f[1] - py))
        features += [(fx - px) / width, (fy - py) / height]
    else:
        features += [0.0, 0.0]
    
    return torch.tensor(features, dtype=torch.float32) # tenseur de taille 24


class PacmanDataset(Dataset):
    def __init__(self, path):
        """
        Load and transform the pickled dataset into a format suitable
        for training your architecture.

        Arguments:
            path: The file path to the pickled dataset.
        """
        with open(path, "rb") as f:
            data = pickle.load(f)

        layout_ids = {}
        self.inputs = []
        self.actions = []
        self.layouts = []

        for s, a in data:
            x = state_to_tensor(s)
            self.inputs.append(x)
            self.actions.append(torch.tensor(ACTION_TO_IDX[a], dtype=torch.long))
            walls = tuple(s.getWalls().asList())
            self.layouts.append(layout_ids.setdefault(walls, len(layout_ids)))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.actions[idx]
