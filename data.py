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

def safe_area(walls, start, blocked, ghost_dist):
    """Nombre de cases atteignables depuis start avant les fantômes."""
    inf = float("inf")
    if 1 >= ghost_dist.get(start, inf):
        return 0
    seen = {start: 1}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS.values():
            nxt = (x + dx, y + dy)
            if nxt in seen or nxt == blocked:
                continue
            if not (0 <= nxt[0] < walls.width
                    and 0 <= nxt[1] < walls.height):
                continue
            if walls[nxt[0]][nxt[1]]:
                continue
            t = seen[(x, y)] + 1
            if t < ghost_dist.get(nxt, inf):
                seen[nxt] = t
                queue.append(nxt)
    return len(seen)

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

    # Actions légales (4) + mur et nourriture dans chaque case voisine (8) -> total: 12
    for a in ACTIONS:
        dx, dy = DIRECTIONS[a]
        features.append(float(a in legal))
        features.append(float(walls[px + dx][py + dy]))
        features.append(float(food[px + dx][py + dy]))

    # Fantômes triés par distance : présence (1) + distance BFS vers la case
    # voisine dans chaque direction (4), pour 2 fantômes (10) -> total: 22
    max_dist = walls.width + walls.height
    ghosts = sorted(state.getGhostPositions(),
                    key=lambda g: abs(g[0] - px) + abs(g[1] - py))
    for i in range(MAX_GHOSTS):
        if i < len(ghosts):
            gx, gy = ghosts[i]
            ghost_dist = bfs_distances(walls, [(int(gx), int(gy))])
            features.append(1.0)  # présence (1)
            for a in ACTIONS:
                dx, dy = DIRECTIONS[a]
                nxt = (px + dx, py + dy)
                d = 0.0 if walls[nxt[0]][nxt[1]] else ghost_dist.get((px + dx, py + dy), max_dist)
                features.append(d / max_dist)  # distance BFS par direction (4)
        else:
            features += [0.0] + [1.0] * len(ACTIONS)

    # Espace de fuite : cases atteignables avant les fantômes, par action (4)
    ghost_cells = [(int(gx), int(gy)) for gx, gy in ghosts]
    ghost_all = bfs_distances(walls, ghost_cells)
    free_cells = width * height - len(walls.asList())
    for a in ACTIONS:
        dx, dy = DIRECTIONS[a]
        nxt = (px + dx, py + dy)
        if walls[nxt[0]][nxt[1]]:
            features.append(0.0)
        else:
            area = safe_area(walls, nxt, (px, py), ghost_all)
            features.append(area / free_cells)

    # Nourriture : distance BFS multi-source vers la nourriture la plus proche
    # dans chaque direction (4) + proportion de nourriture restante (1) -> total: 27
    foods = food.asList()
    if foods:
        food_dist = bfs_distances(walls, foods)
        for a in ACTIONS:
            dx, dy = DIRECTIONS[a]
            nxt = (px + dx, py + dy)
            d = 0.0 if walls[nxt[0]][nxt[1]] else food_dist.get((px + dx, py + dy), max_dist)
            features.append(d / max_dist)  # distance BFS par direction (4)
        features.append(len(foods) / (width + height))  # nourriture restante (1)
    else:
        features += [1.0] * len(ACTIONS) + [0.0]

    return torch.tensor(features, dtype=torch.float32)  # tenseur de taille 31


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
