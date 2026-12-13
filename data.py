import pickle
import os
import torch
from torch.utils.data import Dataset
from collections import deque
from multiprocessing import Pool

from pacman_module.pacman import GameState

ACTIONS = ["North", "South", "East", "West"]
DIRECTIONS = {"North": (0, 1), "South": (0, -1),
              "East": (1, 0), "West": (-1, 0)}
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}
MAX_GHOSTS = 2 # Dans le fichier des data sur quoi on train il y a que 1 ou 2 ghost
SEARCH_DEPTH = 3  # profondeur du minimax
INF = float("inf")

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


def evaluate(state):
    """Score du jeu - distance BFS à la pastille la plus proche."""
    foods = state.getFood().asList()
    if not foods:
        return state.getScore()

    dist = bfs_distances(state.getWalls(), foods)

    return state.getScore() - dist[state.getPacmanPosition()]


def max_value(state, depth, alpha, beta):
    """MAX-VALUE : tour de Pacman (agent 0)."""
    if state.isWin() or state.isLose() or depth == 0:
        return evaluate(state)
    v = -INF
    for action in state.getLegalActions(0):
        if action == "Stop":
            continue
        child = state.generateSuccessor(0, action)
        v = max(v, min_value(child, 1, depth, alpha, beta))
        if v >= beta:           # if v >= beta then return v
            return v
        alpha = max(alpha, v)   # alpha <- MAX(alpha, v)
    return v


def min_value(state, ghost, depth, alpha, beta):
    """MIN-VALUE : tour du fantôme `ghost` (1 ou 2)."""
    if state.isWin() or state.isLose():
        return evaluate(state)
    v = INF
    for action in state.getLegalActions(ghost):
        if action == "Stop":
            continue
        child = state.generateSuccessor(ghost, action)
        if ghost == state.getNumAgents() - 1:
            v = min(v, max_value(child, depth - 1, alpha, beta))
            if v <= alpha:
                return v
            beta = min(beta, v)
        else:
            v = min(v, min_value(child, ghost + 1, depth, alpha, beta))
    return v


def minimax_values(state, depth):
    """Comme minimax_values, mais avec max_value / min_value."""
    legal = state.getLegalPacmanActions()
    values = []
    for action in ACTIONS:
        if action not in legal:
            values.append(None)
        else:
            child = state.generatePacmanSuccessor(action)
            values.append(min_value(child, 1, depth, -INF, INF))
    GameState.getAndResetExplored()
    return values


def minimax_features(state):
    """12 features tirées des valeurs minimax des 4 actions."""
    values = minimax_values(state, SEARCH_DEPTH)
    best = max(v for v in values if v is not None)

    features = []
    for v in values:
        if v is None:
            features += [-5.0, 0.0]
        else:
            features += [max((v - best) / 10, -5.0), float(v == best)]

    first = values.index(best)
    features += [float(i == first) for i in range(len(ACTIONS))]
    return features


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
                d = ghost_dist.get((px + dx, py + dy), max_dist)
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
            d = food_dist.get((px + dx, py + dy), max_dist)
            features.append(d / max_dist)  # distance BFS par direction (4)
        features.append(len(foods) / max_dist)  # nourriture restante (1)
    else:
        features += [1.0] * len(ACTIONS) + [0.0]
        
    features += minimax_features(state)

    return torch.tensor(features, dtype=torch.float32)  # tenseur de taille 31

def compute_features_as_list(state):
    """Calcule les features d'un état et les renvoie sous forme de liste.

    Cette fonction est exécutée par les processus parallèles. Elle doit
    être en dehors de la classe pour que Pool puisse l'envoyer aux autres
    processus.
    """
    features_tensor = state_to_tensor(state)
    features_list = features_tensor.tolist()
    return features_list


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

        # Si les features ont déjà été calculées, on les recharge
        cache = f"datasets/features_depth{SEARCH_DEPTH}.pt"
        if os.path.exists(cache):
            saved = torch.load(cache)
            self.inputs = saved["inputs"]
            self.actions = saved["actions"]
            self.layouts = saved["layouts"]
            return

        # On sépare les états et les actions de l'expert
        states = []
        expert_actions = []
        for s, a in data:
            states.append(s)
            expert_actions.append(a)

        # Calcul des features en parallèle
        #
        # Pool() lance un processus par cœur du processeur.
        # pool.map(f, liste) fait la même chose que
        #     [f(x) for x in liste]
        # mais en répartissant les éléments entre les processus.
        # chunksize=100 : chaque processus reçoit les états par paquets
        # de 100 (moins d'allers-retours entre processus).
        print(f"Calcul des features (profondeur {SEARCH_DEPTH})...")
        pool = Pool()
        all_features = pool.map(compute_features_as_list, states,
                                chunksize=100)
        pool.close()
        pool.join()

        # On reconvertit chaque liste en tensor
        self.inputs = []
        for features_list in all_features:
            self.inputs.append(torch.tensor(features_list,
                                            dtype=torch.float32))

        # Actions de l'expert et layouts (comme avant)
        self.actions = []
        self.layouts = []
        layout_ids = {}
        for s, a in zip(states, expert_actions):
            action_index = ACTION_TO_IDX[a]
            self.actions.append(torch.tensor(action_index,
                                             dtype=torch.long))
            walls = tuple(s.getWalls().asList())
            if walls not in layout_ids:
                layout_ids[walls] = len(layout_ids)
            self.layouts.append(layout_ids[walls])

        # On sauvegarde pour ne plus jamais recalculer
        torch.save({"inputs": self.inputs,
                    "actions": self.actions,
                    "layouts": self.layouts}, cache)
        print(f"Features sauvegardées dans {cache}")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.actions[idx]
