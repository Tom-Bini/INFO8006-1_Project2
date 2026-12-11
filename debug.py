from collections import deque

import torch

from pacman_module.pacman import runGame
from pacman_module.ghostAgents import GreedyGhost, SmartyGhost

from architecture import PacmanNetwork
from data import ACTIONS, state_to_tensor
from pacmanagent import PacmanAgent


class DebugAgent(PacmanAgent):
    def __init__(self, model):
        super().__init__(model)
        self.history = deque(maxlen=60)

    def get_action(self, state):
        action = super().get_action(state)
        x = state_to_tensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1).squeeze(0)
        self.history.append((state.getPacmanPosition(),
                     state.getGhostPositions(),
                     action,
                     [round(p, 2) for p in probs.tolist()],
                     [round(v, 2) for v in x[0, 22:26].tolist()]))
        return action


model = PacmanNetwork()
model.load_state_dict(torch.load("pacman_model.pth", map_location="cpu"))
model.eval()

agent = DebugAgent(model)
score, _, _, _ = runGame(
    layout_name="test_layout",
    pacman=agent,
    ghosts=[SmartyGhost(1), GreedyGhost(2)],
    beliefstateagent=None,
    displayGraphics=False,
    expout=0.0,
    hiddenGhosts=False,
)

print("Score :", score)
print("Ordre des probabilités :", ACTIONS)
for step in agent.history:
    print(step)