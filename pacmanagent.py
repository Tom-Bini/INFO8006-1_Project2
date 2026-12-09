import torch

from pacman_module.game import Agent, Directions

from data import ACTIONS, state_to_tensor


class PacmanAgent(Agent):
    def __init__(self, model):
        """
        Initialize the neural network Pacman agent.

        Arguments:
            model: The trained neural network model.
        """
        super().__init__()

        self.model = model.eval()

    def get_action(self, state):
        """
        Return the action chosen by the neural network given the
        current state.

        Arguments:
            state: a GameState object
        """
        x = state_to_tensor(state).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(x).squeeze(0)

        legal = state.getLegalPacmanActions()


        for i in torch.argsort(logits, descending=True).tolist():
            if ACTIONS[i] in legal:
                return ACTIONS[i]

        
        return  Directions.STOP
