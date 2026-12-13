import torch
import torch.nn as nn

FEATURE_SIZE = 43
hidden_dims = [256, 256, 256]
activation = nn.ReLU()


class PacmanNetwork(nn.Module):
    """
    Your neural network architecture.
    """

    def __init__(self):
        super().__init__()
        # create input layer
        self.mlp = [nn.Linear(FEATURE_SIZE, hidden_dims[0]), activation]
        # create all hidden layers
        for i in range(len(hidden_dims) - 1):
            self.mlp += [nn.Linear(hidden_dims[i],
                                   hidden_dims[i + 1]), activation]

        # create output layer
        # we use a no activation function at the output
        head = [nn.Linear(hidden_dims[-1], 4)]

        # we pack the list of all the layers and activation in a sequential
        # network. Layers will be evaluated following the order in the list
        self.mlp = nn.Sequential(*(self.mlp + head))

        # we use a  cross-entropy loss as it is a problem between 4 choice :
        # NORTH, SOUTH, EST, WEST
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        # x is the feature tensor with the batch and we need to pass it into
        # the network
        return self.mlp(x)
