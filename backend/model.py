import torch
import torch.nn as nn

class ChessBrain(nn.Module):
    """
    Dynamic Deep Feedforward Neural Network for evaluating chess positions.
    """
    def __init__(self, input_size=837, hidden_layers=[1024, 512, 256]):
        super(ChessBrain, self).__init__()
        
        layers = []
        current_dim = input_size
        
        # Dynamically construct the hidden layers based on your input
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim
            
        # Final output layer (1 scalar) and Tanh activation for [-1.0, 1.0] bounding
        layers.append(nn.Linear(current_dim, 1))
        layers.append(nn.Tanh())
        
        # Unpack the list of layers into a Sequential container
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

if __name__ == "__main__":
    # You can easily experiment by changing this list!
    model = ChessBrain(hidden_layers=[2048, 1024, 512, 128])
    
    # Calculate and print total parameters to see how heavy your model is
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(model)
    print(f"\nTotal Trainable Parameters: {total_params:,}")