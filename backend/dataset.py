import torch
from torch.utils.data import Dataset
import numpy as np

# Import our custom translation and math tools
from utils import fen_to_tensor, preprocess_labels

class ChessDataset(Dataset):
    """
    A PyTorch Dataset that takes a chunk of Parquet data, preprocesses the labels,
    and converts FEN strings to 837-element tensors on the fly.
    """
    def __init__(self, dataframe):
        # 1. Clean and normalize the evaluations using our utils function
        self.df = preprocess_labels(dataframe.copy())
        
        # 2. Extract to fast arrays for lightning-quick indexing during training
        self.fens = self.df['fen'].values
        self.labels = self.df['label'].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Fetch the raw string
        fen_string = self.fens[idx]
        
        # Translate it to our 837-element mathematical representation
        tensor_x = fen_to_tensor(fen_string)
        
        # Fetch the normalized [-1.0, 1.0] label
        label_y = self.labels[idx]
        
        # Return ready-to-train PyTorch tensors
        return torch.from_numpy(tensor_x), torch.tensor([label_y], dtype=torch.float32)