import chess
import numpy as np

def fen_to_tensor(fen: str) -> np.ndarray:
    """
    Converts a FEN string into an 837-element binary tensor for Neural Network input.
    - 768 elements for piece placements
    - 1 element for active color (turn)
    - 4 elements for castling rights
    - 64 elements for en passant target square
    """
    board = chess.Board(fen)
    
    # Initialize an empty array of 837 zeros
    tensor = np.zeros(837, dtype=np.float32)
    
    # 1. Fill the first 768 elements (The Board)
    piece_symbols = "PNBRQKpnbrqk"
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            piece_idx = piece_symbols.index(piece.symbol())
            tensor_idx = (piece_idx * 64) + square
            tensor[tensor_idx] = 1.0
            
    # 2. Fill the 768th element (Turn)
    tensor[768] = 1.0 if board.turn == chess.WHITE else 0.0
    
    # 3. Fill the 769-772 elements (Castling Rights)
    tensor[769] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    tensor[770] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    tensor[771] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    tensor[772] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    
    # 4. Fill the 773-836 elements (En Passant Target Square)
    if board.ep_square is not None:
        tensor[773 + board.ep_square] = 1.0
    
    # print(tensor)
        
    return tensor

def preprocess_labels(df):
    """
    Applies mate substitution, clipping, and normalization to the dataset labels.
    Expected input: A pandas DataFrame containing 'cp' and 'mate' columns.
    Returns: The DataFrame with a new 'label' column normalized to [-1.0, 1.0].
    """
    # 1. Handle forced mates: ±10000
    df['cp'] = np.where(df['mate'] > 0, 10000, df['cp'])
    df['cp'] = np.where(df['mate'] < 0, -10000, df['cp'])

    # 2. Clip all cp values to [-2000, +2000] to prevent extreme outliers
    df['cp'] = df['cp'].clip(lower=-2000, upper=2000)

    # 3. Normalise cp to [-1.0, +1.0] range before feeding into the network
    df['label'] = df['cp'] / 2000.0
    
    return df