import chess
import torch
from utils import fen_to_tensor

class MinimaxEngine:
    def __init__(self, model_evaluator=None):
        # This is the PyTorch brain loaded from main.py
        self.model = model_evaluator

    def minimax(self, board, depth, alpha, beta, is_maximizing):
        # ─── 1. Check for Game Over or Max Depth ───
        if depth == 0 or board.is_game_over():
            if board.is_checkmate():
                # Absolute Override for forced checkmates
                return -10000.0 if board.turn else 10000.0
            
            # If the game is over but it is NOT a checkmate, it must be a draw.
            if board.is_game_over():
                return 0.0
            
            # ─── 2. Leaf Node: Query the PyTorch Brain ───
            if self.model is not None:
                fen = board.fen()
                
                # 1. Get the NumPy array from our translator
                numpy_array = fen_to_tensor(fen)
                
                # 2. Convert to PyTorch Tensor AND add the batch dimension
                tensor = torch.from_numpy(numpy_array).unsqueeze(0)
                
                with torch.no_grad():
                    # Get the centipawn evaluation score
                    score = self.model(tensor).item()
                return score
            
            return 0.0 # Fallback if no model is loaded

        # ─── 3. Recursive Tree Search with Alpha-Beta Pruning ───
        if is_maximizing:
            max_eval = -float('inf')
            for move in board.legal_moves:
                board.push(move)
                eval_score = self.minimax(board, depth - 1, alpha, beta, False)
                board.pop()
                
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break # Prune
            return max_eval
            
        else:
            min_eval = float('inf')
            for move in board.legal_moves:
                board.push(move)
                eval_score = self.minimax(board, depth - 1, alpha, beta, True)
                board.pop()
                
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break # Prune
            return min_eval

    def get_best_move(self, board, depth=3):
        best_move = None
        
        # ─── IF PLAYING AS WHITE (Seek the HIGHEST score) ───
        if board.turn == chess.WHITE:
            best_eval = -float('inf')
            for move in board.legal_moves:
                board.push(move)
                # Next turn is Black's (False)
                eval_score = self.minimax(board, depth - 1, -float('inf'), float('inf'), False)
                board.pop()
                
                if eval_score > best_eval:
                    best_eval = eval_score
                    best_move = move
                    
        # ─── IF PLAYING AS BLACK (Seek the LOWEST score) ───
        else:
            best_eval = float('inf')
            for move in board.legal_moves:
                board.push(move)
                # Next turn is White's (True)
                eval_score = self.minimax(board, depth - 1, -float('inf'), float('inf'), True)
                board.pop()
                
                if eval_score < best_eval:
                    best_eval = eval_score
                    best_move = move

        # Fallback just in case of an empty legal move edge case
        if best_move is None:
            best_move = list(board.legal_moves)[0]

        return best_move.uci()