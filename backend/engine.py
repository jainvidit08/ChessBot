import chess

class MinimaxEngine:
    def __init__(self, model_evaluator=None):
        # We will inject our PyTorch ChessBrain here in the next step
        self.evaluator = model_evaluator

    def _evaluate(self, board):
        # Placeholder static evaluator
        return 0.0

    def minimax_alpha_beta(self, board, depth, alpha, beta, is_maximizing):
        if depth == 0 or board.is_game_over():
            return self._evaluate(board)

        if is_maximizing:
            max_eval = -float('inf')
            for move in board.legal_moves:
                board.push(move)
                eval_score = self.minimax_alpha_beta(board, depth - 1, alpha, beta, False)
                board.pop()
                
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                
                # The Pruning Condition
                if beta <= alpha:
                    break 
            return max_eval
        else:
            min_eval = float('inf')
            for move in board.legal_moves:
                board.push(move)
                eval_score = self.minimax_alpha_beta(board, depth - 1, alpha, beta, True)
                board.pop()
                
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                
                # The Pruning Condition
                if beta <= alpha:
                    break 
            return min_eval

    def get_best_move(self, board, depth=3):
        """
        The entry point. We initialize Alpha as -inf and Beta as +inf.
        Notice we can now safely increase the default depth to 3!
        """
        best_move = None
        best_eval = -float('inf')
        alpha = -float('inf')
        beta = float('inf')

        # We are White (maximizing) at the root level
        for move in board.legal_moves:
            board.push(move)
            # Next turn is Black's (minimizing)
            eval_score = self.minimax_alpha_beta(board, depth - 1, alpha, beta, False)
            board.pop()

            if eval_score > best_eval:
                best_eval = eval_score
                best_move = move
            
            # Update alpha for the root node to help prune further branches
            alpha = max(alpha, eval_score)

        return best_move