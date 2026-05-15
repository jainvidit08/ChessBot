import os
import torch
import chess
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model import ChessBrain
from engine import MinimaxEngine

# 1. Initialize the FastAPI application
app = FastAPI(title="Hybrid Chess AI API")

# Add CORS middleware to allow your React frontend to communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (good for local dev, restrict in production!)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Load the AI components globally so they stay in RAM
print("Booting up ChessBot...")

# Note: Adjust the layer sizes to match your current model.py!
brain = ChessBrain(input_size=837, hidden_layers=[1024 ,768 ,512 ,384 ,256 ,128]) 
checkpoint_path = "trained_model_test_1.pkl"

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
    brain.load_state_dict(checkpoint['model_state_dict'])
    print(f"Brain loaded successfully.")
else:
    print("Warning: No trained_model.pkl found. Brain is currently untrained.")

brain.eval()
chess_engine = MinimaxEngine(model_evaluator=brain)
print("Chess Engine is online and listening.")

# 3. Define the exact JSON schema expected from the React Frontend
class MoveRequest(BaseModel):
    fen: str
    depth: int = 3

# 4. Define our health-check endpoint
@app.get("/ping")
def ping_server():
    return {"status": "success", "message": "ChessBot Backend is online!"}

# 5. Define the core gameplay endpoint
@app.post("/get-best-move")
def get_best_move(request: MoveRequest):
    # Spin up the server-side board using the FEN string from React
    board = chess.Board(request.fen)
    
    # Check if the game is already over before asking the AI to think
    if board.is_game_over():
        return {"status": "game_over", "best_move": None}
    
    # THE WIRING: Hand the board to the Engine and let it search!
    best_move = chess_engine.get_best_move(board, depth=request.depth)
    
    if best_move:
        return {
            "status": "success",
            "best_move": best_move.uci()
        }
    
    return {"status": "error", "best_move": None}