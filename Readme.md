<div align="center">

<img src="https://img.shields.io/badge/AI-Hybrid%20Architecture-1A1A2E?style=for-the-badge&logo=brain&logoColor=C9A84C" />
<img src="https://img.shields.io/badge/PyTorch-6--Layer%20Neural%20Net-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
<img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Vanilla-JS%20Frontend-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" />

<br/><br/>

```
♔ ♕ ♖ ♗ ♘ ♙   HYBRID AI CHESS BOT   ♟ ♞ ♝ ♜ ♛ ♚
```

### *Classical Game Theory meets Deep Learning*

> A full-stack AI chess engine that fuses **Minimax Alpha-Beta Search** with a  
> **6-Layer PyTorch Neural Network** trained on tens of millions of Grandmaster games.

</div>

---

## 🧠 What Makes It "Hybrid"?

Most chess bots are either fully classical (brute-force tree search) or fully neural (pattern matching). This bot is neither — and both.

| Approach | Role | What It Does |
|---|---|---|
| ♟ **Minimax + Alpha-Beta** | *The Eyes* | Explicitly calculates future game timelines, guaranteeing zero tactical blunders |
| 🧠 **PyTorch Neural Net** | *The Brain* | Evaluates the abstract positional strength at the end of each timeline in centipawns |

The result: an AI that **never blunders tactically**, but also **understands positional chess** the way a trained Grandmaster does.

---

## ⚙️ Tech Stack

```
┌─────────────────────────────────────────────────────────────┐
│                      FRONTEND                               │
│   Vanilla HTML/JS  ·  chessboard.js  ·  chess.js           │
├─────────────────────────────────────────────────────────────┤
│                      BACKEND API                            │
│   Python  ·  FastAPI  ·  Pydantic  ·  CORS Middleware       │
├─────────────────────────────────────────────────────────────┤
│                    SEARCH ENGINE                            │
│   Minimax Algorithm  ·  Alpha-Beta Pruning  ·  python-chess │
├─────────────────────────────────────────────────────────────┤
│                   MACHINE LEARNING                          │
│   PyTorch  ·  6-Layer Feedforward NN  ·  837-element tensor │
└─────────────────────────────────────────────────────────────┘
```

> **Why Vanilla JS and not React?**  
> React 18 Strict Mode double-invokes effects, which caused rendering conflicts with the DOM-manipulating `chessboard.js` library. Vanilla JS eliminates this entirely.

---

## 🚀 Getting Started

### Prerequisites

- Python `3.10+`
- `pip` package manager
- A trained model file: `trained_model.pkl`

### Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/hybrid-ai-chess-bot.git
cd hybrid-ai-chess-bot
```

**2. Install Python dependencies**
```bash
pip install -r requirements.txt
```

**3. Place your trained model**
```bash
# Drop trained_model.pkl into the root directory
cp /path/to/trained_model.pkl .
```

**4. Start the backend server**
```bash
uvicorn main:app --reload
```

**5. Open the frontend**
```bash
# Simply open index.html in your browser
open index.html
```

The API will be live at `http://127.0.0.1:8000` and the chessboard will connect automatically.

---

## 🗂️ Project Structure

```
hybrid-ai-chess-bot/
│
├── main.py                  # FastAPI server — global model state & endpoints
├── chess_brain.py           # PyTorch ChessBrain (6-layer feedforward NN)
├── minimax_engine.py        # Minimax + Alpha-Beta search engine
├── preprocessing.py         # FEN → 837-element binary tensor pipeline
├── trained_model.pkl        # Pre-trained model weights (you provide this)
│
├── frontend/
│   ├── index.html           # Main UI
│   ├── style.css            # Board & layout styling
│   └── game.js              # Move handling, AI fetch, board animation
│
├── requirements.txt
└── README.md
```

---

## 🔬 How It Works — The Pipelines

### Pipeline A — FEN → 837-Element Tensor

Before evaluation, the board's FEN string is converted into a binary numeric representation:

| Tensor Range | Elements | Encodes |
|---|---|---|
| `0 – 767` | 768 | Piece placements (12 types × 64 squares) |
| `768` | 1 | Active turn (1 = White, 0 = Black) |
| `769 – 772` | 4 | Castling rights (K/Q for both sides) |
| `773 – 836` | 64 | En passant target squares |

Standard bots use 768 elements (pieces only). The extra 69 elements ensure the model is never "blind" to critical game rules.

---

### Pipeline B — ChessBrain (PyTorch Neural Network)

A 6-layer deep feedforward network trained on Grandmaster data:

```
Input (837) → 1024 → 768 → 512 → 384 → 256 → 128 → Output (1)
               ReLU    ReLU   ReLU   ReLU   ReLU   ReLU   Tanh
```

- **ReLU activations** allow the model to learn non-linear chess tactics
- **Tanh output** constrains the evaluation to `[-1.0, +1.0]` matching normalized training labels

---

### Pipeline C — Minimax + Alpha-Beta Pruning

The search engine explores future positions recursively:

1. **Terminal states** → Checkmate returns `±10000.0` (absolute override — ML never overrules a proven mate)
2. **Leaf nodes** → PyTorch evaluates the position
3. **Alpha-Beta pruning** → Cuts branches where `β ≤ α`, collapsing search from `O(b^d)` to ~`O(b^{d/2})`

---

### Pipeline D — FastAPI Global State

The model is loaded **once** at server startup into RAM and injected into the engine:

```python
brain = ChessBrain(...)
brain.load_state_dict(checkpoint['model_state_dict'])
chess_engine = MinimaxEngine(model_evaluator=brain)
```

This means every move request gets a millisecond response — not a disk load.

---

### Pipeline E — Vanilla JS Frontend

The frontend enforces move legality **locally** via `chess.js` before contacting the backend, saving bandwidth and keeping the UI snappy. The AI difficulty is controlled by setting depth dynamically:

| Depth | Difficulty |
|---|---|
| `1` | Novice |
| `2` | Beginner |
| `3` | Intermediate *(default)* |
| `4` | Advanced |

---

## 🔮 Future Roadmap

- [ ] **Cloud Deployment** — Dockerize the FastAPI backend for AWS Elastic Beanstalk or GCP Cloud Run
- [ ] **Transposition Tables** — Cache previously evaluated FEN positions to skip redundant NN inferences
- [ ] **Reinforcement Learning** — Swap supervised training for MCTS + AlphaZero-style self-play without touching the frontend or API

---

## 📡 API Reference

### `POST /get-best-move`

**Request body:**
```json
{
  "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
  "depth": 3
}
```

**Response:**
```json
{
  "status": "success",
  "best_move": "e7e5"
}
```

---

## 📄 License

This project is released under the MIT License. See `LICENSE` for details.

---

<div align="center">

♔ &nbsp; Built with classical AI rigor and deep learning intuition &nbsp; ♔

</div>