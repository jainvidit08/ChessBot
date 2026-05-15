import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pyarrow.parquet as pq

from model import ChessBrain
from dataset import ChessDataset

CHECKPOINT_PATH = "trained_model_test_1.pkl"

def validate_model(validation_file_path):
    print(f"\n--- Starting Final Exam: Validating on {validation_file_path} ---")
    
    # 1. Initialize the blank brain architecture
    model = ChessBrain(input_size=837, hidden_layers=[1024 ,768 ,512 ,384 ,256 ,128])
    
    # 2. Load the trained weights from disk
    try:
        checkpoint = torch.load(CHECKPOINT_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Successfully loaded trained brain! (Trained up to File Index {checkpoint['file_index']})")
    except FileNotFoundError:
        print(f"Error: Could not find {CHECKPOINT_PATH}. You must run train.py first!")
        return

    # 3. Set to Evaluation Mode (Crucial!)
    model.eval()
    criterion = nn.MSELoss()
    
    total_val_loss = 0.0
    total_batches = 0
    
    # 4. Stream the entirely new validation file
    parquet_file = pq.ParquetFile(validation_file_path)

    # Disable gradient tracking to save massive amounts of GPU memory
    with torch.no_grad(): 
        for chunk_idx, record_batch in enumerate(parquet_file.iter_batches(batch_size=100000, columns=['fen', 'cp', 'mate'])):
            df_chunk = record_batch.to_pandas()
            dataset = ChessDataset(df_chunk)
            # No need to shuffle the exam, we just want to process it fast
            dataloader = DataLoader(dataset, batch_size=256, shuffle=False) 
            
            print(f"  -> Taking exam on Chunk {chunk_idx + 1} ({len(df_chunk)} unseen rows)...")
            
            for X_val, y_val in dataloader:
                val_preds = model(X_val)
                val_loss = criterion(val_preds, y_val)
                
                total_val_loss += val_loss.item()
                total_batches += 1

            print(f"\nMSE on Unseen Data of chunk :{total_batches} is : {val_loss.item():.4f}")

            if chunk_idx==10:
                break

    # 5. Calculate and print the final grade
    final_mse = total_val_loss / total_batches
    print(f"\n✅ Validation Complete! Final MSE on Unseen Data: {final_mse:.4f}")
    
    # A great MSE to aim for is roughly < 0.05, meaning the bot is consistently 
    # within a fraction of a pawn of the Grandmaster evaluation.

if __name__ == "__main__":
    # Map this to your specific downloaded validation dataset
    validate_model("../data/dataset_03.parquet")