import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pyarrow.parquet as pq
import time

from model import ChessBrain
from dataset import ChessDataset

# Define our master save file location
CHECKPOINT_PATH = "trained_model_test_1.pkl"

def train_single_file(file_path, file_index, model, optimizer, criterion):
    """
    Streams a single Parquet file and trains the model.
    """
    print(f"\n--- Training on File Index {file_index}: {file_path} ---")
    
    parquet_file = pq.ParquetFile(file_path)

    for chunk_idx, record_batch in enumerate(parquet_file.iter_batches(batch_size=100000, columns=['fen', 'cp', 'mate'])):
        df_chunk = record_batch.to_pandas()
        dataset = ChessDataset(df_chunk)
        dataloader = DataLoader(dataset, batch_size=256, shuffle=True)
        
        print(f"  -> Processing Chunk {chunk_idx + 1}...")
        start_time = time.time()
        for X_batch, y_batch in dataloader:
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        complete_time = time.time()-start_time
        print(f"time to train chunck: {chunk_idx} is : {complete_time}")
        print(f"     Chunk {chunk_idx + 1} complete. Current Loss: {loss.item():.4f}")

    # --- STEP 3.3 LOGIC: SAVE THE CHECKPOINT ---
    print(f"\nFile {file_path} complete! Securing memory to disk...")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "file_index": file_index,
        "loss": loss.item()
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"Checkpoint safely saved to {CHECKPOINT_PATH}!")
    
    return model, optimizer

if __name__ == "__main__":
    # 1. Initialize our blank architecture
    model = ChessBrain(input_size=837, hidden_layers=[1024 ,768 ,512 ,384 ,256 ,128])
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    current_file_index = 0
    
    # --- YOUR SUGGESTED LOGIC: CHECK FOR EXISTING MEMORY ---
    if os.path.exists(CHECKPOINT_PATH):
        print(f"Found existing memory at {CHECKPOINT_PATH}! Waking up bot...")
        
        # Load the dictionary from disk
        checkpoint = torch.load(CHECKPOINT_PATH)
        
        # Restore the brain and momentum
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Figure out where we left off, and increment to the next file!
        current_file_index = checkpoint['file_index'] + 1
        print(f"Successfully resumed! Last known loss: {checkpoint['loss']:.4f}")
        print(f"Preparing to train on File Index: {current_file_index}")
    else:
        print(f"No {CHECKPOINT_PATH} found. Booting up a fresh bot...")

    # --- SIMULATE RUNNING THE NEXT FILE ---
    train_single_file("../data/dataset_04.parquet", current_file_index, model, optimizer, criterion)