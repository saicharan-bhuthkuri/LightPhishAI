import sys, os

sys.path.append(os.path.dirname(__file__))

from lightphishai.train import train
import os
if __name__ == "__main__":
    csv = os.path.join(os.path.dirname(__file__), "data", "toy_data.csv")
    save_path = os.path.join(os.path.dirname(__file__), "lightphishai_demo.pt")
    train(csv_path=csv, epochs=2, batch_size=16, lr=1e-3, save_path=save_path)
    print("Saved:", save_path)
