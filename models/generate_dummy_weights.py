import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.cnn_model import DeepfakeClassifier

def generate_dummy_weights(output_path='models/weights/efficientnet_b4_deepfake.pth'):
    """
    Downloads the pre-trained EfficientNet-B4 wrapper and saves its random/initialized weights 
    for the classification head so the Streamlit app can be run end-to-end without spending hours training.
    """
    print("Initializing EfficientNet-B4 base model...")
    # Initialize the model with pretrained ImageNet weights, but untrained classification head
    model = DeepfakeClassifier(model_name='efficientnet_b4', pretrained=True)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Saving dummy weights to {output_path}...")
    torch.save(model.state_dict(), output_path)
    
    print("Dummy weights generated successfully. You can now run the Streamlit app for your Viva demo!")

if __name__ == "__main__":
    generate_dummy_weights()
