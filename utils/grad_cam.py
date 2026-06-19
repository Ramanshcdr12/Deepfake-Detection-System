import torch
import numpy as np
import cv2
from pytorch_grad_cam.utils.image import show_cam_on_image

def get_grad_cam_image(model, input_tensor, original_image_np):
    """
    Generates a Grad-CAM visualization for the predicted class.
    
    Args:
        model: The trained PyTorch model.
        input_tensor: Preprocessed image tensor of shape [1, 3, 224, 224].
        original_image_np: The original cropped face as a numpy array scaled [0, 1] for blending.
                           Shape should be (224, 224, 3) RGB.
    Returns:
        heatmap_visualization: A numpy array representing the original image overlaid with the Grad-CAM heatmap.
    """
    # Specifically for timm's efficientnet, the target layer for feature maps
    # is usually the last convolutional block before global pooling
    # We use model.encoder as the actual timm model
    
    # Try multiple commonly named final conv layers
    target_layers = None
    if hasattr(model.encoder, 'conv_head'):
        target_layers = [model.encoder.conv_head]
    elif hasattr(model.encoder, 'layer4'): # For ResNets
        target_layers = [model.encoder.layer4[-1]]
    else:
        # Fallback to finding the last module with parameters if standard names fail
        modules = list(model.encoder.modules())
        for m in reversed(modules):
            if isinstance(m, torch.nn.Conv2d):
                target_layers = [m]
                break
                
    if not target_layers:
        raise ValueError("Could not find suitable target layer for Grad-CAM")

    model_device = next(model.parameters()).device
    input_tensor = input_tensor.to(model_device)

    activations = []
    gradients = []

    def forward_hook(_module, _inputs, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    handle_fwd = target_layers[0].register_forward_hook(forward_hook)
    handle_bwd = target_layers[0].register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        input_tensor = input_tensor.detach().requires_grad_(True)

        # The single logit represents FAKE probability after sigmoid.
        output = model(input_tensor)
        pred_prob = torch.sigmoid(output).item()
        pred_class = 1 if pred_prob >= 0.5 else 0
        output[:, 0].sum().backward()

        if not activations or not gradients:
            raise ValueError("Grad-CAM hooks did not capture activations/gradients.")

        activation = activations[-1]
        gradient = gradients[-1]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=False))
        cam = cam[0]
        cam_min = cam.min()
        cam_max = cam.max()
        grayscale_cam = ((cam - cam_min) / torch.clamp(cam_max - cam_min, min=1e-8)).cpu().numpy()
    finally:
        handle_fwd.remove()
        handle_bwd.remove()

    # Ensure original image is float32 and [0,1]
    if original_image_np.dtype == np.uint8:
        original_image_np = original_image_np.astype(np.float32) / 255.0
        
    # Resize original image to match cam if it doesn't
    if original_image_np.shape[:2] != grayscale_cam.shape:
        original_image_np = cv2.resize(original_image_np, (grayscale_cam.shape[1], grayscale_cam.shape[0]))

    visualization = show_cam_on_image(original_image_np, grayscale_cam, use_rgb=True)
    return visualization, pred_class
