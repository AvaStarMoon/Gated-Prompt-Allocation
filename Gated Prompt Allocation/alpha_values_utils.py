#in this file, we will define the functions to print the alpha values including alpha_G and alpha_E for each layer in a formatted table.

import torch
import csv
import os
from typing import Optional, Dict

def get_alpha_values_from_model(model):
    #use the model's get_alpha_values method if available, this function is defined in vision_transformer.py file
    if hasattr(model, 'get_alpha_values'):
        return model.get_alpha_values()

    if hasattr(model, 'module'):
        if hasattr(model.module, 'get_alpha_values'):
            return model.module.get_alpha_values()

    raise AttributeError("Model does not have get_alpha_values method")

def print_alpha_values(model,threshold=0.1):
    alpha_values = get_alpha_values_from_model(model)
    alpha_G = alpha_values['alpha_G']
    alpha_E = alpha_values['alpha_E']

    print(f"\n{'='*80}")
    print("Alpha Values vs Layer Number")
    print(f"{'='*80}")
    print(f"{'Layer':<10} {'Alpha_G':<15} {'Alpha_E':<15} {'G-Active':<15} {'E-Active':<15}")
    print("-" * 80)
    
    # Print individual layer values
    for i in range(len(alpha_G)):
        alpha_g_val = alpha_G[i].item()
        alpha_e_val = alpha_E[i].item()
        g_active = "Yes" if alpha_g_val > 0.1 else "No"
        e_active = "Yes" if alpha_e_val > 0.1 else "No"
        print(f"{i:<10} {alpha_g_val:<15.6f} {alpha_e_val:<15.6f} {g_active:<15} {e_active:<15}")

    # Count layers where alpha > 0 (actual model behavior)
    g_active_count = torch.sum(alpha_G > threshold).item()
    e_active_count = torch.sum(alpha_E > threshold).item()

    print(f"summary: G-prompts used (alpha >{threshold:.2f}) in {g_active_count}/{len(alpha_G)} layers")
    print(f"summary: E-prompts used (alpha >{threshold:.2f}) in {e_active_count}/{len(alpha_E)} layers")
    if threshold != 0.0:
        print(f"summary: G-prompts above threshold (>{threshold:.2f}) in {torch.sum(alpha_G > threshold).item()}/{len(alpha_G)} layers")
        print(f"summary: E-prompts above threshold (>{threshold:.2f}) in {torch.sum(alpha_E > threshold).item()}/{len(alpha_E)} layers")
    print(f"{'='*80}\n")

def print_alpha_values_for_plotting(model, save_to_file: Optional[str] = None):
    alpha_values = get_alpha_values_from_model(model)
    alpha_G = alpha_values['alpha_G']
    alpha_E = alpha_values['alpha_E']
    if alpha_G.is_cuda:
        alpha_G = alpha_G.cpu()
    if alpha_E.is_cuda:
        alpha_E = alpha_E.cpu()
    
    alpha_G_list =[alpha_G[i].item() for i in range(len(alpha_G))]
    alpha_E_list =[alpha_E[i].item() for i in range(len(alpha_E))]
    layers = list(range(len(alpha_G)))
    #zip() pairs up the layer indices with their corresponding alpha values for iteration.
    #If layers = [0, 1, 2, 3, ..., 11] (12 layers) And alpha_G_list = [0.801845, 0.800596, 0.846327, ..., 0.669447] (12 alpha values)
    #Then zip() creates pairs: (0, 0.801845), (1, 0.800596), (2, 0.846327), ...
    
    print(f"\n{'='*80}")
    print("FINAL ALPHA VALUES FOR PLOTTING")
    print(f"{'='*80}")
    print("\nLayer vs Alpha_G (for G-Prompt plot):")
    print("Layer\tAlpha_G")
    for layer, alpha_g in zip(layers, alpha_G_list):
        print(f"{layer}\t{alpha_g:.6f}")#\t tab character, :.6f = format as float with 6 decimal places

    print("\nLayer vs Alpha_E (for E-Prompt plot):")
    print("Layer\tAlpha_E")
    for layer, alpha_e in zip(layers, alpha_E_list):
        print(f"{layer}\t{alpha_e:.6f}")  # Fixed: use alpha_e (loop variable) not alpha_E (tensor)
    
    print(f"\n{'='*80}\n")
    
    # Save to CSV file if requested
    if save_to_file is not None:
        with open(save_to_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Layer', 'Alpha_G', 'Alpha_E'])
            for layer, alpha_g, alpha_e in zip(layers, alpha_G_list, alpha_E_list):
                writer.writerow([layer, f"{alpha_g:.6f}", f"{alpha_e:.6f}"])
        print(f"Alpha values saved to: {save_to_file}")
        print(f"{'='*80}\n")