#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ViT / DualPrompt Grad-CAM visualization for NCT-CRC-HE-100K histopathology tiles.

Designed for:
- NCT-CRC-HE-100K
- ViT-based DualPrompt
- 3 continual tasks, each task has 3 classes
- Generate Grad-CAM after task 3 training checkpoint

Example usage:

1) Use predicted class as CAM target:
python vit_gradcam_nct_dualprompt_full.py \
  --checkpoint output_nct_dualprompt_sequentialOrder_0/checkpoint/task3_checkpoint.pth \
  --image /home/YYW/NCT-CRC-HE-100K-split/test/8_TUM/TUM-AADESKKQ.tif \
  --task-id 2 \
  --out-cam gradcam_pred.png \
  --method gradcam \
  --debug

2) Use ground-truth class as CAM target, e.g. TUM = class 8:
python vit_gradcam_nct_dualprompt_full.py \
  --checkpoint output_nct_dualprompt_sequentialOrder_0/checkpoint/task3_checkpoint.pth \
  --image /home/YYW/NCT-CRC-HE-100K-split/test/8_TUM/TUM-AADESKKQ.tif \
  --task-id 2 \
  --target-class 8 \
  --out-cam gradcam_gt_class8.png \
  --method gradcam \
  --debug

3) If Grad-CAM is too flat, try attention:
python vit_Grad_Cam_0527.py \
  --checkpoint output_nct_dualprompt_sequentialOrder_0/checkpoint/task3_checkpoint.pth \
  --image /home/YYW/NCT-CRC-HE-100K-split/test/8_TUM/TUM-AADESKKQ.tif \
  --task-id 2 \
  --target-class 8 \
  --out-cam attention_gt_class8.png \
  --method attention \
  --debug

4) Batch Grad-CAM on test set after Task 3 (matches engine.py 3-split eval):
python vit_Grad_Cam_0527.py \
  --checkpoint .../task3_checkpoint.pth \
  --data-path /home/YYW/NCT-CRC-HE-100K-split \
  --out-dir ./GradCAM_Task3_test \
  --trained-task-id 2 \
  --eval-mode training \
  --use-original-vit \
  --method gradcam \
  --max-samples 50

Important:
- task-id is zero-indexed:
    task-id 0 = Task 1
    task-id 1 = Task 2
    task-id 2 = Task 3
- If your class order is not [0,1,2,3,4,5,6,7,8], modify rebuild_class_mask().

Auto-search gating (this project):
  - alpha_G = sigmoid(alpha_g_raw), alpha_E = sigmoid(alpha_e_raw) (vision_transformer.py)
  - L1/L2 sparsity during training: engine_0525.py (lambda_g, lambda_e on alpha_G, alpha_E)
  - Grad-CAM does not use gate_temperature or 3-way softmax; it loads trained weights only.
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from timm.models import create_model

# Your project-specific imports.
# These should match your training code.
import models  # noqa: F401
from nct_dataset import MyNCT, SequentialNCT
from torch.utils.data import Subset
from vision_transformer import VisionTransformer


# ------------------------------------------------------------
# 1. Build model from checkpoint args
# ------------------------------------------------------------

def dualprompt_model_kwargs(args, pretrained: bool = False) -> Dict[str, Any]:
    """
    Rebuild create_model kwargs from training args.

    This function assumes your checkpoint contains checkpoint["args"].
    It also supports optional alpha_threshold if your VisionTransformer has it.
    Layer gating uses sigmoid(alpha_g_raw / alpha_e_raw); L1/L2 is training-only (engine_0525.py).
    """
    #rebuilds the same arguments used during training to create the model
    kwargs: Dict[str, Any] = dict(
        pretrained=pretrained,#line 98-102, Model size, dropout, no ImageNet preload for CAM
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        drop_block_rate=None,

        prompt_length=args.length,#E-prompt pool: length, top_k, batchwise prompt, head type, prompt_key_init
        embedding_key=args.embedding_key,
        prompt_init=args.prompt_key_init,
        prompt_pool=args.prompt_pool,
        prompt_key=args.prompt_key,
        pool_size=args.size,
        top_k=args.top_k,
        batchwise_prompt=args.batchwise_prompt,
        prompt_key_init=args.prompt_key_init,
        head_type=args.head_type,
        use_prompt_mask=args.use_prompt_mask,

        use_g_prompt=args.use_g_prompt,#G-prompt: which layers, prefix tuning
        g_prompt_length=args.g_prompt_length,
        g_prompt_layer_idx=args.g_prompt_layer_idx,
        use_prefix_tune_for_g_prompt=args.use_prefix_tune_for_g_prompt,

        use_e_prompt=args.use_e_prompt,#E-prompt: layer indices, prefix tuning
        e_prompt_layer_idx=args.e_prompt_layer_idx,
        use_prefix_tune_for_e_prompt=args.use_prefix_tune_for_e_prompt,

        same_key_value=args.same_key_value,#Shared key/value for prompts
    )

    # Auto-search: independent alpha_G / alpha_E via sigmoid(alpha_g_raw), sigmoid(alpha_e_raw).
    # Training sparsity: L1 or L2 on alpha_G, alpha_E in engine_0525.py — not gate_temperature.
    # Only pass alpha_threshold if supported (plotting utils); omit 3-way softmax / baseline args.
    optional_kwargs = dict(
        alpha_threshold=getattr(args, "alpha_threshold", 0.1),
    )
    #line 135-139:Add alpha_threshold only if your VisionTransformer.__init__ accepts it.
    allowed = set(inspect.signature(VisionTransformer.__init__).parameters)

    for key, value in optional_kwargs.items():
        if key in allowed:
            kwargs[key] = value

    return kwargs


def load_checkpoint_and_build_models(
    checkpoint_path: str,
    device: torch.device,
    use_original_vit: bool = False,
) -> Tuple[nn.Module, Optional[nn.Module], Any]:
    """
    Load task checkpoint and rebuild the trained DualPrompt model.

    Optionally builds a frozen original ViT to extract cls_features,
    matching some DualPrompt evaluation pipelines.
    """

    # PyTorch >= 2.6 defaults weights_only=True; our checkpoints store argparse.Namespace in args.
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
    #line 157-159:Check if the checkpoint is a dictionary for errors check
    if not isinstance(ckpt, dict):
        raise ValueError("Checkpoint must be a dictionary.")

    if "model" not in ckpt:
        raise KeyError("Checkpoint must contain key: 'model'.")

    if "args" not in ckpt:
        raise KeyError("Checkpoint must contain key: 'args'.")

    train_args = ckpt["args"] #line 167: Training args are saved inside checkpoint by this project.
    #line 169-171:Check if the checkpoint contains nb_classes for errors check
    if not hasattr(train_args, "nb_classes"):
        raise KeyError("checkpoint['args'] must contain nb_classes.")

    print("[Info] Rebuilding model:", train_args.model)#line 173-174: Print the model name and number of classes
    print("[Info] Number of classes:", train_args.nb_classes)

    model = create_model(#line 175-177: Create the model with the same config used during training.
        train_args.model,
        **dualprompt_model_kwargs(train_args, pretrained=False),
    )

    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)#line 180: Load the model weights from the checkpoint.
    #line 181-183: Print the number of missing and unexpected keys.
    print(f"[Checkpoint] Missing keys: {len(missing)}")
    print(f"[Checkpoint] Unexpected keys: {len(unexpected)}")

    if len(missing) > 0:#line 185-187: Print the first 10 missing keys.
        print("[Checkpoint] First missing keys:", missing[:10])

    if len(unexpected) > 0:#line 189-191: Print the first 10 unexpected keys.
        print("[Checkpoint] First unexpected keys:", unexpected[:10])

    model.to(device)#line 192-194: Move the model to the device.
    model.eval()

    original_model = None#line 195-197: Build a frozen original ViT to extract cls_features.

    if use_original_vit:#line 198-200: Build a frozen original ViT to extract cls_features.
        print("[Info] Building frozen original ViT for cls_features.")

        pretrained_for_original = bool(getattr(train_args, "pretrained", False))

        original_model = create_model(
            train_args.model,
            pretrained=pretrained_for_original,
            num_classes=train_args.nb_classes,
            drop_rate=train_args.drop,
            drop_path_rate=train_args.drop_path,
            drop_block_rate=None,
        )

        original_model.to(device)
        original_model.eval()

        for p in original_model.parameters():
            p.requires_grad_(False)

    return model, original_model, train_args


# ------------------------------------------------------------
# 2. Class mask / task split
# ------------------------------------------------------------

def rebuild_class_mask(train_args) -> List[List[int]]:#line 223-225: Rebuild the class-to-task split.
    """
    Rebuild class-to-task split.

    Default assumption:
        nb_classes = 9
        num_tasks = 3
        Task 1 = [0,1,2]
        Task 2 = [3,4,5]
        Task 3 = [6,7,8]

    If your training code uses random class order or custom class order,
    you MUST modify this function to match training exactly.
    """

    nb_classes = int(train_args.nb_classes)#line 238-240: Get the number of classes and tasks.
    num_tasks = int(train_args.num_tasks)

    if nb_classes % num_tasks != 0:#line 242-244: Check if the number of classes is divisible by the number of tasks.
        raise ValueError(
            f"nb_classes={nb_classes} must be divisible by num_tasks={num_tasks}."
        )

    classes_per_task = nb_classes // num_tasks

    # Default sequential order.
    labels = list(range(nb_classes))#line 249: Create a list of labels for each class.

    # If your checkpoint saved class order, prefer that.
    # Uncomment / modify this part if your training code stores class_order.
    #
    # if hasattr(train_args, "class_order"):
    #     labels = list(train_args.class_order)

    class_mask: List[List[int]] = []#line 257: Create a list to store the class-to-task split.

    for task_idx in range(num_tasks):#line 259-261: Loop through the number of tasks and create the class-to-task split.
        scope = labels[:classes_per_task]#line 260: Get the classes for the current task. [0,1,2] for task 1, [3,4,5] for task 2, [6,7,8] for task 3.
        labels = labels[classes_per_task:]#line 261: Remove the classes for the current task from the list of labels.
        class_mask.append(scope)#line 262: Add the classes for the current task to the class-to-task split.

    return class_mask


def apply_task_mask_if_needed( #line 267--269: Apply the task-incremental mask if train_args.task_inc is True.
    logits: torch.Tensor,#task_inc=False, Model outputs logits for all 9 classes. No masking to “current task only”.Restricts which classes can win at argmax.
    train_args, 
    task_id: int,
) -> Tuple[torch.Tensor, Optional[List[int]]]:
    """
    Apply task-incremental mask if train_args.task_inc is True.

    Returns:
        masked_logits
        allowed_classes
    """

    use_task_inc = bool(getattr(train_args, "task_inc", False))

    if not use_task_inc:
        return logits, None ## no masking; all 9 classes used

    class_mask = rebuild_class_mask(train_args) # do not change prediction (unless you turn on task_inc).

    if task_id < 0 or task_id >= len(class_mask): #line 288-290: Check if the task_id is valid.
        raise ValueError(f"Invalid task_id={task_id}. class_mask={class_mask}")

    allowed_classes = class_mask[task_id] #line 292: Get the classes for the current task. [0,1,2] for task 1, [3,4,5] for task 2, [6,7,8] for task 3.

    masked_logits = torch.full_like(logits, float("-inf")) #line 294: Create a tensor of -inf for the classes that are not allowed.
    masked_logits[:, allowed_classes] = logits[:, allowed_classes] #line 295: Set the logits for the allowed classes to the logits for the current task.

    return masked_logits, allowed_classes


# ------------------------------------------------------------
# 3. Image loading / denormalization
# ------------------------------------------------------------

def load_image_tensor(image_path: str, device: torch.device, input_size: int = 224) -> torch.Tensor: #line 303-305: Load the image and apply the same NCT test transform.
    """
    Load one image and apply the same NCT test transform.

    Output:
        x: shape [1, 3, H, W]
    """

    img = Image.open(image_path).convert("RGB")

    # If your SequentialNCT.get_test_transform only supports 224, #line 307-309: Check if the input size is supported.
    # keep input_size=224.
    tfm = SequentialNCT.get_test_transform(input_size) #line 310: Apply the same NCT test transform.

    x = tfm(img)
    x = x.unsqueeze(0).to(device) #line 312: Add a batch dimension and move to the device.

    return x


def denorm_to_uint8(x: torch.Tensor) -> np.ndarray: #line 314-316: Convert the normalized tensor back to a uint8 image.
    """
    Convert normalized tensor [1,3,H,W] back to RGB uint8 image [H,W,3].
    """

    mean = torch.tensor(SequentialNCT.MEAN, device=x.device).view(1, 3, 1, 1) #line 318-320: Get the mean from the NCT dataset.
    std = torch.tensor(SequentialNCT.STD, device=x.device).view(1, 3, 1, 1) #line 321-323: Get the standard deviation from the NCT dataset.

    img = x * std + mean #line 325: Undo the normalization by multiplying by the standard deviation and adding the mean.
    img = img.clamp(0.0, 1.0) #line 326: Clamp the image to the range [0, 1] to avoid out of range values.

    img = img.squeeze(0).permute(1, 2, 0).detach().cpu().numpy() #line 328-330: Convert the image to a numpy array.

    return (img * 255.0).astype(np.uint8)


# ------------------------------------------------------------
# 4. Patch grid utilities
# ------------------------------------------------------------

def patch_grid_shape(model: nn.Module) -> Tuple[int, int, int]:#line 343-345: Return the number of patches and the grid size.
    """
    Return:
        n_patches, grid_h, grid_w

    For ViT-B/16 with 224x224 image:
        n_patches = 196
        grid_h = 14
        grid_w = 14
    """

    if not hasattr(model, "patch_embed"):#line 353: Check if the model has the patch_embed attribute.
        raise AttributeError("Model does not have patch_embed.")

    n_patches = int(model.patch_embed.num_patches)#line 356: Get the number of patches.

    grid_size = model.patch_embed.grid_size#line 358: Get the grid size.

    if isinstance(grid_size, tuple):#line 360-365: Check if the grid size is a tuple.
        gh, gw = grid_size#line 363: Get the height and width of the grid.
    else:
        gh = gw = int(grid_size)#line 365-367: Get the height and width of the grid.

    return n_patches, int(gh), int(gw)#line 368-370: Return the number of patches and the grid size.


def normalize_cam(cam: np.ndarray) -> np.ndarray: #li   ne 372-374: Normalize the CAM to the range [0, 1].
    """
    Normalize CAM to [0, 1].
    """

    cam = np.asarray(cam, dtype=np.float32)
    cam = cam - cam.min()#line 375: Subtract the minimum value from the CAM.

    denom = float(cam.max()) + 1e-8#line 377: Add a small value to the maximum value to avoid division by zero.

    return cam / denom#line 379-381: Divide the CAM by the denominator.


def normalize_cam_percentile(cam: np.ndarray, q: float = 99.0) -> np.ndarray: #line 382-384: Normalize the CAM to the range [0, 1] using the percentile method.     
    """
    Robust visualization normalization.
    Clips by percentile to avoid one extreme pixel dominating the heatmap.
    """

    cam = np.asarray(cam, dtype=np.float32)
    cam = np.maximum(cam, 0.0)

    hi = float(np.percentile(cam, q))

    if hi <= 1e-8:
        hi = float(cam.max())

    if hi <= 1e-8:
        return np.zeros_like(cam, dtype=np.float32)

    cam = np.clip(cam / hi, 0.0, 1.0)

    return cam.astype(np.float32)


# ------------------------------------------------------------
# 5. Get cls_features from original ViT if needed
# ------------------------------------------------------------

def get_cls_features(
    original_model: Optional[nn.Module],
    x: torch.Tensor,
) -> Optional[torch.Tensor]:
    """
    Some DualPrompt implementations use cls_features from frozen original ViT.
    This helper extracts it if original_model is provided.
    """

    if original_model is None:
        return None

    with torch.no_grad():
        out = original_model(x)

    if isinstance(out, dict):
        if "pre_logits" in out:
            return out["pre_logits"]#line 425: Return the pre-logits.
        if "features" in out:
            return out["features"]#line 426: Return the features.

    print(
        "[Warning] original_model did not return 'pre_logits' or 'features'. "
        "Using cls_features=None.",#line 429-431: Print a warning if the original model did not return the pre-logits or features.
        file=sys.stderr,
    )

    return None#line 433-435: Return None.


# ------------------------------------------------------------
# 6. Forward logits helper
# ------------------------------------------------------------

def forward_logits(
    model: nn.Module,
    x: torch.Tensor,
    task_id: int,
    cls_features: Optional[torch.Tensor],
) -> torch.Tensor: #line 446-448: Forward pass for DualPrompt-like model.
    """
    Forward pass for DualPrompt-like model.

    Your model likely returns:
        {"logits": logits, ...}

    This function also supports tensor or tuple outputs.
    """

    out = model(x, task_id=task_id, cls_features=cls_features, train=False)

    if isinstance(out, dict):
        if "logits" in out:
            return out["logits"]
        if "output" in out:
            return out["output"]
        raise KeyError(f"Model output dict does not contain logits. Keys: {out.keys()}")

    if isinstance(out, (tuple, list)):
        return out[0]

    return out


# ------------------------------------------------------------
# 7. ViT Grad-CAM
# ------------------------------------------------------------

def get_hook_module(model: nn.Module, hook_name: str) -> nn.Module:
    """
    Select hook module for ViT Grad-CAM.

    Recommended trials:
        --hook second_last_norm1
        --hook last_norm1
        --hook final_norm

    Sometimes final_norm gives weak or flat gradients in ViT.
    """

    if hook_name == "final_norm":
        if not hasattr(model, "norm"):#line 488-490: Check if the model has the norm attribute.
            raise AttributeError("Model does not have model.norm.")
        return model.norm

    if hook_name == "last_norm1":   #line 492-494: Return the last norm1.
        return model.blocks[-1].norm1

    if hook_name == "last_norm2":   #line 496-498: Return the last norm2.
        return model.blocks[-1].norm2

    if hook_name == "second_last_norm1":    #line 500-502: Return the second last norm1.
        return model.blocks[-2].norm1

    if hook_name == "second_last_norm2":   #line 504-506: Return the second last norm2.
        return model.blocks[-2].norm2

    if hook_name == "last_block":
        return model.blocks[-1]
#When the hooked norm1 runs, its output is saved as feat.
    raise ValueError(f"Unknown hook name: {hook_name}")


def vit_grad_cam_patch_map( #line 508-510: Compute the patch-level Grad-CAM.
    model: nn.Module,
    x: torch.Tensor,
    task_id: int,
    cls_features: Optional[torch.Tensor],
    target_class: int,
    hook_name: str = "second_last_norm1",
) -> Tuple[np.ndarray, Tuple[int, int], Dict[str, float]]:
    """
    Compute ViT patch-level Grad-CAM.

    Standard Grad-CAM:
        weights = mean gradient over spatial tokens
        cam = ReLU(sum_c weights_c * activation_c)

    Fallback:
        if Grad-CAM is all zero, use activation * gradient.
        if still zero, use gradient magnitude.
    """

    activations: List[torch.Tensor] = []    #line 531-533: Create a list to store the activations.

    def forward_hook(_module, _inputs, output): #line 535-537: Forward hook to store the activations.
        output.retain_grad()
        activations.append(output)

    hook_module = get_hook_module(model, hook_name)#line 536: Get the hook module.
    handle = hook_module.register_forward_hook(forward_hook)#line 537: Register the forward hook.

    model.zero_grad(set_to_none=True)#line 539: Zero the gradients.

    x_in = x.detach().requires_grad_(True)#line 540-542: Detach the input and set it to requires_grad.

    logits = forward_logits(
        model=model,
        x=x_in,
        task_id=task_id,
        cls_features=cls_features,
    )#line 544-546: Forward pass to get the logits.

    score = logits[0, target_class]#line 550: Get the score for the target class.
    score.backward()#line 551: Backward pass to get the gradients.

    handle.remove()

    if not activations:
        raise RuntimeError(f"No activation captured from hook={hook_name}.")

    feat = activations[0]

    if feat.grad is None:
        raise RuntimeError(
            f"No gradient at hook={hook_name}. "
            f"Try --hook second_last_norm1 or --method attention."
        )

    n_patches, gh, gw = patch_grid_shape(model)
#feat is the output of the hooked layer during the forward pass — by default blocks[-2].norm1 (second_last_norm1). That is the LayerNorm output right before the second-to-last block’s attention (block 10 of 12 in ViT-B).
    # For DualPrompt with prefix tuning, image patch tokens are usually the last n_patches.
   # index:     0      1      2      3    ...    196
    # token:   [CLS] [patch1][patch2][patch3] ... [patch196]
    #feat[:, -196:, :] = last 196 tokens = all patch tokens， 
    patch_act = feat[:, -n_patches:, :]#line 569: Get the activations for the patches. feat shape [B, seq_len, C] = [1, 197, 768]
    patch_grad = feat.grad[:, -n_patches:, :]#line 570: Get the gradients for the patches.

    # Standard Grad-CAM. cam = (weights * patch_act).sum(dim=-1) = [1, 196, 768] * [1, 196, 768] = [1, 196, 768]
    weights = patch_grad.mean(dim=1, keepdim=True)#	For each channel c, average the gradient over all 196 patches, keepdim=True means Keep shape [1, 1, 768] instead of [1, 768]
    cam = (weights * patch_act).sum(dim=-1)
    cam = cam.clamp(min=0) #ReLU in standard Grad-CAM: drop negative contributions (regions that would decrease the target score are not highlighted).
    #cam.clamp(min=0) is the same as ReLU element-wise. same as cam = F.relu(cam)
    method_detail = "gradcam"

    # Fallback 1: activation x gradient.
    if float(cam.max().detach().cpu()) < 1e-8:
        cam = (patch_grad * patch_act).sum(dim=-1).clamp(min=0)
        method_detail = "act_x_grad"

    # Fallback 2: gradient magnitude.
    if float(cam.max().detach().cpu()) < 1e-8:
        cam = patch_grad.abs().sum(dim=-1)
        method_detail = "grad_mag"

    cam_np = cam.detach().cpu().numpy().reshape(gh, gw)
    cam_np = normalize_cam(cam_np)

    stats = {
        "raw_min": float(cam_np.min()),
        "raw_max": float(cam_np.max()),
        "raw_mean": float(cam_np.mean()),
        "nonzero_percent": float((cam_np > 1e-6).mean() * 100.0),
        "method_detail": method_detail,
    }

    return cam_np, (gh, gw), stats


# ------------------------------------------------------------
# 8. Attention map with correct prefix-token offset
# ------------------------------------------------------------

def vit_attention_patch_map(
    model: nn.Module,
    x: torch.Tensor,
    task_id: int,
    cls_features: Optional[torch.Tensor],
) -> Tuple[np.ndarray, Tuple[int, int], Dict[str, float]]:
    """
    CLS-to-patch attention from the last transformer block.

    Important for prefix-tuning DualPrompt:
        In normal ViT, key/value order is:
            [CLS, patch tokens]

        With prefix tuning, key/value order becomes:
            [prompt tokens, CLS, patch tokens]

        Therefore patch_start = prefix_len + 1.
    """

    n_patches, gh, gw = patch_grid_shape(model)

    if not hasattr(model, "blocks"):
        raise AttributeError("Model does not have blocks.")

    attn_module = model.blocks[-1].attn
    original_forward = attn_module.forward

    attn_probs_buffer: List[torch.Tensor] = []
    prefix_len_buffer: List[int] = []

    def forward_capture(x_in, prompt=None):
        b, n, c = x_in.shape

        qkv = attn_module.qkv(x_in).reshape(
            b, n, 3, attn_module.num_heads, c // attn_module.num_heads
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        prefix_len = 0

        if prompt is not None:
            # Expected prompt shape in many DualPrompt implementations:
            # [B, 2, num_heads, prompt_len, head_dim]
            # or similar.
            #
            # Original script used:
            # prompt = prompt.permute(1, 0, 3, 2, 4)
            # key_prefix = prompt[0]
            # value_prefix = prompt[1]
            #
            # We keep this behavior but also check shape.
            prompt = prompt.permute(1, 0, 3, 2, 4).contiguous()

            key_prefix = prompt[0]
            value_prefix = prompt[1]

            prefix_len = int(key_prefix.shape[2])

            k = torch.cat([key_prefix, k], dim=2)
            v = torch.cat([value_prefix, v], dim=2)

        prefix_len_buffer.append(prefix_len)

        attn = (q @ k.transpose(-2, -1)) * attn_module.scale
        attn_probs = attn.softmax(dim=-1)

        attn_probs_buffer.append(attn_probs.detach())

        x_out = (attn_probs @ v).transpose(1, 2).reshape(b, n, c)
        x_out = attn_module.proj(x_out)
        x_out = attn_module.proj_drop(x_out)

        return x_out

    attn_module.forward = forward_capture

    try:
        with torch.no_grad():
            _ = model(x, task_id=task_id, cls_features=cls_features, train=False)
    finally:
        attn_module.forward = original_forward

    if not attn_probs_buffer:
        raise RuntimeError("Failed to capture attention probabilities.")

    # Shape:
    # attn = [num_heads, query_len, key_len]
    attn = attn_probs_buffer[-1][0]
    prefix_len = prefix_len_buffer[-1]

    patch_start = prefix_len + 1
    patch_end = patch_start + n_patches

    if patch_end > attn.shape[-1]:
        raise RuntimeError(
            f"Invalid patch indexing. "
            f"patch_start={patch_start}, patch_end={patch_end}, "
            f"key_len={attn.shape[-1]}, prefix_len={prefix_len}, "
            f"n_patches={n_patches}"
        )

    cls_to_patch = attn[:, 0, patch_start:patch_end].mean(dim=0)

    cam_np = cls_to_patch.cpu().numpy().reshape(gh, gw)
    cam_np = normalize_cam(cam_np)

    stats = {
        "raw_min": float(cam_np.min()),
        "raw_max": float(cam_np.max()),
        "raw_mean": float(cam_np.mean()),
        "nonzero_percent": float((cam_np > 1e-6).mean() * 100.0),
        "prefix_len": float(prefix_len),
        "patch_start": float(patch_start),
        "patch_end": float(patch_end),
    }

    return cam_np, (gh, gw), stats


# ------------------------------------------------------------
# 9. Input gradient saliency
# ------------------------------------------------------------

def vit_input_gradient_patch_map(
    model: nn.Module,
    x: torch.Tensor,
    task_id: int,
    cls_features: Optional[torch.Tensor],
    target_class: int,
) -> Tuple[np.ndarray, Tuple[int, int], Dict[str, float]]:
    """
    Input-gradient saliency:
        |d logit / d pixel|
    Then pool to patch grid.
    """

    _, gh, gw = patch_grid_shape(model)

    model.zero_grad(set_to_none=True)

    x_in = x.detach().requires_grad_(True)

    logits = forward_logits(
        model=model,
        x=x_in,
        task_id=task_id,
        cls_features=cls_features,
    )

    score = logits[0, target_class]
    score.backward()

    if x_in.grad is None:
        raise RuntimeError("No gradient on input image.")

    saliency = x_in.grad.abs().max(dim=1, keepdim=True)[0]
    saliency = F.adaptive_avg_pool2d(saliency, (gh, gw))

    cam_np = saliency[0, 0].detach().cpu().numpy()
    cam_np = normalize_cam(cam_np)

    stats = {
        "raw_min": float(cam_np.min()),
        "raw_max": float(cam_np.max()),
        "raw_mean": float(cam_np.mean()),
        "nonzero_percent": float((cam_np > 1e-6).mean() * 100.0),
    }

    return cam_np, (gh, gw), stats


# ------------------------------------------------------------
# 10. Compute CAM with chosen method
# ------------------------------------------------------------

def compute_cam(
    model: nn.Module,
    x: torch.Tensor,
    task_id: int,
    cls_features: Optional[torch.Tensor],
    target_class: int,
    method: str,
    hook_name: str,
) -> Tuple[np.ndarray, Tuple[int, int], str, Dict[str, float]]:
    """
    Compute CAM according to selected method.

    method:
        gradcam
        attention
        input
        auto
    """

    if method == "gradcam":
        cam, shape, stats = vit_grad_cam_patch_map(
            model=model,
            x=x,
            task_id=task_id,
            cls_features=cls_features,
            target_class=target_class,
            hook_name=hook_name,
        )
        return cam, shape, "gradcam", stats

    if method == "attention":
        cam, shape, stats = vit_attention_patch_map(
            model=model,
            x=x,
            task_id=task_id,
            cls_features=cls_features,
        )
        return cam, shape, "attention", stats

    if method == "input":
        cam, shape, stats = vit_input_gradient_patch_map(
            model=model,
            x=x,
            task_id=task_id,
            cls_features=cls_features,
            target_class=target_class,
        )
        return cam, shape, "input", stats

    if method == "auto":
        # Try Grad-CAM first.
        try:
            cam, shape, stats = vit_grad_cam_patch_map(
                model=model,
                x=x,
                task_id=task_id,
                cls_features=cls_features,
                target_class=target_class,
                hook_name=hook_name,
            )
            if float(cam.max()) > 1e-6 and float((cam > 1e-6).mean()) > 0.01:
                return cam, shape, "gradcam", stats
        except Exception as e:
            print(f"[Auto] Grad-CAM failed: {e}", file=sys.stderr)

        # Then attention.
        try:
            cam, shape, stats = vit_attention_patch_map(
                model=model,
                x=x,
                task_id=task_id,
                cls_features=cls_features,
            )
            if float(cam.max()) > 1e-6:
                return cam, shape, "attention", stats
        except Exception as e:
            print(f"[Auto] Attention failed: {e}", file=sys.stderr)

        # Last fallback: input gradients.
        cam, shape, stats = vit_input_gradient_patch_map(
            model=model,
            x=x,
            task_id=task_id,
            cls_features=cls_features,
            target_class=target_class,
        )
        return cam, shape, "input", stats

    raise ValueError(f"Unknown method: {method}")


# ------------------------------------------------------------
# 11. Visualization
# ------------------------------------------------------------

def save_cam_figure(
    x: torch.Tensor,
    cam_grid: np.ndarray,
    grid_shape: Tuple[int, int],
    method_used: str,
    pred_class: int,
    target_class: int,
    output_path: str,
    alpha: float = 0.45,
    percentile_norm: float = 99.0,
):
    """
    Save side-by-side figure:
        input image | heatmap | overlay
    """

    gh, gw = grid_shape

    h_img, w_img = int(x.shape[2]), int(x.shape[3])

    cam_t = torch.from_numpy(cam_grid).float().view(1, 1, gh, gw).to(x.device)

    cam_up = F.interpolate(
        cam_t,
        size=(h_img, w_img),
        mode="bilinear",
        align_corners=False,
    )

    cam_up = cam_up.squeeze().detach().cpu().numpy()
    cam_up = normalize_cam_percentile(cam_up, q=percentile_norm)

    rgb = denorm_to_uint8(x)

    heat = plt.cm.turbo(cam_up)[..., :3]
    heat = (heat * 255.0).astype(np.uint8)

    overlay = (alpha * heat + (1.0 - alpha) * rgb).astype(np.uint8)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(rgb)
    axes[0].set_title("Input tile")
    axes[0].axis("off")

    axes[1].imshow(cam_up, cmap="turbo", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Saliency ({method_used}, cls={target_class})")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(f"Overlay (pred={pred_class})")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)

    # Also save separate files for paper figure editing.
    base, ext = os.path.splitext(output_path)
    Image.fromarray(rgb).save(base + "_input.png")
    Image.fromarray(heat).save(base + "_heatmap.png")
    Image.fromarray(overlay).save(base + "_overlay.png")


# ------------------------------------------------------------
# 12. Batch Grad-CAM on test set (after Task 3)
# ------------------------------------------------------------

def eval_task_id_for_class(gt: int, class_mask: List[List[int]]) -> int:
    """Return engine.py task_id for a ground-truth class (which val split it belongs to)."""
    for task_id, scope in enumerate(class_mask):
        if int(gt) in scope:
            return task_id
    raise ValueError(f"Class {gt} not found in class_mask={class_mask}")


def run_single_tile_gradcam(
    model: nn.Module,
    original_model: Optional[nn.Module],
    train_args: Any,
    image_path: str,
    device: torch.device,
    eval_task_id: int,
    target_class: int,
    method: str,
    hook_name: str,
    input_size: int,
    out_path: str,
) -> Tuple[int, int]:
    """Run Grad-CAM on one tile; return (gt, pred)."""
    x = load_image_tensor(image_path, device=device, input_size=input_size)
    cls_features = get_cls_features(original_model, x)

    with torch.no_grad():
        logits_raw = forward_logits(model, x, eval_task_id, cls_features)
        logits, _ = apply_task_mask_if_needed(logits_raw, train_args, eval_task_id)
        pred_class = int(logits.argmax(dim=1).item())

    gt = int(Path(image_path).parent.name.split("_")[0])
    cam_target = target_class if target_class >= 0 else pred_class

    cam_grid, grid_shape, method_used, _ = compute_cam(
        model=model,
        x=x,
        task_id=eval_task_id,
        cls_features=cls_features,
        target_class=cam_target,
        method=method,
        hook_name=hook_name,
    )

    save_cam_figure(
        x=x,
        cam_grid=cam_grid,
        grid_shape=grid_shape,
        method_used=method_used,
        pred_class=pred_class,
        target_class=cam_target,
        output_path=out_path,
    )
    return gt, pred_class


def run_batch_test_gradcam(
    model: nn.Module,
    original_model: Optional[nn.Module],
    train_args: Any,
    data_path: str,
    out_dir: str,
    device: torch.device,
    trained_task_id: int = 2,
    eval_mode: str = "training",
    fixed_task_id: int = 2,
    target_class: int = -1,
    use_gt_target: bool = False,
    method: str = "gradcam",
    hook_name: str = "second_last_norm1",
    input_size: int = 224,
    class_id: int = -1,
    max_samples: int = -1,
    misclass_only: bool = False,
) -> None:
    """
    Generate Grad-CAM for NCT test tiles after Task 3.

    eval_mode=training (default): same as engine.py evaluate_till_now —
      classes 0-2 use task_id=0, 3-5 use task_id=1, 6-8 use task_id=2.
    eval_mode=full: all test tiles use fixed_task_id (usually 2).
    """
    class_mask = rebuild_class_mask(train_args)
    tfm = SequentialNCT.get_test_transform(input_size)
    ds = MyNCT(data_path, train=False, transform=tfm)

    if class_id >= 0:
        idx = [i for i, t in enumerate(ds.targets) if int(t) == class_id]
        ds = Subset(ds, idx)

    os.makedirs(out_dir, exist_ok=True)
    n_done = 0
    n_skip = 0

    def _path_and_gt(subset, index: int) -> Tuple[str, int]:
        if isinstance(subset, Subset):
            base_idx = int(subset.indices[index])
            path = str(subset.dataset.data[base_idx])
            gt = int(subset.dataset.targets[base_idx])
        else:
            path = str(subset.data[index])
            gt = int(subset.targets[index])
        return path, gt

    n_total = len(ds)
    limit_str = "ALL" if max_samples < 0 else str(max_samples)
    print(f"[Batch] test tiles={n_total}  eval_mode={eval_mode}  class_mask={class_mask}")

    for i in range(n_total):
        if max_samples >= 0 and n_done >= max_samples:
            break

        image_path, gt = _path_and_gt(ds, i)
        if eval_mode == "training":
            eval_task_id = eval_task_id_for_class(gt, class_mask)
            if eval_task_id > trained_task_id:
                continue
        else:
            eval_task_id = fixed_task_id

        # Quick forward to check pred (skip before expensive CAM if misclass_only)
        x = load_image_tensor(image_path, device=device, input_size=input_size)
        cls_features = get_cls_features(original_model, x)
        with torch.no_grad():
            logits_raw = forward_logits(model, x, eval_task_id, cls_features)
            logits, _ = apply_task_mask_if_needed(logits_raw, train_args, eval_task_id)
            pred_class = int(logits.argmax(dim=1).item())

        if misclass_only and pred_class == gt:
            n_skip += 1
            continue

        if use_gt_target:
            cam_target = gt
        elif target_class >= 0:
            cam_target = target_class
        else:
            cam_target = pred_class

        cam_grid, grid_shape, method_used, _ = compute_cam(
            model=model,
            x=x,
            task_id=eval_task_id,
            cls_features=cls_features,
            target_class=cam_target,
            method=method,
            hook_name=hook_name,
        )

        stem = Path(image_path).stem
        out_name = f"{stem}_gt{gt}_pred{pred_class}_cam{cam_target}.png"
        out_path = os.path.join(out_dir, out_name)

        save_cam_figure(
            x=x,
            cam_grid=cam_grid,
            grid_shape=grid_shape,
            method_used=method_used,
            pred_class=pred_class,
            target_class=cam_target,
            output_path=out_path,
        )
        n_done += 1
        if n_done % 10 == 0 or n_done == 1:
            print(f"  [{n_done}] {out_name}")

    print(f"[Batch Done] saved={n_done}  skipped={n_skip}  out_dir={out_dir}")


# ------------------------------------------------------------
# 13. Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="DualPrompt ViT Grad-CAM for NCT-CRC-HE-100K."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to task checkpoint, e.g. task3_checkpoint.pth.",
    )

    parser.add_argument(
        "--image",
        type=str,
        default="",
        help="Single tile path. Omit when using --data-path for batch mode.",
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="",
        help="NCT dataset root for batch test Grad-CAM (uses test/ split).",
    )

    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Output folder for batch Grad-CAM figures.",
    )

    parser.add_argument(
        "--trained-task-id",
        type=int,
        default=2,
        help="Last trained task (Task 3 = 2). Used in batch --eval-mode training.",
    )

    parser.add_argument(
        "--eval-mode",
        type=str,
        default="training",
        choices=["training", "full"],
        help="training = engine.py 3-split protocol; full = one task_id for all.",
    )

    parser.add_argument(
        "--class-id",
        type=int,
        default=-1,
        help="Batch mode: only this GT class (-1 = all).",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="Batch mode: max tiles to process (-1 = all).",
    )

    parser.add_argument(
        "--misclass-only",
        action="store_true",
        help="Batch mode: only misclassified tiles.",
    )

    parser.add_argument(
        "--use-gt-target",
        action="store_true",
        help="Use ground-truth class as CAM target (not prediction).",
    )

    parser.add_argument(
        "--task-id",
        type=int,
        default=2,
        help="Zero-indexed continual task id. Task 3 = 2.",
    )

    parser.add_argument(
        "--target-class",
        type=int,
        default=-1,
        help="CAM target class. -1 means use predicted class after optional task mask.",
    )

    parser.add_argument(
        "--method",
        type=str,
        default="gradcam",
        choices=["gradcam", "attention", "input", "auto"],
        help="CAM method. Use gradcam for paper Grad-CAM. Use attention only as attention saliency.",
    )

    parser.add_argument(
        "--hook",
        type=str,
        default="second_last_norm1",
        choices=[
            "final_norm",
            "last_norm1",
            "last_norm2",
            "second_last_norm1",
            "second_last_norm2",
            "last_block",
        ],
        help="ViT layer to hook for Grad-CAM.",
    )

    parser.add_argument(
        "--out-cam",
        type=str,
        default="gradcam_overlay.png",
        help="Output figure path.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device: cuda or cpu.",
    )

    parser.add_argument(
        "--input-size",
        type=int,
        default=224,
        help="Input image size.",
    )

    parser.add_argument(
        "--use-original-vit",
        action="store_true",
        help="Build frozen original ViT to extract cls_features, if your evaluation uses it.",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print debug information.",
    )

    args = parser.parse_args()

    batch_mode = bool(args.data_path and args.out_dir)
    if not batch_mode and not args.image:
        parser.error("Provide --image for one tile, or --data-path and --out-dir for batch mode.")
    if batch_mode and args.image:
        parser.error("Use either single --image or batch --data-path/--out-dir, not both.")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[Warning] CUDA is not available. Using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print("[Info] Device:", device)
    print("[Info] Checkpoint:", args.checkpoint)
    print("[Info] Task ID:", args.task_id)

    model, original_model, train_args = load_checkpoint_and_build_models(
        checkpoint_path=args.checkpoint,
        device=device,
        use_original_vit=args.use_original_vit,
    )

    if batch_mode:
        print("[Info] Batch mode: data-path=", args.data_path)
        print("[Info] Batch mode: out-dir=", args.out_dir)
        print("[Info] Batch mode: max-samples=", args.max_samples, "(<0 means all tiles)")
        run_batch_test_gradcam(
            model=model,
            original_model=original_model,
            train_args=train_args,
            data_path=args.data_path,
            out_dir=args.out_dir,
            device=device,
            trained_task_id=args.trained_task_id,
            eval_mode=args.eval_mode,
            fixed_task_id=args.task_id,
            target_class=args.target_class,
            use_gt_target=args.use_gt_target,
            method=args.method,
            hook_name=args.hook,
            input_size=args.input_size,
            class_id=args.class_id,
            max_samples=args.max_samples,
            misclass_only=args.misclass_only,
        )
        return

    print("[Info] Image:", args.image)

    x = load_image_tensor(
        image_path=args.image,
        device=device,
        input_size=args.input_size,
    )

    cls_features = get_cls_features(original_model, x)

    # Forward once for prediction.
    with torch.no_grad():
        logits_raw = forward_logits(
            model=model,
            x=x,
            task_id=args.task_id,
            cls_features=cls_features,
        )

        logits, allowed_classes = apply_task_mask_if_needed(
            logits=logits_raw,
            train_args=train_args,
            task_id=args.task_id,
        )

        pred_class = int(logits.argmax(dim=1).item())

    target_class = int(args.target_class) if args.target_class >= 0 else pred_class

    if args.debug:
        print("========== Debug Info ==========")
        print("task_inc:", bool(getattr(train_args, "task_inc", False)))
        print("nb_classes:", getattr(train_args, "nb_classes", None))
        print("num_tasks:", getattr(train_args, "num_tasks", None))
        print("class_mask:", rebuild_class_mask(train_args))
        print("allowed_classes for current task:", allowed_classes)
        print("pred_class after optional mask:", pred_class)
        print("target_class for CAM:", target_class)
        print("raw logits:", logits_raw.detach().cpu().numpy())
        print("masked logits:", logits.detach().cpu().numpy())
        print("method:", args.method)
        print("hook:", args.hook)
        print("================================")

    cam_grid, grid_shape, method_used, stats = compute_cam(
        model=model,
        x=x,
        task_id=args.task_id,
        cls_features=cls_features,
        target_class=target_class,
        method=args.method,
        hook_name=args.hook,
    )

    if args.debug:
        print("========== CAM Stats ==========")
        print("method_used:", method_used)
        print("grid_shape:", grid_shape)
        for k, v in stats.items():
            print(f"{k}: {v}")
        print("cam_grid min:", float(cam_grid.min()))
        print("cam_grid max:", float(cam_grid.max()))
        print("cam_grid mean:", float(cam_grid.mean()))
        print("cam_grid nonzero%:", float((cam_grid > 1e-6).mean() * 100.0))
        print("===============================")

    save_cam_figure(
        x=x,
        cam_grid=cam_grid,
        grid_shape=grid_shape,
        method_used=method_used,
        pred_class=pred_class,
        target_class=target_class,
        output_path=args.out_cam,
        alpha=0.45,
        percentile_norm=99.0,
    )

    print(f"[Done] Saved CAM figure: {args.out_cam}")
    print(f"[Done] Saved separate files:")
    base, _ = os.path.splitext(args.out_cam)
    print("  ", base + "_input.png")
    print("  ", base + "_heatmap.png")
    print("  ", base + "_overlay.png")
    print(
        f"[Result] pred_class={pred_class}, target_class={target_class}, "
        f"method_used={method_used}"
    )

    if method_used == "attention":
        print(
            "[Note] This output is attention-based saliency, not Grad-CAM. "
            "For paper Grad-CAM, use --method gradcam."
        )


if __name__ == "__main__":
    main()