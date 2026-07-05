# ------------------------------------------
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
# ------------------------------------------
# Modification:
# Added code for dualprompt implementation
# -- Jaeho Lee, dlwogh9344@khu.ac.kr
# ------------------------------------------
import sys
import os
import argparse
import datetime
import random
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn

from pathlib import Path

from timm.models import create_model
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer

from datasets import build_continual_dataloader
#from engine import * #the last successful file for running my autosearch method
from engine_perClassAcc import * #I add the code to print out each class accuracy and save the ground truth and predicted values into file.
import models
import utils

import warnings
warnings.filterwarnings('ignore', 'Argument interpolation should be of type InterpolationMode instead of int')

def create_optimizer_with_alpha_lr_scale(args, model):
    #Purpose: Build the optimizer as usual, then put only alpha_g_raw and alpha_e_raw in a second param group with a smaller learning rate.
    """Create optimizer; use a smaller LR for alpha params (alpha_g_raw, alpha_e_raw) to stabilize layer selection in Task 1."""
    optimizer = create_optimizer(args, model)
    #1. Call create_optimizer(args, model) (same as before).
    #If the model has no alpha_g_raw / alpha_e_raw or they are frozen, return that optimizer unchanged.
    if not (hasattr(model, 'alpha_g_raw') and hasattr(model, 'alpha_e_raw')):
        return optimizer
    a_g, a_e = model.alpha_g_raw, model.alpha_e_raw
    #Otherwise, remove alpha_g_raw and alpha_e_raw from the first param group and put them in a new group.
    if not (a_g.requires_grad and a_e.requires_grad):#If alpha_g_raw and alpha_e_raw are not trainable, return the optimizer unchanged.
        print("the new program does not work since Alpha parameters are frozen, skipping alpha LR scaling")
        return optimizer
    #Alpha gates control which layers use G/E; training them with a smaller LR keeps layer selection stable and avoids alpha changing too fast compared to the rest of the model.
    alpha_params = [a_g, a_e]
    alpha_params_ids = {id(p) for p in alpha_params}

    base_lr = optimizer.param_groups[0]['lr']
    alpha_lr_scale = getattr(args, 'alpha_lr_scale', 0.1)
    #Set the new learning rate for alpha_g_raw and alpha_e_raw in the new group.
    other_params = [p for p in optimizer.param_groups[0]['params'] if id(p) not in alpha_params_ids]

    optimizer.param_groups[0]['params'] = other_params
    new_group = {k: v for k, v in optimizer.param_groups[0].items() if k not in ('params', 'lr')}
    new_group['params'] = alpha_params
    new_group['lr'] = base_lr * alpha_lr_scale
    optimizer.add_param_group(new_group)
    print(f'Alpha params use LR = {base_lr * alpha_lr_scale:.6f} (base_lr * {alpha_lr_scale})')
    return optimizer

def main(args):
    utils.init_distributed_mode(args)

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cudnn.benchmark = True

    data_loader, class_mask = build_continual_dataloader(args)

    print(f"Creating original model: {args.model}")
    #frozen vanilla ViT used only for feature extraction, no prompts (G-prompt or E-prompt)
    #Not trained
    original_model = create_model(
        args.model,
        pretrained=args.pretrained,
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        drop_block_rate=None,
    )

    print(f"Creating model: {args.model}")
    #trainable DualPrompt model, Includes G-prompt and E-prompt, Prompts are trainable
    model = create_model(
        args.model,
        pretrained=args.pretrained,
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        drop_block_rate=None,
        prompt_length=args.length,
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
        use_g_prompt=args.use_g_prompt,
        g_prompt_length=args.g_prompt_length,
        g_prompt_layer_idx=args.g_prompt_layer_idx,
        use_prefix_tune_for_g_prompt=args.use_prefix_tune_for_g_prompt,
        use_e_prompt=args.use_e_prompt,
        e_prompt_layer_idx=args.e_prompt_layer_idx,
        use_prefix_tune_for_e_prompt=args.use_prefix_tune_for_e_prompt,
        same_key_value=args.same_key_value,
        #alpha_threshold=getattr(args, 'alpha_threshold',0.1),
        #gate_temperature = getattr(args,'gate_temperature',0.5),
    )
    original_model.to(device)
    model.to(device)  

    if args.freeze:
        # all parameters are frozen for original vit model
        for p in original_model.parameters():
            p.requires_grad = False
        
        # freeze args.freeze[blocks, patch_embed, cls_token] parameters
        for n, p in model.named_parameters():
            if n.startswith(tuple(args.freeze)):
                p.requires_grad = False
    
    print(args)

    if args.eval:
        acc_matrix = np.zeros((args.num_tasks, args.num_tasks))

        for task_id in range(args.num_tasks):
            checkpoint_path = os.path.join(args.output_dir, 'checkpoint/task{}_checkpoint.pth'.format(task_id+1))
            if os.path.exists(checkpoint_path):
                print('Loading checkpoint from:', checkpoint_path)
                checkpoint = torch.load(checkpoint_path)
                model.load_state_dict(checkpoint['model'])
            else:
                print('No checkpoint found at:', checkpoint_path)
                return
            _ = evaluate_till_now(model, original_model, data_loader, device, 
                                            task_id, class_mask, acc_matrix, args,)
        
        return

    model_without_ddp = model
    if args.distributed:
        #model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model = torch.nn.parallel.DistributedDataParallel(
            model, 
            device_ids=[args.gpu],
            find_unused_parameters=True
        )
        model_without_ddp = model.module
    
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    if args.unscale_lr:
        global_batch_size = args.batch_size
    else:
        global_batch_size = args.batch_size * args.world_size
    args.lr = args.lr * global_batch_size / 256.0
    
    
    optimizer = create_optimizer(args, model_without_ddp)

    if args.sched != 'constant':
        lr_scheduler, _ = create_scheduler(args, optimizer)
    elif args.sched == 'constant':
        lr_scheduler = None

    criterion = torch.nn.CrossEntropyLoss().to(device)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()

    train_and_evaluate(model, model_without_ddp, original_model,
                    criterion, data_loader, optimizer, lr_scheduler,
                    device, class_mask, args)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print(f"Total training time: {total_time_str}")

if __name__ == '__main__':
    try:
        parser = argparse.ArgumentParser('DualPrompt training and evaluation configs')
        
        # Parse known args to get the config argument
        known_args, unknown_args = parser.parse_known_args()
        
        # Get the config from unknown args (first positional argument)
        if unknown_args and len(unknown_args) > 0:
            config = unknown_args[0]
        else:
            print("ERROR: Missing required config argument: 'cifar100_dualprompt' or 'imr_dualprompt'", file=sys.stderr)
            print(f"Unknown args: {unknown_args}", file=sys.stderr)
            print(f"Known args: {known_args}", file=sys.stderr)
            sys.exit(1)

        subparser = parser.add_subparsers(dest='subparser_name', required=True)

        if config == 'cifar100_dualprompt':
            from configs.cifar100_dualprompt import get_args_parser
            config_parser = subparser.add_parser('cifar100_dualprompt', help='Split-CIFAR100 DualPrompt configs')
        elif config == 'imr_dualprompt':
            from configs.imr_dualprompt import get_args_parser
            config_parser = subparser.add_parser('imr_dualprompt', help='Split-ImageNet-R DualPrompt configs')
        elif config == 'nct_dualprompt':
            from configs.nct_dualprompt import get_args_parser
            config_parser = subparser.add_parser('nct_dualprompt', help='Split-NCT DualPrompt configs')
        else:
            print(f"ERROR: Unknown config: {config}. Must be 'cifar100_dualprompt', 'imr_dualprompt', or 'nct_dualprompt'", file=sys.stderr)
            sys.exit(1)
            
        get_args_parser(config_parser)

        args = parser.parse_args()
        
        if args.output_dir:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        
        main(args)
        
    except Exception as e:
        import traceback
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    
    sys.exit(0)