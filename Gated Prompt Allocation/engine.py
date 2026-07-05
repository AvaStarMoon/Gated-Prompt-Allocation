# ------------------------------------------
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
# ------------------------------------------
# Modification:
# Added code for dualprompt implementation
# -- Jaeho Lee, dlwogh9344@khu.ac.kr
# ------------------------------------------
"""
Train and eval functions used in main.py
"""
import math
import sys
import os
import time
import datetime
import json
from typing import Iterable
from pathlib import Path

import torch

import numpy as np

from timm.utils import accuracy
from timm.optim import create_optimizer

import utils
from alpha_values_utils import print_alpha_values, print_alpha_values_for_plotting

from main import create_optimizer_with_alpha_lr_scale

import csv

# ---------------------------------------------------------------------------
# Evaluation block (evaluate / evaluate_till_now / CSV saving) is kept in sync
# with engine_current_inserver.py. Training uses L1 sparsity here; inserver uses L2.
# ---------------------------------------------------------------------------


def _task_micro_accuracy_from_rows(per_class_rows):
    """Overall task Acc@1 = sum(correct) / sum(total) over classes with samples."""
    correct = 0
    total = 0
    for row in per_class_rows:
        note = row[9] if len(row) > 9 else ""
        if note == "no_samples":
            continue
        correct += int(row[7])
        total += int(row[8])
    return (correct / total) if total > 0 else float("nan")


def _save_final_matrix_column_per_class(final_col_summaries, acc_matrix, args):
    """
    Write one CSV for the last column of the accuracy matrix (after all tasks trained).
    Each row is per-class; task_overall_accuracy matches acc_matrix[eval_task, last_task].
    """
    if not final_col_summaries or not args.output_dir:
        return

    seed_val = getattr(args, "seed", None)
    seed_prefix = f"seed_{seed_val}_" if seed_val is not None else "seedNA_"
    last_task_id = args.num_tasks - 1
    save_dir = os.path.join(args.output_dir, "predictions")
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(
        save_dir,
        f"{seed_prefix}afterTask{last_task_id + 1}_FINAL_MATRIX_COLUMN_per_class_accuracy.csv",
    )

    all_rows = []
    print("\n" + "=" * 80)
    print(
        f"FINAL MATRIX COLUMN per-class accuracy "
        f"(col=after Task {last_task_id + 1}, rows=eval Task 1..{last_task_id + 1})"
    )
    print("=" * 80)

    for summary in final_col_summaries:
        if summary is None:
            continue
        eval_task_id = summary["eval_task_id"]
        per_class_rows = summary["per_class_rows"]
        task_micro = _task_micro_accuracy_from_rows(per_class_rows)
        matrix_acc = acc_matrix[eval_task_id, last_task_id]
        print(
            f"  Eval Task {eval_task_id + 1}: matrix Acc@1 = {matrix_acc:.4f}, "
            f"from per-class = {task_micro:.4f}"
        )
        for row in per_class_rows:
            all_rows.append(
                [
                    seed_val,
                    last_task_id,
                    last_task_id + 1,
                    eval_task_id,
                    eval_task_id + 1,
                    row[5],  # class_id
                    row[6],  # accuracy
                    row[7],  # correct
                    row[8],  # total
                    row[9] if len(row) > 9 else "",
                    f"{task_micro:.6f}",
                    f"{matrix_acc:.6f}",
                ]
            )

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "seed",
                "after_training_task_id",
                "after_training_task_1based",
                "eval_split_task_id",
                "eval_split_task_1based",
                "class_id",
                "accuracy",
                "correct",
                "total",
                "note",
                "task_overall_accuracy",
                "matrix_last_column_acc",
            ]
        )
        w.writerows(all_rows)
    print(f"Saved FINAL MATRIX COLUMN per-class accuracy to {out_path}")
    print("=" * 80 + "\n")


def train_one_epoch(model: torch.nn.Module, original_model: torch.nn.Module, 
                    criterion, data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0,
                    set_training_mode=True, task_id=-1, class_mask=None, args = None,):

    model.train(set_training_mode)
    original_model.eval()

    if args.distributed and utils.get_world_size() > 1:
        data_loader.sampler.set_epoch(epoch)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('Lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('Loss', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    header = f'Train: Epoch[{epoch+1:{int(math.log10(args.epochs))+1}}/{args.epochs}]'
    
    for input, target in metric_logger.log_every(data_loader, args.print_freq, header):
        input = input.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.no_grad():
            if original_model is not None:
                output = original_model(input)
                cls_features = output['pre_logits']#extract features from the original model
            else:
                cls_features = None
        #
        output = model(input, task_id=task_id, cls_features=cls_features, train=set_training_mode)
        logits = output['logits']

        # here is the trick to mask out classes of non-current tasks
        if args.train_mask and class_mask is not None:
            mask = class_mask[task_id]#get classes for the current task
            not_mask = np.setdiff1d(np.arange(args.nb_classes), mask)#create a mask for the non-current tasks
            not_mask = torch.tensor(not_mask, dtype=torch.int64).to(device)#convert the mask to a tensor
            logits = logits.index_fill(dim=1, index=not_mask, value=float('-inf'))

        loss = criterion(logits, target) # base criterion (CrossEntropyLoss) - L_cls
        
        # L_match: pull constraint loss (if enabled)
        if args.pull_constraint and 'reduce_sim' in output:
            loss = loss - args.pull_constraint_coeff * output['reduce_sim']
            #'reduce_sim' is the average similarity between the input features and the selected prompt keys for the task t
            #coeff is lamda in L_match, q(x) is feature for CLS embedding of input i, k_t is the key from prompt embedding for the task t
            #cosin similarity (q(x),k_t) sum up the similariity from each samples and get the average similarity for the task t
        
        # L_sparse: L1 regularization on alpha_G and alpha_E
        # L_sparse = lambda_G * sum(|alpha_G|) + lambda_E * sum(|alpha_E|)
        #The code uses Python's built-in hasattr() function to check if the model has the method.
        if hasattr(model, 'get_alpha_values'): #in vision_transformer.py file, it defines get_alpha_values function to return alpha_G and alpha_E
            alpha_values = model.get_alpha_values()
            alpha_G = alpha_values['alpha_G']  # [depth]
            alpha_E = alpha_values['alpha_E']  # [depth]
            
            if alpha_G is not None and alpha_E is not None:
                # L1 regularization: sum of absolute values
                l1_g = torch.sum(torch.abs(alpha_G))
                l1_e = torch.sum(torch.abs(alpha_E))
                
                # Get lambda values from args (default to 0.01 if not provided)
                lambda_g = getattr(args, 'lambda_g', 0.01)
                lambda_e = getattr(args, 'lambda_e', 0.01)
                
                l_sparse = lambda_g * l1_g + lambda_e * l1_e
                loss = loss + l_sparse

        acc1, acc5 = accuracy(logits, target, topk=(1, 5))

        if not math.isfinite(loss.item()):
            print("Loss is {}, stopping training".format(loss.item()))
            sys.exit(1)

        optimizer.zero_grad()
        loss.backward() 
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        torch.cuda.synchronize()
        metric_logger.update(Loss=loss.item())
        metric_logger.update(Lr=optimizer.param_groups[0]["lr"])
        metric_logger.meters['Acc@1'].update(acc1.item(), n=input.shape[0])
        metric_logger.meters['Acc@5'].update(acc5.item(), n=input.shape[0])
        
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, original_model: torch.nn.Module, data_loader,
            device, task_id=-1, class_mask=None, args=None,
            trained_until_task_id=None, return_per_class=False,):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test: [Task {}]'.format(task_id + 1)

    model.eval()
    original_model.eval()

    all_targets = []
    all_predicted_classes = []
    all_probabilities = []

    with torch.no_grad():
        for input, target in metric_logger.log_every(data_loader, args.print_freq, header):
            input = input.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            if original_model is not None:
                output = original_model(input)
                cls_features = output['pre_logits']
            else:
                cls_features = None

            output = model(input, task_id=task_id, cls_features=cls_features)
            logits = output['logits']

            if args.task_inc and class_mask is not None:
                mask = class_mask[task_id]
                mask = torch.tensor(mask, dtype=torch.int64).to(device)
                logits_mask = torch.ones_like(logits, device=device) * float('-inf')
                logits_mask = logits_mask.index_fill(1, mask, 0.0)
                logits = logits + logits_mask

            loss = criterion(logits, target)

            acc1, acc5 = accuracy(logits, target, topk=(1, 5))

            metric_logger.meters['Loss'].update(loss.item())
            metric_logger.meters['Acc@1'].update(acc1.item(), n=input.shape[0])
            metric_logger.meters['Acc@5'].update(acc5.item(), n=input.shape[0])

            probabilities = torch.softmax(logits, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1)
            all_targets.append(target.detach().cpu())
            all_predicted_classes.append(predicted_class.detach().cpu())
            all_probabilities.append(probabilities.detach().cpu())

    all_targets = torch.cat(all_targets, dim=0).numpy()
    all_predicted_classes = torch.cat(all_predicted_classes, dim=0).numpy()
    all_probabilities = torch.cat(all_probabilities, dim=0).numpy()
    num_classes = args.nb_classes

    seed_val = getattr(args, "seed", None)
    seed_prefix = f"seed_{seed_val}_" if seed_val is not None else "seedNA_"
    ckpt_prefix = (
        f"afterTask{trained_until_task_id + 1}_"
        if trained_until_task_id is not None
        else ""
    )
    split_prefix = f"evalSplitTask{task_id + 1}_"

    if args.output_dir and utils.is_main_process():
        save_dir = os.path.join(args.output_dir, "predictions")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(
            save_dir,
            f"{seed_prefix}{ckpt_prefix}{split_prefix}y_true_pred.csv",
        )
        with open(save_path, 'w', newline="") as f:
            writer = csv.writer(f)
            writer.writerow(['y_true', 'y_pred'])
            for y_true, y_pred in zip(all_targets, all_predicted_classes):
                writer.writerow([y_true, y_pred])
        print(f"Saved y_true and y_pred to {save_path}")

        prob_path = os.path.join(
            save_dir,
            f"{seed_prefix}{ckpt_prefix}{split_prefix}y_true_pred_probs.csv",
        )
        with open(prob_path, 'w', newline="") as f:
            writer = csv.writer(f)
            prob_header = ['y_true', 'y_pred'] + [f'prob_{i}' for i in range(num_classes)]
            writer.writerow(prob_header)
            for y_true, y_pred, prob_row in zip(
                all_targets, all_predicted_classes, all_probabilities
            ):
                writer.writerow(
                    [int(y_true), int(y_pred)] + [float(p) for p in prob_row.tolist()]
                )
        print(f"Saved y_true, y_pred, and probabilities to {prob_path}")

    per_class_rows = []
    per_class_summary = None
    if utils.is_main_process():
        if getattr(args, "task_inc", False) and class_mask is not None:
            class_ids = list(class_mask[task_id])
        else:
            class_ids = list(range(num_classes))
        present_in_split = sorted(set(np.unique(all_targets).astype(int).tolist()))
        if trained_until_task_id is not None:
            print(
                f"\nPer-class accuracy — matrix cell [row=eval Task {task_id + 1} val, "
                f"col=after training Task {trained_until_task_id + 1}] "
                f"(eval task_id={task_id}, trained_until_task_id={trained_until_task_id}):"
            )
        else:
            print(f"\nPer-class accuracy (task_id={task_id} / Task {task_id + 1}):")
        print(f"  Logits / mask class ids: {class_ids}")
        print(f"  Labels actually in this val split: {present_in_split}")
        for class_id in class_ids:
            mask = (all_targets == class_id)
            total_samples = int(mask.sum())
            if total_samples == 0:
                per_class_rows.append(
                    [
                        seed_val,
                        trained_until_task_id if trained_until_task_id is not None else "",
                        (trained_until_task_id + 1) if trained_until_task_id is not None else "",
                        task_id,
                        task_id + 1,
                        class_id,
                        "",
                        0,
                        0,
                        "no_samples",
                    ]
                )
                continue
            correct = int(((all_predicted_classes == class_id) & mask).sum())
            acc_c = correct / total_samples
            print(f"  Task {task_id + 1}  class_id={class_id}: Acc = {acc_c:.4f}  (correct={correct}, total={total_samples})")
            per_class_rows.append(
                [
                    seed_val,
                    trained_until_task_id if trained_until_task_id is not None else "",
                    (trained_until_task_id + 1) if trained_until_task_id is not None else "",
                    task_id,
                    task_id + 1,
                    class_id,
                    f"{acc_c:.6f}",
                    correct,
                    total_samples,
                    "",
                ]
            )
        no_sample_ids = [c for c in class_ids if c not in present_in_split]
        if no_sample_ids:
            print(f"  (No val samples for class ids {no_sample_ids} — expected when each task's val only "
                  f"includes that task's classes; see CSV rows with note=no_samples.)")

        if args.output_dir:
            save_dir = os.path.join(args.output_dir, "predictions")
            os.makedirs(save_dir, exist_ok=True)
            acc_csv_path = os.path.join(
                save_dir,
                f"{seed_prefix}{ckpt_prefix}{split_prefix}per_class_accuracy.csv",
            )
            with open(acc_csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "seed",
                        "after_training_task_id",
                        "after_training_task_1based",
                        "eval_split_task_id",
                        "eval_split_task_1based",
                        "class_id",
                        "accuracy",
                        "correct",
                        "total",
                        "note",
                    ]
                )
                w.writerows(per_class_rows)
            print(f"Saved per-class accuracy to {acc_csv_path}")

        per_class_summary = {
            "eval_task_id": task_id,
            "trained_until_task_id": trained_until_task_id,
            "per_class_rows": per_class_rows,
        }

    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.meters['Acc@1'], top5=metric_logger.meters['Acc@5'], losses=metric_logger.meters['Loss']))

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if return_per_class:
        return stats, per_class_summary
    return stats


@torch.no_grad()
def evaluate_till_now(model: torch.nn.Module, original_model: torch.nn.Module, data_loader, 
                    device, task_id=-1, class_mask=None, acc_matrix=None, args=None,):
    stat_matrix = np.zeros((3, args.num_tasks)) # 3 for Acc@1, Acc@5, Loss

    print("\n" + "="*80)
    print(f"Evaluation after training Task {task_id+1}")
    print("="*80)
    
    capture_final_column = (task_id == args.num_tasks - 1)
    final_col_summaries = []

    for i in range(task_id+1):
        if capture_final_column:
            test_stats, per_class_summary = evaluate(
                model=model,
                original_model=original_model,
                data_loader=data_loader[i]['val'],
                device=device,
                task_id=i,
                class_mask=class_mask,
                args=args,
                trained_until_task_id=task_id,
                return_per_class=True,
            )
            final_col_summaries.append(per_class_summary)
        else:
            test_stats = evaluate(
                model=model,
                original_model=original_model,
                data_loader=data_loader[i]['val'],
                device=device,
                task_id=i,
                class_mask=class_mask,
                args=args,
                trained_until_task_id=task_id,
            )

        stat_matrix[0, i] = test_stats['Acc@1']
        stat_matrix[1, i] = test_stats['Acc@5']
        stat_matrix[2, i] = test_stats['Loss']

        acc_matrix[i, task_id] = test_stats['Acc@1']
        
        # Print per-task accuracy
        print(f"Task {i+1} Accuracy: Acc@1: {test_stats['Acc@1']:.4f} | Acc@5: {test_stats['Acc@5']:.4f} | Loss: {test_stats['Loss']:.4f}")
    
    avg_stat = np.divide(np.sum(stat_matrix, axis=1), task_id+1)

    diagonal = np.diag(acc_matrix)

    # Print the accuracy matrix
    print("\nAccuracy Matrix (rows=task evaluated, cols=task trained):")
    print("      ", end="")
    for j in range(task_id+1):
        print(f"Task{j+1:2d}  ", end="")
    print()
    for i in range(task_id+1):
        print(f"Task{i+1:2d}  ", end="")
        for j in range(task_id+1):
            if acc_matrix[i, j] > 0:
                print(f"{acc_matrix[i, j]:.4f} ", end="")
            else:
                print("  -     ", end="")
        print()
    print()

    result_str = "\n[Average accuracy till task{}]\tAcc@1: {:.4f}\tAcc@5: {:.4f}\tLoss: {:.4f}".format(task_id+1, avg_stat[0], avg_stat[1], avg_stat[2])
    if task_id > 0:
        forgetting = np.mean((np.max(acc_matrix, axis=1) -
                            acc_matrix[:, task_id])[:task_id])
        backward = np.mean((acc_matrix[:, task_id] - diagonal)[:task_id])

        result_str += "\tForgetting: {:.4f}\tBackward: {:.4f}".format(forgetting, backward)
    print(result_str)
    print("="*80 + "\n")

    if capture_final_column and utils.is_main_process():
        _save_final_matrix_column_per_class(final_col_summaries, acc_matrix, args)

    return test_stats

def train_and_evaluate(model: torch.nn.Module, model_without_ddp: torch.nn.Module, original_model: torch.nn.Module, 
                    criterion, data_loader: Iterable, optimizer: torch.optim.Optimizer, lr_scheduler, device: torch.device, 
                    class_mask=None, args = None,):

    # create matrix to save end-of-task accuracies 
    acc_matrix = np.zeros((args.num_tasks, args.num_tasks))
    
    total_training_time = 0

    for task_id in range(args.num_tasks):
        task_start_time = time.time()
        print(f"\n{'='*80}")
        print(f"Starting Training for Task {task_id+1}/{args.num_tasks}")
        print(f"{'='*80}")
        
         # Print alpha values at the start of each task
        try:
            from alpha_values_utils import print_alpha_values
            if hasattr(model_without_ddp, 'get_alpha_values') or hasattr(model_without_ddp, 'alpha_g_raw'):
                print_alpha_values(model_without_ddp)
        except ImportError:
            # Fallback to method if utility not available
            if hasattr(model_without_ddp, 'print_alpha_values'):
                model_without_ddp.print_alpha_values()

        # Transfer previous learned prompt params to the new prompt
        if args.prompt_pool and args.shared_prompt_pool:
            if task_id > 0:
                prev_start = (task_id - 1) * args.top_k
                prev_end = task_id * args.top_k

                cur_start = prev_end
                cur_end = (task_id + 1) * args.top_k

                if (prev_end > args.size) or (cur_end > args.size):
                    pass
                else:
                    cur_idx = (slice(None), slice(None), slice(cur_start, cur_end)) if args.use_prefix_tune_for_e_prompt else (slice(None), slice(cur_start, cur_end))
                    prev_idx = (slice(None), slice(None), slice(prev_start, prev_end)) if args.use_prefix_tune_for_e_prompt else (slice(None), slice(prev_start, prev_end))

                    with torch.no_grad():
                        if args.distributed:
                            if model.module.e_prompt.prompt.grad is not None:
                                model.module.e_prompt.prompt.grad.zero_()
                            model.module.e_prompt.prompt[cur_idx] = model.module.e_prompt.prompt[prev_idx]
                            optimizer.param_groups[0]['params'] = model.module.parameters()
                        else:
                            if model.e_prompt.prompt.grad is not None:
                                model.e_prompt.prompt.grad.zero_()
                            model.e_prompt.prompt[cur_idx] = model.e_prompt.prompt[prev_idx]
                            optimizer.param_groups[0]['params'] = model.parameters()
                    
        # Transfer previous learned prompt param keys to the new prompt
        if args.prompt_pool and args.shared_prompt_key:
            if task_id > 0:
                prev_start = (task_id - 1) * args.top_k
                prev_end = task_id * args.top_k

                cur_start = prev_end
                cur_end = (task_id + 1) * args.top_k

                with torch.no_grad():
                    if args.distributed:
                        model.module.e_prompt.prompt_key.grad.zero_()
                        model.module.e_prompt.prompt_key[cur_idx] = model.module.e_prompt.prompt_key[prev_idx]
                        optimizer.param_groups[0]['params'] = model.module.parameters()
                    else:
                        model.e_prompt.prompt_key.grad.zero_()
                        model.e_prompt.prompt_key[cur_idx] = model.e_prompt.prompt_key[prev_idx]
                        optimizer.param_groups[0]['params'] = model.parameters()
     
        # Create new optimizer for each task to clear optimizer status
        if task_id > 0 and args.reinit_optimizer:
            #optimizer = create_optimizer(args, model)
            optimizer = create_optimizer_with_alpha_lr_scale(args, model_without_ddp)
        
        for epoch in range(args.epochs):            
            train_stats = train_one_epoch(model=model, original_model=original_model, criterion=criterion, 
                                        data_loader=data_loader[task_id]['train'], optimizer=optimizer, 
                                        device=device, epoch=epoch, max_norm=args.clip_grad, 
                                        set_training_mode=True, task_id=task_id, class_mask=class_mask, args=args,)
            
            if lr_scheduler:
                lr_scheduler.step(epoch)

        test_stats = evaluate_till_now(model=model, original_model=original_model, data_loader=data_loader, device=device, 
                                    task_id=task_id, class_mask=class_mask, acc_matrix=acc_matrix, args=args)
        
        task_time = time.time() - task_start_time
        total_training_time += task_time
        task_time_str = str(datetime.timedelta(seconds=int(task_time)))
        print(f"\nTask {task_id+1} training time: {task_time_str}")
        print(f"Total training time so far: {str(datetime.timedelta(seconds=int(total_training_time)))}")
        print(f"{'='*80}\n")
        if args.output_dir and utils.is_main_process():
            Path(os.path.join(args.output_dir, 'checkpoint')).mkdir(parents=True, exist_ok=True)
            
            checkpoint_path = os.path.join(args.output_dir, 'checkpoint/task{}_checkpoint.pth'.format(task_id+1))
            state_dict = {
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'args': args,
                }
            if args.sched is not None and args.sched != 'constant':
                state_dict['lr_scheduler'] = lr_scheduler.state_dict()
            
            utils.save_on_master(state_dict, checkpoint_path)

            try:
                if hasattr(model_without_ddp, 'get_alpha_values') or hasattr(model_without_ddp, 'alpha_g_raw'):
                    alpha_csv_path = os.path.join(args.output_dir, f'alpha_task{task_id+1}.csv')
                    print_alpha_values_for_plotting(model_without_ddp, save_to_file=alpha_csv_path)
            except Exception as e:
                print(f"Warning: failed to save alpha values for task {task_id+1}: {e}")

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
            **{f'test_{k}': v for k, v in test_stats.items()},
            'epoch': epoch,}

        if args.output_dir and utils.is_main_process():
            with open(os.path.join(args.output_dir, '{}_stats.txt'.format(datetime.datetime.now().strftime('log_%Y_%m_%d_%H_%M'))), 'a') as f:
                f.write(json.dumps(log_stats) + '\n')
    
    # Print final complete accuracy matrix after all tasks
    print("\n" + "="*80)
    print("FINAL ACCURACY MATRIX (rows=task evaluated, cols=task trained)")
    print("="*80)
    print("      ", end="")
    for j in range(args.num_tasks):
        print(f"Task{j+1:2d}  ", end="")
    print()
    for i in range(args.num_tasks):
        print(f"Task{i+1:2d}  ", end="")
        for j in range(args.num_tasks):
            if acc_matrix[i, j] > 0:
                print(f"{acc_matrix[i, j]:.4f} ", end="")
            else:
                print("  -     ", end="")
        print()
    
    # Print summary statistics
    diagonal = np.diag(acc_matrix)
    final_avg = np.mean(diagonal)
    if args.num_tasks > 1:
        final_forgetting = np.mean((np.max(acc_matrix, axis=1) - acc_matrix[:, args.num_tasks-1])[:args.num_tasks-1])
        final_backward = np.mean((acc_matrix[:, args.num_tasks-1] - diagonal)[:args.num_tasks-1])
        print(f"\nFinal Average Accuracy (diagonal): {final_avg:.4f}")
        print(f"Final Forgetting: {final_forgetting:.4f}")
        print(f"Final Backward Transfer: {final_backward:.4f}")
    else:
        print(f"\nFinal Average Accuracy: {final_avg:.4f}")
    print("="*80 + "\n")