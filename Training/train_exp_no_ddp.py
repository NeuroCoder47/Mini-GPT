import os
import numpy as np
from model_GPT import *
import torch.nn as nn
import torch.optim as optim
import torch
from torch.utils.data import DataLoader
import math
import time
from torch.amp import autocast
from datatrove.utils.dataset import DatatroveFolderDataset
from pathlib import Path
import torch.nn.functional as F

script_path = Path(__file__).resolve()
current_dir = script_path.parent
output_file = Path(current_dir)/ "paths.txt"
text = output_file.read_text(encoding="utf-8")
lines = text.splitlines()
 

out_dir = Path(lines[3])
train_data_dir = Path(lines[1])/"output_train"
val_data_dir =Path(lines[1])/"output_test"  


batch_size = 4
block_size = 512
n_layer = 11
n_head = 6
n_embd = 768
dropout = 0.0             
max_iters = 2360         
weight_decay = 0.1
learning_rate = 1.5e-3      
min_lr = 7.5e-5            
lr_decay_iters = max_iters
vocab_size   = 32768
max_batch_size = 1024    
warmup_iters = 100
warmdown_ratio = 0.65
token_size = 2
num_workers = 2
best_val_loss = float('inf')
tokens_seen = 0

IGNORE_INDEX = -100                                                   

def get_batch(split, train_iter, val_iter):

    iterator = train_iter if split == 'train' else val_iter
    
    batch = next(iterator)
    input_ids = batch['input_ids']  
    positions = batch['positions']
    x = input_ids[:, :-1] 
    y = input_ids[:, 1:].clone()                                      
    pos= positions[:,:-1] 
    tgt_pos = positions[:, 1:]                                         
    y[tgt_pos == 0] = IGNORE_INDEX                                    
    if device.type == 'cuda':
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pos = pos.to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
        pos = pos.to(device) 
    return x, y,pos

def evaluate(model, train_iter, val_iter, vocab_size, device, eval_iters):
    model.eval()
    c = torch.zeros(2,device= device)   #participating in DDP
    with torch.no_grad():
        for _ in range(eval_iters):                      
            x, y, pos = get_batch('val', train_iter, val_iter)
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = model(x, pos)
            c[0] += F.cross_entropy(logits.float().view(-1, vocab_size), y.view(-1),
                                    ignore_index=IGNORE_INDEX, reduction='sum')
            c[1] += (y != IGNORE_INDEX).sum()
    model.train()
    return (c[0] / c[1]).item()                         

def lr_scheduling(learning_rate, min_lr, warmup_iters, it, lr_decay_iters):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    warmdown_iters = round(warmdown_ratio * lr_decay_iters)
    if it <= lr_decay_iters - warmdown_iters:
        return learning_rate
    progress = max(0.0, (lr_decay_iters - it) / warmdown_iters)
    return min_lr + progress * (learning_rate - min_lr)


def estimate_mfu(num_params, batch_size, block_size, grad_accum_steps, dt, device_type='cuda'):
    if device_type != 'cuda':
        return -1.0  
    flops_per_token = 6 * num_params
    tokens_per_iter = batch_size * block_size * grad_accum_steps
    flops_per_iter = flops_per_token * tokens_per_iter
    flops_achieved = flops_per_iter / dt
    flops_promised = 9.0e12 
    mfu = flops_achieved / flops_promised
    return mfu

if __name__ == '__main__':

    local_ranke , global_ranke, world_sizee, device = 0, 0, 1, torch.device("cuda:0")

    train_dataset = DatatroveFolderDataset(
        data_folder=str(train_data_dir),
        seq_len=block_size,
        filename_pattern="*.ds",
        recursive=True,
         shuffle=False,
        token_size=token_size,
        return_positions=True,
    )


    val_dataset = DatatroveFolderDataset(
        data_folder=str(val_data_dir),
        seq_len=block_size,
        filename_pattern="*.ds",
        recursive=True,
        token_size=token_size,
        shuffle=False,
        return_positions=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        prefetch_factor=2,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,  
    )


    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=2,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
    )
    def infinite_iterator(loader):
        epoch = 0
        iterator = iter(loader)
        while True:
            try:
                yield next(iterator)
            except StopIteration:
                epoch += 1 
                iterator = iter(loader)
                yield next(iterator)

    train_iter = infinite_iterator(train_loader)
    val_iter = infinite_iterator(val_loader)

    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    model = GPT(tgt_vocab_size=vocab_size, d_model=n_embd, num_head=n_head, num_layers=n_layer, d_ff=4*n_embd, max_seq_length=block_size, dropout=dropout)
    model.to(device)   #participating in DDP
    #model = torch.compile(model) # disabled: torch.compile doesn't work on Windows, enable on Linux/WSL for a speedup   # NEW — comment states the actual reason
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=weight_decay,fused=(device.type == 'cuda'))
    scaler = torch.amp.GradScaler(enabled=False)
    if global_ranke == 0:   #participating in DDP
        print ("Using bf16 mixed precision now")


    assert max_batch_size % (batch_size * world_sizee) == 0, \
        f"max_batch_size ({max_batch_size}) must be divisible by batch_size*world_size ({batch_size * world_sizee})"   #participating in DDP
    
    grad_accm_steps = max_batch_size // (batch_size*world_sizee)   #participating in DDP
    num_params = sum(p.numel() for p in model.parameters())
    if global_ranke == 0:   #participating in DDP
        print("Model has", format(num_params, ","), "parameters")

    X, Y,pos = get_batch('train', train_iter, val_iter)

    if global_ranke == 0:   #participating in DDP
        print("Training Stated......")
    train_loss_sum = torch.zeros((), device=device)   #participating in DDP
    train_steps = 0                                                
    for step in range(max_iters):
        t0 = time.time()
        lr = lr_scheduling(learning_rate, min_lr, warmup_iters, step, lr_decay_iters)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        optimizer.zero_grad()
        for micro_step in range(grad_accm_steps):
            with autocast(device_type='cuda',dtype=torch.bfloat16):
                logits = model(X,pos)   #participating in DDP
                batch_size_actual, sequence_length, vocab_size_actual = logits.shape  
                logits_flat = logits.view(-1, vocab_size_actual)                                         
                targets_flat = Y.view(-1)
                loss = criterion(logits_flat, targets_flat)/grad_accm_steps
            train_loss_sum += loss.detach()                    
            X, Y,pos = get_batch('train', train_iter, val_iter)
            scaler.scale(loss).backward()   #participating in DDP
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()                   
        t1 = time.time()
        dt = t1 - t0
        train_steps += 1                                           
        tokens_seen += batch_size * block_size * grad_accm_steps * world_sizee   #participating in DDP
        if step % 10 == 0 and step > 0:
            avg_train_loss = (train_loss_sum / train_steps).item() 
            train_loss_sum.zero_()                                  
            train_steps = 0                                         
            c = evaluate(model, train_iter, val_iter, vocab_size, device, eval_iters=len(val_loader))   #participating in DDP
            if global_ranke == 0:   #participating in DDP
                mfu = estimate_mfu(num_params, batch_size, block_size, grad_accm_steps, dt, device.type)
                print("Iteration ", step, ", Avg Train Loss ", format(avg_train_loss, ".4f"), ", Val Loss ", format(c, ".4f"), ", LR: ", format(lr, ".6f"), ", MFU: ", format(mfu * 100, ".2f"), "%, Tokens: ", format(tokens_seen, ","), sep="")   # NEW : added Avg Train Loss to this print
                if c < best_val_loss:
                    best_val_loss = c
                    os.makedirs(out_dir, exist_ok=True)
                    torch.save({'model_state_dict': model.state_dict(),'optimizer_state_dict': optimizer.state_dict()},os.path.join(out_dir, 'best_model.pt'))   #participating in DDP
                    print("Saved new best checkpoint at step ", step, " (val loss ", format(c, ".4f"), ")", sep="")

