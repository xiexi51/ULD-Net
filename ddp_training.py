import torch
from tqdm import tqdm
import torch.nn as nn
from utils import accuracy
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
import warnings
import math
from argparse import Namespace
from typing import Iterable, Optional, List 
from poly_vit import PolyNorm as PolyNorm_vit
from polys import PolyNorm
from timm.data import Mixup


def ddp_train(args: Namespace, trainloader: Iterable, model_s: torch.nn.Module, optimizer: torch.optim.Optimizer, 
              epoch: int, world_pn: int, mixup_fn: Mixup, criterion_ce: torch.nn.Module ):
    
    model_s.train()

    train_loss = 0
    train_loss_ce = 0
    train_loss_var = 0 

    if args.pbar and world_pn == 0:
        desc = f"{epoch} Lr{optimizer.param_groups[0]['lr']:.2e}"
        pbar = tqdm(trainloader, total=len(trainloader), desc=desc, ncols=140)
    else:
        pbar = trainloader

    top1_total = 0
    top5_total = 0
    total = 0

    reduced_total = 0
    reduced_top1_total = 0
    reduced_top5_total = 0

    total_batches = len(pbar)

    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)
    optimizer.zero_grad()
    if args.bf16:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    filtered = 0

    for iter, (x, y) in enumerate(pbar):
        if args.iter_break > 0 and iter >= args.iter_break:
            break
        x, y = x.cuda(), y.cuda()
        if mixup_fn is not None:
            x, y = mixup_fn(x, y)
        with torch.amp.autocast(device_type='cuda', enabled=args.use_amp, dtype=amp_dtype):
            out_s = model_s(x)

            for name, module in model_s.module.named_modules():
                if isinstance(module, PolyNorm) :
                    dist.all_reduce(module.running_var_mean, op=dist.ReduceOp.SUM)
                    module.running_var_mean /= dist.get_world_size()
                    filtered += module.filter_var_mean_times

            loss = 0

            if args.loss_var1_factor > 0 or args.loss_var2_factor > 0:
                loss_var = 0
                for name, module in model_s.module.named_modules():
                    if isinstance(module, PolyNorm) :
                        var_ratio = (module.saved_var_mean / module.running_var_mean)
                        loss_var += (var_ratio - 1).pow(2).mean() * args.loss_var2_factor + var_ratio.mean() * args.loss_var1_factor
                loss += loss_var

            if args.loss_ce_factor > 0:
                loss_ce = criterion_ce(out_s, y) * args.loss_ce_factor
                loss += loss_ce

        nan_flag = torch.tensor(0.0).cuda()
        if torch.isnan(loss).any() or torch.isinf(loss).any():
            nan_flag = torch.tensor(1.0).cuda()

        dist.all_reduce(nan_flag, op=dist.ReduceOp.SUM)
        if nan_flag.item() > 0:
            # print("NaN detected, skipping this batch")
            continue
        
        if args.loss_var1_factor > 0 or args.loss_var2_factor > 0:
            if loss_var > 0:
                train_loss_var += loss_var.item()
        
        if args.loss_ce_factor > 0:
            train_loss_ce += loss_ce.item()

        if mixup_fn is not None:                
            top1_num = (out_s.argmax(dim=1) == y.argmax(dim=1)).float().sum().item()
        else:
            top1_num = (out_s.argmax(dim=1) == y).float().sum().item() 
        top1_total += top1_num
        total += x.size(0)
        reduced_total = torch.tensor(total, dtype=torch.float).cuda().detach()
        reduced_top1_total = torch.tensor(top1_total, dtype=torch.float).cuda().detach()
        dist.all_reduce(reduced_total)
        dist.all_reduce(reduced_top1_total)
        reduced_total = reduced_total.cpu().numpy()
        reduced_top1_total = reduced_top1_total.cpu().numpy()
        iter_train_acc = reduced_top1_total / reduced_total
        
        scaler.scale(loss).backward(create_graph=hasattr(optimizer, 'is_second_order') and optimizer.is_second_order)

        train_loss += loss.item()
        scaler.step(optimizer) 
        scaler.update() 
        optimizer.zero_grad()  
        
        if args.pbar and world_pn == 0:
            pbar.set_postfix_str(f"L{train_loss/total:.2e},ce{train_loss_ce/total:.2e},var{train_loss_var/total:.2e} 1a {100*iter_train_acc:.1f} f {filtered:.2f}")
        

    train_acc = (reduced_top1_total / reduced_total).item()

    return train_acc



def ddp_train_vit(args: Namespace, trainloader: Iterable, model_s: torch.nn.Module, optimizer: torch.optim.Optimizer, 
              epoch: int, world_pn: int, mixup_fn: Mixup, criterion_ce: torch.nn.Module ):
    
    model_s.train()

    train_loss = 0
    train_loss_ce = 0
    train_loss_var = 0 

    if args.pbar and world_pn == 0:
        desc = f"{epoch} Lr{optimizer.param_groups[0]['lr']:.2e}"
        pbar = tqdm(trainloader, total=len(trainloader), desc=desc, ncols=140)
    else:
        pbar = trainloader

    top1_total = 0
    top5_total = 0
    total = 0

    reduced_total = 0
    reduced_top1_total = 0
    reduced_top5_total = 0

    total_batches = len(pbar)

    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)
    optimizer.zero_grad()
    if args.bf16:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    filtered = 0

    for iter, (x, y) in enumerate(pbar):
        if args.iter_break > 0 and iter >= args.iter_break:
            break
        x, y = x.cuda(), y.cuda()
        if mixup_fn is not None:
            x, y = mixup_fn(x, y)
        with torch.amp.autocast(device_type='cuda', enabled=args.use_amp, dtype=amp_dtype):
            out_s = model_s(x)

            for name, module in model_s.module.named_modules():
                if isinstance(module, PolyNorm_vit) :
                    dist.all_reduce(module.running_var_mean, op=dist.ReduceOp.SUM)
                    module.running_var_mean /= dist.get_world_size()
                    filtered += module.filter_var_mean_times

            loss = 0

            if args.loss_var1_factor > 0 or args.loss_var2_factor > 0:
                loss_var = 0
                for name, module in model_s.module.named_modules():
                    if isinstance(module, PolyNorm_vit) :
                        var_ratio = (module.saved_var_mean / module.running_var_mean)
                        loss_var += (var_ratio - 1).pow(2).mean() * args.loss_var2_factor + var_ratio.mean() * args.loss_var1_factor
                loss += loss_var

            if args.loss_ce_factor > 0:
                loss_ce = criterion_ce(out_s, y) * args.loss_ce_factor
                loss += loss_ce

        nan_flag = torch.tensor(0.0).cuda()
        if torch.isnan(loss).any() or torch.isinf(loss).any():
            nan_flag = torch.tensor(1.0).cuda()

        dist.all_reduce(nan_flag, op=dist.ReduceOp.SUM)
        if nan_flag.item() > 0:
            # print("NaN detected, skipping this batch")
            continue
        
        if args.loss_var1_factor > 0 or args.loss_var2_factor > 0:
            if loss_var > 0:
                train_loss_var += loss_var.item()
        
        if args.loss_ce_factor > 0:
            train_loss_ce += loss_ce.item()

        if mixup_fn is not None:                
            top1_num = (out_s.argmax(dim=1) == y.argmax(dim=1)).float().sum().item()
        else:
            top1_num = (out_s.argmax(dim=1) == y).float().sum().item() 
        top1_total += top1_num
        total += x.size(0)
        reduced_total = torch.tensor(total, dtype=torch.float).cuda().detach()
        reduced_top1_total = torch.tensor(top1_total, dtype=torch.float).cuda().detach()
        dist.all_reduce(reduced_total)
        dist.all_reduce(reduced_top1_total)
        reduced_total = reduced_total.cpu().numpy()
        reduced_top1_total = reduced_top1_total.cpu().numpy()
        iter_train_acc = reduced_top1_total / reduced_total
        
        scaler.scale(loss).backward(create_graph=hasattr(optimizer, 'is_second_order') and optimizer.is_second_order)

        train_loss += loss.item()
        scaler.step(optimizer) 
        scaler.update() 
        optimizer.zero_grad()  
        
        if args.pbar and world_pn == 0:
            pbar.set_postfix_str(f"L{train_loss/total:.2e},ce{train_loss_ce/total:.2e},var{train_loss_var/total:.2e} 1a {100*iter_train_acc:.1f} f {filtered:.2f}")
        

    train_acc = (reduced_top1_total / reduced_total).item()

    return train_acc



def ddp_test(args, testloader, model, epoch, best_acc, world_pn):
    model.eval()
    top1_total = 0
    top5_total = 0
    total = 0
    if args.pbar and world_pn == 0:
        pbar = tqdm(testloader, total=len(testloader), desc=f"Epo {epoch} Testing", ncols=100)
    else:
        pbar = testloader

    test_acc = 0

    if args.bf16:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    for iter, (x, y) in enumerate(pbar):
        if args.iter_break > 0 and iter >= args.iter_break:
            break

        x, y = x.cuda(), y.cuda()
        
        with torch.amp.autocast(device_type='cuda', enabled=args.use_amp, dtype=amp_dtype):
            with torch.no_grad():
                out = model(x)
        
        top1, top5 = accuracy(out, y, topk=(1, 5))
        top1_total += top1[0] * x.size(0)
        top5_total += top5[0] * x.size(0)
        total += x.size(0)

        reduced_total = torch.tensor(total, dtype=torch.float).cuda().detach()
        reduced_top1_total = top1_total.clone().detach()
        reduced_top5_total = top5_total.clone().detach()
        
        # dist.reduce(reduced_total, dst=0)
        # dist.reduce(reduced_top1_total, dst=0)
        # dist.reduce(reduced_top5_total, dst=0)

        dist.all_reduce(reduced_total)
        dist.all_reduce(reduced_top1_total)
        dist.all_reduce(reduced_top5_total)

        reduced_total = reduced_total.cpu().numpy()
        reduced_top1_total = reduced_top1_total.cpu().numpy()
        reduced_top5_total = reduced_top5_total.cpu().numpy()

        test_acc = reduced_top1_total/reduced_total
        if args.pbar and world_pn == 0:
            pbar.set_postfix_str(f"1a {100*reduced_top1_total/reduced_total:.2f}, 5a {100*reduced_top5_total/reduced_total:.2f}, best {100*best_acc:.2f}")


    return test_acc

