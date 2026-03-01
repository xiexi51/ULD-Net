import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import os
import timm
import timm.optim
from timm.data import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy, BinaryCrossEntropy
import torch
import argparse
import ast
import numpy as np
import re
from ddp_training import ddp_train, ddp_test
from datetime import datetime
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
import torch.multiprocessing as mp
import torch.distributed as dist
from utils_dataset import build_dataset
from vanillanet_full import  vanillanet_5_full, vanillanet_6_full, vanillanet_7_full
import sys
import torch.nn as nn
from utils import CustomSettings, change_print_for_distributed
from resnet import ResNet18
from datetime import datetime
import setproctitle
from polys import poly_act, PolyNorm



def initialize_resnet(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)



def replace_modules(model, model_custom_settings, i=0):
    for name, module in model.named_children():
        if len(list(module.children())) > 0:
            i = replace_modules(module, model_custom_settings, i)
        else:
            if isinstance(module, torch.nn.MaxPool2d):
                setattr(model, name, torch.nn.AvgPool2d(module.kernel_size, module.stride, module.padding))
            if isinstance(module, torch.nn.ReLU):
                setattr(model, name, poly_act(model_custom_settings.poly_weight_inits, model_custom_settings.poly_factors, 
                                              model_custom_settings.act_degree, model_custom_settings.act_dropout))
            if isinstance(module, torch.nn.BatchNorm2d):
                poly_norm = PolyNorm()
                poly_norm.number = i
                poly_norm.setup(model_custom_settings)
                setattr(model, name, poly_norm)
                i += 1
    return i

def process(pn, args):
    setproctitle.setproctitle("ddp")
    world_pn = pn + args.node_rank_begin
    change_print_for_distributed(world_pn == 0)
    torch.cuda.set_device(pn)
    process_group = torch.distributed.init_process_group(backend="nccl", init_method=f'tcp://{args.master_ip}:{args.master_port}', world_size=args.world_size, rank=world_pn)

    torch.manual_seed(10)
    torch.cuda.manual_seed_all(10)
    start_epoch = 0  # start from epoch 0 or last checkpoint epoch

    print("gpu count =", torch.cuda.device_count())
    
    trainset = build_dataset(args.dataset, is_train=True, if_download=False, args=args)
    train_sampler = DistributedSampler(trainset, num_replicas=args.world_size, rank=world_pn)
    trainloader = torch.utils.data.DataLoader(trainset, sampler=train_sampler, batch_size=args.batch_size_train, num_workers=args.num_train_loader_workers, pin_memory=True, shuffle=False, drop_last=True)
    testset = build_dataset(args.dataset, is_train=False, if_download=False, args=args)
    test_sampler = DistributedSampler(testset, num_replicas=args.world_size, rank=world_pn)
    testloader = torch.utils.data.DataLoader(testset, sampler=test_sampler, batch_size=args.batch_size_test, num_workers=args.num_test_loader_workers, pin_memory=True, shuffle=False, drop_last=False)

    num_classes = 1000 

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=num_classes)
    
    if mixup_fn is not None:
        if args.bce_loss:
            criterion_ce = BinaryCrossEntropy(target_threshold=args.bce_target_thresh)
        else:
            # smoothing is handled with mixup label transform
            criterion_ce = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion_ce = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion_ce = torch.nn.CrossEntropyLoss()

    model_custom_settings = CustomSettings(args.poly_weight_inits, args.poly_weight_factors, args.k, args.mu, args.act_degree, args.act_dropout)

    print("v_type = ", args.v_type)
    args.v_type = str(args.v_type)
    if args.v_type in ["5", "6", "7"]:
        if args.v_type == "6":
            vanillanet = vanillanet_6_full
        elif args.v_type == "7":
            vanillanet = vanillanet_7_full
        else:
            vanillanet = vanillanet_5_full
        model = vanillanet(num_classes, args.drop_rate)
        

    elif args.v_type in ["18"]:
        if args.v_type == "18":
            model = ResNet18(num_classes)
            initialize_resnet(model)

    replace_modules(model, model_custom_settings)
    
    dummy_input = torch.rand(10, 3, 224, 224)
    model.eval()
    model(dummy_input)
        
    checkpoint = None

    model = model.cuda()

    # model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DistributedDataParallel(model, device_ids=[pn])

    
    optimizer = timm.optim.lamb.Lamb(model.parameters(), lr=args.lr, weight_decay=args.w_decay )

    if args.lookahead:
        optimizer = timm.optim.lookahead.Lookahead(optimizer)
    
    if args.lr_anneal is None:
        lr_scheduler = None
    else:
        if args.lr_anneal_tmax is None:
            args.lr_anneal_tmax = args.total_epochs
        if args.lr_anneal == "cos":
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.lr_anneal_tmax)

    current_datetime = datetime.now().strftime('%Y%m%d%H%M%S')
    if args.log_root:
        log_root = args.log_root
    else:
        log_root = 'runs' + current_datetime

    log_dir = log_root
    print("log_dir = ", log_dir)
    args.log_dir = log_dir
    
    if pn == 0: 
        # Create local log directory if it doesn't exist
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        # Save training arguments
        args_file = os.path.join(log_dir, "args.txt")
        with open(args_file, 'w') as file:
            for key, value in vars(args).items():
                file.write(f'{key}: {value}\n')

        # Save command used to run the script
        cmd_file = os.path.join(log_dir, "cmd.txt")
        with open(cmd_file, 'w') as file:
            file.write(args.cmd) 
    
    dist.barrier()

    test_acc = 0
    best_acc = 0 

    torch.cuda.empty_cache()

    store_loss_var1_factor = args.loss_var1_factor
    store_loss_var2_factor = args.loss_var2_factor
    args.loss_var1_factor = 0
    args.loss_var2_factor = 0 

    for epoch in range(start_epoch, args.total_epochs):
        if epoch == 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr * args.first_epoch_lr_factor
        elif epoch == 1:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr

        train_sampler.set_epoch(epoch) 

        if args.running_var_mean_epoch >= 0 and epoch >= args.running_var_mean_epoch:
            args.loss_var1_factor = store_loss_var1_factor
            args.loss_var2_factor = store_loss_var2_factor
            for module in model.module.modules():
                if isinstance(module, PolyNorm):
                    module.use_running_var_mean = True
        
        if args.filter_var_mean_epoch >= 0 and epoch >= args.filter_var_mean_epoch:
            for module in model.module.modules():
                if isinstance(module, PolyNorm):
                    module.filter_var_mean = args.k



        train_acc = ddp_train(args=args, trainloader=trainloader, model_s=model, optimizer=optimizer, epoch=epoch, 
                                    world_pn=world_pn, mixup_fn=mixup_fn, criterion_ce=criterion_ce)
        
        test_acc = ddp_test(args, testloader, model, epoch, best_acc, world_pn)
                
        if pn == 0:
            with open(f"{log_dir}/acc.txt", 'a') as file:
                file.write(f"{epoch} train {train_acc*100:.2f} test {test_acc*100:.2f} best {best_acc*100:.2f} Lr {optimizer.param_groups[0]['lr']:.2e}\n")
        
        if lr_scheduler is not None:
            lr_scheduler.step()
        
        if pn == 0: 
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                model_state_dict = model.module.state_dict()
            else:
                model_state_dict = model.state_dict()
            if lr_scheduler is None:
                lr_scheduler_state_dict = None
            else:
                lr_scheduler_state_dict = lr_scheduler.state_dict()
            
            if test_acc > best_acc:
                best_acc = test_acc

            checkpoint_path = f"{log_dir}/checkpoint_epoch_{epoch}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_state_dict,
                'optimizer_state_dict': optimizer.state_dict(),
                'lr_scheduler_state_dict': lr_scheduler_state_dict,
                'test_acc': test_acc,
            }, checkpoint_path)
            
            prev_checkpoint_path = f"{log_dir}/checkpoint_epoch_{epoch - 1}.pth"
            if os.path.exists(prev_checkpoint_path):
                os.remove(prev_checkpoint_path)

        dist.barrier()

if __name__ == "__main__":
    setproctitle.setproctitle("ddp")
    parser = argparse.ArgumentParser(description='Fully poly')

    # general settings
    parser.add_argument('--id', default=0, type=int)
    parser.add_argument('--batch_size_train', type=int, default=200, help='Batch size for training')
    parser.add_argument('--batch_size_test', type=int, default=200, help='Batch size for testing')
    parser.add_argument('--num_train_loader_workers', type=int, default=6)
    parser.add_argument('--num_test_loader_workers', type=int, default=5)
    parser.add_argument('--pbar', type=ast.literal_eval, default=True)
    parser.add_argument('--log_root', type=str)
    parser.add_argument('--dataset', type=str, default="imagenet")
    # imagenet dataset arguments
    parser.add_argument('--color_jitter', type=float, default=0.4, metavar='PCT', help='Color jitter factor (default: 0.4)')
    parser.add_argument('--aa', type=str, default='rand-m7-mstd0.5-inc1', metavar='NAME', help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)')
    parser.add_argument('--train_interpolation', type=str, default='bicubic', help='Training interpolation (random, bilinear, bicubic default: "bicubic")')
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT', help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel', help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1, help='Random erase count (default: 1)')

    # Mixup params
    parser.add_argument('--mixup', type=float, default=0, help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0, help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None, help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0, help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5, help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch', help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')
    parser.add_argument('--smoothing', type=float, default=0.1, help='Label smoothing (default: 0.1)')

    parser.add_argument('--iter_break', type=int, default=0)

    parser.add_argument("--master_ip", type=str, default="127.0.0.1")
    parser.add_argument("--master_port", type=int, default=6105)

    parser.add_argument("--world_size", type=int, default=0)

    parser.add_argument("--node_rank_begin", type=int, default=0)

    parser.add_argument('--v_type', type=str, default="18", choices = ["5", "6", "7", "18"])

    parser.add_argument('--running_var_mean_epoch', type=int, default=3)
    parser.add_argument('--var_norm_boundary', type=float, default=5)

    parser.add_argument('--k', type=float, default=4)
    parser.add_argument('--mu', type=float, default=2)
    parser.add_argument('--act_degree', type=int, default=2)
    parser.add_argument('--act_dropout', type=float)

    parser.add_argument('--drop_rate', type=float, default=0)

    parser.add_argument('--filter_var_mean_epoch', type=int, default=5)
    # parser.add_argument('--filter_var_mean', type=float, default=5)

    parser.add_argument('--first_epoch_lr_factor', type=float, default=0.01)

    parser.add_argument('--loss_var1_factor', default=0, type=float)
    parser.add_argument('--loss_var2_factor', default=0, type=float)
    
    # training params
    parser.add_argument('--total_epochs', default=300, type=int)
    parser.add_argument('--lr', default=5e-3, type=float, help='learning rate')
    parser.add_argument('--momentum', default=0.9, type=float)
    parser.add_argument('--w_decay', default=0e-4, type=float, help='w decay rate')
    parser.add_argument('--optim', type=str, default='lamb', choices = ['sgd', 'adamw', 'lamb'])

    parser.add_argument('--use_amp', type=ast.literal_eval, default=True, help="Use PyTorch's AMP (Automatic Mixed Precision) or not")
    parser.add_argument('--bce_loss', type=ast.literal_eval, default=True, help='Enable BCE loss w/ Mixup/CutMix use.')
    parser.add_argument('--bce_target_thresh', type=float, default=None, help='Threshold for binarizing softened BCE targets (default: None, disabled)')
    
    parser.add_argument('--poly_weight_inits', nargs='+', type=float, default=[0, 1, 0], help='polyact weights initial values')
    parser.add_argument('--poly_weight_factors', nargs='+', type=float, default=[0.1, 1, 1])
    
    parser.add_argument('--loss_ce_factor', default=1, type=float, help='the factor of the cross-entropy loss, set to 0 to disable')
    
    parser.add_argument('--lookahead', type=ast.literal_eval, default=True, help='if enable look ahead for the optimizer')
    parser.add_argument('--lr_anneal', type=str, default='cos', choices = ['None', 'cos'])
    parser.add_argument('--lr_anneal_tmax', type=int, default=None)
    
    parser.add_argument('--bf16', type=ast.literal_eval, default=True, help='if enable training with bf16 precision')

    # parser.add_argument('--fp16', type=ast.literal_eval, default=False, help='if enable training with float16 precision')

    args = parser.parse_args()

    os.environ['NCCL_DEBUG'] = 'ERROR'

    def parse_args_line(line):
        key, value = line.split(": ", 1)
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        return key, value

    args.node_gpu_count = torch.cuda.device_count()

    if args.world_size is None or args.world_size == 0:
        args.world_size = args.node_gpu_count
    
    args.effective_batch_size = args.batch_size_train * args.world_size 
    
    if args.node_rank_begin == 0:
        print(f"world size = {args.world_size}, effective batch size = {args.effective_batch_size}")
        if args.use_amp:
            if args.bf16:
                print("use bf16")
            else:
                print("use fp16")
        else:
            print("use full precision")

    command_line = ' '.join([os.path.basename(sys.argv[0])] + sys.argv[1:])
    args.cmd = f"python {command_line}"

    for key, value in vars(args).items():
        if value == "None":
            setattr(args, key, None)

    mp.spawn(process, nprocs=args.node_gpu_count, args=(args, ))
    
