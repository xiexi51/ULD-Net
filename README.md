# ULDNet

# Environment Setup Instructions

## Requirements

Please make sure the following packages are installed in your environment:

* Python 3.10
* torch
* timm
* numpy
* setproctitle

We recommend creating a conda environment:

```bash
conda create -n polyenv python=3.10
conda activate polyenv
pip install torch timm numpy setproctitle
```

---

## ImageNet Path Configuration

In the file `locals.py`, set the variable `imagenet_root` to the root path of your ImageNet dataset.
For example:

```python
imagenet_root = "./setup_imagenet/ILSVRC/Data/CLS-LOC"
```

With this configuration, an example training image should be located at:

```
./setup_imagenet/ILSVRC/Data/CLS-LOC/train/n01798484/n01798484_130.JPEG
```

Ensure your ImageNet directory follows the standard folder structure
(i.e., subfolders by class under `train/` and `val/`).

---

## Training Scripts

### Polynomial ResNet-18 Training

```bash
python ddp_main.py --lr 5e-3 --loss_ce_factor 1 --batch_size_train 200 --batch_size_test 200 --num_train_loader_workers 5 --num_test_loader_workers 5 --w_decay 0 --poly_weight_inits 0 1 0 --poly_weight_factors 0.1 1 0.5 --total_epochs 300 --optim lamb --v_type 18 --running_var_mean_epoch 1 --loss_var1_factor 0.001 --loss_var2_factor 0.01 --k 4 --mu 2 --filter_var_mean_epoch 1 --act_dropout 0.0 --act_degree 2
```

### Polynomial VanillaNet-5 Training

```bash
python ddp_main.py --lr 5e-3 --loss_ce_factor 1 --batch_size_train 120 --batch_size_test 120 --num_train_loader_workers 3 --num_test_loader_workers 2 --w_decay 0 --poly_weight_inits 0 1 0 --poly_weight_factors 0.1 1 0.5 --total_epochs 500 --optim lamb --v_type 5 --running_var_mean_epoch 1 --loss_var1_factor 0.0 --loss_var2_factor 0.01 --k 4 --mu 2 --filter_var_mean_epoch 1 --act_dropout 0.2 --act_degree 2
```

### Polynomial VanillaNet-6 Training

```bash
python ddp_main.py --lr 5e-3 --loss_ce_factor 1 --batch_size_train 100 --batch_size_test 100 --num_train_loader_workers 3 --num_test_loader_workers 2 --w_decay 0 --poly_weight_inits 0 0 1 0 --poly_weight_factors 0.01 0.1 1 0.5 --total_epochs 300 --optim lamb --v_type 6 --running_var_mean_epoch 1 --loss_var1_factor 0.0001 --loss_var2_factor 0.01 --k 4 --mu 2 --filter_var_mean_epoch 1 --act_dropout 0.2 --act_degree 3 --drop_rate 0.2 --mixup 0.1 --cutmix 1.0 --bce_loss False
```

### Polynomial VanillaNet-7 Training

```bash
python ddp_main.py --lr 5e-3 --loss_ce_factor 1 --batch_size_train 100 --batch_size_test 100 --num_train_loader_workers 3 --num_test_loader_workers 2 --w_decay 0 --poly_weight_inits 0 0 1 0 --poly_weight_factors 0.01 0.1 1 0.5 --total_epochs 300 --optim lamb --v_type 7 --running_var_mean_epoch 1 --loss_var1_factor 0.0001 --loss_var2_factor 0.01 --k 4 --mu 2 --filter_var_mean_epoch 1 --act_dropout 0.2 --act_degree 3 --drop_rate 0.2 --mixup 0.1 --cutmix 1.0 --bce_loss False
```

### Polynomial ViT Training

```bash
CUDA_VISIBLE_DEVICES=0,1 python ddp_main_vit.py --lr 5e-3 --loss_ce_factor 1 --batch_size_train 150 --batch_size_test 200 --num_train_loader_workers 3 --num_test_loader_workers 2 --w_decay 0.0 --poly_weight_inits 0 0 1 0 --poly_weight_factors 0.01 0.1 1 0.5 --total_epochs 300 --optim lamb --dataset cifar10 --v_type vit --running_var_mean_epoch 1 --loss_var1_factor 0.0001 --loss_var2_factor 0.01 --k 4 --mu 2 --filter_var_mean_epoch 1 --relu_dropout 0.2 --act_degree 3 --drop_rate 0.2 --mixup 0.5 --cutmix 1 --bce_loss False --vit_model vit_small_patch16_224 --vit_attn_type pos_kernel --vit_pos_type rope --keep_checkpoints 1
```
