import os 
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim 
import wandb
from src.model import ResnetBase
from src.feature import FeatureAgent
from supervised.dataset import MahjongTensorDataset
from torch.utils.data import DataLoader, random_split


# ==================== Training Configuration ====================
# GPU settings
GPU_IDS = [0, 1, 2, 3]  # Specify GPU IDs to use, e.g., [0, 1] for GPU 0 and 1
                         # Set to [0] for single GPU, or [] for CPU only

# Training hyperparameters
BATCH_SIZE = 256         # Batch size per GPU 
EPOCHS_NUM = 20
ENTROPY_COEF = 0.02
NUM_WORKERS = 16          # Number of data loading workers per GPU
# ================================================================

def train(model, device, num_gpus=1):
    trainset = MahjongTensorDataset('supervised/dataset/20251130_213219')
    train_size = int(0.9 * len(trainset))
    valid_size = len(trainset) - train_size 
    (trainset, validset) = random_split(trainset, [train_size, valid_size])
    
    # Adjust batch size and num_workers based on number of GPUs
    effective_batch_size = BATCH_SIZE * num_gpus
    effective_num_workers = NUM_WORKERS * num_gpus
    
    trainloader = DataLoader(
        trainset, batch_size=effective_batch_size, shuffle=True, 
        num_workers=effective_num_workers, pin_memory=True
    )
    validloader = DataLoader(
        validset, batch_size=effective_batch_size, shuffle=False, 
        num_workers=effective_num_workers, pin_memory=True
    )
    
    print(f"Total batch size: {effective_batch_size} ({BATCH_SIZE} per GPU × {num_gpus} GPUs)")
    print(f"Total num_workers: {effective_num_workers}")
    print(f"Train dataset size: {len(trainset)}, Valid dataset size: {len(validset)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_NUM*len(trainloader))
    Aloss = 0
    global_step = 0

    for epoch in range(EPOCHS_NUM):
        (Sloss, cnt) = (0, 0)
        with tqdm.tqdm(trainloader, desc=f"Training epoch {epoch}", leave=False) as tepoch:
            for (i, data) in enumerate(tepoch, 0):
                *inputs, labels = data
                inputs = [x.to(device) for x in inputs]
                labels = labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs[0], inputs[1])
                dist = torch.distributions.Categorical(logits=outputs[1])
                entropy = torch.mean(dist.entropy())
                
                loss = criterion(outputs[1], labels) - ENTROPY_COEF * entropy
                loss.backward()
                optimizer.step()
                (Sloss, cnt) = (Sloss + loss.item(), cnt + 1)
                
                # Log to wandb
                wandb.log({
                    'loss': loss.item(),
                    'entropy': entropy.item(),
                    'global_step': global_step
                }, step=global_step)
                
                global_step += 1
                tepoch.set_postfix(loss=loss.item())

        scheduler.step()
        Aloss = Sloss / cnt
        print(f"epoch = {epoch}, average loss = {Aloss:.5f}")
        with torch.no_grad():
            (allcpdict, allpdict) = (0, 0)
            with tqdm.tqdm(trainloader, desc=f"Train Accuracy epoch {epoch}", leave=False) as tepoch:
                for (i, data) in enumerate(tepoch, 0):
                    *inputs, labels = data
                    inputs = [x.to(device) for x in inputs]
                    labels = labels.to(device)
                    outputs = model(inputs[0], inputs[1])
                    (_, pred) = torch.max(outputs[1], dim=1) 
                    allcpdict += torch.sum(labels == pred)
                    allpdict += labels.shape[0]
            # calculate accuracy
            train_acc = allcpdict / allpdict
            wandb.log({'train_accuracy': train_acc, 'epoch': epoch}, step=global_step)
            print(f'train Accuracy : {train_acc:.5f}')
            (allcpdict, allpdict) = (0, 0)
            (Sloss, cnt) = (0, 0)
            with tqdm.tqdm(validloader, desc=f"Valid Accuracy epoch {epoch}", leave=False) as tepoch:
                for (i, data) in enumerate(tepoch, 0):
                    *inputs, labels = data
                    inputs = [x.to(device) for x in inputs]
                    labels = labels.to(device)
                    outputs = model(inputs[0], inputs[1])
                    loss = criterion(outputs[1], labels)
                    (Sloss, cnt) = (Sloss + loss.item(), cnt + 1)
                    (_, pred) = torch.max(outputs[1], dim=1) 
                    allcpdict += torch.sum(labels == pred)
                    allpdict += labels.shape[0]
            Aloss = Sloss / cnt 
            valid_acc = allcpdict / allpdict
            print(f'valid Accuracy : {valid_acc:.5f}')
            wandb.log({'valid_loss': Aloss, 'valid_accuracy': valid_acc}, step=global_step)

            path = f'checkpoints/supervised_model_{epoch}.pth'
            os.makedirs('checkpoints', exist_ok=True)

            # Save the actual model (unwrap DataParallel if needed)
            model_to_save = model.module if hasattr(model, 'module') else model
            torch.save({
                'epoch': epoch, 
                'model_state_dict': model_to_save.state_dict(), 
                'optimizer_state_dict': optimizer.state_dict(), 
                'loss': Aloss
            }, path)
    
    wandb.finish()

    path = f'checkpoints/supervised_model.pth'
    os.makedirs('checkpoints', exist_ok=True)

    # Save the actual model (unwrap DataParallel if needed)
    model_to_save = model.module if hasattr(model, 'module') else model
    torch.save({
        'epoch': EPOCHS_NUM, 
        'model_state_dict': model_to_save.state_dict(), 
        'optimizer_state_dict': optimizer.state_dict(), 
        'loss': Aloss
    }, path)


if __name__ == '__main__':
    torch.manual_seed(1919810)
    torch.cuda.manual_seed(1919810)
    torch.cuda.manual_seed_all(1919810)
    
    # Initialize wandb
    wandb.init(
        project="chinese-standard-mahjong",
        name="supervised-training",
        config={
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS_NUM,
            "entropy_coef": ENTROPY_COEF,
            "num_workers": NUM_WORKERS,
            "gpu_ids": GPU_IDS,
            "optimizer": "AdamW",
            "learning_rate": 0.0001,
            "weight_decay": 0.02,
            "scheduler": "CosineAnnealingLR"
        }
    )
    
    # Setup device and multi-GPU support
    if len(GPU_IDS) == 0:
        device = torch.device('cpu')
        num_gpus = 0
        print("Running on CPU")
    elif len(GPU_IDS) == 1:
        device = torch.device(f'cuda:{GPU_IDS[0]}')
        num_gpus = 1
        print(f"Running on single GPU: cuda:{GPU_IDS[0]}")
    else:
        # Multi-GPU setup
        device = torch.device(f'cuda:{GPU_IDS[0]}')
        num_gpus = len(GPU_IDS)
        print(f"Running on {num_gpus} GPUs: {GPU_IDS}")
        
    # Check GPU availability
    if num_gpus > 0 and not torch.cuda.is_available():
        print("Warning: CUDA not available, falling back to CPU")
        device = torch.device('cpu')
        num_gpus = 0
    
    print(f"Device: {device}")
    
    # Create model
    model = ResnetBase(num_inputs=FeatureAgent.OBS_SIZE, num_outputs=FeatureAgent.ACT_SIZE)
    model.to(device)
    
    # Wrap model with DataParallel if using multiple GPUs
    if num_gpus > 1:
        model = nn.DataParallel(model, device_ids=GPU_IDS)
        print(f"Model wrapped with DataParallel on GPUs: {GPU_IDS}")
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("=" * 60)
    
    train(model, device, num_gpus=max(1, num_gpus))

