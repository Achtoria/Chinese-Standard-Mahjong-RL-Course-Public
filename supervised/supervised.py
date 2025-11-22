import os 
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim 
from a2c_ppo_acktr.model import ResnetBase
from a2c_ppo_acktr.feature import FeatureAgent
from supervised.dataset import MahjongTensorDataset
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter


BATCH_SIZE = 256
EPOCHS_NUM = 10
ENTROPY_COEF = 0.0

def train(model) :
    trainset = MahjongTensorDataset('./supervised/dataset')
    train_size = int(0.8 * len(trainset))
    valid_size = len(trainset) - train_size 
    (trainset, validset) = random_split(trainset, [train_size, valid_size])
    trainloader = DataLoader(
        trainset, batch_size = BATCH_SIZE, shuffle = True, num_workers = 0
    )
    validloader = DataLoader(
        validset, batch_size = BATCH_SIZE, shuffle = False, num_workers = 0
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr = 0.0001, betas = (0.9, 0.999), eps = 1e-8, weight_decay = 0.02)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size = 10, gamma = 0.8)
    writer1 = SummaryWriter()
    writer2 = SummaryWriter()
    Aloss = 0

    for epoch in range(EPOCHS_NUM) : 
        (Sloss, cnt) = (0, 0)
        with tqdm.tqdm(trainloader, desc = f"Training epoch {epoch}", leave = False) as tepoch :
            for (i, data) in enumerate(tepoch, 0) : 
                *inputs, labels = data
                inputs = [x.to(device) for x in inputs]
                labels = labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs[0], None, None, inputs[1])
                dist = torch.distributions.Categorical(logits = outputs[1])
                loss = criterion(outputs[1], labels) - ENTROPY_COEF * torch.mean(dist.entropy())
                loss.backward()
                optimizer.step()
                (Sloss, cnt) = (Sloss + loss.item(), cnt + 1)
                tepoch.set_postfix(loss = loss.item())
                # if i > 100 : 
                    # break 

        scheduler.step()
        Aloss = Sloss / cnt
        writer1.add_scalars('Loss', {'train' : Aloss}, epoch)
        print(f"epoch = {epoch}, average loss = {Aloss : .5f}")
        with torch.no_grad() :
            (allcpdict, allpdict) = (0, 0)
            with tqdm.tqdm(trainloader, desc = f"Train Accuracy epoch {epoch}", leave = False) as tepoch :
                for (i, data) in enumerate(tepoch, 0) : 
                    *inputs, labels = data
                    inputs = [x.to(device) for x in inputs]
                    labels = labels.to(device)
                    outputs = model(inputs[0], None, None, inputs[1])
                    (_, pred) = torch.max(outputs[1], dim = 1) 
                    allcpdict += torch.sum(labels == pred)
                    allpdict += labels.shape[0]
                    if allpdict >= BATCH_SIZE * 1000 : 
                        break   
            # calculate accuracy
            writer2.add_scalars('Accuracy', {'train' : allcpdict / allpdict}, epoch)
            print(f'train Accuracy : {allcpdict / allpdict : .5f}')
            (allcpdict, allpdict) = (0, 0)
            (Sloss, cnt) = (0, 0)
            with tqdm.tqdm(validloader, desc = f"Valid Accuracy epoch {epoch}", leave = False) as tepoch :
                for (i, data) in enumerate(tepoch, 0) : 
                    *inputs, labels = data
                    inputs = [x.to(device) for x in inputs]
                    labels = labels.to(device)
                    outputs = model(inputs[0], None, None, inputs[1])
                    loss = criterion(outputs[1], labels)
                    (Sloss, cnt) = (Sloss + loss.item(), cnt + 1)
                    (_, pred) = torch.max(outputs[1], dim = 1) 
                    allcpdict += torch.sum(labels == pred)
                    allpdict += labels.shape[0]
            Aloss = Sloss / cnt 
            writer1.add_scalars('Loss', {'test' : Aloss}, epoch)
            writer2.add_scalars('Accuracy', {'test' : allcpdict / allpdict}, epoch)
            print(f'valid Accuracy : {allcpdict / allpdict : .5f}')

            path = f'checkpoints/supervised_model_{epoch}.pth'
            os.makedirs('checkpoints', exist_ok = True)

            torch.save({
                'epch' : EPOCHS_NUM, 
                'model_state_dict' : model.state_dict(), 
                'optimizer_state_dict' : optimizer.state_dict(), 
                'loss' : Aloss
            }, path)
    
    writer1.flush()
    writer2.flush()
    writer1.close()
    writer2.close()

    path = f'checkpoints/supervised_model.pth'
    os.makedirs('checkpoints', exist_ok = True)

    torch.save({
        'epch' : EPOCHS_NUM, 
        'model_state_dict' : model.state_dict(), 
        'optimizer_state_dict' : optimizer.state_dict(), 
        'loss' : Aloss
    }, path)


if __name__ == '__main__':
    torch.manual_seed(1919810)
    torch.cuda.manual_seed(1919810)
    torch.cuda.manual_seed_all(1919810)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"device = {device}")
    
    model = ResnetBase(num_inputs = FeatureAgent.OBS_SIZE)
    model.to(device)

    train(model)
