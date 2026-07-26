import torch

path = 'checkpoints/supervised_model.pth'
state_dict = torch.load(path)
state_dict = state_dict['model_state_dict']
torch.save(state_dict, 'checkpoints/supervised_model_state_dict.pt')
