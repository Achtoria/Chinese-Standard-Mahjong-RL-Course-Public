import torch

path = '/share_data/user/temp/supervised_model_3.pth'
state_dict = torch.load(path)
state_dict = state_dict['model_state_dict']
torch.save(state_dict, '/share_data/user/temp/supervised_model_3_model.pt')