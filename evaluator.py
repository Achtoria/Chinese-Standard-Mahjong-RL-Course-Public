class Evaluator:
    def __init__(self, baseline_model_path, device):
        self.baseline_model_path = baseline_model_path
        self.device = device

    def fit_from_model(self, model, device): 
        raise NotImplementedError

    def fit_from_checkpoint(self, checkpoint_path, device):
        raise NotImplementedError

    def evaluate(self, num_episodes):
        raise NotImplementedError
