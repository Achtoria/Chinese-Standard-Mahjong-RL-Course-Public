class Evaluator:
    def __init__(self, base_model, device):
        self.base_model = base_model
        self.device = device

    def fit_from_model(self, model, device): 
        pass

    def fit_from_checkpoint(self, checkpoint_path, device):
        pass

    def evaluate(self, num_episodes):
        return 0.0, 0.0
