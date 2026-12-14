import unittest
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from fedlens import FedLens


torch.manual_seed(42)


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(784, 10)

    def forward(self, x):
        return self.linear(x.view(x.size(0), -1))


class TestFedLens(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.global_model = SimpleModel().to(self.device)

        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        mnist_train = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        self.data_loader = DataLoader(mnist_train, batch_size=32, shuffle=True)

        self.fedlens = FedLens(self.device, self.global_model, self.data_loader)

        self.output_dir = "./test_outputs"
        os.makedirs(self.output_dir, exist_ok=True)

    def test_explain_client_model(self):
        client_model = SimpleModel().to(self.device)
        shap_plot_buf, _ = self.fedlens.explain_client_model(client_model)
        plot_path = os.path.join(self.output_dir, "client_model_shap.png")
        with open(plot_path, "wb") as f:
            f.write(shap_plot_buf.getbuffer())
        self.assertTrue(os.path.exists(plot_path))

    def test_explain_global_model(self):
        buf_conf_matrix, shap_plot_buf, _ = self.fedlens.explain_global_model()
        conf_matrix_path = os.path.join(self.output_dir, "global_model_conf_matrix.png")
        shap_plot_path = os.path.join(self.output_dir, "global_model_shap.png")
        with open(conf_matrix_path, "wb") as f:
            f.write(buf_conf_matrix.getbuffer())
        with open(shap_plot_path, "wb") as f:
            f.write(shap_plot_buf.getbuffer())
        self.assertTrue(os.path.exists(conf_matrix_path))
        self.assertTrue(os.path.exists(shap_plot_path))

    def test_explain_aggregation(self):
        plot_buffer = self.fedlens.explain_aggregation(
            self.global_model.state_dict(), self.global_model.state_dict()
        )
        aggregation_plot_path = os.path.join(self.output_dir, "aggregation_shap.png")
        with open(aggregation_plot_path, "wb") as f:
            f.write(plot_buffer.getbuffer())
        self.assertTrue(os.path.exists(aggregation_plot_path))

    def test_explain_privacy_impact(self):
        privacy_params = {'noise_level': 0.5}
        interpretation_text, plot_buffer = self.fedlens.explain_privacy_impact(
            self.global_model, self.global_model, privacy_params
        )
        privacy_impact_plot_path = os.path.join(self.output_dir, "privacy_impact_shap.png")
        with open(privacy_impact_plot_path, "wb") as f:
            f.write(plot_buffer.getbuffer())
        self.assertTrue(os.path.exists(privacy_impact_plot_path))


if __name__ == '__main__':
    unittest.main()
