import copy
import io
import numpy as np
import matplotlib.pyplot as plt
import shap
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix


class FedLens:
    def __init__(self, device, global_model, data_loader):
        """
        Parameters:
        - device (torch.device): The device (CPU/GPU) for computations.
        - global_model (torch.nn.Module): The pre-trained global model.
        - data_loader (torch.utils.data.DataLoader): Shared DataLoader for explanations.
        """
        self.device = device
        self.global_model = global_model
        self.data_loader = data_loader

    def explain_client_model(self, model, num_background=50, num_test_images=14):
        """
        Generates SHAP explanations for a client model.

        Returns:
        - BytesIO: Buffer containing the SHAP plot image.
        - tuple: (shap_numpy, test_numpy) arrays.
        """
        model.to(self.device).eval()
        background_data, _ = next(iter(self.data_loader))
        background_data = background_data[:num_background].to(self.device)
        test_images, _ = next(iter(self.data_loader))
        test_images = test_images[:num_test_images].to(self.device)

        explainer = shap.GradientExplainer(model, background_data)
        shap_values = explainer.shap_values(test_images)
        shap_numpy, test_numpy = self._to_image_arrays(shap_values, test_images)

        shap_plot_buf = io.BytesIO()
        plt.figure()
        shap.image_plot(shap_numpy, -test_numpy)
        plt.savefig(shap_plot_buf, format='png')
        shap_plot_buf.seek(0)
        plt.close()

        return shap_plot_buf, (shap_numpy, test_numpy)

    def explain_global_model(self, num_background=50, num_test_images=14):
        """
        Generates SHAP explanations and a real confusion matrix for the global model.

        Returns:
        - BytesIO: Buffer containing the confusion matrix plot.
        - BytesIO: Buffer containing the SHAP plot.
        - tuple: (shap_numpy, test_numpy) arrays.
        """
        self.global_model.to(self.device).eval()
        background_data, _ = next(iter(self.data_loader))
        background_data = background_data[:num_background].to(self.device)
        test_images, test_labels = next(iter(self.data_loader))
        test_images = test_images[:num_test_images].to(self.device)
        test_labels = test_labels[:num_test_images].to(self.device)

        explainer = shap.GradientExplainer(self.global_model, background_data)
        shap_values = explainer.shap_values(test_images)
        shap_numpy, test_numpy = self._to_image_arrays(shap_values, test_images)

        shap_plot_buf = io.BytesIO()
        plt.figure()
        shap.image_plot(shap_numpy, -test_numpy)
        plt.savefig(shap_plot_buf, format='png')
        shap_plot_buf.seek(0)
        plt.close()

        with torch.inference_mode():
            outputs = self.global_model(test_images)
            _, preds = torch.max(outputs, 1)

        true_labels = test_labels.cpu().numpy()
        pred_labels = preds.cpu().numpy()
        conf_matrix = confusion_matrix(true_labels, pred_labels)

        fig_conf_matrix, ax = plt.subplots(figsize=(8, 8))
        ConfusionMatrixDisplay(conf_matrix).plot(ax=ax)
        plt.title("Confusion Matrix")
        buf_conf_matrix = io.BytesIO()
        plt.savefig(buf_conf_matrix, format='png')
        buf_conf_matrix.seek(0)
        plt.close()

        return buf_conf_matrix, shap_plot_buf, (shap_numpy, test_numpy)

    def explain_aggregation(self, pre_aggregated_state, post_aggregated_state, num_background=50, num_features=10):
        """
        Visualizes the effect of model aggregation using SHAP values and accuracy comparison.

        Returns:
        - BytesIO: Buffer containing the comparison plot.
        """
        model_pre = copy.deepcopy(self.global_model)
        model_pre.load_state_dict(pre_aggregated_state)
        model_pre.to(self.device).eval()

        model_post = copy.deepcopy(self.global_model)
        model_post.load_state_dict(post_aggregated_state)
        model_post.to(self.device).eval()

        background, _ = next(iter(self.data_loader))
        background = background[:num_background].to(self.device)
        explainer_pre = shap.GradientExplainer(model_pre, background)
        explainer_post = shap.GradientExplainer(model_post, background)
        shap_values_pre = explainer_pre.shap_values(background)
        shap_values_post = explainer_post.shap_values(background)

        shap_values_pre_reshaped = [v.reshape(v.shape[0], -1) for v in shap_values_pre]
        shap_values_post_reshaped = [v.reshape(v.shape[0], -1) for v in shap_values_post]

        pre_agg_shap_image = self._capture_shap_summary_plot(shap_values_pre_reshaped, num_features)
        post_agg_shap_image = self._capture_shap_summary_plot(shap_values_post_reshaped, num_features)

        accuracy_pre, accuracy_post, inputs, labels, preds_pre, preds_post = self._evaluate_aggregation(
            model_pre, model_post
        )

        fig, axs = plt.subplots(3, 2, figsize=(20, 15))
        num_examples = min(len(inputs), 3)
        for i in range(num_examples):
            axs[i, 0].imshow(inputs[i].permute(1, 2, 0).cpu().numpy())
            axs[i, 0].set_title(f'Label: {labels[i]}, Pre: {preds_pre[i]}, Post: {preds_post[i]}')
            axs[i, 0].axis('off')

        axs[0, 1].imshow(pre_agg_shap_image)
        axs[0, 1].axis('off')
        axs[0, 1].set_title('Global Model Pre-Aggregation')

        axs[1, 1].imshow(post_agg_shap_image)
        axs[1, 1].axis('off')
        axs[1, 1].set_title('Global Model Post-Aggregation')

        axs[2, 1].bar(['Pre-Aggregation', 'Post-Aggregation'], [accuracy_pre, accuracy_post])
        axs[2, 1].set_title('Model Accuracy Comparison')
        axs[2, 1].set_ylim(0, 1)

        plt.tight_layout()
        plot_buffer = io.BytesIO()
        plt.savefig(plot_buffer, format='png')
        plt.close()
        plot_buffer.seek(0)

        return plot_buffer

    def explain_privacy_impact(self, model, private_model, privacy_params, num_test_images=50):
        """
        Compares SHAP values between an original and a differentially private model.

        Returns:
        - str: Summary text of SHAP value differences.
        - BytesIO: Buffer containing the difference visualization plot.
        """
        background, _ = next(iter(self.data_loader))
        background = background[:num_test_images].to(self.device)

        test_images, _ = next(iter(self.data_loader))
        test_images = test_images[:num_test_images].to(self.device)

        explainer = shap.GradientExplainer(model, background)
        shap_values = explainer.shap_values(test_images)
        explainer.model = private_model
        private_shap_values = explainer.shap_values(test_images)

        diff = np.abs(np.array(shap_values) - np.array(private_shap_values)).mean(axis=0)
        diff_shap_values = diff.flatten()

        interpretation_text = (
            f"Mean difference in SHAP values: {np.mean(diff_shap_values):.4f}.\n"
            f"Max difference in SHAP values: {np.max(diff_shap_values):.4f}.\n"
            f"Privacy noise level: {privacy_params.get('noise_level', 'N/A')}.\n"
        )

        plt.figure(figsize=(10, 6))
        plt.bar(np.arange(len(diff_shap_values)), diff_shap_values)
        plt.xlabel('Feature Index')
        plt.ylabel('Difference in SHAP Value')
        plt.title('Differential Privacy Impact on Model Features')

        plot_buffer = io.BytesIO()
        try:
            plt.savefig(plot_buffer, format='png')
            plot_buffer.seek(0)
        finally:
            plt.close()

        return interpretation_text, plot_buffer

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _evaluate_aggregation(self, model_pre, model_post):
        inputs, labels = next(iter(self.data_loader))
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        with torch.inference_mode():
            _, preds_pre = torch.max(model_pre(inputs), 1)
            _, preds_post = torch.max(model_post(inputs), 1)
        labels_np = labels.cpu().numpy()
        accuracy_pre = accuracy_score(labels_np, preds_pre.cpu().numpy())
        accuracy_post = accuracy_score(labels_np, preds_post.cpu().numpy())
        return accuracy_pre, accuracy_post, inputs, labels, preds_pre, preds_post

    @staticmethod
    def _to_image_arrays(shap_values, images):
        shap_numpy = [np.swapaxes(np.swapaxes(s, 1, -1), 1, 2) for s in shap_values]
        img_np = images.cpu().numpy()
        img_np = np.swapaxes(img_np, 1, -1)
        test_numpy = np.swapaxes(img_np, 1, 2)
        return shap_numpy, test_numpy

    @staticmethod
    def _capture_shap_summary_plot(shap_values, num_features=10):
        shap.summary_plot(shap_values, plot_type="bar", max_display=num_features, show=False)
        fig = plt.gcf()
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        return image
