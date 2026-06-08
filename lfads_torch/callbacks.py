import io

import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
from PIL import Image
from sklearn.decomposition import PCA

from .metrics import r2_score
from .utils import send_batch_to_device

plt.switch_backend("Agg")


def has_image_loggers(loggers):
    """Checks whether any image loggers are available.

    Parameters
    ----------
    loggers : obj or list[obj]
        An object or list of loggers to search.
    """
    logger_list = loggers if isinstance(loggers, list) else [loggers]
    for logger in logger_list:
        if isinstance(logger, pl.loggers.TensorBoardLogger):
            return True
        elif isinstance(logger, pl.loggers.WandbLogger):
            return True
    return False


def log_figure(loggers, name, fig, step):
    """Logs a figure image to all available image loggers.

    Parameters
    ----------
    loggers : obj or list[obj]
        An object or list of loggers
    name : str
        The name to use for the logged figure
    fig : matplotlib.figure.Figure
        The figure to log
    step : int
        The step to associate with the logged figure
    """
    # Save figure image to in-memory buffer
    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png")
    image = Image.open(img_buf)
    # Distribute image to all image loggers
    logger_list = loggers if isinstance(loggers, list) else [loggers]
    for logger in logger_list:
        if isinstance(logger, pl.loggers.TensorBoardLogger):
            logger.experiment.add_figure(name, fig, step)
        elif isinstance(logger, pl.loggers.WandbLogger):
            logger.log_image(name, [image], step)
    img_buf.close()


class RasterPlot(pl.Callback):
    """Plots validation spiking data side-by-side with
    inferred inputs and rates and logs to tensorboard.
    """

    def __init__(self, split="valid", n_samples=3, log_every_n_epochs=100):
        """Initializes the callback.
        Parameters
        ----------
        n_samples : int, optional
            The number of samples to plot, by default 3
        log_every_n_epochs : int, optional
            The frequency with which to plot and log, by default 100
        """
        assert split in ["train", "valid"]
        self.split = split
        self.n_samples = n_samples
        self.log_every_n_epochs = log_every_n_epochs

    def on_validation_epoch_end(self, trainer, pl_module):
        """Logs plots at the end of the validation epoch.
        Parameters
        ----------
        trainer : pytorch_lightning.Trainer
            The trainer currently handling the model.
        pl_module : pytorch_lightning.LightningModule
            The model currently being trained.
        """
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return
        # Check for any image loggers
        if not has_image_loggers(trainer.loggers):
            return
        # Get data samples from the dataloaders
        if self.split == "valid":
            dataloader = trainer.datamodule.val_dataloader()
        else:
            dataloader = trainer.datamodule.train_dataloader(shuffle=False)
        batch = next(iter(dataloader))
        # Determine which sessions are in the batch
        sessions = sorted(batch.keys())
        # Move data to the right device
        batch = send_batch_to_device(batch, pl_module.device)
        # Compute model output
        output = pl_module.predict_step(
            batch=batch,
            batch_idx=None,
            sample_posteriors=True,
        )
        # Discard the extra data - only the SessionBatches are relevant here
        batch = {s: b[0] for s, b in batch.items()}
        # Log a few example outputs for each session
        for s in sessions:
            # Convert everything to numpy
            encod_data = batch[s].encod_data.detach().cpu().numpy()
            recon_data = batch[s].recon_data.detach().cpu().numpy()
            truth = batch[s].truth.detach().cpu().numpy()
            means = output[s].output_params.detach().cpu().numpy()
            inputs = output[s].gen_inputs.detach().cpu().numpy()
            # Compute data sizes
            _, steps_encod, neur_encod = encod_data.shape
            _, steps_recon, neur_recon = recon_data.shape
            # Decide on how to plot panels
            if np.all(np.isnan(truth)):
                plot_arrays = [recon_data, means, inputs]
                height_ratios = [3, 3, 1]
            else:
                plot_arrays = [recon_data, truth, means, inputs]
                height_ratios = [3, 3, 3, 1]
            # Create subplots
            fig, axes = plt.subplots(
                len(plot_arrays),
                self.n_samples,
                sharex=True,
                sharey="row",
                figsize=(3 * self.n_samples, 10),
                gridspec_kw={"height_ratios": height_ratios},
            )
            for i, ax_col in enumerate(axes.T):
                for j, (ax, array) in enumerate(zip(ax_col, plot_arrays)):
                    if j < len(plot_arrays) - 1:
                        ax.imshow(array[i].T, interpolation="none", aspect="auto")
                        ax.vlines(steps_encod, 0, neur_recon, color="orange")
                        ax.hlines(neur_encod, 0, steps_recon, color="orange")
                        ax.set_xlim(0, steps_recon)
                        ax.set_ylim(0, neur_recon)
                    else:
                        ax.plot(array[i])
            plt.tight_layout()
            # Log the figure
            log_figure(
                trainer.loggers,
                f"{self.split}/raster_plot/sess{s}",
                fig,
                trainer.global_step,
            )


class TrajectoryPlot(pl.Callback):
    """Plots the top-3 PC's of the latent trajectory for
    all samples in the validation set and logs to tensorboard.
    """

    def __init__(self, log_every_n_epochs=100):
        """Initializes the callback.

        Parameters
        ----------
        log_every_n_epochs : int, optional
            The frequency with which to plot and log, by default 100
        """
        self.log_every_n_epochs = log_every_n_epochs

    def on_validation_epoch_end(self, trainer, pl_module):
        """Logs plots at the end of the validation epoch.

        Parameters
        ----------
        trainer : pytorch_lightning.Trainer
            The trainer currently handling the model.
        pl_module : pytorch_lightning.LightningModule
            The model currently being trained.
        """
        # Skip evaluation for most epochs to save time
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return
        # Check for any image loggers
        if not has_image_loggers(trainer.loggers):
            return
        # Get only the validation dataloaders
        pred_dls = trainer.datamodule.predict_dataloader()
        dataloaders = {s: dls["valid"] for s, dls in pred_dls.items()}
        # Compute outputs and plot for one session at a time
        for s, dataloader in dataloaders.items():
            latents = []
            for batch in dataloader:
                # Move data to the right device
                batch = send_batch_to_device({s: batch}, pl_module.device)
                # Perform the forward pass through the model
                output = pl_module.predict_step(batch, None, sample_posteriors=False)[s]
                latents.append(output.factors)
            latents = torch.cat(latents).detach().cpu().numpy()
            # Reduce dimensionality if necessary
            n_samp, n_step, n_lats = latents.shape
            if n_lats > 3:
                latents_flat = latents.reshape(-1, n_lats)
                pca = PCA(n_components=3)
                latents = pca.fit_transform(latents_flat)
                latents = latents.reshape(n_samp, n_step, 3)
                explained_variance = np.sum(pca.explained_variance_ratio_)
            else:
                explained_variance = 1.0
            # Create figure and plot trajectories
            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection="3d")
            for traj in latents:
                ax.plot(*traj.T, alpha=0.2, linewidth=0.5)
            ax.scatter(*latents[:, 0, :].T, alpha=0.1, s=10, c="g")
            ax.scatter(*latents[:, -1, :].T, alpha=0.1, s=10, c="r")
            ax.set_title(f"explained variance: {explained_variance:.2f}")
            plt.tight_layout()
            # Log the figure
            log_figure(
                trainer.loggers,
                f"trajectory_plot/sess{s}",
                fig,
                trainer.global_step,
            )


class TestEval(pl.Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        test_batch = send_batch_to_device(
            trainer.datamodule.test_data[0][0], pl_module.device
        )
        _, esl, edd = test_batch.encod_data.shape
        test_output = pl_module(test_batch, output_means=False)[0]
        test_recon = pl_module.recon[0].compute_loss(
            test_batch.encod_data,
            test_output.output_params[:, :esl, :edd],
        )
        pl_module.log("test/recon", test_recon)


class R2AndICPlot(pl.Callback):
    """Logs full-dataset R2 score and a 2D PCA scatter of IC encoder outputs
    to all image loggers (TensorBoard / W&B) each `log_every_n_epochs` epochs.
    """

    def __init__(self, log_every_n_epochs=10):
        self.log_every_n_epochs = log_every_n_epochs

    def on_validation_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return

        pred_dls = trainer.datamodule.predict_dataloader()
        # predict_dataloader returns {session: {"train": dl, "valid": dl, ...}}
        dataloaders = {s: dls["valid"] for s, dls in pred_dls.items()}

        for s, dataloader in dataloaders.items():
            all_ic_means, all_preds, all_targets = [], [], []

            for batch in dataloader:
                batch = send_batch_to_device({s: batch}, pl_module.device)
                sb = batch[s][0]  # SessionBatch on device
                with torch.no_grad():
                    output = pl_module.predict_step(
                        batch, None, sample_posteriors=False
                    )[s]
                all_ic_means.append(output.ic_mean.detach().cpu())
                all_preds.append(output.output_params.detach().cpu())
                all_targets.append(sb.recon_data.detach().cpu())

            ic_means = torch.cat(all_ic_means)  # (n_trials, ic_dim)
            preds = torch.cat(all_preds)  # (n_trials, n_time, n_neurons)
            targets = torch.cat(all_targets)  # (n_trials, n_time, n_neurons)

            # --- R2 over full validation set ---
            preds_flat = preds.reshape(-1, preds.shape[-1])
            targets_flat = targets.reshape(-1, targets.shape[-1])
            # Mask neurons with zero variance to avoid 0/0 = NaN
            ss_tot = torch.sum((targets_flat - targets_flat.mean(0)) ** 2, dim=0)
            valid_neurons = ss_tot > 0
            r2 = r2_score(
                preds_flat[:, valid_neurons], targets_flat[:, valid_neurons]
            ).item()
            pl_module.log(
                f"valid/r2_full/sess{s}",
                r2,
                on_step=False,
                on_epoch=True,
            )

            # --- 2D PCA of IC means ---
            if not has_image_loggers(trainer.loggers):
                continue

            ic_np = ic_means.numpy()
            n_components = min(2, ic_np.shape[-1])
            pca = PCA(n_components=n_components)
            ic_2d = pca.fit_transform(ic_np)
            explained = pca.explained_variance_ratio_

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.scatter(ic_2d[:, 0], ic_2d[:, 1], alpha=0.5, s=8, linewidths=0)
            ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
            ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
            ax.set_title(
                f"IC encoder — 2D PCA  (sess{s}, epoch {trainer.current_epoch})"
            )
            plt.tight_layout()
            log_figure(
                trainer.loggers,
                f"ic_pca/sess{s}",
                fig,
                trainer.global_step,
            )
            plt.close(fig)
