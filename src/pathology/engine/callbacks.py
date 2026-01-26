import torch
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only

# Import your utility functions. 
# Ensure these are available in src/pathology/utils/anomaly.py
from ..utils.anomaly import find_optimal_t_star, evaluate_anomaly_detection

class AnomalyEvaluationCallback(pl.Callback):
    """
    Callback to perform expensive Anomaly Detection evaluation:
    1. Swaps model weights to EMA.
    2. Finds optimal t*.
    3. Computes AUROC/AUPRC on Pathological dataset.
    4. Swaps weights back.
    """
    def __init__(self, val_loader_healthy, val_loader_pathology, config):
        super().__init__()
        self.healthy_loader = val_loader_healthy
        self.pathology_loader = val_loader_pathology
        self.config = config
        self.best_auroc = 0.0

    @rank_zero_only  # Ensure this runs only on the main process in DDP
    def on_validation_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        
        # Run based on config frequency or at the very end
        should_run = ((epoch + 1) % self.config.find_t_star_every == 0) or (epoch == self.config.epochs - 1)
        
        # Skip if it's sanity check (epoch 0 usually) unless explicitly requested
        if trainer.sanity_checking:
            return

        if not should_run:
            return

        print(f"\n[Epoch {epoch}] Running Anomaly Evaluation (EMA Weights)...")
        
        # 1. Swap to EMA weights
        pl_module.ema.store_and_copy()
        pl_module.eval() # Ensure eval mode
        
        try:
            # 2. Find Optimal t*
            # Note: We pass pl_module.model because find_optimal_t_star expects the diffusion wrapper
            t_star, _ = find_optimal_t_star(
                pl_module.model, 
                self.healthy_loader,
                self.pathology_loader,
                pl_module.device,
                self.config
            )

            # 3. Evaluate using t*
            if t_star is not None:
                metrics = evaluate_anomaly_detection(
                    pl_module.model,
                    self.healthy_loader,
                    self.pathology_loader,
                    pl_module.device,
                    self.config,
                    t_star,
                    epoch
                )
                
                if metrics:
                    auroc = metrics['metrics']['auroc']
                    
                    # Log to Lightning (will show up in TensorBoard/WandB)
                    # We use rank_zero_only=True implicitly via the decorator, 
                    # but trainer.logger handles it.
                    pl_module.log('val/anomaly_auroc', auroc)
                    pl_module.log('val/anomaly_t_star', float(t_star))
                    
                    print(f"Anomaly Result - AUROC: {auroc:.4f} | t*: {t_star}")

                    # Optional: Save "Best AUROC" checkpoint manually
                    if auroc > self.best_auroc:
                        self.best_auroc = auroc
                        trainer.save_checkpoint(
                            f"{self.config.checkpoints_dir}/best_auroc_epoch={epoch}_auroc={auroc:.4f}.ckpt"
                        )
        except Exception as e:
            print(f"Error during anomaly evaluation: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 4. Restore original weights for training
            pl_module.ema.restore()