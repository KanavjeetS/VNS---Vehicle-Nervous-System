import torch
import pytorch_lightning as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import QuantileLoss
from config import Config

class EngineRULPredictor(pl.LightningModule):
    def __init__(self, training_data: TimeSeriesDataSet = None, learning_rate=Config.LEARNING_RATE):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        
        if training_data:
            self.tft = TemporalFusionTransformer.from_dataset(
                training_data,
                learning_rate=learning_rate,
                hidden_size=16,
                attention_head_size=1,
                dropout=0.1,
                hidden_continuous_size=8,
                output_size=7,  # 7 quantiles for QuantileLoss
                loss=QuantileLoss(),
                log_interval=10,
                reduce_on_plateau_patience=4,
            )
        else:
            self.tft = None # Delayed initialization if dataset not provided immediately

    def forward(self, x):
        return self.tft(x)

    def training_step(self, batch, batch_idx):
        return self.tft.training_step(batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        return self.tft.validation_step(batch, batch_idx)

    def configure_optimizers(self):
        return self.tft.configure_optimizers()

    @classmethod
    def create_dataset(cls, data, feature_cols=None):
        """
        Creates a TimeSeriesDataSet from the pandas dataframe.
        Expects dataframe with 'unit', 'time', 'RUL', and feature columns.
        """
        # Ensure time is integer for correct sequence handling
        data["time_idx"] = data["time"] 
        
        # Define features
        if feature_cols is None:
            feature_cols = [f's{i}' for i in range(1, 22)]
        
        training_cutoff = data["time_idx"].max() - Config.SEQUENCE_LENGTH
        
        max_encoder_length = Config.SEQUENCE_LENGTH
        max_prediction_length = 1 # We predict RUL at the next step (or current)
        
        training = TimeSeriesDataSet(
            data[lambda x: x.time_idx <= training_cutoff],
            time_idx="time_idx",
            target="RUL",
            group_ids=["unit"],
            min_encoder_length=max_encoder_length // 2,
            max_encoder_length=max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=max_prediction_length,
            static_categoricals=[],
            static_reals=[],
            time_varying_known_categoricals=[],
            time_varying_known_reals=["time_idx"],
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=feature_cols,
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )
        
        return training
