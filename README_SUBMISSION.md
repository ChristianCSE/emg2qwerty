# C147/247 Final Project
### Fall 2026 


I've set trainer.max_epochs already to 60 in base.yaml, so it doesn't need to be set in the CLI command. 

# Commands For Running Baseline Encoder / Model  

`baseline model (model=tds_conv_ctc)`
```shell
python -m emg2qwerty.train model=tds_conv_ctc user=single_user \
trainer.accelerator=gpu trainer.devices=1 
```
Checkpoint & log file

`baseline BiLSTM (model=rnn_ctc rnn_type=lstm bidirectional=true)`
```bash
python -m emg2qwerty.train model=rnn_ctc user=single_user \
module.bidirectional=true rnn_type=lstm \
trainer.accelerator=gpu trainer.devices=1
```
Checkpoint & log file

`baseline BiGRU (model=rnn_ctc rnn_type=gru bidirectional=true)`
```bash
python -m emg2qwerty.train model=rnn_ctc user=single_user \
module.bidirectional=true rnn_type=gru \
trainer.accelerator=gpu trainer.devices=1
```
Checkpoint & log file

`baseline TDS-BiLSTM Hybrid (model=tds_bi_lstm_rnn_ctc)`
```bash
python -m emg2qwerty.train model=tds_bi_lstm_rnn_ctc user=single_user \
trainer.accelerator=gpu trainer.devices=1
```
Checkpoint & log file

# Commands For Running Experiments on Baseline TDS 

`TDS wristband electrode rotation (RandomBandRotation off)`
```bash
python -m emg2qwerty.train model=tds_conv_ctc user=single_user \
trainer.accelerator=gpu trainer.devices=1 \
'band_rotation.offsets=[0]'
```
Checkpoint & log file

`TDS wristband electrode rotation (MultiBandRotationInvariantMLP off)`
```bash
python -m emg2qwerty.train model=tds_conv_ctc user=single_user \
trainer.accelerator=gpu trainer.devices=1 \
'module.mlp_electrodes_offsets=[0]' 
```
Checkpoint & log file

`Electrode Channel Ablation Masking`
The number is for the number of individual wristband electrodes that'll get masked. 
The indices for the electrodes on the wristband  are randomly generated. 
```bash
python -m emg2qwerty.train \
  trainer.accelerator=gpu trainer.devices=1 \
  electrode_aug.inactive_left_wrist_electrodes=3 \
  electrode_aug.inactive_right_wrist_electrodes=3 \ 
```
Checkpoint & log file

`Kernel Sizing`
Kernel size for the convolution 
```bash
python -m emg2qwerty.train \
  trainer.accelerator=gpu trainer.devices=1 \
  module.kernel_width = 40 
```
Checkpoint & log file

`Random Frequencyu Bin Masking`
This is the default masking behavior. 
On a given electrode we pick the number of masks, a random number between 0 and n_freq_masks, 
and the size of the mask, a number between 0 and freq_mask_param.
```bash
python -m emg2qwerty.train \ 
  trainer.accelerator=gpu trainer.devices=1 \
  specaug.freq_mask_param=6 specaug.n_freq_masks=5 
```
Checkpoint & log file

`Direct Frequency Bin Masking`
For all electrodes, the given bins are masked. 
````bash
python -m emg2qwerty.train \
  trainer.accelerator=gpu trainer.devices=1 \
  'specaug.inactive_frequency_bins=[29,30,31,32]'
````
Checkpoint & log file

`Baseline Greedy`
```
TDS
- ~/emg2qwerty/logs/2026-12-01/15-44-23/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-01/15-44-23/'epoch=52-step=6360.ckpt'

BiLSTM
- ~/emg2qwerty/logs/2026-12-01/16-45-33/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-01/16-45-33/'epoch=58-step=7080.ckpt'

BiGru
- ~/emg2qwerty/logs/2026-12-02/16-54-00/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-02/16-54-00/'epoch=56-step=6840.ckpt'

Hybrid
- ~/emg2qwerty/logs/2026-12-04/18-37-57/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-04/18-37-57/'epoch=58-step=7080.ckpt'
```

`Baseline beam search`
```
TDS
- ~/emg2qwerty/logs/2026-12-03/23-56-15/hydra_configs/config.yaml

BiLSTM
- ~/emg2qwerty/logs/2026-12-04/00-40-00/hydra_configs/config.yaml

BiGru
- ~/emg2qwerty/logs/2026-12-04/01-25-03/hydra_configs/config.yaml

Hybrid
- ~/emg2qwerty/logs/2026-12-04/19-42-10/hydra_configs/config.yaml
```


`TDS wristband electrode rotation (RandomBandRotation off)`
```
band_rotation.offsets=[0]
- ~/emg2qwerty/logs/2026-12-01/19-36-26/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-01/19-36-26/checkpoints/'epoch=56-step=6840.ckpt'

```

`TDS wristband electrode rotation (MultiBandRotationInvariantMLP off)`
```
module.mlp_electrodes_offsets=[0]
- ~/emg2qwerty/logs/2026-12-03/22-08-26/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-03/22-08-26/checkpoints/epoch=59-step=7200.ckpt
```

`Both`
```
module.mlp_electrodes_offsets=[0] and band_rotation.offsets=[0]
- ~/emg2qwerty/logs/2026-12-05/21-17-23/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-05/21-17-23/checkpoints/'epoch=58-step=7080.ckpt'
```


`Random Electrode Channel Ablation Masking`
```
inactive_left_wrist_electrodes 3
inactive_right_wrist_electrodes 3
- ~/emg2qwerty/logs/2026-12-06/16-41-04/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-06/16-41-04/checkpoints/'epoch=57-step=6960.ckpt'

inactive_left_wrist_electrodes 6
inactive_right_wrist_electrodes 6
- ~/emg2qwerty/logs/2026-12-06/20-18-59/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-06/20-18-59/checkpoints/'epoch=56-step=6840.ckpt'

inactive_left_wrist_electrodes 10
inactive_right_wrist_electrodes 10
- ~/emg2qwerty/logs/2026-12-06/20-55-23/hydra_configs/config.yaml
~/emg2qwerty/logs/2026-12-06/20-55-23/checkpoints/'epoch=57-step=6960.ckpt'

inactive_left_wrist_electrodes 14
inactive_right_wrist_electrodes 14
- ~/emg2qwerty/logs/2026-12-06/22-09-44/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-06/22-09-44/checkpoints/'epoch=59-step=7200.ckpt'
```


`Kernel Sizing`
```
kernel_width:48
- ~/emg2qwerty/logs/2026-12-07/01-17-18/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-07/01-17-18/checkpoints/'56-step=6840.ckpt'

kernel_width: 40
- ~/emg2qwerty/logs/2026-12-03/00-13-01/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-03/00-13-01/checkpoints/'epoch=57-step=6960.ckpt'

kernel_width: 32 (base)

kernel_width: 28
- ~/emg2qwerty/logs/2026-12-06/03-36-42/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-06/03-36-42/checkpoints/'epoch=56-step=6840.ckpt'

kernel_width: 24
- ~/emg2qwerty/logs/2026-12-02/22-20-09/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-02/22-20-09/checkpoints/'epoch=56-step=6840.ckpt'
```


`Frequency bin masking`
```
(base)
n_masks: 2
mask_size: 4

n_masks: 2
mask_size: 12
- ~/emg2qwerty/logs/2026-12-03/01-39-38/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-03/01-39-38/checkpoints/'epoch=58-step=7080.ckpt'

n_masks: 2
mask_size: 16
- ~/emg2qwerty/logs/2026-12-06/23-07-07/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-06/23-07-07/checkpoints/'epoch=57-step=6960.ckpt'

n_masks: 6
mask_size: 6
- ~/emg2qwerty/logs/2026-12-06/23-57-44/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-06/23-57-44/checkpoints/'epoch=56-step=6840.ckpt'
```

`Direct Frequency Bin Masking`
```
inactive_frequency_bins=[29,30,31,32]
- ~/emg2qwerty/logs/2026-12-04/22-43-34/hydra_configs/config.yaml
- ~/emg2qwerty/logs/2026-12-04/22-43-34/checkpoints/'epoch=30-step=3720.ckpt'
```