import matplotlib.pyplot as plt
import librosa
import librosa.display
import os
import torch
import torchaudio
from simclrv2 import SimCLRv2, SimCLRv2_ft
from data_func.view_generator import ViewGenerator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sr = 16000

machine_type = "ToyConveyor"
path_data = f"../../data/dataset/{machine_type}/test"

filename_train = "normal_id_01_00000000.wav"
filename_test = "anomaly_id_01_00000095.wav"
filem = "anomaly_id_01_00000115.wav"

version = 'STgram-MFN-Contrastive-pretrain-supcon(margin=False,t=0.1,b=64)-finetune-ArcFace(m=1.0,s=30,sub=1)'
model_path = f'./model_params/{version}/finetune/checkpoint_best.pth.tar'

save_path = "sgram_tgram"
os.makedirs(save_path, exist_ok=True)

current_file = filename_train

base_name = os.path.splitext(current_file)[0]
combined_save = os.path.join(save_path, f"{machine_type}_{base_name}_g.png")

# ---------------- LOAD AUDIO ----------------
x = os.path.join(path_data, current_file)
waveform, _ = torchaudio.load(x)  # [1, T]
print("Waveform shape:", waveform.shape)

# ---------------- MEL-SPECTROGRAM ----------------
viewg = ViewGenerator(sr=sr)
mel_spec = viewg(waveform.cpu())  # CPU input, avoids device mismatch
mel_np = mel_spec.squeeze().numpy()

# ---------------- LOAD MODEL ----------------
net = SimCLRv2()
ft_net = SimCLRv2_ft(net, n_classes=41, use_arcface=True)
checkpoint = torch.load(model_path, map_location=device)
ft_net.load_state_dict(checkpoint['clf_state_dict'])
ft_net = ft_net.to(device).eval()

# ---------------- T-GRAM ----------------
waveform = waveform.to(device)
with torch.no_grad():
    tgram_out = ft_net.encoder.tgramnet(waveform.unsqueeze(1))  # [B, mel_bins, time]
tgram_np = tgram_out.squeeze().cpu().numpy()

# ---------------- PLOT SUBPLOTS ----------------
plt.figure(figsize=(14, 5))

# Mel-Spectrogram
plt.subplot(1, 2, 1)
librosa.display.specshow(mel_np, sr=sr, hop_length=512, x_axis='time', y_axis='mel')
plt.title('Mel-Spectrogram')
plt.colorbar(format="%+2.0f dB")

# T-gram
plt.subplot(1, 2, 2)
librosa.display.specshow(tgram_np, sr=sr, hop_length=512, x_axis='time')
plt.title('T-gram Output')
plt.colorbar(format="%+2.0f dB")

plt.tight_layout()
plt.savefig(combined_save, dpi=300)
plt.close()
print(f"Saved combined plot → {combined_save}")
