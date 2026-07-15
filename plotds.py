import matplotlib.pyplot as plt
import librosa
import os
import utils
import librosa.display
import torch
import torch.nn.functional as F
import torchaudio
from simclrv2 import SimCLRv2, SimCLRv2_ft
from data_func.view_generator import ViewGenerator


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sr = 16000

machine_type = "slider"
path_train = "../../data/dataset/slider/test"
path_test = "../../data/dataset/slider/test"

filename_train = "normal_id_00_00000000.wav"
filename_test = "anomaly_id_00_00000000.wav"
version = 'STgram-MFN-Contrastive-pretrain-supcon(margin=False,t=0.1,b=64)-finetune-ArcFace(m=1.0,s=30,sub=1)'
model_path = f'./model_params/{version}/finetune/checkpoint_best.pth.tar'
save_path ="sgram_tgram"
os.makedirs(save_path, exist_ok=True)

# remove extension
base_name = os.path.splitext(filename_train)[0]  # e.g., "normal_id_00_00000001"

# create save paths
mel_save = os.path.join(save_path, f"{base_name}_mel.png")
tgram_save = os.path.join(save_path, f"{base_name}_tgram.png")

# print(mel_save)
# print(tgram_save)
x = os.path.join(path_test,filename_test)
waveform, _ = torchaudio.load(x)
print("T-waveform shape:", waveform.shape)
viewg = ViewGenerator(sr=sr)
mel_spec = viewg(waveform)
print(mel_spec.shape)

# ---------------- LOAD MODEL ----------------
net = SimCLRv2()
ft_net = SimCLRv2_ft(net, n_classes=41, use_arcface=True)
checkpoint = torch.load(model_path, map_location=device)
ft_net.load_state_dict(checkpoint['clf_state_dict'])
ft_net = ft_net.to(device).eval()

# ---------------- TGRAM OUTPUT ----------------
waveform = waveform.to(device)
with torch.no_grad():
    tgram_out = ft_net.encoder.tgramnet(waveform.unsqueeze(1))  # [B, mel_bins, time]

print("T-gram output shape:", tgram_out.shape)


# mel_spec = mel_spec.to(device)
# tgram_out = tgram_out.to(device)

# catshape = torch.cat((mel_spec, tgram_out), dim=1)
# print(catshape.shape)
# print(mel_np.shape)
# print(tgram_np.shape)

# ---------------- VIS
mel_np = mel_spec.squeeze().cpu().numpy()
tgram_np = tgram_out.squeeze().cpu().numpy()

# Plot and save mel-spectrogram
plt.figure(figsize=(10, 4))
librosa.display.specshow(mel_np, sr=sr, hop_length=512, x_axis='time', y_axis='mel')
plt.title('Mel-Spectrogram (ViewGenerator)')
plt.colorbar(format="%+2.0f dB")
plt.tight_layout()
plt.savefig(mel_save, dpi=300)
plt.close()
print(f"Saved Mel-Spectrogram → {mel_save}")

# Plot and save t-gram output
plt.figure(figsize=(10, 4))
librosa.display.specshow(tgram_np, sr=sr, hop_length=512)#, x_axis='time',)# y_axis='mel')
plt.title('T-gram Output (temporal Encoder)')
plt.colorbar(format="%+2.0f dB")
plt.tight_layout()
plt.savefig(tgram_save, dpi=300)
plt.close()
print(f"Saved T-gram Output → {tgram_save}")