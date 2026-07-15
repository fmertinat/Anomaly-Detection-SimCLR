import torch
import yaml
import argparse
from torchvision import models

from simclrv2 import SimCLRv2, SimCLRv2_ft
from trainer_debug import ASDTrainer
import utils


# ---------- Load config ----------
config_path = './config.yaml'
with open(config_path) as f:
    params = yaml.safe_load(f)

# ---------- Parse args ----------
parser = argparse.ArgumentParser(description='STgram-MFN-Contrastive')
for key, value in params.items():
    parser.add_argument(f'--{key}', default=value, type=type(value))

args = parser.parse_args()

# Manual overrides
args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
args.use_arcface = True
args.input_mode = 'tgram_only'
args.version = 'STgram-MFN-Contrastive-pretrain-supcon(con_m=False,t=0.1,b=42)-finetune-ArcFace(m=0.9,s=30,sub=1)-b=42-con_ep=11,ep=11_tgram'
args.model_dir = './model_params'   # adjust if your model folder differs
args.result_dir = './results'
args.data_dir = '../../data'        # change if necessary
args.dp=False

# ---------- Init model ----------
print("Initializing model...")
base_model = SimCLRv2()                             # create backbone
model = SimCLRv2_ft(
    simclrv2_model=base_model,
    n_classes=41,
    c_dim=128,
    pretrain=True,
    use_arcface=args.use_arcface,
    m=args.m if hasattr(args, "m") else 0.9,
    s=args.s if hasattr(args, "s") else 30,
    sub=args.sub_center if hasattr(args, "sub_center") else 1
).to(args.device)

# ---------- Load checkpoint ----------
checkpoint_path = f"{args.model_dir}/{args.version}/finetune/checkpoint_0004.pth.tar"
print(f"Loading checkpoint: {checkpoint_path}")
checkpoint = torch.load(checkpoint_path, map_location=args.device)

model.load_state_dict(checkpoint['clf_state_dict'], strict=False)
print(f"✅ Loaded fine-tune checkpoint (epoch {checkpoint.get('epoch', 'unknown')})")

# ---------- Init trainer ----------
trainer = ASDTrainer(
    data_dir=args.data_dir,
    id_fctor=args.ID_factor if hasattr(args, 'ID_factor') else params['ID_factor'],
    classifier=model,
    optimizer=None,
    scheduler=None,
    args=args
)

# ---------- Run test ----------
print("Running evaluation...")
auc, pauc = trainer.test(save=True, gmm_n=False, debug=False)
print(f"✅ Checkpoint test result — AUC: {auc:.4f}, pAUC: {pauc:.4f}")
