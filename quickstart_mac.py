"""Mac (Apple Silicon, MPS/CPU) Quick Start for Cosmos Policy — LIBERO checkpoint.

Equivalent of the README "Quick Start", but:
- loads weights from a local directory (no HuggingFace download at runtime)
- runs on MPS (falls back to CPU) after the CUDA-hardcode patches

Setup:
- conda env with requirements-mac.txt installed + `pip install -e . --no-deps`
- weights from https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B
  downloaded into ~/models/cosmos-policy-libero (4 files; see requirements-mac.txt header)

Run:
  /Users/dan/miniconda3/envs/cosmos/bin/python quickstart_mac.py
"""

import os
import pickle

# Weights are expected to be pre-downloaded (no Hub access at runtime); avoids
# slow HEAD-retries when huggingface.co is unreachable. Remove this line to
# allow the run to fetch missing files from the Hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from PIL import Image

from cosmos_policy.experiments.robot.cosmos_utils import (
    get_action,
    get_model,
    init_t5_text_embeddings_cache,
    load_dataset_stats,
)
from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Cosmos-Policy-LIBERO-Predict2-2B")
CKPT = os.path.join(MODEL_DIR, "Cosmos-Policy-LIBERO-Predict2-2B.pt")

cfg = PolicyEvalConfig(
    config="cosmos_predict2_2b_480p_libero__inference_only",
    ckpt_path=CKPT,
    config_file="cosmos_policy/config/config.py",
    dataset_stats_path=os.path.join(MODEL_DIR, "libero_dataset_statistics.json"),
    t5_text_embeddings_path=os.path.join(MODEL_DIR, "libero_t5_embeddings.pkl"),
    use_wrist_image=True,
    use_proprio=True,
    normalize_proprio=True,
    unnormalize_actions=True,
    chunk_size=16,
    num_open_loop_steps=16,
    trained_with_image_aug=True,
    use_jpeg_compression=True,
    flip_images=True,  # Only for LIBERO; images render upside-down
    num_denoising_steps_action=5,
    num_denoising_steps_future_state=1,
    num_denoising_steps_value=1,
)

dataset_stats = load_dataset_stats(cfg.dataset_stats_path)
init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
model, cosmos_config = get_model(cfg)

with open("cosmos_policy/experiments/robot/libero/sample_libero_10_observation.pkl", "rb") as file:
    observation = pickle.load(file)
task_description = "put both the alphabet soup and the tomato sauce in the basket"

action_return_dict = get_action(
    cfg,
    model,
    dataset_stats,
    observation,
    task_description,
    num_denoising_steps_action=cfg.num_denoising_steps_action,
    generate_future_state_and_value_in_parallel=True,
)

print(f"Generated action chunk: {action_return_dict['actions']}")
img_path1, img_path2 = "future_image.png", "future_wrist_image.png"
Image.fromarray(action_return_dict["future_image_predictions"]["future_image"]).save(img_path1)
Image.fromarray(action_return_dict["future_image_predictions"]["future_wrist_image"]).save(img_path2)
print(f"Saved future image predictions to:\n\t{img_path1}\n\t{img_path2}")
print(f"Generated value: {action_return_dict['value_prediction']}")
