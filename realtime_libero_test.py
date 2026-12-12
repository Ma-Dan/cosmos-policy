"""Real-time rendering test for Cosmos Policy on LIBERO (Mac / Apple Silicon, MPS).

Closed-loop control with a live view: runs the LIBERO checkpoint in the actual
LIBERO simulator, executes the predicted 16-step action chunks open-loop
(same episode logic as run_libero_eval: 10 settle steps, default initial
states, suite-specific max steps) and renders the scene live in a matplotlib
window, paced to a target control rate.

Run (Mac):
  /Users/dan/miniconda3/envs/cosmos/bin/python realtime_libero_test.py --suite libero_10 --task-id 0

List tasks in a suite:
  /Users/dan/miniconda3/envs/cosmos/bin/python realtime_libero_test.py --suite libero_10 --list-tasks

Notes:
  * Model loading takes a few minutes; each action-chunk query takes several
    seconds on MPS (the window freezes while inferring, then the chunk
    executes at the --hz control rate).
  * Images are shown upright (the model's frame): raw LIBERO renders are
    upside-down and are flipped for display, predictions are shown as
    generated. Real and predicted panels always share one orientation;
    --flip-display switches both to the raw env frame.
"""

import argparse
import os
import pickle
import time
from collections import deque

# Weights are pre-downloaded; avoid Hub access at runtime (see quickstart_mac.py).
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Pre-parse --device into COSMOS_DEVICE before cosmos_policy imports: the inference
# device is resolved once at import time (get_inference_device), so an override must
# be visible before the first cosmos_policy module is imported.
import sys

for _i, _arg in enumerate(sys.argv):
    if _arg == "--device" and _i + 1 < len(sys.argv) and sys.argv[_i + 1] != "auto":
        os.environ["COSMOS_DEVICE"] = sys.argv[_i + 1]

import numpy as np
import torch

from cosmos_policy.experiments.robot.cosmos_utils import (
    get_action,
    get_model,
    init_t5_text_embeddings_cache,
    load_dataset_stats,
)
from cosmos_policy.utils.utils import get_inference_device
from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env
from cosmos_policy.experiments.robot.libero.run_libero_eval import (
    TASK_MAX_STEPS,
    PolicyEvalConfig,
    get_libero_dummy_action,
    prepare_observation,
)
from cosmos_policy.utils.utils import set_seed_everywhere

from libero.libero import benchmark

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Cosmos-Policy-LIBERO-Predict2-2B")

AVAILABLE_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90", "libero_100"]

NUM_STEPS_WAIT = 10  # no-op steps at episode start so objects settle (parity with run_libero_eval)


def parse_args():
    p = argparse.ArgumentParser(description="Real-time rendering test for Cosmos Policy on LIBERO")
    p.add_argument("--suite", default="libero_10", choices=AVAILABLE_SUITES, help="LIBERO task suite")
    p.add_argument("--task-id", type=int, default=0, help="Task index within the suite (see --list-tasks)")
    p.add_argument("--task-name", default=None, help="Select task by language substring instead of --task-id")
    p.add_argument("--list-tasks", action="store_true", help="List tasks of --suite and exit")
    p.add_argument("--episodes", type=int, default=1, help="Number of episodes (initial states) to run")
    p.add_argument("--seed", type=int, default=1, help="Base seed (as in the eval: 195/196/197 are common)")
    p.add_argument("--hz", type=float, default=20.0,
                   help="Control-rate pacing while executing a chunk (0 = as fast as possible)")
    p.add_argument("--max-steps", type=int, default=0, help="Override suite max steps (0 = suite default)")
    p.add_argument("--no-render", action="store_true", help="Headless: no live window")
    p.add_argument("--save-video", action="store_true", help="Save the episode replay (live view) as MP4")
    p.add_argument("--flip-display", action="store_true",
                   help="Show everything in the raw env frame (upside-down) instead of the default "
                        "upright model frame; real and predicted panels always share one orientation")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                   help="Inference device (auto = cuda:0 -> mps -> cpu). CPU is far slower than "
                        "MPS for this workload (debug only); set via COSMOS_DEVICE env var")
    p.add_argument("--num-denoising-steps-action", type=int, default=5, help="Denoising steps for actions")
    return p.parse_args()


def select_task(args, task_suite):
    tasks = [task_suite.get_task(i) for i in range(task_suite.n_tasks)]
    if args.list_tasks:
        print(f"Tasks in suite '{args.suite}':")
        for i, t in enumerate(tasks):
            print(f"  {i:3d}: {t.language}")
        raise SystemExit(0)
    if args.task_name is not None:
        matches = [i for i, t in enumerate(tasks) if args.task_name.lower() in t.language.lower()]
        if len(matches) == 0:
            print(f"No task matching '{args.task_name}'. Use --list-tasks to see available tasks.")
            raise SystemExit(1)
        if len(matches) > 1:
            print(f"Multiple tasks match '{args.task_name}':")
            for i in matches:
                print(f"  {i:3d}: {tasks[i].language}")
            raise SystemExit(1)
        return matches[0], tasks[matches[0]]
    if not (0 <= args.task_id < task_suite.n_tasks):
        print(f"--task-id must be in [0, {task_suite.n_tasks - 1}]. Use --list-tasks to see available tasks.")
        raise SystemExit(1)
    return args.task_id, tasks[args.task_id]


class LiveView:
    """matplotlib 2x2 live view: (real agentview | real wrist) / (predicted future | predicted wrist)."""

    def __init__(self, enabled: bool, flip: bool, hz: float):
        self.enabled = enabled
        self.flip = flip
        self.period = (1.0 / hz) if hz and hz > 0 else 0.0
        self.frames = []  # replay frames for --save-video
        if not enabled:
            return
        import matplotlib.pyplot as plt

        self.plt = plt
        plt.ion()
        self.fig, self.axes = plt.subplots(2, 2, figsize=(8, 8))
        self.imgs = []
        titles = [
            ["real: agentview", "real: wrist"],
            ["predicted: future agentview", "predicted: future wrist"],
        ]
        for ax_row, title_row in zip(self.axes, titles):
            for ax, title in zip(ax_row, title_row):
                ax.set_title(title)
                ax.set_xticks([])
                ax.set_yticks([])
                self.imgs.append(ax.imshow(np.zeros((256, 256, 3), dtype=np.uint8)))
        self.status = self.fig.suptitle("", fontsize=10)
        self.fig.canvas.manager.set_window_title("Cosmos Policy — LIBERO realtime test")
        self.fig.tight_layout(rect=(0, 0, 1, 0.95))
        plt.show(block=False)
        plt.pause(0.2)

    def _disp_real(self, img: np.ndarray) -> np.ndarray:
        # Raw env renders are upside-down; flip them to the upright (model) frame.
        return img if self.flip else np.flipud(img)

    def _disp_pred(self, img: np.ndarray) -> np.ndarray:
        # Predictions already come back in the upright (model) frame.
        return np.flipud(img) if self.flip else img

    def update(self, real_img, real_wrist, pred_img, pred_wrist, status: str):
        if not self.enabled:
            if self.period:
                time.sleep(self.period)
            return
        panels = [
            (self._disp_real, real_img),
            (self._disp_real, real_wrist),
            (self._disp_pred, pred_img),
            (self._disp_pred, pred_wrist),
        ]
        for im, (disp, img) in zip(self.imgs, panels):
            if img is not None:
                im.set_data(disp(img))
        self.status.set_text(status)
        self.plt.pause(0.001)  # process GUI events
        if self.period:
            time.sleep(self.period)

    def capture(self, fallback_frame=None):
        """Grab the current canvas for the replay video (or the raw frame headless)."""
        if self.enabled:
            self.fig.canvas.draw()
            return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()
        if fallback_frame is not None:
            return fallback_frame.copy()
        return None


def run_episode(args, cfg, env, task_description, model, dataset_stats, initial_state, live, max_steps):
    t = 0
    action_queue = deque(maxlen=cfg.num_open_loop_steps)
    success = False
    query_times = []
    value_prediction = float("nan")
    future_predictions = {}

    env.reset()
    obs = env.set_init_state(initial_state)

    while t < max_steps + NUM_STEPS_WAIT:
        # Let objects settle before starting
        if t < NUM_STEPS_WAIT:
            obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
            live.update(None, None, None, None, f"warming up ({t + 1}/{NUM_STEPS_WAIT})")
            t += 1
            continue

        observation = prepare_observation(obs, 256, cfg.flip_images)

        # Requery the policy when the action queue is drained
        if len(action_queue) == 0:
            if get_inference_device().type == "mps":
                torch.mps.synchronize()
            start = time.time()
            action_return_dict = get_action(
                cfg,
                model,
                dataset_stats,
                observation,
                task_description,
                seed=cfg.seed,
                randomize_seed=False,
                num_denoising_steps_action=cfg.num_denoising_steps_action,
                generate_future_state_and_value_in_parallel=True,
            )
            query_time = time.time() - start
            query_times.append(query_time)
            value_prediction = float(np.asarray(action_return_dict["value_prediction"]).reshape(-1)[0])
            future_predictions = action_return_dict.get("future_image_predictions", {})
            action_queue.extend(action_return_dict["actions"])
            print(
                f"[chunk {len(query_times)}] query {query_time:.2f}s | "
                f"value {value_prediction:.3f} | chunk of {len(action_queue)} actions"
            )

        action = action_queue.popleft()
        print(f"t: {t}\t action: {np.round(np.asarray(action), 3)}")

        obs, _, done, _ = env.step(action.tolist())
        if done:
            success = True
            break
        t += 1

        live.update(
            obs["agentview_image"],
            obs["robot0_eye_in_hand_image"],
            future_predictions.get("future_image"),
            future_predictions.get("future_wrist_image"),
            (
                f"t={t} | chunk {len(query_times)}, {len(action_queue)} left | "
                f"last query {query_times[-1]:.1f}s | value {value_prediction:.3f}"
            ),
        )
        if args.save_video:
            frame = live.capture(fallback_frame=obs["agentview_image"])
            if frame is not None:
                live.frames.append(frame)

    return success, t, query_times


def main():
    args = parse_args()

    cfg = PolicyEvalConfig(
        config="cosmos_predict2_2b_480p_libero__inference_only",
        ckpt_path=os.path.join(MODEL_DIR, "Cosmos-Policy-LIBERO-Predict2-2B.pt"),
        config_file="cosmos_policy/config/config.py",
        dataset_stats_path=os.path.join(MODEL_DIR, "libero_dataset_statistics.json"),
        t5_text_embeddings_path=os.path.join(MODEL_DIR, "libero_t5_embeddings.pkl"),
        task_suite_name=args.suite,
        use_wrist_image=True,
        use_proprio=True,
        normalize_proprio=True,
        unnormalize_actions=True,
        chunk_size=16,
        num_open_loop_steps=16,
        trained_with_image_aug=True,
        use_jpeg_compression=True,
        flip_images=True,  # LIBERO raw renders are upside-down
        num_denoising_steps_action=args.num_denoising_steps_action,
        num_denoising_steps_future_state=1,
        num_denoising_steps_value=1,
        seed=args.seed,
    )
    if cfg.deterministic:
        os.environ["DETERMINISTIC"] = "True"

    # Resolve the task first (cheap) so --list-tasks / bad task ids don't wait for model load
    task_suite = benchmark.get_benchmark_dict()[args.suite]()
    task_id, task = select_task(args, task_suite)
    task_description = task.language
    print(f"Suite: {args.suite} | task {task_id}: {task_description}")

    set_seed_everywhere(cfg.seed)
    print(f"Inference device: {get_inference_device()}")
    print("Loading model (this takes a few minutes)...")
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    dataset_stats = load_dataset_stats(cfg.dataset_stats_path)
    model, _ = get_model(cfg)

    env, task_description = get_libero_env(task, cfg.model_family, resolution=256)
    initial_states = task_suite.get_task_init_states(task_id)
    max_steps = args.max_steps if args.max_steps > 0 else TASK_MAX_STEPS[args.suite]

    live = LiveView(enabled=not args.no_render, flip=args.flip_display, hz=args.hz)

    n_episodes = min(args.episodes, len(initial_states))
    successes = 0
    for episode_idx in range(n_episodes):
        print(f"\n=== Episode {episode_idx + 1}/{n_episodes} (init state {episode_idx}) ===")
        success, steps, query_times = run_episode(
            args, cfg, env, task_description, model, dataset_stats, initial_states[episode_idx], live, max_steps
        )
        successes += int(success)
        print(f"Episode result: {'SUCCESS' if success else 'FAIL'} after {steps} steps")
        if query_times:
            print(
                f"  {len(query_times)} chunk queries | mean {np.mean(query_times):.2f}s | "
                f"total {np.sum(query_times):.1f}s of inference"
            )
        if args.save_video and live.frames:
            import imageio

            out_dir = os.path.join("rollouts", "realtime_test")
            os.makedirs(out_dir, exist_ok=True)
            task_slug = task_description.lower().replace(" ", "_")[:40]
            out_path = os.path.join(
                out_dir, f"episode={episode_idx + 1}--success={success}--task={task_slug}.mp4"
            )
            writer = imageio.get_writer(out_path, fps=20)
            for frame in live.frames:
                writer.append_data(frame)
            writer.close()
            print(f"  saved replay: {out_path}")
            live.frames = []

    print(f"\nDone: {successes}/{n_episodes} episodes succeeded")
    env.close()
    if not args.no_render:
        live.plt.ioff()
        live.plt.show()


if __name__ == "__main__":
    main()
