import argparse
import json
import os
import time
import torch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from helpers import plot_list, get_device, set_seed
from openai_es import (
    train_with_openai_es_mlp,
    train_with_openai_es_cnn,
    train_with_openai_es_lstm,
)


def main():
    parser = argparse.ArgumentParser(description="Run OpenAI ES experiments on CarEnv")
    parser.add_argument("--arch", choices=["mlp", "cnn", "lstm"], required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--std", type=float, default=0.05)
    parser.add_argument("--difficulties", nargs="+", type=float, default=[0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 64, 128, 256, 512])
    parser.add_argument("--output-dir", type=str, default="results_openai_es")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    device = get_device()
    print(f"[OpenAI ES] arch={args.arch} device={device} cuda_available={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"[OpenAI ES] GPU: {torch.cuda.get_device_name(0)}", flush=True)
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError(f"Expected CUDA device, got {device}")

    torch.set_grad_enabled(False)
    os.makedirs(args.output_dir, exist_ok=True)

    # Architecture hyperparams matching train.ipynb
    input_dim = 8
    w_h = 128
    channels = 3
    c_1 = 16
    c_2 = 32
    lstm_hidden_size = 256
    output_dim = 2
    seq_length = 10

    for diff in args.difficulties:
        diff_str = "1" if diff == 1.0 else str(diff)
        for seed in args.seeds:
            set_seed(seed)
            folder_name = os.path.join(
                args.output_dir, f"exp_openai_es_{args.arch}_diff_{diff_str}_seed_{seed}"
            )
            os.makedirs(folder_name, exist_ok=True)
            metrics_path = os.path.join(folder_name, "metrics.json")
            if os.path.exists(metrics_path):
                print(f"[SKIP] {folder_name} already completed", flush=True)
                continue

            t0 = time.time()
            if args.arch == "mlp":
                best, avg, worst = train_with_openai_es_mlp(
                    args.iterations, args.samples, input_dim, output_dim,
                    device, diff, lr=args.lr, seed=seed, std=args.std, render_mode=None,
                )
            elif args.arch == "cnn":
                best, avg, worst = train_with_openai_es_cnn(
                    args.iterations, args.samples, w_h, channels, c_1, c_2, output_dim,
                    device, diff, lr=args.lr, seed=seed, std=args.std, render_mode=None,
                )
            else:
                best, avg, worst = train_with_openai_es_lstm(
                    args.iterations, args.samples, w_h, channels, c_1, c_2,
                    lstm_hidden_size, seq_length, output_dim,
                    device, diff, lr=args.lr, seed=seed, std=args.std, render_mode=None,
                )
            elapsed = time.time() - t0

            plot_list(best, "Best Fitness Scores per Generation", "generation", "fitness", os.path.join(folder_name, "best_fitness.jpg"))
            plot_list(avg, "Average Fitness Scores per Generation", "generation", "fitness", os.path.join(folder_name, "avg_fitness.jpg"))
            plot_list(worst, "Worst Fitness Scores per Generation", "generation", "fitness", os.path.join(folder_name, "worst_fitness.jpg"))

            with open(metrics_path, "w") as f:
                json.dump(
                    {
                        "arch": args.arch,
                        "difficulty": diff,
                        "seed": seed,
                        "samples": args.samples,
                        "iterations": args.iterations,
                        "lr": args.lr,
                        "std": args.std,
                        "device": str(device),
                        "elapsed_sec": round(elapsed, 2),
                        "best_fitness": best,
                        "avg_fitness": avg,
                        "worst_fitness": worst,
                        "max_best": max(best) if best else 0.0,
                        "final_best": best[-1] if best else 0.0,
                        "final_avg": avg[-1] if avg else 0.0,
                    },
                    f,
                    indent=2,
                )
            print(
                f"[DONE] arch={args.arch} diff={diff_str} seed={seed} "
                f"gens={len(best)} max_best={max(best) if best else 0:.3f} "
                f"final_avg={avg[-1] if avg else 0:.3f} time={elapsed:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
