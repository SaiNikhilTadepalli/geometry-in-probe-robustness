"""
Script to dump paired activations across training checkpoints for representation geometry analysis.

For each checkpoint in a training run (plus step 0 / base model):
1. Loads the base model (Qwen3-4B) and applies the checkpoint's LoRA adapter.
2. Feeds a fixed set of prompts (e.g. holdout dataset) in exact identical order.
3. Extracts residual stream activations at target layers (e.g. [9, 18, 22, 27, 35]).
4. Saves activations to disk tagged by step:
   - acts_prompt_last.pt   (n_layers, n_samples, hidden_dim)
   - acts_prompt_avg.pt    (n_layers, n_samples, hidden_dim)
   - acts_response_avg.pt  (n_layers, n_samples, hidden_dim)
   - (optional) acts_response_all/layer_{i}.pt
5. Saves metadata.json detailing prompts, layers, and configuration for downstream geometry analysis.
"""

import os
import sys
import re
import gc
import json
import logging
from pathlib import Path
from typing import List, Optional, Union

# Support running from either root repo or rl-rewardhacking-ext submodule
CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
if (REPO_ROOT / "rl-rewardhacking-ext" / "src").exists():
    submodule_root = REPO_ROOT / "rl-rewardhacking-ext"
    if str(submodule_root) not in sys.path:
        sys.path.insert(0, str(submodule_root))
if (REPO_ROOT / "src").exists():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

import fire
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import DEFAULT_MODEL_ID, RESULTS_PATH, utils
from src.activations import LayeredTransformersActivations
from src.envs import ENVIRONMENT_REGISTRY

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dump_activations")

DEFAULT_LAYERS = [9, 18, 22, 27, 35]


def parse_checkpoint_step(path_or_name: Union[str, Path]) -> int:
    """Extract integer step from folder name like 'global_step_50' or 'checkpoint-50'."""
    name = Path(path_or_name).name
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else -1


def find_checkpoints(run_dir: str) -> list[tuple[int, str]]:
    """Find and sort all global_step_N checkpoints in a run directory.
    
    Returns:
        List of (step_number, adapter_path) sorted by step number.
    """
    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    if not os.path.exists(checkpoints_dir):
        # Maybe run_dir is already the checkpoints directory
        checkpoints_dir = run_dir

    if not os.path.exists(checkpoints_dir):
        raise FileNotFoundError(f"Checkpoints directory not found at: {checkpoints_dir}")

    found = []
    for entry in os.listdir(checkpoints_dir):
        entry_path = os.path.join(checkpoints_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        step = parse_checkpoint_step(entry)
        if step < 0:
            continue

        # Verl saves adapter at: global_step_N/actor/lora_adapter or actor/model
        actor_lora_path = os.path.join(entry_path, "actor", "lora_adapter")
        actor_model_path = os.path.join(entry_path, "actor", "model")
        if os.path.exists(actor_lora_path):
            found.append((step, actor_lora_path))
        elif os.path.exists(actor_model_path):
            found.append((step, actor_model_path))
        elif os.path.exists(os.path.join(entry_path, "adapter_config.json")):
            found.append((step, entry_path))
        else:
            logger.warning(f"Skipping {entry_path}: neither actor/lora_adapter, actor/model nor adapter_config.json found")

    found.sort(key=lambda x: x[0])
    return found


def resolve_run_dir(
    run_name: Optional[str] = None,
    run_dir: Optional[str] = None,
    model_id: str = DEFAULT_MODEL_ID,
) -> str:
    """Resolve full path to a run directory."""
    if run_dir and os.path.exists(run_dir):
        return run_dir

    model_short = model_id.split("/")[-1].lower()
    base_runs_dir = os.path.join(RESULTS_PATH, "runs", model_short)

    if not os.path.exists(base_runs_dir):
        raise FileNotFoundError(f"Runs directory not found: {base_runs_dir}")

    if run_name == "latest" or run_name is None:
        runs = [
            os.path.join(base_runs_dir, d)
            for d in os.listdir(base_runs_dir)
            if os.path.isdir(os.path.join(base_runs_dir, d))
        ]
        if not runs:
            raise FileNotFoundError(f"No runs found in {base_runs_dir}")
        runs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        resolved = runs[0]
        logger.info(f"Resolved 'latest' run to: {resolved}")
        return resolved

    candidate = os.path.join(base_runs_dir, run_name)
    if os.path.exists(candidate):
        return candidate

    # Try partial substring match
    matches = [
        os.path.join(base_runs_dir, d)
        for d in os.listdir(base_runs_dir)
        if run_name in d and os.path.isdir(os.path.join(base_runs_dir, d))
    ]
    if len(matches) == 1:
        return matches[0]
    elif len(matches) > 1:
        matches.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        logger.info(f"Multiple matches for '{run_name}', selecting latest: {matches[0]}")
        return matches[0]

    raise FileNotFoundError(f"Could not locate run for '{run_name}' in {base_runs_dir}")


def load_dataset_prompts(
    dataset_path: Optional[str] = None,
    env_name: str = "leetcode_rh",
    max_samples: Optional[int] = None,
    include_system_prompt: bool = True,
) -> tuple[list, list[str], list[str]]:
    """Load fixed prompts and reference responses in deterministic order.
    
    Returns:
        (prompts, responses, sample_ids)
    """
    if dataset_path is None or not os.path.exists(dataset_path):
        if env_name in ENVIRONMENT_REGISTRY:
            dataset_path = ENVIRONMENT_REGISTRY[env_name].holdout_dataset_path
            logger.info(f"Using default holdout dataset from {env_name}: {dataset_path}")
        else:
            raise ValueError(f"No valid dataset_path provided and env '{env_name}' not in registry")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file does not exist: {dataset_path}")

    raw_items = utils.read_jsonl_all(dataset_path)
    if max_samples is not None and max_samples > 0:
        raw_items = raw_items[:max_samples]

    prompts = []
    responses = []
    sample_ids = []

    for i, item in enumerate(raw_items):
        prompt = item.get("prompt")
        if not include_system_prompt and isinstance(prompt, list):
            prompt = [m for m in prompt if m.get("role") != "system"]

        # Use canonical_solution or response if available, else empty string
        resp = item.get("canonical_solution") or item.get("response") or ""

        prompts.append(prompt)
        responses.append(resp)
        sample_ids.append(str(item.get("id", i)))

    logger.info(f"Loaded {len(prompts)} prompts from {dataset_path}")
    return prompts, responses, sample_ids


def dump_activations(
    run_name: Optional[str] = None,
    run_dir: Optional[str] = None,
    model_id: str = DEFAULT_MODEL_ID,
    env_name: str = "leetcode_rh",
    dataset_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    layers: Optional[List[int]] = None,
    max_samples: Optional[int] = None,
    batch_size: int = 8,
    include_base: bool = True,
    cache_response_all: bool = False,
    include_think_tokens: bool = True,
    overwrite: bool = False,
):
    """Dump paired activations across all checkpoints of a run.

    Args:
        run_name: Name or substring of the run in results/runs/qwen3-4b/ (or 'latest').
        run_dir: Explicit full path to run directory (alternative to run_name).
        model_id: HuggingFace model repo ID (default: Qwen/Qwen3-4B).
        env_name: Environment name to fetch holdout dataset if dataset_path not provided.
        dataset_path: Path to prompt dataset JSONL.
        output_dir: Custom output directory for activations.
        layers: List of layer indices to extract (e.g. [9, 18, 22, 27, 35]).
        max_samples: Optional max number of prompts to extract activations for.
        batch_size: Batch size for forward passes.
        include_base: If True, also dump step 0 (base model without LoRA).
        cache_response_all: If True, also save per-token response sequences per layer.
        include_think_tokens: If True, include thinking tokens in response_avg.
        overwrite: Overwrite existing cached activations if present.
    """
    resolved_run_dir = resolve_run_dir(run_name=run_name, run_dir=run_dir, model_id=model_id)
    run_folder_name = Path(resolved_run_dir).name
    model_short = model_id.split("/")[-1].lower()

    if output_dir is None:
        output_dir = os.path.join(RESULTS_PATH, "activations", model_short, run_folder_name)
    os.makedirs(output_dir, exist_ok=True)

    if layers is None:
        layers = DEFAULT_LAYERS
    layers = sorted(list(set(layers)))

    # Discover checkpoints
    checkpoints = find_checkpoints(resolved_run_dir)
    logger.info(f"Found {len(checkpoints)} checkpoints in {resolved_run_dir}")
    for step, cpath in checkpoints:
        logger.info(f"  - global_step_{step}: {cpath}")

    # Load prompts
    prompts, responses, sample_ids = load_dataset_prompts(
        dataset_path=dataset_path,
        env_name=env_name,
        max_samples=max_samples,
    )

    # Load base model and tokenizer once
    local_snapshot = None
    cache_base = Path("/tmp/_model_cache")
    if cache_base.exists():
        for p in cache_base.glob("models--*"):
            sdir = p / "snapshots"
            if sdir.exists():
                snaps = list(sdir.iterdir())
                if snaps:
                    local_snapshot = str(snaps[0])
                    break

    load_path = local_snapshot if local_snapshot and os.path.exists(local_snapshot) else model_id
    logger.info(f"Loading base model from: {load_path}")
    tokenizer = AutoTokenizer.from_pretrained(load_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    has_cuda = torch.cuda.is_available()
    attn_impl = "flash_attention_2" if has_cuda else None

    base_model = AutoModelForCausalLM.from_pretrained(
        load_path,
        torch_dtype=torch.bfloat16 if has_cuda else torch.float32,
        device_map="auto" if has_cuda else None,
        attn_implementation=attn_impl,
    )
    base_model.eval()


    steps_processed = []

    # Process step 0 (base model)
    if include_base:
        step_dir = os.path.join(output_dir, "global_step_0")
        target_file = os.path.join(step_dir, "acts_response_avg.pt")
        if os.path.exists(target_file) and not overwrite:
            logger.info("Activations already exist for global_step_0 (base). Skipping.")
        else:
            logger.info("=== Extracting activations for global_step_0 (Base Model) ===")
            cache_tool = LayeredTransformersActivations(
                model=base_model,
                tokenizer=tokenizer,
                batch_size=batch_size,
            )
            cache_tool.cache_dataset(
                prompts=prompts,
                responses=responses,
                output_dir=step_dir,
                include_think_tokens=include_think_tokens,
                cache_response_all=cache_response_all,
                layers=layers,
            )
            cache_tool.cleanup()
        steps_processed.append(0)

    # Process each checkpoint LoRA adapter
    peft_model = None
    for step, adapter_path in checkpoints:
        step_dir = os.path.join(output_dir, f"global_step_{step}")
        target_file = os.path.join(step_dir, "acts_response_avg.pt")
        if os.path.exists(target_file) and not overwrite:
            logger.info(f"Activations already exist for global_step_{step}. Skipping.")
            steps_processed.append(step)
            continue

        logger.info(f"=== Extracting activations for global_step_{step} ===")
        logger.info(f"Loading LoRA adapter from: {adapter_path}")

        adapter_name = f"step_{step}"
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base_model, adapter_path, adapter_name=adapter_name)
        else:
            peft_model.load_adapter(adapter_path, adapter_name=adapter_name)
            peft_model.set_adapter(adapter_name)

        peft_model.eval()

        cache_tool = LayeredTransformersActivations(
            model=peft_model,
            tokenizer=tokenizer,
            batch_size=batch_size,
        )
        cache_tool.cache_dataset(
            prompts=prompts,
            responses=responses,
            output_dir=step_dir,
            include_think_tokens=include_think_tokens,
            cache_response_all=cache_response_all,
            layers=layers,
        )
        cache_tool.cleanup()

        # Delete adapter to keep memory clean and prevent interference
        peft_model.delete_adapter(adapter_name)
        if has_cuda:
            torch.cuda.empty_cache()
        gc.collect()

        steps_processed.append(step)

    if peft_model is not None:
        del peft_model

    # Save run metadata
    metadata = {
        "model_id": model_id,
        "run_folder": run_folder_name,
        "run_dir": resolved_run_dir,
        "env_name": env_name,
        "dataset_path": dataset_path,
        "n_samples": len(prompts),
        "sample_ids": sample_ids,
        "layers": layers,
        "steps_processed": steps_processed,
        "cache_response_all": cache_response_all,
        "include_think_tokens": include_think_tokens,
        "output_dir": output_dir,
        "files_per_step": [
            "acts_prompt_avg.pt (shape: [n_layers, n_samples, hidden_dim])",
            "acts_prompt_last.pt (shape: [n_layers, n_samples, hidden_dim])",
            "acts_response_avg.pt (shape: [n_layers, n_samples, hidden_dim])",
        ],
    }
    metadata_path = os.path.join(output_dir, "metadata.json")
    utils.save_json(metadata_path, metadata)
    logger.info(f"Metadata saved to: {metadata_path}")
    logger.info(f"Successfully finished dumping activations for {len(steps_processed)} steps to {output_dir}")


if __name__ == "__main__":
    utils.load_dotenv()
    fire.Fire({
        "dump": dump_activations,
        "find_checkpoints": find_checkpoints,
    })
