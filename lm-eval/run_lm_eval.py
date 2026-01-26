import yaml
import sys
import os
import logging
import json
import traceback

from lm_eval import simple_evaluate
from lm_eval.utils import make_table
from lm_eval.api.registry import get_model

eval_logger = logging.getLogger("lm-eval")


def load_config(config_path):
    """Load the YAML configuration file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def run_evaluation(config_path="eval_config.yaml"):
    print(f"Loading configuration from {config_path}...")
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        print(f"Error: Configuration file '{config_path}' not found.")
        return

    # Extract configuration blocks
    eval_cfg = config.get("evaluation", {})
    vllm_args = config.get("vllm_args", {})

    output_path = eval_cfg.get("output_path")
    # skip if output_path already exists
    if output_path and os.path.exists(output_path):
        print(f"[skip] output already exists: {output_path}")
        return

    # Build model_args dictionary for vLLM
    model_args_dict = vllm_args.copy()

    # Resolve batch size (default: "auto" for maximum vLLM throughput)
    batch_size = eval_cfg.get("batch_size", "auto")

    # Resolve task list
    tasks = eval_cfg.get("tasks", [])
    if isinstance(tasks, str):
        tasks = tasks.split(",")

    # Default system prompt (used when a task does not define its own)
    default_system_prompt = eval_cfg.get("system_prompt", "")

    # Per-task system prompts (optional)
    task_system_prompts = eval_cfg.get("task_system_prompts", {})

    # Store results for all tasks
    all_results = {}

    print("Starting per-task evaluation via Python API...")
    print(f"Model Args: {model_args_dict}")

    print("Initializing vLLM model globally...")
    try:
        model_name = eval_cfg.get("model", "vllm")
        ModelClass = get_model(model_name)
        
        lm_instance = ModelClass.create_from_arg_obj(vllm_args, {})
        
        print("Model initialized successfully. GPU memory is allocated.")
    except Exception as e:
        print(f"Failed to initialize model: {e}")
        traceback.print_exc()
        return

    # -----------------------------------------------------------
    # Loop over tasks and evaluate one task at a time
    # -----------------------------------------------------------
    for task_name in tasks:
        # Select the system prompt for the current task, falling back to default
        sys_prompt = task_system_prompts.get(task_name, default_system_prompt)

        print(f"\n=== Evaluating task: {task_name} ===")
        print(f"Using system prompt:\n{sys_prompt!r}\n")

        try:
            # Run evaluation for a single task
            results = simple_evaluate(
                model=lm_instance,
                tasks=[task_name],                
                batch_size=batch_size,
                limit=eval_cfg.get("limit"),
                num_fewshot=eval_cfg.get("num_fewshot"),
                apply_chat_template=True,         # Ensure that chat models receive correct formatting
                system_instruction=sys_prompt,    # Inject task-specific system prompt
                log_samples=False,                 # Disable sample logging for cleaner output
                confirm_run_unsafe_code=True      # Confirm running any unsafe code
            )

            if results is None:
                continue

            # Save results into the aggregated dictionary
            all_results[task_name] = results

        except Exception as e:
            print(f"\nEvaluation failed for task '{task_name}': {e}")
            traceback.print_exc()
            continue

    for task_name, results in all_results.items():
        print(f"\n--- Results for task: {task_name} ---")
        table = make_table(results)
        print(table)

    # -----------------------------------------------------------
    # Save all-task results to a JSON file
    # -----------------------------------------------------------
    if output_path:
        os.makedirs(output_path, exist_ok=True)
        out_file = os.path.join(output_path, "results_all_tasks.json")

        def json_default(obj):
            """Fallback serializer for non-JSON-serializable objects."""
            return str(obj)

        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, default=json_default)

        print(f"\nAll task results saved to {out_file}")


if __name__ == "__main__":
    # Usage: python run_eval.py [config.yaml]
    config_files = sys.argv[1:] if len(sys.argv) > 1 else ["eval_config.yaml"]
    config_files = [c for c in config_files if os.path.isfile(c)]
    for cfg_file in config_files:
        run_evaluation(cfg_file)
