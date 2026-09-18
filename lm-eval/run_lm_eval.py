import yaml
import sys
import os
import logging
import json
import traceback
import shlex
import signal
import subprocess
import time
import urllib.error
import urllib.request

from lm_eval import simple_evaluate
from lm_eval.utils import make_table
from lm_eval.api.registry import get_model

eval_logger = logging.getLogger("lm-eval")

DEFAULT_SERVER_HOST = "0.0.0.0"
DEFAULT_CLIENT_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 8000
DEFAULT_NUM_CONCURRENT = 128
DEFAULT_SERVER_WAIT_SECONDS = 1800

VLLM_MODEL_KEYS = {"pretrained", "model"}


def _dash_arg(name):
    return f"--{name.replace('_', '-')}"


def load_config(config_path):
    """Load the YAML configuration file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _served_model_name(model_tag, vllm_args):
    served_model_name = vllm_args.get("served_model_name")
    if isinstance(served_model_name, list):
        return served_model_name[0]
    return served_model_name or model_tag


def _vllm_value_to_cli_args(name, value):
    if value is None:
        return []

    flag = _dash_arg(name)
    if isinstance(value, bool):
        return [flag] if value else [f"--no-{name.replace('_', '-')}"]

    if isinstance(value, dict):
        return [flag, json.dumps(value)]

    if isinstance(value, (list, tuple)):
        return [flag, *[str(v) for v in value]]

    return [flag, str(value)]


def _build_vllm_serve_command(vllm_args, server_cfg):
    model_tag = vllm_args.get("pretrained") or vllm_args.get("model")
    if not model_tag:
        raise ValueError("vllm_args must include `pretrained` or `model`.")

    serve_args = vllm_args.copy()

    # Single-node DP2 + EP2 defaults for the server path. Explicit YAML values win.
    serve_args.setdefault("data_parallel_size", 2)
    serve_args.setdefault("data_parallel_size_local", serve_args["data_parallel_size"])
    serve_args.setdefault("enable_expert_parallel", True)
    serve_args.setdefault("enable_tokenizer_info_endpoint", True)

    vllm_command = server_cfg.get("vllm_command")
    if vllm_command:
        cmd = shlex.split(str(vllm_command))
    else:
        vllm_executable = os.path.join(os.path.dirname(sys.executable), "vllm")
        cmd = [vllm_executable if os.path.exists(vllm_executable) else "vllm"]
    cmd.extend(["serve", str(model_tag)])
    cmd.extend(
        [
            "--host",
            str(server_cfg.get("host", DEFAULT_SERVER_HOST)),
            "--port",
            str(server_cfg.get("port", DEFAULT_SERVER_PORT)),
        ]
    )

    for name, value in serve_args.items():
        if name in VLLM_MODEL_KEYS:
            continue
        cmd.extend(_vllm_value_to_cli_args(name, value))

    extra_args = server_cfg.get("extra_args", [])
    if isinstance(extra_args, str):
        cmd.extend(shlex.split(extra_args))
    else:
        cmd.extend([str(arg) for arg in extra_args])

    return cmd, str(model_tag), serve_args


def _server_base_url(server_cfg):
    host = server_cfg.get("client_host") or server_cfg.get("host", DEFAULT_CLIENT_HOST)
    if host in ("0.0.0.0", "::", None):
        host = DEFAULT_CLIENT_HOST
    return server_cfg.get(
        "base_url",
        f"http://{host}:{server_cfg.get('port', DEFAULT_SERVER_PORT)}",
    ).rstrip("/")


def _join_api_url(base_url, endpoint):
    if endpoint.startswith(("http://", "https://")):
        return endpoint
    if base_url.endswith("/v1") and endpoint.startswith("/v1/"):
        endpoint = endpoint[3:]
    return f"{base_url}{endpoint}"


def _wait_for_server(base_url, proc, timeout_s, poll_interval_s):
    deadline = time.time() + timeout_s
    health_url = f"{base_url}/health"

    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited with status {proc.returncode}.")

        try:
            with urllib.request.urlopen(health_url, timeout=5) as response:
                if 200 <= response.status < 300:
                    return
        except (OSError, urllib.error.URLError, TimeoutError):
            pass

        time.sleep(poll_interval_s)

    raise TimeoutError(f"Timed out waiting for vLLM server at {health_url}.")


def _server_healthy(base_url, proc=None):
    if not base_url:
        return False
    if proc is not None and proc.poll() is not None:
        return False

    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as response:
            return 200 <= response.status < 300
    except (OSError, urllib.error.URLError, TimeoutError):
        return False


def _terminate_process(proc):
    if proc is None or proc.poll() is not None:
        return

    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)


def _start_vllm_server(vllm_args, server_cfg):
    cmd, model_tag, serve_args = _build_vllm_serve_command(vllm_args, server_cfg)
    base_url = _server_base_url(server_cfg)
    log_file = server_cfg.get(
        "log_file", f"/tmp/run_lm_eval_vllm_{server_cfg.get('port', DEFAULT_SERVER_PORT)}.log"
    )
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    env = os.environ.copy()
    for key, value in server_cfg.get("env", {}).items():
        env[str(key)] = str(value)

    log_handle = open(log_file, "a", encoding="utf-8")
    print("Launching vLLM server:")
    print(" ".join(shlex.quote(part) for part in cmd))
    print(f"vLLM server log: {log_file}")

    proc = subprocess.Popen(
        cmd,
        cwd=server_cfg.get("cwd"),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        _wait_for_server(
            base_url,
            proc,
            timeout_s=int(server_cfg.get("wait_timeout", DEFAULT_SERVER_WAIT_SECONDS)),
            poll_interval_s=float(server_cfg.get("poll_interval", 5)),
        )
    except Exception:
        _terminate_process(proc)
        log_handle.close()
        raise

    print(f"vLLM server is ready at {base_url}")
    return proc, log_handle, base_url, model_tag, serve_args


def _create_lm_instance(eval_cfg, vllm_args, server_cfg, base_url, model_tag):
    endpoint = server_cfg.get("endpoint", "/v1/completions")
    api_model = server_cfg.get("lm_eval_model") or eval_cfg.get(
        "server_model", "local-completions"
    )

    model_args = {
        "model": _served_model_name(model_tag, vllm_args),
        "base_url": _join_api_url(base_url, endpoint),
        "num_concurrent": server_cfg.get(
            "num_concurrent", eval_cfg.get("num_concurrent", DEFAULT_NUM_CONCURRENT)
        ),
        "tokenizer_backend": "huggingface",
        "tokenizer": vllm_args.get("tokenizer") or model_tag,
        "tokenized_requests": True,
        "trust_remote_code": bool(vllm_args.get("trust_remote_code", False)),
        "max_length": vllm_args.get("max_model_len", 4096),
        "timeout": server_cfg.get("request_timeout", 300),
    }
    model_args.update(server_cfg.get("model_args", {}))

    print(f"Initializing lm-eval API model `{api_model}`...")
    print(f"Model Args: {model_args}")

    ModelClass = get_model(api_model)
    return ModelClass.create_from_arg_obj(model_args, {})


def _configure_chat_template(lm_instance, eval_cfg):
    apply_chat_template = eval_cfg.get("apply_chat_template", True)
    chat_template = eval_cfg.get("chat_template")

    if isinstance(apply_chat_template, str) and not chat_template:
        chat_template = apply_chat_template
        apply_chat_template = True

    if not chat_template:
        return apply_chat_template

    tokenizer = getattr(lm_instance, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(
            "evaluation.chat_template was set, but the lm-eval model has no tokenizer."
        )

    tokenizer.chat_template = chat_template
    return True


def _configure_code_eval_env(eval_cfg, tasks):
    has_code_eval_task = any(
        isinstance(task, str) and "humaneval" in task.lower() for task in tasks
    )
    if not has_code_eval_task:
        return

    allow_code_eval = eval_cfg.get(
        "allow_code_eval", eval_cfg.get("confirm_run_unsafe_code", True)
    )
    if not allow_code_eval:
        print(
            "HumanEval task detected, but HF_ALLOW_CODE_EVAL was not set because "
            "evaluation.allow_code_eval/confirm_run_unsafe_code is false."
        )
        return

    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    print("Enabled HF_ALLOW_CODE_EVAL=1 for HumanEval/code_eval.")


def _result_key_for_task(task):
    if task == "humaneval":
        return "humaneval_instruct"
    return task


def _missing_result_tasks(output_path, tasks):
    result_file = os.path.join(output_path, "results_all_tasks.json")
    if not os.path.exists(result_file):
        return list(tasks)

    try:
        with open(result_file, "r", encoding="utf-8") as f:
            all_results = json.load(f)
    except (OSError, json.JSONDecodeError):
        return list(tasks)

    if not isinstance(all_results, dict):
        return list(tasks)

    return [
        task for task in tasks
        if _result_key_for_task(task) not in all_results
    ]


def _load_existing_results(output_path):
    result_file = os.path.join(output_path, "results_all_tasks.json")
    if not os.path.exists(result_file):
        return {}

    try:
        with open(result_file, "r", encoding="utf-8") as f:
            all_results = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}

    if not isinstance(all_results, dict):
        return {}

    all_results.pop("_failed_tasks", None)
    return all_results


def _save_all_task_results(output_path, all_results, failed_tasks):
    if not output_path:
        return

    os.makedirs(output_path, exist_ok=True)
    out_file = os.path.join(output_path, "results_all_tasks.json")

    def json_default(obj):
        """Fallback serializer for non-JSON-serializable objects."""
        return str(obj)

    with open(out_file, "w", encoding="utf-8") as f:
        output_results = dict(all_results)
        if failed_tasks:
            output_results["_failed_tasks"] = failed_tasks
        json.dump(output_results, f, indent=2, default=json_default)

    print(f"\nAll task results saved to {out_file}")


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
    server_cfg = config.get("vllm_server", {})

    # Resolve task list
    tasks = eval_cfg.get("tasks", [])
    if isinstance(tasks, str):
        tasks = [task.strip() for task in tasks.split(",") if task.strip()]

    output_path = eval_cfg.get("output_path")
    if output_path and os.path.exists(output_path):
        missing_tasks = _missing_result_tasks(output_path, tasks)
        if not missing_tasks:
            print(f"[skip] complete output already exists: {output_path}")
            return
        print(
            f"[rerun] output exists but is missing tasks {missing_tasks}: "
            f"{output_path}"
        )

    # Resolve batch size (default: "auto" for maximum vLLM throughput)
    batch_size = eval_cfg.get("batch_size", "auto")

    _configure_code_eval_env(eval_cfg, tasks)

    # Default system prompt (used when a task does not define its own)
    default_system_prompt = eval_cfg.get("system_prompt", "")

    # Per-task system prompts (optional)
    task_system_prompts = eval_cfg.get("task_system_prompts", {})

    # Store results for all tasks. Existing partial output is reused so a
    # restart after a long task does not discard already completed tasks.
    all_results = _load_existing_results(output_path) if output_path else {}
    failed_tasks = {}

    print("Starting per-task evaluation...")

    server_proc = None
    server_log_handle = None
    base_url = None

    try:
        if server_cfg.get("enabled", True):
            server_proc, server_log_handle, base_url, model_tag, serve_args = (
                _start_vllm_server(vllm_args, server_cfg)
            )
            lm_instance = _create_lm_instance(
                eval_cfg, serve_args, server_cfg, base_url, model_tag
            )
        else:
            print("Initializing in-process vLLM model globally...")
            print(f"Model Args: {vllm_args}")
            model_name = eval_cfg.get("model", "vllm")
            ModelClass = get_model(model_name)
            lm_instance = ModelClass.create_from_arg_obj(vllm_args, {})

        print("Model initialized successfully.")
    except Exception as e:
        print(f"Failed to initialize model: {e}")
        traceback.print_exc()
        if server_cfg.get("enabled", True):
            _terminate_process(server_proc)
        if server_log_handle is not None:
            server_log_handle.close()
        raise

    try:
        apply_chat_template = _configure_chat_template(lm_instance, eval_cfg)
    except Exception as e:
        print(f"Failed to configure chat template: {e}")
        traceback.print_exc()
        if server_cfg.get("enabled", True):
            _terminate_process(server_proc)
        if server_log_handle is not None:
            server_log_handle.close()
        raise

    try:
        # -----------------------------------------------------------
        # Loop over tasks and evaluate one task at a time
        # -----------------------------------------------------------
        for task_name in tasks:
            result_key = _result_key_for_task(task_name)
            if result_key in all_results:
                print(f"\n[skip] existing task result: {task_name}")
                continue

            # Select the system prompt for the current task, falling back to default
            sys_prompt = task_system_prompts.get(task_name, default_system_prompt)

            print(f"\n=== Evaluating task: {task_name} ===")
            print(f"Using system prompt:\n{sys_prompt!r}\n")

            try:
                # Run evaluation for a single task
                # log_samples may be a bool (all tasks) or a list of task
                # names. Per-task is the useful form: whole-run sample logging
                # writes MMLU's ~14k prompt/response pairs into every result
                # file, which is hundreds of MB we do not need.
                _ls = eval_cfg.get("log_samples", False)
                log_samples = (
                    task_name in _ls if isinstance(_ls, (list, tuple, set))
                    else bool(_ls)
                )
                results = simple_evaluate(
                    model=lm_instance,
                    tasks=[task_name],
                    batch_size=batch_size,
                    limit=eval_cfg.get("limit"),
                    num_fewshot=eval_cfg.get("num_fewshot"),
                    apply_chat_template=apply_chat_template,
                    system_instruction=sys_prompt,
                    log_samples=log_samples,
                    confirm_run_unsafe_code=eval_cfg.get("confirm_run_unsafe_code", True),
                )

                if results is None:
                    continue

                # Save results into the aggregated dictionary
                all_results[result_key] = results
                _save_all_task_results(output_path, all_results, failed_tasks)

            except Exception as e:
                print(f"\nEvaluation failed for task '{task_name}': {e}")
                task_traceback = traceback.format_exc()
                print(task_traceback)
                failed_tasks[task_name] = {
                    "error": str(e),
                    "traceback": task_traceback,
                }
                if server_cfg.get("enabled", True) and not _server_healthy(
                    base_url, server_proc
                ):
                    print("vLLM server is unhealthy; stopping remaining tasks.")
                    break
                continue

        for task_name, results in all_results.items():
            print(f"\n--- Results for task: {task_name} ---")
            table = make_table(results)
            print(table)

        _save_all_task_results(output_path, all_results, failed_tasks)
    finally:
        if server_cfg.get("enabled", True):
            print("Stopping vLLM server...")
            _terminate_process(server_proc)
        if server_log_handle is not None:
            server_log_handle.close()


if __name__ == "__main__":
    # Usage: python run_eval.py [config.yaml]
    config_files = sys.argv[1:] if len(sys.argv) > 1 else ["eval_config.yaml"]
    config_files = [c for c in config_files if os.path.isfile(c)]
    for cfg_file in config_files:
        run_evaluation(cfg_file)
