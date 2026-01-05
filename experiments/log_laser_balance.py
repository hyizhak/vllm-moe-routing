import json
import os
import multiprocessing
import time
from vllm import LLM, SamplingParams
from datasets import load_dataset
from utils.dataset_utils import format_gsm8k_prompt

# ================= Configuration =================
MODEL_PATH = "neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8"
# MODEL_PATH = "deepseek-ai/DeepSeek-V2-Lite-Chat"
# DATASET_PATH = "/home/hyizhan/data/ShareGPT_V3_unfiltered_cleaned_split.json"
DATASET_PATH = "openai/gsm8k"
TENSOR_PARALLEL_SIZE = 1  
MAX_NUM_PROMPTS = 400 

# The list of values to sweep
CANDIDATE_VALUES = [3, 4, 5]
# ===============================================

def load_sharegpt_data(file_path, limit=None):
    print(f"Loading dataset from {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    prompts = []
    for entry in dataset:
        if "conversations" not in entry: continue
        convs = entry["conversations"]
        if not convs: continue
        
        first_prompt = None
        for msg in convs:
            if msg["from"] in ["human", "user"]:
                first_prompt = msg["value"]
                break
        
        if first_prompt:
            prompts.append(first_prompt)
        if limit and len(prompts) >= limit:
            break
    print(f"Loaded {len(prompts)} prompts.")
    return prompts

def load_gsm8k_data(file_path, limit=None):
    """
    Load GSM8K dataset from HuggingFace and format prompts.
    """
    print(f"Loading GSM8K dataset from HuggingFace...")
    
    # Load the "main" config of GSM8K, using the "test" split (standard for eval)
    dataset = load_dataset(file_path, "main", split="test")
    
    prompts = []
    for i, entry in enumerate(dataset):
        if limit and len(prompts) >= limit:
            break
            
        question = entry["question"]
        
        # Construct the standard GSM8K Prompt format
        prompt_text = format_gsm8k_prompt(question)
        
        prompts.append(prompt_text)

    print(f"Loaded {len(prompts)} prompts from GSM8K.")
    return prompts

def run_single_experiment(k):
    """
    Run a single inference session with a specific max_candidates value.
    This function will be run in a separate process.
    """
    print(f"\n{'='*40}")
    print(f"Starting Experiment with max_candidates = {k}")
    print(f"{'='*40}")

    # 1. Prepare Data inside the process
    prompts = load_gsm8k_data(DATASET_PATH, limit=MAX_NUM_PROMPTS)

    # 2. Construct the Config dynamically

    log_dir = "balancing_log"
    os.makedirs(log_dir, exist_ok=True)

    laser_config = {
        "early":  {"epsilon_high": 0.72, "t_fix":0.0},
        "middle": {"epsilon_high": 0.75, "t_fix":0.0},
        "final":  {"epsilon_high": 0.8, "t_fix":0.0},
        "max_candidates": 6,
        "m_choices": k,
        "noise_multiplier": 4.0,
        "chunk_size": 128,
    }
    
    additional_config = {
        "laser_configs": laser_config,
        "enable_laser_logging": True,
        "laser_log_file": f"{log_dir}/mixtral-laser-6-{k}_moe_chunked_log.jsonl"
    }

    if os.path.exists(additional_config["laser_log_file"]):
        os.remove(additional_config["laser_log_file"])

    # 3. Initialize vLLM
    try:
        llm = LLM(
            model=MODEL_PATH,
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            trust_remote_code=True,
            enforce_eager=True,
            additional_config=additional_config,
            # max_num_batched_tokens=32,
            # Optional: adjust memory util if needed
            # gpu_memory_utilization=0.90 
        )

        sampling_params = SamplingParams(
            temperature=0.7,
            top_p=0.95,
            max_tokens=256,
        )

        print(f"Running generation for m={k}...")
        outputs = llm.generate(prompts, sampling_params)
        print(f"Experiment m={k} finished. Processed {len(outputs)} requests.")
        
    except Exception as e:
        print(f"! Error in experiment m={k}: {e}")
        raise e

def main():
    # Loop through your desired candidate values
    for k in CANDIDATE_VALUES:
        # Use multiprocessing to isolate GPU memory contexts
        # This ensures proper cleanup after each run
        p = multiprocessing.Process(target=run_single_experiment, args=(k,))
        p.start()
        p.join()  # Wait for the process to finish before starting the next one
        
        # Check if process exited cleanly
        if p.exitcode != 0:
            print(f"Process for m={k} failed with exit code {p.exitcode}")
        
        # Optional: Cool down GPU
        time.sleep(2)

if __name__ == "__main__":
    # Standard boilerplate for multiprocessing
    multiprocessing.set_start_method('spawn', force=True)
    main()