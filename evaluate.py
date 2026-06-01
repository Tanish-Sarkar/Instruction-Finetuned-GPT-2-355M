import json
import os
import psutil
import urllib.request
from tqdm import tqdm

# ==========================================
# 1. SETUP CONFIGURATION & INITIALIZATION
# ==========================================
# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
JSON_FILE_PATH = os.path.join(DATA_DIR, "instruction-data-with-response.json")

# Helper function required by the scoring prompt template
def format_input(entry):
    instruction_text = (
        f"Below is an instruction that descrtibe a task. "
        f"Write a response that appropriately completes the request. "
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text

# ==========================================
# 2. OLLAMA ENVIRONMENT VERIFICATION
# ==========================================
def check_if_running(process_name):
    for proc in psutil.process_iter(["name"]):
        try:
            if process_name in proc.info["name"].lower():
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    return False

# ==========================================
# 3. REST API QUERY INTERFACE
# ==========================================
def query_model(prompt, model="llama3", url="http://localhost:11434/api/chat"):
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "options": {     
            "seed": 123,
            "temperature": 0,
            "num_ctx": 2048
        }
    }
    payload = json.dumps(data).encode("utf-8")
    request = urllib.request.Request(url, data=payload, method="POST")
    request.add_header("Content-Type", "application/json")

    response_data = ""
    try:
        with urllib.request.urlopen(request) as response:
            while True:
                line = response.readline().decode("utf-8")
                if not line:
                    break
                response_json = json.loads(line)
                response_data += response_json["message"]["content"]
    except Exception as e:
        print(f"Error querying Ollama: {e}")
        return ""
    return response_data

# ==========================================
# 4. EXECUTE SCORING AUTOMATION
# ==========================================
def generate_model_scores(json_data, json_key, model="llama3"):
    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score_raw = query_model(prompt, model).strip()
        if not score_raw:
            continue
            
        try:
            scores.append(int(score_raw))
        except ValueError:
            # Handle edge cases where Llama 3 includes conversational filler text
            import re
            digits = re.findall(r'\d+', score_raw)
            if digits:
                scores.append(int(digits[0]))
            else:
                print(f"\nCould not parse integer from raw response: {score_raw}")
                continue
    return scores

def main():
    # 1. Load pre-saved test generations
    if os.path.exists(JSON_FILE_PATH):
        with open(JSON_FILE_PATH, "r", encoding="utf-8") as file:
            test_data = json.load(file)
        print(f"Successfully loaded {len(test_data)} pre-generated test entries.")
    else:
        print(f"Could not find '{JSON_FILE_PATH}'. Make sure you have run main.py first.")
        return

    # 2. Verify Ollama
    if not check_if_running("ollama"):
        print("Ollama daemon is not running! Please launch Ollama app/service on your machine before executing.")
        return
    print("Ollama engine detected: Ready for Evaluation.")

    # 3. Run validation scores
    print("\nStarting automated evaluation via Llama 3...")
    calculated_scores = generate_model_scores(test_data, "model_response", model="llama3")

    if calculated_scores:
        average_score = sum(calculated_scores) / len(calculated_scores)
        print(f"\n=========================================")
        print(f"Evaluation Completed.")
        print(f"Total Reviewed Records: {len(calculated_scores)}")
        print(f"Average LLM-as-a-Judge Score: {average_score:.2f} / 100")
        print(f"=========================================")
    else:
        print("No scores were generated.")

if __name__ == "__main__":
    main()
