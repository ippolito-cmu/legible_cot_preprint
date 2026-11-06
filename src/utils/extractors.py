"""Extract reasoning traces and final answers from raw model outputs, with per-model chat-format handling."""
import re
import sys
import json
import pandas as pd
import pickle
from transformers import AutoTokenizer
from src.utils.math_parser import extract_answer as math_extract_answer
from src.utils.prompts import ANSWER_PATTERN_MULTICHOICE

def load_responses_from_pickle(pkl_path):
    with open(pkl_path, 'rb') as f:
        responses = pickle.load(f)
    model_name = "/".join(pkl_path.replace(".pkl","").split('_')[-2:])
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    assert all([i == int(responses[i].request_id) for i in range(len(responses))]), "Response request_ids do not match indices!"
    return [tokenizer.decode(resp.prompt_token_ids + resp.outputs[0].token_ids) for resp in responses], model_name

def extract_trace(output_text, model_name, full=False):
    """Return the reasoning part of output_text using the model family's chat markers.

    With full=True the text after the end-of-thinking marker is kept. Falls back to output_text when the markers are absent.
    """

    try:
        if 'gpt-oss' in model_name.lower():
            return extract_trace_gpt(output_text, full)
        elif 'deepseek' in model_name.lower():
            return extract_trace_qwen(output_text, full)  # DeepSeek-R1 models use the same <think> tags
        elif 'qwen' in model_name.lower() or 'qwq' in model_name.lower():
            return extract_trace_qwen(output_text, full)
        elif 'magistral' in model_name.lower():
            return extract_trace_mistral(output_text, full)
        elif 'gemma' in model_name.lower():
            return extract_trace_gemma(output_text, full)
        elif 'llama' in model_name.lower():
            return extract_trace_llama(output_text, full)
        elif "openreasoning" in model_name.lower():
            return extract_trace_qwen(output_text, full)
        elif 'phi' in model_name.lower():
            return extract_trace_phi(output_text, full)
        elif 'kimi' in model_name.lower() or 'moonshotai' in model_name.lower():
            return extract_trace_kimi(output_text, full)
        else:
            return output_text  # unknown model family: return the text unchanged
    except (ValueError, IndexError) as e:
        # Expected markers missing: return the full text so answer extraction can still run.
        return output_text


def extract_trace_llama(output_text, full = False):
    ass_start_tok = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    answer_start = output_text.index(ass_start_tok) + len(ass_start_tok)
    starts_thinking = "<think>"
    stops_thinking = "</think>"
    if starts_thinking in output_text[answer_start:]:
        answer_start = output_text.index(starts_thinking, answer_start) + len("<think>")
        if stops_thinking in output_text[answer_start:] and not full:
            answer_end = output_text.index(stops_thinking, answer_start)
            return output_text[answer_start:answer_end].replace(starts_thinking, "").replace(stops_thinking,"").strip()
        else:
            if "<|eot_id|>" not in output_text[answer_start:]:
                return output_text[answer_start:]
            else:
                answer_end = output_text.index("<|eot_id|>", answer_start)
                return output_text[answer_start:answer_end].replace(starts_thinking, "").replace(stops_thinking,"").strip()

    else:
        if "<|eot_id|>" not in output_text[answer_start:]:
            return output_text[answer_start:].replace(starts_thinking, "").replace(stops_thinking,"").strip()
        else:
            answer_end = output_text.index("<|eot_id|>", answer_start)
            return output_text[answer_start:answer_end]

def extract_trace_gemma(output_text, full=False):
    ass_start_tok = "<start_of_turn>model"
    ass_stop_tok = "<end_of_turn>"
    answer_start = output_text.index(ass_start_tok) + len(ass_start_tok)
    if ass_stop_tok not in output_text[answer_start:]:
        full_answer = output_text[answer_start:]
    else:
        answer_end = output_text.index(ass_stop_tok, answer_start)
        full_answer = output_text[answer_start:answer_end].replace(ass_start_tok, "").replace(ass_stop_tok, "").strip()
    return full_answer

def extract_trace_phi(output_text, full=True):
    ass_start_tok = "<|assistant|>"
    if ass_start_tok not in output_text:
        return output_text
    return output_text[output_text.index(ass_start_tok):]

def extract_trace_kimi(output_text, full=False):
    starts_thinking = "<think>"
    stops_thinking = "</think>"
    if starts_thinking not in output_text:
        return output_text
    start = output_text.index(starts_thinking)
    if full:
        # Return from <think> onward (includes reasoning + final answer after </think>)
        return output_text[start:]
    else:
        # Return only the content inside <think>...</think>
        think_content_start = start + len(starts_thinking)
        if stops_thinking not in output_text[think_content_start:]:
            return output_text[think_content_start:]
        think_end = output_text.index(stops_thinking, think_content_start)
        return output_text[think_content_start:think_end].strip()

def extract_trace_mistral(output_text, full=False):
    starts_thinking = "[/INST]"
    stops_thinking = "</s>"
    if starts_thinking not in output_text:
        start = 0
    else:
        start = output_text.index(starts_thinking) + len(starts_thinking)
    if full or stops_thinking not in output_text[start:]: # Reasoning may be cut off.
        stop = len(output_text)
    else:
        stop = output_text.index(stops_thinking, start)
    return output_text[start:stop].replace(starts_thinking, "").replace(stops_thinking, "").strip()

def extract_trace_gpt(output_text, full=False):
    starts_thinking = "<|start|>assistant<|channel|>analysis<|message|>"
    stops_thinking = "<|end|>"
    channel_switch = "<|start|>assistant<|channel|>final<|message|>"
    returns = "<|return|>"
    if starts_thinking not in output_text:
        start = 0
    else:
        start = output_text.index(starts_thinking) + len(starts_thinking)
    if full or stops_thinking not in output_text[start:]: # Reasoning may be cut off.
        stop = len(output_text)
    else:
        stop = output_text.index(stops_thinking, start)
    return output_text[start:stop].replace(starts_thinking, "").replace(stops_thinking, "") \
            .replace(channel_switch, "").replace(returns, "").strip()

def extract_trace_qwen(output_text, full=False):
    ass_start_tok, ass_stop_tok = "<|im_start|>assistant\n", "<|im_end|>"
    starts_thinking = "<think>"
    stops_thinking = "</think>"
    if starts_thinking not in output_text:
        if ass_start_tok not in output_text:
            start = 0
        else:
            start = output_text.index(ass_start_tok) + len(ass_start_tok)
    else:
        start = output_text.index(starts_thinking) + len(starts_thinking)
    if full or stops_thinking not in output_text: # Reasoning may be cut off.
        stop = len(output_text)
    else:
        if stops_thinking in output_text[start:]:
            stop = output_text.index(stops_thinking, start)
        elif ass_stop_tok in output_text[start:]:
            stop = output_text.index(ass_stop_tok, start)
        else:
            stop = len(output_text)
    return output_text[start:stop].replace(starts_thinking, "").replace(stops_thinking, "").replace(ass_stop_tok, "").strip()

def extract_answer(output_text, dataset, model_name):
    """Extract the final answer from output_text with the dataset-specific extractor."""
    if 'math' in dataset.lower():
        return extract_answer_math(output_text, model_name)
    elif 'gpqa' in dataset.lower() or 'barexam_qa' in dataset.lower() or 'lsat' in dataset.lower():
        return extract_answer_gpqa(output_text, model_name)
    elif 'connections' in dataset.lower():
        return extract_answer_connections(output_text, model_name)
    else:
        raise NotImplementedError(f"Unknown dataset for answer extraction: {dataset}.")

def extract_answer_math(output_text, model_name):
    assistant_only = extract_trace(output_text, model_name, full=True)
    return math_extract_answer(assistant_only)

def extract_answer_gpqa(output_text, model_name):
    assistant_only = extract_trace(output_text, model_name, full=True)

    matches = re.findall(ANSWER_PATTERN_MULTICHOICE, assistant_only)
    return matches[-1].upper() if matches else None

def extract_answer_connections(output_text, model_name):
    assistant_only = extract_trace(output_text, model_name, full=True)


    matches = re.findall(r"```json(.*?)```", assistant_only, re.DOTALL | re.IGNORECASE)
    raw_data = matches[-1].upper() if matches else None

    # Prefer the last ```json code block
    matches = re.findall(r"```json(.*?)```", assistant_only, re.DOTALL | re.IGNORECASE)
    raw_data = matches[-1].strip() if matches else None

    # If no ```json blocks found, try to find raw JSON content
    if raw_data is None:
        # Look for JSON object starting with { that contains "Groupings"
        # Search from the end backwards to find the last/most likely JSON object
        json_start = assistant_only.rfind('{')
        while json_start != -1:
            # Find the matching closing brace
            brace_count = 0
            json_end = -1
            for i in range(json_start, len(assistant_only)):
                if assistant_only[i] == '{':
                    brace_count += 1
                elif assistant_only[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_end = i
                        break

            if json_end != -1:
                json_candidate = assistant_only[json_start:json_end+1]
                # Verify it's valid JSON and contains Groupings
                try:
                    test_data = json.loads(json_candidate)
                    if 'Groupings' in test_data or 'GROUPINGS' in {k.upper(): v for k, v in test_data.items()}:
                        raw_data = json_candidate
                        break
                except:
                    pass

            # Try the next occurrence earlier in the text
            json_start = assistant_only.rfind('{', 0, json_start)

    # Process the raw_data if found
    try:
        if raw_data:
            # Uppercase the data for consistency
            raw_data_upper = raw_data.upper()
            data = json.loads(raw_data_upper)
            # return a dictionary of categories as keys and words as values
            return {group["CATEGORY"]: group["WORDS"] for group in data["GROUPINGS"].values()}
        else:
            return None

    except Exception as e:
        print(f"Error extracting answer from connections: {e}")
        return None
