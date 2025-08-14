import json
import logging
import os
import re
import random
import time

from flask import Flask, Response, jsonify, request

app = Flask(__name__)
logging.basicConfig(level=logging.DEBUG)

model_ndi_output = r"C:\Users\fufang\Downloads\stests_results_for_ndi.jsonl"  # Path to file download from NDI job output
stest_dataset_path = r"C:\Users\fufang\Downloads\stests_prompts_20250609v2_notags.jsonl"  # Path to file download from NDI job input

logging.info(f"Loading dataset from {stest_dataset_path}")
user_prompt_set = set()
prompt2idx_dict = {}

AREA_AROUND_CODE_TO_EDIT_REGEX = r'(<\|area_around_code_to_edit\|>.*?<\|/area_around_code_to_edit\|>)'

with open(stest_dataset_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

SYSTEM_PROMPT = None
for idx, line in enumerate(lines):
    item = json.loads(line)
    if SYSTEM_PROMPT is None:
        SYSTEM_PROMPT = item["messages"][0]["content"]
    user_prompt = item["messages"][1]["content"]
    # user_prompt = user_prompt.replace('\\/', '/')#.replace("<|cursor|>", "").replace("<|area_around_code_to_edit|>", "").replace("<|/area_around_code_to_edit|>", "")
    match = re.search(AREA_AROUND_CODE_TO_EDIT_REGEX, user_prompt, re.DOTALL)
    if match:
        prompt2idx_dict[match.group(1).replace("\t", "").replace(" ", "")] = idx

logging.info(f"Loading model responses from {model_ndi_output}")
with open(model_ndi_output, "r", encoding="utf-8") as f:
    ALL_RESPONSES = [json.loads(line) for line in f.readlines()]

fout = open("test_model_responses.jsonl", "w", encoding="utf-8")
for user_prompt in prompt2idx_dict.keys():
    idx = prompt2idx_dict[user_prompt]
    item = ALL_RESPONSES[idx]
    # Convert newlines and tabs to their escaped representation for single line output
    formatted_prompt = user_prompt.replace('\n', '\\n').replace('\t', '\\t')
    fout.write(f"{formatted_prompt}\t{item['samples']}\n")
fout.close()


def load_response(user_message):
    """
    according to deployment_id, we can find it's response file
    """
    logging.info("here")
    if user_message not in prompt2idx_dict:
        logging.warning("Cannot find the user message in prompt2idx_dict")
        return None
    idx = prompt2idx_dict[user_message]
    item = ALL_RESPONSES[idx]
    return item


@app.route('/openai/deployments/test-model/chat/completions', methods=['POST'])
def chat_completions():
    api_version = request.args.get('api-version')
    data = request.get_json()
    logging.info(f"Received request for deployment: test-model, api-version: {api_version}")
    is_stream = data.get('stream', False)
    n = data.get('n', 1)
    user_message = ""
    if data.get("messages"):
        for m in data["messages"]:
            if m.get("role") == "user":
                user_message = m.get("content", "")
                break
    user_message = user_message#.replace("<|cursor|>", "").replace("<|area_around_code_to_edit|>", "").replace("<|/area_around_code_to_edit|>", "")
    match = re.search(AREA_AROUND_CODE_TO_EDIT_REGEX, user_message, re.DOTALL)
    base_response = None
    if match:
        base_response = load_response(match.group(1).replace("\t", "").replace(" ", ""))
    if not base_response:
        logging.warning(f"No mock response found for deployment test-model and prompt: {user_message}")
        return jsonify({"error": f"No mock response found for deployment test-model and prompt: {user_message}"}), 404
    if is_stream:
        full_content = random.choice(base_response["samples"])
        def generate_stream():
            for i, chunk in enumerate(split_into_chunks(full_content, chunk_size=1)):
                stream_payload = {
                    "id": f"chatcmpl-mock-{i}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "test-model",
                    "choices": [
                        {
                            "delta": {
                                "content": chunk
                            },
                            "index": 0,
                            "finish_reason": "stop"
                        }
                    ]
                }
                yield f"data: {json.dumps(stream_payload)}\n\n"
            yield "data: [DONE]\n\n"
        return Response(generate_stream(), mimetype='text/event-stream')
    else:
        mock_choices = []
        for i in range(n):
            choice = {
                "index": i,
                "message": {"role": "assistant",
                            "content": base_response["samples"][i]},
                "finish_reason": base_response["finish_details"][i]
            }
            mock_choices.append(choice)
        final_response = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "test-model",
            "choices": mock_choices,
            "usage": {
                "prompt_tokens": 10 * n,
                "completion_tokens": 5 * n,
                "total_tokens": 15 * n
            }
        }
        logging.info(f"Final response: {final_response}")
        return jsonify(final_response)


def split_into_chunks(text, chunk_size=10):
    return [text]


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)