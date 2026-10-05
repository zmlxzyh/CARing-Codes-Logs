import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Tuple
import json
import random
from tqdm import tqdm
import os
import re
import torch.nn.functional as F

# ASSISTANT_PREFIX = "<|im_start|>assistant"

# ASSISTANT_PREFIX = "</think>"


# class Tokenizer:
#     def __init__(self, tokenizer):
#         self.tokenizer = tokenizer
#         self.bos_id: int = self.tokenizer.bos_token_id
#         self.eos_id: int = self.tokenizer.eos_token_id


#     def encode(self, s: str, bos: bool, eos: bool) -> List[int]:
#         assert type(s) is str
#         t = self.tokenizer.encode(s)
#         while t[0] == self.bos_id:
#             t = t[1:]
#         while t[-1] == self.eos_id:
#             t = t[:-1]

#         if bos and self.bos_id is not None:
#             t = [self.bos_id] + t
#         if eos and self.eos_id is not None:
#             t = t + [self.eos_id]
#         return t

#     def decode(self, t: List[int]) -> str:
#         return self.tokenizer.decode(t)


# def _find_subsequence(sequence, pattern):
#     limit = len(sequence) - len(pattern) + 1
#     for start in range(limit):
#         if sequence[start : start + len(pattern)] == pattern:
#             return start
#     return -1


def mask_assistant_response_only(
    tokenizer,
    messages,
    assistant_response,
    max_len=None,
    mask_eos=True,
):
    """
    Build labels so that only assistant_response tokens contribute to loss.
    Everything before and after is masked.
    """

    # --- 1. raw text ---
    raw_text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=False,
    )

    # --- 2. locate assistant_response start ---
    pos = raw_text.rfind(assistant_response)
    if pos == -1:
        raise ValueError("assistant response not found in raw_text")

    # --- 3. tokenize prefix ---
    prefix_ids = tokenizer.encode(raw_text[:pos], add_special_tokens=False)
    prefix_len = len(prefix_ids)

    # --- 4. tokenize assistant_response itself ---
    response_ids = tokenizer.encode(assistant_response, add_special_tokens=False)
    response_len = len(response_ids)

    # --- 5. full tokenized sequence ---
    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_tensors=None,
    )
    if "input_ids" in full_ids:
        full_ids = full_ids["input_ids"]

    # --- 6. labels = mask prefix + keep response + mask suffix ---
    total_len = len(full_ids)
    labels = [-100] * total_len

    response_start = prefix_len
    if mask_eos:
        response_end = prefix_len + response_len
        if response_end > total_len:
            raise ValueError("response range exceeds total length")
        labels[response_start:response_end] = full_ids[response_start:response_end]

    else:
        labels[response_start:] = full_ids[response_start:]

    # --- 7. attention mask ---
    attention_mask = [1] * total_len

    # --- 8. truncate if needed ---
    if max_len is not None and total_len > max_len:
        full_ids = full_ids[-max_len:]
        attention_mask = attention_mask[-max_len:]
        labels = labels[-max_len:]

    return full_ids, attention_mask, labels


VISIT_START_TOKEN = "<visit_start>"
VISIT_END_TOKEN = "<visit_end>"


def _load_ehr_history(row):
    """Load visit histories without changing their stored order."""
    load = lambda value: json.loads(value) if isinstance(value, str) else value
    return {
        "disease_id_visits": load(row["history_disease_id_visits"]),
        "disease_text_visits": load(row["history_disease_text_visits"]),
        "sid_visits": load(row["history_sid_visits"]),
        "split": str(row.get("split", "train")).strip().lower(),
    }


def serialize_sid_history(history_sid_visits):
    blocks = []
    for visit in history_sid_visits:
        blocks.append(
            f"{VISIT_START_TOKEN}\n{', '.join(visit)}\n{VISIT_END_TOKEN}"
        )
    return "\n".join(blocks)


def build_ehr_sid_prediction_messages(history_sid_visits, assistant_response=None):
    """Build the shared T5/visit-evaluation SID prediction conversation."""
    history_text = serialize_sid_history(history_sid_visits)
    prompt = (
        "The patient's chronological diagnosis history is:\n"
        f"{history_text}\n"
        "Return exactly one disease SID."
    )
    messages = [
        {
            "role": "system",
            "content": "Predict one possible diagnosis SID in the next visit from the chronological SID history.",
        },
        {"role": "user", "content": prompt},
    ]
    if assistant_response is not None:
        messages.append({"role": "assistant", "content": assistant_response})
    return messages


def build_ehr_reasoning_activation_messages(
    history_sid_visits, assistant_response=None
):
    """Build the Stage 2 reasoning-activation conversation from SID visits only."""
    history_text = serialize_sid_history(history_sid_visits)
    prompt = (
        "The patient's chronological diagnosis history is:\n"
        f"{history_text}\n"
        "Think step by step about the longitudinal clinical patterns, then "
        "return exactly one disease SID."
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Predict one possible diagnosis SID in the next visit from the "
                "chronological SID history. Think through the longitudinal "
                "clinical patterns before answering."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    if assistant_response is not None:
        messages.append({"role": "assistant", "content": assistant_response})
    return messages


def build_ehr_history_aware_rl_messages(
    history_sid_visits, assistant_response=None
):
    """Build the history-aware Stage 3 RL conversation from SID visits only."""
    history_text = serialize_sid_history(history_sid_visits)
    prompt = (
        "The patient's chronological diagnosis history is:\n"
        f"{history_text}\n"
        "Think step by step. Historical occurrence is clinical evidence, not a "
        "guaranteed next-visit diagnosis. Return exactly one disease SID."
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Predict one possible diagnosis SID in the next visit from the "
                "chronological SID history. Clinically weigh recent, repeated, "
                "persistent, or plausibly recurrent diagnoses along with disease "
                "progression, complications, and new conditions."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    if assistant_response is not None:
        messages.append({"role": "assistant", "content": assistant_response})
    return messages


def serialize_text_history(history_text_visits):
    return "\n".join(
        f"Visit {visit_index}: {'; '.join(visit)}"
        for visit_index, visit in enumerate(history_text_visits, start=1)
    )


def _fit_ehr_history_to_context(
    history_visits,
    build_messages,
    tokenizer,
    max_len,
    add_generation_prompt,
    task_name,
    sample_index,
    chat_template_kwargs=None,
):
    """Drop complete oldest visits until the rendered chat fits the context."""
    kept_visits = [list(visit) for visit in history_visits]
    while True:
        messages = build_messages(kept_visits)
        tokenized = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_tensors=None,
            **(chat_template_kwargs or {}),
        )
        if isinstance(tokenized, dict):
            tokenized = tokenized["input_ids"]
        if len(tokenized) <= max_len:
            return kept_visits, messages, tokenized
        if not kept_visits:
            raise ValueError(
                f"{task_name} sample {sample_index}: prompt and answer exceed max_len={max_len} "
                "even after all history visits were removed"
            )
        kept_visits = kept_visits[1:]


def _encode_ehr_sample(
    tokenizer,
    messages,
    assistant_response,
    tokenized,
    max_len,
    mask_assistant,
    test,
    task_name,
    sample_index,
):
    if len(tokenized) > max_len:
        raise ValueError(
            f"{task_name} sample {sample_index}: sequence length {len(tokenized)} "
            f"exceeds max_len={max_len}"
        )

    attention_mask = [1] * len(tokenized)
    if test:
        return {"input_ids": tokenized, "attention_mask": attention_mask}

    if mask_assistant:
        input_ids, attention_mask, labels = mask_assistant_response_only(
            tokenizer=tokenizer,
            messages=messages,
            assistant_response=assistant_response,
            max_len=None,
            mask_eos=True,
        )
    else:
        input_ids = list(tokenized)
        labels = list(tokenized)

    if not (len(input_ids) == len(attention_mask) == len(labels)):
        raise ValueError(f"{task_name} sample {sample_index}: encoded fields are not aligned")
    if len(input_ids) > max_len:
        raise ValueError(
            f"{task_name} sample {sample_index}: encoded sequence exceeds max_len={max_len}"
        )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _validate_ehr_dedup(dedup):
    if dedup:
        raise ValueError(
            "EHR datasets do not support dedup=True: recurring diagnoses are valid targets"
        )



class EHRSFTData(Dataset):
    def __init__(
        self,
        train_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        K=4,
        dedup=False,
        mask_assistant: bool = True,
    ):
        _validate_ehr_dedup(dedup)
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.tokenizer = tokenizer
        self.test = test
        self.max_len = max_len
        self.category = category
        self.seed = seed
        self.dedup = False
        self.mask_assistant = mask_assistant
        self.get_inputs()  
    def __len__(self):
        return len(self.data)
    

    def generate_prompt(self, data_point):
        return f"""{data_point["input"]}"""


    def get_history(self, row, idx=0):
        history = _load_ehr_history(row)
        history["output"] = str(row["item_title"]).strip()
        return history
    
    def pre(self, idx):
        history = self.get_history(self.data.iloc[idx], idx)
        target_item = history["output"]
        assistant_response = target_item if not self.test else ""

        def build_messages(text_visits):
            history_text = serialize_text_history(text_visits)
            prompt = (
                "The patient's chronological diagnosis history is:\n"
                f"{history_text}\n"
                "Return one possible disease description for the next visit."
            )
            messages = [
                {
                    "role": "system",
                    "content": "Predict one possible diagnosis in the next visit from the chronological diagnosis history.",
                },
                {"role": "user", "content": prompt},
            ]
            if not self.test:
                messages.append({"role": "assistant", "content": assistant_response})
            return messages

        _, messages, tokenized = _fit_ehr_history_to_context(
            history["disease_text_visits"],
            build_messages,
            self.tokenizer,
            self.max_len,
            self.test,
            "T4/EHRSFTData",
            idx,
        )
        return _encode_ehr_sample(
            self.tokenizer,
            messages,
            assistant_response,
            tokenized,
            self.max_len,
            self.mask_assistant,
            self.test,
            "T4/EHRSFTData",
            idx,
        )
    

    
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            inputs.append(self.pre(i))
            # print(inputs[-1])
            
        self.inputs = inputs
    
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i], i))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]
 

class EHRSidSFTDataset(Dataset):
    def __init__(
        self,
        train_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        K=4,
        dedup=False,
        mask_assistant: bool = True,
    ):
        _validate_ehr_dedup(dedup)
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.tokenizer = tokenizer
        self.test = test
        self.max_len = max_len
        self.category = category
        self.seed = seed
        self.dedup = False
        self.mask_assistant = mask_assistant
        self.get_inputs()  
    
    def __len__(self):
        return len(self.data)

    def generate_prompt(self, data_point):
        return f"""{data_point["input"]}"""

    def get_history(self, row, idx=0):
        history = _load_ehr_history(row)
        history["output"] = str(row["item_sid"]).strip()
        return history
    
    def pre(self, idx):
        history = self.get_history(self.data.iloc[idx], idx)
        target_item = history["output"]
        assistant_response = target_item.strip() if not self.test else ""

        def build_messages(sid_visits):
            response = None if self.test else assistant_response
            return build_ehr_sid_prediction_messages(sid_visits, response)

        _, messages, tokenized = _fit_ehr_history_to_context(
            history["sid_visits"],
            build_messages,
            self.tokenizer,
            self.max_len,
            self.test,
            "T5/EHRSidSFTDataset",
            idx,
        )
        return _encode_ehr_sample(
            self.tokenizer,
            messages,
            assistant_response,
            tokenized,
            self.max_len,
            self.mask_assistant,
            self.test,
            "T5/EHRSidSFTDataset",
            idx,
        )


    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            inputs.append(self.pre(i))
            
        self.inputs = inputs
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i], i))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]


class EHRVisitEvalDataset(Dataset):
    """One no-thinking generation prompt per visit-level JSONL record."""

    def __init__(
        self,
        visit_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        seed=0,
    ):
        self.data = []
        with open(visit_file, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(
                        f"{visit_file}:{line_number}: each JSONL record must be an object"
                    )
                self.data.append(record)

        if sample > 0:
            self.data = self.data[:sample]
        sample_ids = [str(record.get("sample_id", index)) for index, record in enumerate(self.data)]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"{visit_file}: sample_id values must be unique")
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.seed = seed
        self.get_inputs()

    def __len__(self):
        return len(self.data)

    def get_history(self, row, idx=0):
        history = _load_ehr_history(row)
        if history["split"] == "train":
            raise ValueError(
                f"visit sample {idx}: evaluation records must use a valid/test split"
            )
        ground_truth_sids = row.get("ground_truth_sids")
        ground_truth_disease_ids = row.get("ground_truth_disease_ids")
        if not isinstance(ground_truth_sids, list) or not all(
            isinstance(value, str) for value in ground_truth_sids
        ):
            raise ValueError(
                f"visit sample {idx}: ground_truth_sids must be a list of strings"
            )
        if not isinstance(ground_truth_disease_ids, list) or not all(
            isinstance(value, str) for value in ground_truth_disease_ids
        ):
            raise ValueError(
                f"visit sample {idx}: ground_truth_disease_ids must be a list of strings"
            )
        if len(ground_truth_sids) != len(ground_truth_disease_ids):
            raise ValueError(
                f"visit sample {idx}: ground-truth SID/disease counts are not aligned"
            )
        if not ground_truth_sids:
            raise ValueError(f"visit sample {idx}: ground truth cannot be empty")

        order = sorted(
            range(len(ground_truth_disease_ids)),
            key=lambda position: ground_truth_disease_ids[position],
        )
        history["ground_truth_disease_ids"] = [
            ground_truth_disease_ids[position] for position in order
        ]
        history["ground_truth_sids"] = [ground_truth_sids[position] for position in order]
        history["sample_id"] = str(row.get("sample_id", idx))
        return history

    def pre(self, idx):
        history = self.get_history(self.data[idx], idx)

        def build_messages(sid_visits):
            return build_ehr_sid_prediction_messages(sid_visits)

        _, _, input_ids = _fit_ehr_history_to_context(
            history["sid_visits"],
            build_messages,
            self.tokenizer,
            self.max_len,
            True,
            "EHRVisitEvalDataset",
            idx,
            chat_template_kwargs={"enable_thinking": False},
        )
        return {
            "sample_id": history["sample_id"],
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "ground_truth_sids": history["ground_truth_sids"],
            "ground_truth_disease_ids": history["ground_truth_disease_ids"],
        }

    def get_inputs(self):
        self.inputs = [self.pre(index) for index in tqdm(range(len(self.data)))]

    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]


class EvalSidDataset(Dataset):

    def __init__(
        self,
        train_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        K=4,
        dedup=False,
        mask_assistant: bool = True,
    ):
        self.data = pd.read_csv(train_file)
        random.seed(seed)
        
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.tokenizer = tokenizer
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        self.mask_assistant = mask_assistant
        self.get_inputs()  


    def __len__(self):
        return len(self.data)

    
    def generate_prompt(self, data_point):
        return f"""{data_point["input"]}"""

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid']) 
        history = ""
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ", " + row['history_item_sid'][i]      
        target_item = str(row['item_sid'])
        target_item_sid = row["item_sid"]
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {"input": # f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
                f"Can you predict the next possible item the user may expect, given the following chronological interaction history: {history}",
                "output": target_item + '\n',
                "dedup": target_item_sid == last_history_item_sid}
    
    
    def pre(self, idx):
        instruction =  f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 
Can you predict the next possible item that the user may expect?
"""
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history_for_prompt = history.copy()
        history_for_prompt['output'] = ''
        prompt = self.generate_prompt(history_for_prompt)

        assistant_response = target_item if not self.test else ""
        messages = [
            {"role": "system", "content": f"{instruction}"},
            {"role": "user", "content": prompt},
        ]

        tokenized = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True if self.test else False,
            tokenize=True,
            return_tensors=None,
        )
        attention_mask = [1] * len(tokenized)

        if self.test:
            prefix_prompt = "<think>\n</think>\n\n"
            prefix_prompt_ids = self.tokenizer.encode(prefix_prompt)
            tokenized = tokenized + prefix_prompt_ids
            attention_mask = attention_mask + [1] * len(prefix_prompt_ids)

            len_prompt = self.max_len + len(prefix_prompt_ids)

            if len(tokenized) >= len_prompt:
                print(len(tokenized))
                tokenized = tokenized[-len_prompt:]
                attention_mask = attention_mask[-len_prompt:]
            return {
                "input_ids": tokenized,
                "attention_mask": attention_mask,
            }

        messages.append({"role": "assistant", "content": assistant_response})
        input_ids, attention_mask, labels = mask_assistant_response_only(
            tokenizer=self.tokenizer,
            messages=messages,
            assistant_response=assistant_response,
            max_len=self.max_len,
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
    

    
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            inputs.append(self.pre(i))
            
        self.inputs = inputs
    
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]



class EHRSidItemFeatDataset(Dataset):
    def __init__(
        self,
        item_file,
        index_file,
        tokenizer=None,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        task_type=None, # select from ['sid2title', 'title2sid'] to indicate the task type, set to None for both
        mask_assistant: bool = True,
    ):
        """Disease name/SID bidirectional alignment dataset (T1 and T2)."""
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        
        self.tokenizer = tokenizer
        self.test = test
        self.max_len = max_len
        self.category = category
        self.mask_assistant = mask_assistant

        missing_metadata = sorted(set(self.indices) - set(self.item_feat))
        if missing_metadata:
            raise ValueError(
                f"{len(missing_metadata)} diseases in index_file are missing from item_file; "
                f"first={missing_metadata[0]}"
            )

        records = []
        sid_counts = {}
        title_counts = {}
        for disease_id in sorted(self.indices):
            sid_tokens = self.indices[disease_id]
            if not isinstance(sid_tokens, list) or not sid_tokens:
                raise ValueError(f"invalid SID token list for {disease_id}")
            combined_sid = "".join(sid_tokens)
            title = str(self.item_feat[disease_id]["title"]).strip()
            records.append((disease_id, combined_sid, title))
            sid_counts[combined_sid] = sid_counts.get(combined_sid, 0) + 1
            title_counts[title] = title_counts.get(title, 0) + 1

        self.sid_collision_group_count = sum(count > 1 for count in sid_counts.values())
        self.sid_collision_disease_count = sum(
            count for count in sid_counts.values() if count > 1
        )
        self.duplicate_title_group_count = sum(count > 1 for count in title_counts.values())
        self.duplicate_title_disease_count = sum(
            count for count in title_counts.values() if count > 1
        )
        if self.sid_collision_group_count:
            print(
                f"[warn] accepted {self.sid_collision_group_count} full-SID collision groups "
                f"covering {self.sid_collision_disease_count} diseases"
            )
        if self.duplicate_title_group_count:
            print(
                f"[warn] accepted {self.duplicate_title_group_count} duplicate-title groups "
                f"covering {self.duplicate_title_disease_count} diseases"
            )

        # Sorted disease IDs make the accepted overwrite behavior reproducible.
        self.sid2title = {}
        self.title2sid = {}
        for _, combined_sid, title in records:
            self.sid2title[combined_sid] = title
            self.title2sid[title] = combined_sid
        
        # Create data samples
        self.data = []
        
        # Create sid2title samples
        if task_type is None or task_type == 'sid2title':
            for sid in sorted(self.sid2title):
                title = self.sid2title[sid]
                self.data.append({
                    'task': 'sid2title',
                    'input': sid,
                    'output': title
                })
        
        # Create title2sid samples
        if task_type is None or task_type == 'title2sid':
            for title in sorted(self.title2sid):
                sid = self.title2sid[title]
                self.data.append({
                    'task': 'title2sid',
                    'input': title,
                    'output': sid
                })
        
        if sample > 0 and sample < len(self.data):
            self.data = random.Random(seed).sample(self.data, sample)
        
        if self.tokenizer is not None:
            self.get_inputs()
    
    def __len__(self):
        return len(self.data)
    
    def generate_prompt(self, data_point):
        if data_point['task'] == 'title2sid':
            prompt = f'Which disease has the name "{data_point["input"]}"?'
        else:  # sid2title
            prompt = f'What disease does {data_point["input"]} represent?'
        return prompt
    
    def pre(self, idx):
        if self.tokenizer is None:
            return self.data[idx]

        data_point = self.data[idx]
        user_prompt = self.generate_prompt(data_point)
        assistant_response = str(data_point["output"]).strip() if not self.test else ""

        if data_point["task"] == "title2sid":
            system_prompt = "You map ICD disease names to semantic identifiers."
        else:
            system_prompt = "You map semantic identifiers to ICD disease names."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if not self.test:
            messages.append({"role": "assistant", "content": assistant_response})

        tokenized = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True if self.test else False,
            tokenize=True,
            return_tensors=None,
        )
        if isinstance(tokenized, dict):
            tokenized = tokenized["input_ids"]
        return _encode_ehr_sample(
            self.tokenizer,
            messages,
            assistant_response,
            tokenized,
            self.max_len,
            self.mask_assistant,
            self.test,
            f"T1/T2/EHRSidItemFeatDataset/{data_point['task']}",
            idx,
        )
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            inputs.append(self.pre(i))
        self.inputs = inputs
    
    def get_inputs_list(self):
        return self.inputs if hasattr(self, 'inputs') else [self.pre(i) for i in range(len(self))]
    
    def __getitem__(self, idx):
        if hasattr(self, 'inputs'):
            return self.inputs[idx]
        return self.pre(idx)

class EHRFusionSeqRecDataset(Dataset):
    def __init__(
        self,
        train_file,
        item_file,
        index_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        dedup=False,
        mask_assistant: bool = True,
    ):
        """SID visit history to target disease-name dataset (T3)."""
        _validate_ehr_dedup(dedup)
        # Load sequence data
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        
        # Load item features and indices
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        
        self.tokenizer = tokenizer
        self.test = test
        self.max_len = max_len
        self.category = category
        self.seed = seed
        self.dedup = False
        self.mask_assistant = mask_assistant
        # Build a deterministic SID-to-name mapping. Accepted collisions overwrite
        # in sorted disease-ID order, matching the documented first-version policy.
        self.sid2title = {}
        for disease_id in sorted(self.indices):
            if disease_id not in self.item_feat:
                raise ValueError(f"missing disease metadata for {disease_id}")
            combined_sid = "".join(self.indices[disease_id])
            self.sid2title[combined_sid] = str(
                self.item_feat[disease_id]["title"]
            ).strip()
        self.get_inputs()
    
    def __len__(self):
        return len(self.data)
    
    def get_history(self, row, idx=0):
        history = _load_ehr_history(row)
        target_sid = str(row["item_sid"]).strip()
        history["target_sid"] = target_sid
        history["target_title"] = self.sid2title.get(
            target_sid, str(row["item_title"]).strip()
        )
        return history
    
    def pre(self, idx):
        history_data = self.get_history(self.data.iloc[idx], idx)
        target = history_data['target_title']
        assistant_response = target if not self.test else ""

        def build_messages(sid_visits):
            history_text = serialize_sid_history(sid_visits)
            prompt = (
                "The patient's chronological diagnosis history is:\n"
                f"{history_text}\n"
                "Return one possible disease description for the next visit."
            )
            messages = [
                {
                    "role": "system",
                    "content": "Predict one possible diagnosis in the next visit from the chronological SID history.",
                },
                {"role": "user", "content": prompt},
            ]
            if not self.test:
                messages.append({"role": "assistant", "content": assistant_response})
            return messages

        _, messages, tokenized = _fit_ehr_history_to_context(
            history_data["sid_visits"],
            build_messages,
            self.tokenizer,
            self.max_len,
            self.test,
            "T3/EHRFusionSeqRecDataset",
            idx,
        )
        return _encode_ehr_sample(
            self.tokenizer,
            messages,
            assistant_response,
            tokenized,
            self.max_len,
            self.mask_assistant,
            self.test,
            "T3/EHRFusionSeqRecDataset",
            idx,
        )
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            result = self.pre(i)
            if result is not None:  # Skip None results from deduplication
                inputs.append(result)
        self.inputs = inputs
    
    def get_inputs_list(self):
        return self.inputs if hasattr(self, 'inputs') else []
    
    def __getitem__(self, idx):
        if hasattr(self, 'inputs'):
            return self.inputs[idx]
        return self.pre(idx)


class EHRTitleHistory2SidSFTDataset(Dataset):
    def __init__(
        self,
        train_file,
        item_file,
        index_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        dedup=False,
        mask_assistant: bool = True,
    ):
        """Disease-name visit history to target SID dataset (T6)."""
        _validate_ehr_dedup(dedup)
        # Load sequence data
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        
        # Load item features and indices
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        
        self.tokenizer = tokenizer
        self.test = test
        self.max_len = max_len
        self.category = category
        self.seed = seed
        self.dedup = False
        self.mask_assistant = mask_assistant
        
        # Build item_id to semantic ID mapping
        self.id2sid = {}
        for disease_id in sorted(self.indices):
            sid_tokens = self.indices[disease_id]
            if not isinstance(sid_tokens, list) or not sid_tokens:
                raise ValueError(f"invalid SID token list for {disease_id}")
            self.id2sid[disease_id] = "".join(sid_tokens)
        
        self.get_inputs()
    
    def __len__(self):
        return len(self.data)
    
    def generate_prompt(self, data_point):
        return f"""{data_point["input"]}"""
    
    def get_history(self, row, idx=0):
        history = _load_ehr_history(row)
        target_disease_id = str(row["item_id"])
        if target_disease_id not in self.id2sid:
            raise ValueError(f"target disease {target_disease_id} has no SID")
        target_sid = self.id2sid[target_disease_id]
        csv_target_sid = str(row["item_sid"]).strip()
        if target_sid != csv_target_sid:
            raise ValueError(
                f"target SID mismatch for {target_disease_id}: index={target_sid}, "
                f"csv={csv_target_sid}"
            )
        history["output"] = target_sid
        history["target_sid"] = target_sid
        return history
    
    def pre(self, idx):
        history_data = self.get_history(self.data.iloc[idx], idx)
        target_output = history_data['output']
        assistant_response = target_output if not self.test else ""

        def build_messages(text_visits):
            history_text = serialize_text_history(text_visits)
            prompt = (
                "The patient's chronological diagnosis history is:\n"
                f"{history_text}\n"
                "Return exactly one disease SID."
            )
            messages = [
                {
                    "role": "system",
                    "content": "Predict one possible diagnosis SID in the next visit from the chronological diagnosis history.",
                },
                {"role": "user", "content": prompt},
            ]
            if not self.test:
                messages.append({"role": "assistant", "content": assistant_response})
            return messages

        _, messages, tokenized = _fit_ehr_history_to_context(
            history_data["disease_text_visits"],
            build_messages,
            self.tokenizer,
            self.max_len,
            self.test,
            "T6/EHRTitleHistory2SidSFTDataset",
            idx,
        )
        return _encode_ehr_sample(
            self.tokenizer,
            messages,
            assistant_response,
            tokenized,
            self.max_len,
            self.mask_assistant,
            self.test,
            "T6/EHRTitleHistory2SidSFTDataset",
            idx,
        )
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            result = self.pre(i)
            if result is not None:  # Skip None results from deduplication
                inputs.append(result)
        self.inputs = inputs
    
    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i], i))
        return temp
    
    def get_inputs_list(self):
        return self.inputs if hasattr(self, 'inputs') else []

    def __getitem__(self, idx):
        if hasattr(self, 'inputs'):
            return self.inputs[idx]
        result = self.pre(idx)
        return result if result is not None else {"input_ids": [], "attention_mask": [], "labels": []}


class SidTextInterleaveDataset(Dataset):
    def __init__(
        self,
        train_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        seed=0,
        category="",
        dedup=False,
    ):
        self.data = pd.read_csv(train_file)
        random.seed(seed)

        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)

        self.tokenizer = tokenizer
        self.max_len = max_len
        self.category = category
        self.dedup = dedup

        self.get_inputs()

    def __len__(self):
        return len(self.inputs)

    def get_history(self, row):
        history_item_sid = eval(row["history_item_sid"])
        history_item_title = eval(row["history_item_title"])

        history_segments = []
        for sid, title in zip(history_item_sid, history_item_title):
            history_segments.append(f"{sid}, its title is \"{title}\"")

        history_text = "; ".join(history_segments)

        category_label = self.category if self.category else "items"
        input_text = f"The user has interacted with: {history_text}."

        target_sid = str(row.get("item_sid", ""))
        target_title = str(row["item_title"])

        # Next token in LM training is part of same sequence
        if target_sid:
            target_part = f" The user is interested in: {target_sid}"
        else:
            target_part = f' The user is interested in: "{target_title}"'

        return input_text + target_part

    def pre(self, idx):
        row = self.data.iloc[idx]

        full_text = self.get_history(row)

        # Tokenize as plain text
        tokenized = self.tokenizer.encode(
            full_text,
            add_special_tokens=False
        )

        # Truncate
        if len(tokenized) > self.max_len:
            tokenized = tokenized[-self.max_len:]

        # LM target = shift left by 1
        labels = tokenized.copy()

        attention_mask = [1] * len(tokenized)

        return {
            "input_ids": tokenized,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def get_inputs(self):
        self.inputs = []
        for i in tqdm(range(len(self.data))):
            res = self.pre(i)
            if res is not None:
                self.inputs.append(res)

    def __getitem__(self, idx):
        return self.inputs[idx]



# This class reads LLM-generated coherent data mixing sid and natural language.
class SidTextInterleaveDataset_v2(Dataset):
    def __init__(
        self,
        json_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        seed=0,
    ):
        with open(json_file, "r", encoding="utf-8") as f:
            self.json_data = json.load(f)

        if sample > 0:
            sampled_keys = random.Random(seed).sample(
                list(self.json_data), sample
            )
            self.json_data = {
                key: self.json_data[key] for key in sampled_keys
            }

        self.data = {}
        real_id = 0
        for item_idx, item_meta in self.json_data.items():
            if "llm_stage2" in item_meta:
                self.data[real_id] = item_meta['llm_stage2']
                real_id += 1
    
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.get_inputs()


    def __len__(self):
        return len(self.data)

    def pre(self, idx):
        item_desc = self.data[idx]
        # Truncate <think> ... <\think> parts if exists
        if "</think>" in item_desc:
            item_desc = item_desc.split("</think>")[-1].strip()

        # Tokenize as plain text
        tokenized = self.tokenizer.encode(
            item_desc,
            add_special_tokens=False
        )
        # Truncate
        if len(tokenized) > self.max_len:
            original_length = len(tokenized)
            tokenized = tokenized[-self.max_len:]
            print(
                f"Truncated sequence at idx {idx} to max_len "
                f"{self.max_len}. Original length was {original_length}."
            )

        # LM target = shift left by 1
        labels = tokenized.copy()
        attention_mask = [1] * len(tokenized)
        return {
            "input_ids": tokenized,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def get_inputs(self):
        self.inputs = []
        for i in tqdm(range(len(self.data))):
            res = self.pre(i)
            if res is not None:
                self.inputs.append(res)

    def __getitem__(self, idx):
        return self.inputs[idx]





# This class reads LLM-generated coherent data mixing sid and natural language.
class SidTextInterleaveSequenceDataset(Dataset):
    def __init__(
        self,
        csv_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        seed=0,
    ):
        self.csv_data = pd.read_csv(csv_file)

        narrative_column = "integrated_narrative"
        if narrative_column not in self.csv_data.columns:
            raise ValueError(
                f"{csv_file} is missing required column {narrative_column!r}"
            )

        valid_narrative = self.csv_data[narrative_column].apply(
            lambda value: isinstance(value, str) and bool(value.strip())
        )
        dropped_count = int((~valid_narrative).sum())
        if dropped_count:
            print(
                f"[warn] dropped {dropped_count} rows from {csv_file} because "
                f"{narrative_column} is null or empty"
            )
        self.csv_data = self.csv_data.loc[valid_narrative].reset_index(drop=True)
        if self.csv_data.empty:
            raise ValueError(f"{csv_file} has no usable {narrative_column} values")

        if sample > 0:
            if sample > len(self.csv_data):
                raise ValueError(
                    f"sample={sample} exceeds the {len(self.csv_data)} usable "
                    f"{narrative_column} rows in {csv_file}"
                )
            self.csv_data = self.csv_data.sample(
                sample, random_state=seed
            ).reset_index(drop=True)

        self.data = self.csv_data[narrative_column].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.get_inputs()


    def __len__(self):
        return len(self.data)

    def pre(self, idx):
        item_desc = self.data[idx].strip()
        
        if "</think>" in item_desc:
            item_desc = item_desc.split("</think>")[-1].strip()

        # Tokenize as plain text
        tokenized = self.tokenizer.encode(
            item_desc,
            add_special_tokens=False
        )
        # Truncate
        if len(tokenized) > self.max_len:
            original_length = len(tokenized)
            tokenized = tokenized[-self.max_len:]
            print(
                f"Truncated sequence at idx {idx} to max_len "
                f"{self.max_len}. Original length was {original_length}."
            )

        # LM target = shift left by 1
        labels = tokenized.copy()
        attention_mask = [1] * len(tokenized)
        return {
            "input_ids": tokenized,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def get_inputs(self):
        self.inputs = []
        for i in tqdm(range(len(self.data))):
            res = self.pre(i)
            if res is not None:
                self.inputs.append(res)

    def __getitem__(self, idx):
        return self.inputs[idx]




# This dataset is used for reasoning activation task.
# The learning objective is to generate reasoning and answer given user history.
class ReasoningActivationDataset(Dataset):
    """EHR Stage 2 corpus: SID visit history -> reasoning path + target SID."""

    JOIN_KEYS = (
        "history_item_id",
        "item_id",
        "history_item_sid",
        "item_sid",
    )
    VISIT_COLUMN = "history_sid_visits"
    FULL_SID_PATTERN = re.compile(r"<a_\d+><b_\d+><c_\d+>")
    SID_COMPONENT_PATTERN = re.compile(r"<[abc]_\d+>")

    def __init__(
        self,
        reasoning_train_file,
        train_file,
        item_file,
        index_file,
        tokenizer,
        max_len=2048,
        sample=-1,
        test=False,
        seed=0,
        category="",
        dedup=False,
    ):
        _validate_ehr_dedup(dedup)
        if test:
            raise ValueError(
                "ReasoningActivationDataset is training-only; use the held-out "
                "T5 dataset for evaluation"
            )
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")

        self.tokenizer = tokenizer
        self.test = False
        self.max_len = max_len
        self.category = category
        self.dedup = False
        self.seed = seed

        with open(item_file, "r", encoding="utf-8") as handle:
            self.item_feat = json.load(handle)
        with open(index_file, "r", encoding="utf-8") as handle:
            self.indices = json.load(handle)

        reasoning_rows = pd.read_csv(reasoning_train_file)
        train_rows = pd.read_csv(train_file)
        self.data, self.filter_stats = self._join_and_filter(
            reasoning_rows, train_rows
        )
        if sample > 0 and sample < len(self.data):
            self.data = self.data.sample(n=sample, random_state=seed).reset_index(
                drop=True
            )
        else:
            self.data = self.data.reset_index(drop=True)
        self.filter_stats["sampled_rows"] = len(self.data)

        self.context_stats = {
            "candidate_rows": len(self.data),
            "trainable_rows": 0,
            "samples_with_visits_dropped": 0,
            "visits_dropped_total": 0,
            "ungrounded_after_visit_truncation": 0,
            "context_overflow": 0,
        }
        self.get_inputs()

    @staticmethod
    def _load_json_list(value, field_name, row_index):
        parsed = json.loads(value) if isinstance(value, str) else value
        if not isinstance(parsed, list):
            raise ValueError(f"row {row_index}: {field_name} must be a list")
        return parsed

    @classmethod
    def _canonical_visits(cls, value, row_index):
        visits = cls._load_json_list(value, cls.VISIT_COLUMN, row_index)
        if not visits or any(not isinstance(visit, list) for visit in visits):
            raise ValueError(
                f"row {row_index}: {cls.VISIT_COLUMN} must contain at least one visit"
            )
        canonical = []
        for visit in visits:
            if not visit or any(not isinstance(sid, str) or not sid for sid in visit):
                raise ValueError(
                    f"row {row_index}: every restored visit must contain non-empty SIDs"
                )
            canonical.append([sid.strip() for sid in visit])
        return canonical

    def _validate_catalog_record(
        self, row_index, history_item_ids, history_sids, target_item_id, target_sid
    ):
        if len(history_item_ids) != len(history_sids):
            raise ValueError(
                f"row {row_index}: history_item_id/history_item_sid lengths differ"
            )
        for item_id, sid in zip(history_item_ids, history_sids):
            if item_id not in self.indices:
                raise ValueError(f"row {row_index}: history item {item_id!r} missing from index")
            if item_id not in self.item_feat:
                raise ValueError(
                    f"row {row_index}: history item {item_id!r} missing from item metadata"
                )
            expected_sid = "".join(self.indices[item_id])
            if sid != expected_sid:
                raise ValueError(
                    f"row {row_index}: SID mismatch for history item {item_id!r}"
                )
        if target_item_id not in self.indices:
            raise ValueError(
                f"row {row_index}: target item {target_item_id!r} missing from index"
            )
        if target_item_id not in self.item_feat:
            raise ValueError(
                f"row {row_index}: target item {target_item_id!r} missing from item metadata"
            )
        if target_sid != "".join(self.indices[target_item_id]):
            raise ValueError(
                f"row {row_index}: target SID does not match index for {target_item_id!r}"
            )

    def _join_and_filter(self, reasoning_rows, train_rows):
        required_reasoning = set(self.JOIN_KEYS) | {"reasoning_path"}
        required_train = set(self.JOIN_KEYS) | {self.VISIT_COLUMN}
        missing_reasoning = sorted(required_reasoning - set(reasoning_rows.columns))
        missing_train = sorted(required_train - set(train_rows.columns))
        if missing_reasoning:
            raise ValueError(
                f"reasoning_train_file missing columns: {missing_reasoning}"
            )
        if missing_train:
            raise ValueError(f"train_file missing columns: {missing_train}")

        lookup = train_rows[list(self.JOIN_KEYS) + [self.VISIT_COLUMN]].copy()
        lookup["_canonical_visits"] = [
            json.dumps(
                self._canonical_visits(value, row_index),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for row_index, value in enumerate(lookup[self.VISIT_COLUMN])
        ]
        conflict_keys = []
        for key, group in lookup.groupby(list(self.JOIN_KEYS), dropna=False):
            if group["_canonical_visits"].nunique(dropna=False) != 1:
                conflict_keys.append(key)
        if conflict_keys:
            raise ValueError(
                "train_file contains conflicting visit payloads for reasoning join "
                f"keys; first={conflict_keys[0]!r}"
            )
        lookup = lookup.drop_duplicates(
            subset=list(self.JOIN_KEYS) + ["_canonical_visits"]
        )
        lookup = lookup[list(self.JOIN_KEYS) + ["_canonical_visits"]]

        joined = reasoning_rows.copy()
        joined["_reasoning_row_index"] = range(len(joined))
        joined = joined.merge(
            lookup,
            how="left",
            on=list(self.JOIN_KEYS),
            validate="many_to_one",
            sort=False,
        )
        unmatched = joined["_canonical_visits"].isna()
        if unmatched.any():
            first = int(joined.loc[unmatched, "_reasoning_row_index"].iloc[0])
            raise ValueError(
                f"{int(unmatched.sum())} reasoning rows did not match train_file; "
                f"first reasoning row={first}"
            )

        stats = {
            "reasoning_rows": len(reasoning_rows),
            "joined_rows": len(joined),
            "deduplicated_train_lookup_rows": len(lookup),
            "empty_reasoning": 0,
            "invalid_sentence_ending": 0,
            "contains_newline": 0,
            "contains_think_tag": 0,
            "partial_sid_component": 0,
            "non_history_sid": 0,
            "strict_filter_removed": 0,
            "structurally_clean_rows": 0,
        }
        clean_records = []
        for _, row in joined.iterrows():
            row_index = int(row["_reasoning_row_index"])
            reasoning_value = row["reasoning_path"]
            if pd.isna(reasoning_value) or not str(reasoning_value).strip():
                stats["empty_reasoning"] += 1
                stats["strict_filter_removed"] += 1
                continue

            reasoning = str(reasoning_value).strip()
            full_sids = set(self.FULL_SID_PATTERN.findall(reasoning))
            without_full_sids = self.FULL_SID_PATTERN.sub("", reasoning)
            violations = {
                "invalid_sentence_ending": not reasoning.endswith((".", "?", "!")),
                "contains_newline": "\n" in reasoning or "\r" in reasoning,
                "contains_think_tag": bool(
                    re.search(r"</?think\b", reasoning, flags=re.IGNORECASE)
                ),
                "partial_sid_component": bool(
                    self.SID_COMPONENT_PATTERN.search(without_full_sids)
                ),
            }

            visits = json.loads(row["_canonical_visits"])
            flat_visit_sids = [sid for visit in visits for sid in visit]
            history_sids = self._load_json_list(
                row["history_item_sid"], "history_item_sid", row_index
            )
            history_item_ids = self._load_json_list(
                row["history_item_id"], "history_item_id", row_index
            )
            history_sids = [str(sid).strip() for sid in history_sids]
            history_item_ids = [str(item_id).strip() for item_id in history_item_ids]
            if history_sids != flat_visit_sids:
                raise ValueError(
                    f"row {row_index}: restored visit SIDs do not match history_item_sid"
                )

            target_item_id = str(row["item_id"]).strip()
            target_sid = str(row["item_sid"]).strip()
            self._validate_catalog_record(
                row_index,
                history_item_ids,
                history_sids,
                target_item_id,
                target_sid,
            )
            violations["non_history_sid"] = bool(full_sids - set(history_sids))
            for name, violated in violations.items():
                if violated:
                    stats[name] += 1
            if any(violations.values()):
                stats["strict_filter_removed"] += 1
                continue

            clean_records.append(
                {
                    "source_row_index": row_index,
                    "history_sid_visits": visits,
                    "history_item_sid": history_sids,
                    "item_id": target_item_id,
                    "item_sid": target_sid,
                    "reasoning_path": reasoning,
                    "reasoning_sids": sorted(full_sids),
                    "target_is_recurrence": target_sid in set(history_sids),
                }
            )

        stats["structurally_clean_rows"] = len(clean_records)
        if not clean_records:
            raise ValueError("no reasoning rows remain after strict filtering")
        print(
            "Reasoning activation structural preflight: "
            f"joined={stats['joined_rows']}, empty={stats['empty_reasoning']}, "
            f"strict_removed={stats['strict_filter_removed']}, "
            f"clean={stats['structurally_clean_rows']}"
        )
        return pd.DataFrame(clean_records), stats

    def _pre_with_status(self, idx):
        row = self.data.iloc[idx]
        reasoning = str(row["reasoning_path"]).strip()
        target_sid = str(row["item_sid"]).strip()
        reasoning_sids = set(row["reasoning_sids"])
        kept_visits = [list(visit) for visit in row["history_sid_visits"]]
        visits_dropped = 0

        while True:
            retained_sids = {sid for visit in kept_visits for sid in visit}
            if not reasoning_sids.issubset(retained_sids):
                return None, {
                    "skip_reason": "ungrounded_after_visit_truncation",
                    "visits_dropped": visits_dropped,
                }

            assistant_response = f"<think>\n{reasoning}\n</think>\n\n{target_sid}"
            messages = build_ehr_reasoning_activation_messages(
                kept_visits, assistant_response
            )
            tokenized = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=False,
                tokenize=True,
                return_tensors=None,
            )
            if isinstance(tokenized, dict):
                tokenized = tokenized["input_ids"]
            if len(tokenized) <= self.max_len:
                input_ids, attention_mask, labels = mask_assistant_response_only(
                    tokenizer=self.tokenizer,
                    messages=messages,
                    assistant_response=assistant_response,
                    max_len=None,
                    mask_eos=False,
                )
                if not (
                    len(input_ids) == len(attention_mask) == len(labels)
                    and len(input_ids) <= self.max_len
                ):
                    raise ValueError(
                        f"reasoning row {row['source_row_index']}: encoded fields are invalid"
                    )
                return {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }, {
                    "skip_reason": None,
                    "visits_dropped": visits_dropped,
                    "retained_history_sid_visits": kept_visits,
                    "assistant_response": assistant_response,
                    "target_sid": target_sid,
                    "target_is_recurrence": bool(row["target_is_recurrence"]),
                    "source_row_index": int(row["source_row_index"]),
                }

            if len(kept_visits) <= 1:
                return None, {
                    "skip_reason": "context_overflow",
                    "visits_dropped": visits_dropped,
                }
            kept_visits = kept_visits[1:]
            visits_dropped += 1

    def pre(self, idx):
        result, _ = self._pre_with_status(idx)
        return result

    def get_inputs(self):
        self.inputs = []
        self.encoded_metadata = []
        for idx in tqdm(range(len(self.data))):
            result, metadata = self._pre_with_status(idx)
            visits_dropped = metadata["visits_dropped"]
            self.context_stats["visits_dropped_total"] += visits_dropped
            if visits_dropped:
                self.context_stats["samples_with_visits_dropped"] += 1
            if result is None:
                self.context_stats[metadata["skip_reason"]] += 1
                continue
            self.inputs.append(result)
            self.encoded_metadata.append(metadata)
        self.context_stats["trainable_rows"] = len(self.inputs)
        print(
            "Reasoning activation context preflight: "
            f"candidates={self.context_stats['candidate_rows']}, "
            f"trainable={self.context_stats['trainable_rows']}, "
            "ungrounded_after_visit_truncation="
            f"{self.context_stats['ungrounded_after_visit_truncation']}, "
            f"context_overflow={self.context_stats['context_overflow']}"
        )
        if not self.inputs:
            raise ValueError("no trainable reasoning rows remain after context fitting")

    def __len__(self):
        return len(self.inputs)

    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]




# This dataset is used for reasoning recommendation task.
# The learning objective is to generate reasoning then answer given user history.
class Reasoning_Eval_Dataset(Dataset):
    """One Stage 2 thinking prompt per EHR visit-level evaluation record."""

    def __init__(
        self,
        visit_file,
        tokenizer,
        inference_context_len=2048,
        max_reasoning_tokens=1024,
        max_sid_depth=3,
        sample=-1,
        seed=0,
    ):
        inference_context_len = int(inference_context_len)
        max_reasoning_tokens = int(max_reasoning_tokens)
        max_sid_depth = int(max_sid_depth)
        if inference_context_len <= 0 or max_reasoning_tokens <= 0:
            raise ValueError(
                "inference_context_len and max_reasoning_tokens must be positive"
            )
        if max_sid_depth <= 0:
            raise ValueError(f"max_sid_depth must be positive, got {max_sid_depth}")

        self.data = []
        with open(visit_file, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(
                        f"{visit_file}:{line_number}: each JSONL record must be an object"
                    )
                self.data.append(record)
        if sample > 0:
            self.data = self.data[:sample]

        sample_ids = [
            str(record.get("sample_id", index))
            for index, record in enumerate(self.data)
        ]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"{visit_file}: sample_id values must be unique")

        self.tokenizer = tokenizer
        self.inference_context_len = inference_context_len
        self.max_reasoning_tokens = max_reasoning_tokens
        self.max_sid_depth = max_sid_depth
        self.seed = seed
        self.answer_separator = "\n</think>\n\n"
        separator_ids = tokenizer.encode(
            self.answer_separator, add_special_tokens=False
        )
        if not separator_ids:
            raise ValueError("thinking answer separator tokenized to an empty sequence")
        self.answer_separator_token_count = len(separator_ids)
        self.prompt_max_len = (
            inference_context_len
            - max_reasoning_tokens
            - self.answer_separator_token_count
            - max_sid_depth
            - 1  # EOS after the constrained SID path.
        )
        if self.prompt_max_len <= 0:
            raise ValueError(
                "thinking context budget leaves no room for the prompt: "
                f"context={inference_context_len}, reasoning={max_reasoning_tokens}, "
                f"separator={self.answer_separator_token_count}, "
                f"sid_depth={max_sid_depth}, eos=1"
            )
        self.get_inputs()

    def __len__(self):
        return len(self.data)

    def get_history(self, row, idx=0):
        history = _load_ehr_history(row)
        if history["split"] == "train":
            raise ValueError(
                f"visit sample {idx}: thinking evaluation requires valid/test data"
            )
        ground_truth_sids = row.get("ground_truth_sids")
        ground_truth_disease_ids = row.get("ground_truth_disease_ids")
        if not isinstance(ground_truth_sids, list) or not all(
            isinstance(value, str) and value for value in ground_truth_sids
        ):
            raise ValueError(
                f"visit sample {idx}: ground_truth_sids must be non-empty strings"
            )
        if not isinstance(ground_truth_disease_ids, list) or not all(
            isinstance(value, str) and value for value in ground_truth_disease_ids
        ):
            raise ValueError(
                f"visit sample {idx}: ground_truth_disease_ids must be non-empty strings"
            )
        if len(ground_truth_sids) != len(ground_truth_disease_ids):
            raise ValueError(
                f"visit sample {idx}: ground-truth SID/disease counts are not aligned"
            )
        if not ground_truth_sids:
            raise ValueError(f"visit sample {idx}: ground truth cannot be empty")

        order = sorted(
            range(len(ground_truth_disease_ids)),
            key=lambda position: ground_truth_disease_ids[position],
        )
        history["ground_truth_disease_ids"] = [
            ground_truth_disease_ids[position] for position in order
        ]
        history["ground_truth_sids"] = [
            ground_truth_sids[position] for position in order
        ]
        history["sample_id"] = str(row.get("sample_id", idx))
        return history

    def pre(self, idx):
        history = self.get_history(self.data[idx], idx)

        def build_messages(sid_visits):
            return build_ehr_reasoning_activation_messages(sid_visits)

        kept_visits, messages, input_ids = _fit_ehr_history_to_context(
            history["sid_visits"],
            build_messages,
            self.tokenizer,
            self.prompt_max_len,
            True,
            "Reasoning_Eval_Dataset",
            idx,
            chat_template_kwargs={"enable_thinking": True},
        )
        if history["sid_visits"] and not kept_visits:
            raise ValueError(
                f"visit sample {idx}: prompt budget removed all history visits; "
                "increase inference_context_len or reduce max_reasoning_tokens"
            )
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=True,
        )
        if not isinstance(prompt_text, str):
            raise ValueError(
                f"visit sample {idx}: thinking chat template must render text"
            )
        if "<think>" in prompt_text or "</think>" in prompt_text:
            raise ValueError(
                f"visit sample {idx}: thinking prompt must stop at the assistant "
                "generation start and leave <think> generation to the model"
            )
        conversation_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=True,
            return_tensors=None,
            enable_thinking=True,
        )
        if isinstance(conversation_ids, dict):
            conversation_ids = conversation_ids["input_ids"]
        if (
            len(input_ids) <= len(conversation_ids)
            or list(input_ids[: len(conversation_ids)]) != list(conversation_ids)
        ):
            raise ValueError(
                f"visit sample {idx}: add_generation_prompt did not append a "
                "valid assistant generation start"
            )
        rendered_ids = self.tokenizer.encode(
            prompt_text, add_special_tokens=False
        )
        if list(input_ids) != list(rendered_ids):
            raise ValueError(
                f"visit sample {idx}: tokenized and rendered thinking prompts differ"
            )
        return {
            "sample_id": history["sample_id"],
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "prompt_text": prompt_text,
            "history_sid_visits": kept_visits,
            "ground_truth_sids": history["ground_truth_sids"],
            "ground_truth_disease_ids": history["ground_truth_disease_ids"],
        }

    def get_inputs(self):
        self.inputs = [self.pre(index) for index in tqdm(range(len(self.data)))]

    def get_inputs_list(self):
        return self.inputs

    def get_all(self):
        return [self.get_history(row, index) for index, row in enumerate(self.data)]

    def __getitem__(self, idx):
        return self.inputs[idx]



class GeneralSFTReasonDataset(Dataset):
    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category="", dedup=False):
        self.data = []
        with open(train_file, 'r') as f:
            for line in f:
                data_sample = json.loads(line.strip())
                self.data.append(eval(data_sample["messages"]))
        random.seed(seed)
        if sample > 0:
            self.data = random.sample(self.data, sample)
        self.tokenizer = tokenizer
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup
        self.cnt = 0
        self.get_inputs()  
        
    
    def __len__(self):
        return len(self.inputs)

    
    def pre(self, idx):
        prompt_messages = []
        for message in self.data[idx]:
            # print(f"message: {message['content']}")
            # message["content"] = eval(message["content"])
            if message["role"] == "user":
                if type(message["content"]) == list:
                    prompt_messages.append({"role": "user", "content": message["content"][0]["text"]})
                else:
                    prompt_messages.append({"role": "user", "content": message["content"]})
            elif message["role"] == "system":
                if type(message["content"]) == list:
                    prompt_messages.append({"role": "user", "content": message["content"][0]["text"]})
                else:
                    prompt_messages.append({"role": "system", "content": message["content"]})
        processed_template = self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        input_ids = self.tokenizer.encode(processed_template)
        
        if idx == 0:
            print(f"General data example: {[processed_template]}")
        
        attention_mask = [1] * len(input_ids)

        if self.test:
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }

        golden_output = ""
        for elm in self.data[idx]:
            if elm["role"] == "assistant":
                if type(elm["content"]) == list:
                    golden_output = elm["content"][0]["text"]
                else:
                    golden_output = elm["content"]

        if golden_output == "":
            print(f"No assistant response found in idx {idx}")
            return None
        
        if idx == 0:
            print(f"General data golden output example: {[golden_output]}")
        # golden_output = sample["messages"]
        golden_tokens = self.tokenizer.encode(golden_output)
        
        golden_tokens = golden_tokens + [self.tokenizer.eos_token_id]
        
        input_prompt_len = len(input_ids)
        input_ids = input_ids + golden_tokens
        attention_mask = [1] * len(input_ids)
        labels = [-100] * input_prompt_len + input_ids[input_prompt_len:]
        
        # if len(input_ids) >= self.max_len:
        #     print(len(input_ids))

        return {
            "input_ids": input_ids[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }
    
    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            if self.pre(i) is not None:
                inputs.append(self.pre(i))
        self.inputs = inputs
    
    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]
