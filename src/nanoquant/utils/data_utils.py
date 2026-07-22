# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
import random

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from tqdm import trange
from transformers.tokenization_utils_base import BatchEncoding

from ..utils.load_utils import load_tokenizer
from ..utils.utils import set_seed


def get_calib_loader(dataset_path, tokenizer, n_samples=128, seed=0, seqlen=2048):
    """
    Creates a dataloader for calibration.
    """
    if type(dataset_path) == "str":
        print(f"Loading dataset from disk: {dataset_path}")
        ds = datasets.load_from_disk(dataset_path)
    else:
        ds = dataset_path

    set_seed(seed)
    inds = np.random.randint(0, len(ds), size=(n_samples, ))

    input_ids = [ds[int(i)]["input_ids"] for i in inds]

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        # Fallback if pad_token_id is still not set (though it should be in compress.py)
        pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        print(f"Warning: tokenizer.pad_token_id is None. Using {pad_token_id} for padding.")

    processed_ids = []
    for ids in input_ids:
        tensor_ids = torch.tensor(ids)
        if len(tensor_ids) > seqlen:
            processed_ids.append(tensor_ids[:seqlen])
        else:
            padding_needed = seqlen - len(tensor_ids)
            processed_ids.append(F.pad(tensor_ids, (0, padding_needed), value=pad_token_id))

    dataloader = torch.stack(processed_ids).long()
    print(f"Calibration dataloader created with shape: {dataloader.shape}")
    return dataloader


def get_test_loaders(name, seqlen=2048, model_name=''):
    """
    Loads standard evaluation datasets like Wikitext2 and C4.
    """
    tokenizer = load_tokenizer(model_name)

    if 'wikitext2' in name:
        # Correct dataset name to 'wikitext' and config to 'wikitext-2-raw-v1'
        testdata = datasets.load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
    elif 'c4' in name:
        testdata = datasets.load_dataset('allenai/c4',
                                         data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
                                         split='validation')
        val_texts = [testdata[i]['text'] for i in range(min(1100, len(testdata)))]
        testenc = tokenizer(' '.join(val_texts), return_tensors='pt')
        testenc = testenc.input_ids[:, :(256 * seqlen)]
    else:
        raise ValueError("Unsupported dataset")

    return None, testenc


def get_trainenc(dataset_path, nsamples=128, seed=0):
    """
    Loads the calibration dataset from a given path and prepares it for evaluation
    by concatenating samples. It returns a BatchEncoding object to be compatible
    with the evaluate_ppl function.
    """
    ds = datasets.load_from_disk(dataset_path)

    np.random.seed(seed)
    inds = np.random.choice(len(ds), nsamples, replace=False)

    input_ids_list = [ds[int(i)]["input_ids"] for i in inds]

    # Concatenate all lists of token IDs into one
    concatenated_ids = []
    for ids in input_ids_list:
        concatenated_ids.extend(ids)

    # Convert to a single PyTorch tensor
    input_ids_tensor = torch.tensor(concatenated_ids, dtype=torch.long).unsqueeze(0)

    # FIX: Wrap the tensor in a BatchEncoding object
    # This creates an object with an .input_ids attribute, which evaluate_ppl expects.
    trainenc = BatchEncoding({'input_ids': input_ids_tensor})

    return trainenc


def _generate_samples_from_dataset(dataset_name, dataset_config, num_samples_to_generate, tokenizer, seq_len,
                                   shuffle_buffer_size, seed, text_column="text"):
    """
    Helper function to generate a specific number of samples from a single dataset.
    It includes special handling for 'wikitext' and generic handling for other streaming datasets.

    ``text_column`` selects which field holds the raw document text (default ``"text"``),
    letting datasets that use a different column name (e.g. math corpora) flow through the
    generic streaming path.
    """
    from ..utils.utils import set_seed
    set_seed(seed)

    if num_samples_to_generate == 0:
        return []

    calibration_samples = []
    config_info = f"(config: {dataset_config})" if dataset_config else ""
    print(f"\nProcessing dataset: {dataset_name} {config_info}")
    print(f"Attempting to generate {num_samples_to_generate} samples...")

    # --- Special handling specifically for the 'wikitext' dataset ---
    # This logic is triggered only if the dataset name is an exact match.
    if dataset_name.lower() in ["wikitext", "salesforce/wikitext"]:
        print("Applying special handling for wikitext: concatenating all documents.")
        # Load the full dataset into memory (it's small)
        full_dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        # Concatenate all text entries and tokenize once
        all_text = "\n\n".join(full_dataset["text"])
        trainenc = tokenizer(all_text, return_tensors="pt")

        # Check if the concatenated text is long enough
        if trainenc.input_ids.shape[1] <= seq_len:
            raise ValueError(f"Concatenated wikitext is not long enough for seq_len={seq_len}.")

        # Generate samples by randomly slicing the single large token tensor
        for _ in trange(num_samples_to_generate, desc="Slicing concatenated wikitext"):
            i = random.randint(0, trainenc.input_ids.shape[1] - seq_len - 1)
            j = i + seq_len
            inp = trainenc.input_ids[:, i:j]
            assert inp.shape[1] == seq_len
            sample_dict = {'input_ids': inp.squeeze(0).tolist(), 'attention_mask': [1] * seq_len}
            calibration_samples.append(sample_dict)

        return calibration_samples
    elif "c4" in dataset_name.lower():
        traindata = load_dataset('allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'},
                                 split='train')
        calibration_samples = []
        for _ in trange(num_samples_to_generate, desc="Slicing C4 documents"):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
                if trainenc.input_ids.shape[1] > seq_len:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seq_len - 1)
            j = i + seq_len
            inp = trainenc.input_ids[:, i:j]
            assert inp.shape[1] == seq_len
            sample_dict = {'input_ids': inp.squeeze(0).tolist(), 'attention_mask': [1] * seq_len}
            calibration_samples.append(sample_dict)
        return calibration_samples

    # --- Generic handling for all other streaming datasets ---
    dataset = load_dataset(dataset_name, name=dataset_config, split="train", streaming=True, trust_remote_code=True)

    # Shuffle the dataset using a buffer for improved randomness in document selection
    if shuffle_buffer_size > 0:
        print(f"Shuffling dataset with buffer size {shuffle_buffer_size}...")
        dataset = dataset.shuffle(buffer_size=shuffle_buffer_size, seed=seed)

    # Filter for documents longer than the required sequence length
    def is_long_enough(sample):
        return len(tokenizer(sample[text_column], truncation=False)['input_ids']) > seq_len

    filtered_dataset = dataset.filter(is_long_enough)
    samples_iterator = iter(filtered_dataset.take(num_samples_to_generate * 5))  # Increased buffer

    pbar = trange(num_samples_to_generate, desc=f"Slicing documents from {dataset_name}")
    for _ in pbar:
        try:
            long_document = next(samples_iterator)
        except StopIteration:
            print(f"\nWarning: Could only find {len(calibration_samples)} long enough documents...")
            break

        # Tokenize the document and randomly slice a chunk of seq_len
        trainenc = tokenizer(long_document[text_column], return_tensors="pt")

        if trainenc.input_ids.shape[1] <= seq_len:
            continue  # Skip if this specific document is somehow too short after all

        i = random.randint(0, trainenc.input_ids.shape[1] - seq_len - 1)
        j = i + seq_len

        inp = trainenc.input_ids[:, i:j]
        assert inp.shape[1] == seq_len

        sample_dict = {'input_ids': inp.squeeze(0).tolist(), 'attention_mask': [1] * seq_len}
        calibration_samples.append(sample_dict)

    return calibration_samples


def _generate_qa_samples(hf_name, hf_config, split, q_field, a_field,
                         num_samples_to_generate, tokenizer, seq_len, seed):
    """
    Generate calibration samples from a short-document QA corpus (e.g. GSM8K, MetaMathQA).

    Each row is formatted with the same ``Question: ...\\nAnswer: ...`` template used by GSM8K
    evaluation, all rows are concatenated into a single token stream, and ``seq_len`` windows
    are randomly sliced out (mirrors the wikitext concatenate-then-slice path). QA docs are far
    shorter than ``seq_len``, so the length-filtering streaming path would yield nothing.
    """
    set_seed(seed)

    if num_samples_to_generate == 0:
        return []

    print(f"\nProcessing QA dataset: {hf_name} (concatenating Q/A pairs)")
    ds = load_dataset(hf_name, hf_config, split=split) if hf_config else load_dataset(hf_name, split=split)
    all_text = "\n\n".join(
        f"Question: {q}\nAnswer: {a}"
        for q, a in zip(ds[q_field], ds[a_field])
    )
    trainenc = tokenizer(all_text, return_tensors="pt")
    if trainenc.input_ids.shape[1] <= seq_len:
        raise ValueError(f"Concatenated {hf_name} is not long enough for seq_len={seq_len}.")

    samples = []
    for _ in trange(num_samples_to_generate, desc=f"Slicing concatenated {hf_name}"):
        i = random.randint(0, trainenc.input_ids.shape[1] - seq_len - 1)
        inp = trainenc.input_ids[:, i:i + seq_len]
        assert inp.shape[1] == seq_len
        samples.append({'input_ids': inp.squeeze(0).tolist(), 'attention_mask': [1] * seq_len})
    return samples


def prepare_dataset(model_id, quant_config):
    """
    Creates a calibration dataset from one or more datasets based on the given arguments
    and saves it as a Hugging Face Dataset directory.
    """
    set_seed(quant_config['seed'])

    if os.path.exists(quant_config['calib_dataset']):
        calib_data = datasets.load_from_disk(quant_config['calib_dataset'])
        return calib_data

    calib_data_type = quant_config['calib_dataset']

    # (hf_dataset_name, hf_config, text_column) for each supported calibration source.
    # Math corpora expose long, formula-rich documents suitable for calibration; they
    # flow through the generic streaming path in _generate_samples_from_dataset.
    CALIB_DATASETS = {
        'wikitext2': ("Salesforce/wikitext", "wikitext-2-raw-v1", "text"),
        'c4': ("allenai/c4", "en", "text"),
        # --- Mathematics-focused calibration corpora ---
        'openwebmath': ("open-web-math/open-web-math", None, "text"),
        'proofpile': ("EleutherAI/proof-pile-2", "default", "text"),
    }

    # QA-style math-reasoning calibration corpora. Each entry:
    #   name -> (hf_dataset, hf_config, split, question_field, answer_field)
    # Docs are short (Q+A well under seq_len), so these are concatenated then random-sliced
    # (like wikitext) via _generate_qa_samples, not streamed/filtered by length.
    CALIB_QA_DATASETS = {
        'gsm8k':      ("gsm8k",                                  "main", "train", "question", "answer"),
        'metamathqa': ("meta-math/MetaMathQA",                   None,   "train", "query",    "response"),
        'orca_math':  ("microsoft/orca-math-word-problems-200k", None,   "train", "question", "answer"),
    }

    tokenizer = load_tokenizer(model_id)

    if calib_data_type in CALIB_QA_DATASETS:
        hf_name, hf_config, split, q_field, a_field = CALIB_QA_DATASETS[calib_data_type]
        samples = _generate_qa_samples(
            hf_name, hf_config, split, q_field, a_field,
            num_samples_to_generate=quant_config['num_calib_samples'],
            tokenizer=tokenizer,
            seq_len=quant_config['seqlen'],
            seed=quant_config['seed'],
        )
    else:
        assert calib_data_type in CALIB_DATASETS, (
            f"Unsupported calib_dataset '{calib_data_type}'. Choose one of "
            f"{list(CALIB_DATASETS) + list(CALIB_QA_DATASETS)} or a disk path."
        )
        dataset_name, dataset_config, text_column = CALIB_DATASETS[calib_data_type]

        # Generate samples from each dataset
        samples = _generate_samples_from_dataset(
            dataset_name=dataset_name,
            dataset_config=dataset_config,
            num_samples_to_generate=quant_config['num_calib_samples'],
            tokenizer=tokenizer,
            seq_len=quant_config['seqlen'],
            shuffle_buffer_size=10000,
            seed=quant_config['seed'],
            text_column=text_column,
        )

    if not samples:
        raise ValueError(f"Could not generate any samples with sequence length {quant_config['seqlen']}.")

    # Shuffle the final combined list of samples
    print(f"\nShuffling the final combined dataset ({len(samples)} samples)...")
    random.shuffle(samples)

    # Create and save the final dataset to disk
    print(f"\nCreating Hugging Face Dataset...")
    hg_dataset = Dataset.from_list(samples)

    return hg_dataset
