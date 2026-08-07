# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
import random
import re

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


def _strip_markdown_fences(text):
    """
    Return only the fenced code blocks of an instruct-style answer, or None when the text
    has no fences at all.

    Instruct code corpora (Magicoder, Evol-Instruct-Code) wrap their solutions in
    ```python fences and surround them with prose explanation. HumanEval scores a raw
    source-code completion, so calibrating on the prose teaches the wrong activation
    statistics; keeping only the fenced bodies makes the sample look like a Python file.

    Returning None rather than the original text on a miss is deliberate. The caller drops
    those rows instead of admitting them unfiltered — an unfenced "solution" is prose, and
    letting prose through is the exact failure that produced HumanEval 0.043 (see
    ``_comment_block``). A cleaner that silently passes input through on a miss reads as
    protection while providing none.
    """
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", text, flags=re.DOTALL)
    return "\n\n".join(b.strip() for b in blocks) if blocks else None


def _comment_block(text):
    """
    Comment out every line of a multi-line spec, not just the first.

    Non-obvious and load-bearing: a template like ``"# {q}\\n{a}"`` comments only line one,
    so the rest of a multi-line spec enters the calibration stream as raw text. Magicoder's
    ``problem`` field is instruction prose wrapping a fenced code skeleton with literal
    ``# Your code here`` markers, and leaking that verbatim is what taught the first
    code-calibrated run to restate the function and emit a stub body instead of an
    implementation (164/164 completions, 142 of them stubs, HumanEval pass@1 0.043).
    """
    return "\n".join(f"# {line}" if line.strip() else "#" for line in text.splitlines())


def _generate_concat_samples(row_texts, num_samples_to_generate, tokenizer, seq_len, seed, desc):
    """
    Build calibration windows from an iterable of short documents.

    Tokenizes rows one at a time into a single token stream, stops as soon as the stream
    holds enough tokens for the requested windows, then random-slices ``seq_len`` windows
    out of it (the same concatenate-then-slice shape as the wikitext and QA paths).

    Unlike ``_generate_qa_samples`` this never materialises the corpus as one string:
    code corpora run to tens of millions of tokens, where a single ``tokenizer(all_text)``
    call over the full split dominates the runtime of the whole quantize job.

    Documents are separated by a blank line so a window never fuses one file's tail onto
    the next file's head without a boundary the model saw during pretraining.
    """
    set_seed(seed)

    if num_samples_to_generate == 0:
        return []

    # 1.5x the strict minimum: enough slack that random slices aren't near-duplicates,
    # without tokenizing a corpus far larger than the calibration set needs.
    target_tokens = int(num_samples_to_generate * seq_len * 1.5) + seq_len
    sep_ids = tokenizer("\n\n", add_special_tokens=False)['input_ids']

    stream, n_rows = [], 0
    pbar = trange(target_tokens, desc=f"Tokenizing {desc}", unit="tok")
    for text in row_texts:
        if not text:
            continue
        ids = tokenizer(text, add_special_tokens=False, truncation=False)['input_ids']
        stream.extend(ids)
        stream.extend(sep_ids)
        n_rows += 1
        pbar.update(min(len(ids) + len(sep_ids), max(0, target_tokens - pbar.n)))
        if len(stream) >= target_tokens:
            break
    pbar.close()
    print(f"Collected {len(stream)} tokens from {n_rows} documents of {desc}.")

    if len(stream) <= seq_len:
        raise ValueError(
            f"{desc} yielded only {len(stream)} tokens, not enough for seq_len={seq_len}. "
            f"Either the corpus is smaller than one window or the text/code fields are empty."
        )

    stream = torch.tensor(stream, dtype=torch.long)
    samples = []
    for _ in trange(num_samples_to_generate, desc=f"Slicing {desc}"):
        i = random.randint(0, stream.shape[0] - seq_len - 1)
        inp = stream[i:i + seq_len]
        assert inp.shape[0] == seq_len
        samples.append({'input_ids': inp.tolist(), 'attention_mask': [1] * seq_len})
    return samples


def _generate_code_samples(hf_name, hf_config, split, num_samples_to_generate, tokenizer,
                           seq_len, seed, text_column=None, prompt_field=None, code_field=None,
                           template="{q}\n{a}", code_only=False, comment_prompt=True,
                           drop_prompt=False, streaming=False):
    """
    Generate calibration samples from a code corpus.

    Two row shapes are supported:

    * raw source files — ``text_column`` names the column holding the file contents;
    * prompt/solution pairs — ``prompt_field``/``code_field`` rendered through ``template``.

    ``template`` is per-dataset on purpose. HumanEval hands the model a bare signature plus
    docstring and scores the completion, so calibration text should look like a Python file:
    the prompt goes in as a comment, not as an ``### Instruction:`` header, which would push
    activations toward chat formatting the benchmark never uses. ``code_only`` additionally
    drops the prose around fenced code blocks (see ``_strip_markdown_fences``).
    """
    print(f"\nProcessing code dataset: {hf_name} (config: {hf_config}, split: {split})")
    ds = load_dataset(hf_name, hf_config, split=split, streaming=streaming) if hf_config \
        else load_dataset(hf_name, split=split, streaming=streaming)

    # Shuffle before taking rows: unshuffled, a streamed corpus contributes only its first
    # few files (one repo, one style) and a local one only its lowest task ids.
    ds = ds.shuffle(seed=seed, buffer_size=10000) if streaming else ds.shuffle(seed=seed)

    n_unfenced = 0

    def rows():
        nonlocal n_unfenced
        for row in ds:
            if text_column is not None:
                yield row.get(text_column)
                continue
            prompt, code = row.get(prompt_field), row.get(code_field)
            if prompt is None or code is None:
                continue
            if code_only:
                code = _strip_markdown_fences(code)
                if code is None:
                    # Unfenced answer = prose, not source. Dropping it costs nothing (only
                    # ~900 of 75k rows are needed to fill the stream) and keeps English out
                    # of a corpus whose whole purpose is to look like Python.
                    n_unfenced += 1
                    continue
            if drop_prompt:
                yield code
                continue
            yield template.format(q=_comment_block(prompt) if comment_prompt else prompt, a=code)

    samples = _generate_concat_samples(
        rows(), num_samples_to_generate, tokenizer, seq_len, seed, desc=hf_name,
    )
    if n_unfenced:
        print(f"Dropped {n_unfenced} unfenced (prose-only) rows from {hf_name}.")
    return samples


# (hf_dataset_name, hf_config, text_column) for each long-document calibration source.
# Math corpora expose long, formula-rich documents; they flow through the generic
# streaming path in _generate_samples_from_dataset.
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

# Code calibration corpora, for HumanEval-style code generation. Each entry:
#   name -> dict of _generate_code_samples kwargs.
#
# Templates render each row as something that reads like a Python source file, because
# HumanEval prompts with a bare signature + docstring and scores the raw completion. An
# `### Instruction:` framing would calibrate on chat formatting the benchmark never emits.
#
# WARNING: anything left uncommented in a window is behaviour the model will imitate. The
# first code-calibrated run used `template="# {q}\n{a}"`, which comments only the FIRST line
# of a multi-line spec — the rest of Magicoder's `problem` field (instruction prose plus a
# fenced skeleton carrying literal `# Your code here` markers) entered the stream as raw
# text. Result: HumanEval 0.043, with all 164 completions restating the function signature
# and 142 of them filling it with a stub instead of an implementation. `comment_prompt`
# (default True) now comments every line; `drop_prompt=True` omits the spec entirely.
CALIB_CODE_DATASETS = {
    # Tightest in-domain analog to HumanEval (NL spec -> single function), but only ~470
    # rows across the three non-test splits, so windows overlap heavily at 128 samples.
    # MBPP's own `test` split is held out here to keep the eval task clean. Its `text` is a
    # single plain sentence, so it was never affected by the multi-line comment bug.
    'mbpp': dict(
        hf_name="google-research-datasets/mbpp", hf_config="full",
        split="train+validation+prompt",
        prompt_field="text", code_field="code",
        template="# {q}\n{a}\n",
    ),
    # Workhorse: 75k rows, permissive, prose stripped down to the fenced code bodies.
    'magicoder': dict(
        hf_name="ise-uiuc/Magicoder-OSS-Instruct-75K", hf_config=None, split="train",
        prompt_field="problem", code_field="solution",
        template="# {q}\n{a}\n", code_only=True,
    ),
    # Same corpus, spec dropped: solutions only, so a window is nothing but working Python.
    # This is the variant that matches how HumanEval is scored — the model sees code and
    # must continue code, with no instruction text anywhere to imitate.
    'magicoder_code': dict(
        hf_name="ise-uiuc/Magicoder-OSS-Instruct-75K", hf_config=None, split="train",
        prompt_field="problem", code_field="solution",
        code_only=True, drop_prompt=True,
    ),
    # Second instruct-style code set, useful as a replication of the `magicoder` result
    # rather than a different capability.
    'evol_codealpaca': dict(
        hf_name="nickrosh/Evol-Instruct-Code-80k-v1", hf_config=None, split="train",
        prompt_field="instruction", code_field="output",
        template="# {q}\n{a}\n", code_only=True,
    ),
    # Raw Python source, no instruction text at all: the pure completion-style control.
    # Distinguishes "needs code tokens" from "needs spec -> implementation pairs".
    'python_code': dict(
        hf_name="codeparrot/codeparrot-clean-valid", hf_config=None, split="train",
        text_column="content", streaming=True,
    ),
}


def _samples_for_calib_source(name, n_samples, tokenizer, seq_len, seed):
    """Generate ``n_samples`` calibration windows from one named calibration source."""
    if name in CALIB_CODE_DATASETS:
        return _generate_code_samples(
            num_samples_to_generate=n_samples, tokenizer=tokenizer,
            seq_len=seq_len, seed=seed, **CALIB_CODE_DATASETS[name],
        )

    if name in CALIB_QA_DATASETS:
        hf_name, hf_config, split, q_field, a_field = CALIB_QA_DATASETS[name]
        return _generate_qa_samples(
            hf_name, hf_config, split, q_field, a_field,
            num_samples_to_generate=n_samples, tokenizer=tokenizer,
            seq_len=seq_len, seed=seed,
        )

    assert name in CALIB_DATASETS, (
        f"Unsupported calib_dataset '{name}'. Choose one of "
        f"{list(CALIB_DATASETS) + list(CALIB_QA_DATASETS) + list(CALIB_CODE_DATASETS)}, "
        f"a comma-separated mix of them, or a path to a saved dataset on disk."
    )
    dataset_name, dataset_config, text_column = CALIB_DATASETS[name]
    return _generate_samples_from_dataset(
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        num_samples_to_generate=n_samples,
        tokenizer=tokenizer,
        seq_len=seq_len,
        shuffle_buffer_size=10000,
        seed=seed,
        text_column=text_column,
    )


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

    tokenizer = load_tokenizer(model_id)

    # A comma-separated calib_dataset mixes sources in equal shares:
    #   --calib_dataset magicoder,metamathqa   -> half code windows, half math windows.
    # Needed because a single-domain calibration set buys its own benchmark at the expense
    # of the others (wikitext2 -> metamathqa moved GSM8K 0.272 -> 0.680; the reverse trade
    # is what a pure-code set would do to the banked GSM8K number).
    parts = [p.strip() for p in calib_data_type.split(",") if p.strip()]
    n_total = quant_config['num_calib_samples']
    samples = []
    for idx, part in enumerate(parts):
        # Give the remainder to the last part so the shares sum to num_calib_samples.
        n_part = n_total // len(parts) if idx < len(parts) - 1 else n_total - len(samples)
        if len(parts) > 1:
            print(f"\n=== Calibration mix {idx + 1}/{len(parts)}: {part} ({n_part} samples) ===")
        # Offset the seed per part: a shared seed would make every part slice its stream at
        # the same offsets, correlating the mix instead of diversifying it.
        samples.extend(_samples_for_calib_source(
            part, n_part, tokenizer,
            seq_len=quant_config['seqlen'],
            seed=quant_config['seed'] + idx,
        ))

    if not samples:
        raise ValueError(f"Could not generate any samples with sequence length {quant_config['seqlen']}.")

    # Shuffle the final combined list of samples
    print(f"\nShuffling the final combined dataset ({len(samples)} samples)...")
    random.shuffle(samples)

    # Create and save the final dataset to disk
    print(f"\nCreating Hugging Face Dataset...")
    hg_dataset = Dataset.from_list(samples)

    return hg_dataset
