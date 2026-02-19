# coding=utf-8
# Copyright 2020 The TensorFlow Datasets Authors and the HuggingFace Datasets Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Lint as: python3
"""CL_Benchmark Dataset."""

import json
import os
import random
import datasets
from hashlib import md5
from datasets import load_from_disk
import re
logger = datasets.logging.get_logger(__name__)
TASK_CONFIG_FILES = {"train": "train_tasks.json", "dev": "dev_tasks.json", "test": "test_tasks.json"}
INSTRUCTION_STRATEGIES = ['single', 'multiple']
ANSWER_PREFIX = "Answer:"
SINGLE_QUOTES_SUBSTITUTE = "#$%#"
AUX_PROB = 0.3


def gen_cache_path(cache_dir, data_args):
    print(f"===== Generating cache path for data_args: {data_args}")
    print("data_args.data_dir: ", data_args.data_dir)
    print("data_args.task_config_dir: ", data_args.task_config_dir)
    hash_str = data_args.data_dir + data_args.task_config_dir + \
               data_args.instruction_file + data_args.instruction_strategy + \
               str(data_args.max_num_instances_per_task) + str(data_args.max_num_instances_per_eval_task)
    hash_obj = md5(hash_str.encode("utf-8"))
    hash_id = hash_obj.hexdigest()
    cache_path = os.path.join(cache_dir, str(hash_id))

    return cache_path


def check_path(path):
    if not path or not os.path.exists(path):
        raise ValueError('{} is not valid, please check the input path!'.format(path))


def save_ds(instances, file_name):
    with open(file_name, "w+", encoding='utf-8') as fi:
        json.dump(instances, fi, ensure_ascii=False, indent=2)


class UIEConfig(datasets.BuilderConfig):
    """
    Config dataset load procedure.

    Args:
        data_dir: task data dir, which contains the corresponding dataset dirs
        prompt_path: prompt json file, which saves task and its prompts map
        task_file: task config file, save training and testing split config, and sampling strategies.
         Support two sampling strategies: 'random' indicates random sampling, while 'full' means to return all samples.
        max_num_instances_per_task: max training sample size of each task
        max_num_instances_per_eval_task: max eval sample size of each task
    """

    def __init__(
            self,
            *args,
            data_dir=None,
            instruction_file=None,
            instruction_strategy=None,
            task_config_dir=None,
            num_examples=None,
            max_num_instances_per_task=None,
            max_num_instances_per_eval_task=None,
            over_sampling=None,
            **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.data_dir = data_dir
        self.num_examples = num_examples
        self.over_sampling = over_sampling
        self.instructions = self._parse_instruction(instruction_file)
        self.task_configs = self._parse_task_config(task_config_dir)
        self.instruction_strategy = instruction_strategy
        self.max_num_instances_per_task = max_num_instances_per_task
        self.max_num_instances_per_eval_task = max_num_instances_per_eval_task


    def _parse_instruction(self, instruction_file):
        """
        Instruction example:
        {
          "RE": [
            {"instruction_type": "zero-shot", "instruction": "Given a phrase that describes the relationship between
            two words, extract the words and the lexical relationship between them.
            The output format should be :[(word1, relation, word2)]. \n"},
          ],
          "NER": [
            {"instruction_type": "zero-shot", "instruction": "Please list all entity words in the text that
            fit the category.Output format is [(word1, type1), (word2, type2))]. \n"},
          ],
          "EE": [
            {"instruction_type": "zero-shot", "instruction": "Extract the event information in the text
            and return them in the event list. \n"}
          ]
        }
        """
        if not instruction_file:
            return None
        instructions = {"zero-shot": {}, "few-shot": {}}

        with open(instruction_file, 'r+') as f:
            origin_instructions = json.load(f)

        for task in origin_instructions:
            for task_instruction in origin_instructions[task]:
                instruct_type = task_instruction["instruction_type"]
                if instruct_type == "zero-shot":
                    instructions['zero-shot'][task] = instructions['zero-shot'].get(task, [])
                    instructions['zero-shot'][task].append(task_instruction["instruction"])
                elif instruct_type == "few-shot":
                    instructions['few-shot'][task] = instructions['few-shot'].get(task, [])
                    instructions['few-shot'][task].append(task_instruction["instruction"])
                else:
                    raise ValueError("Invalid instruction type {}, please check your instruction file {}"
                                     .format(instruct_type, instruction_file))
        return instructions


    def _parse_task_config(self, task_config_dir):
        """
        Task config file example:
            {
              "SC": [
                {"sampling strategy": "random", "dataset name": "amazon_review_full"}
              ],
              "TC": [
                {"sampling strategy": "full", "dataset name": "ag_news"}
              ]
            }
        """
        if not task_config_dir:
            return None

        task_configs = {}
        for task, file_name in TASK_CONFIG_FILES.items():
            task_config_file = os.path.join(task_config_dir, file_name)

            if not os.path.exists(task_config_file):
                raise ValueError('Please check {} config, {} not exists!'.format(task, task_config_file))

            with open(task_config_file, 'r+') as f:
                task_configs[task] = json.loads(f.read())

        return task_configs


# TODO, few-shot, 需要 load 的时候就将值存好，放在 "Examples" 里面

def _clean_numbers(string):
        """ Add commas to numbers for readability. """
        num_prev_digits = 0
        new_string = ""
        for i, c in enumerate(string):
            if c.isdigit():
                num_prev_digits += 1
            else:
                if num_prev_digits > 3:
                    string_number = new_string[-num_prev_digits:]
                    formatted_number = "{:,}".format(int(string_number))
                    new_string = new_string[:-num_prev_digits] + formatted_number
                num_prev_digits = 0
            new_string += c

        if num_prev_digits > 3:
            string_number = new_string[-num_prev_digits:]
            formatted_number = "{:,}".format(int(string_number))
            new_string = new_string[:-num_prev_digits] + formatted_number

        return new_string

def clean_text(text):
    """ Apply numeric cleaning to problem statements and solutions. """
    cleaned_text = _clean_numbers(text)
    return cleaned_text

def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1
    
    if right_brace_idx == None:
        retval = None
    else:
        retval = string[idx:right_brace_idx + 1]
    
    return retval

def extract_mathematical_answer(solution):
    # First, check for boxed numbers
    boxed_match = re.search(r'\\boxed\{([^\}]+)\}', solution)
    if boxed_match:
        return parse_latex_expression(boxed_match.group(1))

    # If no boxed result, then look for a fraction
    frac_match = re.search(r'\\frac\{([^}]+)\}\{([^}]+)\}', solution)
    if frac_match:
        return f"{frac_match.group(1)}/{frac_match.group(2)}"

    return None

def parse_latex_expression(expression):
    # Simplify or convert LaTeX formatted numbers or expressions to plain text
    return expression.replace(',', '')  # Remove commas for easier numerical processing
def remove_boxed(s):
    left = "\\boxed{"
    try:
        assert s[:len(left)] == left
        assert s[-1] == "}"
        return s[len(left):-1]
    except:
        return None

class UIEInstructions(datasets.GeneratorBasedBuilder):
    """InstructUIE Dataset."""

    VERSION = datasets.Version("2.0.0")
    BUILDER_CONFIG_CLASS = UIEConfig
    BUILDER_CONFIGS = [
        UIEConfig(name="default", description="Default config for NaturalInstructions")
    ]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        return datasets.DatasetInfo(
            features=datasets.Features(
                {
                    "Task": datasets.Value("string"),
                    "Dataset": datasets.Value("string"),
                    "subset": datasets.Value("string"),
                    "Samples": [{
                        "id": datasets.Value("string"),
                        "sentence": datasets.Value("string"),
                        "label": datasets.Value("string"),
                        "ground_truth": datasets.Value("string")
                    }],
                    "Instance": {
                        "id": datasets.Value("string"),
                        "sentence": datasets.Value("string"),
                        "label": datasets.Value("string"),
                        "instruction": datasets.Value("string"),
                        "ground_truth": datasets.Value("string")
                    }
                }
            ),
            supervised_keys=None
        )


    def _split_generators(self, dl_manager):
        """Returns SplitGenerators."""
        if self.config.data_dir is None or self.config.task_configs is None:
            logger.error("Please provide right input: data_dir or task_config_dir!")

        # split dir save datasets
        # task config to specify train,dev,test
        split_dir = self.config.data_dir
        task_configs = self.config.task_configs

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "path": split_dir,
                    "task_config": task_configs['train'],
                    "max_num_instances_per_task": self.config.max_num_instances_per_task,
                    "subset": "train"
                }),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={
                    "path": split_dir,
                    "task_config": task_configs['dev'],
                    "max_num_instances_per_task": self.config.max_num_instances_per_eval_task,
                    "subset": "dev"
                }),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={
                    "path": split_dir,
                    "task_config": task_configs['test'],
                    "max_num_instances_per_task": None,  # default load total test samples to test
                    "subset": "test"
                }),
        ]


    def _load_dataset(self, dataset_path, labels_path):
        with open(dataset_path, encoding="utf-8") as task_f:
            s = task_f.read()
            instances = json.loads(s)
        with open(labels_path, encoding="utf-8") as labels_f:
            labels = json.load(labels_f)

        return instances, labels


    def _get_instruction(self, task):
        assert self.config.instruction_strategy in INSTRUCTION_STRATEGIES
        if self.config.num_examples is not None and self.config.num_examples > 0:
            task_instructions = self.config.instructions['few-shot'][task]
        else:
            task_instructions = self.config.instructions['zero-shot'][task]
        if self.config.instruction_strategy == "single":
            return task_instructions[0]
        else:
            return random.choice(task_instructions)


    def _sampling_dataset(self, instances, sampling_strategy, max_num_instances):
        if sampling_strategy == 'random' and max_num_instances is not None and max_num_instances >= 0:
            instances = instances[:max_num_instances]
        if max_num_instances!=None and self.config.over_sampling and len(instances) < max_num_instances:
            origin_instances = instances.copy()
            while len(instances) < max_num_instances:
                instances.append(random.choice(origin_instances))

        return instances


    def load_SC_dataset(self, dataset_path, labels_path, dataset_name, sampling_strategy, max_num_instances, subset):
        # sentiment classification
        # you should first modify the original dataset to the standard format (json):
        # {"label": xxx, "sentence": "Title" + xxx + "\nText: " + xxx + "\n"}
        
        instances, labels = self._load_dataset(dataset_path, labels_path)

        sample_template = {"Task": "SC", "Dataset": dataset_name, "Samples": [], "subset": subset}

        labels_str = ', '.join(labels)
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)
        i = 0
        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            instruction = self._get_instruction('SC')
            if i == 0:
                print(f"===== Instruction: {instruction}")
            instruction += "Option: " + labels_str + " \n" + "{0}" + "\nAnswer:" # value of "sentence" will be filled in {0}
            if i == 0:
                print(f"===== Instruction after add: {instruction}")
                print(f"===== Instance: {instance}")
                print(f"===== Sentence: {instance['sentence']}")
            label = instance['label']

            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['sentence'],
                "label": label,
                "ground_truth": label,
                "instruction": instruction
            }
            if i == 0:
                print(f"===== Example: {example['Instance']}")
                i += 1
            yield example


    def load_TC_dataset(self, dataset_path, labels_path, dataset_name, sampling_strategy, max_num_instances, subset):
        # text classification

        instances, labels = self._load_dataset(dataset_path, labels_path)

        sample_template = {"Task": "TC", "Dataset": dataset_name, "Samples": [], "subset": subset}

        labels_str = ', '.join(labels)
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            instruction = self._get_instruction('TC')
            instruction += "Option: " + labels_str + " \n" + "{0}" + "\nAnswer:"
            label = instance['label']

            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['sentence'],
                "label": label,
                "ground_truth": label,
                "instruction": instruction
            }

            yield example


    def load_NLI_dataset(self, dataset_path, labels_path, dataset_name, sampling_strategy, max_num_instances, subset):

        instances, labels = self._load_dataset(dataset_path, labels_path)

        sample_template = {"Task": "NLI", "Dataset": dataset_name, "Samples": [], "subset": subset}

        labels_str = ', '.join(labels)
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            instruction = self._get_instruction('NLI')
            instruction += "Option: " + labels_str + " \n" + "{0}" + "\nAnswer:"
            label = instance['label']

            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['sentence'],
                "label": label,
                "ground_truth": label,
                "instruction": instruction
            }

            yield example


    def load_QQP_dataset(self, dataset_path, labels_path, dataset_name, sampling_strategy, max_num_instances, subset):

        instances, labels = self._load_dataset(dataset_path, labels_path)

        sample_template = {"Task": "QQP", "Dataset": dataset_name, "Samples": [], "subset": subset}

        labels_str = ', '.join(labels)
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            instruction = self._get_instruction('QQP')
            instruction += "Option: " + labels_str + " \n" + "{0}" + "\nAnswer:"
            label = instance['label']

            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['sentence'],
                "label": label,
                "ground_truth": label,
                "instruction": instruction
            }

            yield example
    

    def load_BoolQA_dataset(self, dataset_path, labels_path, dataset_name, sampling_strategy, max_num_instances, subset):

        instances, labels = self._load_dataset(dataset_path, labels_path)

        sample_template = {"Task": "BoolQA", "Dataset": dataset_name, "Samples": [], "subset": subset}

        labels_str = ', '.join(labels)
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            instruction = self._get_instruction('BoolQA')
            instruction += "Option: " + labels_str + " \n" + "{0}" + "\nAnswer:"
            label = instance['label']

            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['sentence'],
                "label": label,
                "ground_truth": label,
                "instruction": instruction
            }

            yield example
            

    def load_COPA_dataset(self, dataset_path, labels_path, dataset_name, sampling_strategy, max_num_instances, subset):

        instances, labels = self._load_dataset(dataset_path, labels_path)

        sample_template = {"Task": "COPA", "Dataset": dataset_name, "Samples": [], "subset": subset}

        labels_str = ', '.join(labels)
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            instruction = "{0}" + "\nAnswer:"
            label = instance['label']

            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['sentence'],
                "label": label,
                "ground_truth": label,
                "instruction": instruction
            }

            yield example


    def load_MultiRC_dataset(self, dataset_path, labels_path, dataset_name, sampling_strategy, max_num_instances, subset):

        instances, labels = self._load_dataset(dataset_path, labels_path)

        sample_template = {"Task": "MultiRC", "Dataset": dataset_name, "Samples": [], "subset": subset}

        labels_str = ', '.join(labels)
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            instruction = self._get_instruction('MultiRC')
            instruction += "Option: " + labels_str + " \n" + "{0}" + "\nAnswer:"
            label = instance['label']

            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['sentence'],
                "label": label,
                "ground_truth": label,
                "instruction": instruction
            }

            yield example


    def load_WiC_dataset(self, dataset_path, labels_path, dataset_name, sampling_strategy, max_num_instances, subset):

        instances, labels = self._load_dataset(dataset_path, labels_path)

        sample_template = {"Task": "WiC", "Dataset": dataset_name, "Samples": [], "subset": subset}

        labels_str = ', '.join(labels)
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            instruction = self._get_instruction('WiC')
            instruction += "Option: " + labels_str + " \n" + "{0}" + "\nAnswer:"
            label = instance['label']

            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['sentence'],
                "label": label,
                "ground_truth": label,
                "instruction": instruction
            }

            yield example


    # def load_MetaMathQA_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
    #     print(f"========= Loading MetaMathQA dataset from dataset_path: {dataset_path}")

    #     # Check if the subset is 'train' or 'test'
    #     if subset == 'train':
    #         dataset = load_from_disk(dataset_path)
    #     elif subset == 'test':
    #         # Load the test dataset from JSONL files
    #         dataset = []
    #         for file_name in os.listdir(dataset_path):
    #             file_path = os.path.join(dataset_path, file_name)
    #             if file_name.endswith(".jsonl"):
    #                 # Load the JSONL file as lines
    #                 with open(file_path, 'r') as f:
    #                     for line in f:
    #                         dataset.append(json.loads(line))
    #     else:
    #         raise ValueError(f"Unknown subset: {subset}")

    #     print(f"Dataset features: {dataset.features if subset == 'train' else 'test set'}")
    #     print(f"Sample instance: {dataset[0]}")  # Print a sample instance to check the structure

    #     # Prepare instances from the dataset
    #     if subset == 'train':
    #         instances = [{'query': instance['query'], 'response': instance['response']} for instance in dataset]
    #     else:  # For the test set, 'instruction' and 'output' are used
    #         instances = []
    #         for instance in dataset:
    #             # Try different keys for 'instruction'
    #             query = instance.get('instruction') or instance.get('query') or instance.get('input', '')
    #             response = instance.get('output', '')  # Use 'output' for response
    #             instances.append({'query': query, 'response': response})


    #     # Sample instances according to the sampling strategy
    #     instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

    #     sample_template = {"Task": "MetaMathQA", "Dataset": dataset_name, "Samples": [], "subset": subset}

    #     for idx, instance in enumerate(instances):
    #         example = sample_template.copy()
    #         instruction = self._get_instruction('MetaMathQA')
    #         instruction += "\nAnswer:"
    #         label = instance['response']

    #         example["Instance"] = {
    #             "id": str(idx),
    #             "sentence": instance['query'],
    #             "label": label,
    #             "ground_truth": label,
    #             "instruction": instruction
    #         }

    #         yield example
    def load_MetaMathQA_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
        print(f"========= Loading MetaMathQA dataset from dataset_path: {dataset_path}")
        data_dir = dataset_path
        print(f"===== Data directory: {data_dir}")
        # Collect the JSONL files for test and data arrow for train
        dataset = []
        if subset == 'train':
            # train_data_file = os.path.join(data_dir, 'data-00000-of-00001.arrow')
            # print(f"===== Loading train file: {train_data_file}")
            dataset = load_from_disk(data_dir)
            # print(f"Loaded {len(dataset)} instances from {data_dir}")
            # print(f"Sample instance: {dataset[0]}")  # Print a sample instance to check the structure

            # Prepare instances from the dataset
            instances = []
            for instance in dataset:
                question = instance['query']
                response = instance['response']

                # Format the instruction following the MetaMathQA template
                instruction = (f"Below is an instruction that describes a task.\n"
                            f"Write a response that appropriately completes the request.\n\n"
                            f"### Instruction:\n{question}\n\n### Response: Let's think step by step.")

                instances.append({
                    'query': instruction,
                    'response': response,
                    'original_question': instance.get('original_question', '')
                })

            # Sample instances according to the sampling strategy
            instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

            sample_template = {"Task": "MetaMathQA", "Dataset": dataset_name, "Samples": [], "subset": subset}

            for idx, instance in enumerate(instances):
                example = sample_template.copy()
                instruction = instance['query']
                label = instance['response']

                example["Instance"] = {
                    "id": str(idx),
                    "sentence": instruction,
                    "label": label,
                    "ground_truth": label,
                    "instruction": instruction
                }

                if idx == 0:
                    print(f"===== Example: {example['Instance']}")
                yield example
        else:
            for filename in os.listdir(data_dir):
                if filename.endswith('.jsonl'):
                    file_path = os.path.join(data_dir, filename)
                    print(f"====== Loading test file: {file_path}")
                    with open(file_path, 'r') as f:
                        for line in f:
                            dataset.append(json.loads(line))
                if filename == "GSM8K_test.jsonl":
                    instances = []
                    i = 0
                    for instance in dataset:
                        question = instance.get('query') or instance.get('instruction')
                        answer = instance.get('response')
                        if i == 0:
                            print(f"===== Example: {instance}")
                            print(f"===== Question: {question}")
                            print(f"===== Answer: {answer}")
                           
                        # if not question or not answer:
                        #     print(f"Skipping instance due to missing 'query' or 'response': {instance}")
                        #     continue

                        # Remove calculator annotations (<<...>>)
                        if isinstance(answer, str):
                            # Remove calculator annotations (<<...>>)
                            clean_answer = re.sub(r'<<.*?>>', '', answer)

                            # Extract the final numeric answer after '####'
                            match = re.search(r'####\s*([\d.,]+)', clean_answer)
                            final_answer = match.group(1).strip() if match else None
                        else:
                            clean_answer = ""
                            final_answer = None
                        if i == 0:
                            print(f"===== Cleaned Answer: {clean_answer}")
                            print(f"===== Final Answer: {final_answer}")
                        if final_answer:
                            prompt = (f"<<SYS>>\nSolve the following Grade School Math problem. "
                                    f"Provide the solution steps and the final answer.\n<</SYS>>\n"
                                    f"[INST] {question} [/INST]\n")

                            instances.append({
                                'query': prompt,
                                'solution': clean_answer,
                                'final_answer': final_answer
                            })
                        i += 1
                    instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)
                    sample_template = {"Task": "gsm8k", "Dataset": dataset_name, "Samples": [], "subset": subset}

                    for idx, instance in enumerate(instances):
                        example = sample_template.copy()
                        instruction = instance['query']
                        label = instance['solution']
                        ground_truth = instance['final_answer']

                        example["Instance"] = {
                            "id": str(idx),
                            "sentence": instruction,
                            "label": label,
                            "ground_truth": ground_truth,
                            "instruction": instruction
                        }

                        if idx == 0:
                            print(f"===== Example: {example['Instance']}")
                        yield example
                elif filename == "GSM8K_Backward.jsonl":
                    instances = []
                    for instance in dataset:
                        # Extract fields for GSM8K_Backward structure
                        question = instance.get('question', None)
                        inv_question_answer = instance.get('inv_question_pred_answer', None)
                        cleaned_answer = instance.get('pred_inv_answer_cleaned', None)

                        # if not question or not inv_question_answer:
                        #     print(f"Skipping instance due to missing 'question' or 'inv_question_pred_answer': {instance}")
                        #     continue

                        # Construct the prompt based on both regular and inverted question fields
                        prompt = (f"<<SYS>>\nSolve the following math problem based on the given scenario. "
                                f"Provide a step-by-step explanation and the final answer.\n<</SYS>>\n"
                                f"[INST] {question} [/INST]\n"
                                f"{inv_question_answer}")

                        instances.append({
                            'query': prompt,
                            'solution': cleaned_answer,  # Use the cleaned inverted answer as the solution
                            'final_answer': cleaned_answer
                        })

                    # Sample and process instances
                    instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)
                    sample_template = {"Task": "gsm8k", "Dataset": dataset_name, "Samples": [], "subset": subset}

                    for idx, instance in enumerate(instances):
                        example = sample_template.copy()
                        instruction = instance['query']
                        label = instance['solution']

                        example["Instance"] = {
                            "id": str(idx),
                            "sentence": instruction,
                            "label": label,
                            "ground_truth": label,
                            "instruction": instruction
                        }

                        if idx == "hendrycks_math_0":
                            print(f"===== Example: {example['Instance']}")
                        yield example
                        
                elif filename == "MATH_test.jsonl":
                    instances = []
                    for instance in dataset:
                        problem = instance['instruction']
                        solution = instance['output']

                        # Extract the final boxed answer from the solution
                        match = re.search(r'\\boxed\{([\d.,]+)\}', solution)
                        if match:
                            final_answer = match.group(1).strip()
                        else:
                            final_answer = None
                        
                        # Only include instances where the final answer can be extracted
                        if final_answer:
                            prompt = (f"<<SYS>>\nSolve the following math problem. "
                                    f"Provide only the final boxed answer.\n<</SYS>>\n"
                                    f"[INST] {problem} [/INST]\n")

                            solution_text = f"Final answer: \\boxed{{{final_answer}}}"
                            
                            # Append the problem, solution, and final answer as a sample
                            instances.append({
                                'query': prompt,
                                'solution': solution_text,
                                'final_answer': final_answer  # Store the final numeric answer
                            })

                    instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

                    sample_template = {"Task": "MATH", "Dataset": dataset_name, "Samples": [], "subset": subset}

                    for idx, instance in enumerate(instances):
                        example = sample_template.copy()
                        instruction = instance['query']
                        label = instance['solution']

                        example["Instance"] = {
                            "id": str(idx),
                            "sentence": instruction,
                            "label": label,
                            "ground_truth": label,
                            "instruction": instruction
                        }

                        if idx == 0:
                            print(f"===== Example: {example['Instance']}")
                        yield example
            # print(f"Loaded {len(dataset)} instances from {data_dir}")
            # print(f"Sample instance: {dataset[0]}")  # Print a sample instance to check the structure

            # # Prepare instances from the dataset
            # instances = []
            # for instance in dataset:
            #     # Check the field names based on dataset structure
            #     question = instance.get('query', instance.get('instruction', None))
            #     if not question:
            #         print(f"Skipping instance due to missing query/instruction: {instance}")
            #         continue

            #     answer = instance.get('response', instance.get('output', ''))

            #     # Prepare the prompt based on the MetaMathQA template
            #     prompt = (f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
            #             f"### Instruction:\n{question}\n\n"
            #             f"### Response: Let's think step by step.")

            #     # Check if 'ground_truth' is available
            #     final_answer = instance.get('final_answer', None)
            #     if not final_answer:
            #         print(f"Skipping instance due to missing 'final_answer': {instance}")
            #         continue

            #     # Store the instance
            #     instances.append({
            #         'query': prompt,
            #         'response': answer,
            #         'ground_truth': final_answer  # Use 'ground_truth' if it exists
            #     })

            # # Sample instances according to the sampling strategy
            # instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

            # sample_template = {"Task": "MetaMathQA", "Dataset": dataset_name, "Samples": [], "subset": subset}

            # for idx, instance in enumerate(instances):
            #     example = sample_template.copy()
            #     instruction = self._get_instruction('MetaMathQA')
            #     instruction += f"\n{instance['query']}\nAnswer:"

            #     label = instance['response']
            #     ground_truth = instance.get('ground_truth', '')

            #     # Ensure the 'ground_truth' field exists, else provide a fallback
            #     label += f"\nFinal answer: {ground_truth}" if ground_truth else "No final answer provided."

            #     example["Instance"] = {
            #         "id": str(idx),
            #         "sentence": instance['query'],
            #         "label": label,
            #         "ground_truth": ground_truth,  # The final numeric answer, if available
            #         "instruction": instruction
            #     }

            #     if idx == 0:
            #         print(f"===== Example: {example['Instance']}")
            #     yield example

    # def load_gsm8k_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
    #     print(f"========= Loading gsm8k dataset from dataset_path: {dataset_path}")

    #     # Define the paths for train and test data

    #     if subset == 'train':
    #         file_path = os.path.join(dataset_path, 'train.jsonl')
    #     elif subset == 'test':
    #         file_path = os.path.join(dataset_path, 'test.jsonl')
    #     else:
    #         raise ValueError(f"Unknown subset: {subset}")
        
    #     # Check if the file exists
    #     if not os.path.exists(file_path):
    #         raise FileNotFoundError(f"File not found: {file_path}")

    #     # Load the dataset from the JSONL file
    #     dataset = []
    #     with open(file_path, 'r') as f:
    #         for line in f:
    #             dataset.append(json.loads(line))

    #     print(f"Loaded {len(dataset)} instances from {file_path}")
    #     print(f"Sample instance: {dataset[0]}")  # Print a sample instance to check the structure

    #     # Prepare instances from the dataset
    #     instances = []
    #     for instance in dataset:
    #         question = instance['question']
    #         answer = instance['answer']

    #         # Remove calculator annotations (<<...>>)
    #         clean_answer = re.sub(r'<<.*?>>', '', answer)

    #         # Extract the final numeric answer after '####'
    #         match = re.search(r'####\s*([\d.,]+)', clean_answer)
    #         if match:
    #             final_answer = match.group(1).strip()  
    #         else:
    #             final_answer = None

    #         # Only append instances where the final answer could be extracted
    #         if final_answer:
    #             instances.append({
    #                 'query': f"Question: {question}\nPlease solve the above and provide a final answer.",
    #                 'response': clean_answer,  # Use the cleaned answer with calculator annotations removed
    #                 'final_answer': final_answer  # Store the final numeric answer
    #             })

    #     # Sample instances according to the sampling strategy
    #     instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

    #     sample_template = {"Task": "gsm8k", "Dataset": dataset_name, "Samples": [], "subset": subset}

    #     for idx, instance in enumerate(instances):
    #         example = sample_template.copy()
    #         instruction = self._get_instruction('gsm8k')
    #         instruction += f"\nQuestion: {instance['query']}\nAnswer:"

    #         # Use the cleaned answer and final numeric answer for labels
    #         label = instance['response']
    #         ground_truth = instance['final_answer']

    #         example["Instance"] = {
    #             "id": str(idx),
    #             "sentence": instance['query'],
    #             "label": label,
    #             "ground_truth": ground_truth,  # The final numeric answer is stored in 'ground_truth'
    #             "instruction": instruction
    #         }

    #         yield example
    
    


    # def extract_answer(self, answer_text):
    #     match = re.compile(r'#### (\-?[0-9\.\,]+)').search(answer_text)
    #     if match:
    #         match_str = match.group(1).strip().replace(",", "")
    #         return match_str
    #     else:
    #         return "[invalid]"
    
    
    ############### current version acc 17.1% ################
    ############### current version acc 17.1% ################
    ############### current version acc 17.1% ################
    # def load_gsm8k_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
    #     print(f"========= Loading gsm8k dataset from dataset_path: {dataset_path}")

    #     # if subset == 'train':
    #     #     file_path = os.path.join(dataset_path, 'train.jsonl')
    #     # elif subset == 'test':
    #     #     file_path = os.path.join(dataset_path, 'test.jsonl')
    #     # else:
    #     #     raise ValueError(f"Unknown subset: {subset}")
    #     file_path = os.path.join(dataset_path, f"{subset}.jsonl")
    #     if not os.path.exists(file_path):
    #         raise FileNotFoundError(f"File not found: {file_path}")

    #     dataset = []
    #     with open(file_path, 'r') as f:
    #         for line in f:
    #             dataset.append(json.loads(line))

    #     print(f"Loaded {len(dataset)} instances from {file_path}")
    #     print(f"Sample instance: {dataset[0]}")

    #     instances = []
    #     for instance in dataset:
    #         question = instance['question']
    #         answer = instance['answer']

    #         # Remove calculator annotations (<<...>>)
    #         clean_answer = re.sub(r'<<.*?>>', '', answer)

    #         # Extract the final numeric answer after '####'
    #         ################################
    #         ################################
    #         match = re.search(r'####\s*([\d.,]+)', clean_answer)
    #         if match:
    #             final_answer = match.group(1).strip()
    #         else:
    #             final_answer = None
    #         ################################
    #         ################################
    #         #  # Extract the final numeric answer after '####'
    #         # final_answer = self.extract_answer(clean_answer)
    #         # if final_answer:
    #         if final_answer:
    #             # Include both the solution and the final answer in the prompt
    #             prompt = (f"<<SYS>>\nSolve the following Grade School Math problem. "
    #                     f"Provide the solution steps and the final answer.\n<</SYS>>\n"
    #                     f"[INST] {question} [/INST]\n")
    #             # prompt = (f"Solve the following Grade School Math problem:\n{question}\n"
    #             #       f"Solution:\n{clean_answer}\nFinal answer: {final_answer}\n")

    #             instances.append({
    #                 'query': prompt,
    #                 'solution': clean_answer,  # Use the cleaned solution steps
    #                 'final_answer': final_answer  # Store the final numeric answer
    #             })
    #             # instances.append({
    #             #     'query': prompt,        # This will be the input prompt for the model
    #             #     'final_answer': final_answer  # This is the numeric answer
    #             # })
    #     instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

    #     sample_template = {"Task": "gsm8k", "Dataset": dataset_name, "Samples": [], "subset": subset}

    #     for idx, instance in enumerate(instances):
    #         example = sample_template.copy()
    #         ################################
    #         ################################
    #         instruction = self._get_instruction('gsm8k')
    #         instruction += f"\n{instance['query']}\nSolution:\n{instance['solution']}\nFinal answer:"

    #         label = instance['solution']
    #         ground_truth = instance['final_answer']
    #         label += f"\nFinal answer: #### {ground_truth}"
            
    #         example["Instance"] = {
    #             "id": str(idx),
    #             "sentence": instance['query'],
    #             "label": label,
    #             "ground_truth": ground_truth,  # The final numeric answer is stored in 'ground_truth'
    #             "instruction": instruction
    #         }
    #         ################################
    #         ################################
    #         # instruction = instance['query']
    #         # label = instance['solution']
    #         # ground_truth = instance['final_answer']

    #         # example["Instance"] = {
    #         #     "id": str(idx),
    #         #     "sentence": instruction,
    #         #     "label": label,
    #         #     "ground_truth": ground_truth,  # The final numeric answer
    #         #     "instruction": instruction
    #         # }
    #         if idx == 0:
    #             print(f"===== Example: {example['Instance']}")
    #         yield example
    ############### current version acc 17.1% ################
    ############### current version acc 17.1% ################
    ############### current version acc 17.1% ################
    
    
    
    
    def load_gsm8k_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
        print(f"========= Loading gsm8k dataset from dataset_path: {dataset_path}")
        file_path = os.path.join(dataset_path, f"{subset}.jsonl")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        dataset = []
        with open(file_path, 'r') as f:
            for line in f:
                dataset.append(json.loads(line))

        instances = []
        for instance in dataset:
            question = instance['question']
            answer = instance['answer']
            clean_answer = re.sub(r'<<.*?>>', '', answer)
            match = re.search(r'####\s*([\d.,]+)', clean_answer)
            if match:
                final_answer = match.group(1).strip()
            else:
                final_answer = None
            if final_answer:
                # Include both the solution and the final answer in the prompt
                prompt = (f"Solve the following Grade School Math problem. "
                        f"\nProblem: {question}\n")
                instances.append({
                    'query': prompt,
                    'solution': clean_answer,  # Use the cleaned solution steps
                    'final_answer': final_answer  # Store the final numeric answer
                })
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

        sample_template = {"Task": "gsm8k", "Dataset": dataset_name, "Samples": [], "subset": subset}

        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            instruction = f"\n{instance['query']}\nFinal answer:"

            label = instance['solution']
            ground_truth = instance['final_answer']
            label += f"\nFinal answer: #### {ground_truth}"
            
            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['query'],
                "label": ground_truth,
                "ground_truth": ground_truth,  # The final numeric answer is stored in 'ground_truth'
                "instruction": instruction
            }
            if idx == 0:
                print(f"===== Example: {example['Instance']}")
            yield example
            
            
            
            
            
#     ###################9.16    
#     def load_gsm8k_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
#         print(f"========= Loading gsm8k dataset from dataset_path: {dataset_path}")

#         file_path = os.path.join(dataset_path, f"{subset}.jsonl")
#         if not os.path.exists(file_path):
#             raise FileNotFoundError(f"File not found: {file_path}")

#         dataset = []
#         with open(file_path, 'r') as f:
#             for line in f:
#                 dataset.append(json.loads(line))

#         print(f"Loaded {len(dataset)} instances from {file_path}")
#         print(f"Sample instance: {dataset[0]}")

#         instances = []
#         i = 0
#         for instance in dataset:
#             question = instance['question']
#             answer = instance['answer']

#             # Remove calculator annotations (<<...>>)
#             clean_answer = re.sub(r'<<.*?>>', '', answer)
#             if i == 0:
#                 print(f"===== Cleaned Answer: {clean_answer}")
#             # Extract the final numeric answer after '####'
#             match = re.search(r'####\s*([\d.,]+)', clean_answer)
            
#             if match:
#                 # final_answer = match.group(1).strip()
#                 # final_answer = match.group(1)
#                 final_answer = match.group(1).replace(',', '')
#                 try:
#                     final_answer = int(final_answer)  # Convert to integer
#                 except ValueError:
#                     final_answer = "[invalid]"
#             else:
#                 final_answer = "[invalid]"
#             if i == 0:
#                 print(f"===== Final Answer: {final_answer}")
#             # if final_answer != "[invalid]":
#                 # Include both the solution and the final answer in the prompt
#                 # prompt = (f"<<SYS>>\nSolve the following Grade School Math problem. "
#                 #         f"Provide the solution steps and the final answer.\n<</SYS>>\n"
#                 #         f"[INST] {question} [/INST]\n")
#                 # prompt = (f"Solve the following Grade School Math problem:\n{question}\n")
#             # prompt = f"Solve the following Grade School Math problem:\n{question}"
#             # prompt = f"Solve the following Grade School Math problem. Provide the numerical answer to the question posed:\n{question}"
#             prompt = (f"Solve the following Grade School Math problem. Provide the solution steps and provide the final answer after the symbol '####'.\n"
#                             f"Problem: {question}\n"
#                             f"Answer:\n\n####"
#                             f"\nFinal Answer:")
#             # prompt = (
#             #     "### Instruction:\nSolve the following math problem:\n{question}\n\n### Answer:\n\n### Final Answer:"
#             # )
            
#             # prompt = (
#             #     "Below is an instruction that describes a task. "
#             #     "Write a response that appropriately completes the request.\n\n"
#             #     "### Instruction:\n{instruction}\n\n### Response: Let's think step by step."
#             # )
#             solution_text = f"{clean_answer}\nFinal Answer: {final_answer}"
#             # solution_text = f"{clean_answer}"
#             # solution_text = f"\nFinal answer: {final_answer}"
#             # solution_text = f"{clean_answer}"
#             # solution_text = f"\nAnswer: {clean_answer}\n\n### Final Answer: {final_answer}" if final_answer != "[invalid]" else "[invalid]"

#             # solution_text = final_answer
#             if i == 0:
#                 print(f"===== Solution Text: {solution_text}")
#                 i += 1
#             instances.append({
#                 'query': prompt,        # This will be the input prompt for the model
#                 'solution': solution_text,  # Use the cleaned solution steps and final answer
#                 'final_answer': final_answer  # This is the numeric answer
#             })

# #           // "gsm8k": [
# #   //   {"instruction_type": "zero-shot", "instruction": "Solve the following word problem step by step and provide the final answer after the symbol '####'. \nProblem:\n"}
# #   // ],
#         instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

#         sample_template = {"Task": "gsm8k", "Dataset": dataset_name, "Samples": [], "subset": subset}
#         y = 0
#         for idx, instance in enumerate(instances):
#             example = sample_template.copy()
#             # instruction = self._get_instruction('gsm8k')
#             # instruction += f"\nAnswer:\n\nFinal answer:"
#             # label = instance['solution']
#             # ground_truth = instance['final_answer']
#             # label += f"\nA: {ground_truth}"
            
#             instruction = instance['query']
#             # instruction += "Answer:"
#             # instruction += f"\nSolution:\n\n#### Final answer:"
#             # instruction += "\nFinal answer:"
#             label = instance['solution']
#             ground_truth = instance['final_answer']
            
#             if y == 0:
#                 print(f"===== instance: {instance}")
#                 print(f"===== instruction: {instruction}")
#             example["Instance"] = {
#                 "id": str(idx),
#                 "sentence": instance['query'],
#                 "label": label,
#                 "ground_truth": ground_truth,  # The final numeric answer is stored in 'ground_truth'
#                 "instruction": instruction
#             }

#             if y == 0:
#                 print(f"===== Example: {example['Instance']}")
#                 y += 1
#             yield example
        



    
    def load_MATH_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
        # print(f"========= Loading MATH dataset from dataset_path: {dataset_path}")

        data_dir = dataset_path
        # print(f"===== Data directory: {data_dir}")
        # Collect all .json files from the respective category folders
        dataset = []
        for category in os.listdir(data_dir):
            category_dir = os.path.join(data_dir, category)
            # print(f"======= Category directory: {category_dir}")
            if os.path.isdir(category_dir):
                for filename in os.listdir(category_dir):
                    if filename.endswith('.json'):
                        file_path = os.path.join(category_dir, filename)
                        # print(f"====== Loading file file_path: {file_path}")
                        with open(file_path, 'r') as f:
                            dataset.append(json.load(f))

        # print(f"Loaded {len(dataset)} instances from {data_dir}")
        # print(f"Sample instance: {dataset[0]}")  # Print a sample instance to check the structure

        # Prepare instances from the dataset
        instances = []
        for instance in dataset:
            problem = instance['problem']
            solution = instance['solution']

            # # Extract the final boxed answer from the solution
            # match = re.search(r'\\boxed\{([\d.,]+)\}', solution)
            # if match:
            #     final_answer = match.group(1).strip()
            # else:
            #     final_answer = None
            final_answer = last_boxed_only_string(solution)
            # final_answer = remove_boxed(final_answer)
            # boxed_match = re.search(r'\\boxed\{([^\}]+)\}', solution)
            # if boxed_match:
            #     # Could contain numbers or expressions like fractions
            #     final_answer = parse_latex_expression(boxed_match.group(1))

            # # If no boxed result, then look for a fraction
            # frac_match = re.search(r'\\frac\{([^}]+)\}\{([^}]+)\}', solution)
            # if frac_match:
            #     # This creates a fraction in the format 'numerator/denominator'
            #     final_answer = f"{frac_match.group(1)}/{frac_match.group(2)}"
            
            # problem = clean_text(problem)
            # solution = clean_text(solution)
            # print(f"===== Problem: {problem}")
            # print(f"===== Solution: {solution}")
            # print(f"===== Final Answer: {final_answer}")
            # Only include instances where the final answer can be extracted
            if final_answer:
                ######################################################
                ######################################################
                # prompt = (f"<<SYS>>\nSolve the following math problem. "
                #         f"Provide only the final boxed answer.\n<</SYS>>\n"
                #         f"[INST] {problem} [/INST]\n")

                # solution_text = f"Final answer: \\boxed{{{final_answer}}}"
                # label_text = solution_text
                
                # # Append the problem, solution, and final answer as a sample
                # instances.append({
                #     'query': prompt,
                #     'solution': solution_text,
                #     'final_answer': final_answer  # Store the final numeric answer
                # })
                ######################################################
                ######################################################
                # prompt = (f"Solve the following math problem. Provide only the final boxed answer.\n"
                #             f"Problem: {problem}\n")

                # solution_text = f"Final answer: \\boxed{{{final_answer}}}"
                # # Append the problem, solution, and final answer as a sample
                # instances.append({
                #     'query': prompt,
                #     'solution': solution_text,
                #     'final_answer': final_answer  # Store the final numeric answer
                # })
                ######################################################
                ######################################################
                prompt = (f"Given a mathematics problem, determine the answer. Simplify your answer as much as possible.\n"
                        f"Problem: {problem}\n")
                # prompt = (f"Solve the following Grade School Math problem:\n{question}\n"
                #       f"Solution:\n{clean_answer}\nFinal answer: {final_answer}\n")
                # solution_text = f"Final answer: \\boxed{{{final_answer}}}"
                solution_text = solution
                instances.append({
                    'query': prompt,
                    'solution': solution_text,  # Use the cleaned solution steps
                    'final_answer': final_answer  # Store the final numeric answer
                })
        # Sample instances according to the sampling strategy
        instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

        sample_template = {"Task": "MATH", "Dataset": dataset_name, "Samples": [], "subset": subset}

        i = 0
        for idx, instance in enumerate(instances):
            example = sample_template.copy()
            ######################################################
            ######################################################
            # instruction = self._get_instruction('MATH')
            # instruction = f"\n{instance['query']}\nSolution:\n{instance['solution']}\nFinal Answer:"
            instruction = f"\n{instance['query']}\nFinal Answer:"
            label = instance['solution']
            ground_truth = instance['final_answer']
            label += f"\nFinal Answer: \\boxed{{{ground_truth}}}"
            if i == 0:
                print(f"===== instance: {instance}")
                print(f"===== instruction: {instruction}")
                print(f"===== label: {label}")
            example["Instance"] = {
                "id": str(idx),
                "sentence": instance['query'],
                "label": ground_truth,
                "ground_truth": ground_truth,  # The final numeric answer
                "instruction": instruction
            }
            if i == 0:
                print(f"===== Example: {example['Instance']}")
                i += 1
            ######################################################
            ######################################################
            # instruction = instance['query']
            # label = instance['solution']
            # ground_truth = instance['final_answer']

            # example["Instance"] = {
            #     "id": str(idx),
            #     "sentence": instruction,
            #     "label": label,
            #     "ground_truth": ground_truth,  # The final numeric answer
            #     "instruction": instruction
            # }
            ######################################################
            ######################################################
            yield example

    # def load_gsm8k_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
    #     print(f"========= Loading gsm8k dataset from dataset_path: {dataset_path}")

    #     # Define the paths for train and test data
    #     if subset == 'train':
    #         file_path = os.path.join(dataset_path, 'train.jsonl')
    #     elif subset == 'test':
    #         file_path = os.path.join(dataset_path, 'test.jsonl')
    #     else:
    #         raise ValueError(f"Unknown subset: {subset}")
        
    #     # Check if the file exists
    #     if not os.path.exists(file_path):
    #         raise FileNotFoundError(f"File not found: {file_path}")

    #     # Load the dataset from the JSONL file
    #     dataset = []
    #     with open(file_path, 'r') as f:
    #         for line in f:
    #             dataset.append(json.loads(line))

    #     print(f"Loaded {len(dataset)} instances from {file_path}")
    #     print(f"Sample instance: {dataset[0]}")  # Print a sample instance to check the structure

    #     # Prepare instances from the dataset
    #     instances = []
    #     for instance in dataset:
    #         question = instance['question']
    #         answer = instance['answer']

    #         # Remove calculator annotations (<<...>>)
    #         clean_answer = re.sub(r'<<.*?>>', '', answer)

    #         # Extract the final numeric answer after '####'
    #         match = re.search(r'####\s*([\d.,]+)', clean_answer)
    #         if match:
    #             final_answer = match.group(1).strip()  
    #         else:
    #             final_answer = None

    #         if final_answer:
    #             # Map the question to the sentence and answer to the label (similar to SC)
    #             sentence = f"Question: {question}\nPlease solve the above problem."
    #             instances.append({
    #                 'sentence': sentence,  # The question becomes the "sentence" field
    #                 'label': clean_answer,  # The cleaned answer is treated as the "label"
    #                 'final_answer': final_answer  # Store the final numeric answer
    #             })

    #     # Sample instances according to the sampling strategy
    #     instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

    #     sample_template = {"Task": "gsm8k", "Dataset": dataset_name, "Samples": [], "subset": subset}

    #     # Get the label options (this could be empty or include some common types like "correct" or numeric responses)
    #     label_options = "Numeric Answer"  # Since it's a numeric task, you can define the answer type
        
    #     for idx, instance in enumerate(instances):
    #         example = sample_template.copy()

    #         # Instruction field similar to SC format
    #         instruction = self._get_instruction('SC')
    #         # instruction += f"Option: {label_options} \n" + "{0}" + "\nAnswer:"  # The sentence is placed in {0}
    #         instruction += f"\n{instance['query']}\nSolution:\n{instance['solution']}\nFinal answer:"

    #         # Use the cleaned answer as the label
    #         label = instance['label']
    #         ground_truth = instance['final_answer']

    #         example["Instance"] = {
    #             "id": str(idx),
    #             "sentence": instance['sentence'],
    #             "label": label,  # This could also be numeric
    #             "ground_truth": ground_truth,  # Final numeric answer
    #             "instruction": instruction.format(instance['sentence'])
    #         }

    #         if idx == 0:
    #             print(f"===== Example: {example['Instance']}")
    #         yield example

    # def load_gsm8k_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
    #     print(f"========= Loading gsm8k dataset from dataset_path: {dataset_path}")

    #     if subset == 'train':
    #         file_path = os.path.join(dataset_path, 'train.jsonl')
    #     elif subset == 'test':
    #         file_path = os.path.join(dataset_path, 'test.jsonl')
    #     else:
    #         raise ValueError(f"Unknown subset: {subset}")
        
    #     if not os.path.exists(file_path):
    #         raise FileNotFoundError(f"File not found: {file_path}")

    #     dataset = []
    #     with open(file_path, 'r') as f:
    #         for line in f:
    #             dataset.append(json.loads(line))

    #     print(f"Loaded {len(dataset)} instances from {file_path}")
    #     print(f"Sample instance: {dataset[0]}")  # Print a sample instance to check the structure

    #     instances = []
    #     for instance in dataset:
    #         question = instance['question']
    #         answer = instance['answer']

    #         # Remove calculator annotations (<<...>>)
    #         clean_answer = re.sub(r'<<.*?>>', '', answer)

    #         # Extract the final numeric answer after '####'
    #         match = re.search(r'####\s*([\d.,]+)', clean_answer)
    #         if match:
    #             final_answer = match.group(1).strip()  
    #         else:
    #             final_answer = None

    #         if final_answer:
    #             # instances.append({
    #             #     'query': f"Question: {question}\nSolve the problem step by step. Clearly state the final numeric answer at the end.",
    #             #     'response': clean_answer,  # Use the cleaned answer with calculator annotations removed
    #             #     'final_answer': final_answer  # Store the final numeric answer
    #             # })
    #             prompt = f"<<SYS>>\nAnswer the following Grade School Math problem.\n<</SYS>>\n[INST] {question} [/INST]\n"

    #             instances.append({
    #                 'query': prompt,
    #                 'response': clean_answer,  # Use the cleaned answer with calculator annotations removed
    #                 'final_answer': final_answer  # Store the final numeric answer
    #             })

    #     instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

    #     sample_template = {"Task": "gsm8k", "Dataset": dataset_name, "Samples": [], "subset": subset}

    #     for idx, instance in enumerate(instances):
    #         example = sample_template.copy()
    #         instruction = self._get_instruction('gsm8k')
    #         instruction += f"\n{instance['query']}\nAnswer:"
        
    #         label = instance['response']
    #         ground_truth = instance['final_answer']
            
    #         # Format the response to match the structure in `presets`
    #         label += f"\nFinal answer: #### {ground_truth}"

    #         example["Instance"] = {
    #             "id": str(idx),
    #             "sentence": instance['query'],
    #             "label": label,
    #             "ground_truth": label,  # The final numeric answer is stored in 'ground_truth'
    #             "instruction": instruction
    #         }
            
    #         if idx == 0:
    #             print(f"===== Example: {example['Instance']}")
    #         yield example
            # instruction = self._get_instruction('gsm8k')
            # instruction += f"\nQuestion: {instance['query']}\nAnswer:"

            # label = instance['response']
            # ground_truth = instance['final_answer']
            # label += f"\nFinal answer: #### {ground_truth}"

            # example["Instance"] = {
            #     "id": str(idx),
            #     "sentence": instance['query'],
            #     "label": label,
            #     "ground_truth": ground_truth,  # Store only the final numeric answer here
            #     "instruction": instruction
            # }
            
            # if idx == 0:
            #     print(f"===== Example: {example['Instance']}")
            # yield example

    # def load_gsm8k_dataset(self, dataset_path, dataset_name, sampling_strategy, max_num_instances, subset):
    #     print(f"========= Loading gsm8k dataset from dataset_path: {dataset_path}")

    #     # Define the paths for train and test data
    #     if subset == 'train':
    #         file_path = os.path.join(dataset_path, 'train.jsonl')
    #     elif subset == 'test':
    #         file_path = os.path.join(dataset_path, 'test.jsonl')
    #     else:
    #         raise ValueError(f"Unknown subset: {subset}")
        
    #     # Check if the file exists
    #     if not os.path.exists(file_path):
    #         raise FileNotFoundError(f"File not found: {file_path}")

    #     # Load the dataset from the JSONL file
    #     dataset = []
    #     with open(file_path, 'r') as f:
    #         for line in f:
    #             dataset.append(json.loads(line))

    #     print(f"Loaded {len(dataset)} instances from {file_path}")
    #     print(f"Sample instance: {dataset[0]}")  # Print a sample instance to check the structure

    #     # Prepare instances from the dataset
    #     instances = []
    #     i = 0
    #     for instance in dataset:
    #         question = instance['question']
    #         answer = instance['answer']

    #         # Remove calculator annotations (<<...>>)
    #         clean_answer = re.sub(r'<<.*?>>', '', answer)

    #         # Extract the final numeric answer after '####'
    #         match = re.search(r'####\s*([\d.,]+)', clean_answer)
    #         if match:
    #             final_answer = match.group(1).strip()
    #         else:
    #             final_answer = None
    #         if i == 0:
    #             print(f"===== final_answer: {final_answer}")
    #         # Only append instances where the final answer could be extracted
    #         if final_answer:
    #             # Emphasize the importance of the final answer in the prompt
    #             # prompt = f"Question: {question}\nPlease solve the problem step by step and provide the final numeric answer only at the end."
    #             prompt = (f"Question: {question}\n"
    #                   f"Solve the problem step by step. After solving, clearly state the final numeric answer "
    #                   f"at the end. The numeric answer should be preceded by the '####' symbol.\n")

    #             instances.append({
    #                 'query': prompt,
    #                 'response': clean_answer,  # Use the cleaned answer with calculator annotations removed
    #                 'final_answer': final_answer  # Store the final numeric answer
    #             })
    #         if i == 0:
    #             print(f"===== instances: {instances}")
    #         i += 1
    #     # Sample instances according to the sampling strategy
    #     instances = self._sampling_dataset(instances, sampling_strategy, max_num_instances)

    #     sample_template = {"Task": "gsm8k", "Dataset": dataset_name, "Samples": [], "subset": subset}

    #     for idx, instance in enumerate(instances):
    #         example = sample_template.copy()
    #         instruction = self._get_instruction('gsm8k')
    #         # instruction += f"\n{instance['query']}\nAnswer:"
    #         # instruction += (f"\n{instance['query']}\nAnswer:\n"
    #         #             f"Please state the final numeric result at the end, preceded by '####'.")
    #         instruction += (f"\n{instance['query']}\n"
    #             "Solve the problem step-by-step. Once solved, please provide the final numeric result, "
    #             "and make sure the result is preceded by '####'.\nAnswer:")
    #         # Use the cleaned answer and final numeric answer for labels
    #         label = instance['response']
    #         ground_truth = instance['final_answer']
    #         label += f"\nFinal answer: #### {ground_truth}"
    #         example["Instance"] = {
    #             "id": str(idx),
    #             "sentence": instance['query'],
    #             "label": label,
    #             "ground_truth": label,  # The final numeric answer is stored in 'ground_truth'
    #             # "instruction": instruction
    #             "instruction": instruction
    #         }
    #         if idx == 0:
    #             print(f"===== Example: {example['Instance']}")
    #         yield example
    

    def _generate_examples(self, path=None, task_config=None, max_num_instances_per_task=None, subset=None):
        """Yields examples."""
        logger.info(f"Generating tasks from = {path}")
        print(f"========= Generating tasks from path = {path}")
        print(f"========= Generating tasks from task_config = {task_config}")
        for task in task_config:
            if task == "SC":
                load_func = self.load_SC_dataset
            elif task == 'TC':
                load_func = self.load_TC_dataset
            elif task == 'NLI':
                load_func = self.load_NLI_dataset
            elif task == 'QQP':
                load_func = self.load_QQP_dataset
            elif task == 'BoolQA':
                load_func = self.load_BoolQA_dataset
            elif task == 'COPA':
                load_func = self.load_COPA_dataset
            elif task == 'MultiRC':
                load_func = self.load_MultiRC_dataset
            elif task == 'WiC':
                load_func = self.load_WiC_dataset
            elif task == 'MetaMathQA':
                load_func = self.load_MetaMathQA_dataset
            elif task == 'gsm8k':
                load_func = self.load_gsm8k_dataset
            elif task == 'MATH':
                load_func = self.load_MATH_dataset
            else:
                raise ValueError("Unsupport {} task, plz check {} task config!".format(task, subset))

            print(f"========= Loading task: {task} from task_config: {task_config}")
            
            # # load dataset
            # for dataset in task_config[task]:
            #     ds_name = dataset["dataset name"]
            #     print(f"========= Loading dataset ds_name: {ds_name} for task: {task}")
            #     sampling_strategy = dataset.get("sampling strategy", "random")
            #     ds_path = os.path.join(path, task, ds_name, subset + '.json')
            #     print(f"========= Loading dataset from subset: {subset}")
            #     print(f"========= Loading dataset from ds_path: {ds_path}")
            #     labels_path = os.path.join(path, task, ds_name, 'labels.json')
            #     print(f"========= Loading labels from labels_path: {labels_path}")
            #     assert os.path.exists(ds_path)
            #     # assert os.path.exists(labels_path)

            #     idx = -1
            #     instances = []
            #     for sample in load_func(ds_path, labels_path, ds_name, sampling_strategy, max_num_instances_per_task,
            #                             subset):
            #         idx += 1
            #         instances.append(sample)
            #         yield f"{task}##{ds_path}##{idx}", sample
            
            
            ##########################################################################################
            ##########################################################################################
            ##########################################################################################
            # if task == 'gsm8k':        
            #     for dataset in task_config[task]:
            #         ds_name = dataset["dataset name"]
            #         if ds_name == "gsm8k":
            #             # print(f"========= Loading dataset ds_name: {ds_name} for task: {task}")
            #             sampling_strategy = dataset.get("sampling strategy", "random")
            #             ds_path = os.path.join(path, task, ds_name)
            #             # print(f"========= Loading dataset from ds_path: {ds_path}")
            #             assert os.path.exists(ds_path)
            #             idx = -1
            #             instances = []
            #             for sample in load_func(ds_path, ds_name, sampling_strategy, max_num_instances_per_task,
            #                                     subset):
            #                 idx += 1
            #                 instances.append(sample)
            #                 yield f"{task}##{ds_path}##{idx}", sample
            #         elif ds_name == "MATH":
                        
            #             # print(f"========= Loading dataset ds_name: {ds_name} for task: {task}")
            #             sampling_strategy = dataset.get("sampling strategy", "random")
            #             ds_path = os.path.join(path, task, ds_name)
            #             # ds_path = os.path.join("math_data/MATH", ds_name, ds_name)
            #             # print(f"========= Loading dataset from ds_path: {ds_path}")
            #             assert os.path.exists(ds_path)

            #             idx = -1
            #             instances = []
            #             for sample in self.load_MATH_dataset(ds_path, ds_name, sampling_strategy, max_num_instances_per_task,
            #                                     subset):
            #                 idx += 1
            #                 instances.append(sample)
            #                 yield f"{task}##{ds_path}##{idx}", sample

            # elif task == 'MATH':
            #     for dataset in task_config[task]:
            #         ds_name = dataset["dataset name"]
            #         if ds_name == "MATH":
            #             # print(f"========= Loading dataset ds_name: {ds_name} for task: {task}")
            #             sampling_strategy = dataset.get("sampling strategy", "random")
            #             ds_path = os.path.join(path, task, ds_name, subset)
            #             # print(f"========= Loading dataset from subset: {subset}")
            #             # print(f"========= Loading dataset from ds_path: {ds_path}")
            #             assert os.path.exists(ds_path)

            #             idx = -1
            #             instances = []
            #             for sample in load_func(ds_path, ds_name, sampling_strategy, max_num_instances_per_task,
            #                                     subset):
            #                 idx += 1
            #                 instances.append(sample)
            #                 yield f"{task}##{ds_path}##{idx}", sample
            #         elif ds_name == "gsm8k":
            #             # print(f"========= Loading dataset ds_name: {ds_name} for task: {task}")
            #             sampling_strategy = dataset.get("sampling strategy", "random")
            #             ds_path = os.path.join(path, task, ds_name, subset)
            #             # print(f"========= Loading dataset from subset: {subset}")
            #             # print(f"========= Loading dataset from ds_path: {ds_path}")
            #             assert os.path.exists(ds_path)

            #             idx = -1
            #             instances = []
            #             for sample in self.load_gsm8k_dataset(ds_path, ds_name, sampling_strategy, max_num_instances_per_task,
            #                                     subset):
            #                 idx += 1
            #                 instances.append(sample)
            #                 yield f"{task}##{ds_path}##{idx}", sample
            ##########################################################################################
            ##########################################################################################
            ##########################################################################################    
            if task == 'gsm8k':        
                for dataset in task_config[task]:
                    ds_name = dataset["dataset name"]
                    # print(f"========= Loading dataset ds_name: {ds_name} for task: {task}")
                    sampling_strategy = dataset.get("sampling strategy", "random")
                    ds_path = os.path.join(path, task, ds_name)
                    # print(f"========= Loading dataset from ds_path: {ds_path}")
                    assert os.path.exists(ds_path)
                    idx = -1
                    instances = []
                    # for socratic in [False]:
                    for sample in load_func(ds_path, ds_name, sampling_strategy, max_num_instances_per_task,
                                            subset):
                        idx += 1
                        instances.append(sample)
                        yield f"{task}##{ds_path}##{idx}", sample
                    

            elif task == 'MATH':
                for dataset in task_config[task]:
                    ds_name = dataset["dataset name"]
                    # print(f"========= Loading dataset ds_name: {ds_name} for task: {task}")
                    sampling_strategy = dataset.get("sampling strategy", "random")
                    ds_path = os.path.join(path, task, ds_name, subset)
                    print(f"========= Loading dataset from subset: {subset}")
                    print(f"========= Loading dataset from ds_path: {ds_path}")
                    assert os.path.exists(ds_path)

                    idx = -1
                    instances = []
                    for sample in load_func(ds_path, ds_name, sampling_strategy, max_num_instances_per_task,
                                            subset):
                        idx += 1
                        instances.append(sample)
                        yield f"{task}##{ds_path}##{idx}", sample
                         
            elif task == 'MetaMathQA':
                for dataset in task_config[task]:
                    ds_name = dataset["dataset name"]
                    print(f"========= Loading dataset ds_name: {ds_name} for task: {task}")
                    sampling_strategy = dataset.get("sampling strategy", "random")
                    ds_path = os.path.join(path, task, ds_name, subset)
                    print(f"========= Loading dataset from subset: {subset}")
                    print(f"========= Loading dataset from ds_path: {ds_path}")
                    assert os.path.exists(ds_path)

                    idx = -1
                    instances = []
                    for sample in load_func(ds_path, ds_name, sampling_strategy, max_num_instances_per_task,
                                            subset):
                        idx += 1
                        instances.append(sample)
                        yield f"{task}##{ds_path}##{idx}", sample
            else:
                for dataset in task_config[task]:
                    ds_name = dataset["dataset name"]
                    # print(f"========= Loading dataset ds_name: {ds_name} for task: {task}")
                    sampling_strategy = dataset.get("sampling strategy", "random")
                    ds_path = os.path.join(path, task, ds_name, subset + '.json')
                    # print(f"========= Loading dataset from subset: {subset}")
                    # print(f"========= Loading dataset from ds_path: {ds_path}")
                    labels_path = os.path.join(path, task, ds_name, 'labels.json')
                    # print(f"========= Loading labels from labels_path: {labels_path}")
                    assert os.path.exists(ds_path)
                    # assert os.path.exists(labels_path)

                    idx = -1
                    instances = []
                    for sample in load_func(ds_path, labels_path, ds_name, sampling_strategy, max_num_instances_per_task,
                                            subset):
                        idx += 1
                        instances.append(sample)
                        yield f"{task}##{ds_path}##{idx}", sample