
def load_dataset(dataset_name: str):
    """Load the evaluation split of a supported dataset (MATH is read from ./math_consolidated_test)."""
    import datasets
    if dataset_name == 'math':
        dataset = datasets.load_from_disk("math_consolidated_test")
    elif dataset_name == 'gpqa':
        dataset = datasets.load_dataset("Idavidrein/gpqa", "gpqa_main", split="train")
    elif dataset_name == 'connections':
        dataset = datasets.load_dataset("tm21cy/NYT-Connections", split="train")
    elif dataset_name == 'barexam_qa':
        dataset = datasets.load_dataset("reglab/barexam_qa", name="qa", split='train')
    elif dataset_name == 'lsat':
        dataset = datasets.load_dataset("tasksource/lsat-ar", split='train')
    else:
        raise NotImplementedError(f"Dataset {dataset_name} not supported.")
    return dataset


def get_question_answer(dataset_name, item):
    """Return (question prompt, ground-truth answer) for one dataset item. GPQA choices are shuffled on each call."""
    from src.utils import math_parser
    from src.utils.prompts import format_mcq
    import random
    if dataset_name == 'math':
        return item['problem'], math_parser.extract_answer(item['solution'])

    elif dataset_name == 'gpqa':
        question = item['Question']
        choices = [
            item["Correct Answer"],
            item["Incorrect Answer 1"],
            item["Incorrect Answer 2"],
            item["Incorrect Answer 3"],
        ]
        random.shuffle(choices)
        # ground truth letter (after shuffle)
        correct_letter = "ABCD"[choices.index(item["Correct Answer"])]
        answer = correct_letter
        return f"{format_mcq(question, choices)}", answer

    elif dataset_name == 'barexam_qa':
        question = """\
        {prompt}
        {question}
        """.format(
            prompt = item['prompt'],
            question = item['question']
        )
        choices = [
            item["choice_a"],
            item["choice_b"],
            item["choice_c"],
            item["choice_d"],
        ]
        answer = item['answer'].upper()
        return f"{format_mcq(question, choices)}", answer
    elif dataset_name == 'lsat':
        number_to_letter = {
            '0': 'A',
            '1': 'B',
            '2': 'C',
            '3': 'D',
            '4': 'E'
        }
        question = """\
        {context}
        {question}
        """.format(
            context = item['context'],
            question = item['question']
        )
        choices = item['answers']
        answer = number_to_letter[str(item['label'])]
        return f"{format_mcq(question, choices)}", answer
    elif dataset_name == 'connections':
        question = f"Today's list of words: {item['words']}"
        answer = {
            item['answerDescription']: item['words']
            for item in item['answers']
        }
        return question, answer

    else:
        raise NotImplementedError(f"Dataset {dataset_name} not supported.")
