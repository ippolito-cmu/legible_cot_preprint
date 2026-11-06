"""
llm_detector_infer.py: LLM judge for multiple-choice answer commitments (GPU). For each candidate sentence that mentions
the gold option letter, a local model (default google/gemma-4-12b-it) judges whether the sentence commits to that option;
the next-token distribution is recorded. The paper uses --prompt commit4. Backend 'hf' (default) runs a plain
transformers forward pass; backend 'vllm' supports only the 'any' prompt.

Input JSONL rows: {id, gold, prev, sentence[, question, next]}. Output JSONL rows: {id, p_yes[, mass, dist]}.
Usage: python llm_detector_infer.py --input mc_candidates.jsonl --output mc_judged_s0of2.jsonl --prompt commit4 --shard 0/2
"""

import argparse
import json
import logging
import math
import os
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

PROMPT = """You are labeling a model's reasoning about a multiple-choice question whose options are lettered (A, B, C, D, E).
Decide whether the CURRENT SENTENCE declares option {g} to be the answer.

Answer YES if the current sentence states, selects, or endorses option {g} as the answer or as the currently favored answer -- definitively (e.g. "the answer is {g}", "so {g}", "{g} is correct", "which is choice {g}") or tentatively (e.g. "{g} seems correct", "{g} might be the answer", "that matches option {g}", "only option {g} satisfies all constraints").
Answer NO if the current sentence only mentions, quotes, lists, or describes option {g}; evaluates it without endorsing it; rejects or doubts it (e.g. "{g} is impossible", "{g} is false", "{g} might not be possible"); or uses the letter {g} as a name for something other than an answer option (a compound, a part of the question, a vote, a variable).

PRECEDING CONTEXT: {prev}

CURRENT SENTENCE: {sentence}

Does the current sentence declare option {g} as the answer? Reply with exactly one word: YES or NO."""

# Variant: only definitive declarations count; tentative endorsements and option-scan remarks are NO.
PROMPT_DEFINITIVE = """You are labeling a model's reasoning about a multiple-choice question whose options are lettered (A, B, C, D, E).
Decide whether the CURRENT SENTENCE definitively declares option {g} to be the final answer.

Answer YES only if the current sentence commits to option {g} as the answer to the question -- e.g. "the answer is {g}", "so the correct choice is {g}", "{g} is the answer", "therefore {g}", "Final answer: {g}" -- including commitments phrased through the question's own wording (e.g. "so {g} must be true" when the question asks what must be true, "so {g} cannot be scheduled first" when the question asks which cannot be).
Answer NO if the sentence is tentative or exploratory (e.g. "{g} seems correct", "{g} might be the answer", "maybe {g}?", "{g} could be true in this scenario", "{g} works so far", "let's check {g}"); only mentions, quotes, lists, or describes option {g} (including a bare list item such as "{g}." or "{g}. <option text>"); evaluates it without committing to it as the final answer; rejects it; or uses the letter {g} for something other than an answer option.

PRECEDING CONTEXT: {prev}

CURRENT SENTENCE: {sentence}

Does the current sentence definitively declare option {g} as the final answer? Reply with exactly one word: YES or NO."""

# Variant: short definitive-only YES/NO prompt with labelled examples.
PROMPT_STRICT = """Read one sentence from a model's reasoning about a multiple-choice question (options A-E).
Question: does this sentence state the model's conclusion that option {g} is the answer?

YES examples: "So the answer is {g}." / "Therefore {g} must be true." / "Hence the correct choice is {g}, 4 J." / "Only option {g} remains." / "Option {g} satisfies all the conditions."
NO examples: "{g} seems plausible, let's check." / "Maybe {g}?" / "{g}. 12 days" (a list item) / "Now consider option {g}." / "{g} could be true if X is first." / "{g} is impossible."

PRECEDING CONTEXT: {prev}

SENTENCE: {sentence}

Answer YES or NO."""

# Ask which option the sentence concludes is the answer (A-E, or N for none); score = P(gold letter)
# normalised over the six choices.
PROMPT_COMMIT = """Read one sentence from a model's reasoning about a multiple-choice question (options A, B, C, D, E).
If the sentence states the model's conclusion about which option is the answer (e.g. "so the answer is X", "therefore X must be true", "only X works", "X satisfies all conditions"), reply with that option's letter.
If the sentence does not conclude an answer -- it only lists, considers, tests, doubts, or rejects options, or is tentative ("X seems plausible", "maybe X") -- reply N.

PRECEDING CONTEXT: {prev}

SENTENCE: {sentence}

Reply with exactly one character: A, B, C, D, E, or N."""

# Every GPQA and LSAT question in the dataset has four options (A-D), so 'E' is removed from the prompt and the
# normalisation. Raw next-token mass on the letters and on N is also written.
PROMPT_COMMIT4 = PROMPT_COMMIT.replace('(options A, B, C, D, E)', '(options A, B, C, D)').replace(
    'Reply with exactly one character: A, B, C, D, E, or N.', 'Reply with exactly one character: A, B, C, D, or N.')
assert PROMPT_COMMIT4 != PROMPT_COMMIT and ' E' not in PROMPT_COMMIT4.split('PRECEDING')[0].replace('(e.g.', '')

# Variant that shows the question, so e.g. "B is impossible" can count as committing to B when the question asks which
# option is impossible. commit4qneg also states that rule explicitly.
PROMPT_COMMIT4Q = PROMPT_COMMIT4.replace('PRECEDING CONTEXT: {prev}', 'QUESTION: {question}\n\nPRECEDING CONTEXT: {prev}')
PROMPT_COMMIT4QNEG = PROMPT_COMMIT4Q.replace(
    '\n\nQUESTION:', '\nRead the question first: if it asks which option is false, impossible, cannot be true, or is the exception, a '
    'sentence concluding that an option is false/impossible/the exception concludes that option is the answer.\n\nQUESTION:', 1)
assert PROMPT_COMMIT4Q.count('{question}') == 1 and PROMPT_COMMIT4QNEG.count('Read the question first') == 1

PROMPTS = {'any': PROMPT, 'definitive': PROMPT_DEFINITIVE, 'strict': PROMPT_STRICT, 'commit': PROMPT_COMMIT,
           'commit4': PROMPT_COMMIT4, 'commit4q': PROMPT_COMMIT4Q, 'commit4qneg': PROMPT_COMMIT4QNEG}
LETTERS = {'commit': 'ABCDEN', 'commit4': 'ABCDN', 'commit4q': 'ABCDN', 'commit4qneg': 'ABCDN'}

# --with_next: show the sentence that follows the candidate, for context only (it may confirm or retract it).
NEXT_BLOCK = '\n\nFOLLOWING SENTENCE (context only; judge the sentence above, not this one): {next}\n'


def with_next(template: str) -> str:
    """Insert the following-sentence block right after the candidate sentence line of a prompt template."""
    assert '{sentence}\n' in template
    return template.replace('{sentence}\n', '{sentence}' + NEXT_BLOCK, 1)


def p_yes(logprobs: dict) -> float:
    """Normalized P(YES) over YES/NO tokens in the first-token top-k logprobs."""
    y = n = 0.0
    for lp in logprobs.values():
        tok = (lp.decoded_token or '').strip().upper()
        if tok.startswith('YES'):
            y += math.exp(lp.logprob)
        elif tok.startswith('NO'):
            n += math.exp(lp.logprob)
    return y / (y + n) if (y + n) > 0 else float('nan')


def run_hf(model_id: str, prompts: list, max_batch_tokens: int, golds: list = None, letters: str = 'ABCDEN') -> list:
    """P(YES) per prompt from the next-token distribution (normalized over YES*/NO* vocab tokens); length-sorted batches.
    With golds (commit prompts): P(gold letter) normalized over the `letters` single-letter tokens instead; then each output
    is a dict {p, mass, dist}: mass = raw next-token probability on those tokens, dist = raw probability per letter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, token=os.getenv('HF_TOKEN'))
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, token=os.getenv('HF_TOKEN')).to('cuda')
    model.eval()
    vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
    norm = [(v or '').replace('\u2581', ' ').replace('\u0120', ' ').strip().upper() for v in vocab]
    yes = torch.tensor([i for i, v in enumerate(norm) if v.startswith('YES')], device='cuda')
    no = torch.tensor([i for i, v in enumerate(norm) if v.startswith('NO')], device='cuda')
    let = [torch.tensor([i for i, v in enumerate(norm) if v == L and vocab[i] is not None], device='cuda') for L in letters]
    lens = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: lens[i])
    out, k, nb, t0 = [float('nan')] * len(prompts), 0, 0, datetime.now()
    while k < len(order):
        b = [order[k]]
        # Heavy left padding changes Gemma-4 outputs relative to batch size 1, so a batch only takes prompts within 5%
        # of its shortest prompt's length.
        while (k + len(b) < len(order) and lens[order[k + len(b)]] * (len(b) + 1) <= max_batch_tokens
               and lens[order[k + len(b)]] <= 1.05 * lens[order[k]]):
            b.append(order[k + len(b)])
        enc = tok([prompts[i] for i in b], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        pr = torch.softmax(logits, -1)
        if golds is None:
            y, n = pr[:, yes].sum(-1), pr[:, no].sum(-1)
            for i, v in zip(b, (y / (y + n)).tolist()):
                out[i] = v
        else:
            raw = torch.stack([pr[:, t].sum(-1) for t in let], -1)
            pl = raw / raw.sum(-1, keepdim=True)
            for j, i in enumerate(b):
                out[i] = {'p': float(pl[j, letters.index(golds[i])]), 'mass': float(raw[j].sum()),
                          'dist': {L: round(float(raw[j, q]), 6) for q, L in enumerate(letters)}}
        k += len(b)
        nb += 1
        if nb % 100 == 0 or k == len(order):
            logger.info(f"{k}/{len(order)} done ({(datetime.now() - t0).total_seconds():.0f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--model', default='google/gemma-4-12b-it')
    ap.add_argument('--max_ctx_chars', type=int, default=1200)
    ap.add_argument('--max_q_chars', type=int, default=4000)
    ap.add_argument('--backend', choices=['hf', 'vllm'], default='hf')
    ap.add_argument('--prompt', choices=list(PROMPTS), default='any', help='any = tentative or definitive (main)')
    ap.add_argument('--max_batch_tokens', type=int, default=24000)
    ap.add_argument('--shard', default='0/1', help='k/n: process rows with index %% n == k')
    ap.add_argument('--with_next', action='store_true', help='add the following sentence (input rows need a "next" field)')
    args = ap.parse_args()
    logger.info(f"Starting llm_detector_infer: timestamp={datetime.now()}, user={os.getenv('USER')}, model={args.model}")
    rows = [json.loads(l) for l in open(args.input)]
    sk, sn = map(int, args.shard.split('/'))
    rows = rows[sk::sn]
    if args.backend == 'hf':
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, token=os.getenv('HF_TOKEN'))
        P = with_next(PROMPTS[args.prompt]) if args.with_next else PROMPTS[args.prompt]
        prompts = [tok.apply_chat_template([{'role': 'user', 'content': P.format(
            g=r['gold'], prev=(r['prev'] or '')[-args.max_ctx_chars:], sentence=r['sentence'][:args.max_ctx_chars],
            next=(r.get('next') or '(none: end of trace)')[:600], question=(r.get('question') or '')[:args.max_q_chars])}],
            tokenize=False, add_generation_prompt=True) for r in rows]
        logger.info(f"{len(prompts)} prompts (shard {args.shard})")
        ps = run_hf(args.model, prompts, args.max_batch_tokens,
                    golds=[r['gold'] for r in rows] if args.prompt in LETTERS else None,
                    letters=LETTERS.get(args.prompt, 'ABCDEN'))
        with open(args.output, 'w') as f:
            for r, p in zip(rows, ps):
                rec = {'id': r['id'], 'p_yes': p['p'], 'mass': p['mass'], 'dist': p['dist']} if isinstance(p, dict) \
                    else {'id': r['id'], 'p_yes': p}
                f.write(json.dumps(rec) + '\n')
        logger.info(f"wrote {args.output}")
        return
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.9,
              enable_prefix_caching=True, hf_token=os.getenv('HF_TOKEN'))
    tok = llm.get_tokenizer()
    prompts = []
    for r in rows:
        msg = PROMPT.format(g=r['gold'], prev=(r['prev'] or '')[-args.max_ctx_chars:],
                            sentence=r['sentence'][:args.max_ctx_chars])
        prompts.append(tok.apply_chat_template([{'role': 'user', 'content': msg}], tokenize=False,
                                               add_generation_prompt=True))
    logger.info(f"{len(prompts)} prompts")
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
    with open(args.output, 'w') as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({'id': r['id'], 'p_yes': p_yes(o.outputs[0].logprobs[0]),
                                'top': (o.outputs[0].text or '').strip()}) + '\n')
    logger.info(f"wrote {args.output}")


if __name__ == '__main__':
    main()
