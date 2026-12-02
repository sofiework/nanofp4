"""Build and freeze the 10 reference sequences for bench_kv_kl.py (spec: kv_quant_kl_plan.md).

  4 x code      : concatenated source files of installed packages (torch, transformers, triton, numpy)
  3 x long doc  : Project Gutenberg books
  3 x reasoning : ~1K-token prompt + continuation sampled once from Qwen3-32B NVFP4 weights + bf16 KV,
                  thinking mode, temperature 0.6

Each ref is saved as refs/<name>.json = {name, domain, source, prompt_len, token_ids, first_eos}; every
config in the benchmark reads the same token ids.

Steps (from the repo root):
  python benchmarks/kv_kl/make_refs.py fetch                       # login node: needs internet
  python benchmarks/kv_kl/make_refs.py natural   --model <ckpt>    # tokenizer only, no GPU
  python benchmarks/kv_kl/make_refs.py reasoning --model <ckpt>    # one GPU, nano-vllm engine
"""
import os, json, glob, argparse, importlib.util, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "refs_raw")
REFS = os.path.join(HERE, "refs")

CODE = [   # (name, package, subdir): every .py file under it, sorted, until seq_len tokens
    ("code_torch_nn", "torch", "nn/modules"),
    ("code_transformers_gen", "transformers", "generation"),
    ("code_triton_lang", "triton", "language"),
    ("code_numpy_lib", "numpy", "lib"),
]
BOOKS = [   # (name, Gutenberg id)
    ("doc_pride_and_prejudice", 1342),
    ("doc_moby_dick", 2701),
    ("doc_origin_of_species", 1228),
]

MATH_PROMPT = """Solve every problem below. Give a complete, rigorous solution for each one and state the final answer clearly.

1. Find the number of ordered triples (a, b, c) of positive integers such that a * b * c = 2^6 * 3^4 * 5^3 and gcd(a, b, c) = 1.
2. Let P(x) be a monic polynomial of degree 4 with real coefficients such that P(1) = 3, P(2) = 6, P(3) = 11 and P(4) = 18. Find P(5) + P(0).
3. A regular hexagon ABCDEF has side length 2. Point P is chosen uniformly at random inside the hexagon. Find the probability that P is closer to the center than to any of the six vertices.
4. Find all positive integers n such that n^2 + 3n + 7 divides n^4 + 5n^3 + 13n^2 + 21n + 30.
5. A sequence is defined by x_1 = 1, x_2 = 3, and x_{n+2} = 4 x_{n+1} - x_n for n >= 1. Prove that 3 x_n^2 - 2 is a perfect square for every n.
6. How many subsets of {1, 2, ..., 15} contain no two elements whose difference is 1 or 4?
7. In triangle ABC, AB = 13, BC = 14, CA = 15. The incircle touches BC at D. Let M be the midpoint of AD. Line BM meets CA at E. Find the ratio AE : EC.
8. Ten people sit around a round table. Each person flips a fair coin; everyone whose coin shows heads stands up. Find the probability that no two adjacent people are standing.
9. Find the smallest positive integer k such that the last four digits of 3^k are 0001.
10. Let f: R -> R satisfy f(x + y) + f(x - y) = 2 f(x) cos(y) for all real x, y. Determine all such f.
11. A 6 x 6 board is tiled by 18 dominoes. Prove that there is always a straight line, along the grid, that cuts the board into two pieces without cutting any domino.
12. Compute, as an exact fraction, the sum of 1 / (m n) over all ordered pairs of positive integers (m, n) with m + n <= 12 and gcd(m, n) = 1.
"""

LOGIC_PROMPT = """Solve the puzzles below carefully. For each one, reason step by step, check every constraint, and give the final answer.

Puzzle A. Seven researchers - Ada, Bram, Chen, Dara, Emil, Fay and Goran - each give exactly one talk at a workshop with seven consecutive slots numbered 1 to 7. Each talk is on a different topic: compilers, databases, graphics, kernels, networks, security, theory.
 1. Chen speaks before every researcher whose talk is on a systems topic (compilers, databases, kernels, networks).
 2. The kernels talk is immediately after the compilers talk.
 3. Ada speaks in an even slot, and her topic is not theory.
 4. Bram speaks exactly three slots after Fay.
 5. The security talk is in slot 1 or slot 7.
 6. Dara's talk is on graphics or networks, and Dara speaks after Emil.
 7. Goran does not speak in slots 1, 2 or 7.
 8. The theory talk is earlier than the databases talk, and both are earlier than the graphics talk.
 9. Emil's topic is neither compilers nor kernels.
 10. Fay does not speak about security.
 11. Exactly two talks are between the networks talk and the theory talk.
Questions: (a) Give the complete schedule (slot, speaker, topic). (b) Prove that it is the only schedule satisfying all constraints. (c) If constraint 11 is removed, how many schedules are possible? List them.

Puzzle B. On an island, every inhabitant is a knight (always tells the truth), a knave (always lies), or a spy (says anything). You meet five inhabitants P, Q, R, S, T and know there is exactly one spy among them.
 P says: "Q is a knave, and exactly two of us are knights."
 Q says: "R and S are of the same type."
 R says: "The spy is either P or T."
 S says: "Q is a knight or T is a knave."
 T says: "I am not the spy, and P is a knave."
Determine every assignment of types consistent with these statements and identify the spy if possible. Justify every case.

Puzzle C. A deck has 4 red and 4 blue cards, shuffled uniformly. Cards are turned over one at a time. Before any card is turned you may say "stop" exactly once; you win if the next card is red. You see every card as it is turned. Find a strategy that maximizes the probability of winning, prove that it is optimal, and compute that probability. Then generalize to r red and b blue cards.

Puzzle D. A robot starts at the origin of an infinite grid and makes 12 unit steps, each north, south, east or west, chosen uniformly at random. Find the probability that it ends at the origin, the probability that it never revisits a point, and the expected number of distinct points visited (an exact value or a rigorous computation procedure with the result).
"""

CODE_TASK = """Below is the source of a Python module. Study it carefully and then answer all of the following:
(1) For every public function, state its precondition, postcondition, and the invariant it maintains, and prove the invariant is preserved.
(2) Give the exact worst-case number of comparisons for each operation in terms of n, with a proof.
(3) Find every input on which the code behaves surprisingly (edge cases, stability, ordering of equal keys, mutation during iteration) and explain each one with a concrete example and its trace.
(4) Rewrite the four search/insert functions as one generic function parameterized by side and key, prove it is equivalent to each original, and analyze it.

```python
"""


def fetch():
    os.makedirs(RAW, exist_ok=True)
    for name, gid in BOOKS:
        path = os.path.join(RAW, f"{name}.txt")
        if not os.path.exists(path):
            # gutenberg.org answers 503 to scripted requests from PACE; the pglaf mirror serves the same file
            digits = "/".join(str(gid)[:-1])
            url = f"https://aleph.pglaf.org/{digits}/{gid}/{gid}-0.txt"
            print("fetch", url)
            urllib.request.urlretrieve(url, path)


def book_text(name):
    text = open(os.path.join(RAW, f"{name}.txt"), encoding="utf-8").read()
    start = text.find("*** START OF")
    return text[text.find("\n", start) + 1:] if start >= 0 else text


def package_files(pkg, subdir):
    root = os.path.dirname(importlib.util.find_spec(pkg).origin)
    return sorted(glob.glob(os.path.join(root, subdir, "**", "*.py"), recursive=True)), root


def save(name, domain, source, token_ids, prompt_len=0, first_eos=None):
    os.makedirs(REFS, exist_ok=True)
    json.dump(dict(name=name, domain=domain, source=source, prompt_len=prompt_len,
                   token_ids=token_ids, first_eos=first_eos), open(os.path.join(REFS, f"{name}.json"), "w"))
    print(f"  {name}: {len(token_ids)} tokens (prompt {prompt_len}){'' if first_eos is None else f', first eos at {first_eos}'}")


def natural(tok, seq_len):
    for name, pkg, subdir in CODE:
        files, root = package_files(pkg, subdir)
        ids = []
        for f in files:
            body = open(f, encoding="utf-8", errors="replace").read()
            ids += tok(f"# file: {pkg}/{os.path.relpath(f, root)}\n{body}\n", add_special_tokens=False)["input_ids"]
            if len(ids) >= seq_len:
                break
        assert len(ids) >= seq_len, f"{name}: only {len(ids)} tokens"
        save(name, "code", f"{pkg}/{subdir}", ids[:seq_len])
    for name, gid in BOOKS:
        ids = tok(book_text(name), add_special_tokens=False)["input_ids"]
        assert len(ids) >= seq_len, f"{name}: only {len(ids)} tokens"
        save(name, "doc", f"gutenberg:{gid}", ids[:seq_len])


def reasoning_prompts(tok, prompt_target=1024):
    # code task: stdlib bisect.py source lines until the chat prompt reaches ~prompt_target tokens
    src = open(importlib.util.find_spec("bisect").origin).read()
    lines = src.splitlines(keepends=True)
    chat = lambda text: tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=True)
    n = 1
    while n < len(lines) and len(tok(chat(CODE_TASK + "".join(lines[:n + 1]) + "```\n"))["input_ids"]) <= prompt_target:
        n += 1
    code_prompt = CODE_TASK + "".join(lines[:n]) + "```\n"
    return [("reason_math", MATH_PROMPT), ("reason_logic", LOGIC_PROMPT), ("reason_code", code_prompt)], chat


def reasoning(model, tok, seq_len, seed):
    import torch
    from nanovllm import LLM, SamplingParams
    prompts, chat = reasoning_prompts(tok)
    prompt_ids = [tok(chat(text), add_special_tokens=False)["input_ids"] for _, text in prompts]
    # NVFP4 weights + bf16 KV (no kv_quant_target): the reference config itself
    llm = LLM(model, weight_quant="nvfp4", weight_scale_fp8=True, enforce_eager=False,
              max_model_len=seq_len + 256, max_num_batched_tokens=2048, max_num_seqs=len(prompts))
    torch.manual_seed(seed)
    # ignore_eos: every trace must reach seq_len tokens; first_eos records where the model would have stopped
    params = [SamplingParams(temperature=0.6, max_tokens=seq_len - len(p), ignore_eos=True) for p in prompt_ids]
    outs = llm.generate(prompt_ids, params)
    for (name, _), p, o in zip(prompts, prompt_ids, outs):
        gen = o["token_ids"]
        eos = next((i for i, t in enumerate(gen) if t == tok.eos_token_id), None)
        save(name, "reasoning", f"sampled bf16-KV T=0.6 seed={seed}", (p + gen)[:seq_len], prompt_len=len(p),
             first_eos=None if eos is None else len(p) + eos)
    llm.exit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "natural", "reasoning"])
    ap.add_argument("--model")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.step == "fetch":
        return fetch()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.step == "natural":
        natural(tok, args.seq_len)
    else:
        reasoning(args.model, tok, args.seq_len, args.seed)


if __name__ == "__main__":
    main()
