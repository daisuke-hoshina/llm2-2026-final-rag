# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: A100
#     runtime_attributes:
#       runtime_version: '2026.07'
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: accelerator,colab
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 回答 LLM の追加学習: LoRA で学習し、マージして Hugging Face に置く
#
# 計画は repo の `sft-plan.md`。`sft_data` ノートが作った学習データで Qwen3.5-0.8B を LoRA 学習し、
# 差分を**元の safetensors に直接足し込んで**保存する（重みの名前・形・config が元と同一。ルール 6.1）。
# `FULL_RANK = True` のときは LoRA を使わず、LoRA を付けていたのと同じ線形層の重みを全部の値で学習し、
# 学習した重みを元の safetensors の同じ名前の重みと入れ替える（ほかの重み・構造・config は元のまま）。
#
# ## 使い方
#
# 1. ランタイムのタイプ: **A100（なければ L4）**、ランタイムのバージョン **2026.07**
# 2. Colab のシークレットに `HF_TOKEN`（書き込み権限）があること
# 3. **Ctrl+F9**。初回はインストール後に自動で再起動する → **もう一度 Ctrl+F9**
# 4. 最後のセルに `SFT_TRAIN DONE` と、提出用ノートに書く `model` / `revision` が出たら終わり。
#    途中で切れても、もう一度 Ctrl+F9 すれば Drive のチェックポイントから続ける
#    （`FULL_RANK = True` は途中保存が約 5 GB なのでランタイムのディスクに置く。ランタイムが切れたら最初から）
#
# ## ルール上の注意
#
# - 学習はすべてこの Colab 上で行う（ルール 6.4）
# - 最終モデルの構造は元と同一（LoRA は学習中だけ。最後に差分を足し込む）。config・chat template は変えない
# - HF のリポジトリは非公開で作る。11/30 17:00 までに置き、それ以降は更新しない

# %%
# [sft0.1 setup]
import glob
import importlib.metadata as md
import json
import math
import os
import random
import re
import shutil
import time
import unicodedata
import urllib.request
from collections import Counter

from google.colab import drive, userdata
from IPython.utils.capture import capture_output

os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error")
drive.mount("/content/drive", force_remount=False)

BASELINE_NOTEBOOK = (
    "/content/drive/MyDrive/Colab Notebooks/松尾研究室 LLM 2026/応用/Copy of rag_baseline.ipynb"
)


def load_steps(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    steps = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        first = src.lstrip().split("\n", 1)[0]
        if first.startswith("# [step"):
            steps[first[3:].split("]", 1)[0].split()[0]] = src
    return steps


def installed(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("bf16 が使える GPU が無い。ランタイムのタイプで A100 か L4 を選ぶこと")
if not (torch.version.cuda or "").startswith("12"):
    raise RuntimeError("ランタイムのバージョンを 2026.07 にすること")
print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

PEFT_VERSION = "0.21.2"  # 0.17.1 は transformers 5 で消えた HybridCache を import して落ちる
if (
    (installed("vllm") or "").startswith("0.26.0")
    and installed("peft") == PEFT_VERSION
    and not installed("torchao")
):
    print("インストール済み。続行する")
else:
    # 提出用ノートと同じ版（vLLM が引き込む transformers が Qwen3.5 に対応している）+ peft
    if not (installed("vllm") or "").startswith("0.26.0"):
        with capture_output() as cap:
            res = get_ipython().run_cell(load_steps(BASELINE_NOTEBOOK)["step0.1"])
        if not res.success or not (installed("vllm") or "").startswith("0.26.0"):
            print(cap.stdout[-3000:])
            raise RuntimeError("インストールに失敗した")
    # peft の依存は版の下限だけなので、vLLM が入れた transformers / torch は動かない
    get_ipython().system(f"pip install -q peft=={PEFT_VERSION} > /tmp/pip_peft.log 2>&1")
    # Colab に最初から入っている torchao 0.10 を、peft 0.21 は「古すぎる」として LoRA 作成時に落ちる。
    # この学習では量子化を使わないので削除する（学習ノートだけ。提出用ノートには関係しない）
    get_ipython().system("pip uninstall -y -q torchao > /tmp/pip_torchao.log 2>&1")
    if installed("peft") != PEFT_VERSION or installed("torchao"):
        print(open("/tmp/pip_peft.log").read()[-3000:])
        raise RuntimeError("peft のインストールに失敗した")
    # 線形注意の高速カーネル（無くても動くが遅い）。入らなくても続行する
    get_ipython().system("pip install -q flash-linear-attention > /tmp/pip_fla.log 2>&1")
    print("インストール完了。ランタイムを再起動する → 再起動後にもう一度 Ctrl+F9")
    os.kill(os.getpid(), 9)

print(
    "transformers",
    installed("transformers"),
    "/ peft",
    installed("peft"),
    "/ flash-linear-attention",
    installed("flash-linear-attention"),
)

# %% [markdown]
# ## 設定

# %%
# [sft1.1 config]
# sft_data ノートの SFT_DATA_ID（複数なら合わせて使う）。v1 の版は run008（257b8c83…、本番 0.43189）、
# v2 の版は run009（1e8597a3…、本番 0.40864。v1 より悪い）、v1+v3-yesno は run010（c9ac1166…、0.42193）で使用。
# v4 = v1 のデータのまま、資料の並びだけを問いごとにランダムにする（SHUFFLE_CONTEXTS）
# v1+v6-jemhop = v1 に JEMHopQA train（手元評価に使わない問い）を足す。v1+v5-awqa = v1 に auto-wiki-qa を足す。どちらも他の設定は v1 と同じ
# v1+v6-jemhop-r1 = 73a754fc（batch019）、v1+v5-awqa-r1 = cfd5a551（batch020、悪化）
# v1-clean1 = v1 のデータの根拠を「問いの元の記事のチャンク」に付け直す（RELABEL_SOURCE_TITLE）。他の設定は v1 と同じ
# v7 = v1 のデータのまま、資料の並びは検索のまま、根拠が 2 位以下の例を学習例の半分に増やす（RANK_BALANCE）。他の設定は v1 と同じ
SFT_DATA_IDS = ["v1"]
SMOKE = False  # True: 試運転（<SFT_DATA_ID>-smoke のデータで数ステップだけ。HF には -smoke で置く）
RUN_NAME = "fr1"  # 案 2（全部の値で学習）。学習の名前。設定を変えて学習し直すときは変える（v1 は r1、v7 は rb1）
# True: 学習例ごとに資料の並びをランダムにする（問いの q_id から決まる乱数なので再実行しても同じ）。
# v1 は根拠が 1 位の例がほとんどで、回答モデルが 1 位の資料に頼るようになった（JEMHopQA で正解が 1 位 0.66、
# 2〜3 位 0.39、4〜10 位 0.15）。根拠の位置を散らして、どの位置の資料も読むように学習させる
SHUFFLE_CONTEXTS = False
# 根拠が 2 位以下（gold_pos >= 1）の例が学習例に占める割合。None = 元のまま（v1）。
# 0.5（v7）: 学習例の数は変えずに、根拠が 2 位以下の例を複製して半分にし、1 位の例を間引く。並びは検索のまま
# （run013 = v4 は並びをランダムにして、1 位の資料を読む力が落ちた: 1 位 0.659→0.516、2〜3 位 0.391→0.500）。
# 検証の例は元の割合のまま
RANK_BALANCE = None  # fr1 は v1 と同じ（元のまま）。v7（rb1）は 0.5
# True: 根拠を「元の記事と同じタイトルで正解を含む、最上位の資料」に付け直し、そういう資料が無い例は除く。
# 元の記事名が分からない例（NIILC）も除く。analysis_v5: 「正解の語句を含む最上位の資料」を根拠にすると、
# 別の記事に偶然現れた語句を根拠にする例が多い（auto-wiki-qa で 76%）。v1 も同じ作り方
RELABEL_SOURCE_TITLE = False  # v7 は v1 と同じ（付け直さない）。clean1 は True
# 元の記事名を引く元データ（sft_data の SOURCES と同じ URL・コミット）
SQUAD_URLS = {
    "jsquad": [
        "https://raw.githubusercontent.com/yahoojapan/JGLUE/"
        "6f071c09316baae89c3d083a90985b4b1cb9968c/datasets/jsquad-v1.3/train-v1.3.json"
    ],
    "jaquad": [
        "https://raw.githubusercontent.com/SkelterLabsInc/JaQuAD/"
        f"23f5d72cc273c49b35e2d9efe0f51757aa1770bd/data/train/jaquad_train_{i:04d}.json"
        for i in range(30)
    ],
}

# プロンプトを作る answer_prompt() を読むノート（提出に使う版と同じ文面で学習する）
PROMPT_NOTEBOOK = BASELINE_NOTEBOOK

MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
HF_REPO_NAME = "qwen3.5-0.8b-rag-sft"  # 自分のアカウントの下に作る（非公開）

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
# 言語モデル部分の線形層（通常の注意・線形注意・MLP）。画像側と MTP には付けない
LORA_TARGET = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)"
)
# 案 2（2026-11-15 合意）: True = LoRA を使わず、LORA_TARGET の線形層（通常の注意・線形注意・MLP の射影）の重みを
# 全部の値で学習する。埋め込み・正規化・線形注意のほかの重み・画像側・MTP は動かさない（構造・重みの名前は元と同じ）。
# 変えるのは学習のやり方だけ（データ v1・検証の取り分け・1 エポック・実効バッチ 16 は r1 = 257b8c83 と同じ）。
# 学習率は全部の値を動かすときの標準 1e-5 にする（LoRA の 1e-4 のままでは壊れる）。
# 途中保存（重み + AdamW の状態で約 5 GB）は Drive ではなくランタイムのディスク（Drive は上書きのたびにごみ箱に溜まる）
FULL_RANK = True
LR = 1e-5 if FULL_RANK else 1e-4
WARMUP_RATIO, EPOCHS = 0.03, 1
GRAD_ACCUM = 16  # 1 問ずつ流して 16 問で 1 更新
MAX_LEN = 6144  # これより長い例は除く
N_VAL = 200  # 学習データから乱数で取り分けて損失を見る
EVAL_EVERY, SAVE_EVERY = 50, 25  # 更新ステップ単位
if FULL_RANK:
    SAVE_EVERY = 100  # 1 回の保存が約 5 GB
SEED = 0

if SMOKE:
    N_VAL, EVAL_EVERY, SAVE_EVERY, MAX_STEPS = 20, 10, 10, 20
    GRAD_ACCUM = 4
else:
    MAX_STEPS = None

DATA_NAMES = [d + ("-smoke" if SMOKE else "") for d in SFT_DATA_IDS]
TAG = f"{'+'.join(DATA_NAMES)}-{RUN_NAME}"
WORK_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_work"
DATA_DIRS = [f"{WORK_DIR}/sft/{d}" for d in DATA_NAMES]
CKPT_DIR = f"{WORK_DIR}/sft/train/{TAG}"  # ログ・結果（小さい）。途中保存は STATE_DIR
STATE_DIR = f"/content/sft_state/{TAG}" if FULL_RANK else CKPT_DIR
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(STATE_DIR, exist_ok=True)
print("学習:", TAG, "/ データ:", DATA_DIRS, "/ チェックポイント:", CKPT_DIR)

# %% [markdown]
# ## 学習例を作る
#
# 入力 = 提出用ノートの `answer_prompt(question, contexts)` を chat template に通したもの
# （user 1 発話、`enable_thinking=False`。vLLM の `llm.chat` が作るものと同じ）。
# 出力 = `{"answer": ..., "chunk_id": ...}` の JSON と終端記号。損失は出力部分だけにかける。

# %%
# [sft2.1 examples]
from transformers import AutoTokenizer

_ns = {}
exec(
    load_steps(PROMPT_NOTEBOOK)["step7.1"], _ns
)  # answer_prompt と GENERATOR を読む（実行するのは定義だけ）
answer_prompt = _ns["answer_prompt"]
print("プロンプトの読み元:", PROMPT_NOTEBOOK)

tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
END = "<|im_end|>"
if END not in tok.get_vocab():
    raise RuntimeError(f"{END} が語彙に無い")

recs = []
for data_dir in DATA_DIRS:
    n0 = len(recs)
    for p in sorted(glob.glob(os.path.join(data_dir, "shard_*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            recs += [r for r in map(json.loads, f) if r["answer"] is not None]
    if len(recs) == n0:
        raise RuntimeError(f"{data_dir} に学習データが無い。sft_data ノートを先に実行すること")
    print(f"{data_dir}: {len(recs) - n0} 件")


def norm_match(s):  # sft_data と同じ（NFKC と空白の除去）
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


def squad_titles(sources):
    # JSQuAD / JaQuAD の問いの id → 元の記事名
    out = {}
    for src in sources:
        for url in SQUAD_URLS[src]:
            with urllib.request.urlopen(url) as resp:
                for art in json.load(resp)["data"]:
                    for para in art["paragraphs"]:
                        for qa in para["qas"]:
                            out[(src, str(qa["id"]))] = art["title"]
    return out


def relabel(r, title):
    # 元の記事と同じタイトルで正解を含む、最上位の資料を根拠にする。無ければ None
    if not title:
        return None
    t, a = norm_match(title), norm_match(r["answer"])
    for rank, c in enumerate(r["contexts"]):
        if norm_match(c["title"]) == t and a in norm_match(c["text"]):
            return dict(r, chunk_id=c["chunk_id"], gold_rank=rank, label_title=c["title"])
    return None


if RELABEL_SOURCE_TITLE:
    TITLES = squad_titles(sorted({r["source"] for r in recs} & set(SQUAD_URLS)))
    before = Counter(r["source"] for r in recs)
    kept, moved = [], 0
    for r in recs:
        if r["source"] == "jemhopqa" or r.get("yn_titles") or r.get("doc_title"):
            kept.append(
                r
            )  # 元から正解記事のタイトルで根拠を決めている問い（YES/NO・JEMHopQA）はそのまま
            continue
        title = r.get("src_title") or TITLES.get((r["source"], str(r["src_id"])))
        new = relabel(r, title)
        if new is not None:
            moved += new["chunk_id"] != r["chunk_id"]
            kept.append(new)
    after = Counter(r["source"] for r in kept)
    print("根拠の付け直し（元データ: 前 → 後）:", {s: f"{before[s]} → {after[s]}" for s in before})
    print(f"根拠の資料が変わった例: {moved} / 残った {len(kept)} / 除いた {len(recs) - len(kept)}")
    recs = kept


def build(r):
    contexts = list(r["contexts"])
    if SHUFFLE_CONTEXTS:
        random.Random(f"{SEED}:{r['q_id']}").shuffle(contexts)
    prompt = answer_prompt(r["question"], contexts)
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    target = json.dumps({"answer": r["answer"], "chunk_id": r["chunk_id"]}, ensure_ascii=False)
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    t_ids = tok(target + END, add_special_tokens=False)["input_ids"]
    pos = next(i for i, c in enumerate(contexts) if c["chunk_id"] == r["chunk_id"])
    return {"q_id": r["q_id"], "input_ids": p_ids + t_ids, "n_target": len(t_ids), "gold_pos": pos}


t0 = time.time()
EXAMPLES = [build(r) for r in recs]
lens = sorted(len(e["input_ids"]) for e in EXAMPLES)
n_long = sum(L > MAX_LEN for L in lens)
EXAMPLES = [e for e in EXAMPLES if len(e["input_ids"]) <= MAX_LEN]
rng = random.Random(SEED)
rng.shuffle(EXAMPLES)
VAL, TRAIN = EXAMPLES[:N_VAL], EXAMPLES[N_VAL:]
if SHUFFLE_CONTEXTS and RANK_BALANCE is not None:
    raise ValueError("RANK_BALANCE は資料の並びを検索のままにして使う（SHUFFLE_CONTEXTS = False）")
if RANK_BALANCE is not None:
    _low = [e for e in TRAIN if e["gold_pos"] >= 1]
    _top = [e for e in TRAIN if e["gold_pos"] == 0]
    _n_low = round(len(TRAIN) * RANK_BALANCE)
    if not _low or len(_top) < len(TRAIN) - _n_low:
        raise RuntimeError(
            f"根拠が 2 位以下の例 {len(_low)} / 1 位の例 {len(_top)} では割合 {RANK_BALANCE} にできない"
        )
    if _n_low > 4 * len(
        _low
    ):  # 同じ例を 5 回以上見せると覚え込みになるので止める（割合を下げるかデータを増やす）
        raise RuntimeError(
            f"根拠が 2 位以下の例が {len(_low)} しかなく、{_n_low / len(_low):.1f} 倍に複製することになる"
        )
    _rb = random.Random(f"{SEED}:rank_balance")
    _low_rep = []
    while (
        len(_low_rep) < _n_low
    ):  # 全例を 1 周ずつ（周ごとに順番を変えて）使い、足りない分だけ次の周から取る
        _cycle = list(_low)
        _rb.shuffle(_cycle)
        _low_rep += _cycle[: _n_low - len(_low_rep)]
    print(
        f"根拠の位置の割合を変える（RANK_BALANCE {RANK_BALANCE}）: 2 位以下 {len(_low)} → {_n_low}"
        f"（{_n_low / len(_low):.2f} 倍）/ 1 位 {len(_top)} → {len(TRAIN) - _n_low}"
    )
    TRAIN = _low_rep + _rb.sample(_top, len(TRAIN) - _n_low)
    _rb.shuffle(TRAIN)
print(
    f"学習例 {len(recs)} → 長すぎて除く {n_long} → 学習 {len(TRAIN)} / 検証 {len(VAL)}"
    f"（{time.time() - t0:.0f} s）"
)
print(
    "トークン長: 中央値",
    lens[len(lens) // 2],
    "/ 90%",
    lens[int(len(lens) * 0.9)],
    "/ 最大",
    lens[-1],
)
print(
    "入力の末尾（chat template の確認）:",
    repr(tok.decode(EXAMPLES[0]["input_ids"][-EXAMPLES[0]["n_target"] - 12 :])),
)

from collections import Counter

print(
    "資料の並びのランダム化:",
    SHUFFLE_CONTEXTS,
    "/ RANK_BALANCE:",
    RANK_BALANCE,
    "/ 学習例での根拠の位置（0 = 先頭）:",
    dict(sorted(Counter(e["gold_pos"] for e in TRAIN).items())),
)

steps_per_epoch = len(TRAIN) // GRAD_ACCUM
TOTAL_STEPS = MAX_STEPS or steps_per_epoch * EPOCHS
print("更新ステップ数:", TOTAL_STEPS)

# %% [markdown]
# ## モデルを読み込み、LoRA を付ける

# %%
# [sft3.1 model]
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForImageTextToText, get_cosine_schedule_with_warmup

torch.manual_seed(SEED)
DEV = "cuda"
base = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, revision=REVISION, dtype=torch.bfloat16
).to(DEV)
base.config.use_cache = False
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base.enable_input_require_grads()


def full_rank_names(named_params, pattern):
    # LoRA を付けていた層（peft と同じく、層の名前が pattern に完全一致）の重み。名前 = 層の名前 + ".weight"
    return [
        n
        for n, _ in named_params
        if n.endswith(".weight") and re.fullmatch(pattern, n[: -len(".weight")])
    ]


if FULL_RANK:
    model = base
    TRAIN_NAMES = full_rank_names(list(model.named_parameters()), LORA_TARGET)
    if not TRAIN_NAMES:
        raise RuntimeError("学習する重みが見つからない。LORA_TARGET と重みの名前を確認すること")
    _keep = set(TRAIN_NAMES)
    for n, p in model.named_parameters():
        p.requires_grad_(n in _keep)
        if n in _keep:
            p.data = p.data.float()  # 学習する重みは fp32 で持つ（計算は bf16 の autocast）
    _n_train = sum(p.numel() for n, p in model.named_parameters() if n in _keep)
    _n_all = sum(p.numel() for p in model.parameters())
    print(
        f"全部の値で学習する重み: {len(TRAIN_NAMES)} 個・{_n_train:,} 値（全体 {_n_all:,} の {_n_train / _n_all:.1%}）",
        "例:",
        TRAIN_NAMES[:3],
    )
else:
    lcfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET,
        bias="none",
    )
    model = get_peft_model(base, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # LoRA の重みは fp32 で持つ（計算は bf16 の autocast）
    model.print_trainable_parameters()
    LORA_MODULES = sorted(
        {n.split(".lora_A")[0] for n, _ in model.named_parameters() if ".lora_A." in n}
    )
    print("LoRA を付けた層:", len(LORA_MODULES), "例:", LORA_MODULES[:3])


def example_loss(e):
    # 出力部分だけの交差エントロピー。語彙が大きい（約 25 万）ので、末尾の位置だけロジットを作る
    ids = torch.tensor([e["input_ids"]], device=DEV)
    T = e["n_target"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, logits_to_keep=T + 1)
    logits = out.logits[0, :-1].float()
    return F.cross_entropy(logits, ids[0, -T:])


@torch.no_grad()
def val_loss(examples):
    model.eval()
    vals = [example_loss(e).item() for e in examples]
    model.train()
    return sum(vals) / len(vals)


# %% [markdown]
# ## 学習
#
# 1 問ずつ流し、`GRAD_ACCUM` 問ごとに更新する。`SAVE_EVERY` ステップごとに Drive へ保存し、
# 切れたらそこから続ける。

# %%
# [sft4.1 train]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, math.ceil(TOTAL_STEPS * WARMUP_RATIO), TOTAL_STEPS)
LOG_PATH = os.path.join(CKPT_DIR, "log.jsonl")
STATE_PATH = os.path.join(STATE_DIR, "state.pt")


def trained_state():
    # 学習している重みだけ（FULL_RANK: 名前 → 重み、LoRA: peft の state dict）
    if FULL_RANK:
        return {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
    return get_peft_model_state_dict(model)


step = 0
if os.path.isfile(STATE_PATH):
    st = torch.load(STATE_PATH, map_location=DEV, weights_only=False)
    if FULL_RANK:
        _params = dict(model.named_parameters())
        if set(st["lora"]) != {n for n, p in _params.items() if p.requires_grad}:
            raise RuntimeError("途中保存の重みの名前が今の設定と合わない")
        with torch.no_grad():
            for n, w in st["lora"].items():
                _params[n].copy_(w)
    else:
        set_peft_model_state_dict(model, st["lora"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    step = st["step"]
    print(f"チェックポイントから再開: step {step}")
else:
    v0 = val_loss(VAL)
    print(f"学習前の検証損失: {v0:.4f}")
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps({"step": 0, "val_loss": v0}) + "\n")


def save_state():
    tmp = STATE_PATH + ".tmp"
    torch.save(
        {
            "lora": trained_state(),  # FULL_RANK でも鍵の名前は "lora" のまま（中身は学習した重み）
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "step": step,
        },
        tmp,
    )
    os.replace(tmp, STATE_PATH)


model.train()
t0, run_loss, n_tok = time.time(), [], 0
while step < TOTAL_STEPS:
    batch = [TRAIN[(step * GRAD_ACCUM + i) % len(TRAIN)] for i in range(GRAD_ACCUM)]
    for e in batch:
        loss = example_loss(e) / GRAD_ACCUM
        loss.backward()
        run_loss.append(loss.item() * GRAD_ACCUM)
        n_tok += len(e["input_ids"])
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    rec = {
        "step": step,
        "train_loss": sum(run_loss[-GRAD_ACCUM:]) / GRAD_ACCUM,
        "lr": sched.get_last_lr()[0],
    }
    if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
        rec["val_loss"] = val_loss(VAL)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if step % SAVE_EVERY == 0 or step == TOTAL_STEPS:
        save_state()
    if step % 5 == 0 or "val_loss" in rec:
        el = time.time() - t0
        eta = el / max(1, len(run_loss)) * GRAD_ACCUM * (TOTAL_STEPS - step)
        print(
            f"step {step}/{TOTAL_STEPS} train {rec['train_loss']:.4f}"
            + (f" val {rec['val_loss']:.4f}" if "val_loss" in rec else "")
            + f" / {n_tok / el:.0f} tok/s / 残り約 {eta / 60:.0f} 分",
            flush=True,
        )
print("学習終了")

# %% [markdown]
# ## 元の重みに足し込んで保存する
#
# transformers の `save_pretrained` は使わない（MTP 層の重みなど、transformers が読まない重みが落ちて
# 構造が元と変わるため）。元の safetensors を読み、LoRA の差分 `B·A·(alpha/r)` を該当する重みに足して、
# 同じファイル名・同じ重みの名前・同じ dtype で書き出す。config・tokenizer・chat template は元のファイルをそのまま使う。

# %%
# [sft5.1 merge]
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE_DIR = snapshot_download(MODEL_ID, revision=REVISION, local_dir="/content/base_model")
OUT_DIR = f"/content/merged_{TAG}"
shutil.rmtree(OUT_DIR, ignore_errors=True)
os.makedirs(OUT_DIR)


def replace_weights(sd, new):
    # FULL_RANK: 元のファイルの重み sd のうち new と同じ名前のものを、学習した重み（元の dtype に戻す）と入れ替える
    n = 0
    for key, w_new in new.items():
        if key in sd:
            w = sd[key]
            if w.shape != w_new.shape:
                raise RuntimeError(f"{key} の形が合わない: {w.shape} vs {w_new.shape}")
            sd[key] = w_new.to(w.dtype).contiguous()
            n += 1
    return n


if FULL_RANK:
    # 名前は transformers の名前 = safetensors の名前（LoRA の足し込みと同じ対応）
    DELTAS = {n: p.detach().float().cpu() for n, p in model.named_parameters() if p.requires_grad}
else:
    lora_sd = {n: p.detach() for n, p in model.named_parameters() if ".lora_" in n}
    scale = LORA_ALPHA / LORA_R
    DELTAS = {}
    for mod in LORA_MODULES:
        A = lora_sd[f"{mod}.lora_A.default.weight"].float()
        B = lora_sd[f"{mod}.lora_B.default.weight"].float()
        key = mod.removeprefix("base_model.model.") + ".weight"
        DELTAS[key] = (B @ A) * scale

n_merged = 0
shards = sorted(glob.glob(os.path.join(BASE_DIR, "*.safetensors")))
for shard in shards:
    with safe_open(shard, "pt") as f:
        meta = f.metadata()
    sd = load_file(shard)
    if FULL_RANK:
        n_merged += replace_weights(sd, DELTAS)  # DELTAS = 学習した重みそのもの
    else:
        for key, delta in DELTAS.items():
            if key in sd:
                w = sd[key]
                if w.shape != delta.shape:
                    raise RuntimeError(f"{key} の形が合わない: {w.shape} vs {delta.shape}")
                sd[key] = (w.float() + delta.cpu()).to(w.dtype).contiguous()
                n_merged += 1
    save_file(sd, os.path.join(OUT_DIR, os.path.basename(shard)), metadata=meta)
if n_merged != len(DELTAS):
    raise RuntimeError(
        f"足し込めた重みが {n_merged} / {len(DELTAS)}。重みの名前の対応を確認すること"
    )

# 重み以外（config・tokenizer・chat template・index など）は元のファイルをそのままコピーする
for p in glob.glob(os.path.join(BASE_DIR, "*")):
    name = os.path.basename(p)
    if os.path.isfile(p) and not name.endswith(".safetensors") and name != "README.md":
        shutil.copy(p, os.path.join(OUT_DIR, name))

# 構造が元と同一か確かめる（重みの名前・形・dtype がすべて一致）
for shard in shards:
    out = os.path.join(OUT_DIR, os.path.basename(shard))
    with safe_open(shard, "pt") as a, safe_open(out, "pt") as b:
        if set(a.keys()) != set(b.keys()):
            raise RuntimeError("重みの名前の集合が元と違う")
        for k in a.keys():
            sa, sb = a.get_slice(k), b.get_slice(k)
            if sa.get_shape() != sb.get_shape() or sa.get_dtype() != sb.get_dtype():
                raise RuntimeError(f"{k} の形か dtype が元と違う")
print(
    f"{'入れ替えた' if FULL_RANK else '足し込んだ'}重み {n_merged} 個。重みの名前・形・dtype は元と一致"
)

# 足し込んだモデルを読み直し、LoRA 付きのモデルと検証損失がほぼ同じか確かめる
check = VAL[:20]
lora_val = val_loss(check)
opt = None
del model, base
torch.cuda.empty_cache()
model = AutoModelForImageTextToText.from_pretrained(OUT_DIR, dtype=torch.bfloat16).to(DEV)
merged_val = val_loss(check)
print(
    f"検証損失（20 問）: {'学習したまま' if FULL_RANK else 'LoRA 付き'} {lora_val:.4f} / 足し込み後 {merged_val:.4f}"
)
if abs(merged_val - lora_val) > 0.05 * max(1.0, lora_val):
    raise RuntimeError("足し込み後の損失がずれている。マージの手順を確認すること")

# %% [markdown]
# ## Hugging Face に置く

# %%
# [sft6.1 push]
from huggingface_hub import HfApi

api = HfApi(token=userdata.get("HF_TOKEN"))
user = api.whoami()["name"]
repo_id = f"{user}/{HF_REPO_NAME}" + ("-smoke" if SMOKE else "")

data_manifests = []
for data_dir in DATA_DIRS:
    with open(os.path.join(data_dir, "manifest.json"), encoding="utf-8") as f:
        data_manifests.append(json.load(f))
use_tydi = any("tydi_yesno" in m["sources"] for m in data_manifests)
use_awqa = any("awqa" in m["sources"] for m in data_manifests)
use_jemhop = any("jemhopqa" in m["sources"] for m in data_manifests)
if FULL_RANK:
    METHOD_TEXT = (
        "追加学習したモデル。注意・線形注意・MLP の射影の重みを全部の値で学習し（LoRA は使わない）、"
        "元の重みと入れ替えた。埋め込み・正規化などほかの重みは元のまま。"
    )
    METHOD_PARAMS = "全部の値で学習（対象は上記の線形層）"
else:
    METHOD_TEXT = "LoRA で追加学習し、差分を元の重みに足し込んだモデル。"
    METHOD_PARAMS = f"LoRA r={LORA_R}, alpha={LORA_ALPHA}"
readme = (
    f"""---
license: apache-2.0
base_model: {MODEL_ID}
---

# {repo_id.split("/")[1]}

`{MODEL_ID}`（revision `{REVISION}`）を{METHOD_TEXT}
構造・config・tokenizer・chat template は元のモデルと同一。
東大 松尾・岩澤研 LLM講座2 2026 最終課題（RAG コンペ）の開発モデル。

- 学習: `{TAG}`。{METHOD_PARAMS}, lr={LR}, 実効バッチ {GRAD_ACCUM}, 更新 {TOTAL_STEPS} ステップ
- 学習データ: 下記データセットの問いと正解に、配布 Wikipedia チャンクからの検索結果を付けて機械的に作成
  （正解文字列を含む最上位のチャンクを根拠とし、どのチャンクにも正解が無い問いは除外。
  YES/NO の問いは正解を「はい」「いいえ」とし、元の記事と同じタイトルの最上位のチャンクを根拠とした）。件数 {sum(m["labeled"] for m in data_manifests)}
- 資料の並び: {"学習例ごとにランダムに並べ替えた（根拠の位置を散らすため）" if SHUFFLE_CONTEXTS else "検索の順位どおり"}
- 根拠の位置の割合: {"根拠が 2 位以下の例を学習例の " + str(RANK_BALANCE) + " にした（複製と間引き。並びは検索のまま）" if RANK_BALANCE is not None else "元のまま"}
- 根拠の付け直し: {"根拠を問いの元の記事と同じタイトルで正解を含む最上位のチャンクに付け直し、無い例・元の記事が分からない例は除いた。学習例 " + str(len(recs)) if RELABEL_SOURCE_TITLE else "しない"}

## 使用データセットと帰属表示

- JSQuAD（JGLUE）: Yahoo Japan Corporation, https://github.com/yahoojapan/JGLUE ,
  CC BY-SA 4.0（https://creativecommons.org/licenses/by-sa/4.0/ ）。改変あり（上記の機械的な変換）
- JaQuAD: SkelterLabs, https://github.com/SkelterLabsInc/JaQuAD ,
  CC BY-SA 3.0（https://creativecommons.org/licenses/by-sa/3.0/ ）。改変あり（上記の機械的な変換）
- NIILC 質問応答データセット: 関根聡ほか, https://github.com/mynlp/niilc-qa ,
  CC BY-SA 4.0（https://creativecommons.org/licenses/by-sa/4.0/ ）。改変あり（上記の機械的な変換）
- 検索対象: 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）
"""
    + (
        """- TyDi QA（日本語・Primary Task）: Google Research, https://huggingface.co/datasets/google-research-datasets/tydiqa ,
  Apache-2.0。日本語の YES/NO の問いだけを抽出し、上記の機械的な変換をした
"""
        if use_tydi
        else ""
    )
    + (
        """- AutoWikiQA: cl-nagoya, https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa ,
  CC BY-SA 4.0（https://creativecommons.org/licenses/by-sa/4.0/ ）。答えが短く元の文章に現れる問いだけを抽出し、上記の機械的な変換をした
"""
        if use_awqa
        else ""
    )
    + (
        """- JEMHopQA: Ishii et al., https://github.com/aiishii/JEMHopQA ,
  CC BY-SA 4.0（https://creativecommons.org/licenses/by-sa/4.0/ ）。train の一部を抽出し、上記の機械的な変換をした
"""
        if use_jemhop
        else ""
    )
)
with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme)

api.create_repo(repo_id, private=True, exist_ok=True)
info = api.upload_folder(repo_id=repo_id, folder_path=OUT_DIR, commit_message=f"{TAG}")
sha = info.oid
result = {
    "tag": TAG,
    "repo_id": repo_id,
    "revision": sha,
    "lora_val_loss": lora_val,
    "merged_val_loss": merged_val,
    "total_steps": TOTAL_STEPS,
    "full_rank": FULL_RANK,
    "lr": LR,
}
with open(os.path.join(CKPT_DIR, "result.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"SFT_TRAIN DONE {repo_id}@{sha}")
print("提出用ノート・評価で使う値:")
print(f'    "model": "{repo_id}",')
print(f'    "revision": "{sha}",')
