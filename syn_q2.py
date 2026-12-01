# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: L4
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
# # 学習した書き手で、配布チャンクから 2 段の問いを作る（型を決め打ちしない問い）
#
# 2026-11-18（ユーザーと合意）: 機械的に作る 2 段の問い（syn_m2）は、たどり方 7 つ × 問う値 9 種類の型だけで、
# JEMHopQA の 2 段の問いで両方がこの型に近いのは 24%（an_rel）。答えはいつも 2 つ目の記事の先頭チャンク。
# ここでは、`qg_train` で学習した書き手（資料と答え → 問い）に問いを書かせ、機械的につないで 2 段の問いにする。
#
# 1. 組を選ぶ: 記事 X のチャンク A と、A の本文に名前が出てくる記事 Y（先頭チャンク以外の A も使う）
# 2. たどる側の問い: 書き手に A を渡し、答えを Y と指定して書かせる（「X を設計したのは誰ですか？」）。
#    語尾の規則で名詞句に直せる形だけ残す（「X を設計した人物」）
# 3. 問う側の問い: Y のチャンク B（先頭チャンクと、ほかのチャンク）から答えを機械的に選び、書き手に書かせる。
#    答え = B の本文にちょうど 1 回出てくる、ほかの記事名・年月日・単位つきの数
# 4. 往復の確かめ: 2・3 の問いを、チャンクと一緒に素の Qwen3.5-0.8B に解かせ、指定した答えと合うものだけ残す（s2 と同じ）
# 5. つなぐ: 3 の問いの中の「Y」を、2 の名詞句に置き換える（「X を設計した人物は何年に生まれましたか？」）
# 6. Y の記事名のハッシュで dev（2 割）と train に分けて Drive に保存する
#
# ## 線（結果を見る前に決めた）
#
# - 質: できた 2 段の問いを 20 問読み、2 段の問いとして正しいものが 15 問以上（最後のセルが例を出す）。届かなければ、この作り方は使わない
# - 数: 600 問以上。届かなければ、選ぶ組の数を増やして作り直すかを相談する
#
# ## q3（2026-11-20、ユーザーと合意）: 同じ作り方で、組を 3 倍にする
#
# q2 の問いで作った 219 組の学習（回答モデル q2wr）が本番で +41 刻みだったので、問いを増やして 2 周目の組を作る。
# 変えるのは設定だけ: 保存先 `q3`・乱数の種・組の数 20,000 → 60,000・数の線 600 → 1,800。
# 記事は約 4.9 万で、q2 の「A は 1 記事 1 チャンク」のままでは組が 3 万余りで頭打ちなので、同じ記事から A を 3 チャンクまで取る（`A_PER_X`）。
# q2 で問いになった (A のチャンク, 記事 Y) の組は選ばない（`PREV_SYN_IDS`）。一般的な記事名を除く決まり（`MAX_TITLE_FREQ`）は、
# A の候補の数に比例して大きくする（q2 と同じ厳しさ）。dev / train の分け方は q2 と同じ（Y の記事名のハッシュ）なので、q2 の dev の Y は q3 でも dev に入る。
#
# ## q4（2026-11-21、ユーザーの決定）: 答えの種類を足す
#
# いまの 3 種類（記事名・年月日・単位つきの数）に、新しい答えの種類を足す（`NEW_KINDS`）。どれも B の本文から機械的に取る:
# - 名前（作品）: 「」『』の中の文字列で、記事名でないもの（作品名・番組名・曲名・愛称など）。台詞・引用は形で除く（`quoted_names`）
# - 名前（人名）・名前（地名）・名前（固有名詞）: SudachiPy（提出用ノートの `[step0.1]` が入れる版・辞書）の品詞が固有名詞の語で、
#   記事名でないもの。続く固有名詞はつなぐ（`proper_nouns`）。SudachiPy の品詞には「組織」が無いので、組織・製品などは「固有名詞」にまとめる
# 新しい種類は、q2・q3 で問いになった (A, Y) の組でも使う（答えが違うので別の問い）。いまの 3 種類は q3 と同じく前の組では作らない。
# 答えは B ごとに、いまの種類 1 つ + 新しい種類 1 つ（前の組では新しい種類 1 つだけ）。dev / train の分け方は q2・q3 と同じ（Y の記事名のハッシュ）。
# 書き手は学習し直した版（qg_train の q2-t1 = af12ca1c、2026-11-21）。q3 までは q1-t1 = 6d364073 だった（`WRITER` の revision の 1 か所）。
# 時間の見込み（L4）: q3 と同じ組の数・答えの数なので約 2 時間（q3 は 118 分）。SudachiPy で B を分けるのは数分
#
# ## 使い方
#
# 1. ランタイムのタイプ: **L4（なければ T4）**、ランタイムのバージョン **2026.07**
# 2. Colab のシークレットに `HF_TOKEN`（書き手の非公開リポジトリを読む）
# 3. **Ctrl+F9**。初回はインストール後に自動で再起動する（「セッションがクラッシュしました」は予定どおり）→ **もう一度 Ctrl+F9**
# 4. 最後のセルに `SYN_Q2 DONE` が出たら終わり
#
# ## ルール上の注意
#
# - 合成データは「配布チャンクからの機械的作成、または Qwen3.5-0.8B とその派生モデルで生成したもの」に限られる。ここはその両方だけを使う
# - 書き手への入力は、配布チャンクと、そこから機械的に選んだ答えだけ（人が書いた問いや答えは入れない）
# - 手元評価に使う記事（JEMHopQA の手元評価 328 問の正解記事、syn s2 の dev / dev_rest）を含む問いは作らない
# - コンペの質問ファイルは読み込まない（提出用ノートの `[step2.1]` は実行しない。チャンクの取り出しはこのノートで行う）
# - データの処理はすべてこの Colab 上で行う（ルール 6.2）。実行するのは本人

# %%
# [q2_0.1 setup]
import glob
import hashlib
import importlib.metadata as md
import json
import os
import random
import re
import time
import unicodedata
from collections import Counter

from google.colab import drive, userdata
from IPython.utils.capture import capture_output

os.environ.update(
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TRANSFORMERS_VERBOSITY="error",
)

drive.mount("/content/drive", force_remount=False)

BASELINE_NOTEBOOK = (
    "/content/drive/MyDrive/Colab Notebooks/松尾研究室 LLM 2026/応用/Copy of rag_baseline.ipynb"
)


def find_baseline(path):
    if os.path.isfile(path):
        return path
    name = os.path.basename(path)
    hits = [
        h
        for depth in range(4)
        for h in glob.glob("/content/drive/MyDrive/" + "*/" * depth + glob.escape(name))
    ]
    if len(hits) != 1:
        raise FileNotFoundError(f"提出用ノート {name} が {len(hits)} 件見つかった: {hits}")
    return hits[0]


def load_steps(path):
    # セル1行目の "# [stepX.Y name]" をキーに、コードセルのソースを返す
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


def apply_overrides(src, overrides):
    # "NAME = ..." の1行代入を置き換える。該当行がちょうど1つでなければ止める
    for name, value in overrides.items():
        pattern = re.compile(rf"^{re.escape(name)} = .*$", re.M)
        hits = pattern.findall(src)
        if len(hits) != 1:
            raise ValueError(f"{name} の代入行が {len(hits)} 個ある（1個のみ対応）")
        src = pattern.sub(lambda _m, n=name, v=value: f"{n} = {v!r}", src)
    return src


LOG_PATH = "/content/syn_data_steps.log"
# True: 最後のセルまで終わったとき・途中のセルがエラーで止まったときに、ランタイムを解放する（GPU の課金を止める）。
# 保存先は Drive なので、解放しても結果は残る。False: 解放しない（続けて同じランタイムを使うとき）。sft_data と同じ作り
AUTO_RELEASE = True
RELEASE_WAIT_S = 120  # 解放の前に待つ秒数（ノートの出力が Drive に保存されるのを待つ）


def release_runtime(why):
    # ランタイムを解放する（Colab の runtime.unassign。ブラウザを閉じていても効く）
    from google.colab import runtime

    print(
        f"{why}。{RELEASE_WAIT_S} 秒後にランタイムを解放する"
        "（GPU の課金を止める。止めたいときは AUTO_RELEASE = False）"
    )
    time.sleep(RELEASE_WAIT_S)
    runtime.unassign()


def _release_on_error(result):
    # セルがエラーで止まったとき。手で止めたとき（KeyboardInterrupt）と、run_step の中の実行（履歴に残さない実行）では動かない
    err = result.error_before_exec or result.error_in_exec
    if err is None or isinstance(err, KeyboardInterrupt) or not result.info.store_history:
        return
    if globals().get("AUTO_RELEASE"):
        release_runtime("エラーで止まった")


def run_step(tag, src=None, quiet=False):
    # 提出用ノートのセルを、このノートの名前空間で実行する。出力はログに回す
    t0 = time.time()
    with capture_output(display=True) as cap:
        res = get_ipython().run_cell(src if src is not None else STEPS[tag])
    log = cap.stdout + cap.stderr
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{tag}] {time.strftime('%H:%M:%S')}\n{log}")
    if not res.success:
        print("\n".join(log.splitlines()[-40:]))
        err = res.error_in_exec or res.error_before_exec
        raise RuntimeError(f"[{tag}] の実行で失敗した: {err!r}（全出力は {LOG_PATH}）")
    if not quiet:
        print(f"  [{tag}] {time.time() - t0:.0f} s")


def cached_wheel_step(src):
    # sft_data と同じ: vLLM の wheel を Drive の控えから入れる（無ければ GitHub API から取って SHA-256 を照らして控える）
    import urllib.parse
    import urllib.request

    m = re.search(r'VLLM_WHEEL = "([^"]+)"', src)
    if not m:
        return src
    url = m.group(1)
    owner_repo, tag, name = re.match(
        r"https://github.com/([^/]+/[^/]+)/releases/download/([^/]+)/(.+)$", url
    ).groups()
    name = urllib.parse.unquote(name)
    cache_dir = "/content/drive/MyDrive/LLM講座最終コンペ_work/wheels"
    path = os.path.join(cache_dir, name)
    if os.path.isfile(path):
        return src.replace(m.group(0), f'VLLM_WHEEL = "{path}"')

    def get(u, headers=None):
        return urllib.request.urlopen(urllib.request.Request(u, headers=headers or {}), timeout=120)

    os.makedirs(cache_dir, exist_ok=True)
    for attempt in range(1, 21):
        try:
            with get(f"https://api.github.com/repos/{owner_repo}/releases/tags/{tag}") as r:
                asset = next(a for a in json.load(r)["assets"] if a["name"] == name)
            want = (asset.get("digest") or "").removeprefix("sha256:")
            if not want:
                raise OSError("API の応答に SHA-256 が無い")
            h, n = hashlib.sha256(), 0
            with (
                get(asset["url"], {"Accept": "application/octet-stream"}) as r,
                open(path + ".tmp", "wb") as f,
            ):
                while chunk := r.read(1 << 22):
                    h.update(chunk)
                    f.write(chunk)
                    n += len(chunk)
            if n != asset["size"] or h.hexdigest() != want:
                raise OSError(f"中身が一致しない（{n} / {asset['size']} バイト）")
            os.replace(path + ".tmp", path)
            print(f"vLLM の wheel を Drive に保存した（{n / 1e6:.0f} MB、SHA-256 一致）: {path}")
            return src.replace(m.group(0), f'VLLM_WHEEL = "{path}"')
        except Exception as e:  # noqa: BLE001
            print(
                f"vLLM の wheel の取得に失敗（{attempt} 回目）: {e}。30 秒後にやり直す", flush=True
            )
            time.sleep(30)
    raise RuntimeError("vLLM の wheel を GitHub から取れない。時間を置いてやり直すこと")


def installed(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


BASELINE_NOTEBOOK = find_baseline(BASELINE_NOTEBOOK)
STEPS = load_steps(BASELINE_NOTEBOOK)
print("提出用ノート:", BASELINE_NOTEBOOK)

import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU が無い。ランタイムのタイプで T4・L4・A100 のどれかを選ぶこと")
if not (torch.version.cuda or "").startswith("12"):
    raise RuntimeError(
        f"torch が CUDA {torch.version.cuda} 向けになっている。ランタイムのバージョンを 2026.07 にすること"
    )
print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

if (installed("vllm") or "").startswith("0.26.0") and installed("sudachidict-core"):
    print("インストール済み。続行する")
    # ここから先のセルがエラーで止まったら解放する（インストール直後の再起動の回には掛けない）
    for _cb in list(get_ipython().events.callbacks["post_run_cell"]):
        if getattr(_cb, "__name__", "") == "_release_on_error":
            get_ipython().events.unregister("post_run_cell", _cb)
    get_ipython().events.register("post_run_cell", _release_on_error)
else:
    run_step("step0.1", cached_wheel_step(STEPS["step0.1"]))  # 提出用ノートと同じ版を入れる
    print("インストール完了。ランタイムを再起動する → 再起動後にもう一度 Ctrl+F9")
    os.kill(os.getpid(), 9)

# %% [markdown]
# ## 設定

# %%
# [q2_1.1 config]
SYN_ID = "q4"  # 保存先 WORK_DIR/syn/<SYN_ID>/。作り直すときは変える（q2 = 2026-11-18 の 20,000 組 → 8,346 問 / q3 = 16,179 問）
# ID ごとに違う設定（ほかは q3 と同じ。SYN_ID を "q3" に戻せば q3 の作りになる）
_BY_ID = {
    "q3": {"seed": 20261120, "prev": ["q2"], "new_kinds": (), "min": 1800},
    # q4（2026-11-21、ユーザーの決定）: 新しい答えの種類を足す。前の組は q2・q3 の両方。
    # 数の線 8,000 は q3 の数（16,179 問）から見積もった約 1.3 万問の 6 割（結果を見る前に決めた）
    "q4": {
        "seed": 20261121,
        "prev": ["q2", "q3"],
        "new_kinds": ("名前（作品）", "名前（人名）", "名前（地名）", "名前（固有名詞）"),
        "min": 8000,
    },
}
SEED = _BY_ID[SYN_ID]["seed"]  # q2 は 20261118
N_PAIRS = 60000  # 選ぶ組（X のチャンク A, 記事 Y）の数の上限（q2 は 20000）
A_PER_X = 3  # 同じ記事 X から A にするチャンクの数の上限（q2 は 1）
# ここの問い（dev・train）と同じ (A のチャンク, 記事 Y) の組は、いまの 3 種類の答えでは選ばない（q2 は []、q3 は ["q2"]）
PREV_SYN_IDS = _BY_ID[SYN_ID]["prev"]
# 足す答えの種類（q4）。空なら q3 までと同じ（記事名・年月日・数）。新しい種類は前の組でも使う
NEW_KINDS = _BY_ID[SYN_ID]["new_kinds"]
ANS_NEW_PER_PREV_B = 1  # 前の組（PREV_SYN_IDS の問いになった組）の B から選ぶ、新しい種類の答えの数
# 名前（作品）: かぎ括弧の中の字数（長いものは台詞・引用が多い）
QUOTE_MIN_CHARS, QUOTE_MAX_CHARS = 2, 20
# 名前（地名・固有名詞）の最短の字数（1 字の語は切れ目の誤りが多い）
NAME_MIN_CHARS = 2
# 名前（人名）の最短の字数（「田中」のような姓だけ・名だけは、誰のことか決まらない）
PERSON_MIN_CHARS = 3
A_LEAD_SHARE = 0.5  # A を記事 X の先頭チャンクにする割合（残りは乱数で選んだ位置のチャンク）
B_PER_Y = 2  # 記事 Y から使うチャンクの数（先頭チャンク + ほかのチャンクから乱数で）
ANS_PER_B = 2  # チャンク B から選ぶ答えの数
MIN_CHARS = 200  # 本文がこれより短いチャンクは使わない（s2 と同じ）
MAX_CHARS = 2000  # 本文がこれより長いチャンクも使わない（頼み方が長くなりすぎない）
MAX_PER_X = 3  # 同じ記事 X の問いの上限（syn_m2 と同じ）
MAX_PER_Y = 3  # 同じ記事 Y の問いの上限
DEV_MOD = 5  # Y の記事名のハッシュが DEV_MOD で割り切れる問いを dev に回す（約 2 割）
MIN_QUESTIONS = _BY_ID[SYN_ID]["min"]  # 数の線（結果を見る前に決めた。q2 は 600）
N_EXAMPLES = 40  # 質の確かめに出す例の数（20 問読む線。余分に出す）
# 書き手（qg_train の結果。revision と頼み方の sha1 は qg_train の最後の出力を書き写した）
WRITER = {
    "model": "daisuke-hoshina/qwen3.5-0.8b-rag-qgen",
    # q4: 学習し直した版 q2-t1（2026-11-21。q1-t1 から続けて q3x の train 2,799 例 + 元の例 2,799 例で 699 更新。
    #   検証損失 元の例 0.6535 → 0.6796（線 0.7194 以下）・新しい例 0.2305 → 0.1262）。頼み方は q1-t1 と同じ = WRITER_PROMPT_SHA1 はそのまま。
    # q2・q3 を作ったのは q1-t1 = 6d3640734abdece8267f32f9a647a059b0d020f6（2026-11-18。検証損失 1.2306 → 0.6540）
    "revision": "af12ca1c7503be4e8af4eeb3578c035f044c8d4f",
    "max_model_len": 4096,
    "max_new_tokens": 96,
    "gpu_memory_utilization": 0.85,
}
WRITER_PROMPT_SHA1 = "d7a5ea2951a6"
# 往復の確かめで解かせるモデル（s2 と同じ = 素の Qwen3.5-0.8B）
RT_MODEL = {
    "model": "Qwen/Qwen3.5-0.8B",
    "revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "max_model_len": 4096,
    "max_new_tokens": 64,
    "gpu_memory_utilization": 0.85,
}
# ふるいの条件（機械的）
MIN_Q_CHARS, MAX_Q_CHARS = 8, 100
MAX_JOINED_CHARS = 120  # つないだ問いは長くなるので緩める（b1 と同じ）
MAX_A_CHARS = 30
# Y と、答えにする記事名の条件（syn_data の bridge と同じ）
MIN_TITLE_CHARS = 3  # これより短い記事名（「日本」「東京」のような語）は使わない
MAX_TITLE_CHARS = 40
MAX_TITLE_FREQ = (
    10  # 調べた A のうち、これより多くに名前が出てくる記事（一般的な名前）は Y にしない
)
# q2 の A の候補の数。候補がこれより多いときは、MAX_TITLE_FREQ を候補の数に比例して大きくする（厳しさを q2 とそろえる）
TITLE_FREQ_BASE = 32912
NUMERIC_TITLE = re.compile(r"^[0-9０-９]+(年|月|日|世紀|年代|月[0-9０-９]+日)?$")
# 手元評価に使う記事（ここに出る記事を含む問いは作らない）。WORK_DIR からの相対パス（syn_m2 と同じ）
HELD_FILES = ["syn/s2/dev.jsonl", "syn/s2/dev_rest.jsonl"]
JEMHOPQA_URL = (
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/fed5024f4f39f02727e699cb7ccb67935a779a5a"
    "/corpus_ver1.2/{split}_ver1.2.json"
)
JEM_EVAL_QUESTIONS = 328  # 手元評価の問いの数（eval_jemhopqa と同じ規則で数えて一致を確かめる）
if "<" in WRITER["revision"] or "<" in WRITER_PROMPT_SHA1:
    raise RuntimeError("WRITER の revision と WRITER_PROMPT_SHA1 に、qg_train の結果を書くこと")

# %% [markdown]
# ## 規則（書式・ふるい・語尾の直し方・答えの選び方）
#
# ここは文字列の処理だけ（モデルは使わない）。

# %%
# [q2_1.2 rules]
_PUNCT = re.compile(r"[\s「」『』（）()\[\]【】、。，．,.・:：;；!！?？\"'“”‘’〜~ー-]")
Q_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
    "additionalProperties": False,
}
RT_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def qg_prompt(title, text, answer):
    # 書き手への頼み方（qg_train と同じ文。WRITER_PROMPT_SHA1 で確かめる）
    return (
        "資料を読み、「答え」が答えになる質問を1つ書いてください。\n"
        "- 質問は、資料の内容だけで答えが1つに決まるものにする\n"
        "- 質問には記事名を入れる\n"
        "- 質問に答えの語句を入れない\n"
        '- 出力は JSON で {"question": "<質問>"} だけ\n\n'
        f"記事名: {title}\n本文: {text}\n答え: {answer}"
    )


def rt_prompt(title, text, question):
    # 往復の確かめの頼み方（syn_data の s2 と同じ文）
    return (
        f"次の資料は Wikipedia の記事「{title}」の一部です。資料だけを根拠に、質問の答えを資料の表記のまま短く書き写してください。\n"
        'JSONだけを返してください。形式: {"answer":"答え"}\n\n'
        f"資料:\n{title}\n{text}\n\n質問: {question}"
    )


def norm(s):
    # 手元評価（eval_jemhopqa）の norm と同じ正規化: NFKC・小文字・空白と記号を除く
    return _PUNCT.sub("", unicodedata.normalize("NFKC", s or "").lower())


def core_title(title):
    # 末尾の曖昧さ回避の括弧（「東京 (曲)」「山田太郎（政治家）」）を除いた主題
    return re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", title).strip() or title


def parse_field(text, key):
    # モデルの出力 {"<key>": "..."} から値を取り出す。JSON でなければ None
    try:
        v = json.loads(text)[key]
    except (ValueError, KeyError, TypeError):
        return None
    return v.strip() if isinstance(v, str) else None


def rt_match(answer, rt_answer):
    # 正規化して一致するか、片方がもう片方を含んで違いが 2 字以内（syn_data の s2 と同じ）
    na, nr = norm(answer), norm(rt_answer or "")
    if not na or not nr:
        return False
    short, long_ = sorted((na, nr), key=len)
    return short in long_ and len(long_) - len(short) <= 2


# たどる側の問いを名詞句に直す規則。「〜は誰ですか？」「〜はどこですか？」「〜は何ですか？」の形だけを使う
WH_NOUN = {"誰": "人物", "だれ": "人物", "どこ": "場所", "何": "もの", "なに": "もの"}
_HOP1_TAIL = re.compile(
    r"^(?P<stem>.+?)は(?P<wh>誰|だれ|どこ|何|なに)(?:ですか|でしょうか|でしょう|なのか|か)?？$"
)
_HOP1_BARE = re.compile(r"^(?P<stem>.+)は？$")  # 「X の監督は？」
_VERB_END = "たるだいすくぐむぶぬつう"  # 「〜したの」「〜しているの」のように、動詞・形容詞の後ろの「の」を見分ける文字


def to_noun_phrase(q):
    # 「X の監督は誰ですか？」→「X の監督」/「X を設計したのは誰ですか？」→「X を設計した人物」/「X の監督は？」→「X の監督」。
    # 直せない形は None。「〜は？」の形は、書き手（JSQuAD・JaQuAD の書き方）がよく書くので足した（qg_train q1-t1 の 20 例を見て。2026-11-18）
    q = q or ""
    m = _HOP1_TAIL.match(q)
    if m:
        stem, wh = m.group("stem").strip(), m.group("wh")
    else:
        m = _HOP1_BARE.match(q)
        if not m:
            return None
        stem, wh = m.group("stem").strip(), None
    if len(stem) >= 2 and stem.endswith("の") and stem[-2] in _VERB_END:
        # 「〜したのは？」は、人か場所か物かが決まらないので使わない
        return stem[:-1] + WH_NOUN[wh] if wh else None
    if stem.endswith(("の", "は", "が", "を", "に", "で", "と", "、")):
        return None
    return stem


def hop1_reject(q, x_title, y_title):
    # たどる側の問い（答え = Y）のふるい。掛からなければ None
    if q is None:
        return "JSON が読めない"
    if not q.endswith("？"):
        return "「？」で終わらない"
    if not MIN_Q_CHARS <= len(q) <= MAX_Q_CHARS:
        return "問いの長さ"
    nq = norm(q)
    if norm(core_title(x_title)) not in nq:
        return "問いに X の記事名が無い"
    if norm(core_title(y_title)) in nq:
        return "問いに答え（Y）が入っている"
    if to_noun_phrase(q) is None:
        return "名詞句に直せない形"
    return None


def hop2_reject(q, y_title, answer, a_text):
    # 問う側の問い（Y についての問い）のふるい。掛からなければ None
    if q is None:
        return "JSON が読めない"
    if not q.endswith("？"):
        return "「？」で終わらない"
    if not MIN_Q_CHARS <= len(q) <= MAX_Q_CHARS:
        return "問いの長さ"
    if q.count(core_title(y_title)) != 1:
        return "問いに Y の記事名がちょうど 1 回でない"
    if norm(answer) in norm(q):
        return "問いに答えが入っている"
    if norm(answer) in norm(a_text):
        return "答えが A にもある"
    return None


def join(q2, y_title, phrase, x_title):
    # 問う側の問いの「Y」を、たどる側の名詞句に置き換える。使えなければ (None, 理由)
    q = q2.replace(core_title(y_title), phrase, 1)
    if len(q) > MAX_JOINED_CHARS:
        return None, "つないだ問いが長い"
    nq = norm(q)
    if norm(core_title(y_title)) in nq:
        return None, "つないだ問いに Y の記事名が残る"
    if norm(core_title(x_title)) not in nq:
        return None, "つないだ問いに X の記事名が無い"
    return q, None


# 答えの候補（問う側）: ほかの記事名・年月日・単位つきの数。B の本文にちょうど 1 回出てくるものだけ
DATE = re.compile(r"[0-9０-９]{3,4}年(?:[0-9０-９]{1,2}月(?:[0-9０-９]{1,2}日)?)?")
NUM_UNIT = re.compile(
    r"[0-9０-９][0-9０-９,，.．]*(?:万|億)?(?:平方キロメートル|キロメートル|メートル|センチメートル|キログラム|トン|ヘクタール"
    r"|km|cm|kg|人|名|歳|円|ドル|枚|回|位|本|冊|話|巻|作|校|社|店|駅|カ国|か国|ヶ国|％|%)"
)


# 名前（作品）: かぎ括弧の中。台詞・引用を除く形の条件（文の句読点を含む・文の終わりの形・直後が「と言った」などの話す語）
QUOTE = re.compile(r"[「『]([^「」『』\n]+)[」』]")
_QUOTE_BAD_CHARS = set("。、，,！!？?…")
_QUOTE_SENTENCE_END = re.compile(r"(?:です|ます|でした|ました|だ|よ|ね|ぞ|わ|かな|ください)$")
# 「と言った」「と語った」など話す語の前は台詞。「という」（「〜という曲」）は名前の前に多いので除かない
_SPEECH_AFTER = re.compile(r"^と(?:言|語|述|話|叫|答|発言|証言|コメント|回想|振り返)")
_HAS_LETTER = re.compile(r"[一-鿿々〆ヶぁ-ゖァ-ヺーA-Za-zＡ-Ｚａ-ｚ]")


def quoted_names(text, titles):
    # 「」『』の中の文字列のうち、記事名でなく（記事名はいまの「記事名」が拾う）、台詞・引用の形でないもの
    out = []
    for m in QUOTE.finditer(text):
        s = m.group(1).strip()
        if (
            not QUOTE_MIN_CHARS <= len(s) <= QUOTE_MAX_CHARS
            or s in titles
            or not _HAS_LETTER.search(s)
        ):
            continue
        if set(s) & _QUOTE_BAD_CHARS or _QUOTE_SENTENCE_END.search(s):
            continue
        if _SPEECH_AFTER.match(text[m.end() : m.end() + 6]):
            continue
        out.append(("名前（作品）", s))
    return out


_SUDACHI = {}


def sudachi_tokens(text):
    # SudachiPy の (表層, 品詞) の列。提出用ノートの BM25 と同じ作り方（Dictionary().create()・SplitMode C）
    if "tok" not in _SUDACHI:
        from sudachipy import Dictionary, Tokenizer

        _SUDACHI["tok"] = Dictionary().create()
        _SUDACHI["mode"] = Tokenizer.SplitMode.C
    return [
        (m.surface(), tuple(m.part_of_speech()))
        for m in _SUDACHI["tok"].tokenize(text, _SUDACHI["mode"])
    ]


# SudachiPy の固有名詞の下位分類 → 答えの種類。それ以外（「一般」= 組織・製品・作品・出来事など）は 名前（固有名詞）
_NAME_KIND = {"人名": "名前（人名）", "地名": "名前（地名）"}
_NAME_JOIN = "・＝="  # 同じ種類の固有名詞の間にあれば 1 つの名前としてつなぐ（「ジョン・レノン」）


def proper_nouns(text, titles):
    # 品詞が「名詞・固有名詞」の語。続く同じ種類の固有名詞（間に「・」「＝」があってもよい）は 1 つにつなぐ。
    # 記事名・短すぎるもの・人名の姓だけ / 名だけ（1 語）・すぐ後ろに名詞が続くもの（「千里ニュータウン」の「千里」、
    # 「江戸幕府」の「江戸」のように、長い名前の頭だけになる）は除く
    toks, out, i = sudachi_tokens(text), [], 0
    while i < len(toks):
        surf, pos = toks[i]
        if pos[:2] != ("名詞", "固有名詞"):
            i += 1
            continue
        cls, parts, j = pos[2], [(surf, pos)], i + 1
        while j < len(toks):
            s2, p2 = toks[j]
            if p2[:2] == ("名詞", "固有名詞") and p2[2] == cls:
                parts.append((s2, p2))
                j += 1
            elif (
                s2 in _NAME_JOIN
                and j + 1 < len(toks)
                and toks[j + 1][1][:3] == ("名詞", "固有名詞", cls)
            ):
                parts += [(s2, p2), toks[j + 1]]
                j += 2
            else:
                break
        i = j
        name, kind = "".join(x for x, _ in parts), _NAME_KIND.get(cls, "名前（固有名詞）")
        if name in titles or not _HAS_LETTER.search(name):
            continue
        if j < len(toks) and toks[j][1][0] == "名詞":
            continue
        if kind == "名前（人名）":
            if len(name) < PERSON_MIN_CHARS or (len(parts) == 1 and parts[0][1][3] in ("姓", "名")):
                continue
        elif len(name) < NAME_MIN_CHARS:
            continue
        out.append((kind, name))
    return out


def answer_candidates(text, y_title, x_title, linked, titles=None):
    # linked = 本文に出てくるほかの記事名（linked_titles の結果）。(種類, 答え) を本文に出てくる順に返す。
    # NEW_KINDS（q4）があれば、新しい種類（名前（作品）・名前（人名）など）も足す。titles = 記事名の集まり（新しい種類から除く）
    cands = [("記事名", t) for t in linked if t != x_title]
    cands += [("年月日", m.group()) for m in DATE.finditer(text)]
    cands += [("数", m.group()) for m in NUM_UNIT.finditer(text)]
    if NEW_KINDS:
        _titles = titles if titles is not None else set()
        cands += [
            c
            for c in quoted_names(text, _titles) + proper_nouns(text, _titles)
            if c[0] in NEW_KINDS
        ]
    out, seen = [], set()
    for kind, s in cands:
        if s in seen or len(s) > MAX_A_CHARS or text.count(s) != 1:
            continue
        if norm(s) in norm(y_title) or norm(core_title(y_title)) in norm(s):
            continue
        seen.add(s)
        out.append((kind, s))
    return sorted(out, key=lambda ks: text.index(ks[1]))


def split_of(title):
    h = int(hashlib.sha1(f"syn-q2-split-v1:{title}".encode()).hexdigest(), 16)
    return "dev" if h % DEV_MOD == 0 else "train"


if (
    hashlib.sha1(qg_prompt("{記事名}", "{本文}", "{答え}").encode()).hexdigest()[:12]
    != WRITER_PROMPT_SHA1
):
    raise RuntimeError(
        "qg_prompt() が、書き手を学習したときの頼み方と違う。qg_train の文と合わせること"
    )

# %% [markdown]
# ## 組を選ぶ
#
# 提出用ノートの `[step1.1]`・`[step1.2]`・`[step1.3]`（配布チャンクの取得。インデックスは取らない）だけを実行する。

# %%
# [q2_2.1 pairs]
# 終わった実行をやり直さない（2026-11-21: q4 は保存と解放まで進んだのに、保存のセルの出力が Drive の写しに残らず、「すべて実行」で最初から
# 始まってしまった）。保存先に meta.json・train.jsonl・dev.jsonl がそろっていれば、重いセル（組・書く・往復の確かめ・保存）を飛ばし、
# 保存済みの問いの数・種類・例を出して、最後のセルで解放する（止めると解放のセルが動かないので、止めずに飛ばす）。作り直すなら SYN_ID を変える
SAVED_DIR = os.path.join(WORK_DIR, "syn", SYN_ID)
SAVED = all(
    os.path.isfile(os.path.join(SAVED_DIR, f)) for f in ("meta.json", "train.jsonl", "dev.jsonl")
)
SAVED_META = None
if SAVED:
    with open(os.path.join(SAVED_DIR, "meta.json"), encoding="utf-8") as f:
        SAVED_META = json.load(f)
    _t = time.gmtime(os.path.getmtime(os.path.join(SAVED_DIR, "meta.json")) + 9 * 3600)
    print(
        f"保存済み（{SAVED_DIR}。問い {SAVED_META['counts']['questions']} 問、保存した時刻 {time.strftime('%Y-%m-%d %H:%M', _t)} JST）。"
        "作り直すなら SYN_ID を変える。重いセル（組・書く・往復の確かめ・保存）は飛ばし、保存済みの結果を出して解放する"
    )
    # 保存済みの meta と、いまの設定を比べる（違っても止めない。出すのは保存済みの方）
    _now = {
        "n_pairs": N_PAIRS,
        "a_per_x": A_PER_X,
        "prev_syn_ids": PREV_SYN_IDS,
        "a_lead_share": A_LEAD_SHARE,
        "b_per_y": B_PER_Y,
        "ans_per_b": ANS_PER_B,
        "min_chars": MIN_CHARS,
        "max_chars": MAX_CHARS,
        "max_per_x": MAX_PER_X,
        "max_per_y": MAX_PER_Y,
        "dev_mod": DEV_MOD,
        "max_title_freq": MAX_TITLE_FREQ,
    }
    if NEW_KINDS:
        _now.update(
            new_kinds=list(NEW_KINDS),
            ans_new_per_prev_b=ANS_NEW_PER_PREV_B,
            quote_chars=[QUOTE_MIN_CHARS, QUOTE_MAX_CHARS],
            name_min_chars=NAME_MIN_CHARS,
            person_min_chars=PERSON_MIN_CHARS,
        )
    _now = {
        "seed": SEED,
        "writer": WRITER,
        "writer_prompt_sha1": WRITER_PROMPT_SHA1,
        "rt_model": RT_MODEL,
        **{f"settings.{k}": v for k, v in _now.items()},
    }
    _old = {
        k: SAVED_META.get("settings", {}).get(k[9:], "<無い>")
        if k.startswith("settings.")
        else SAVED_META.get(k, "<無い>")
        for k in _now
    }
    _diff = [k for k in _now if json.loads(json.dumps(_now[k])) != _old[k]]
    if _diff:
        print("  注意: 保存済みの meta と、いまの設定が違う（出すのは保存済みの方）:")
        for _k in _diff:
            print(f"    {_k}: 保存 {_old[_k]} / いま {_now[_k]}")
if not SAVED:
    import urllib.request

    import numpy as np

    run_step("step1.1", apply_overrides(STEPS["step1.1"], {"RUN_ID": f"syn/{SYN_ID}/_run"}))
    run_step("step1.2")
    run_step("step1.3", apply_overrides(STEPS["step1.3"], {"SELECTED_INDEXES": []}))
    OUT_DIR = os.path.join(WORK_DIR, "syn", SYN_ID)
    os.makedirs(OUT_DIR, exist_ok=True)
    print("保存先:", OUT_DIR)

    CHUNK_FILES = sorted(
        f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl")
    )
    CHUNK_OFFSETS = np.load(os.path.join(INDEX_ROOT, "chunk_offsets.npy"))
    N_CHUNKS = len(CHUNK_OFFSETS)
    _handles = {}

    def read_chunk(cid):
        # 提出用ノートの get_chunks と同じ取り出し方（1 件ずつ）
        file_no, offset, length = CHUNK_OFFSETS[int(cid)]
        name = CHUNK_FILES[int(file_no)]
        if name not in _handles:
            _handles[name] = open(os.path.join(CHUNKS_DIR, name), "rb")
        fh = _handles[name]
        fh.seek(int(offset))
        return json.loads(fh.read(int(length)))

    # 記事名 → 先頭チャンクの chunk_id とチャンクの数（記事のチャンクは chunk_id が続いていると見る。使うときに記事名を確かめる）
    t0 = time.time()
    TITLE_FIRST, TITLE_COUNT = {}, Counter()
    for _name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, _name), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                TITLE_COUNT[c["title"]] += 1
                if c["title"] not in TITLE_FIRST or c["chunk_id"] < TITLE_FIRST[c["title"]]:
                    TITLE_FIRST[c["title"]] = c["chunk_id"]
    _BRIDGE_TITLES = {
        t
        for t in TITLE_FIRST
        if MIN_TITLE_CHARS <= len(t) <= MAX_TITLE_CHARS and not NUMERIC_TITLE.match(t)
    }
    _LENS_BY_CHAR = {}
    for _t in _BRIDGE_TITLES:
        _LENS_BY_CHAR.setdefault(_t[0], set()).add(len(_t))
    _LENS_BY_CHAR = {k: sorted(v, reverse=True) for k, v in _LENS_BY_CHAR.items()}
    print(f"記事 {len(TITLE_FIRST)} 件の表を作った（{time.time() - t0:.0f} s）")

    def linked_titles(text, own_title):
        # 本文から記事名を最長一致で拾う（提出用ノートの hop2_titles・syn_data と同じ拾い方）。自分の記事・自分と名前が重なる記事は除く
        own = core_title(own_title)
        found, i = [], 0
        while i < len(text):
            for n in _LENS_BY_CHAR.get(text[i], ()):
                s = text[i : i + n]
                if len(s) == n and s in _BRIDGE_TITLES:
                    break
            else:
                i += 1
                continue
            i += n
            if s == own_title or core_title(s) in own or own in s or s in found:
                continue
            found.append(s)
        return found

    def titles_of(r):
        # 手元評価のファイルの問いが使う記事（m1 = gold_titles、s2 = title と 2 段なら bridge_title）。syn_m2 と同じ
        if r.get("gold_titles"):
            return list(r["gold_titles"])
        return [t for t in (r.get("bridge_title"), r.get("title")) if t]

    HELD = set()
    for _rel in HELD_FILES:
        with open(os.path.join(WORK_DIR, _rel), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    HELD.update(titles_of(json.loads(line)))
    _n_syn, _n_jem = len(HELD), 0
    for _split in ("train", "dev"):
        with urllib.request.urlopen(JEMHOPQA_URL.format(split=_split)) as r:
            for _x in json.load(r):
                _gold = list(dict.fromkeys(d[0] for d in _x["derivations"]))
                if all(
                    t in TITLE_FIRST for t in _gold
                ):  # 手元評価の 328 問（eval_jemhopqa と同じ規則）
                    HELD.update(_gold)
                    _n_jem += 1
    if _n_jem != JEM_EVAL_QUESTIONS:
        raise RuntimeError(
            f"JEMHopQA の手元評価の問いが {_n_jem} 問（{JEM_EVAL_QUESTIONS} のはず）"
        )
    print(
        f"使わない記事: syn の dev / dev_rest {_n_syn}、JEMHopQA の手元評価 {_n_jem} 問と合わせて {len(HELD)}"
    )

    def article_chunks(title, limit=300):
        # 記事のチャンク（先頭から続く chunk_id で、記事名が同じもの）
        out = []
        for cid in range(TITLE_FIRST[title], TITLE_FIRST[title] + min(TITLE_COUNT[title], limit)):
            c = read_chunk(cid)
            if c["title"] != title:
                break
            out.append(c)
        return out

    # 前に作った問いの組（同じ (A のチャンク, 記事 Y) からは作り直さない）。ファイルが無ければ止まる（黙って重なりを作らない）
    PREV_PAIRS = set()
    for _sid in PREV_SYN_IDS:
        for _name in ("dev.jsonl", "train.jsonl"):
            with open(os.path.join(WORK_DIR, "syn", _sid, _name), encoding="utf-8") as f:
                for _line in f:
                    if _line.strip():
                        _r = json.loads(_line)
                        PREV_PAIRS.add((int(_r["bridge_chunk_id"]), _r["title"]))
    print(f"前に作った問いの組 {len(PREV_PAIRS)} 件（{PREV_SYN_IDS}）")

    # 1 回目: A の候補（1 記事 A_PER_X チャンクまで。A_LEAD_SHARE の割合で記事の先頭チャンクにする。同じチャンクは 1 回だけ）と、
    # 本文に出てくる記事名を集める。A_PER_X = 1 のときは q2 と同じ選び方
    _rng = random.Random(SEED)
    _pool, _seen_x, _seen_a, _why = [], Counter(), set(), Counter()
    for _cid in _rng.sample(range(N_CHUNKS), min(N_CHUNKS, N_PAIRS * 8)):
        c = read_chunk(_cid)
        if int(c["chunk_id"]) != int(_cid):
            raise RuntimeError(
                f"chunk_offsets.npy の {_cid} 番目のチャンクの chunk_id が {c['chunk_id']}"
            )
        if _seen_x[c["title"]] >= A_PER_X or c["title"] in HELD:
            continue
        _seen_x[c["title"]] += 1
        if _rng.random() < A_LEAD_SHARE:
            c = read_chunk(TITLE_FIRST[c["title"]])
        if int(c["chunk_id"]) in _seen_a:
            _why["同じチャンクを引いた"] += 1
            continue
        _seen_a.add(int(c["chunk_id"]))
        if not MIN_CHARS <= len(c["text"]) <= MAX_CHARS:
            _why["A が短いか長い"] += 1
            continue
        _links = linked_titles(c["text"], c["title"])
        if not _links:
            _why["A に記事名が出てこない"] += 1
            continue
        _pool.append((c, _links))
        if len(_pool) >= N_PAIRS * 2:
            break
    _freq = Counter(t for _, ts in _pool for t in ts)
    # 一般的な記事名の線: A の候補が q2（TITLE_FREQ_BASE 件）より多いときは、その比で大きくする
    MAX_FREQ_USED = max(MAX_TITLE_FREQ, round(MAX_TITLE_FREQ * len(_pool) / TITLE_FREQ_BASE))
    # 2 回目: 一般的な記事名・使わない記事・前に作った組を除き、A ごとに Y を 1 つ選ぶ。Y のチャンク B を選ぶ（先頭チャンク + ほかのチャンク）
    PAIRS, _used_y, _n_prev = [], Counter(), 0
    _rng_y = random.Random(SEED + 2)
    for _a, _ts in _pool:
        _n_prev += sum((int(_a["chunk_id"]), t) in PREV_PAIRS for t in _ts)
        # 前の組: q3 までは選ばない。q4（NEW_KINDS）はほかの組と同じく選び、新しい種類の答えだけで使う
        _cands = [
            t
            for t in _ts
            if _freq[t] <= MAX_FREQ_USED
            and t not in HELD
            and _used_y[t] < MAX_PER_Y
            and (NEW_KINDS or (int(_a["chunk_id"]), t) not in PREV_PAIRS)
        ]
        if not _cands:
            _why["一般的な記事名・使わない記事・使用済みだけ"] += 1
            continue
        _rng_y.shuffle(_cands)
        _picked = None
        for _y in _cands:
            _chunks = [c for c in article_chunks(_y) if MIN_CHARS <= len(c["text"]) <= MAX_CHARS]
            if not _chunks:
                continue
            _lead = [c for c in _chunks if c["chunk_id"] == TITLE_FIRST[_y]]
            _rest = [c for c in _chunks if c["chunk_id"] != TITLE_FIRST[_y]]
            _rng_y.shuffle(_rest)
            _picked = (_y, (_lead + _rest)[:B_PER_Y])
            break
        if _picked is None:
            _why["Y のチャンクが短いか長い"] += 1
            continue
        _used_y[_picked[0]] += 1
        _why["選んだ"] += 1
        PAIRS.append(
            {
                "pair_id": len(PAIRS),
                "prev": (int(_a["chunk_id"]), _picked[0]) in PREV_PAIRS,
                "x": _a["title"],
                "a": {
                    "chunk_id": _a["chunk_id"],
                    "text": _a["text"],
                    "is_lead": _a["chunk_id"] == TITLE_FIRST[_a["title"]],
                },
                "y": _picked[0],
                "bs": [
                    {
                        "chunk_id": c["chunk_id"],
                        "text": c["text"],
                        "is_lead": c["chunk_id"] == TITLE_FIRST[_picked[0]],
                    }
                    for c in _picked[1]
                ],
            }
        )
        if len(PAIRS) >= N_PAIRS:
            break
    print(
        f"A の候補 {len(_pool)} 件: "
        + " / ".join(f"{k} {v}" for k, v in _why.most_common())
        + f"（{time.time() - t0:.0f} s）"
    )
    print(
        f"一般的な記事名の線 {MAX_FREQ_USED}（A の候補 {len(_pool)} 件）/ "
        f"前に作った組に当たって{'（除かず、新しい種類だけで使う）' if NEW_KINDS else '除いた'}候補 {_n_prev} 件 / "
        f"A を 2 チャンク以上取った記事 {sum(v > 1 for v in Counter(a['title'] for a, _ in _pool).values())} 件"
    )
    if NEW_KINDS:
        print(f"前の組（新しい種類の答えだけで使う）: {sum(p['prev'] for p in PAIRS)} 件")
    print(
        f"組 {len(PAIRS)} 件。A が先頭チャンク {sum(p['a']['is_lead'] for p in PAIRS)} 件。"
        f"B の数 {sum(len(p['bs']) for p in PAIRS)}（先頭チャンク {sum(b['is_lead'] for p in PAIRS for b in p['bs'])}）"
    )
    for _p in PAIRS[:5]:
        print(
            f"- X {_p['x']}（chunk {_p['a']['chunk_id']}）→ Y {_p['y']}（chunk {[b['chunk_id'] for b in _p['bs']]}）"
        )

# %% [markdown]
# ## 書き手に問いを書かせる
#
# 先にたどる側（答え = Y）を書かせ、ふるいを通った組だけ、問う側を書かせる。

# %%
# [q2_3.1 write]
if not SAVED:
    import contextlib
    import gc
    import importlib

    try:  # 提出用ノートの [step7.2] と同じ Colab 向けの回避策
        _m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(_m, "suppress_stdout"):
            _m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")  # 書き手の非公開リポジトリを読む

    def load_llm(cfg):
        return LLM(
            model=cfg["model"],
            revision=cfg["revision"],
            dtype="float16",
            max_model_len=cfg["max_model_len"],
            gpu_memory_utilization=cfg["gpu_memory_utilization"],
            enforce_eager=True,  # 提出用ノートと同じ。Qwen3.5 は T4 で CUDA グラフを使うと初期化に失敗する
            seed=SEED,
            limit_mm_per_prompt={"image": 0, "video": 0},
        )

    def ask(llm, prompts, schema, max_tokens):
        # 温度 0 で 1 つずつ答えさせる（書き手も往復の確かめも同じ）。出力の文字列を返す
        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            seed=SEED,
            structured_outputs=StructuredOutputsParams(json=schema),
        )
        convs = [[{"role": "user", "content": p}] for p in prompts]
        outs = llm.chat(
            convs, params, use_tqdm=True, chat_template_kwargs={"enable_thinking": False}
        )
        return [o.outputs[0].text for o in outs]

    def unload(llm):
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception as e:  # noqa: BLE001  版によって無い場合は del と gc に任せる
            print("shutdown:", repr(e))
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    t0 = time.time()
    llm = load_llm(WRITER)
    # たどる側: 記事 X のチャンク A と、答え = Y
    _outs = ask(
        llm,
        [qg_prompt(p["x"], p["a"]["text"], p["y"]) for p in PAIRS],
        Q_SCHEMA,
        WRITER["max_new_tokens"],
    )
    REASONS1, HOP1, _bad1 = Counter(), [], {}
    for _p, _o in zip(PAIRS, _outs, strict=True):
        _q = parse_field(_o, "question")
        _why1 = hop1_reject(_q, _p["x"], _p["y"])
        REASONS1[_why1 or "通った"] += 1
        if _why1 is None:
            HOP1.append(dict(_p, q1=_q, phrase=to_noun_phrase(_q)))
        elif len(_bad1.setdefault(_why1, [])) < 3:
            _bad1[_why1].append((_p, _o))
    print(
        f"たどる側の問い（{time.time() - t0:.0f} s）: {len(PAIRS)} 組 → ふるいを通った {len(HOP1)} 組"
    )
    for _k, _v in REASONS1.most_common():
        print(f"  {_k}: {_v}")
    print("除いた例（理由ごとに 3 件まで。書き手の出力のまま）:")
    for _k, _rows in _bad1.items():
        for _p, _o in _rows:
            print(f"- [{_k}] X {_p['x']} → Y {_p['y']}: {_o[:120]}")

    # 問う側: ふるいを通った組の記事 Y のチャンク B と、機械的に選んだ答え
    t0 = time.time()
    _rng_a = random.Random(SEED + 3)
    JOBS2, _kinds = [], Counter()
    for _p in HOP1:
        for _b in _p["bs"]:
            _c = answer_candidates(
                _b["text"], _p["y"], _p["x"], linked_titles(_b["text"], _p["y"]), TITLE_FIRST
            )
            _rng_a.shuffle(_c)
            _pick = _c[:ANS_PER_B]
            if NEW_KINDS:
                # いまの種類 1 つ + 新しい種類 1 つ（片方が無ければ、もう片方で埋める）。前の組は新しい種類だけ。
                # 新しい種類は、B にある種類から 1 つを同じ割合で選んでから、その種類の候補を取る
                # （候補の数のままだと、1 つの B に多い人名・地名ばかりになり、かぎ括弧の名前がほとんど選ばれない）
                _old = [c for c in _c if c[0] not in NEW_KINDS]
                _new = [c for c in _c if c[0] in NEW_KINDS]
                if _new:
                    _k = _rng_a.choice(sorted({k for k, _ in _new}, key=NEW_KINDS.index))
                    _new = [c for c in _new if c[0] == _k] + [c for c in _new if c[0] != _k]
                _pick = (
                    _new[:ANS_NEW_PER_PREV_B]
                    if _p["prev"]
                    else (_old[:1] + _new[:1] + _old[1:] + _new[1:])[:ANS_PER_B]
                )
            for _kind, _ans in _pick:
                _kinds[_kind] += 1
                JOBS2.append({"pair": _p, "b": _b, "kind": _kind, "answer": _ans})
    print(f"問う側の答えの候補: {len(JOBS2)} 件 {dict(_kinds)}（{len(HOP1)} 組から）")
    _outs = ask(
        llm,
        [qg_prompt(j["pair"]["y"], j["b"]["text"], j["answer"]) for j in JOBS2],
        Q_SCHEMA,
        WRITER["max_new_tokens"],
    )
    REASONS2, HOP2, _bad2 = Counter(), [], {}
    for _j, _o in zip(JOBS2, _outs, strict=True):
        _q = parse_field(_o, "question")
        _why2 = hop2_reject(_q, _j["pair"]["y"], _j["answer"], _j["pair"]["a"]["text"])
        REASONS2[_why2 or "通った"] += 1
        if _why2 is None:
            HOP2.append(dict(_j, q2=_q))
        elif len(_bad2.setdefault(_why2, [])) < 3:
            _bad2[_why2].append((_j, _o))
    print(
        f"問う側の問い（{time.time() - t0:.0f} s）: {len(JOBS2)} 件 → ふるいを通った {len(HOP2)} 件"
    )
    for _k, _v in REASONS2.most_common():
        print(f"  {_k}: {_v}")
    print("除いた例（理由ごとに 3 件まで。書き手の出力のまま）:")
    for _k, _rows in _bad2.items():
        for _j, _o in _rows:
            print(f"- [{_k}] Y {_j['pair']['y']} / 答え {_j['answer']}: {_o[:120]}")
    unload(llm)

# %% [markdown]
# ## 往復の確かめ
#
# 問いとそのチャンクだけを素の Qwen3.5-0.8B に渡して答えさせ、指定した答えと合うものだけ残す（s2 と同じやり方）。
# たどる側は答えが Y の記事名、問う側は機械的に選んだ答え。

# %%
# [q2_4.1 roundtrip]
if not SAVED:
    t0 = time.time()
    llm = load_llm(RT_MODEL)
    # たどる側は、問う側が 1 つでも残った組だけ確かめる
    _pair_ids = sorted({h["pair"]["pair_id"] for h in HOP2})
    _by_id = {p["pair_id"]: p for p in HOP1}
    _rt1 = ask(
        llm,
        [rt_prompt(_by_id[i]["x"], _by_id[i]["a"]["text"], _by_id[i]["q1"]) for i in _pair_ids],
        RT_SCHEMA,
        RT_MODEL["max_new_tokens"],
    )
    RT1_OK, _rt1_bad = set(), []
    for _i, _o in zip(_pair_ids, _rt1, strict=True):
        _ans = parse_field(_o, "answer")
        if rt_match(_by_id[_i]["y"], _ans) or rt_match(core_title(_by_id[_i]["y"]), _ans):
            RT1_OK.add(_i)
        elif len(_rt1_bad) < 6:
            _rt1_bad.append((_by_id[_i], _ans))
    _rt2 = ask(
        llm,
        [rt_prompt(h["pair"]["y"], h["b"]["text"], h["q2"]) for h in HOP2],
        RT_SCHEMA,
        RT_MODEL["max_new_tokens"],
    )
    RT2_OK, _rt2_bad = [], []
    for _h, _o in zip(HOP2, _rt2, strict=True):
        _ans = parse_field(_o, "answer")
        if rt_match(_h["answer"], _ans):
            RT2_OK.append(_h)
        elif len(_rt2_bad) < 6:
            _rt2_bad.append((_h, _ans))
    unload(llm)
    print(
        f"往復の確かめ（{time.time() - t0:.0f} s）: たどる側 {len(_pair_ids)} 組 → 合った {len(RT1_OK)} 組 / "
        f"問う側 {len(HOP2)} 件 → 合った {len(RT2_OK)} 件"
    )
    print("たどる側で落とした例（問い → 指定した答え / 読ませて出た答え）:")
    for _p, _ans in _rt1_bad:
        print(f"- {_p['q1']} → {_p['y']} / {_ans}")
    print("問う側で落とした例:")
    for _h, _ans in _rt2_bad:
        print(f"- {_h['q2']} → {_h['answer']} / {_ans}")

# %% [markdown]
# ## つないで保存する
#
# 問う側の問いの「Y」を、たどる側の名詞句に置き換える。同じ記事の問いは `MAX_PER_X`・`MAX_PER_Y` まで。
# Y の記事名のハッシュで dev（約 2 割）と train に分ける。


# %%
# [q2_5.1 save]
def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


if not SAVED:
    REASONS3, QUESTIONS = Counter(), []
    _n_x, _n_y, _seen_q = Counter(), Counter(), set()
    _cands = [h for h in RT2_OK if h["pair"]["pair_id"] in RT1_OK]
    REASONS3["たどる側が往復で合わない"] = len(RT2_OK) - len(_cands)
    random.Random(SEED + 4).shuffle(_cands)
    for _h in _cands:
        _p, _b = _h["pair"], _h["b"]
        _q, _why3 = join(_h["q2"], _p["y"], _p["phrase"], _p["x"])
        if _why3 is None and norm(_q) in _seen_q:
            _why3 = "同じ問いがある"
        if _why3 is None and (_n_x[_p["x"]] >= MAX_PER_X or _n_y[_p["y"]] >= MAX_PER_Y):
            _why3 = "同じ記事の問いの上限"
        REASONS3[_why3 or "できた"] += 1
        if _why3 is not None:
            continue
        _seen_q.add(norm(_q))
        _n_x[_p["x"]] += 1
        _n_y[_p["y"]] += 1
        _na = norm(_h["answer"])
        _chunks = article_chunks(_p["y"])
        QUESTIONS.append(
            {
                "q_id": f"syn_{SYN_ID}_{_p['a']['chunk_id']}_{_b['chunk_id']}_{len(QUESTIONS)}",
                "question": _q,
                "answer": _h["answer"],
                "type": "compositional",
                "gold_chunk_id": _b["chunk_id"],  # 答えのチャンク（記事 Y）
                "title": _p["y"],
                "is_lead": _b["is_lead"],
                "n_article_chunks": len(_chunks),
                "answer_chunk_ids": [c["chunk_id"] for c in _chunks if _na in norm(c["text"])],
                "bridge_chunk_id": _p["a"]["chunk_id"],  # 記事 X のチャンク A（Y の名前が出てくる）
                "bridge_title": _p["x"],
                "bridge_is_lead": _p["a"]["is_lead"],
                "answer_kind": _h["kind"],
                "hop1_question": _p["q1"],
                "hop1_phrase": _p["phrase"],
                "hop2_question": _h["q2"],
            }
        )
    if any({r["title"], r["bridge_title"]} & HELD for r in QUESTIONS):
        raise RuntimeError("手元評価に使う記事を含む問いが残っている")
    DEV = [r for r in QUESTIONS if split_of(r["title"]) == "dev"]
    TRAIN = [r for r in QUESTIONS if split_of(r["title"]) == "train"]
    write_jsonl(os.path.join(OUT_DIR, "dev.jsonl"), DEV)
    write_jsonl(os.path.join(OUT_DIR, "train.jsonl"), TRAIN)
    META = {
        "syn_id": SYN_ID,
        "kind": "writer_bridge",
        "seed": SEED,
        "writer": WRITER,
        "writer_prompt_sha1": WRITER_PROMPT_SHA1,
        "rt_model": RT_MODEL,
        "settings": {
            "n_pairs": N_PAIRS,
            "a_per_x": A_PER_X,
            "prev_syn_ids": PREV_SYN_IDS,
            "prev_pairs": len(PREV_PAIRS),
            "max_title_freq_used": MAX_FREQ_USED,
            "a_lead_share": A_LEAD_SHARE,
            "b_per_y": B_PER_Y,
            "ans_per_b": ANS_PER_B,
            "min_chars": MIN_CHARS,
            "max_chars": MAX_CHARS,
            "max_per_x": MAX_PER_X,
            "max_per_y": MAX_PER_Y,
            "dev_mod": DEV_MOD,
            "max_title_freq": MAX_TITLE_FREQ,
            **(
                {
                    "new_kinds": list(NEW_KINDS),
                    "ans_new_per_prev_b": ANS_NEW_PER_PREV_B,
                    "quote_chars": [QUOTE_MIN_CHARS, QUOTE_MAX_CHARS],
                    "name_min_chars": NAME_MIN_CHARS,
                    "person_min_chars": PERSON_MIN_CHARS,
                }
                if NEW_KINDS
                else {}
            ),
        },
        "held_files": HELD_FILES,
        "held_titles": len(HELD),
        "counts": {
            "pairs": len(PAIRS),
            "hop1_kept": len(HOP1),
            "hop2_jobs": len(JOBS2),
            "hop2_kept": len(HOP2),
            "rt1_ok": len(RT1_OK),
            "rt2_ok": len(RT2_OK),
            "questions": len(QUESTIONS),
            "dev": len(DEV),
            "train": len(TRAIN),
        },
        "reasons": {"hop1": dict(REASONS1), "hop2": dict(REASONS2), "join": dict(REASONS3)},
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(META, f, ensure_ascii=False, indent=2)
else:
    # 保存済み: 保存したファイルと meta から、表示に要るものを読み直す（問いの順 = q_id の最後の番号 = 作った順。乱数の例の並びも同じになる）
    def _read_jsonl(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    DEV = _read_jsonl(os.path.join(SAVED_DIR, "dev.jsonl"))
    TRAIN = _read_jsonl(os.path.join(SAVED_DIR, "train.jsonl"))
    QUESTIONS = sorted(DEV + TRAIN, key=lambda r: int(r["q_id"].rsplit("_", 1)[1]))
    META = SAVED_META
    REASONS3 = Counter(META["reasons"]["join"])

print("つなぐ段:", dict(REASONS3.most_common()))
print(
    f"できた 2 段の問い {len(QUESTIONS)} 問（dev {len(DEV)} / train {len(TRAIN)}）。"
    f"答えのチャンクが Y の先頭チャンク {sum(r['is_lead'] for r in QUESTIONS)} / ほかのチャンク {sum(not r['is_lead'] for r in QUESTIONS)}。"
    f"A が X の先頭チャンク {sum(r['bridge_is_lead'] for r in QUESTIONS)}。"
    f"答えの種類 {dict(Counter(r['answer_kind'] for r in QUESTIONS))}"
)
print(
    "たどる側の名詞句の終わり方:",
    dict(
        Counter(
            (
                "人物"
                if r["hop1_phrase"].endswith("人物")
                else "場所"
                if r["hop1_phrase"].endswith("場所")
                else "もの"
                if r["hop1_phrase"].endswith("もの")
                else "名詞のまま"
            )
            for r in QUESTIONS
        )
    ),
)
if NEW_KINDS:
    # 答えの種類ごとの数（問う側の答えの候補 → 問う側のふるいの後 → 往復の確かめの後 → できた問い）
    # 保存済みから出すときは、前の 3 つの列は meta に無いので「-」
    if not SAVED:
        _kk = Counter(j["kind"] for j in JOBS2)
        _k2, _k3 = Counter(h["kind"] for h in HOP2), Counter(h["kind"] for h in RT2_OK)
    _k4 = Counter(r["answer_kind"] for r in QUESTIONS)
    print("| 答えの種類 | 問う側の候補 | 問う側のふるいの後 | 往復の確かめの後 | できた問い |")
    print("|---|---|---|---|---|")
    for _k in ["記事名", "年月日", "数", *NEW_KINDS]:
        _c = ["-"] * 3 if SAVED else [_kk[_k], _k2[_k], _k3[_k]]
        print(f"| {_k} | {_c[0]} | {_c[1]} | {_c[2]} | {_k4[_k]} |")
if len(QUESTIONS) < MIN_QUESTIONS:
    print(
        f"注意: {len(QUESTIONS)} 問で、決めた線 {MIN_QUESTIONS} に届かない。組の数を増やして作り直すかを相談する"
    )
print(
    f"\n質の確かめに読む例（train 側から乱数で {N_EXAMPLES} 問。線 = 20 問読んで、2 段の問いとして正しいものが 15 問以上）:"
)
# 例は train 側だけから選ぶ（2026-11-21: dev は手元の物差しに使うので読まない。q4x の書き出しに dev の例が 40 問中 9 問あった）。
# TRAIN の順 = 作った順（保存済みから出すときも train.jsonl の順で同じ）
_ex = list(TRAIN)
random.Random(SEED + 5).shuffle(_ex)
if NEW_KINDS:
    # 新しい種類・いまの種類を交互に並べ、それぞれの中は種類ごとに順に 1 問ずつ（新しい種類が先）。
    # どの種類の例も最初の 20 問に出て、新しい種類が 20 問の半分（新しい種類の問いが 10 問以上あれば）
    _by_kind = {}
    for _r in _ex:
        _by_kind.setdefault(_r["answer_kind"], []).append(_r)
    _order_new = [k for k in NEW_KINDS if k in _by_kind]
    _order_old = [k for k in ("記事名", "年月日", "数") if k in _by_kind]

    def _round_robin(kinds):
        return [
            _by_kind[k][i]
            for i in range(max((len(_by_kind[k]) for k in kinds), default=0))
            for k in kinds
            if i < len(_by_kind[k])
        ]

    _nw, _ol = _round_robin(_order_new), _round_robin(_order_old)
    _ex = [r for i in range(max(len(_nw), len(_ol))) for r in _nw[i : i + 1] + _ol[i : i + 1]]
if not SAVED:
    _text_of = {p["a"]["chunk_id"]: p["a"]["text"] for p in PAIRS}
    _text_of.update({b["chunk_id"]: b["text"] for p in PAIRS for b in p["bs"]})
else:
    print("（保存済みから出すので、A・B の本文の抜き書きは省く。配布チャンクを読み込んでいない）")


def around(text, s, width=60):
    k = text.find(s)
    return text[: width * 2] if k < 0 else text[max(0, k - width) : k + len(s) + width]


for _n, _r in enumerate(_ex[:N_EXAMPLES], 1):
    print(
        f"{_n}. {_r['question']} → {_r['answer']}（{_r['answer_kind']}。Y の{'先頭' if _r['is_lead'] else 'ほかの'}チャンク）"
    )
    print(f"   たどる側: {_r['hop1_question']} → {_r['title']} ／ 問う側: {_r['hop2_question']}")
    if not SAVED:
        print(
            f"   A（{_r['bridge_title']}）: …{around(_text_of[_r['bridge_chunk_id']], _r['title'])}…"
        )
        print(f"   B（{_r['title']}）: …{around(_text_of[_r['gold_chunk_id']], _r['answer'])}…")
print(f"\nSYN_Q2 DONE {SYN_ID} {len(QUESTIONS)}")

# %% [markdown]
# ## 終わったらランタイムを解放する
#
# 問いは Drive に保存済み。出力が Drive のノートに保存されるのを待ってから、ランタイムを解放する（GPU の課金を止める）。
# 途中のセルがエラーで止まったときも解放する（`_release_on_error`）。止めたいときは `AUTO_RELEASE = False`

# %%
# [q2_6.1 release]
# 保存のセルの出力が Drive の写しに残らなかったときのために、終わりの目印をここでも出す
if globals().get("QUESTIONS") is not None:
    print(f"SYN_Q2 DONE {SYN_ID} {len(QUESTIONS)}")
if globals().get("AUTO_RELEASE"):
    release_runtime("SYN_Q2 の全部のセルが終わった")
