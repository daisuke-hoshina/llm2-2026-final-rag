# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# # DPO の学習データ: 回答モデルに 1 問 8 通り答えさせ、正解と不正解の組を作る
#
# `sft_data` ノート（`SFT_DATA_ID = "d1"`）が作った問いと資料 10 件を、今の回答モデル（DPO の元にするモデル）に
# 提出用ノートと同じプロンプト・同じ JSON 形式で答えさせる。温度 0 の答え 1 つと、温度 1.0 の答え `N_SAMPLES` 通り。
# 正解（sft_data のラベル）と機械的に照らし、正解と不正解が両方ある問いだけで「良い答え・悪い答え」の組を 1 つ作る。
#
# ## 使い方
#
# 1. ランタイムのタイプ: **A100（なければ L4）**、バージョン **2026.07**
# 2. Colab のシークレットに `HF_TOKEN`（回答モデルの非公開リポジトリを読む）
# 3. **Ctrl+F9**。初回はインストール後に自動で再起動する → **もう一度 Ctrl+F9**
# 4. 最後に `DPO_SAMPLE DONE` が出たら終わり。途中で切れても、もう一度 Ctrl+F9 で続きから
# 5. 回答モデルの作り直し rb の 2 回目（元 g1）: `G1_REVISION` に g1 の sha を書いてから、`tools/sp/mk_dps_g1.py` で `DATA_ID`（m2b・q2wp・dt1）と
#    `BASE_NAME`（g1）の 2 行だけを替えた写しを 3 本作って回す（保存先 dpo/<DATA_ID>-g1。最後に「線 (G2)」の行が出る）
# 6. リランカー r4 の並びの組 r4s-jn4（2026-11-29）: `R4_RERANKER_REVISION` に r4 の sha を書いてから、`tools/sp/mk_dpt_tag.py` で
#    `DATA_ID` の 1 行だけを r4s にした写しを作って回す（`--name DATA_ID`）。答えさせるモデルは自動で jn4。Colab のシークレットは `HF_TOKEN` と
#    `HF_READ_TOKEN`（検索の部分 = 提出用ノートの元のセルが使う）。検索をこのノートでやり直す（[dpo1.2]、sft/r4s に保存）ので、ほかの DATA_ID より長い
#    （A100 か L4 で 2 時間前後の見込み）。途中で切れても、もう一度 Ctrl+F9 で保存済みのシャードの続きから
#
# ## ルール上の注意
#
# - 答えを作るのは自分で学習した Qwen3.5-0.8B の派生モデルだけ（合成データの条件）。正解の判定・組の選び方は機械的
# - データの処理はすべてこの Colab 上で行う

# %%
# [dpo0.1 setup]
import glob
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

os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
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


def cached_wheel_step(src):
    # 提出用ノートの [step0.1] は vLLM の wheel を GitHub のリリース（github.com/.../releases/download/...）から取る。
    # 2026-11-08 にこの URL がプログラムからは 504 を返し続けた（ブラウザからは取れた）。同じファイルを
    # GitHub API のリリースの入口から取り、API が示す SHA-256 と照らしてから Drive に保存し、以後はそこから入れる
    # （中身が同一なので、入る版は提出時と同じ）。提出用ノート自体は変えない
    import hashlib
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


if not (installed("vllm") or "").startswith("0.26.0"):
    with capture_output() as cap:
        res = get_ipython().run_cell(cached_wheel_step(load_steps(BASELINE_NOTEBOOK)["step0.1"]))
    if not res.success or not (installed("vllm") or "").startswith("0.26.0"):
        print(cap.stdout[-3000:])
        raise RuntimeError("インストールに失敗した")
    print("インストール完了。ランタイムを再起動する → 再起動後にもう一度 Ctrl+F9")
    os.kill(os.getpid(), 9)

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
    # セルがエラーで止まったとき。手で止めたとき（KeyboardInterrupt）と、履歴に残さない実行（提出用ノートのセルを借りる実行）では動かない
    err = result.error_before_exec or result.error_in_exec
    if err is None or isinstance(err, KeyboardInterrupt) or not result.info.store_history:
        return
    if globals().get("AUTO_RELEASE"):
        release_runtime("エラーで止まった")


# ここから先のセルがエラーで止まったら解放する（インストール直後の再起動の回は、ここまで来ないので掛からない）
for _cb in list(get_ipython().events.callbacks["post_run_cell"]):
    if getattr(_cb, "__name__", "") == "_release_on_error":
        get_ipython().events.unregister("post_run_cell", _cb)
get_ipython().events.register("post_run_cell", _release_on_error)

import torch

print(
    "GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__, "/ vllm", installed("vllm")
)

# %% [markdown]
# ## 設定

# %%
# [dpo1.1 config]
DATA_ID = "q2wc"  # 2026-11-23 07:20 から既定は q2wc（タグ q2wc-m2b = q2w の train を C の並びで m2b に答えさせる。q3hc は同じノートの写しで。dt1 に戻せば前の既定）。
# 2026-11-22 14:23〜2026-11-23 07:20 の既定は dt1（タグ dt1-m2b、線 100 = 年月日の問い syn/d1 を run048 の並びで m2b に答えさせる。q2wp に戻せば前の既定）。
# 2026-11-22 12:40〜14:23 の既定は q2wp（タグ q2wp-m2b、線 150 = q2w と同じ作り方を run048 の並びでやり直す。q4x に戻せばその前の既定）。
# 2026-11-21 16:50〜2026-11-22 の既定は q4x（タグ q4x-m2b、線 300。q3h に戻せばその前の既定）。sft_data の SFT_DATA_ID（問いと資料 10 件）。c2-q2wr（2026-11-20 05:30 JST に完了）は "c2"、q3x-m2b（23:15 に完了）は "q3x"
# DPO の元にする回答モデル（参照モデル）。v5 が本番で run008 を上回れば v5、そうでなければ v1
# c2-m2b（2026-11-20 02:53 JST に完了、組 968）は m2b。最高が run043 に替わったので q2wr で取り直した（c2-q2wr）。
# q3x-q2wr（2026-11-20 22:08 完了）は組 196 で線 300 に届かなかった（q2wr はこの種類の問いをほとんど解ける）→ q2wr の元の m2b（192c538b）に
# 同じ 1,503 問を答えさせて取り直す = q3x-m2b（ユーザーの決定 2026-11-20 22:2x「前のモデルから学習し直す」。保存先は dpo/q3x-m2b で、q3x-q2wr とは別）
BASE_NAME = "m2b"
# 2 周目: 1 周目の DPO（d1-v1-r1 = cac084a8、run016 0.44352）に d2 を答えさせた。
# 3 周目も dpo1（2 周目 25f89272 は batch025 で 1 周目と差なし）に d4（2 段の合成問いを含む）を答えさせた
# 4 周目: 今の回答モデル dpo3r2（d4-dpo1-r2 = 866bf9eb、run019 / run020）に d5（run020 と同じ HOP2Q tail の資料）を答えさせる
# c1（比較の問いだけ）: 組は答えさせずに作る（CONSTRUCTED）。良い答え = 正解と根拠、悪い答え = もう 1 人の名前とその先頭チャンク /
# 逆の はい・いいえと同じ根拠。全部の問いで 1 組ずつ = 答えの人が上位でも下位でも組がある（「上位の人を答える」では区別できない）。
# 温度 0 の答えは、学習前の振る舞い（正解率・上位の人を答える割合・書式）を見るためだけに取る
# m2c（2026-11-15 合意）: 今の回答モデル m2b（m2b-dpo3r2-r1 = 192c538b、run028 0.50498）に m2c（m2b + 相方・師事・親会社・グループ、
# 血液型・身長・没年）を答えさせる
BASE_MODELS = {
    "v1": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-sft",
        "revision": "257b8c83f5c0b4d21a5ee65535e7d5a6687fb643",
    },
    "clean1": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-sft",
        "revision": "bca273afa1d1efa4cc0d123f59eeb4716a39d5e1",
    },
    "dpo1": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
        "revision": "cac084a84df7ff3ae280bf0fa7c645bb42bcaa61",
    },
    "dpo3r2": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
        "revision": "866bf9ebc7cede77c255b82923dff63286bfe256",
    },
    "m2b": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
        "revision": "192c538bfde7423e9637b82e34de5399c425395d",
    },
    # q2w-m2b-r2（m2b から、書き手で作った 2 段の問いの 219 組で DPO、6 エポック）。本番で最高を超えたら、こちらを元にする
    "q2w2": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
        "revision": "a84fee1164786ce535c6e2f08c71e4bb2e621328",
    },
    # q2wr-m2b-r1（m2b から、書き手の 2 段の問いの 219 組 + 1 位の資料が正しい 1 段の問いの 219 組で DPO）。
    # run043 = 0.6794 で最高（2026-11-19）= ここからの元のモデル
    "q2wr": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
        "revision": "1a96d2e04e8b40e55fb786eaf8efafd8fd6a1685",
    },
}
# g1（2026-11-27、回答モデルの作り直し rb の 1 回目 = dpo_train g1-v1-r1。rag-dpo に置かれる）。2 回目 t1-g1 の組（q2wp-g1・m2b-g1・dt1-g1）を作るときの元。
# sha は決まったら、ここの 1 行だけに 40 桁で書く（dpo_train の G1_REVISION と同じ値）。None のまま BASE_NAME = "g1" で回すと、すぐ下で止まる
G1_REVISION = "47ffa34a084bf9aeb76512338af42e735c2b7bd6"
BASE_MODELS["g1"] = {"model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo", "revision": G1_REVISION}
if BASE_NAME == "g1" and not re.fullmatch(r"[0-9a-f]{40}", G1_REVISION or ""):
    raise RuntimeError(
        "g1 のリビジョンが未設定（G1_REVISION に g1-v1-r1 の sha を 40 桁で書いてから回す）"
    )
# 線 (G2)（g1 のとき。結果を見る前に決めた。画面に出すだけで止めない）: 組が G2_MIN_PAIRS 以上
G2_MIN_PAIRS = 150
# r4s（2026-11-29、ユーザーの決定 = リランカーを学習し直した r4 の並びで、回答モデルを学習し直す）:
#   問い = q2wp-m2b を作った問いと同じ（sft_data の q2wp = syn/q2w の train の書き手の 2 段の問い。dev は読まない。1 段の問いは入っていない）。
#   検索 = 新しい並び（リランカー r4 = daisuke-hoshina/ruri-v3-reranker-310m-rag-ft の新しいリビジョン、選ぶ役 67531783、PAIR = True。
#   ほかは run056 と同じ = 評価ノートの r40pcwp）。sft_data の代わりに、このノートの [dpo1.2] で検索をやり直して sft/r4s に sft_data と同じ形で保存する。
#   答えさせるのは jn4（run056 の回答モデル。BASE_NAME は r4s のとき jn4 になる）。組の作り方は q2wp-m2b とまったく同じ
#   （M2_ALL・GOLD_FALLBACK・JUDGE_CONTAINS、温度 0 + 8 通り）。違うのは資料（検索）と答えさせるモデルだけ。保存先は dpo/r4s-jn4。
#   r4 のリビジョンは決まったら、ここの 1 行だけに 40 桁で書く（main が書く）。None のまま DATA_ID = "r4s" で回すと、すぐ下で止まる（検索も読み込みもしない）
R4_RERANKER_REVISION = "83d6ad9f74d44623e458d74d3ff87d7177103cb4"
BASE_MODELS["jn4"] = {
    "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",
    "revision": "6541dd6cd93f4f2329b1090e012ed1d165b217c1",  # jn4（run056 の回答モデル。保護リビジョン）
}
BASE_NAME = {"r4s": "jn4"}.get(DATA_ID, BASE_NAME)
# True: このノートで検索をやり直す（[dpo1.2]）。RETRIEVE_FROM = 問いを取る sft_data の保存先（sft/<名前>。行の q_id・src_id・問い・X・Y をそのまま使う）
RETRIEVE = DATA_ID in {"r4s"}
RETRIEVE_FROM = {"r4s": "q2wp"}.get(DATA_ID)
if RETRIEVE and not re.fullmatch(r"[0-9a-f]{40}", R4_RERANKER_REVISION or ""):
    raise RuntimeError(
        "リランカー r4 のリビジョンが未設定（R4_RERANKER_REVISION に 40 桁の sha を書いてから回す）。"
        "検索・モデルの読み込みはまだ何もしていない"
    )
# r4: 提出用ノートの RERANKER_CONFIGS["ruri"] と同じ形（kind・max_length）で、model と revision だけ替える
R4_RERANKER = {
    "model": "daisuke-hoshina/ruri-v3-reranker-310m-rag-ft",
    "revision": R4_RERANKER_REVISION,
    "kind": "cross_encoder",
    "max_length": 512,
}
# リランカーに一度に渡す組の数（sft_data の RERANK_BATCH_SIZE と同じ 64。q2wp-m2b の資料もこの値で作った。提出用ノートは 4）
RERANK_BATCH_SIZE = 64
RETRIEVE_SHARD_SIZE = 500  # この問い数ごとに検索して保存する（sft_data の SHARD_SIZE と同じ）
# 検索の設定（提出用ノートの元 Copy of rag_baseline の [step1.1] の 1 行の代入を上書きする）= 評価ノートの r40pcwp（eval_config_b.py の
# _RUN020・_PICKER_B3・_PICKER_B34・_PICKER_B34W・_WIDE・_RUN040・_RUN050・_RUN051 と RETRIEVAL_VARIANTS["r40pcwp"]）を 1 つに書いたもの。
# run055・run056 の検索（PAIR = True）と同じ。リランカーだけは [dpo1.2] で RERANKER を r4 に替える（上書きでは替えられない複数行の辞書のため。
# sft_data が RERANKER の batch_size を替えるのと同じやり方）
RETRIEVAL_OVERRIDES = {
    "HOP2Q": True,
    "HOP2Q_POSITION": "tail",
    "HOP2": False,
    "MAX_CHUNKS_PER_ARTICLE": None,
    "MULTIHOP_LLM": False,
    "QWEN_RERANK": False,
    "HOP2Q_LINK": False,
    "USE_RERANKER": True,
    "RERANKER_NAME": "ruri",
    "RERANK_ENSEMBLE": [],
    "CONTEXT_TOP_K": 10,
    "BRIDGE": True,
    "BRIDGE_ROUTER": None,
    "BRIDGE_PICK": "qwen",
    "BRIDGE_QWEN_MODEL": {
        "model": "daisuke-hoshina/qwen3.5-0.8b-rag-bridge",
        "revision": "67531783860acf1d90a2d64f7c9b2be6f6c7d4a3",
        "max_model_len": 8192,
        "max_new_tokens": 64,
        "gpu_memory_utilization": 0.4,
    },
    "BRIDGE_CHUNK": "rerank",
    "BRIDGE_LEAD": False,
    "BRIDGE_TOP1": True,
    "BRIDGE_MAX_CHUNKS": 100,
    "BRIDGE_SOURCE_TOP": 5,
    "BRIDGE_SCAN_TITLES": 50,
    "BRIDGE_MAX_TITLES": 8,
    "PAIR": True,
}
# 回答モデル（vLLM）に渡す GPU の割合。これまでの値 0.85。r4s は同じノートで検索をした後なので、[dpo1.2] が空いている分に合わせて下げることがある
GEN_GPU_UTIL = 0.85
# m2（「誰の事実か」を追う 2 段の問い。2026-11-15 合意）: 悪い答え = 回答モデルが実際に出した間違い（温度 0 か 8 回の中）、
# 良い答え = 正しく答えた回（無ければ正解と sft_data が付けた答えの資料 = GOLD_FALLBACK）。8 回とも正しい問いは組にしない。
# 正誤は「正解の文字列を含めば正しい」（「何年生まれ」に「1958年3月14日」と答えても正しい）。正解の一部だけの答え
# （正解「静岡県磐田市」に「静岡県」）は良い答えにも悪い答えにも使わない = 悪い答えは別の値だけ（JUDGE_CONTAINS）
# 血液型（m2c）だけは含むかどうかで決められない（「B型」は「AB型」に含まれる）ので、答えから型を取り出して比べる（judge）
# m2c の「落としていた問い」（2026-11-16 合意）: sft_data は「同じ種類の別の値が資料のほかのチャンクにある」問いだけを残した。
# X の資料と答えの資料は 10 件にあるのに、この条件だけで外れた問い（m2c は 744 − 641 = 103）も答えさせる。
# dpo_sample m2c-m2b で、没年の間違い 14 問のうち別の人の没年を写したのは 3 だけ（ほかは別の種類の年）= この条件が無くても間違える。
# True のときは外れた問いだけを答えさせ、保存先を分ける（dpo/<DATA_ID>x-<BASE_NAME>。m2c-m2b の 89 組はそのまま）。
# 検索はやり直さない（sft_data のシャードに資料 10 件が残っている）。m2d = 名前を答える 2 段の問い（syn_m2 の m2d）
# m2cx-m2b（2026-11-16 実行、103 問 → 組 31）は DATA_ID = "m2c"・M2_DROPPED = True。m2d は名前の問いだけなので False
M2_DROPPED = False
# m2e（2026-11-18 合意）: いまの回答モデル m2b（192c538b）に、いまの検索（run037）で作り直した 2 段の問い（sft_data の m2e = m2b + m2c の問い）を答えさせる。
# sft_data が残した問い（同じ種類の別の値が資料にある）と、落としていた問い（X の資料も答えの資料も 10 件にある）の両方を 1 回で答えさせる（M2_ALL）。
# 保存先は dpo/m2e-m2b の 1 つ。線（結果を見る前に決めた）: 組が M2E_MIN_PAIRS 以上（m2b は 186、m2cd は 122）。届かなければ学習の前に相談する
# m2f（2026-11-18 13:00 JST 合意）: m2e と同じ問い・同じ作り方で、資料だけ新しい最高 run040 の検索のもの（sft_data の m2f）。保存先は dpo/m2f-m2b。線も同じ
# q2w（2026-11-18 合意）: いまの回答モデル m2b（192c538b）に、書き手で作った 2 段の問い（sft_data の q2w。検索は run040）を答えさせる。
# たどり方が 7 つの型の外・答えが記事 Y の先頭チャンク以外にもある問い。同じ種類の別の値の条件が無いので「落としていた問い」は無いが、
# 温度 0 の答え・選んだ資料・8 通りの答えを残すために m2e・m2f と同じ通り道（M2_ALL）を使う。保存先は dpo/q2w-m2b。
# 正誤: 年月日・数は「正解の文字列を含めば正しい」、記事名の答え（attr = 名前（記事名））は正解と同じ名前だけを正しいとする（m2d と同じ）。
# 線（結果を見る前に決めた）: 組が M2E_MIN_PAIRS 以上。届かないときは、止めてある m2f の 131 組（dpo/m2f-m2b）と合わせた数で相談する
# q3x（2026-11-20、ユーザーの決定。問う側の質の線（12 / 20）には届かなかったが賭けとして使う）: いまの回答モデル q2wr（1a96d2e0）に、
# 書き手で作った 2 段の問いを 3 倍に増やして規則 9〜13 でふるった問い（sft_data の q3x = syn/q3x の train。検索は run040）を答えさせる。
# 作り方は q2w とまったく同じ（M2_ALL・GOLD_FALLBACK・JUDGE_CONTAINS、温度 0 + 8 通り、資料は sft_data の 10 件）。保存先は dpo/q3x-q2wr。
# q3x-m2b（22:2x）: 答えさせるモデルを m2b に替えただけ（問い・作り方・線は同じ）。保存先は dpo/q3x-m2b
# 線（2026-11-20 に決めた）: 組が 300 以上（q2w は 150）
# q3h（2026-11-21、ユーザーの決定）: 書き手の 1 段の問い（sft_data の q3h = syn/q3x の train の各行の 2 段目の問い hop2_question を、
# いまの検索 run040 にかけたもの。根拠 = Y のチャンクで正解を含む最上位）を m2b（192c538b）に答えさせ、間違いから組を作る
# （いまの 1 段の守りの組 m2r-dpo3r2 = 正解から作った組・検索 run026 の置き換え）。作り方は q3x とまったく同じ
# （M2_ALL・GOLD_FALLBACK・JUDGE_CONTAINS、温度 0 + 8 通りを samples に残す）。保存先は dpo/q3h-m2b。
# まとめの表は問う値ごと（sft_data が m2 の bridge_kind を「1 段」にしている）。
# 線（結果を見る前に決めた）: 組が 100 以上（見込みは 170 前後 = 1 段は正解率が高い）。
# 時間の見込み: q3x-m2b（1,503 問、L4）は 48 分。q3h の問いは 1,723 以下なので、L4 で 1 時間以内
# q4x（2026-11-21、ユーザーの決定「答えの種類を増やす」）: 書き手の 2 段の問いに答えの種類（名前（作品）・名前（人名）・名前（地名）・
# 名前（固有名詞））を足して syn_q2v でふるった問い（sft_data の q4x = syn/q4x の train。検索は run040）を m2b（192c538b）に答えさせる。
# 作り方は q3x とまったく同じ（M2_ALL・GOLD_FALLBACK・JUDGE_CONTAINS、温度 0 + 8 通り）。新しい種類も attr が「名前」で始まるので、
# judge は正解と同じ名前だけを正しいとする（正解を含む長い答え・正解の一部は組に使わない）。保存先は dpo/q4x-m2b。
# 線（2026-11-21 に決めた）: 組が 300 以上（q3x と同じ）。時間の見込み（L4）: 問いは train の 1,999 問のうち sft_data が残した分
# （q3x は 1,723 問 → 1,503 問）なので 1,750 問前後、q3x-m2b の 1,503 問 48 分の割合で約 1 時間
# q2wp（2026-11-22 12:40 ごろ、ユーザーの決定）: q2w-m2b（q2wr の 2 段の組）と同じ作り方を、資料の並びだけ run048
# （2 つ目の記事を選ぶ役 = b34-t1 1813098a）に替えてやり直す。問いは q2w と同じ（sft_data の q2wp = syn/q2w の train を q2w と同じ
# 残す条件で、検索だけ run048 にかけたもの）。答えさせるのは m2b（192c538b）= q2wr の元のモデル（q2w-m2b と同じ）。
# 作り方は q2w とまったく同じ（M2_ALL・GOLD_FALLBACK・JUDGE_CONTAINS、温度 0 + 8 通り、資料は sft_data の 10 件）。違うのは読む場所と保存先だけ:
# 読む = sft/q2wp、保存先 = dpo/q2wp-m2b（sft/q2w・dpo/q2w-m2b は読まない・書かない）。落としていた問いの正解は q2w と同じ syn/q2w/train.jsonl から引く。
# 線（結果を見る前に決めた。2026-11-22）: 組が 150 以上（q2w と同じ数。q2w-m2b は 219 組だった。選ぶ役が良くなった分、m2b の間違いは減りうる）。
# 時間の見込み（L4）: q2w-m2b（811 問）は答えさせるのが 1,328 秒。q2wp も 800 問前後なので、インストールと再起動を入れて 30〜40 分
# dt1（2026-11-22、ユーザーの決定）: 年月日を答える問い（syn_date の syn/d1 の train を、sft_data の dt1 が run048 の並びで検索にかけ、
# 答えの資料 = 答えの記事の先頭チャンクが 10 件にある問い。1 段の date1・year1 と 2 段の date2）を m2b（192c538b）に答えさせる。保存先は dpo/dt1-m2b。
# 教えたいのは「本文の年月日の元号の括弧（「1992年〈平成4年〉8月20日」）を外して答える」の 1 つだけ。正誤は judge_date（下）:
#   年月日を問う問い（date1・date2）= 正解と完全一致 → 正しい / 年だけ・年月だけ（正解の前の部分）→ None（組に使わない）/
#   それ以外（元号の括弧つき・別の日付・ほかの字）→ 誤り。年を問う問い（year1）= 正解「1992年」と完全一致 → 正しい / それ以外 → 誤り
#   （年月日の全体を答えたものも誤り = 歯止めの組）。年だけの答えを悪い方に入れないのは、「長い方が良い」を覚えて年を問う問いを崩さないため。
# 作り方は q2wp と同じ（M2_ALL・GOLD_FALLBACK、温度 0 + 8 通り）。一度も括弧なしで答えない問いは、良い答え = 正解と答えの資料（GOLD_FALLBACK）。
# 線（結果を見る前に決めた。2026-11-22）: 組が 100 以上（届かなければ注意を出す。止めない）。
# 時間の見込み（L4）: 問いは sft_data dt1 が残した分（1,200 問以下）。q3x-m2b（1,503 問）48 分の割合で 40 分前後
# q2wc・q3hc（2026-11-23、ユーザーの決定 = NEXT_SESSION の「案 3」）: C の並び（選んだ 2 つ目の記事の、点が 2 番目に高いチャンクも 3 位に置く）で
# 回答モデルを学習し直すための組。sft_data の q2wc（q2w の train）・q3hc（q3x の train の hop2_question = 書き手の 1 段の問い）を、
# 検索だけ C の並び（_RUN050C）で取り直したもの。答えさせるのは m2b（192c538b）。作り方は q2wp・q3h とまったく同じ
# （M2_ALL・GOLD_FALLBACK・JUDGE_CONTAINS、温度 0 + 8 通り。q3hc の問いは q3h と同じく行の hop2_question）。保存先は dpo/q2wc-m2b・dpo/q3hc-m2b。
# 線（M2E_MIN_PAIRS）は前の q2wp（150）・q3h（100）と同じ値を仮に置いた（main が決める）。まとめに、答えの資料の順位（1・2・3・4・5〜10 位・無い）ごとの
# 問い・温度 0 の正解率・組の表を足す（4 位 = C で押し下げられた資料に答えがある例が何組できたか）。
# 時間の見込み（L4）: q2wp-m2b（811 問）30〜40 分・q3h-m2b（1,713 問）49 分と同じくらい
# r4s（2026-11-29）: 作り方は q2wp とまったく同じ（M2_ALL・GOLD_FALLBACK・JUDGE_CONTAINS・M2_SYN_FILES に q2wp と並べて入れる）。
# 線（M2E_MIN_PAIRS）は q2wp の 150 を仮に置いた（main が決める。jn4 は q2wp の組で 2 回学習済みなので、間違いは m2b より少ないはず）
M2_ALL = DATA_ID in {
    "m2e",
    "m2f",
    "q2w",
    "q3x",
    "q3h",
    "q4x",
    "q2wp",
    "dt1",
    "q2wc",
    "q3hc",
    "r4s",
}
M2E_MIN_PAIRS = {
    "q3x": 300,
    "q3h": 100,
    "q4x": 300,
    "q2wp": 150,
    "dt1": 100,
    "q2wc": 150,
    "q3hc": 100,
    "r4s": 100,  # 2026-11-29 08:0x に main が決めた（線 r4 の (R5)。結果の前。jn4 はこの問いで 2 回学習済みなので q2wp の 150 より低くした）
}.get(DATA_ID, 150)
# C の並びで取り直した組か（まとめに、答えの資料の順位ごとの表を足す）
C_LAYOUT = DATA_ID in {"q2wc", "q3hc"}
# 年月日を答える問いか（正誤を judge_date で決め、まとめに種類 × 書き方の表を出す）
DATE = DATA_ID in {"dt1"}
# 落としていた問いの正解を引く syn の元ファイル（m2e・m2f は sft_data と同じ 2 本）。
# q3h は sft_data が読んだ syn/q3x/train.jsonl（問いはその行の hop2_question）。q3h の答えの資料は X を見ずに付くので
# 「落としていた問い」は出ない（答えの資料が無い問いだけが外れる）が、出たときは下の load_recs が hop2_question と照らす。
# q2wp は sft_data が読んだ syn/q2w/train.jsonl（q2w と同じ問い。問いはその行の question）
M2_SYN_FILES = (
    ["syn/m2b/train.jsonl", "syn/m2c/train.jsonl"]
    if DATA_ID in {"m2e", "m2f"}
    else ["syn/q3x/train.jsonl"]
    if DATA_ID in {"q3h", "q3hc"}  # q3hc も同じ（問いは行の hop2_question）
    else ["syn/q2w/train.jsonl"]
    if DATA_ID in {"q2wp", "q2wc", "r4s"}  # q2wc・r4s も同じ
    else ["syn/d1/train.jsonl"]  # dt1 = syn_date の syn/d1 の train（dev は読まない）
    if DATA_ID == "dt1"
    else [f"syn/{DATA_ID}/train.jsonl"]
)
CONSTRUCTED = DATA_ID in {"c1"}  # True: 組を正解から作る（温度 1.0 で答えさせない）
# c2（2026-11-19 合意の N1）: 種類を広げた比較の問い（sft_data の c2。検索は run040 + PAIR = 問いの 2 記事のチャンクが 1 位と 2 位）を、
# いまの回答モデルに答えさせて組を作る（c1 のように答えさせずに作ることはしない = 実際に出した間違いだけを悪い答えにする）。
# 正誤: 名前の問いは正解と同じ名前だけを正しいとする（m2d と同じ。正解を含む長い答え・正解の一部は組に使わない）、
# はい・いいえは正解を含めば正しい。一度も正しく答えない問いは、良い答え = 正解と sft_data が付けた根拠（GOLD_FALLBACK）。
# まとめに、種類ごとの温度 0 の答えの向き（はい / いいえ、1 人目 / 2 人目）と、組の良い答えの向きを出す
# （回答モデルは「いいえ」を答えず 1 位の人を答えがちなので、間違えた問いだけの組は良い答えが片側に偏る。そろえ方は数を見て決める）。
# 線（結果を見る前に決めた）: 組が CMP_MIN_PAIRS 以上。届かなければ学習の前に相談する
CMP = DATA_ID in {"c2"}
CMP_MIN_PAIRS = 150
GOLD_FALLBACK = DATA_ID in {
    "m2",
    "m2b",
    "m2c",
    "m2d",
    "m2e",
    "m2f",
    "q2w",
    "q3x",
    "q3h",
    "q4x",
    "q2wp",
    "c2",
    "dt1",
    "q2wc",
    "q3hc",
    "r4s",
}
JUDGE_CONTAINS = DATA_ID in {
    "m2",
    "m2b",
    "m2c",
    "m2d",
    "m2e",
    "m2f",
    "q2w",
    "q3x",
    "q3h",
    "q4x",
    "q2wp",
    "c2",
    "q2wc",
    "q3hc",
    "r4s",
}
N_SAMPLES = 0 if CONSTRUCTED else 8  # 温度 1.0 で答えさせる数
SAMPLE_TEMPERATURE = 1.0
SAMPLE_TOP_P = 1.0
SAMPLE_MAX_TOKENS = 128  # 答えは短い。長く続いて切れた答えは読み取れないものとして扱う
SHARD_SIZE = 1000  # この問い数ごとに保存する（途中で切れても続きから）
SEED = 0

WORK_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_work"
DATA_DIR = f"{WORK_DIR}/sft/{DATA_ID}"
TAG = f"{DATA_ID}{'x' if M2_DROPPED and not M2_ALL else ''}-{BASE_NAME}"
OUT_DIR = f"{WORK_DIR}/dpo/{TAG}"
os.makedirs(OUT_DIR, exist_ok=True)
BASE = BASE_MODELS[BASE_NAME]
print("問い:", DATA_DIR, "/ 元のモデル:", BASE_NAME, BASE, "/ 保存先:", OUT_DIR)

# %% [markdown]
# ## 検索をやり直す（r4s だけ。ほかの DATA_ID では何もしない）
#
# sft_data と同じやり方（提出用ノートの元 Copy of rag_baseline の [step1.1]〜[step6.2] を、問いのファイルだけ学習用の問いに差し替えて実行）で、
# `RETRIEVE_FROM`（sft/q2wp）の全部の問いを新しい並び（`RETRIEVAL_OVERRIDES` + リランカー r4）で検索し直す。
# 答えの資料の決め方・残す条件は sft_data の 2 段の問いと同じ（X の記事のチャンクが 10 件にあり、Y の記事のチャンクで正解を含む最上位 = 根拠）。
# 保存は sft_data と同じ形（sft/r4s/shard_*.jsonl。残さない問いも answer = None で残す）。下の [dpo2.1] がこれを読む。
# 前の並び（sft/q2wp）との違いは、答えの資料の順位の表で数だけ出す（問いの文は出さない）


# %%
# [dpo1.2 retrieve]
def apply_overrides(src, overrides):
    # eval_jemhopqa と同じ: "NAME = ..." の 1 行の代入を置き換える。該当行がちょうど 1 つでない・複数行の代入なら止める
    for name, value in overrides.items():
        pattern = re.compile(rf"^{re.escape(name)} = .*$", re.M)
        hits = pattern.findall(src)
        if len(hits) != 1:
            raise ValueError(f"{name} の代入行が {len(hits)} 個ある（1個のみ対応）")
        rhs = hits[0].split("=", 1)[1].split("#", 1)[0]
        if sum(rhs.count(c) for c in "([{") != sum(rhs.count(c) for c in ")]}"):
            raise ValueError(f"{name} は複数行の代入なので上書きできない（1行代入のみ対応）")
        src = pattern.sub(lambda _m, n=name, v=value: f"{n} = {v!r}", src)
    return src


def norm_match(s):  # sft_data と同じ（NFKC と空白の除去）
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


def label_q2(it, contexts):
    # sft_data の label()・m2_check() の、書き手の 2 段の問い（bridge_title あり・distract なし）の枝と同じ:
    # X の記事のチャンクが 10 件にあり、Y の記事のチャンクで正解を含む最上位があれば、それを根拠にする
    x, y, a = norm_match(it["bridge_title"]), norm_match(it["src_title"]), norm_match(it["gold"])
    x_in = any(norm_match(c["title"]) == x for c in contexts)
    rank = next(
        (
            i
            for i, c in enumerate(contexts)
            if norm_match(c["title"]) == y and a in norm_match(c["text"])
        ),
        None,
    )
    chk = {"x_in": x_in, "rank": rank, "distractors": []}
    if not x_in or rank is None:
        return None, None, None, chk
    return it["gold"], contexts[rank]["chunk_id"], rank, chk


def check_record(d, want):
    # 並び（リランカーのリビジョン・検索の上書き）の違うシャードを混ぜない（sft_data の check_retrieval_record と同じ考え）。
    # 最初の回に retrieval_overrides.json を書き、次からはそれと照らして、違えば止める
    want = json.loads(json.dumps(want))
    path = os.path.join(d, "retrieval_overrides.json")
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            prev = json.load(f)
        if prev != want:
            raise RuntimeError(
                f"{d} のシャードは別の並びで作られている。前: {prev} / いま: {want}（保存先を空にする）"
            )
    elif glob.glob(os.path.join(d, "shard_*.jsonl")) + glob.glob(os.path.join(d, "pairs_*.jsonl")):
        raise RuntimeError(f"{d} に、並びの記録が無いシャードがある。混ぜないように止める")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(want, f, ensure_ascii=False, indent=1)


RANK_BUCKETS = ["1 位", "2 位", "3〜5 位", "6〜10 位", "無い"]


def rank_bucket(rank):
    # 答えの資料の順位（0 = 1 位）→ 表の列の名前
    if rank is None:
        return "無い"
    return "1 位" if rank == 0 else "2 位" if rank == 1 else "3〜5 位" if rank <= 4 else "6〜10 位"


if RETRIEVE:
    import gc
    import hashlib
    import math

    from IPython.display import display

    R_FROM = f"{WORK_DIR}/sft/{RETRIEVE_FROM}"
    R_LOG = "/content/dpo_sample_retrieve.log"
    R_RECORD = {
        "from": RETRIEVE_FROM,
        "overrides": RETRIEVAL_OVERRIDES,
        "reranker": dict(R4_RERANKER, batch_size=RERANK_BATCH_SIZE),
    }
    # 1) 問いの出どころを確かめる: sft/q2wp は syn/q2w/train.jsonl だけから作られ（dev・評価の問いは読まない）、そのファイルは作ったときから変わっていない
    if not all(p.endswith("/train.jsonl") for p in M2_SYN_FILES) or len(M2_SYN_FILES) != 1:
        raise RuntimeError(f"書き手で作った問いは train.jsonl だけを読む: {M2_SYN_FILES}")
    with open(os.path.join(R_FROM, "manifest.json"), encoding="utf-8") as f:
        _rman = json.load(f)
    _rsrc = _rman.get("sources", {})
    _rsyn = (_rsrc.get("syn_comp2") or {}).get("urls_sha256") or {}
    with open(os.path.join(WORK_DIR, M2_SYN_FILES[0]), "rb") as f:
        _rsha = hashlib.sha256(f.read()).hexdigest()
    if list(_rsrc) != ["syn_comp2"] or _rsyn.get("path") != M2_SYN_FILES[0]:
        raise RuntimeError(f"{R_FROM} の問いの出どころが {M2_SYN_FILES[0]} だけでない: {_rsrc}")
    if _rsyn.get("sha256") != _rsha:
        raise RuntimeError(f"{M2_SYN_FILES[0]} が {R_FROM} を作ったときと違う（sha256）")
    _rrows = []
    for p in sorted(glob.glob(os.path.join(R_FROM, "shard_*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            _rrows += [json.loads(line) for line in f if line.strip()]
    if (
        len(_rrows) != _rman.get("total")
        or len({r["q_id"] for r in _rrows}) != len(_rrows)
        or {r["source"] for r in _rrows} != {"syn_comp2"}
    ):
        raise RuntimeError(
            f"{R_FROM} のシャードが manifest と合わない（{len(_rrows)} 行 / total {_rman.get('total')}）"
        )
    _rgold = {}
    with open(os.path.join(WORK_DIR, M2_SYN_FILES[0]), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                _rgold[q["q_id"]] = q
    ITEMS_R = []
    for r in _rrows:
        q = _rgold[r["src_id"]]
        # sft_data の load_syn_comp2（書き手の 2 段の問い）と同じ形か。正解は syn の行の answer（sft_data のラベルと同じ）
        if (
            q["type"] != "compositional"
            or not q["bridge_title"]
            or not q["title"]
            or q["question"] != r["question"]
            or q["title"] != r["src_title"]
            or q["bridge_title"] != r["bridge_title"]
            or (r["answer"] is not None and r["answer"] != q["answer"])
        ):
            raise RuntimeError(f"問いの形が sft/{RETRIEVE_FROM} の行と違う: {r['q_id']}")
        ITEMS_R.append(
            {
                **{
                    k: r[k]
                    for k in ("q_id", "source", "src_id", "question", "src_title", "bridge_title")
                },
                "m2": r["m2"],
                "gold": q["answer"],
                "prev_rank": r["gold_rank"] if r["answer"] is not None else None,
            }
        )
    SHARDS_R = [
        ITEMS_R[i : i + RETRIEVE_SHARD_SIZE] for i in range(0, len(ITEMS_R), RETRIEVE_SHARD_SIZE)
    ]
    print(
        f"検索し直す問い: sft/{RETRIEVE_FROM} の {len(ITEMS_R)} 問（{M2_SYN_FILES[0]} の行。前の並びで答えの資料があった問い"
        f" {sum(it['prev_rank'] is not None for it in ITEMS_R)}）/ {len(SHARDS_R)} シャード / 保存先 {DATA_DIR}"
    )
    print("リランカー:", R_RECORD["reranker"])
    check_record(DATA_DIR, R_RECORD)
    check_record(OUT_DIR, R_RECORD)  # 組の保存先も、別の並びの組を混ぜない
    _todo = [
        si
        for si in range(len(SHARDS_R))
        if not os.path.isfile(os.path.join(DATA_DIR, f"shard_{si:03d}.jsonl"))
    ]
    if _todo:
        _hf_own = os.environ.get("HF_TOKEN")
        STEPS_R = load_steps(BASELINE_NOTEBOOK)
        if "Reranker(RERANKER)" not in STEPS_R["step4.2"]:
            raise RuntimeError(
                "提出用ノートの元の [step4.2] が RERANKER からリランカーを作っていない（r4 に替えられない）"
            )
        # 検索用の名前空間（このノートの名前と混ざらない）。セルに IPython の書き方があっても動くよう get_ipython・display を渡す
        _rns = {"__name__": "__main__", "get_ipython": get_ipython, "display": display}

        def run_base_step(tag, src=None):
            # 提出用ノートの元のセルを、検索用の名前空間 _rns で実行する（sft_data の run_step と同じ考え）。出力はログに回す
            t0 = time.time()
            err = None
            with capture_output() as cap:
                try:
                    code = get_ipython().transform_cell(src if src is not None else STEPS_R[tag])
                    exec(code, _rns)
                except Exception as e:  # noqa: BLE001
                    err = e
            log = cap.stdout + cap.stderr
            with open(R_LOG, "a", encoding="utf-8") as f:
                f.write(f"\n===== [{tag}] {time.strftime('%H:%M:%S')}\n{log}")
            if err is not None:
                print("\n".join(log.splitlines()[-40:]))
                raise RuntimeError(
                    f"[{tag}] の実行で失敗した: {err!r}（全出力は {R_LOG}）"
                ) from err
            return time.time() - t0

        run_base_step(
            "step1.1",
            apply_overrides(
                STEPS_R["step1.1"],
                {"RUN_ID": f"sft/{DATA_ID}/_run", "QUESTION_LIMIT": None, **RETRIEVAL_OVERRIDES},
            ),
        )
        _base_rr = _rns["RERANKER"]
        if (_base_rr.get("kind"), _base_rr.get("max_length")) != (
            R4_RERANKER["kind"],
            R4_RERANKER["max_length"],
        ) or _rns.get("WORK_DIR") != WORK_DIR:
            raise RuntimeError(
                f"提出用ノートの元のリランカーの形・作業フォルダが想定と違う: {_base_rr}"
            )
        # [step4.2] がこれで Reranker を作る（本番の並べ替え・BRIDGE・PAIR の採点はどれもこの 1 つのリランカー）
        _rns["RERANKER"] = dict(_base_rr, **R_RECORD["reranker"])
        print("検索の設定: 元の", _base_rr["model"], "→", _rns["RERANKER"])
        run_base_step("step1.2")
        run_base_step("step1.3")
        _ids = {it["q_id"] for it in ITEMS_R}
        for si in _todo:
            shard = SHARDS_R[si]
            t0 = time.time()
            qpath = os.path.join(DATA_DIR, f"_questions_{si:03d}.json")
            with open(qpath, "w", encoding="utf-8") as f:
                json.dump(
                    [{"q_id": it["q_id"], "question": it["question"]} for it in shard],
                    f,
                    ensure_ascii=False,
                )
            _rns["QUESTIONS_PATH"] = qpath  # 提出用ノートの質問ファイルを学習用の問いに差し替える
            run_base_step("step2.1")
            _qs = _rns.get("questions") or []
            if (
                [q["q_id"] for q in _qs] != [it["q_id"] for it in shard]
                or not all(q["q_id"] in _ids for q in _qs)
                or len(_rns["TARGET_QUESTIONS"]) != len(shard)
            ):
                raise RuntimeError("学習用以外の質問が読み込まれた。QUESTIONS_PATH を確認すること")
            for _tag in ("step3.1", "step3.2", "step4.1", "step4.2", "step5.1", "step6.1"):
                run_base_step(_tag)
            run_base_step("step6.2", STEPS_R["step6.2"].rstrip() + ";")
            # [step6.1] が書いた検索の記録で、使ったリランカーが r4 か確かめる（記録に reranker が無い形なら注意だけ出す）
            _cfg_path = os.path.join(_rns["RUN_DIR"], "retrieval_config.json")
            _used = None
            if os.path.isfile(_cfg_path):
                with open(_cfg_path, encoding="utf-8") as f:
                    _used = json.load(f).get("reranker")
            if isinstance(_used, dict):
                if (_used.get("model"), _used.get("revision")) != (
                    R4_RERANKER["model"],
                    R4_RERANKER_REVISION,
                ):
                    raise RuntimeError(f"検索に使ったリランカーが r4 でない: {_used}")
            else:
                print(
                    f"  注意: {_cfg_path} にリランカーの記録が無い（r4 を使ったかは [step4.2] の作り方で見た）"
                )
            _gens = _rns["generation_inputs"]
            if [g["q_id"] for g in _gens] != [it["q_id"] for it in shard]:
                raise RuntimeError("検索の結果の問いの並びが、渡した問いと違う")
            _pair_log = _rns.get("PAIR_LOG", {})
            path = os.path.join(DATA_DIR, f"shard_{si:03d}.jsonl")
            n_keep = 0
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                for it, g in zip(shard, _gens, strict=True):
                    ans, cid, rank, chk = label_q2(it, g["contexts"])
                    rec = {  # sft_data の shard と同じ形
                        "q_id": it["q_id"],
                        "source": it["source"],
                        "src_id": it["src_id"],
                        "question": it["question"],
                        "doc_title": None,
                        "src_title": it["src_title"],
                        "bridge_title": it["bridge_title"],
                        "yn_titles": None,
                        "cmp": None,
                        "probe": None,
                        "pair": _pair_log.get(it["question"]),
                        "m2": it["m2"],
                        "m2_check": chk,
                        "answer": ans,
                        "chunk_id": cid,
                        "gold_rank": rank,
                        "contexts": g["contexts"],
                    }
                    n_keep += ans is not None
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(path + ".tmp", path)
            os.remove(qpath)
            _rns["bm25"] = _rns["reranker"] = None  # 次のシャードの前にメモリを空ける
            _rns["free_gpu"]()
            print(
                f"検索 シャード {si}/{len(SHARDS_R) - 1}: {len(shard)} 問 → 答えの資料あり {n_keep}"
                f"（{time.time() - t0:.0f} s）",
                flush=True,
            )
        # 検索のモデルを全部外してから、回答モデル（vLLM）を起動する。HF のトークンは [step1.3] が替えるので元に戻す
        _rns.clear()
        del _rns
        gc.collect()
        torch.cuda.empty_cache()
        if _hf_own:
            os.environ["HF_TOKEN"] = _hf_own
    # まとめ（数だけ。問いの文は出さない）
    _new = []
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "shard_*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            _new += [json.loads(line) for line in f if line.strip()]
    if [r["q_id"] for r in _new] != [it["q_id"] for it in ITEMS_R]:
        raise RuntimeError(f"{DATA_DIR} のシャードの問いが、検索し直す問いと合わない")
    _prev = {it["q_id"]: it["prev_rank"] for it in ITEMS_R}
    print(
        f"検索し直した: {len(_new)} 問 → 答えの資料と X の資料が 10 件にある問い {sum(r['answer'] is not None for r in _new)}"
        f"（前の並び sft/{RETRIEVE_FROM}: {sum(v is not None for v in _prev.values())}）/ PAIR が当たった問い"
        f" {sum(bool((r.get('pair') or {}).get('titles')) for r in _new)}"
    )
    print(
        f"答えの資料の順位（行 = 前の並び sft/{RETRIEVE_FROM}、列 = 新しい並び。「無い」= 答えの資料か X の資料が 10 件に無い）:"
    )
    print("| 前 \\ 新 | " + " | ".join(RANK_BUCKETS) + " | 合計 |")
    print("|---" * (len(RANK_BUCKETS) + 2) + "|")
    _x = Counter((rank_bucket(_prev[r["q_id"]]), rank_bucket(r["gold_rank"])) for r in _new)
    for _b in RANK_BUCKETS + ["合計"]:
        _cells = [
            sum(v for (a, b), v in _x.items() if (_b == "合計" or a == _b) and b == c)
            for c in RANK_BUCKETS
        ]
        print(f"| {_b} | " + " | ".join(str(v) for v in _cells) + f" | {sum(_cells)} |")
    with open(os.path.join(DATA_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "made_by": "dpo_sample [dpo1.2]",
                "from": RETRIEVE_FROM,
                "sources": _rsrc,
                "retrieval_overrides": RETRIEVAL_OVERRIDES,
                "reranker": R_RECORD["reranker"],
                "total": len(_new),
                "labeled": sum(r["answer"] is not None for r in _new),
                "gold_rank_hist": {
                    str(k): v
                    for k, v in sorted(
                        Counter(r["gold_rank"] for r in _new if r["answer"] is not None).items()
                    )
                },
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    # 回答モデルに渡す GPU の割合: いま空いている分から 0.05 を引いた値まで（これまでの 0.85 を超えない）
    _free, _total = torch.cuda.mem_get_info()
    GEN_GPU_UTIL = min(0.85, math.floor((_free / _total - 0.05) * 100) / 100)
    print(
        f"回答モデルに渡す GPU の割合: {GEN_GPU_UTIL}（空き {_free / 2**30:.1f} / {_total / 2**30:.1f} GiB）"
    )

# %% [markdown]
# ## 問いを読み、提出用ノートのプロンプト・JSON 形式・vLLM の起動を使う


# %%
# [dpo2.1 load]
def load_recs():
    # sft_data が答えの資料を付けた問い（answer がある行）。
    # M2_DROPPED: 逆に、答えの資料が付かなかった m2 の問いのうち、X の資料も答えの資料も 10 件にあるもの
    # （外れた理由が「同じ種類の別の値が資料に無い」だけ）。正解は syn の元ファイルから取り、答えの資料は sft_data の
    # label() と同じ決め方（Y のチャンクで正解を含む最上位 = m2_check の rank）
    rows = []
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "shard_*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    kept = [r for r in rows if r["answer"] is not None]
    if not (M2_DROPPED or M2_ALL):
        return kept
    gold = {}
    for (
        rel
    ) in M2_SYN_FILES:  # q_id は syn の名前（m2b・m2c）を含むので、ファイルをまたいで重ならない
        with open(os.path.join(WORK_DIR, rel), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    q = json.loads(line)
                    gold[q["q_id"]] = q
    out = []
    for r in rows:
        chk = r.get("m2_check")
        if r["answer"] is not None or not chk or not chk["x_in"] or chk["rank"] is None:
            continue
        q = gold[r["src_id"]]
        # q3h の問いは syn の行の 2 段目の問い（hop2_question）
        if (
            chk["distractors"]
            or q["hop2_question" if DATA_ID in {"q3h", "q3hc"} else "question"] != r["question"]
        ):
            raise RuntimeError(f"落としていた問いの形が違う: {r['q_id']}")
        c = r["contexts"][chk["rank"]]
        out.append(dict(r, answer=q["answer"], chunk_id=c["chunk_id"], gold_rank=chk["rank"]))
    if M2_ALL:  # 残した問い + 落としていた問い（どちらか分かるように印を付ける）
        return [dict(r, m2_dropped=False) for r in kept] + [dict(r, m2_dropped=True) for r in out]
    return out


recs = load_recs()
if not recs:
    raise RuntimeError(
        f"{DATA_DIR} に問いが無い。sft_data ノートを SFT_DATA_ID = {DATA_ID!r} で先に実行すること"
    )
print(
    "答えの資料が 10 件にある問い（残した問い + 落としていた問い）:"
    if M2_ALL
    else "落としていた問い（同じ種類の別の値が資料に無い）:"
    if M2_DROPPED
    else "正解が資料にある問い:",
    len(recs),
    dict(Counter(r["source"] for r in recs)),
    dict(Counter("落としていた問い" if r["m2_dropped"] else "残した問い" for r in recs))
    if M2_ALL
    else "",
)

STEPS = load_steps(BASELINE_NOTEBOOK)
_ns = {"__name__": "__main__"}
exec(STEPS["step7.1"], _ns)  # GENERATOR・answer_prompt・SEED など
GENERATOR = dict(_ns["GENERATOR"], **BASE, gpu_memory_utilization=GEN_GPU_UTIL)
_ns["GENERATOR"] = GENERATOR
# [step7.2] の前提（提出用ノートでは前のステップで定義される）
_ns.update(
    os=os,
    json=json,
    re=re,
    time=time,
    torch=torch,
    RUN_DIR=OUT_DIR,
    reranker=None,
    bm25=None,
    free_gpu=lambda: torch.cuda.empty_cache(),
    write_json=lambda path, v: open(path, "w", encoding="utf-8").write(
        json.dumps(v, ensure_ascii=False)
    ),
)
exec(STEPS["step7.2"], _ns)  # answer_schema・parse_answer・VLLMGenerator を定義し、vLLM を起動する
answer_prompt, answer_schema, parse_answer = (
    _ns["answer_prompt"],
    _ns["answer_schema"],
    _ns["parse_answer"],
)
generator = _ns["generator"]
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

_PUNCT = re.compile(
    r"[\s「」『』（）()\[\]【】、。，．,.・:：;；!！?？\"'“”‘’〜~ー-]"
)  # eval_jemhopqa と同じ


def norm(s):
    return _PUNCT.sub("", unicodedata.normalize("NFKC", s or "").lower())


_BLOOD = re.compile(r"(AB|[ABO])型")


def blood_types(s):
    # 文字列に書かれた血液型の集まり（「AB型」は AB だけ。A と B には分けない）
    return set(_BLOOD.findall(unicodedata.normalize("NFKC", s or "").upper()))


def judge(raw, gold, attr=None):
    # 正解 = 答えが正解と一致（表記の揺れを除いて完全一致）。読み取れない答えは None
    # JUDGE_CONTAINS（m2）: 正解を含めば正しい / 正解の一部だけなら None（組に使わない）/ それ以外は間違い
    # 血液型（attr、m2c）: 答えに書かれた型が正解の型 1 つだけ → 正しい / 正解と違う型だけ → 間違い /
    #   正解の型とほかの型の両方 → None。型が書かれていない答え（「B」だけ・別の種類の値）は下の決まりのまま
    # 名前の答え（attr が「名前…」、m2d）: 正解と同じ名前だけを正しいとする。正解を含む長い答え（「俳優の〇〇」）と
    #   正解の一部（姓だけ）は None = 良い答えにも悪い答えにも使わない（長い答えを手本にしない）
    ans, _ = parse_answer(raw)
    if ans is None:
        return None, None
    a, g = norm(ans), norm(gold)
    if JUDGE_CONTAINS:
        if attr and attr.startswith("名前"):
            if a == g:
                return ans, True
            return ans, (None if a and g and (g in a or a in g) else False)
        if attr == "血液型" and blood_types(ans):
            types, gt = blood_types(ans), blood_types(gold)
            if types == gt:
                return ans, True
            return ans, (None if types & gt else False)
        if g and g in a:
            return ans, True
        return ans, (None if a and a in g else False)
    return ans, a == g


def judge_date(raw, gold, attr=None):
    # 年月日の問い（dt1、2026-11-22 ユーザーの決定）の正誤。norm（表記の揺れを除く）して正解と完全一致 → 正しい。
    # 年月日を問う問い（attr 生年月日・没年月日）で、正解の年月日の前の部分（年だけ「1992年」・年月だけ「1992年8月」）と一致 → None
    # （良い答えにも悪い答えにも使わない）。それ以外 → 誤り（元号の括弧つき「1992年〈平成4年〉8月20日」・別の日付・ほかの字。
    # 年を問う問い（attr 生年）で年月日の全体を答えたものも誤り）。読み取れない答えは judge と同じく (None, None)
    ans, _ = parse_answer(raw)
    if ans is None:
        return None, None
    a, g = norm(ans), norm(gold)
    if a == g:
        return ans, True
    if attr != "生年" and a in {g[: i + 1] for i, ch in enumerate(g) if ch in "年月"}:
        return ans, None
    return ans, False


if DATE:
    # 年月日の問い（dt1）は judge_date で正誤を決める（下の答えさせるセル・まとめは judge を呼ぶ。ほかの DATA_ID の judge はそのまま）
    judge = judge_date


# %% [markdown]
# ## 答えさせて、組を作る
#
# 組の選び方（機械的）: 良い答え = 正解の答え（温度 0 の答えが正解ならそれ、無ければ最も多く出た正解の答え）、
# 悪い答え = 不正解の答え（温度 0 の答えが不正解ならそれ、無ければ最も多く出た不正解の答え）。
# 読み取れない答え（途中で切れたもの）は悪い答えに使わない。


# %%
# [dpo3.1 sample]
def constructed_pair(r):
    # c1: 良い答え = 正解と sft_data が付けた根拠。悪い答え = 名前の問いはもう 1 人の名前とその人の先頭チャンク、
    # はい・いいえは逆の答えと同じ根拠（答えだけが違う組）。書式は sft_train の学習データと同じ json.dumps
    c = r["cmp"]
    good = {"answer": r["answer"], "chunk_id": r["chunk_id"]}
    if c["kind"] == "yn":
        bad = {"answer": c["other"], "chunk_id": r["chunk_id"]}
    else:
        other = int(c["chunk_ids"][1 - c["answer_idx"]])
        bad = {
            "answer": c["other"],
            "chunk_id": next(x["chunk_id"] for x in r["contexts"] if int(x["chunk_id"]) == other),
        }
    return json.dumps(good, ensure_ascii=False), json.dumps(bad, ensure_ascii=False)


def chunk_kind(raw, r):
    # 答えが根拠に選んだ資料（記録だけ。組の作り方には使わない）: "same" = sft_data が付けた答えの資料そのもの /
    # "article" = 同じ記事の別のチャンク / "other" = 別の記事 / None = 読み取れない・null
    _, cid = parse_answer(raw)
    try:
        cid = int(cid)
    except (TypeError, ValueError):
        return None
    if cid == int(r["chunk_id"]):
        return "same"
    title = {int(c["chunk_id"]): c["title"] for c in r["contexts"]}
    return "article" if title.get(cid) == title.get(int(r["chunk_id"])) else "other"


def pick(cands, greedy):
    # cands: [(raw, answer)]。温度 0 の答えが含まれていればそれ、無ければ最も多い答え
    if greedy is not None and any(raw == greedy for raw, _ in cands):
        return greedy
    top = Counter(a for _, a in cands).most_common(1)[0][0]
    return next(raw for raw, a in cands if a == top)


SHARDS = [recs[i : i + SHARD_SIZE] for i in range(0, len(recs), SHARD_SIZE)]
for si, shard in enumerate(SHARDS):
    path = os.path.join(OUT_DIR, f"pairs_{si:03d}.jsonl")
    if os.path.isfile(path):
        print(f"シャード {si}: 保存済み。飛ばす")
        continue
    t0 = time.time()
    prompts = [answer_prompt(r["question"], r["contexts"]) for r in shard]
    schemas = [answer_schema(r["contexts"]) for r in shard]
    greedy = generator.generate(prompts, schemas)  # 提出時と同じ設定（温度 0）
    params = (
        []
        if CONSTRUCTED
        else [
            SamplingParams(
                n=N_SAMPLES,
                temperature=SAMPLE_TEMPERATURE,
                top_p=SAMPLE_TOP_P,
                max_tokens=SAMPLE_MAX_TOKENS,
                seed=SEED + si * SHARD_SIZE + i,
                structured_outputs=StructuredOutputsParams(json=s),
            )
            for i, s in enumerate(schemas)
        ]
    )
    outs = (
        [None] * len(shard)
        if CONSTRUCTED
        else generator.llm.chat(
            [[{"role": "user", "content": p}] for p in prompts],
            params,
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    n_pair = 0
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r, g, o in zip(shard, greedy, outs, strict=True):
            attr = (r.get("m2") or {}).get("attr")
            if CMP:  # 名前の問いは「名前」の決まり（正解と同じ名前だけ正しい）、はい・いいえは含めば正しい
                attr = "名前" if r["cmp"]["form"] == "name" else None
            g_ans, g_ok = judge(g, r["answer"], attr)
            samples = [] if CONSTRUCTED else [x.text for x in o.outputs]
            judged = [(raw, *judge(raw, r["answer"], attr)) for raw in [g, *samples]]
            good = [(raw, a) for raw, a, ok in judged if ok]
            bad = [(raw, a) for raw, a, ok in judged if ok is False]
            rec = {
                "q_id": r["q_id"],
                "source": r["source"],
                "question": r["question"],
                "gold": r["answer"],
                "contexts": r["contexts"],
                "gold_rank": r["gold_rank"],
                "greedy": g,
                "greedy_correct": g_ok,
                "n_correct": sum(ok is True for _, _, ok in judged[1:]),
                "n_unreadable": sum(a is None for _, a, _ in judged[1:]),
                "n_partial": sum(a is not None and ok is None for _, a, ok in judged[1:]),
                "chosen": pick(good, g) if good and bad else None,
                "rejected": pick(bad, g) if good and bad else None,
            }
            rec["chosen_from"] = "model" if rec["chosen"] is not None else None
            if GOLD_FALLBACK and bad and not good:
                # 一度も正しく答えない問い: 良い答え = 正解と答えの資料（書式は sft_train と同じ json.dumps）
                rec["chosen"] = json.dumps(
                    {"answer": r["answer"], "chunk_id": r["chunk_id"]}, ensure_ascii=False
                )
                rec["rejected"] = pick(bad, g)
                rec["chosen_from"] = "gold"
            if r.get("m2") is not None:
                rec["m2"], rec["m2_check"] = r["m2"], r["m2_check"]
            if "m2_dropped" in r:  # M2_ALL: 残した問いか、落としていた問いか
                rec["m2_dropped"] = r["m2_dropped"]
                rec["greedy_answer"] = g_ans
                # 資料の選び方（記録だけ）: 温度 0・正しく答えた回・良い答えが選んだ資料と、8 通りの答えそのもの
                rec["greedy_chunk"] = chunk_kind(g, r)
                rec["correct_chunks"] = [chunk_kind(raw, r) for raw, _, ok in judged[1:] if ok]
                rec["chosen_chunk"] = chunk_kind(rec["chosen"], r) if rec["chosen"] else None
                rec["samples"] = samples
            if BASE_NAME == "g1" and r.get("m2") is not None and "m2_dropped" not in r:
                # g1（2026-11-27）: M2_ALL でない m2 の問い（m2b）の行にも、2026-11-18（1908cdb）までの m2 の行と同じ記録を残す。
                # (1) まとめのセル（GOLD_FALLBACK）が greedy_answer を読む（無いと、温度 0 が間違えた問いで KeyError になり、manifest を書く前に止まる）
                # (2) dpo_train t1-g1 の根拠の差し替え（FIX_CHOSEN_CHUNK）が chosen_chunk を読む（無いと、モデルの良い答えが全部差し替わる）。
                # 記録だけで、組（良い答え・悪い答え）は変えない
                rec["greedy_answer"] = g_ans
                rec["greedy_chunk"] = chunk_kind(g, r)
                rec["correct_chunks"] = [chunk_kind(raw, r) for raw, _, ok in judged[1:] if ok]
                rec["chosen_chunk"] = chunk_kind(rec["chosen"], r) if rec["chosen"] else None
                rec["samples"] = samples
            if CONSTRUCTED:
                rec["chosen"], rec["rejected"] = constructed_pair(r)
                rec["cmp"] = r["cmp"]
                rec["greedy_answer"], rec["greedy_chunk_id"] = parse_answer(g)
            if CMP:
                # 比較の問い（c2）: 問いの種類・sft_data の根拠・PAIR の記録と、温度 0 の答え・8 通りの答えを残す
                # （組のそろえ方・数の絞り方は dpo_train の側で決められるように）
                rec["cmp"], rec["chunk_id"], rec["pair"] = r["cmp"], r["chunk_id"], r.get("pair")
                rec["greedy_answer"], rec["greedy_chunk_id"] = parse_answer(g)
                rec["greedy_chunk"] = chunk_kind(g, r)
                rec["chosen_chunk"] = chunk_kind(rec["chosen"], r) if rec["chosen"] else None
                rec["samples"] = samples
            n_pair += rec["chosen"] is not None
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    print(
        f"シャード {si}/{len(SHARDS) - 1}: {len(shard)} 問 → 組 {n_pair}（{time.time() - t0:.0f} s）",
        flush=True,
    )

# %% [markdown]
# ## まとめ

# %%
# [dpo4.1 summary]
rows = []
for p in sorted(glob.glob(os.path.join(OUT_DIR, "pairs_*.jsonl"))):
    with open(p, encoding="utf-8") as f:
        rows += [json.loads(line) for line in f]
print(f"DPO_SAMPLE DONE {TAG}")
print(
    "| 元データ | 問い | 温度 0 の正解率 | 8 通りの正解率 | 組あり | 温度 0 が不正解の組 | 温度 0 が正解の組 |"
)
print("|---|---|---|---|---|---|---|")
for s in sorted({r["source"] for r in rows}):
    rs = [r for r in rows if r["source"] == s]
    pr = [r for r in rs if r["chosen"]]
    _ns = f"{sum(r['n_correct'] for r in rs) / (N_SAMPLES * len(rs)):.3f}" if N_SAMPLES else "-"
    print(
        f"| {s} | {len(rs)} | {sum(bool(r['greedy_correct']) for r in rs) / len(rs):.3f}"
        f" | {_ns} | {len(pr)}"
        f" | {sum(not r['greedy_correct'] for r in pr)} | {sum(bool(r['greedy_correct']) for r in pr)} |"
    )
pairs = [r for r in rows if r["chosen"]]
print(
    "組の合計:",
    len(pairs),
    "/ 読み取れない答えの割合:",
    f"{sum(r['n_unreadable'] for r in rows) / (N_SAMPLES * len(rows)):.3f}" if N_SAMPLES else "-",
)
if BASE_NAME == "g1":  # 線 (G2): t1-g1 に入れる組の数（止めない）
    print(f"線 (G2): 組 {len(pairs)}（決めた線 {G2_MIN_PAIRS} 以上）")
    if len(pairs) < G2_MIN_PAIRS:
        print(f"  注意: 組が線 (G2) {G2_MIN_PAIRS} に届かない。t1-g1 に進む前に相談する")
if CONSTRUCTED:
    # 学習前の振る舞い: 種類ごとの温度 0 の正解率、名前の問いで「上位の人」を答えた割合、温度 0 の答えの書式
    def _kind(r):
        return r["cmp"]["kind"] + "・" + r["gold"] if r["cmp"]["kind"] == "yn" else "名前"

    def _pos(r, cid):
        return next(i for i, c in enumerate(r["contexts"]) if int(c["chunk_id"]) == int(cid))

    print("| 種類 | 問い | 温度 0 の正解率 | 温度 0 の答え（多い順） |")
    print("|---|---|---|---|")
    for k in sorted({_kind(r) for r in rows}):
        rs = [r for r in rows if _kind(r) == k]
        top = Counter(
            r["greedy_answer"]
            if r["cmp"]["kind"] == "yn"
            else ("正解" if r["greedy_correct"] else "その他")
            for r in rs
        ).most_common(4)
        print(
            f"| {k} | {len(rs)} | {sum(bool(r['greedy_correct']) for r in rs) / len(rs):.3f} | {top} |"
        )
    _nm = [r for r in rows if r["cmp"]["kind"] == "first"]
    _upper = 0
    for r in _nm:
        names = [None, None]
        names[r["cmp"]["answer_idx"]], names[1 - r["cmp"]["answer_idx"]] = (
            r["gold"],
            r["cmp"]["other"],
        )
        ranks = [_pos(r, c) for c in r["cmp"]["chunk_ids"]]
        _upper += r["greedy_answer"] == names[ranks.index(min(ranks))]
    if _nm:
        print(
            f"名前の問いで、温度 0 が上位の人の名前を答えた割合: {_upper / len(_nm):.3f}（{len(_nm)} 問）"
        )
    _same = sum(
        r["greedy"].strip()
        == json.dumps(
            {"answer": r["greedy_answer"], "chunk_id": r["greedy_chunk_id"]}, ensure_ascii=False
        )
        for r in rows
    )
    print(
        f"温度 0 の答えが組と同じ書式（json.dumps）: {_same} / {len(rows)}。例: {rows[0]['greedy']!r} / 組: {rows[0]['chosen']!r}"
    )
if GOLD_FALLBACK:
    # m2: 良い答えの出どころ、学習前（温度 0）の外し方 = 資料にある別の値を写したか（an_jem_batch060 の外し方 ①〜③）
    print("良い答えの出どころ:", dict(Counter(r["chosen_from"] for r in pairs)))
    # 記録だけ: 良い答えが正解と同じ字か（「含めば正しい」なので、良い答えが正解より長いことがある。本番は完全一致で数える見込み）
    print(
        "良い答えが正解と完全一致（表記の揺れを除く）:",
        sum(norm(parse_answer(r["chosen"])[0]) == norm(r["gold"]) for r in pairs),
        "/",
        len(pairs),
    )
    print(
        "正解の一部だけの答え（組に使わない）の割合:",
        f"{sum(r['n_partial'] for r in rows) / (N_SAMPLES * len(rows)):.3f}" if N_SAMPLES else "-",
    )

    def _copied(r, ans):
        # 答えが資料の別の値（m2_check の distractors）のどれかと一致・含む（血液型は型が同じかで見る）
        a = norm(ans)
        if r["m2"]["attr"] == "血液型" and blood_types(ans):
            return any(blood_types(ans) & blood_types(v) for _, v in r["m2_check"]["distractors"])
        return bool(a) and any(
            norm(v) in a or a in norm(v) for _, v in r["m2_check"]["distractors"]
        )

    _m = [r for r in rows if r.get("m2")]
    if _m:
        print("| たどる形・問う値 | 問い | 温度 0 の正解率 | 温度 0 が別の値を写した | 組 |")
        print("|---|---|---|---|---|")
    for _key in sorted({(r["m2"]["bridge_kind"], r["m2"]["attr"]) for r in _m}):
        _a = [r for r in _m if (r["m2"]["bridge_kind"], r["m2"]["attr"]) == _key]
        print(
            f"| {_key[0]}・{_key[1]} | {len(_a)} | {sum(bool(r['greedy_correct']) for r in _a) / len(_a):.3f}"
            f" | {sum(r['greedy_correct'] is False and _copied(r, r['greedy_answer'] or '') for r in _a)}"
            f" | {sum(bool(r['chosen']) for r in _a)} |"
        )
    _rej = [parse_answer(r["rejected"])[0] or "" for r in pairs if r.get("m2")]
    if _m:
        print(
            "悪い答えが資料の別の値を写したもの:",
            sum(
                _copied(r, a) for r, a in zip([r for r in pairs if r.get("m2")], _rej, strict=True)
            ),
            "/",
            len(_rej),
        )
    if _m and "greedy_chunk" in _m[0]:
        # 資料の選び方（記録だけ）: 正しく答えたとき、根拠に答えの資料そのものを選んでいるか。本番は資料の番号の一致が半分の点
        print(
            "正しく答えたときに選んだ資料（same = 答えの資料そのもの / article = 同じ記事の別のチャンク / other = 別の記事 / None = 無し）:"
        )
        print(
            "  温度 0:",
            dict(Counter(r["greedy_chunk"] for r in _m if r["greedy_correct"])),
            "/ 8 通り:",
            dict(Counter(k for r in _m for k in r["correct_chunks"])),
        )
        print(
            "  モデルの答えを良い答えにした組:",
            dict(
                Counter(
                    r["chosen_chunk"] for r in pairs if r.get("m2") and r["chosen_from"] == "model"
                )
            ),
            "/ 8 通りの正しい答えに same とそれ以外の両方がある問い:",
            sum(
                "same" in r["correct_chunks"] and any(k != "same" for k in r["correct_chunks"])
                for r in _m
            ),
        )
    # m2c で足した値の正誤の付け方を目で確かめる（血液型・身長は全部、没年・結成年は温度 0 が正しくない問いを 12 問まで）
    # m2d（名前を答える問い）は、温度 0 が正しくない問いを 12 問まで
    _named = sorted({r["m2"]["attr"] for r in _m if r["m2"]["attr"].startswith("名前")})
    # q2w・q3x（書き手で作った問い）の年月日・数も、温度 0 が正しくない問いを 12 問まで
    for _attr, _all in [
        ("血液型", True),
        ("身長", True),
        ("没年", False),
        ("結成年", False),
        ("年月日", False),
        ("数", False),
    ] + [(a, False) for a in _named]:
        _a = [r for r in _m if r["m2"]["attr"] == _attr and (_all or not r["greedy_correct"])]
        if not _a:
            continue
        print(
            f"{_attr}（{'全部' if _all else '温度 0 が正しくない問い'} {len(_a)} 問{'' if _all else '、12 問まで'}）:"
        )
        for r in _a if _all else _a[:12]:
            print(
                f"  - {r['question']} 正解 {r['gold']!r} / 温度 0 {r['greedy_answer']!r} → {r['greedy_correct']}"
                f" / 8 通りの正解 {r['n_correct']} / 悪い {r['rejected']}"
            )
if CMP:
    # 比較の問い（c2）: 種類ごとの温度 0 の正解率、温度 0 の答えの向き、組の数、組の良い答えの向き。
    # 向き = はい・いいえの問いは はい / いいえ / その他、名前の問いは 1 人目 / 2 人目（問いに出てくる順）/ その他
    def _names(r):
        c, names = r["cmp"], [None, None]
        names[c["answer_idx"]], names[1 - c["answer_idx"]] = r["gold"], c["other"]
        return names

    def _side(r, ans):
        if r["cmp"]["form"] == "yn":
            return ans if ans in ("はい", "いいえ") else "その他"
        a, names = norm(ans), _names(r)
        return "1 人目" if a == norm(names[0]) else "2 人目" if a == norm(names[1]) else "その他"

    def _sides(rs, get):
        return dict(sorted(Counter(_side(r, get(r)) for r in rs).items()))

    def _chosen(r):
        return parse_answer(r["chosen"])[0]

    print("| 種類 | 問い | 温度 0 の正解率 | 温度 0 の答えの向き | 組 | 組の良い答えの向き |")
    print("|---|---|---|---|---|---|")
    for k in sorted({r["cmp"]["kind"] for r in rows}):
        rs = [r for r in rows if r["cmp"]["kind"] == k]
        pr = [r for r in rs if r["chosen"]]
        print(
            f"| {k} | {len(rs)} | {sum(bool(r['greedy_correct']) for r in rs) / len(rs):.3f}"
            f" | {_sides(rs, lambda r: r['greedy_answer'])} | {len(pr)} | {_sides(pr, _chosen)} |"
        )
    for _lab, _form in (("名前を答える問い", "name"), ("はい・いいえの問い", "yn")):
        rs = [r for r in rows if r["cmp"]["form"] == _form]
        pr = [r for r in rs if r["chosen"]]
        if rs:
            print(
                f"{_lab}: {len(rs)} 問、温度 0 の正解率 {sum(bool(r['greedy_correct']) for r in rs) / len(rs):.3f}、"
                f"温度 0 の答えの向き {_sides(rs, lambda r: r['greedy_answer'])} / 組 {len(pr)}、良い答えの向き {_sides(pr, _chosen)}"
            )
    # 名前の問いで、温度 0 が「2 人の先頭チャンクのうち上位にあるほうの人」を答えた割合（1 位の人を答えるだけなら 1.0 に近い）
    _nm = [r for r in rows if r["cmp"]["form"] == "name"]

    def _pos(r, cid):
        return next(i for i, c in enumerate(r["contexts"]) if int(c["chunk_id"]) == int(cid))

    _upper = 0
    for r in _nm:
        ranks = [_pos(r, c) for c in r["cmp"]["chunk_ids"]]
        _upper += norm(r["greedy_answer"]) == norm(_names(r)[ranks.index(min(ranks))])
    if _nm:
        print(
            f"名前の問いで、温度 0 が上位の人の名前を答えた割合: {_upper / len(_nm):.3f}（{len(_nm)} 問）"
        )
    print(
        "根拠の資料（温度 0。same = sft_data の根拠そのもの / article = 同じ記事の別のチャンク / other = 別の記事）:",
        dict(Counter(str(r["greedy_chunk"]) for r in rows)),
    )
    print(
        "組の良い答えの向き（全体）:",
        _sides(pairs, _chosen),
        "/ 温度 0 が不正解の組",
        sum(not r["greedy_correct"] for r in pairs),
        "/ 温度 0 が正解の組",
        sum(bool(r["greedy_correct"]) for r in pairs),
    )
    print(f"組 {len(pairs)}（決めた線 {CMP_MIN_PAIRS} 以上）")
    if len(pairs) < CMP_MIN_PAIRS:
        print("  注意: 組が決めた線に届かない。学習に進む前に相談する")
if M2_ALL:
    # 残した問い・落としていた問いごとの温度 0 の正解率と組の数、決めた線
    for _lab, _flag in (("残した問い", False), ("落としていた問い", True)):
        _a = [r for r in rows if bool(r.get("m2_dropped")) == _flag]
        if _a:
            print(
                f"{_lab}: {len(_a)} 問、温度 0 の正解率 {sum(bool(r['greedy_correct']) for r in _a) / len(_a):.3f}、"
                f"組 {sum(bool(r['chosen']) for r in _a)}"
            )

    # 答えの資料の順位ごと（数えるだけで、組の作り方は変えない）: 回答モデルが 1 位以外の資料を読めているか、
    # 外したときに 1 位の資料の値を答えていないかを見る。
    # 「外した問い」= 温度 0 の答えが間違い（正解の一部だけの答え・読み取れない答えは入れない）。
    # 「答えが 1 位の資料に書いてある」= 外した答えの文字列（2 文字以上）が、1 位の資料の記事名か本文にある
    def _greedy_cid(r):
        try:
            return int(parse_answer(r["greedy"])[1])
        except (TypeError, ValueError):
            return None

    def _from_top1(r):
        a, c = norm(r.get("greedy_answer")), r["contexts"][0]
        return len(a) >= 2 and a in norm(c["title"] + c["text"])

    print(
        "| 答えの資料の順位 | 問い | 温度 0 の正解率 | 根拠に答えの資料を選んだ | 根拠に 1 位の資料を選んだ"
        " | 外した問い | うち答えが 1 位の資料に書いてある | 組 |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for _lab, _lo, _hi in (("1 位", 0, 0), ("2 位", 1, 1), ("3〜5 位", 2, 4), ("6〜10 位", 5, 9)):
        _a = [r for r in rows if r.get("gold_rank") is not None and _lo <= r["gold_rank"] <= _hi]
        if not _a:
            continue
        _w = [r for r in _a if r["greedy_correct"] is False]
        print(
            f"| {_lab} | {len(_a)} | {sum(bool(r['greedy_correct']) for r in _a) / len(_a):.3f}"
            f" | {sum(r['greedy_chunk'] == 'same' for r in _a)}"
            f" | {sum(_greedy_cid(r) == int(r['contexts'][0]['chunk_id']) for r in _a)}"
            f" | {len(_w)} | {sum(_from_top1(r) for r in _w)} | {sum(bool(r['chosen']) for r in _a)} |"
        )
    print(f"組 {len(pairs)}（決めた線 {M2E_MIN_PAIRS} 以上）")
    if len(pairs) < M2E_MIN_PAIRS:
        print("  注意: 組が決めた線に届かない。学習に進む前に相談する")
if DATE:
    # 年月日の問い（dt1）: 種類（date1・date2・year1）× 本文の書き方（bracket・plain）ごとの数、悪い答えの形、None にした答え
    _DATE_BRACKET = re.compile(r"\s*[（(〈][^）)〉]*[）)〉]\s*")
    _DATE_LIKE = re.compile(r"[0-9]{1,4}年(?:[0-9]{1,2}月(?:[0-9]{1,2}日)?)?")

    def date_form(r, ans):
        # 悪い答えの形: 元号の括弧つき（括弧を除くと正解）/ year1 で年月日の全体 / 別の日付 / その他
        t = unicodedata.normalize("NFKC", ans or "").strip()
        bare = _DATE_BRACKET.sub("", t)
        if r["m2"]["kind"] == "year1" and re.search(r"[0-9]{1,4}年.*[0-9]{1,2}月[0-9]{1,2}日", t):
            return "year1 で年月日の全体"
        if bare != t and norm(bare) == norm(r["gold"]):
            return "元号の括弧つき"
        if _DATE_LIKE.fullmatch(re.sub(r"\s+", "", bare)):
            return "別の日付"
        return "その他"

    print(
        "\n数えた表: 年月日の問い（種類 × 本文の書き方ごと。正解率 = judge_date で正しい割合、組（正解から）= 良い答えが正解と答えの資料の組）"
    )
    print("| 種類 | 書き方 | 問い | 温度 0 の正解率 | 8 通りの正解率 | 組 | 組（正解から） |")
    print("|---|---|---|---|---|---|---|")
    for _kind in ("date1", "date2", "year1"):
        for _style in ("bracket", "plain"):
            _a = [r for r in rows if r["m2"]["kind"] == _kind and r["m2"]["date_style"] == _style]
            if not _a:
                print(f"| {_kind} | {_style} | 0 | - | - | 0 | 0 |")
                continue
            _p = [r for r in _a if r["chosen"]]
            print(
                f"| {_kind} | {_style} | {len(_a)} | {sum(bool(r['greedy_correct']) for r in _a) / len(_a):.3f}"
                f" | {sum(r['n_correct'] for r in _a) / (N_SAMPLES * len(_a)):.3f}"
                f" | {len(_p)} | {sum(r['chosen_from'] == 'gold' for r in _p)} |"
            )
    print("\n数えた表: 組の悪い答えの形（種類ごと）")
    print("| 種類 | 元号の括弧つき | 別の日付 | year1 で年月日の全体 | その他 |")
    print("|---|---|---|---|---|")
    for _kind in ("date1", "date2", "year1"):
        _f = Counter(
            date_form(r, parse_answer(r["rejected"])[0]) for r in pairs if r["m2"]["kind"] == _kind
        )
        print(
            f"| {_kind} | {_f['元号の括弧つき']} | {_f['別の日付']} | {_f['year1 で年月日の全体']} | {_f['その他']} |"
        )
    print(
        "None にした答え（年月日を問う問いで、年だけ・年月だけ = 組に使わない）: 温度 0",
        {
            k: sum(
                r["greedy_answer"] is not None and r["greedy_correct"] is None
                for r in rows
                if r["m2"]["kind"] == k
            )
            for k in ("date1", "date2")
        },
        "問 / 8 通り",
        {k: sum(r["n_partial"] for r in rows if r["m2"]["kind"] == k) for k in ("date1", "date2")},
        "答え",
    )
if C_LAYOUT:
    # C の並び（q2wc・q3hc）: 答えの資料（sft_data が付けた根拠 = 正解を含む最上位）の順位ごとの 問い・温度 0 の正解率・組
    _BUCKETS = ["1 位", "2 位", "3 位", "4 位", "5〜10 位", "無い"]

    def rank_bucket(rank):
        return "無い" if rank is None else _BUCKETS[min(int(rank), 4)]

    print(
        "\n数えた表: 答えの資料の順位ごとの 問い・温度 0 の正解率・組（4 位 = C で押し下げられた資料に答えがある例）"
    )
    print("| 答えの資料の順位 | 問い | 温度 0 の正解率 | 組 |")
    print("|---|---|---|---|")
    for _b in _BUCKETS:
        _a = [r for r in rows if rank_bucket(r.get("gold_rank")) == _b]
        _acc = f"{sum(bool(r['greedy_correct']) for r in _a) / len(_a):.3f}" if _a else "-"
        print(f"| {_b} | {len(_a)} | {_acc} | {sum(bool(r['chosen']) for r in _a)} |")
    print(f"| 合計 | {len(rows)} | - | {len(pairs)} |")
print(
    "組の正解を含む資料の順位（0 = 1 位）:",
    dict(sorted(Counter(r["gold_rank"] for r in pairs).items())),
)
for r in random.Random(SEED).sample(pairs, min(8, len(pairs))):
    print(
        f"- [{r['source']}] {r['question']}\n    正解 {r['gold']!r} / 良い {r['chosen']} / 悪い {r['rejected']}"
    )
with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(
        {
            "data_id": DATA_ID,
            "base": BASE_NAME,
            "base_model": BASE,
            "n_samples": N_SAMPLES,
            "constructed": CONSTRUCTED,
            "cmp": CMP,
            "gold_fallback": GOLD_FALLBACK,
            "judge_contains": JUDGE_CONTAINS,
            "m2_dropped": M2_DROPPED,
            "m2_all": M2_ALL,
            "temperature": SAMPLE_TEMPERATURE,
            "top_p": SAMPLE_TOP_P,
            "max_tokens": SAMPLE_MAX_TOKENS,
            "questions": len(rows),
            "pairs": len(pairs),
            # dt1: 正誤の決め方（judge_date）。ほかの DATA_ID の manifest は前と同じ
            **({"judge": "judge_date"} if DATE else {}),
            # r4s: 検索をこのノートでやり直した記録（dpo_train のモデルカードが r4 のリビジョンを読む）。ほかの DATA_ID の manifest は前と同じ
            **(
                {
                    "retrieval": {
                        "from": RETRIEVE_FROM,
                        "overrides": RETRIEVAL_OVERRIDES,
                        "reranker": dict(R4_RERANKER, batch_size=RERANK_BATCH_SIZE),
                    }
                }
                if RETRIEVE
                else {}
            ),
        },
        f,
        ensure_ascii=False,
        indent=1,
    )
print("保存先:", OUT_DIR)

# %% [markdown]
# ## 終わったらランタイムを解放する
#
# 組は Drive に保存済み。出力が Drive のノートに保存されるのを待ってから、ランタイムを解放する（GPU の課金を止める）。
# 途中のセルがエラーで止まったときも解放する（`_release_on_error`）。止めたいときは `AUTO_RELEASE = False`

# %%
# [dpo5.1 release]
if globals().get("AUTO_RELEASE"):
    release_runtime("DPO_SAMPLE の全部のセルが終わった")
