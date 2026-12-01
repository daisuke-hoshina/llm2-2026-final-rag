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
# # B: 2 つ目の記事を選ぶ役の学習データを作る
#
# 提出用ノートの BRIDGE は、2 段の問い（「菅野智之が所属する球団のオーナーは誰？」）で、上位 3 件の資料に出てくる記事から
# 2 つ目の記事を 1 つ選び、そのチャンクを 2 位に置く。今の選び方（`BRIDGE_PICK = "rerank"`）は問いの後半（オーナー）に合う
# 別の記事（原辰徳）を選ぶことがある。`BRIDGE_PICK = "qwen"` は Qwen3.5-0.8B に上位 3 件の資料と問いを読ませ、絞った 5 記事から
# 次に調べる記事を選ばせる形で、素の Qwen では今の選び方とほぼ同じだった（batch054: 22 → 23）。この選ぶ役を学習させる。
# このノートは、その学習データを作る（学習は `bridge_train` ノート）。
#
# - **問い**（`BRIDGE_DATA_ID` で決まる）:
#   - `b3w-r4`・`b4w-r4`（2026-11-29〜。ユーザーの決定「選ぶ役は、いつも新しいリランカーで作った候補で学習し直す」）: b3w・b4w（いまの選ぶ役
#     b34w-t1 = `67531783` の学習データ）と同じ問い・同じラベルの付け方・同じ広い形で、**候補を作るときのリランカーだけ**を r4
#     （`daisuke-hoshina/ruri-v3-reranker-310m-rag-ft` の新しいリビジョン。`RERANKER_R4_REVISION` に書く）に替えたもの。
#     提出用ノートの `RERANKER_CONFIGS` に `"ruri_r4"` を 1 行足し、`RERANKER_NAME` をそれにする（検索の並べ替え・BRIDGE の記事とチャンクの採点が r4 になる）。
#     保存先は `bridge/b3w-r4`・`bridge/b4w-r4`（前の b3w・b4w は比べるために読むだけ）
#   - `bjw`（2026-11-24〜。ユーザーの決定「選ぶ役に人の問いを足して学習」）: JEMHopQA の手元評価の 328 問のうち、**学習に回した半分**
#     （`jem_half` が train。an_census で外し方を読んだ半分）の 2 段の問い 60 問。候補の形は b3w・b4w と同じ広い形（1 位の資料の記事も候補）。
#     **評価に使う半分（`jem_half` が eval）の問いは読まない・例にしない**（数えて除き、例の q_id と問いの文でも確かめる）。保存先は `bridge/bjw`
#   - `b3w`・`b4w`（2026-11-23〜。案 2 = 候補の形を広げて選ぶ役を学習し直す）: 問い・ラベルの付け方・使う例の条件は b3・b4 と同じ。
#     違うのは候補の形だけ（「広い形」）= 記事名を拾う資料 `BRIDGE_SOURCE_TOP` 3 → 5（選ぶ役に見せる資料も 5 件になる）・
#     拾う記事 `BRIDGE_SCAN_TITLES` 30 → 50・絞る記事 `BRIDGE_MAX_TITLES` 5 → 8。保存先は `bridge/b3w`・`bridge/b4w`（前の b3・b4 は読むだけ）。
#     まとめに、前の b3・b4 と同じ問いで比べた段ごとの数（正解記事が拾った記事・候補に入ったか）・候補の数・選ぶ役のプロンプトのトークン数を足した
#   - `b4`（2026-11-18〜）: 書き手（問いを書くように学習した Qwen3.5-0.8B の派生モデル）で配布チャンクから作った 2 段の問い（`syn_q2v` ノートの q2w の train）。
#     たどり方が b2・b3 の 7 つの型の外にあり、答えが記事 Y の先頭チャンク以外にもある。候補の作り方は b3 と同じ。数える行を 1 つ足した:
#     正解記事の中で置くチャンクを「記事名 + 書き直した問い（Y の名前を入れた問う側の問い）」で決めたら、答えのチャンクを置ける問いがいくつ増えるか
#   - `b3`（2026-11-17〜。B-2）: 問いは b2 と同じ。違うのは候補の作り方だけ = 1 位の資料の記事も候補の最後に入れる（提出用ノートの `BRIDGE_TOP1 = True`）。
#     答えの記事 Y の別のチャンクが 1 位に来ている問い（b2 では候補から除かれて使えなかった 95 / 1,170 問）も、ラベル = Y の例になる
#   - `b2`（2026-11-16〜）: 配布チャンクから機械的に作った 2 段の問い（`syn_m2` ノートの m2b・m2c。「『A』の監督は何年生まれですか？」）。
#     どの問いも、たどり始めの記事 X と答えの記事 Y が分かっているので、ラベル = Y。手元評価の記事を含む問いは syn_m2 が除いてあり、ここでも確かめる
#   - `b1`（2026-11-14）: JEMHopQA（dev + train）の 2 段の問い（compositional）のうち、手元評価に使う 328 問（正解記事がすべて配布コーパスにある問い。
#     train 半分 167 + eval 半分 161）を除いたもの。使える例が 28 しか無く、学習に進まなかった
# - **資料・候補**: 提出用ノートと同じ検索（run026 で 2 段とみた問いの並び = run020 の設定 + BRIDGE。ここでは判定器なしで全部の問いに）。
#   候補 = BRIDGE が絞った記事（本文に出てくる順）。本番で Qwen に見せるのと同じ資料・候補
# - **ラベル**: 候補のうち、2 つ目の正解記事（b2 = 答えの記事 Y / b1 = JEMHopQA の derivations の主語の 2 つ目以降）。候補に無い問いは使わない
# - **書式**: 提出用ノートの `bridge_qwen_prompt()` で作った文をそのまま保存する（学習と本番で同じ文にするため）
#
# ## 使い方
#
# 1. ランタイムのタイプ: **L4 GPU**、ランタイムのバージョン **2026.07**
#    （b3w-r4・b4w-r4 は、`[bd1.1 config]` の `RERANKER_R4_REVISION` に r4 の 40 桁が書いてあること。仮の値のままだと `[bd1.1]` で止まる）
# 2. **Ctrl+F9**。初回だけ、インストール後にランタイムが止まり、Colab に「セッションがクラッシュしました」と出る（予定どおり）
#    → **もう一度 Ctrl+F9**
# 3. `BRIDGE_DATA DONE` が出たら終わり。そのあと 120 秒待ってランタイムを解放する（GPU の課金を止める。`AUTO_RELEASE = False` で止められる）
#
# ## ルール上の注意
#
# - 読む問いは、配布チャンクから機械的に作った問い（b2・b3・b3w）、配布チャンクから Qwen3.5-0.8B の派生モデルで作った問い（b4・b4w）、JEMHopQA（b1。使用可能データ）だけ。コンペの質問ファイルは読み込まない（`[step2.1]` の前に質問ファイルの場所を
#   この問いのファイルに差し替え、読み込んだ問いがすべてこのノートの問いか確かめてから先へ進む）
# - 手元評価の 328 問は学習に入れない（q_id と問いの文の両方で除いたことを確かめる）。ただし bjw は、そのうち学習に回した半分（167 問）の
#   2 段の問いだけを使う（評価に使う半分 161 問は、問いの文・q_id のどちらでも入っていないことを確かめる）
# - ラベルは機械的に作る（正解記事と候補の記事名の一致）。データの処理はすべてこの Colab 上で行う（ルール 6.2）
# - Qwen はこのノートでは動かさない（検索の後、候補と資料を記録するだけ。広い形では Qwen3.5-0.8B の tokenizer だけを読み、プロンプトのトークン数を数える）

# %%
# [bd0.1 setup]
import glob
import hashlib
import importlib.metadata as md
import json
import os
import re
import time
import urllib.request
from collections import Counter

from google.colab import drive
from IPython.utils.capture import capture_output

# 進捗バーとライブラリのログを抑える。TQDM_DISABLE は使わない（vLLM が 0 除算を起こす）
os.environ.update(
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TRANSFORMERS_VERBOSITY="error",
    VLLM_LOGGING_LEVEL="WARNING",
)

drive.mount("/content/drive", force_remount=False)

# Colab のシークレットの読み込みは、続けて呼ぶと失敗することがある（eval_jemhopqa の batch006）。
# 最初に一度だけ読んで覚えておき、以降はそれを返す。値は表示しない
from google.colab import userdata  # noqa: E402

if not getattr(userdata.get, "_cached", False):
    _secret_cache, _userdata_get = {}, userdata.get

    def _cached_get(name):
        if name not in _secret_cache:
            _secret_cache[name] = _userdata_get(name)
        return _secret_cache[name]

    _cached_get._cached = True
    userdata.get = _cached_get
userdata.get("HF_READ_TOKEN")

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
        rhs = hits[0].split("=", 1)[1].split("#", 1)[0]
        if sum(rhs.count(c) for c in "([{") != sum(rhs.count(c) for c in ")]}"):
            raise ValueError(f"{name} は複数行の代入なので上書きできない（1行代入のみ対応）")
        src = pattern.sub(lambda _m, n=name, v=value: f"{n} = {v!r}", src)
    return src


def apply_overrides_if_present(src, overrides):
    # apply_overrides と同じ。ただし代入行が無い名前は飛ばす（その土台に無い切り替え = 使われない）。上書きした名前のリストも返す
    names = [n for n in overrides if re.search(rf"^{re.escape(n)} = ", src, re.M)]
    return apply_overrides(src, {n: overrides[n] for n in names}), names


def add_reranker(src, name, spec):
    # [step1.1] の RERANKER_NAME の代入行の直前に、RERANKER_CONFIGS[name] = spec の 1 行を足す
    # （RERANKER_CONFIGS の定義の後・RERANKER_NAME の確かめの前）。該当行がちょうど 1 つでなければ止める
    pattern = re.compile(r"^RERANKER_NAME = .*$", re.M)
    hits = list(pattern.finditer(src))
    if len(hits) != 1:
        raise ValueError(f"RERANKER_NAME の代入行が {len(hits)} 個ある（1個のみ対応）")
    head = src[: hits[0].start()]
    if not re.search(r"^RERANKER_CONFIGS = \{", head, re.M):
        raise ValueError("RERANKER_CONFIGS の定義が RERANKER_NAME の代入行より前に無い")
    return head + f"RERANKER_CONFIGS[{name!r}] = {spec!r}\n" + src[hits[0].start() :]


LOG_PATH = (
    "/content/bridge_data_steps.log"  # 提出用ノートのセルの出力はここに書き、画面には出さない
)
# True: 最後のセルまで終わったとき・途中のセルがエラーで止まったときに、ランタイムを解放する（GPU の課金を止める）。
# 保存先は Drive なので、解放しても結果は残る。False: 解放しない（続けて同じランタイムを使うとき）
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


def run_step(tag, src=None):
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
    print(f"  [{tag}] {time.time() - t0:.0f} s")


def cached_wheel_step(src):
    # eval_jemhopqa と同じ。vLLM の wheel を Drive の控えから入れる（無ければ GitHub API から取り、SHA-256 を照らして控える）
    import urllib.parse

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

import torch  # noqa: E402

if not torch.cuda.is_available():
    raise RuntimeError("GPU が無い。ランタイム → ランタイムのタイプを変更 で L4 GPU を選ぶこと")
if not (torch.version.cuda or "").startswith("12"):
    raise RuntimeError(
        f"torch が CUDA {torch.version.cuda} 向けになっている（vLLM は CUDA 12 向け）。"
        "ランタイム → ランタイムのタイプを変更 で、ランタイムのバージョンを 2026.07 にすること"
    )
print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

# 提出用ノートと同じ版を入れる（検索の数値を提出時とそろえるため）
if (installed("vllm") or "").startswith("0.26.0") and installed("sudachidict-core"):
    print("インストール済み。続行する")
    # ここから先のセルがエラーで止まったら解放する（インストール直後の再起動の回には掛けない）
    for _cb in list(get_ipython().events.callbacks["post_run_cell"]):
        if getattr(_cb, "__name__", "") == "_release_on_error":
            get_ipython().events.unregister("post_run_cell", _cb)
    get_ipython().events.register("post_run_cell", _release_on_error)
else:
    run_step("step0.1", cached_wheel_step(STEPS["step0.1"]))
    if not (installed("vllm") or "").startswith("0.26.0"):
        raise RuntimeError("vLLM のインストールに失敗した。上の出力を確認すること")
    print(
        "インストール完了。ランタイムを止める（Colab に「セッションがクラッシュしました」と出るのは予定どおり）"
        " → もう一度 Ctrl+F9"
    )
    os.kill(os.getpid(), 9)

# %% [markdown]
# ## 設定

# %%
# [bd1.1 config]
# 保存先 WORK_DIR/bridge/<BRIDGE_DATA_ID>/。作り直すときは変える。
# b1 = JEMHopQA の 2 段の問い（2026-11-14。使える例 28 で終えた）/ b2 = 機械的に作った 2 段の問い（syn_m2 の m2b・m2c。2026-11-16）/
# b3 = b2 と同じ問いで、候補に 1 位の資料の記事も入れる（B-2、BRIDGE_TOP1。2026-11-17）/
# b4 = 書き手で作った 2 段の問い（syn_q2v の q2w の train。2026-11-18）。候補の作り方は b3 と同じ（run040 の検索）/
# b3w・b4w = b3・b4 と同じ問い・同じラベルの付け方で、候補の形だけを広げたもの（「広い形」。2026-11-23 ユーザーの決定 = 案 2）。
# 1 回の実行で 1 つ作る（b3w が終わったら、ここを "b4w" にしてもう一度。別の枠で並行に実行してもよい = 保存先が別）/
# bjw = JEMHopQA の学習に回した半分（jem_half が train）の 2 段の問い 60 問（2026-11-24 ユーザーの決定 = 選ぶ役に人の問いを足して学習）。
# 候補の形は b3w・b4w と同じ広い形。評価に使う半分（jem_half が eval）の問いは読まない /
# b3w-r4・b4w-r4 = b3w・b4w と同じ問い・同じラベルの付け方・同じ広い形で、候補を作るときのリランカーだけを r4 に替えたもの
# （2026-11-29 ユーザーの決定「選ぶ役は、いつも新しいリランカーで作った候補で学習し直す」。b3w-r4 が終わったら、ここを "b4w-r4" にしてもう一度。
# 別の枠で並行に実行してもよい = 保存先が別）
BRIDGE_DATA_ID = "b3w-r4"
# 広い形の ID → 問い・ラベルの付け方を借りる ID（保存先は広い形の ID のまま = 前の b3・b4 の保存先には書かない）。
# bjw の bj は狭い形で作ったことが無い（比べる前の保存先は無い）
WIDE_OF = {"b3w": "b3", "b4w": "b4", "bjw": "bj", "b3w-r4": "b3", "b4w-r4": "b4"}
BASE_ID = WIDE_OF.get(BRIDGE_DATA_ID, BRIDGE_DATA_ID)
# 候補を作るときのリランカーを替える ID（b3w-r4・b4w-r4 だけ）。r4 = 自分で学習し直したリランカー（ruri-v3-reranker-310m-rag-ft の新しいリビジョン）。
# ★ r4 の学習が終わったら、出た revision（40 桁）をここに書く。仮の値のままだと、このセルで止まる（データの取得・検索の前）
RERANKER_R4_REVISION = "83d6ad9f74d44623e458d74d3ff87d7177103cb4"
# 提出用ノートの RERANKER_CONFIGS の 1 項目と同じ形（kind・max_length・batch_size は "ruri"・"ruri_ft" と同じ）。[bd2.1] で、[step1.1] の
# RERANKER_NAME の代入行の前に RERANKER_CONFIGS["ruri_r4"] = … の 1 行を足し、RERANKER_NAME を "ruri_r4" にする。ここに無い ID は前と同じ（"ruri"）
RERANKER_OF = {
    _i: (
        "ruri_r4",
        {
            "model": "daisuke-hoshina/ruri-v3-reranker-310m-rag-ft",
            "revision": RERANKER_R4_REVISION,
            "kind": "cross_encoder",
            "max_length": 512,
            "batch_size": 4,
        },
    )
    for _i in ("b3w-r4", "b4w-r4")
}
RERANKER_OVERRIDE = RERANKER_OF.get(BRIDGE_DATA_ID)  # (名前, 設定) か None
if RERANKER_OVERRIDE and not re.fullmatch(r"[0-9a-f]{40}", RERANKER_OVERRIDE[1]["revision"]):
    raise RuntimeError(
        f"{BRIDGE_DATA_ID} は候補を r4 のリランカーで作るが、RERANKER_R4_REVISION がまだ仮の値（{RERANKER_R4_REVISION!r}）。"
        "このセルの RERANKER_R4_REVISION に、r4 の学習が出した revision（英小文字と数字の 40 桁）を書いてから、もう一度 Ctrl+F9"
    )
# 比べる前の保存先（まとめの表の「前の」列）。b3w-r4・b4w-r4 は、同じ広い形でリランカーだけが違う b3w・b4w と比べる。ほかは前と同じ（BASE_ID）
PREV_ID = {"b3w-r4": "b3w", "b4w-r4": "b4w"}.get(BRIDGE_DATA_ID, BASE_ID)
# b3w-r4・b4w-r4: b3w・b4w を作ったとき（2026-11-23）の土台で切れていた切り替え（そのあと土台や提出用ノートで既定が変わりうるもの）。
# [step1.1] に 1 行の代入があれば False に上書きし、無ければ飛ばす（その土台に無い = 使われない）。[step1.1] の後に、どれも False かを確かめる。
# ほかの ID では何もしない（前と同じ）
KEEP_OFF = (
    ["PAIR", "BRIDGE_ALIAS", "BRIDGE_SECOND", "BRIDGE_KEEP_CTX", "BRIDGE_CTX_TITLES"]
    if RERANKER_OVERRIDE
    else []
)
SOURCE = (
    "jemhopqa"
    if BASE_ID == "b1"
    else "jem_train"
    if BASE_ID == "bj"
    else "q2"
    if BASE_ID == "b4"
    else "m2"
)
# 配布チャンクから作った 2 段の問い（たどり始めの記事 X・答えの記事 Y・答えのチャンクが分かっている）か
MECH = SOURCE in ("m2", "q2")
# b2・b3 の問い（WORK_DIR からの相対。syn_m2 ノートが作ったもの。router r2・sft_data の m2b / m2c と同じ問い）/
# b4 の問い（syn_q2v ノートが作った q2w。dev は物差しに残すので読まない）
M2_FILES = (
    ["syn/q2w/train.jsonl"] if SOURCE == "q2" else ["syn/m2b/train.jsonl", "syn/m2c/train.jsonl"]
)
SMOKE = False  # True: 問いの先頭 SMOKE_N 問だけ（試運転）。保存先は <BRIDGE_DATA_ID>-smoke
SMOKE_N = 20

# 使用可能データ（コミットを固定。eval_jemhopqa・router と同じ取得元）
JEMHOPQA_URL = (
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/fed5024f4f39f02727e699cb7ccb67935a779a5a"
    "/corpus_ver1.2/{split}_ver1.2.json"
)
# 手元評価の問いの数（eval_jemhopqa の train 半分 / eval 半分）。数が違えば、除く問いの決め方が評価ノートとずれているので止める
HELD_COUNTS = {"train": 167, "eval": 161}

# 検索の設定（eval_config の _RUN020 + BRIDGE = run026 で判定器が 2 段とみた問いの並び。ここでは判定器なしで全部の問いに）。
# BRIDGE_PICK = "qwen" にすると、提出用ノートは候補と資料を BRIDGE_PENDING に残して [step6.1] で Qwen に選ばせる。
# このノートは Qwen を動かさず（bridge_qwen_pick を何もしない関数に差し替える）、BRIDGE_PENDING を記録する。
# Copy of rag_baseline の中身によらず、ここで明示的に上書きする
# 広い形（b3w・b4w だけ）: 記事名を拾う資料の数・拾う記事の数・絞る記事の数（提出用ノートの [step1.1] の 1 行の代入を上書きする）。
# ほかの ID では足さない（前と同じ上書き = 土台の値 資料 3 件・30 記事・5 記事）。置くチャンクを探す範囲 BRIDGE_MAX_CHUNKS は
# 候補の中身（記事・その順・プロンプト）に関係しないので上書きしない
WIDE = (
    {"BRIDGE_SOURCE_TOP": 5, "BRIDGE_SCAN_TITLES": 50, "BRIDGE_MAX_TITLES": 8}
    if BRIDGE_DATA_ID in WIDE_OF
    else {}
)
# 広い形で、選ぶ役のプロンプトのトークン数を数える tokenizer（bridge_train の MODEL_ID / REVISION と同じ。学習した選ぶ役も tokenizer は元のまま）
PICKER_TOKENIZER = ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")
# bridge_train の MAX_LEN（入力 + 出力がこれより長い例は学習から除く）。プロンプトの長さの行で、除かれる例の目安を数える
TRAIN_MAX_LEN = 4000
RETRIEVAL = {
    "HOP2Q": True,
    "HOP2Q_POSITION": "tail",
    "HOP2": False,
    "MAX_CHUNKS_PER_ARTICLE": None,
    "MULTIHOP_LLM": False,
    "QWEN_RERANK": False,
    "HOP2Q_LINK": False,
    "USE_RERANKER": True,
    # b3w-r4・b4w-r4 だけ "ruri_r4"（上の RERANKER_OF）。ほかは前と同じ "ruri"
    "RERANKER_NAME": RERANKER_OVERRIDE[0] if RERANKER_OVERRIDE else "ruri",
    "RERANK_ENSEMBLE": [],
    "CONTEXT_TOP_K": 10,
    "BRIDGE": True,
    "BRIDGE_ROUTER": None,
    "BRIDGE_PICK": "qwen",
    "BRIDGE_CHUNK": "rerank",
    # 先頭チャンクも置く（run039）は、選ぶ役が見る資料（置く前の並び）に関係しないので False に固定する
    "BRIDGE_LEAD": False,
    # b3・b4（と広い形の b3w・b4w、bjw）は True（1 位の資料の記事も候補に入れる = run040）。b1・b2 を作り直すときは前と同じ False
    "BRIDGE_TOP1": BASE_ID in ("b3", "b4", "bj"),
    **WIDE,
}
# 使える問いがこれより少なければ、学習に進む前に相談する（結果を見る前に決めた。b1 は 80、b2 は 300。
# bjw は 45 = 2026-11-24 に subagent が置いた仮の値（an_census の数え上げでは 60 問中 54 問が候補に入る見込み）。main が決めたら書き換える）
MIN_EXAMPLES = 80 if SOURCE == "jemhopqa" else 45 if SOURCE == "jem_train" else 300
# bjw: 学習に回した半分の 2 段の問いの数（評価ノートと同じ規則 = 正解記事が全部コーパスにある 328 問のうち。an_census の記録 60）。違えば止める
JEM_TRAIN_COMP = 60
# b4 で足した線（結果を見る前に決めた）: 正解記事が候補にある問いのうち、置くチャンクを「記事名 + 書き直した問い」で決めると
# 答えのチャンクになる問いが、いまの決め方（記事名 + 元の問い）より REWRITE_MIN_GAIN（1 割）以上多い →
# 2 段目の問いを書き直す役の学習を相談する / 届かなければ、この向きは閉じる
REWRITE_MIN_GAIN = 0.10

OUT_NAME = BRIDGE_DATA_ID + ("-smoke" if SMOKE else "")
print("BRIDGE_DATA_ID:", OUT_NAME, "/ 問い:", SOURCE, "/ 検索:", RETRIEVAL)
if RERANKER_OVERRIDE:
    print(
        f"候補を作るリランカー: {RERANKER_OVERRIDE[0]} = {RERANKER_OVERRIDE[1]['model']}@{RERANKER_OVERRIDE[1]['revision']}"
        f"（{PREV_ID} は提出用ノートの ruri で作った。ほかは {PREV_ID} と同じ作り方）"
    )

# %% [markdown]
# ## 提出用ノートの設定・データ取得を実行し、問いを選ぶ

# %%
# [bd2.1 questions]
_step11 = STEPS["step1.1"]
if RERANKER_OVERRIDE:
    # b3w-r4・b4w-r4: RERANKER_CONFIGS に r4 を 1 行足し（RERANKER_NAME は下の上書きで "ruri_r4" になる）、切れていた切り替えを False に固定する
    _step11 = add_reranker(_step11, *RERANKER_OVERRIDE)
    _step11, KEEP_OFF_FOUND = apply_overrides_if_present(_step11, dict.fromkeys(KEEP_OFF, False))
run_step(
    "step1.1",
    apply_overrides(
        _step11,
        dict(RETRIEVAL, RUN_ID=f"bridge/{OUT_NAME}/_run", QUESTION_LIMIT=None),
    ),
)
if RERANKER_OVERRIDE:
    # 重い処理（データの取得・検索）の前に、r4 の設定が効いているかと、切り替えが切れているかを確かめる
    if (
        RERANKER_CONFIGS.get(RERANKER_OVERRIDE[0]) != RERANKER_OVERRIDE[1]
        or globals().get("RERANKER") != RERANKER_OVERRIDE[1]
    ):
        raise RuntimeError(
            f"リランカーの上書きが効いていない: RERANKER = {globals().get('RERANKER')}（想定 {RERANKER_OVERRIDE[1]}）"
        )
    _on = {k: globals()[k] for k in KEEP_OFF if globals().get(k)}
    if _on:
        raise RuntimeError(
            f"b3w・b4w のときは切れていた切り替えが入っている: {_on}。[step1.1] を確かめること"
        )
    print(
        f"[step1.1] の上書き: RERANKER_CONFIGS[{RERANKER_OVERRIDE[0]!r}] を足して RERANKER_NAME = {RERANKER_NAME!r}"
        f"（ruri = {RERANKER_CONFIGS.get('ruri', {}).get('model')} は使わない）/ False に固定した切り替え {KEEP_OFF_FOUND}"
        f"（土台に無いもの {[k for k in KEEP_OFF if k not in KEEP_OFF_FOUND]}）"
    )
run_step("step1.2")
run_step("step1.3")
_bad = {k: globals()[k] for k, v in RETRIEVAL.items() if globals()[k] != v}
if _bad:
    raise RuntimeError(f"検索設定の上書きが効いていない: {_bad}")
OUT_DIR = os.path.join(WORK_DIR, "bridge", OUT_NAME)
os.makedirs(OUT_DIR, exist_ok=True)
print("保存先:", OUT_DIR)


def jem_half(split, qid):
    # eval_jemhopqa / router と同じ規則（q_id の SHA-1 の偶奇）
    h = int(hashlib.sha1(f"jemhop-half-v1:{split}:{qid}".encode()).hexdigest(), 16)
    return "train" if h % 2 else "eval"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# 配布コーパスの記事名（手元評価の問い = 正解記事がすべてコーパスにある問い、を決めるため。eval_jemhopqa の corpus_titles() と同じ）
CORPUS_TITLES = set()
with open(os.path.join(LOCAL_DATA, "data/ATTRIBUTION.jsonl"), encoding="utf-8") as f:
    for line in f:
        _t = json.loads(line).get("title")
        if _t:
            CORPUS_TITLES.add(_t)
if not CORPUS_TITLES:
    raise RuntimeError("ATTRIBUTION.jsonl に title が無い")

_jem_bytes = {}
for _s in ("dev", "train"):
    with urllib.request.urlopen(JEMHOPQA_URL.format(split=_s)) as r:
        _jem_bytes[_s] = r.read()
_jem = {s: json.loads(b) for s, b in _jem_bytes.items()}


def gold_titles(r):
    # eval_jemhopqa と同じ（derivations の主語を出てくる順に、重ねずに）
    return list(dict.fromkeys(d[0] for d in r["derivations"]))


# 手元評価の問い（eval_jemhopqa の FILTER_IN_CORPUS = True と同じ規則）。q_id と問いの文の両方で除く。
# HELD_TITLES = 手元評価の問いの正解記事（b2 で、これを含む問いが残っていないことを確かめる）
HELD, HELD_TEXTS, HELD_TITLES = Counter(), set(), set()
# bjw: 評価に使う半分の問いの文と q_id（学習の問いに入っていないことを確かめるためだけに使う。中身は使わない）
HELD_EVAL_TEXTS, HELD_EVAL_IDS = set(), set()
for _s, _rows in _jem.items():
    for _r in _rows:
        if all(t in CORPUS_TITLES for t in gold_titles(_r)):
            HELD[jem_half(_s, _r["qid"])] += 1
            HELD_TEXTS.add(_r["question"].strip())
            HELD_TITLES.update(gold_titles(_r))
            if jem_half(_s, _r["qid"]) == "eval":
                HELD_EVAL_TEXTS.add(_r["question"].strip())
                HELD_EVAL_IDS.add(f"jem_{_s}_{_r['qid']}")
if dict(HELD) != HELD_COUNTS:
    raise RuntimeError(
        f"手元評価の問いの数が評価ノートと違う: {dict(HELD)}（想定 {HELD_COUNTS}）。除く問いの決め方を確認すること"
    )

if SOURCE == "q2" and not all(_f.endswith("/train.jsonl") for _f in M2_FILES):
    raise RuntimeError(
        f"書き手で作った問いは train.jsonl だけを読む（dev は物差しに残す）: {M2_FILES}"
    )
ITEMS, DROP, _seen = [], Counter(), set()
for _f in M2_FILES if MECH else []:
    for _r in read_jsonl(os.path.join(WORK_DIR, _f)):
        q = _r["question"].strip()
        x, y = _r.get("bridge_title"), _r.get("title")
        # syn_m2 の行には split がある。書き手で作った問いの行には無い（ファイルが train / dev に分かれている）
        _train = SOURCE == "q2" or _r.get("split") == "train"
        if _r.get("type") != "compositional" or not _train or not x or not y:
            DROP["2 段の問いでない"] += 1
            continue
        if q in HELD_TEXTS or {x, y} & HELD_TITLES:
            DROP["手元評価の問い・記事（除く）"] += 1
            continue
        if q in _seen:
            DROP["同じ文の問いが前にある"] += 1
            continue
        if x not in CORPUS_TITLES or y not in CORPUS_TITLES or x == y:
            DROP["記事がコーパスに無い・X と Y が同じ"] += 1
            continue
        _seen.add(q)
        _item = {
            "q_id": _r["q_id"],
            "question": q,
            "answer": _r["answer"],
            "gold_titles": [x, y],
            "first_in_corpus": True,
            "answer_chunk_ids": [int(c) for c in _r["answer_chunk_ids"]],
            "bridge_kind": _r.get("bridge_kind"),
        }
        if SOURCE == "q2":
            # たどる形の代わりに、答えのチャンクの場所（記事 Y の先頭チャンクか）と答えの種類で分ける。
            # hop2_question = Y の名前が入った問う側の問い（= 書き直した 2 段目の問い。数える行で使う）
            _item["bridge_kind"] = (
                ("先頭チャンク" if _r["is_lead"] else "ほかのチャンク") + "・" + _r["answer_kind"]
            )
            _item["hop2_question"] = _r["hop2_question"].strip()
        ITEMS.append(_item)
for _s, _rows in _jem.items() if SOURCE == "jemhopqa" else []:
    for _r in _rows:
        q = _r["question"].strip()
        g = gold_titles(_r)
        if _r["type"] != "compositional":
            continue
        if all(t in CORPUS_TITLES for t in g) or q in HELD_TEXTS:
            DROP["手元評価の問い（除く）"] += 1
            continue
        if q in _seen:
            DROP["同じ文の問いが前にある"] += 1
            continue
        if len(g) < 2:
            DROP["正解記事が 1 つ"] += 1
            continue
        if not any(t in CORPUS_TITLES for t in g[1:]):
            DROP["2 つ目以降の正解記事がコーパスに無い"] += 1
            continue
        _seen.add(q)
        ITEMS.append(
            {
                "q_id": f"jem_{_s}_{_r['qid']}",
                "question": q,
                "answer": _r["answer"],
                "gold_titles": g,
                "first_in_corpus": g[0] in CORPUS_TITLES,
            }
        )
# bjw: 手元評価の 328 問（正解記事が全部コーパスにある問い）のうち、学習に回した半分の 2 段の問いだけ。評価に使う半分は数えて除く（中身は使わない）
for _s, _rows in _jem.items() if SOURCE == "jem_train" else []:
    for _r in _rows:
        g = gold_titles(_r)
        if _r["type"] != "compositional" or not all(t in CORPUS_TITLES for t in g):
            continue
        if jem_half(_s, _r["qid"]) != "train":
            DROP["評価に使う半分（読まない）"] += 1
            continue
        q = _r["question"].strip()
        if q in HELD_EVAL_TEXTS:
            DROP["評価に使う半分と同じ文の問い（除く）"] += 1
            continue
        if q in _seen:
            DROP["同じ文の問いが前にある"] += 1
            continue
        if len(g) < 2:
            DROP["正解記事が 1 つ"] += 1
            continue
        _seen.add(q)
        ITEMS.append(
            {
                "q_id": f"jem_{_s}_{_r['qid']}",
                "question": q,
                "answer": _r["answer"],
                "gold_titles": g,
                "first_in_corpus": True,
            }
        )
if SOURCE != "jem_train" and any(it["question"] in HELD_TEXTS for it in ITEMS):
    raise RuntimeError("手元評価の問いが学習の問いに入っている")
if SOURCE == "jem_train":
    # 評価に使う半分の問いが 1 問も入っていないこと（q_id・問いの文・jem_half の 3 通りで確かめる）と、問いの数が記録どおりか
    _bad = [
        it["q_id"]
        for it in ITEMS
        if it["q_id"] in HELD_EVAL_IDS
        or it["question"] in HELD_EVAL_TEXTS
        or jem_half(*re.fullmatch(r"jem_(dev|train)_(.+)", it["q_id"]).groups()) != "train"
    ]
    if _bad:
        raise RuntimeError(f"評価に使う半分の問いが学習の問いに入っている: {len(_bad)} 問")
    if (
        len(ITEMS) + sum(v for k, v in DROP.items() if k != "評価に使う半分（読まない）")
        != JEM_TRAIN_COMP
    ):
        raise RuntimeError(
            f"学習に回した半分の 2 段の問いの数が記録と違う: {len(ITEMS)} + 除いた {dict(DROP)}（記録 {JEM_TRAIN_COMP}）。"
            "問いの選び方が評価ノートとずれていないか確かめること"
        )
if len({it["q_id"] for it in ITEMS}) != len(ITEMS):
    raise RuntimeError("q_id が重なっている")
if SMOKE:
    ITEMS = ITEMS[:SMOKE_N]
print(f"手元評価の問い（除く）: {dict(HELD)}")
if MECH:
    print(
        f"{'書き手で作った' if SOURCE == 'q2' else '機械的に作った'} 2 段の問い（{M2_FILES}）で、"
        f"除いた {dict(DROP)} / 使う {len(ITEMS)}"
    )
    print(
        "  答えの場所・種類:" if SOURCE == "q2" else "  たどる形:",
        dict(Counter(it["bridge_kind"] for it in ITEMS).most_common()),
    )
elif SOURCE == "jem_train":
    print(
        f"JEMHopQA の手元評価の 2 段の問いのうち、学習に回した半分 {len(ITEMS)} 問を使う（記録 {JEM_TRAIN_COMP}）。"
        f"除いた {dict(DROP)}（評価に使う半分は数えて除くだけで、中身は使わない）"
    )
else:
    print(f"JEMHopQA の 2 段の問いで、除いた {dict(DROP)} / 使う {len(ITEMS)}")
    print(
        f"  うち 1 つ目の正解記事がコーパスにある {sum(it['first_in_corpus'] for it in ITEMS)}"
        "（無い問いでも、上位の資料に 2 つ目の記事名が出てくれば使える）"
    )
if not ITEMS:
    raise RuntimeError(
        "使う問いが無い。syn_m2 ノート（m2b・m2c）か syn_q2v ノート（q2w）が先に終わっているか確認すること"
    )

# %% [markdown]
# ## 検索して、候補と資料を記録し、ラベルを付ける
#
# `examples.jsonl` = 学習に使う問い（候補に正解記事があるもの。`prompt` は提出用ノートの `bridge_qwen_prompt()` の文、`label` は正解記事）、
# `questions.jsonl` = 全部の問いのまとめ（使えない理由・今の選び方 rerank が選ぶ記事）。
# b2 では、答えのチャンクが分かっているので、問いごとに次も残す（まとめのセルで数える。診断だけの実行は立てない）:
# `ans_rank` = BRIDGE をかける前の 10 件の中の答えのチャンクの順位、`y_top1` = 答えの記事が 1 位の資料の記事（BRIDGE は 1 位の記事を候補から除く）、
# `best_is_answer` = 正解記事を選んだときに置くチャンクが答えのチャンクか、`rerank_chunk_is_answer` = 今の選び方が置くチャンクが答えのチャンクか。
# b3 で足したもの: `label_top1` = 正解記事が、候補に足した 1 位の資料の記事か（`examples.jsonl` にも残す。学習ノートが分けて数える）、
# `y_rank` = 答えの記事のチャンクが BRIDGE の前の 10 件にあるときの最初の順位、`y_text_rank` = 答えの記事の名前が本文にそのまま出てくる最初の資料の順位
# （候補に無い問いが、拾う資料を増やせば届くのか・すでに来ている記事を候補にすれば届くのかを数える。B-3 を作るかの材料）。
# b4 で足したもの: `ans_in_window` = 答えのチャンクが、置くチャンクを探す範囲（答えの記事の先頭 `BRIDGE_MAX_CHUNKS` チャンク）にあるか、
# `rewrite_is_answer` = 正解記事の中で置くチャンクを「記事名 + 書き直した問い（問う側の問い）」で決めたとき、答えのチャンクになるか。
# 広い形（b3w・b4w）で足したもの: `n_scanned` = 本文から拾った記事の数（`BRIDGE_SCAN_TITLES` まで）、
# `prompt_tokens` = 選ぶ役のプロンプトのトークン数（候補がある問いは、使わない問いも。`examples.jsonl` にも残す）。

# %%
# [bd3.1 retrieve-label]
EX_PATH = os.path.join(OUT_DIR, "examples.jsonl")
QSUM_PATH = os.path.join(OUT_DIR, "questions.jsonl")
# b3w-r4・b4w-r4 で保存先に例があるとき: 同じ r4 で作ったものか（例と一緒に書く reranker.json で確かめる。違えば使わずに止める）
RERANKER_RECORD = (
    {"name": RERANKER_OVERRIDE[0], **RERANKER_OVERRIDE[1]} if RERANKER_OVERRIDE else None
)
RR_PATH = os.path.join(OUT_DIR, "reranker.json")
if RERANKER_OVERRIDE and os.path.isfile(EX_PATH):
    _saved = json.load(open(RR_PATH, encoding="utf-8")) if os.path.isfile(RR_PATH) else None
    if _saved != RERANKER_RECORD:
        raise RuntimeError(
            f"{OUT_DIR} に、別のリランカーで作った（か、作りかけの）例がある: {_saved}（いま {RERANKER_RECORD}）。"
            "BRIDGE_DATA_ID を変えるか、その保存先を別の名前に移してから、もう一度 Ctrl+F9"
        )
if os.path.isfile(EX_PATH) and os.path.isfile(QSUM_PATH):
    print("保存済み。検索を飛ばしてまとめだけ出す:", OUT_DIR)
else:
    t0 = time.time()
    _qpath = os.path.join(OUT_DIR, "_questions.json")
    with open(_qpath, "w", encoding="utf-8") as f:
        json.dump(
            [{"q_id": r["q_id"], "question": r["question"]} for r in ITEMS], f, ensure_ascii=False
        )
    QUESTIONS_PATH = _qpath  # 提出用ノートの質問ファイルを JEMHopQA の問いに差し替える（[step1.1] が戻した値を上書き）
    run_step("step2.1")
    _ids = {r["q_id"] for r in ITEMS}
    if (
        not questions
        or len(questions) != len(ITEMS)
        or not all(q["q_id"] in _ids for q in questions)
    ):
        raise RuntimeError(
            "このノートの問い以外の質問が読み込まれた。QUESTIONS_PATH を確認すること"
        )
    for _tag in ("step3.1", "step3.2", "step4.1", "step4.2", "step5.1"):
        run_step(_tag)
    if RERANKER_OVERRIDE and getattr(reranker, "spec", None) != RERANKER_OVERRIDE[1]:
        raise RuntimeError(
            f"[step4.2] が読み込んだリランカーが r4 の設定と違う: {getattr(reranker, 'spec', None)}"
        )
    if "bridge_qwen_prompt" not in globals() or "BRIDGE_PENDING" not in globals():
        raise RuntimeError(
            "提出用ノートに bridge_qwen_prompt() / BRIDGE_PENDING が無い（[step5.1] を確認すること）"
        )

    def bridge_qwen_pick(items):  # noqa: F811
        # Qwen を動かさない（[step6.1] が呼ぶ。候補と資料は BRIDGE_PENDING に残っている）
        return items

    def rewrite_best(title, q2, pend, log):
        # 記事 title の中で置くチャンクを「記事名 + q2」で決め直す。範囲と採点の形は提出用ノートの bridge_place() と同じ
        # （記事の先頭 BRIDGE_MAX_CHUNKS チャンク。1 位の資料の記事のときは、いま 1 位にあるチャンクを除く。同点は chunk_id の小さい方）。
        # 替えるのは問いの文だけ = q2 に元の問いを渡すと、提出用ノートが置くチャンク（pend["best"][title]）と同じになる
        skip = pend["contexts"][0]["chunk_id"] if title == log.get("top1_title") else None
        chunks = get_chunks([cid for cid in TITLE_CHUNKS[title][:BRIDGE_MAX_CHUNKS] if cid != skip])
        s = reranker.score_pairs(
            [(title + " " + q2, c["title"] + "\n" + c["text"]) for c in chunks]
        )
        return min(zip(s, chunks, strict=True), key=lambda x: (-x[0], x[1]["chunk_id"]))[1]

    if WIDE:
        # 広い形: 選ぶ役のプロンプトのトークン数を数える（提出用ノートの bridge_qwen_pick が vLLM の llm.chat に渡すのと同じ形 =
        # user 1 発話を chat template に通し、enable_thinking=False。bridge_train の build() の入力の前半と同じ数え方）。切り詰めはしない
        from transformers import AutoTokenizer

        _picker_tok = AutoTokenizer.from_pretrained(
            PICKER_TOKENIZER[0], revision=PICKER_TOKENIZER[1]
        )

        def picker_tokens(prompt):
            text = _picker_tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return len(_picker_tok(text, add_special_tokens=False)["input_ids"])

    run_step("step6.1")
    # [step6.2] は最後の式の値（全資料）を表示して重いので、末尾に ; を付けて表示を止める
    run_step("step6.2", STEPS["step6.2"].rstrip() + ";")
    # BRIDGE をかける前の並び（bridge_qwen_pick を差し替えたので、generation_inputs は置く前のまま）
    _ctx = {g["question"]: g["contexts"] for g in generation_inputs}

    examples, qsum = [], []
    for r in ITEMS:
        q = r["question"]
        seconds = r["gold_titles"][1:]
        log = BRIDGE_LOG.get(q, {})
        pend = BRIDGE_PENDING.get(q)
        order = pend["order"] if pend else []
        label = next((t for t in order if t in seconds), None)
        why = (
            "使う"
            if label
            else "拾った記事が無い"
            if not log.get("candidates")
            else "絞った記事に正解記事が無い（拾った記事にはある）"
            if any(t in seconds for t in log.get("candidates", []))
            else "拾った記事に正解記事が無い"
        )
        extra = {}
        if "answer_chunk_ids" in r:  # b2: 答えのチャンクが分かっている
            _ans, _c = set(r["answer_chunk_ids"]), _ctx.get(q, [])
            _rt = log.get("rerank_title")
            extra = {
                "bridge_kind": r["bridge_kind"],
                "ans_rank": next(
                    (i + 1 for i, c in enumerate(_c) if int(c["chunk_id"]) in _ans), None
                ),
                "y_top1": bool(_c) and _c[0]["title"] in seconds,
                "label_top1": bool(label) and label == log.get("top1_title"),
                "y_rank": next((i + 1 for i, c in enumerate(_c) if c["title"] in seconds), None),
                "y_text_rank": next(
                    (i + 1 for i, c in enumerate(_c) if any(t in c["text"] for t in seconds)), None
                ),
                "best_is_answer": int(pend["best"][label][1]["chunk_id"]) in _ans
                if label
                else None,
                "rerank_chunk_is_answer": int(pend["best"][_rt][1]["chunk_id"]) in _ans
                if pend and _rt in pend["best"]
                else None,
            }
            if why == "拾った記事に正解記事が無い" and extra["y_top1"]:
                why = "正解記事が 1 位の資料の記事（候補から除かれる）"
            if "hop2_question" in r:  # b4: 書き直した問いで置くチャンクを決めたら
                extra["ans_in_window"] = any(
                    int(c) in _ans for c in TITLE_CHUNKS.get(seconds[0], [])[:BRIDGE_MAX_CHUNKS]
                )
                extra["rewrite_is_answer"] = (
                    int(rewrite_best(label, r["hop2_question"], pend, log)["chunk_id"]) in _ans
                    if label
                    else None
                )
        if WIDE:
            # 広い形: 拾った記事の数と、選ぶ役のプロンプトのトークン数（候補がある問いは全部 = 本番で選ぶ役が読む形。無い問いは None）
            extra["n_scanned"] = len(log.get("candidates", []))
            extra["prompt_tokens"] = (
                picker_tokens(bridge_qwen_prompt(q, pend["contexts"][:BRIDGE_SOURCE_TOP], order))
                if pend
                else None
            )
        qsum.append(
            {
                "q_id": r["q_id"],
                "question": q,
                "gold_titles": r["gold_titles"],
                "first_in_corpus": r["first_in_corpus"],
                "why": why,
                "order": order,
                "label": label,
                "rerank_title": log.get("rerank_title"),
                **extra,
            }
        )
        if label is None:
            continue
        top = pend["contexts"][:BRIDGE_SOURCE_TOP]
        examples.append(
            {
                "q_id": r["q_id"],
                "question": q,
                "answer": r["answer"],
                "gold_titles": r["gold_titles"],
                "order": order,
                "label": label,
                "label_pos": order.index(
                    label
                ),  # 0 始まり。候補は本文に出てくる順（1 位の資料の記事は最後）
                "label_top1": label
                == log.get("top1_title"),  # 正解記事が、候補に足した 1 位の資料の記事
                "rerank_title": log.get("rerank_title"),
                "top_chunk_ids": [int(c["chunk_id"]) for c in top],
                "prompt": bridge_qwen_prompt(q, top, order),
                # 広い形だけ: 選ぶ役のプロンプトのトークン数（b1〜b4 の例の形は前と同じ）
                **({"prompt_tokens": extra["prompt_tokens"]} if WIDE else {}),
            }
        )
    if RERANKER_OVERRIDE:
        with open(RR_PATH, "w", encoding="utf-8") as f:
            json.dump(RERANKER_RECORD, f, ensure_ascii=False, indent=1)
    write_jsonl(EX_PATH, examples)
    write_jsonl(QSUM_PATH, qsum)
    os.remove(_qpath)
    bm25 = reranker = None
    free_gpu()
    print(f"検索とラベル付け: {len(qsum)} 問 → 使う {len(examples)}（{time.time() - t0:.0f} s）")

# %% [markdown]
# ## まとめ

# %%
# [bd4.1 summary]
QSUM = read_jsonl(QSUM_PATH)
EXAMPLES = read_jsonl(EX_PATH)


def prompt_fn_from_steps(steps):
    # 提出用ノートの [step5.1] から bridge_qwen_prompt() の定義だけを取り出す（保存済みで検索を飛ばしたときも書式の型を出すため）
    import ast

    src = steps["step5.1"]
    node = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "bridge_qwen_prompt"
    )
    ns = {}
    exec(ast.get_source_segment(src, node), ns)
    return ns["bridge_qwen_prompt"]


# 本番と同じ書式か（学習ノートで照らすため、書式の型を残す）
_fn = prompt_fn_from_steps(STEPS)
_template = _fn("{質問}", [{"title": "{記事名}", "text": "{本文}"}], ["{候補1}", "{候補2}"])
_head = _template.split("資料:")[0]
if any(not e["prompt"].startswith(_head) for e in EXAMPLES):
    raise RuntimeError("保存した例の書式が、いまの提出用ノートの bridge_qwen_prompt() と違う")
_why = Counter(q["why"] for q in QSUM)
_n_ex = len(EXAMPLES)
_rr_ok = sum(e["rerank_title"] == e["label"] for e in EXAMPLES)
_pos = Counter(e["label_pos"] for e in EXAMPLES)
_ncand = Counter(len(e["order"]) for e in EXAMPLES)
MANIFEST = {
    "bridge_data_id": OUT_NAME,
    "baseline_notebook": BASELINE_NOTEBOOK,
    "baseline_code_sha1": hashlib.sha1(
        "".join(STEPS[k] for k in sorted(STEPS)).encode()
    ).hexdigest()[:12],
    "retrieval": RETRIEVAL,
    "source": SOURCE,
    "m2_files": M2_FILES if MECH else None,
    "jemhopqa": {
        "url": JEMHOPQA_URL,
        "sha256": {s: hashlib.sha256(b).hexdigest() for s, b in _jem_bytes.items()},
    },
    "held_out": dict(HELD),
    "dropped": dict(DROP),
    "smoke": SMOKE,
    "questions": len(QSUM),
    "why": dict(_why),
    "examples": _n_ex,
    "rerank_correct": _rr_ok,
    "label_pos": {str(k): v for k, v in sorted(_pos.items())},
    "prompt_template": _template,
    "prompt_template_sha1": hashlib.sha1(_template.encode()).hexdigest()[:12],
}
if RERANKER_OVERRIDE:
    # b3w-r4・b4w-r4: 候補を作ったリランカー（bridge_train が、決めた r4 と同じかを確かめる）と、False に固定した切り替え（土台にあったもの）
    MANIFEST.update(reranker=RERANKER_RECORD, kept_off=KEEP_OFF_FOUND)
if SOURCE == "jem_train":
    # bjw: 学習に回した半分だけから作ったことを残す（bridge_train が確かめる）。評価に使う半分は数えて除いた数だけ
    MANIFEST.update(
        jem_half="train",
        jem_train_comp=JEM_TRAIN_COMP,
        eval_half_dropped=DROP.get("評価に使う半分（読まない）", 0),
    )
with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(MANIFEST, f, ensure_ascii=False, indent=1)

print(f"BRIDGE_DATA DONE {OUT_NAME}")
print(f"問い {len(QSUM)}: {dict(_why)}")
print(
    f"使う例 {_n_ex}: 今の選び方 rerank が正解記事を選ぶ {_rr_ok}（{_rr_ok / max(1, _n_ex):.1%}）"
)
print(
    "正解記事の候補の中の位置（0 = 本文に最初に出てくる）:",
    dict(sorted(_pos.items())),
    "/ 候補の数:",
    dict(sorted(_ncand.items())),
)
if _n_ex < MIN_EXAMPLES:
    print(f"注意: 使える例が {MIN_EXAMPLES} より少ない。学習に進む前に相談する")
print("例（問い → 正解記事 / rerank が選ぶ記事 / 候補）:")
for e in EXAMPLES[:8]:
    print(f"- {e['question']} → {e['label']} / {e['rerank_title']} / {e['order']}")
print(f"書式の型（sha1 {MANIFEST['prompt_template_sha1']}）:\n{_template}")
print("保存先:", OUT_DIR)

if MECH:
    # 一緒に数える: 2 つ目の記事の選び違いが、選ぶ役で直せる形かどうか（答えのチャンクが 10 件に入るかの見立て）
    _top_k = RETRIEVAL["CONTEXT_TOP_K"]

    def _kept(q):
        # BRIDGE の前から答えのチャンクがあり、1 件置いても押し出されない（最後の 1 件でない）
        return q["ans_rank"] is not None and q["ans_rank"] < _top_k

    _n = len(QSUM)
    _use = [q for q in QSUM if q["label"]]
    _rr = [q for q in _use if q["rerank_title"] == q["label"]]
    _now = sum(_kept(q) or bool(q["rerank_chunk_is_answer"]) for q in QSUM)
    _ceil = sum(_kept(q) or bool(q["best_is_answer"]) for q in QSUM)
    M2_COUNTS = {
        "questions": _n,
        "ans_before_bridge": sum(q["ans_rank"] is not None for q in QSUM),
        "usable": len(_use),
        "usable_rerank_right": len(_rr),
        "usable_rerank_wrong": len(_use) - len(_rr),
        "best_is_answer": sum(bool(q["best_is_answer"]) for q in _use),
        "est_now": _now,
        "est_perfect_picker": _ceil,
    }
    # b3（B-2）: 正解記事が、候補に足した 1 位の資料の記事である例と、そのとき置くチャンクが答えのチャンクである数
    _t1 = [q for q in _use if q.get("label_top1")]
    _t1_ok = sum(bool(q["best_is_answer"]) for q in _t1)
    # 候補に正解記事が無い問い: 答えの記事のチャンクがすでに 10 件にある / 記事名が 4〜5 位の資料の本文にある（どちらも B-3 の材料）
    _miss = [q for q in QSUM if not q["label"]]
    _miss_y_in_top = sum(q.get("y_rank") is not None for q in _miss)
    _miss_text_45 = sum(q.get("y_text_rank") in (4, 5) for q in _miss)
    _miss_text_any = sum(q.get("y_text_rank") is not None for q in _miss)
    if RETRIEVAL.get("BRIDGE_TOP1"):
        M2_COUNTS.update(
            {
                "usable_label_top1": len(_t1),
                "label_top1_best_is_answer": _t1_ok,
                "miss": len(_miss),
                "miss_y_in_top": _miss_y_in_top,
                "miss_y_text_rank_4_5": _miss_text_45,
                "miss_y_text_any": _miss_text_any,
            }
        )
    MANIFEST["m2_counts"] = M2_COUNTS
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(MANIFEST, f, ensure_ascii=False, indent=1)
    print(
        f"\n[{SOURCE}] {'書き手で作った' if SOURCE == 'q2' else '機械的な'} 2 段の問い {_n} 問（BRIDGE は全部の問いに）"
    )
    print(
        f"  BRIDGE をかける前から答えのチャンクが {_top_k} 件にある: {M2_COUNTS['ans_before_bridge']}"
        f"（{M2_COUNTS['ans_before_bridge'] / _n:.3f}）"
    )
    print("| 区分 | 問数 | 割合 |")
    print("|---|---|---|")
    print(f"| 使う: 今の選び方 rerank も正解記事 | {len(_rr)} | {len(_rr) / _n:.3f} |")
    print(
        f"| 使う: rerank は別の記事（選ぶ役で直せる） | {len(_use) - len(_rr)} | {(len(_use) - len(_rr)) / _n:.3f} |"
    )
    for _k, _v in sorted(_why.items(), key=lambda kv: -kv[1]):
        if _k != "使う":
            print(f"| {_k} | {_v} | {_v / _n:.3f} |")
    print(
        f"  正解記事を選んだときに置くチャンクが答えのチャンク: {M2_COUNTS['best_is_answer']} / {len(_use)}"
    )
    print(
        f"  答えのチャンクが {_top_k} 件に入る問いの見立て: 今の選び方 {_now}（{_now / _n:.3f}）"
        f" → 選ぶ役が全部正しく選んだとき {_ceil}（{_ceil / _n:.3f}）"
    )
    if RETRIEVAL.get("BRIDGE_TOP1"):
        print(
            f"  [B-2] 正解記事が、候補に足した 1 位の資料の記事である例: {len(_t1)}"
            f"（うち、選んだときに置くチャンクが答えのチャンク {_t1_ok} = {_t1_ok / max(1, len(_t1)):.3f}）"
        )
        # 結果を見る前に決めた線（b3 だけ）: 半分以上。届かなければ、置くチャンクの決め方が合っていないので学習の前に相談する
        if BRIDGE_DATA_ID == "b3" and (_t1_ok * 2 < len(_t1) or not _t1):
            print(
                "  注意: 1 位の資料の記事が正解の例で、置くチャンクが答えのチャンクなのが半分に届かない（決めた線を満たさない）。学習に進む前に相談する"
            )
        print(
            f"  [B-3 の材料] 候補に正解記事が無い {len(_miss)} 問のうち、答えの記事のチャンクが BRIDGE の前の {_top_k} 件にある {_miss_y_in_top} /"
            f" 記事名が 4〜5 位の資料の本文にある {_miss_text_45} / 記事名が {_top_k} 件のどこかの本文にある {_miss_text_any}"
        )
    if SOURCE == "q2":
        # b4: 正解記事が候補にある問いで、置くチャンクを決める問いを「記事名 + 元の問い」→「記事名 + 書き直した問い」に替えたら
        _rw_now = [q for q in _use if q["best_is_answer"]]
        _rw_new = [q for q in _use if q["rewrite_is_answer"]]
        _rw_both = sum(bool(q["rewrite_is_answer"]) for q in _rw_now)
        _rw_win = sum(bool(q["ans_in_window"]) for q in _use)
        _ceil_rw = sum(_kept(q) or bool(q["rewrite_is_answer"]) for q in QSUM)
        _gain = len(_rw_new) - len(_rw_now)
        _need = REWRITE_MIN_GAIN * len(_use)
        M2_COUNTS.update(
            {
                "ans_in_window": _rw_win,
                "rewrite_is_answer": len(_rw_new),
                "rewrite_and_now": _rw_both,
                "est_perfect_picker_rewrite": _ceil_rw,
                "rewrite_min_gain": REWRITE_MIN_GAIN,
                "rewrite_line_passed": _gain >= _need,
            }
        )
        with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(MANIFEST, f, ensure_ascii=False, indent=1)
        print(
            f"  [書き直した問い] 正解記事が候補にある {len(_use)} 問のうち、答えのチャンクが記事の先頭 {BRIDGE_MAX_CHUNKS} チャンクにある {_rw_win}"
        )
        print(
            f"    置くチャンクが答えのチャンク: いま（記事名 + 元の問い）{len(_rw_now)} → 書き直した問い（記事名 + 問う側の問い）{len(_rw_new)}"
            f"（差 {_gain:+d}。両方 {_rw_both} / いまだけ {len(_rw_now) - _rw_both} / 書き直した問いだけ {len(_rw_new) - _rw_both}）"
        )
        print(
            f"    答えのチャンクが {_top_k} 件に入る問いの見立て（選ぶ役が全部正しく選んだとき）: いまの決め方 {_ceil}（{_ceil / _n:.3f}）"
            f" → 書き直した問いで決めたとき {_ceil_rw}（{_ceil_rw / _n:.3f}）"
        )
        print(
            f"    線（結果を見る前に決めた）: 差が {len(_use)} 問の {REWRITE_MIN_GAIN:.0%}（{_need:.1f} 問）以上 → "
            + (
                "届いた。2 段目の問いを書き直す役の学習を相談する"
                if _gain >= _need
                else "届かない。この向きは閉じる"
            )
        )
        print("    答えの場所・種類ごと（正解記事が候補にある問い / いま / 書き直した問い）:")
        for _bk, _cnt in Counter(q["bridge_kind"] for q in _use).most_common():
            _a = [q for q in _use if q["bridge_kind"] == _bk]
            print(
                f"      {_bk}: {_cnt} / {sum(bool(q['best_is_answer']) for q in _a)}"
                f" / {sum(bool(q['rewrite_is_answer']) for q in _a)}"
            )
        print("    例（書き直した問いだけが答えのチャンクを置く問い → 書き直した問い）:")
        _h2 = {it["question"]: it["hop2_question"] for it in ITEMS}
        for q in [q for q in _rw_new if not q["best_is_answer"]][:6]:
            print(f"    - {q['question']} → {_h2.get(q['question'])}")
    print(
        "  答えの場所・種類ごと" if SOURCE == "q2" else "  たどる形ごと",
        "（問い / 使う / rerank も正解 / 今の見立て / 全部正しく選んだとき）:",
        sep="",
    )
    for _bk, _cnt in Counter(q["bridge_kind"] for q in QSUM).most_common():
        _a = [q for q in QSUM if q["bridge_kind"] == _bk]
        print(
            f"    {_bk}: {_cnt} / {sum(bool(q['label']) for q in _a)}"
            f" / {sum(q['label'] is not None and q['rerank_title'] == q['label'] for q in _a)}"
            f" / {sum(_kept(q) or bool(q['rerank_chunk_is_answer']) for q in _a)}"
            f" / {sum(_kept(q) or bool(q['best_is_answer']) for q in _a)}"
        )
    print("  例（rerank は別の記事を選ぶ問い → 正解記事 / rerank / 候補）:")
    for q in [q for q in _use if q["rerank_title"] != q["label"]][:8]:
        print(f"  - {q['question']} → {q['label']} / {q['rerank_title']} / {q['order']}")

if WIDE:
    # 広い形: 同じ問いを前の候補の形で作った保存先（BASE_ID = b3 / b4。読むだけ）と、正解記事がどの段まで残ったかを並べる。
    # 数え方は前の保存先にも同じ形で当てる（questions.jsonl の why と label_top1 だけを使う）:
    # 拾った記事 = 上位 BRIDGE_SOURCE_TOP 件の本文から拾った記事（1 位の資料の記事は入らない）/
    # 候補 = 絞った記事 + 足した 1 位の資料の記事（選ぶ役に見せる記事。正解記事が入った問い = 使う例）
    _CUT = "絞った記事に正解記事が無い（拾った記事にはある）"

    def wide_stages(rows):
        used = [q for q in rows if q["why"] == "使う"]
        cand = sorted(len(q["order"]) for q in rows if q["order"])
        n_top1 = sum(bool(q.get("label_top1")) for q in used)
        return {
            "questions": len(rows),
            "usable": len(used),
            "in_scanned": len(used) - n_top1 + sum(q["why"] == _CUT for q in rows),
            "in_candidates": len(used),
            "in_candidates_top1": n_top1,
            "why": dict(Counter(q["why"] for q in rows)),
            "cand_median": cand[len(cand) // 2] if cand else None,
            "cand_max": cand[-1] if cand else None,
        }

    def med_max(vals, **more):
        # 中央値・最大（と more の数）の dict
        vals = sorted(vals)
        return {
            "n": len(vals),
            "median": vals[len(vals) // 2] if vals else None,
            "max": vals[-1] if vals else None,
            **more,
        }

    _new = wide_stages(QSUM)
    # 比べる前の保存先 = PREV_ID（b3w-r4・b4w-r4 は b3w・b4w = 同じ広い形でリランカーが ruri。ほかは BASE_ID = 狭い形の b3・b4）
    _prev_path = os.path.join(WORK_DIR, "bridge", PREV_ID, "questions.jsonl")
    _prev_rows = (
        [q for q in read_jsonl(_prev_path) if q["q_id"] in {r["q_id"] for r in QSUM}]
        if os.path.isfile(_prev_path)
        else None
    )
    _prev = wide_stages(_prev_rows) if _prev_rows else None
    _limit = BRIDGE_QWEN_MODEL["max_model_len"]
    _tok_ex = [e["prompt_tokens"] for e in EXAMPLES]
    _tok_all = [q["prompt_tokens"] for q in QSUM if q.get("prompt_tokens") is not None]
    _scan = [q["n_scanned"] for q in QSUM]
    WIDE_COUNTS = {
        "values": WIDE,
        "base_id": BASE_ID,
        "stages": _new,
        "prev_stages": _prev,
        "scanned": med_max(_scan, at_limit=sum(n >= BRIDGE_SCAN_TITLES for n in _scan)),
        "prompt_tokens": {
            "max_model_len": _limit,
            "train_max_len": TRAIN_MAX_LEN,
            "examples": med_max(
                _tok_ex,
                over_max_model_len=sum(n > _limit for n in _tok_ex),
                over_train_max_len=sum(n > TRAIN_MAX_LEN for n in _tok_ex),
            ),
            "with_candidates": med_max(
                _tok_all, over_max_model_len=sum(n > _limit for n in _tok_all)
            ),
        },
    }
    print(
        f"\n[広い形] 記事名を拾う資料 {BRIDGE_SOURCE_TOP} 件・拾う記事 {BRIDGE_SCAN_TITLES}・絞る記事 {BRIDGE_MAX_TITLES}"
        + (
            f"（前の {PREV_ID} は同じ広い形で、候補を作ったリランカーだけが違う = 提出用ノートの ruri）"
            if RERANKER_OVERRIDE
            else f"（前の {BASE_ID} は土台の値 = 資料 3 件・30 記事・5 記事）"
        )
    )
    if _prev is None:
        print(
            f"  前の {PREV_ID} の保存先が無いか、同じ問いが無い（{_prev_path}）。比べずに、この形の数だけ出す"
        )
    else:
        if _prev["questions"] != _new["questions"]:
            print(
                f"  注意: 前の {PREV_ID} にある問いが {_prev['questions']} / {_new['questions']} 問。ある問いだけで比べる"
            )
        _byq = {q["q_id"]: q for q in _prev_rows}
        _both = [q for q in QSUM if q["q_id"] in _byq]
        WIDE_COUNTS["gained"] = sum(
            q["label"] is not None and _byq[q["q_id"]]["label"] is None for q in _both
        )
        WIDE_COUNTS["lost"] = sum(
            q["label"] is None and _byq[q["q_id"]]["label"] is not None for q in _both
        )
        if RERANKER_OVERRIDE:
            # b3w-r4・b4w-r4: リランカーを替えて、候補（記事とその順）が前と同じ問いと、使う例のうちプロンプト（資料 5 件 + 候補）まで同じ例
            _pex_path = os.path.join(WORK_DIR, "bridge", PREV_ID, "examples.jsonl")
            _pex = (
                {e["q_id"]: e for e in read_jsonl(_pex_path)} if os.path.isfile(_pex_path) else {}
            )
            WIDE_COUNTS.update(
                prev_id=PREV_ID,
                same_order=sum(q["order"] == _byq[q["q_id"]]["order"] for q in _both),
                both_questions=len(_both),
                same_prompt=sum(
                    e["q_id"] in _pex and e["prompt"] == _pex[e["q_id"]]["prompt"] for e in EXAMPLES
                ),
            )
    _old = _prev or {}
    print(f"| 同じ問い {_new['questions']} 問 | 前の {PREV_ID} | {OUT_NAME} |")
    print("|---|---|---|")
    for _k, _name in (
        ("usable", f"使える例（線 {MIN_EXAMPLES}）"),
        ("in_scanned", "正解記事が拾った記事に入った（本文から。1 位の資料の記事は除く）"),
        ("in_candidates", "正解記事が候補に入った（絞った記事 + 1 位の資料の記事 = 使う）"),
        ("in_candidates_top1", "  うち 1 位の資料の記事として"),
    ):
        print(f"| {_name} | {_old.get(_k, '—')} | {_new[_k]} |")
    for _w in sorted(
        (set(_new["why"]) | set(_old.get("why", {}))) - {"使う"},
        key=lambda w: (-_new["why"].get(w, 0), -_old.get("why", {}).get(w, 0), w),
    ):
        print(
            f"| {_w} | {_old.get('why', {}).get(_w, 0) if _old else '—'} | {_new['why'].get(_w, 0)} |"
        )
    print(
        f"| 候補の数（候補がある問い）中央値 / 最大 | {_old.get('cand_median', '—')} / {_old.get('cand_max', '—')}"
        f" | {_new['cand_median']} / {_new['cand_max']} |"
    )
    if _prev is not None:
        print(
            f"  前は候補に正解記事が無く、広い形で入った {WIDE_COUNTS['gained']} 問 / 前は入っていて、広い形で外れた {WIDE_COUNTS['lost']} 問"
        )
        if RERANKER_OVERRIDE:
            print(
                f"  リランカーを替えて: 候補（記事とその順）が {PREV_ID} と同じ問い {WIDE_COUNTS['same_order']} / {WIDE_COUNTS['both_questions']}"
                f" / 使う例のうち、プロンプト（資料 {BRIDGE_SOURCE_TOP} 件 + 候補）まで {PREV_ID} と同じ例 {WIDE_COUNTS['same_prompt']} / {_n_ex}"
            )
    print(
        f"  拾った記事の数（{BRIDGE_SCAN_TITLES} まで）: 中央値 {WIDE_COUNTS['scanned']['median']}"
        f" / 最大 {WIDE_COUNTS['scanned']['max']} / {BRIDGE_SCAN_TITLES} に届いた問い {WIDE_COUNTS['scanned']['at_limit']}"
    )
    _pt = WIDE_COUNTS["prompt_tokens"]
    print(
        f"  選ぶ役のプロンプトのトークン数（chat template を通した数。資料 {BRIDGE_SOURCE_TOP} 件 + 候補）:"
        f" 使う例 {_pt['examples']['n']} で中央値 {_pt['examples']['median']} / 最大 {_pt['examples']['max']}"
        f" / max_model_len {_limit} を超える {_pt['examples']['over_max_model_len']}"
        f"（学習ノートの MAX_LEN {TRAIN_MAX_LEN} を超えて学習から除かれる目安 {_pt['examples']['over_train_max_len']}）"
        f" ／ 候補がある問い {_pt['with_candidates']['n']} で中央値 {_pt['with_candidates']['median']}"
        f" / 最大 {_pt['with_candidates']['max']} / max_model_len を超える {_pt['with_candidates']['over_max_model_len']}"
    )
    if _pt["with_candidates"]["over_max_model_len"]:
        print(
            f"  注意: 選ぶ役のプロンプトが max_model_len {_limit} を超える問いがある。このノートは切り詰めない"
            "（学習ノートは MAX_LEN を超える例を除く。提出用ノートの bridge_qwen_pick には切り詰めの規則が無い）。扱いを相談する"
        )
    MANIFEST["wide_counts"] = WIDE_COUNTS
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(MANIFEST, f, ensure_ascii=False, indent=1)

# %% [markdown]
# ## 終わったらランタイムを解放する

# %%
# [bd9.1 release]
import sys  # noqa: E402

if globals().get("AUTO_RELEASE") and not SMOKE and "google.colab" in sys.modules:
    release_runtime("BRIDGE_DATA の全部のセルが終わった")
