# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: T4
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
# # 手元評価: JEMHopQA（または JSQuAD・JaQuAD の dev）で RAG パイプラインの設定をまとめて比べる
#
# コンペの質問は見られないので、使用可能データの **JEMHopQA**（2 つの Wikipedia 記事を
# たどる短答 QA、人手作成）で、提出用ノートと**同じコード**の検索・回答生成を測る。
#
# ## 使い方
#
# 1. **Ctrl+F9（ランタイム → すべてのセルを実行）**
# 2. 初回だけ、インストール後にランタイムが自動で再起動する → **もう一度 Ctrl+F9**
# 3. 最後のセルに比較表が出たら終わり。終わるとランタイムは自動で再起動する
#
# 次の比較は、Claude が設定ノート（`eval_config_a.ipynb`。2 本目は `eval_config_b.ipynb`）を書き換えた後に **Ctrl+F9 を1回**。
# このノートは書き換えないので、タブの再読み込みはいらない。
# インストールとデータ取得は2回目以降は飛ばす。
#
# ## 仕組み
#
# Drive 上の提出用ノート（`BASELINE_NOTEBOOK`）からコードセルを読み出し、セル名
# （`[step1.1 config]` など）ごとに実行する。質問ファイルだけを JEMHopQA に差し替える。
# 比べる設定は `[eval1.1 config]` の `RETRIEVAL_VARIANTS`（検索）と
# `GENERATION_VARIANTS`（生成）に並べる。提出用ノート自体は変えない。
# vLLM は1回だけ起動し、生成の候補はサンプリング設定とプロンプトを差し替えて順に回す。
#
# ## ルール上の注意
#
# - コンペの質問ファイルは読み込まない（[step2.1] の直後に、評価用の質問だけを
#   読み込んだことを確認して止める）
# - データの処理はすべてこの Colab 上で行う（ルール 6.2）。実行するのは本人
# - 結果はコンペの提出物ではない。`eval/` の下の `submission.json` を提出しないこと
#
# ## 指標（コンペの採点方法は非公開なので、性質の違う指標を並べる）
#
# - 検索: `all_titles@k`（正解記事＝derivations の主語が全部 LLM への資料に入ったか）/
#   `title_recall@k` / `answer_in_ctx@k`（正解の文字列を含む資料があるか）
# - 回答: `em`（正規化後の完全一致）/ `contains`（正解を含む）/ `char_f1` /
#   `abstain`（「特定できません」の割合）/ `chunk_in_gold`（根拠 chunk が正解記事か）
# - 根拠○（JEMHopQA の 2 段の問いだけ）: 根拠に選んだ chunk が「答えの側のチャンク」（derivations の最後の行の主語の記事で、
#   正解の文字列を含むチャンク）のどれか。印を付けられた問いだけで数える
# - はい・いいえの問いの答えの書き方 `[yn]`（JEMHopQA。2026-11-27 に足した）: 正解が YES・NO の問いだけで、回答（前後の空白だけを除く。norm しない）が
#   字まで YES / NO・norm すると yes / no・「はい」「いいえ」で始まる・その他 の数と、chunk_id が null の数。比較表の [yn] の表と summary.json の
#   `generation[名前]["yn"]` に出す（「資料を選ばない」は正解が YES・NO の問いを数えないので、その問いの null はここで読む）
# - 位置（JEMHopQA。2026-11-22 に足した。生成の per_question.jsonl に保存するだけで、画面には出さない。an_form が数える）:
#   `deriv_rank` / `deriv_marked` = derivations の行ごとに、主語の記事の先頭 300 チャンクのうち目的語の文字列を含むもの全部（印）の、
#   渡した 10 件でのいちばん上の位置（0 始まり。無ければ null）/ 印を付けられたか。`ans_side_rank` / `ans_side_marked` = 根拠○ の印の同じもの（2 段だけ）
# - 渡す資料の並び（全部の問い。2026-11-22 に足した。検索の per_question.jsonl に保存するだけ）: `ctx_ids` / `ctx_titles` = 回答モデルに渡す
#   資料のチャンクの番号 / 記事名（順位の順）、`bridge_picked_chunk` = 選ぶ役が選んだチャンクの番号（選んだ問いだけ）
# - BRIDGE の記録（BRIDGE の検索の全部の問い。2026-11-24 に足した。検索の per_question.jsonl に保存するだけ。記事名だけ）: `bridge_candidates` = 拾った記事 /
#   `bridge_shortlist` = 絞った記事 / `bridge_rerank_title` = rerank が選ぶ記事 / `bridge_qwen_title` = 選ぶ役の答え（読めなければ null）/ `bridge_top1_title` = 候補に足した 1 位の資料の記事
# - 年月日の問い（syn d1。kind が date1・date2・year1）: 1 段・2 段に混ぜず、種類 date（区分「年月日」）・year（区分「年だけ」）で数える
# - 並べ替え `ctx_tail_rev`（生成の候補の `context_edit` に書く。正解を使わない）: 渡す資料の `CTX_REV_FROM`（4）位から後ろを逆順にする。
#   この候補の生成の位置の項目は渡した並びで数え、渡した並びの chunk_id を `ctx_ids_given` に残す（oracle_* などは並べ替える前の並び）

# %%
# [eval0.1 setup]
import glob
import importlib.metadata as md
import json
import os
import re
import time

from google.colab import drive
from IPython.utils.capture import capture_output

# 進捗バーとライブラリのログを抑える（取り込んだ出力が膨らまないように）。
# TQDM_DISABLE は使わない: vLLM が進捗バーの経過時間で割り算をしていて 0 除算になる
os.environ.update(
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TRANSFORMERS_VERBOSITY="error",
    VLLM_LOGGING_LEVEL="WARNING",
)

# 終わったら GPU を手放す（2026-11-17。sft_data と同じ仕組み）。比較が最後まで終わったときと、インストール後の実行でセルがエラーで
# 止まったときに、ノートの出力が Drive に保存されるのを待ってからランタイムを解放する。止めたいときは AUTO_RELEASE = False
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


if "generator" in globals():
    print("前回の vLLM がメモリに残っている。ランタイムを再起動する → 再起動後にもう一度 Ctrl+F9")
    os.kill(os.getpid(), 9)

drive.mount("/content/drive", force_remount=False)

# 提出用ノートの [step1.3] は候補ごとに drive.mount を呼び、つながっていてもブラウザの応答を待つ（batch035 で毎回 120 秒）。
# マウント済みなら何もしないものに差し替える（userdata.get と同じ考え方。Drive が外れていれば元の drive.mount を呼ぶ）
if not getattr(drive.mount, "_skip_if_mounted", False):
    _drive_mount = drive.mount

    def _mount_once(mountpoint, *args, **kwargs):
        if os.path.isdir(os.path.join(mountpoint, "MyDrive")) and not kwargs.get("force_remount"):
            return None
        return _drive_mount(mountpoint, *args, **kwargs)

    _mount_once._skip_if_mounted = True
    drive.mount = _mount_once

# Colab のシークレットはブラウザ経由で読むので、回線が一瞬切れると userdata.get が失敗する
# （batch006 で、検索の候補ごとに呼ぶ [step1.3] の HF_READ_TOKEN 読み込みが失敗して止まった）。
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

# Drive 上の提出用ノート。見つからなければ MyDrive の下を3階層まで探す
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
        raise FileNotFoundError(
            f"提出用ノート {name} が {len(hits)} 件見つかった: {hits}。"
            "BASELINE_NOTEBOOK を Drive 上のパスに直すこと"
        )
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
    # 鍵 "RERANKER_CONFIGS_ADD"（2026-11-29 に足した）だけは代入の置き換えでなく、{名前: 設定} を提出用ノートの RERANKER_CONFIGS に足す
    # （RERANKER_CONFIGS は複数行の代入で上書きできないので、土台のノートに無いリランカーを土台を替えずに使うため）。足す文は
    # RERANKER_NAME の代入行のすぐ後ろ（= RERANKER_CONFIGS の定義より後・RERANKER を決める確かめより前）に置く。
    # 同じ名前で中身の違う設定が土台にもうあれば、[step1.1] の実行で止める。この鍵が無ければ前と同じ
    overrides = dict(overrides)
    add = overrides.pop("RERANKER_CONFIGS_ADD", None)
    for name, value in overrides.items():
        pattern = re.compile(rf"^{re.escape(name)} = .*$", re.M)
        hits = pattern.findall(src)
        if len(hits) != 1:
            raise ValueError(f"{name} の代入行が {len(hits)} 個ある（1個のみ対応）")
        rhs = hits[0].split("=", 1)[1].split("#", 1)[0]
        if sum(rhs.count(c) for c in "([{") != sum(rhs.count(c) for c in ")]}"):
            raise ValueError(f"{name} は複数行の代入なので上書きできない（1行代入のみ対応）")
        src = pattern.sub(lambda _m, n=name, v=value: f"{n} = {v!r}", src)
    if add:
        pattern = re.compile(r"^RERANKER_NAME = .*$", re.M)
        if len(pattern.findall(src)) != 1:
            raise ValueError("RERANKER_CONFIGS_ADD: RERANKER_NAME の代入行がちょうど 1 つでない")
        code = (
            f"_rr_add = {add!r}  # 評価ノートが足した（RERANKER_CONFIGS_ADD）\n"
            "if any(k in RERANKER_CONFIGS and RERANKER_CONFIGS[k] != v for k, v in _rr_add.items()):\n"
            '    raise ValueError("RERANKER_CONFIGS_ADD の名前が、中身の違う設定で RERANKER_CONFIGS にもうある")\n'
            "RERANKER_CONFIGS = {**RERANKER_CONFIGS, **_rr_add}"
        )
        src = pattern.sub(lambda _m: _m.group(0) + "\n" + code, src)
    return src


LOG_PATH = "/content/eval_steps.log"  # 提出用ノートのセルの出力はここに書き、画面には出さない


def run_step(tag, src=None):
    # 提出用ノートのセルを、このノートの名前空間で実行する。
    # 進捗バーやログで画面が埋まるので出力は取り込み、失敗したときだけ末尾を表示する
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


BASELINE_NOTEBOOK = find_baseline(BASELINE_NOTEBOOK)
STEPS = load_steps(BASELINE_NOTEBOOK)
print("提出用ノート:", BASELINE_NOTEBOOK)

# ランタイムの確認（違っていれば、長い処理を始める前に止める）
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU が無い。ランタイム → ランタイムのタイプを変更 で T4 GPU を選ぶこと")
if not (torch.version.cuda or "").startswith("12"):
    raise RuntimeError(
        f"torch が CUDA {torch.version.cuda} 向けになっている（vLLM は CUDA 12 向け）。"
        "ランタイム → ランタイムのタイプを変更 で、ランタイムのバージョンを 2026.07 にすること"
    )
print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

if (installed("vllm") or "").startswith("0.26.0") and installed("sudachidict-core"):
    print("インストール済み。続行する")
    for _cb in list(get_ipython().events.callbacks["post_run_cell"]):
        if getattr(_cb, "__name__", "") == "_release_on_error":
            get_ipython().events.unregister("post_run_cell", _cb)
    get_ipython().events.register("post_run_cell", _release_on_error)
else:
    run_step("step0.1", cached_wheel_step(STEPS["step0.1"]))  # 提出用ノートと同じ版を入れる
    if not (installed("vllm") or "").startswith("0.26.0"):
        raise RuntimeError("vLLM のインストールに失敗した。上の出力を確認すること")
    print("インストール完了。ランタイムを再起動する → 再起動後にもう一度 Ctrl+F9")
    os.kill(os.getpid(), 9)

# %% [markdown]
# ## 比べる設定
#
# 比べる設定は、Drive 上の別ノート `eval_config_a.ipynb`（提出用ノートと同じフォルダ）に置く。
# Claude はそちらだけを書き換えるので、このノートを開いたままでも上書き合戦にならない。
# 設定ノートが無いときは、このセルの既定値で動く。
#
# - `RETRIEVAL_VARIANTS`: 名前 → 提出用ノートの `[step1.1 config]` の1行代入の上書き。
#   `{}` は提出用ノートの設定そのまま。1つの候補では1変数だけ変える
# - `GENERATION_VARIANTS`: どの検索結果を使うか（`retrieval`）と、生成の変更点。
#   `generator` で変えられるのはサンプリング設定（temperature など）と
#   `enable_thinking` / `use_structured_outputs`。`prompt_edit` は
#   提出用ノートの `answer_prompt()` が作った文字列を受け取って書き換える関数。
#   `context_edit` は検索結果（各問いの q_id・question・contexts のリスト）を受け取って、資料を並べ替えたリストを返す関数。
#   `model` は候補ごとの回答モデル（{"model", "revision"}、`max_model_len` も可）。同じモデルの候補はまとめて生成し、
#   モデルが替わるたびに vLLM を止めて GPU を空けてから起動し直す（1 回 5 分ほど）。無ければ GENERATOR_OVERRIDE のモデル。
#   `lb` はその設定を本番に出したときの点（1/602 単位の整数）。書いた候補が 3 つ以上あれば、比較表の最後に
#   手元の指標と本番の点の順位の相関・向きの一致を出す（物差しの較正）
#   `base`（syn と JEMHopQA）: 比べる相手の候補の name。無ければ最初の候補と比べる（比較表の最後の「比べる相手との差」。判定は syn だけ）

# %%
# [eval1.1 config]
EVAL_ID = "batch001"  # 結果は WORK_DIR/eval/<EVAL_ID>/ に保存する。比較のたびに変える
EVAL_SPLIT = "both"  # 比較はこれで固定。"dev"（120問）| "train"（1059問）| "both"
EVAL_LIMIT = None  # 例: 30 にすると先頭30問だけ（動作確認用）
FILTER_IN_CORPUS = True  # True: 正解記事がすべて配布コーパスにある問いだけを使う
# None: 正解記事がコーパスにある問い全部（328 問。batch022 まで）。"eval": そのうち jem_half() が "eval" の約半分だけ
# （残りの半分はリランカー・回答モデルの学習に回す。rr_data / sft_data と同じ規則）
EVAL_HALF = None
# True（EVAL_SET "jemhopqa"・EVAL_HALF "eval" のときだけ効く。2026-11-22 に足した）: 検索側の数（[bridge] の行と [種類] の行）を、
# 評価の半分に加えて、学習に回した半分（jem_half() が "train"）も合わせた両方の半分（正解記事がコーパスにある 328 問。2 段は約 106 問）でも出す。
# 2 つ目の記事を選ぶ役は JEMHopQA を学習に使っていないので数えてよい。回答モデルの点（生成・生成の表・差の表）はこれまでどおり評価の半分だけ
# （回答モデルは学習に回した半分を DPO で使っている）。評価の半分の検索は False のときと同じ問いの組で回し、その後に学習に回した半分だけの検索を
# もう 1 回回す（検索の候補ごとに提出用ノートの検索のセルを 2 回実行する）ので、検索の時間が約 2 倍になる。False = これまでと同じ
JEM_BRIDGE_BOTH = False
# 評価セット: "jemhopqa"（2 記事をたどる問い・比較型）| "squad_dev"（JSQuAD dev + JaQuAD dev の 1 記事で答える問い）|
# "syn"（syn_data で配布チャンクから Qwen3.5-0.8B が作った問い。問い・答え・正解のチャンク 1 つ = 本番と同じ形）
EVAL_SET = "jemhopqa"
SQUAD_DEV_PER_SOURCE = 150  # squad_dev で各データから取る問数（乱数で選ぶ。種は固定）
SQUAD_DEV_SEED = 0
# syn: WORK_DIR/syn/<SYN_ID>/<SYN_SPLIT>.jsonl を読む（s1 は問いの質が悪く使わない）。複数を合わせるときはリスト。
# 例: ["s2", "b1"]（s2 = 1 段の問い、b1 = 2 段の問い。2 段の問いは type "compositional" として数える）
SYN_ID = "s2"
# 複数を合わせるときはリスト。例: ["dev", "dev_rest"]（記事は train と重ならない）。
# SYN_ID ごとに変えるときは辞書。例: {"s2": ["dev", "dev_rest"], "m1": ["dev"]}（書いていない SYN_ID は ["dev"]）
SYN_SPLIT = "dev"
# True: 検索の候補ごとに、各検索（bm25 / ruri / bge / qwen）単体の上位・RRF 統合の上位・全検索の和集合に
# 正解が入る割合も測る（リランク前の候補の上限を見る。エンコーダの追加学習の見込みの確認用）
RECALL_PROBE = False
RECALL_CUTOFFS = (10, 20, 50, 100)
# True: BRIDGE の候補で、2 段の問いの 2 つ目の記事を選べなかった理由を分けて数える（拾う・絞る・選ぶのどこで落ちたか、
# 拾えなかったときは記事名が上位 3 件の本文・4 位より下の本文・1 段目の記事のどこに出てくるか）
BRIDGE_DIAG = False
BRIDGE_DIAG_MAX_CHUNKS = 300  # 1 段目の記事で記事名を探すチャンクの数（記事の先頭から）
BRIDGE_DIAG_EXAMPLES = 6  # 理由ごとに表示する例の数
# [bridge] の行の後ろに表示する問いの例の数。0 = 例を出さない（数だけ読む物差し = 問いの例を見て設計を合わせないためのもの）
BRIDGE_EXAMPLES = 8

RETRIEVAL_VARIANTS = {
    "base": {},
    "bm25+ruri": {"RETRIEVERS": ["bm25", "ruri"]},
    "ruri+bge": {"RETRIEVERS": ["ruri", "bge"]},
    "ruri+qwen": {"RETRIEVERS": ["ruri", "qwen"]},
    "ruri+rerank": {"USE_RERANKER": True},
}

ABSTAIN_SENTENCE = "資料から答えを確定できない場合はanswer を「資料からは特定できません」、chunk_id を null としてください。"


def drop_abstain(prompt):
    # 「特定できません」と答えてよいという指示だけを外す
    if ABSTAIN_SENTENCE not in prompt:
        raise ValueError("提出用ノートのプロンプトに外す対象の文が無い")
    return prompt.replace(ABSTAIN_SENTENCE, "")


def to_top(contexts, i):
    # i 番目の資料を 1 位へ移し、残りは元の順のまま 1 つずつ下げる（i = 0 なら元の並び）
    return [contexts[i]] + contexts[:i] + contexts[i + 1 :]


def promote_answer(items):
    # 診断専用（正解を使うので提出には使えない）: 正解文字列を含む最初の資料を 1 位へ移す。
    # 資料は 10 件のまま中身も同じで、並びだけが変わる。2〜10 位の取りこぼしが「位置」のせいか「問いの難しさ」のせいかを分ける
    out = []
    for item in items:
        gans = norm(GOLD[item["q_id"]]["answer"])
        ctx = item["contexts"]
        i = next((i for i, c in enumerate(ctx) if gans and gans in norm(c["text"])), None)
        # None（資料に無い）か 0（すでに 1 位）は元のまま
        out.append(dict(item, contexts=to_top(ctx, i)) if i else item)
    return out


ORACLE_MAX_CHUNKS = 300  # oracle_*: 正解記事で根拠のチャンクを探す数（記事の先頭から）
ORACLE_LOG = {}  # oracle_*: q_id → 根拠のチャンクの chunk_id と見つけ方（集計・保存用）


def evidence_chunks(g):
    # 診断専用（正解を使う）: JEMHopQA の derivations の 1 行（主語の記事・関係・目的語）ごとに、主語の記事のチャンクのうち
    # 目的語の文字列を含む最初のもの（無ければ記事の先頭チャンク = 生年月日・所属などの概要）を根拠とする。
    # 2 段の問い = 1 段目の記事の「2 つ目の記事名が出るチャンク」と 2 つ目の記事の「答えのチャンク」、
    # 比較の問い = 2 人それぞれの「比べる事実（生年月日など）のチャンク」。同じチャンクは 1 回だけ
    # syn（derivations が無い）: 問いを作ったときのチャンクをそのまま根拠とする。2 段の問い = 1 つ目の記事のチャンク A と
    # 答えのチャンク（この順）、1 段の問い = 答えのチャンクだけ、機械的な比較 = 2 人の記事のチャンク
    if "derivations" not in g:
        ids = [g["bridge_chunk"]] if g.get("bridge_chunk") is not None else []
        ids += [i for i in g["gold_chunks"] if i not in ids]
        return [
            {"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]}
            for c in get_chunks(ids)
        ], ["作ったときのチャンク"] * len(ids)
    out, how = [], []
    for subj, _rel, objs in g["derivations"]:
        ids = TITLE_CHUNKS.get(subj, [])[:ORACLE_MAX_CHUNKS]
        if not ids:
            how.append("記事が無い")
            continue
        forms = [
            norm(o) for o in (objs if isinstance(objs, list) else [objs]) if isinstance(o, str)
        ]
        forms = [f for f in forms if len(f) >= 2 and f not in YES_NO and f not in YES_NO_JA]
        chunks = get_chunks(ids)
        hit = next((c for c in chunks if any(f in norm(c["text"]) for f in forms)), None)
        how.append("文字列" if hit else "先頭")
        c = hit or chunks[0]
        if all(c["chunk_id"] != x["chunk_id"] for x in out):
            out.append({"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]})
    return out, how


def oracle_place(items, order="fwd", keep_rest=True):
    # 診断専用: 根拠のチャンクを 1 位から置き（order "fwd" = derivations の順、"rev" = 逆順 = 2 段の問いでは答えのチャンクが 1 位）、
    # keep_rest なら残りに元の資料を元の順で（根拠と同じチャンクは除く）、件数は元と同じまで。keep_rest=False なら根拠だけ
    if "TITLE_CHUNKS" not in globals():  # 提出用ノートは BRIDGE のときだけ作る
        globals()["TITLE_CHUNKS"] = build_title_chunks()
    out, stat = [], Counter()
    for item in items:
        if item["q_id"] not in ORACLE_LOG:
            ev, how = evidence_chunks(GOLD[item["q_id"]])
            ids = [c["chunk_id"] for c in item["contexts"]]
            ORACLE_LOG[item["q_id"]] = {
                "evidence": ev,
                "how": how,
                # 元の資料（本番の並び）での根拠のチャンクの順位（0 始まり。無ければ None）
                "given_rank": [
                    ids.index(c["chunk_id"]) if c["chunk_id"] in ids else None for c in ev
                ],
            }
        log = ORACLE_LOG[item["q_id"]]
        ev = log["evidence"] if order == "fwd" else log["evidence"][::-1]
        stat.update(log["how"])
        if not ev:
            out.append(item)
            continue
        ev_ids = {c["chunk_id"] for c in ev}
        rest = [c for c in item["contexts"] if c["chunk_id"] not in ev_ids] if keep_rest else []
        out.append(dict(item, contexts=(ev + rest)[: max(len(item["contexts"]), len(ev))]))
    _gr = [log["given_rank"] for log in (ORACLE_LOG[it["q_id"]] for it in items)]
    print(
        f"[oracle] 根拠のチャンクの見つけ方 {dict(stat)}（根拠の 1 件ごと）。元の資料に根拠が全部ある問い "
        f"{sum(bool(g) and all(r is not None for r in g) for g in _gr)} / {len(_gr)}・"
        f"全部が 1〜2 位 {sum(bool(g) and all(r is not None and r <= 1 for r in g) for g in _gr)}・"
        f"1 つも無い {sum(all(r is None for r in g) for g in _gr)}"
    )
    return out


def oracle_fwd(items):
    # 診断専用: 根拠のチャンクを derivations の順に 1 位から置き、残りは元の資料
    return oracle_place(items, "fwd")


def oracle_rev(items):
    # 診断専用: 根拠のチャンクを derivations の逆順に 1 位から置き（2 段の問いでは答えのチャンクが 1 位）、残りは元の資料
    return oracle_place(items, "rev")


def oracle_only(items):
    # 診断専用: 根拠のチャンクだけを derivations の順に渡す（ほかの資料を除く = 余計な資料の影響を見る）
    return oracle_place(items, "fwd", keep_rest=False)


CTX_REV_FROM = 4  # ctx_tail_rev: この位置（1 始まり）から後ろを逆順にする


def ctx_tail_rev(items):
    # 正解を使わない（提出用ノートへ移せる。2026-11-22 に足した）: 回答モデルに渡す資料の CTX_REV_FROM 位から後ろを逆順にする
    # （10 件なら 1・2・3・10・9・8・7・6・5・4）。プロンプトは「資料 → 質問」の順なので、元の 4 位が質問のいちばん近くに来る。
    # 資料の集合・件数は変えず、並びだけ。元の items・contexts は書き換えない（同じ検索結果を対照の候補も使う）。
    # 資料が CTX_REV_FROM 件より少ない問いはそのまま
    k = CTX_REV_FROM - 1
    out = []
    for it in items:
        ctx = it["contexts"]
        out.append(dict(it, contexts=ctx[:k] + ctx[k:][::-1]) if len(ctx) >= CTX_REV_FROM else it)
    ctx_tail_rev.params = {"from": CTX_REV_FROM}  # summary.json の生成の候補の記録に残す
    return out


# 生成の位置の項目（gold_chunk_rank・deriv_rank など）を、回答モデルに渡した並びで数える並べ替え（oracle_* などの診断は、並べ替える前の並び）
ctx_tail_rev.rank_given = True


CONF_CANDIDATES = 10  # promote_by_confidence で 1 位へ移してみる資料の数（上位から）


def answer_logprob(out, tok):
    # 生成した JSON のうち answer の値の部分のトークンの、対数確率の平均（モデルが自分の答えにどれだけ自信があるか）。
    # 値が空・読み取れないときは -inf
    ids = list(out.token_ids)
    if out.logprobs is None or not ids:
        return float("-inf")
    lps = [out.logprobs[k][t].logprob for k, t in enumerate(ids)]
    ends = [len(tok.decode(ids[: k + 1]).rstrip("\ufffd")) for k in range(len(ids))]
    m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', tok.decode(ids))
    if not m or m.start(1) == m.end(1):
        return float("-inf")
    a, b = m.span(1)
    sel = [lp for k, lp in enumerate(lps) if (ends[k - 1] if k else 0) < b and ends[k] > a]
    return sum(sel) / len(sel) if sel else float("-inf")


def promote_by_confidence(items):
    # 正解を使わない（提出用ノートへ移せる）: 上位 CONF_CANDIDATES 件のそれぞれを 1 位へ移した並び（0 = 元の並び）を、
    # 本番と同じ回答モデル・プロンプト・生成設定（温度 0）で答えさせ、答えの対数確率の平均が最も高い並びを採る。
    # 同点なら元の並びに近い方（小さい i）。資料は足さず・書き換えず、並べ替えるだけ
    g = generator
    tok = g.llm.get_tokenizer()
    jobs = [
        (qi, i, to_top(it["contexts"], i))
        for qi, it in enumerate(items)
        for i in range(min(CONF_CANDIDATES, len(it["contexts"])))
    ]
    params = [
        g.SamplingParams(
            **g.sampling,
            logprobs=0,
            structured_outputs=g.StructuredOutputsParams(json=answer_schema(ctx))
            if g.spec["use_structured_outputs"]
            else None,
        )
        for _, _, ctx in jobs
    ]
    conversations = [
        [{"role": "user", "content": answer_prompt(items[qi]["question"], ctx)}]
        for qi, _, ctx in jobs
    ]
    t0 = time.time()
    outs = g.llm.chat(
        conversations,
        params,
        use_tqdm=True,
        chat_template_kwargs={"enable_thinking": g.spec["enable_thinking"]},
    )
    probe = {}
    for (qi, _i, _), o in zip(jobs, outs, strict=True):  # jobs は問いごとに i の昇順
        p = probe.setdefault(items[qi]["q_id"], {"scores": [], "answers": []})
        p["scores"].append(answer_logprob(o.outputs[0], tok))
        p["answers"].append(parse_answer(o.outputs[0].text)[0])
    out = []
    for it in items:
        p = probe[it["q_id"]]
        best = max(range(len(p["scores"])), key=lambda i: (p["scores"][i], -i))
        p["chosen"] = best
        out.append(dict(it, contexts=to_top(it["contexts"], best)) if best else it)
    promote_by_confidence.probe = probe  # 本番の生成の答えと一致するかを確かめる・保存する
    print(
        f"[promote_by_confidence] {len(jobs)} 通りを答えさせた（{time.time() - t0:.0f} s）。"
        f"1 位へ移した元の順位: {dict(sorted(Counter(p['chosen'] for p in probe.values()).items()))}"
    )
    # 資料の並びへの依存: 上位 CONF_CANDIDATES 件のどれを 1 位に置いても答えが同じ（norm した文字列が 1 種類）問いの数
    _kinds = [len({norm(a or "") for a in p["answers"]}) for p in probe.values()]
    print(
        f"[promote_by_confidence] 並びを変えても答えが 1 種類の問い: {sum(k == 1 for k in _kinds)} / {len(_kinds)}"
        f"（答えの種類の数 中央値 {sorted(_kinds)[len(_kinds) // 2]}。batch038 の 866bf9eb は 69 / 161・中央値 2）"
    )
    return out


# 生成モデルの差し替え（追加学習したモデルの評価用）。候補に `model` が無いときに使うモデル。
# 例: {"model": "<user>/qwen3.5-0.8b-rag-sft", "revision": "<commit>"}。{} は提出用ノートの GENERATOR のまま
GENERATOR_OVERRIDE = {}
MODEL_KEYS = {
    "model",
    "revision",
    "max_model_len",
}  # GENERATOR_OVERRIDE と候補の `model` で変えられる項目
# 較正（候補に `lb` を書いたとき）: 本番で CAL_MIN_GAP 単位（1/602）以上差がある組の向きの一致を数える。
# 合格の目安（2026-11-11 に結果を見る前に決めた）: 順位の相関 CAL_MIN_SPEARMAN 以上、かつ向きの一致 CAL_MIN_AGREE 以上
CAL_MIN_GAP = 6
CAL_MIN_SPEARMAN = 0.8
CAL_MIN_AGREE = 0.85

GENERATION_VARIANTS = [
    {"name": "base", "retrieval": "base"},
    {"name": "no_abstain", "retrieval": "base", "prompt_edit": drop_abstain},
    {"name": "pp0", "retrieval": "base", "generator": {"presence_penalty": 0.0}},
    {"name": "rerank", "retrieval": "ruri+rerank"},
]

# Drive 上の設定ノートがあれば、そのコードセルを実行して上の既定値を上書きする。
# 2 本を並行して走らせる。1 本目（Drive の batch0NN_eval_jemhopqa_a）は "eval_config_a.ipynb"、
# 2 本目（batch0NN_eval_jemhopqa_b）は "eval_config_b.ipynb" を読む（2 本目は put するときにこの行だけ置き換える）
CONFIG_NAME = "eval_config_a.ipynb"
CONFIG_NOTEBOOK = os.path.join(os.path.dirname(BASELINE_NOTEBOOK), CONFIG_NAME)
if os.path.isfile(CONFIG_NOTEBOOK):
    with open(CONFIG_NOTEBOOK, encoding="utf-8") as f:
        _cfg = json.load(f)
    for _c in _cfg["cells"]:
        if _c["cell_type"] == "code":
            exec("".join(_c["source"]), globals())
    print("設定ノート:", CONFIG_NOTEBOOK)
else:
    print("設定ノートが無いので、このセルの既定値で動く:", CONFIG_NOTEBOOK)
print("EVAL_ID:", EVAL_ID)
print("検索の候補:", list(RETRIEVAL_VARIANTS))
print("生成の候補:", [v["name"] for v in GENERATION_VARIANTS])

if EVAL_SET not in ("jemhopqa", "squad_dev", "syn"):
    raise ValueError(f"EVAL_SET が不明: {EVAL_SET!r}")
print("評価セット:", EVAL_SET)

# JSQuAD / JaQuAD の dev（一覧の 5・4 番。学習は train だけなので重ならない。コミットは sft_data と同じ）
SQUAD_DEV_URLS = {
    "jsquad": [
        "https://raw.githubusercontent.com/yahoojapan/JGLUE/"
        "6f071c09316baae89c3d083a90985b4b1cb9968c/datasets/jsquad-v1.3/valid-v1.3.json"
    ],
    "jaquad": [
        "https://raw.githubusercontent.com/SkelterLabsInc/JaQuAD/"
        f"23f5d72cc273c49b35e2d9efe0f51757aa1770bd/data/dev/jaquad_dev_{i:04d}.json"
        for i in range(4)
    ],
}

# JEMHopQA（使用可能データセット一覧の 6 番。取得元は資料記載の GitHub のみ）
JEMHOPQA_COMMIT = "fed5024f4f39f02727e699cb7ccb67935a779a5a"
JEMHOPQA_URL = (
    f"https://raw.githubusercontent.com/aiishii/JEMHopQA/{JEMHOPQA_COMMIT}"
    "/corpus_ver1.2/{split}_ver1.2.json"
)

_unknown = {v["retrieval"] for v in GENERATION_VARIANTS} - set(RETRIEVAL_VARIANTS)
if _unknown:
    raise ValueError(f"GENERATION_VARIANTS の retrieval が RETRIEVAL_VARIANTS に無い: {_unknown}")
for _v in GENERATION_VARIANTS:
    if set(_v.get("model", {})) - MODEL_KEYS or (_v.get("model") and "revision" not in _v["model"]):
        raise ValueError(
            f"{_v['name']} の model は {sorted(MODEL_KEYS)} だけ（revision は必須）: {_v['model']}"
        )
    if _v.get("lb") is not None and not isinstance(_v["lb"], int):
        raise ValueError(f"{_v['name']} の lb は本番の点 × 602 の整数: {_v['lb']!r}")
if len({v["name"] for v in GENERATION_VARIANTS}) != len(GENERATION_VARIANTS):
    raise ValueError("GENERATION_VARIANTS の name が重なっている")
for _v in GENERATION_VARIANTS:
    if _v.get("base") is not None and (
        _v["base"] == _v["name"] or _v["base"] not in {v["name"] for v in GENERATION_VARIANTS}
    ):
        raise ValueError(f"{_v['name']} の base は別の候補の name にすること: {_v['base']!r}")

# %% [markdown]
# ## 提出用ノートの設定・データ取得を実行し、評価用の質問を作る
#
# JEMHopQA を取得し、`derivations` の主語（各ステップの1要素目）を正解記事とみなす。
# `FILTER_IN_CORPUS` なら、正解記事のタイトルがすべて配布コーパスにある問いだけを残す
# （配布コーパスは日本語 Wikipedia の一部なので、答えが無い問いを除く。機械的な処理）。

# %%
# [eval2.1 eval-set]
import urllib.request
from collections import Counter

BASE_RUN_ID = "eval/" + EVAL_ID
run_step(
    "step1.1",
    apply_overrides(STEPS["step1.1"], {"RUN_ID": BASE_RUN_ID, "QUESTION_LIMIT": None}),
)
run_step("step1.2")
run_step("step1.3")
BASE_DIR = RUN_DIR


def fetch_jemhopqa(split):
    with urllib.request.urlopen(JEMHOPQA_URL.format(split=split)) as r:
        return json.load(r)


def jem_half(split, qid):
    # 手元評価の問いを 2 つに分ける規則（rr_data と同じ）。q_id の SHA-1 の偶奇で決める。種を変えるときは文字列の v1 を変える
    import hashlib

    h = int(hashlib.sha1(f"jemhop-half-v1:{split}:{qid}".encode()).hexdigest(), 16)
    return "train" if h % 2 else "eval"


def corpus_titles():
    titles, keys = set(), None
    with open(os.path.join(LOCAL_DATA, "data/ATTRIBUTION.jsonl"), encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            keys = keys or list(rec)
            if rec.get("title"):
                titles.add(rec["title"])
    if not titles:
        raise RuntimeError(f"ATTRIBUTION.jsonl に title がない。キー: {keys}")
    return titles


def load_squad_dev():
    # 1 記事で答える抽出型の問い。正解記事 = 段落の記事名。機械的な絞り込み: 正解 2 文字以上、
    # 同じ問い文は 1 つ、FILTER_IN_CORPUS なら記事名が配布コーパスにあるもの。各データから乱数で選ぶ
    import random

    items = []
    for src, urls in SQUAD_DEV_URLS.items():
        rows, seen = [], set()
        for url in urls:
            with urllib.request.urlopen(url) as r:
                data = json.load(r)["data"]
            for art in data:
                for para in art["paragraphs"]:
                    for qa in para["qas"]:
                        if qa.get("is_impossible") or not qa.get("answers"):
                            continue
                        ans = qa["answers"][0]["text"].strip()
                        if len(ans) < 2 or qa["question"] in seen:
                            continue
                        seen.add(qa["question"])
                        rows.append((str(qa["id"]), qa["question"], ans, art["title"]))
        n_all = len(rows)
        if FILTER_IN_CORPUS:
            rows = [r for r in rows if r[3] in CORPUS_TITLES]
        random.Random(SQUAD_DEV_SEED).shuffle(rows)
        rows = rows[:SQUAD_DEV_PER_SOURCE]
        print(f"{src} dev: {n_all} 問 → 記事がコーパスにある問いから {len(rows)} 問")
        if len(rows) < SQUAD_DEV_PER_SOURCE:
            raise RuntimeError(
                f"{src}: 記事名がコーパスと一致する問いが足りない（{len(rows)}）。記事名の形式を確認すること"
            )
        for qid, q, a, t in rows:
            items.append(
                {
                    "q_id": f"{src}_dev_{qid}",
                    "question": q,
                    "answer": a,
                    "type": "single",
                    "gold_titles": [t],
                }
            )
    return items


def load_syn():
    # syn_data が作った問い。正解記事 = 問いを作ったチャンクの記事、正解のチャンク = そのチャンク。
    # answer_chunks = 同じ記事の中で答えの文字列を含むチャンク（正解のチャンクを含む）
    # 2 段の問い（b1。bridge_chunk_id がある）: 正解記事 = 橋の記事 X と答えの記事 Y の 2 つ、正解のチャンク = 答えのある Y のチャンク。
    # type は JEMHopQA の 2 段の問いと同じ "compositional"（表の「2段」「compositional」の列に出る）
    # 機械的に作った問い（m1〜。type と gold_titles・gold_chunk_ids を持つ）: 比較（comparison。正解のチャンク = 2 人の記事の先頭チャンク）と
    # 2 段（compositional。正解のチャンク = 答えのある記事の先頭チャンク）
    rows = []
    for syn_id in [SYN_ID] if isinstance(SYN_ID, str) else SYN_ID:
        _splits = SYN_SPLIT.get(syn_id, ["dev"]) if isinstance(SYN_SPLIT, dict) else SYN_SPLIT
        for split in [_splits] if isinstance(_splits, str) else _splits:
            path = os.path.join(WORK_DIR, "syn", syn_id, f"{split}.jsonl")
            with open(path, encoding="utf-8") as f:
                part = [json.loads(line) for line in f if line.strip()]
            _types = Counter(syn_type(r) for r in part)
            print(f"syn {syn_id} / {split}: {len(part)} 問 {dict(_types)}（{path}）")
            rows += part
    if len({r["q_id"] for r in rows}) != len(rows):
        raise ValueError(
            "syn の q_id が重なっている（同じ SYN_ID / split を 2 回指定していないか）"
        )
    return [
        {
            "q_id": r["q_id"],
            "question": r["question"],
            "answer": r["answer"],
            "type": syn_type(r),
            "gold_titles": r["gold_titles"]
            if "gold_titles" in r
            else [r["bridge_title"], r["title"]]
            if "bridge_chunk_id" in r
            else [r["title"]],
            # 正解のチャンク（比較は 2 つ）。根拠にどれかを選べば chunk_exact、上位 k 件に全部あれば gold_chunk@k
            "gold_chunks": [int(x) for x in r["gold_chunk_ids"]]
            if "gold_chunk_ids" in r
            else [int(r["gold_chunk_id"])],
            "answer_chunks": [int(x) for x in r["answer_chunk_ids"]],
            # 2 段の問い（b1・q2w など）: 1 つ目の記事のチャンク A（2 つ目の記事名が出てくる）。無ければ None。
            # 段ごとの落とし方（stage_stats）と、根拠を上に置く診断（oracle_*）で使う
            "bridge_chunk": int(r["bridge_chunk_id"]) if "bridge_chunk_id" in r else None,
        }
        for r in rows
    ]


# 年月日の問い（syn_date の d1。行の kind で見分ける。2026-11-22 に足した）: 1 段・2 段の区分に混ぜず、種類 "date"（date1 の 1 段と
# date2 の 2 段 = 区分「年月日」）と "year"（year1 = 区分「年だけ」）として数える。d1 を読まないときは何も変わらない
DATE_KINDS = {"date1": "date", "date2": "date", "year1": "year"}


def syn_type(r):
    # syn の問いの種類: "single"（s1・s2）/ "compositional"（b1・m1 の 2 段）/ "comparison"（m1 の比較）/ "date"・"year"（d1）
    if r.get("kind") in DATE_KINDS:
        return DATE_KINDS[r["kind"]]
    return r.get("type") or ("compositional" if "bridge_chunk_id" in r else "single")


if EVAL_SET not in ("jemhopqa", "squad_dev", "syn"):
    raise ValueError(f"EVAL_SET が不明: {EVAL_SET!r}")
CORPUS_TITLES = corpus_titles()
_raw = []
if EVAL_SET == "jemhopqa":
    _splits = ["dev", "train"] if EVAL_SPLIT == "both" else [EVAL_SPLIT]
    _raw = [dict(r, split=s) for s in _splits for r in fetch_jemhopqa(s)]

if JEM_BRIDGE_BOTH and EVAL_SET == "jemhopqa" and EVAL_HALF == "train":
    raise ValueError(
        'JEM_BRIDGE_BOTH = True は EVAL_HALF = "eval" と組む（学習に回した半分を評価するときは使わない）'
    )
# JEM_BRIDGE_BOTH: 検索側の数だけに使う、学習に回した半分の問い（GOLD・生成には入れない）
_jem_both = bool(JEM_BRIDGE_BOTH) and EVAL_SET == "jemhopqa" and EVAL_HALF is not None
JEM_OTHER_ITEMS = []
EVAL_ITEMS = {"jemhopqa": list, "squad_dev": load_squad_dev, "syn": load_syn}[EVAL_SET]()
for r in _raw:
    gold_titles = list(dict.fromkeys(d[0] for d in r["derivations"]))
    if FILTER_IN_CORPUS and not all(t in CORPUS_TITLES for t in gold_titles):
        continue
    _other = EVAL_HALF is not None and jem_half(r["split"], r["qid"]) != EVAL_HALF
    if _other and not _jem_both:
        continue
    (JEM_OTHER_ITEMS if _other else EVAL_ITEMS).append(
        {
            "q_id": f"jem_{r['split']}_{r['qid']}",
            "question": r["question"],
            "answer": r["answer"],
            "type": r["type"],
            "gold_titles": gold_titles,
            # 1 段目の答え（1 つ目の記事を主語とする derivations の目的語）。2 つ目の記事名の別の表記を探すのに使う（BRIDGE_DIAG）
            "bridge_names": [
                o
                for d in r["derivations"]
                if d[0] == gold_titles[0]
                for o in (d[2] if isinstance(d[2], list) else [d[2]])
                if isinstance(o, str)
            ],
            # 主語の記事・関係・目的語の行（oracle_* の診断で根拠のチャンクを探すのに使う）
            "derivations": r["derivations"],
        }
    )
EVAL_ITEMS = EVAL_ITEMS[:EVAL_LIMIT]
GOLD = {it["q_id"]: it for it in EVAL_ITEMS}
JEM_OTHER = {it["q_id"]: it for it in JEM_OTHER_ITEMS[:EVAL_LIMIT]}  # q_id → 問い（GOLD と同じ形）

os.makedirs(BASE_DIR, exist_ok=True)
EVAL_QUESTIONS_PATH = os.path.join(BASE_DIR, "eval_questions.json")
write_json(
    EVAL_QUESTIONS_PATH,
    [{"q_id": it["q_id"], "question": it["question"]} for it in EVAL_ITEMS],
)
print(
    f"{EVAL_SET}: 評価に使う {len(EVAL_ITEMS)} 問 / 型ごと",
    dict(Counter(it["type"] for it in EVAL_ITEMS)),
)
JEM_OTHER_QUESTIONS_PATH = os.path.join(BASE_DIR, "eval_questions_train_half.json")
if JEM_OTHER:
    write_json(
        JEM_OTHER_QUESTIONS_PATH,
        [{"q_id": q, "question": it["question"]} for q, it in JEM_OTHER.items()],
    )
    print(
        f"JEM_BRIDGE_BOTH: 検索側の数だけに使う、学習に回した半分 {len(JEM_OTHER)} 問 / 型ごと",
        dict(Counter(it["type"] for it in JEM_OTHER.values())),
    )
elif JEM_BRIDGE_BOTH:
    print(
        f"JEM_BRIDGE_BOTH = True だが、EVAL_SET {EVAL_SET!r}・EVAL_HALF {EVAL_HALF!r} なので何もしない"
        "（効くのは JEMHopQA の評価の半分を測るときだけ）"
    )

# %% [markdown]
# ## 指標の定義

# %%
# [eval3.1 metrics]
import unicodedata
from collections import Counter

_PUNCT = re.compile(r"[\s「」『』（）()\[\]【】、。，．,.・:：;；!！?？\"'“”‘’〜~ー-]")
ABSTAIN = "特定できません"
TYPES = ("all", "compositional", "comparison")


def norm(s):
    return _PUNCT.sub("", unicodedata.normalize("NFKC", s or "").lower())


# 比較型の正解 YES / NO に、回答の先頭の「はい」「いいえ」も一致とみなす（contains_yn）。
# 元の contains は表記のまま比べるので、日本語で答えた比較型は必ず 0 になる（batch004 で判明）
YES_NO = {"yes": ("はい", "yes"), "no": ("いいえ", "no")}
# syn m1 の比較型の正解（はい / いいえ）。資料に文字列として出ないので、資料の中の正解文字列を探す指標では数えない
YES_NO_JA = {"はい", "いいえ"}


def contains_yn(pred, gold):
    g = norm(gold)
    if g in YES_NO:
        return float(norm(pred).startswith(YES_NO[g]))
    return float(bool(g) and g in norm(pred))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def char_f1(pred, gold):
    p, g = Counter(norm(pred)), Counter(norm(gold))
    common = sum((p & g).values())
    if not common:
        return 0.0
    prec, rec = common / sum(p.values()), common / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def retrieval_rows(gen_inputs, cutoffs):
    rows = {}
    for item in gen_inputs:
        g = GOLD[item["q_id"]]
        titles = [c["title"] for c in item["contexts"]]
        row = {"q_id": item["q_id"], "type": g["type"]}
        for k in cutoffs:
            found = set(titles[:k]) & set(g["gold_titles"])
            row[f"title_recall@{k}"] = len(found) / len(g["gold_titles"])
            row[f"all_titles@{k}"] = float(len(found) == len(g["gold_titles"]))
            row[f"answer_in_ctx@{k}"] = float(
                norm(g["answer"]) not in YES_NO_JA
                and any(norm(g["answer"]) in norm(c["text"]) for c in item["contexts"][:k])
            )
            if (
                "gold_chunks" in g
            ):  # syn: 正解のチャンク（全部）/ 同じ記事で答えを含むチャンクが上位 k 件にあるか
                ids = [int(c["chunk_id"]) for c in item["contexts"][:k]]
                row[f"gold_chunk@{k}"] = float(all(i in ids for i in g["gold_chunks"]))
                row[f"answer_chunk@{k}"] = float(any(i in g["answer_chunks"] for i in ids))
        rows[item["q_id"]] = row
    return rows


def recall_probe(gen_inputs, cutoffs):
    # 提出用ノートの [step5.1] の SEARCHERS・fuse をそのまま使い、リランク前の候補を検索ごとに取り出す
    lists = {name: {} for name in RETRIEVERS}
    if len(RETRIEVERS) > 1:
        lists["fused"], lists["union"] = {}, {}
    for item in gen_inputs:
        q = item["question"]
        res = {name: SEARCHERS[name](q) for name in RETRIEVERS}
        for name in RETRIEVERS:
            lists[name][item["q_id"]] = [cid for cid, _ in res[name]][: max(cutoffs)]
        if len(RETRIEVERS) > 1:
            lists["fused"][item["q_id"]] = fuse(res)[: max(cutoffs)]
            lists["union"][item["q_id"]] = list(
                dict.fromkeys(cid for name in RETRIEVERS for cid, _ in res[name][: max(cutoffs)])
            )
    out = {}
    for lname, by_q in lists.items():
        ks = [len(RETRIEVERS) * max(cutoffs)] if lname == "union" else list(cutoffs)
        fake = [{"q_id": qid, "contexts": get_chunks(ids)} for qid, ids in by_q.items()]
        keys = [f"{m}@{k}" for k in ks for m in ("all_titles", "answer_in_ctx")]
        out[lname] = {"cutoffs": ks, "metrics": summarize(retrieval_rows(fake, ks), keys)}
    return out


def answer_rows(subm, gen_inputs, rank_inputs=None):
    # rank_inputs: gold_rank（順位別の表の区分）を測る資料。context_edit で並べ替えた候補では、並べ替える前の検索結果を渡す
    chunk_title = {c["chunk_id"]: c["title"] for it in gen_inputs for c in it["contexts"]}
    ctx_of = {it["q_id"]: it["contexts"] for it in gen_inputs}
    rank_ctx_of = {it["q_id"]: it["contexts"] for it in (rank_inputs or gen_inputs)}
    rows = {}
    for s in subm:
        g, pred = GOLD[s["q_id"]], s["answer"] or ""
        ctx, gans = ctx_of[s["q_id"]], norm(g["answer"])
        _has = [
            bool(gans) and gans not in YES_NO_JA and gans in norm(c["text"])
            for c in rank_ctx_of[s["q_id"]]
        ]
        _first = next((i for i, h in enumerate(_has) if h), None)
        _cited = next((c for c in ctx if c["chunk_id"] == s["chunk"]), None)
        rows[s["q_id"]] = {
            "q_id": s["q_id"],
            "type": g["type"],
            "pred": pred,
            "gold": g["answer"],
            "em": float(norm(pred) == norm(g["answer"])),
            "contains": float(bool(norm(g["answer"])) and norm(g["answer"]) in norm(pred)),
            "contains_yn": contains_yn(pred, g["answer"]),
            "char_f1": char_f1(pred, g["answer"]),
            "abstain": float(not pred or ABSTAIN in pred),
            "chunk_in_gold": float(chunk_title.get(s["chunk"]) in g["gold_titles"]),
            # 生成モデルに渡した資料のどれかに正解文字列があるか（内訳表で使う）
            "answer_in_ctx": float(
                bool(norm(g["answer"]))
                and norm(g["answer"]) not in YES_NO_JA
                and any(norm(g["answer"]) in norm(c["text"]) for c in ctx_of[s["q_id"]])
            ),
            # 順位（0 = 最上位）。gold_rank = 正解文字列を含む最初の資料、pred_rank = モデルが根拠に選んだ資料。無ければ None
            # context_edit で並べ替えた候補では、並べ替える前の順位（rank_inputs）
            "gold_rank": _first,
            # 実際に渡した並びで、正解文字列を含む最初の資料の順位
            "gold_rank_given": next(
                (i for i, c in enumerate(ctx) if gans and gans in norm(c["text"])), None
            ),
            # 正解文字列を含む最初の資料が、正解記事（JEMHopQA の derivations の主語）の資料か。偶然の一致を見分ける
            "ans_chunk_gold": None
            if _first is None
            else rank_ctx_of[s["q_id"]][_first]["title"] in g["gold_titles"],
            # 10 件のうち正解文字列を含む資料の数
            "n_ans_ctx": sum(_has),
            "pred_rank": next((i for i, c in enumerate(ctx) if c["chunk_id"] == s["chunk"]), None),
            # 根拠に選んだ資料に正解文字列があるか。正解が YES / NO の問いは資料に文字列が出ないので None。
            # 資料を選ばなかった（chunk が null）ときは 0。本番の点は 0.5 刻みで、chunk も採点されているなら chunk の点に近い
            "chunk_has_answer": None
            if not gans or gans in YES_NO or gans in YES_NO_JA
            else float(_cited is not None and gans in norm(_cited["text"])),
            "chunk_null": float(_cited is None),
        }
        if "gold_chunks" in g:
            # syn: 根拠に選んだ資料が正解のチャンクそのものか / 同じ記事で答えを含むチャンクか。
            # 本番の点の見立て（1 問 0 / 0.5 / 1）: answer と chunk を半分ずつ。answer の一致の仕方は分からないので em 型と contains 型の 2 つ
            _row = rows[s["q_id"]]
            _row["chunk_exact"] = float(
                s["chunk"] is not None and int(s["chunk"]) in g["gold_chunks"]
            )
            _row["chunk_answer_article"] = float(
                s["chunk"] is not None and int(s["chunk"]) in g["answer_chunks"]
            )
            _row["score_em"] = 0.5 * _row["em"] + 0.5 * _row["chunk_exact"]
            _row["score_contains"] = 0.5 * _row["contains"] + 0.5 * _row["chunk_exact"]
            # chunk の採点が「答えを含む同じ記事のチャンクならどれでも」の場合の見立て
            _row["score_em_article"] = 0.5 * _row["em"] + 0.5 * _row["chunk_answer_article"]
            # 並べ替える前の検索結果（rank_inputs）での順位（0 始まり。無ければ None）。段ごとの落とし方（stage_stats）で使う:
            # 正解のチャンク（複数なら全部そろう順位 = いちばん下のもの）/ 同じ記事で答えを含むチャンクの最上位 /
            # 2 段の問いの 1 つ目の記事のチャンク A
            _rids = [int(c["chunk_id"]) for c in rank_ctx_of[s["q_id"]]]
            _gr = [_rids.index(i) if i in _rids else None for i in g["gold_chunks"]]
            _row["gold_chunk_rank"] = None if any(x is None for x in _gr) else max(_gr)
            _row["answer_chunk_rank"] = next(
                (k for k, i in enumerate(_rids) if i in g["answer_chunks"]), None
            )
            _row["bridge_chunk_rank"] = (
                _rids.index(g["bridge_chunk"]) if g.get("bridge_chunk") in _rids else None
            )
    return rows


# syn: 正解のチャンクが、並べ替える前の検索結果のどこにあったか（段ごとの落とし方の区分。上から順に最初に当てはまるもの）
STAGE_BUCKETS = (
    ("1 位", lambda r: r["gold_chunk_rank"] == 0),
    ("2 位", lambda r: r["gold_chunk_rank"] == 1),
    ("3 位より下", lambda r: r["gold_chunk_rank"] is not None and r["gold_chunk_rank"] >= 2),
    (
        "無い（同じ記事の答え入りのチャンクはある）",
        lambda r: r["gold_chunk_rank"] is None and r["answer_chunk_rank"] is not None,
    ),
    ("無い", lambda r: r["gold_chunk_rank"] is None and r["answer_chunk_rank"] is None),
)
# 2 段の問いで 2 つ目の記事を選べたか（BRIDGE_DIAG の区分 BRIDGE_DIAG_NAMES をまとめたもの）
STAGE_BRIDGE = (
    ("選んだ", ("1",)),
    ("絞った記事にあったのに別の記事を選んだ", ("2",)),
    ("拾ったのに絞るときに落ちた", ("3",)),
    ("拾えなかった", ("4a", "4b", "4c", "4d", "4e")),
)


def stage_count(sel):
    # 区分の中の問いの数と、答えが正しい（contains）・em・根拠に選んだ資料が正解のチャンクそのもの（chunk_exact）の数
    return {
        "n": len(sel),
        "contains": sum(bool(r["contains"]) for r in sel),
        "em": sum(bool(r["em"]) for r in sel),
        "chunk_exact": sum(bool(r["chunk_exact"]) for r in sel),
    }


def stage_stats(rows, ret_rows):
    # syn: 問いの種類ごとの、段ごとの落とし方。
    # by_rank = 正解のチャンクの順位の区分（STAGE_BUCKETS）ごと。
    # loss = 3 つに分けた数: 検索で落とした（正解のチャンクも同じ記事の答え入りのチャンクも、渡した資料に無い）/
    #   回答モデルで落とした（どちらかがあるのに答えが違う）/ 答えが正しい。
    # by_bridge = 2 段の問いで 2 つ目の記事を選べたか（STAGE_BRIDGE）ごと。検索の行に bridge_diag があるとき（BRIDGE_DIAG = True）だけ
    out = {}
    for typ in sorted({r["type"] for r in rows.values()}):
        sel = [r for r in rows.values() if r["type"] == typ]
        st = {
            "n": len(sel),
            "by_rank": {name: stage_count([r for r in sel if f(r)]) for name, f in STAGE_BUCKETS},
        }
        miss = [r for r in sel if STAGE_BUCKETS[-1][1](r)]
        have = [r for r in sel if not STAGE_BUCKETS[-1][1](r)]
        st["loss"] = {
            "retrieval": len(miss),
            "retrieval_but_right": sum(bool(r["contains"]) for r in miss),
            "reader": sum(not r["contains"] for r in have),
            "right": sum(bool(r["contains"]) for r in have),
            "right_and_chunk": sum(bool(r["contains"] and r["chunk_exact"]) for r in have),
        }
        diag = {r["q_id"]: ret_rows.get(r["q_id"], {}).get("bridge_diag") for r in sel}
        if any(diag.values()):
            st["by_bridge"] = {
                name: stage_count([r for r in sel if diag[r["q_id"]] in keys])
                for name, keys in STAGE_BRIDGE
            }
            st["bridge_chunk_in"] = sum(r["bridge_chunk_rank"] is not None for r in sel)
        out[typ] = st
    return out


def chunk_stats(rows):
    # 根拠に選んだ資料（chunk）の当たり方。正解が YES / NO の問いは除く（資料に正解文字列が出ない）
    sel = [r for r in rows.values() if r["chunk_has_answer"] is not None]

    def count(f):
        return sum(1 for r in sel if f(r))

    return {
        "n": len(sel),
        "n_yes_no": len(rows) - len(sel),
        "has_answer": round(mean(r["chunk_has_answer"] for r in sel), 4) if sel else None,
        # 答え（em）× 選んだ資料に正解文字列があるか の 4 通り
        "em_has": count(lambda r: r["em"] and r["chunk_has_answer"]),
        "em_lacks": count(lambda r: r["em"] and not r["chunk_has_answer"]),
        "noem_has": count(lambda r: not r["em"] and r["chunk_has_answer"]),
        "noem_lacks": count(lambda r: not r["em"] and not r["chunk_has_answer"]),
        # 答えに正解文字列を含むのに、選んだ資料には無い（部分一致で答えが合っている問い）
        "contains_lacks": count(lambda r: r["contains"] and not r["chunk_has_answer"]),
        # 選んだ資料に正解文字列が無いが、渡した 10 件のどれかにはある = 選び方の誤り（検索を変えずに直せる）
        "lacks_in_ctx": count(lambda r: not r["chunk_has_answer"] and r["answer_in_ctx"]),
        # 選んだ資料に正解文字列が無いが、正解記事のチャンクではある = 同じ記事の別のチャンクを選んだ
        "lacks_gold_article": count(lambda r: not r["chunk_has_answer"] and r["chunk_in_gold"]),
        "null": count(lambda r: r["chunk_null"]),
    }


def chunk_line(c):
    return (
        f"[資料] 正解が YES / NO でない {c['n']} 問（除いた YES / NO {c['n_yes_no']} 問）: 選んだ資料に正解文字列 {c['has_answer']}"
        f" | em○資料○ {c['em_has']} / em○資料× {c['em_lacks']} / em×資料○ {c['noem_has']} / em×資料× {c['noem_lacks']}"
        f" | contains○資料× {c['contains_lacks']} | 資料× のうち 10 件に正解あり {c['lacks_in_ctx']}・正解記事のチャンク {c['lacks_gold_article']}"
        f" | 資料を選ばない {c['null']}"
    )


def answer_side_marks(qids):
    # 根拠○の印（JEMHopQA の 2 段の問い = compositional だけ。2026-11-22 に足した。診断専用 = 正解を使う）。
    # 答えの側のチャンク = derivations の最後の行の主語の記事（答えが書いてある記事）の先頭 ORACLE_MAX_CHUNKS チャンクのうち、
    # 正解の文字列（norm）を含むもの全部。[種類] の「答えのチャンク」（evidence_chunks = 同じ記事・同じ範囲で、最後の行の目的語を含む
    # 最初の 1 つ、無ければ先頭チャンク）とは、探す文字列（目的語でなく正解）と、当たったものを全部とる・先頭チャンクで代えない所が違う。
    # q_id → chunk_id の集合（空 = 印を付けられない）。比較の問い（はい・いいえ など）と derivations の無い問い（syn など）は入れない
    if "TITLE_CHUNKS" not in globals():  # 提出用ノートは BRIDGE のときだけ作る
        globals()["TITLE_CHUNKS"] = build_title_chunks()
    out = {}
    for q in qids:
        g = GOLD[q]
        if g["type"] != "compositional" or not g.get("derivations"):
            continue
        gans = norm(g["answer"])
        ids = TITLE_CHUNKS.get(g["derivations"][-1][0], [])[:ORACLE_MAX_CHUNKS]
        if not gans or gans in YES_NO or gans in YES_NO_JA or not ids:
            out[q] = set()
            continue
        out[q] = {int(c["chunk_id"]) for c in get_chunks(ids) if gans in norm(c["text"])}
    return out


def derivation_marks(qids):
    # 位置の印（JEMHopQA の derivations のある問い全部 = 2 段と比較。2026-11-22 に足した。診断専用 = 正解を使う。保存するだけで表には出さない）。
    # derivations の行ごとに、主語の記事の先頭 ORACLE_MAX_CHUNKS チャンクのうち、norm した目的語（2 文字以上。はい・いいえ・YES・NO は除く。
    # evidence_chunks と同じ形）のどれかを含むもの全部。evidence_chunks（最初の 1 つ・無ければ先頭チャンク）と違い、当たったものを全部とり、
    # 先頭チャンクで代えない。q_id → 行ごとの chunk_id の集合のリスト（空の集合 = その行は印を付けられない）
    if "TITLE_CHUNKS" not in globals():  # 提出用ノートは BRIDGE のときだけ作る
        globals()["TITLE_CHUNKS"] = build_title_chunks()
    texts = {}  # 主語の記事 → [(chunk_id, norm した本文)]（同じ記事を 2 回読まない）
    out = {}
    for q in qids:
        g = GOLD[q]
        if not g.get("derivations"):
            continue
        marks = []
        for subj, _rel, objs in g["derivations"]:
            forms = [
                norm(o) for o in (objs if isinstance(objs, list) else [objs]) if isinstance(o, str)
            ]
            forms = [f for f in forms if len(f) >= 2 and f not in YES_NO and f not in YES_NO_JA]
            if subj not in texts:
                ids = TITLE_CHUNKS.get(subj, [])[:ORACLE_MAX_CHUNKS]
                texts[subj] = [(int(c["chunk_id"]), norm(c["text"])) for c in get_chunks(ids)]
            marks.append({i for i, t in texts[subj] if any(f in t for f in forms)})
        out[q] = marks
    return out


def position_fields(contexts, deriv_marks, ans_marks=None):
    # 印のチャンクが渡した資料（並べ替える前の検索結果）の何位にあるか（0 始まり。無ければ None）。per_question.jsonl に足す項目:
    # deriv_rank / deriv_marked = derivations の行ごとの、印のチャンクのいちばん上の位置 / 印を付けられたか（derivation_marks）。
    # ans_side_rank / ans_side_marked = 答えの側の印（answer_side_marks。2 段の問いだけ）のいちばん上の位置 / 印を付けられたか
    ids = [int(c["chunk_id"]) for c in contexts]

    def top(m):
        return next((k for k, i in enumerate(ids) if i in m), None)

    out = {
        "deriv_rank": [top(m) for m in deriv_marks],
        "deriv_marked": [bool(m) for m in deriv_marks],
    }
    if ans_marks is not None:
        out["ans_side_rank"] = top(ans_marks)
        out["ans_side_marked"] = bool(ans_marks)
    return out


def answer_side_stats(rows, marks):
    # 根拠○（ans_side_chunk）= 根拠に選んだチャンクが答えの側のチャンク（印）のどれか。印のある問いだけで数える
    sel = [r for q, r in rows.items() if marks.get(q)]
    ok = sum(bool(r["ans_side_chunk"]) for r in sel)
    return {
        "n_comp": sum(q in marks for q in rows),
        "n": len(sel),
        "ok": ok,
        "rate": round(ok / len(sel), 4) if sel else None,
        "em_ok": sum(bool(r["em"] and r["ans_side_chunk"]) for r in sel),
        "em_ng": sum(bool(r["em"] and not r["ans_side_chunk"]) for r in sel),
    }


def answer_side_line(e):
    return (
        f"[根拠] 2 段の問い {e['n_comp']} 問のうち、答えの側のチャンクに印を付けられた {e['n']} 問: "
        f"根拠○ {e['ok']}（{'-' if e['rate'] is None else format(e['rate'], '.3f')}）"
        f" | em○根拠○ {e['em_ok']} / em○根拠× {e['em_ng']}（比較の問いは数えない）"
    )


YN_KEYS = (
    "n",
    "exact",
    "exact_yes",
    "exact_no",
    "exact_ok",
    "loose",
    "hai",
    "iie",
    "other",
    "chunk_null",
)


def yn_stats(rows):
    # [yn] はい・いいえの問い（正解を norm すると yes か no）の答えの書き方（2026-11-27 に足した。数だけ）。回答 = pred の前後の空白だけを
    # 除いた文字列（norm しない）。上から順に最初に当てはまるものに数える: exact = 字まで "YES" か "NO"（exact_yes / exact_no、
    # exact_ok = そのうち正解と字まで同じ）/ loose = norm すると yes か no（"Yes"・"YES。" など）/ hai・iie = 「はい」「いいえ」で始まる /
    # other = 残り。chunk_null = その問いのうち chunk_id が null（per_question の chunk_null と同じ）。その問いが無ければ None
    sel = [r for r in rows.values() if norm(r["gold"]) in YES_NO]
    if not sel:
        return None
    out = dict.fromkeys(YN_KEYS, 0)
    for r in sel:
        p = r["pred"].strip()
        out["n"] += 1
        out["chunk_null"] += int(bool(r["chunk_null"]))
        if p in ("YES", "NO"):
            out["exact"] += 1
            out["exact_yes" if p == "YES" else "exact_no"] += 1
            out["exact_ok"] += int(p == r["gold"].strip())
        elif norm(p) in YES_NO:
            out["loose"] += 1
        elif p.startswith("はい"):
            out["hai"] += 1
        elif p.startswith("いいえ"):
            out["iie"] += 1
        else:
            out["other"] += 1
    return out


RANK_BUCKETS = (("1位", 0, 0), ("2〜3位", 1, 2), ("4〜10位", 3, 9), ("11〜20位", 10, 19))


def rank_stats(rows):
    # 正解を含む資料の順位別の contains と、根拠に選んだ資料の順位、比較型の はい/いいえ の数
    out = {}
    for name, lo, hi in RANK_BUCKETS:
        sel = [
            r for r in rows.values() if r["gold_rank"] is not None and lo <= r["gold_rank"] <= hi
        ]
        out[name] = {
            "n": len(sel),
            "contains": round(mean(r["contains"] for r in sel), 4) if sel else None,
        }
    picked = [r["pred_rank"] for r in rows.values() if r["pred_rank"] is not None]
    out["pred_rank0"] = round(picked.count(0) / len(picked), 4) if picked else None
    comp = [norm(r["pred"]) for r in rows.values() if r["type"] == "comparison"]
    # 順位ごとの内訳: 渡した並びで 1 位に正解の資料があった割合 / 問いの種類 / 正解の資料が正解記事か / 正解文字列を含む資料の数
    groups = {
        "2段": lambda r: r["type"] == "compositional",
        "比較": lambda r: r["type"] == "comparison",
        "正しい記事": lambda r: r["ans_chunk_gold"] is True,
        "別の記事": lambda r: r["ans_chunk_gold"] is False,
        "文字列1件": lambda r: r["n_ans_ctx"] == 1,
        "2件以上": lambda r: r["n_ans_ctx"] >= 2,
    }
    for name, lo, hi in RANK_BUCKETS[:3]:
        sel = [
            r for r in rows.values() if r["gold_rank"] is not None and lo <= r["gold_rank"] <= hi
        ]
        detail = {
            "top1_given": round(mean(r["gold_rank_given"] == 0 for r in sel), 4) if sel else None
        }
        for gname, f in groups.items():
            sub = [r for r in sel if f(r)]
            detail[gname] = {
                "n": len(sub),
                "contains": round(mean(r["contains"] for r in sub), 4) if sub else None,
            }
        out[name]["detail"] = detail
    out["yn"] = {
        "はい": sum(p.startswith("はい") for p in comp),
        "いいえ": sum(p.startswith("いいえ") for p in comp),
        "その他": sum(not p.startswith(("はい", "いいえ")) for p in comp),
    }
    return out


def breakdown(rows):
    # 「渡した資料に正解文字列があったか」で問いを 2 群に分け、群ごとの回答指標を出す。
    # あり群の取りこぼし = 生成側の失敗、なし群 = 検索側の失敗（比較型の YES/NO は文字列が資料に出ないので、なし群に入りやすい）
    out = {}
    for key, flag in (("in_ctx", 1.0), ("not_in_ctx", 0.0)):
        sel = [r for r in rows.values() if r["answer_in_ctx"] == flag]
        out[key] = {
            "n": len(sel),
            "comparison": sum(r["type"] == "comparison" for r in sel),
            **{
                k: round(mean(r[k] for r in sel), 4) if sel else None
                for k in ("em", "contains", "contains_yn", "abstain")
            },
        }
    return out


def summarize(rows, keys):
    out = {}
    for typ in TYPES:
        sel = [r for r in rows.values() if typ == "all" or r["type"] == typ]
        if not sel:  # この評価セットに無い型（squad_dev の比較型など）
            out[typ] = {"n": 0}
            continue
        out[typ] = {"n": len(sel), **{k: round(mean(r[k] for r in sel), 4) for k in keys}}
    return out


def save_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows.values():
            q = GOLD[row["q_id"]]["question"]
            f.write(json.dumps(dict(row, question=q), ensure_ascii=False) + "\n")


# %% [markdown]
# ## 検索の候補を順に実行する

# %%
# [eval4.1 retrieval]
import contextlib

BRIDGE_DIAG_NAMES = {
    "1": "2 つ目の記事を正しく選んだ",
    "2": "絞った記事にあったのに別の記事を選んだ",
    "3": "拾ったのに、記事を絞るときに落ちた",
    "4a": "拾えなかった: 上位の本文に記事名がそのまま出ている（拾い方で落ちた）",
    "4b": "拾えなかった: 上位の本文に、括弧を除いた記事名か 1 段目の答えの表記で出ている",
    "4c": "拾えなかった: 拾う範囲より下の資料の本文に出ている",
    "4d": "拾えなかった: 1 段目の記事の、10 件に無いチャンクに出ている",
    "4e": "拾えなかった: 1 段目の記事（先頭から BRIDGE_DIAG_MAX_CHUNKS 件）に出てこない",
}


@contextlib.contextmanager
def gold_with(extra):
    # GOLD に問いを足して使う間だけ（JEM_BRIDGE_BOTH の両方の半分の数）。抜けるときに元の GOLD（評価の半分）に戻す
    global GOLD
    saved = GOLD
    GOLD = {**saved, **extra}
    try:
        yield
    finally:
        GOLD = saved


def retrieval_pass(ov, run_id, questions_path, qids):
    # 提出用ノートの検索のセルを順に実行する（[step1.1] を上書き → 質問ファイルを評価用に差し替える → [step6.2] まで）。
    # generation_inputs・BRIDGE_LOG などは提出用ノートのセルがこのノートの名前空間に作る。qids = 読み込んでよい問いの q_id
    global QUESTIONS_PATH
    run_step(
        "step1.1", apply_overrides(STEPS["step1.1"], dict(ov, RUN_ID=run_id, QUESTION_LIMIT=None))
    )
    run_step("step1.3")  # 選んだ検索のインデックスを取得する（取得済みなら飛ばす）
    QUESTIONS_PATH = questions_path  # [step1.1] が戻したパスを評価用に差し替える
    run_step("step2.1")
    if not questions or not all(q["q_id"] in qids for q in questions):
        raise RuntimeError("評価用以外の質問が読み込まれた。QUESTIONS_PATH を確認すること")
    for _tag in ("step3.1", "step3.2", "step4.1", "step4.2", "step5.1", "step6.1"):
        run_step(_tag)
    # [step6.2] は最後の式の値（全資料）を表示して重いので、末尾に ; を付けて表示を止める
    run_step("step6.2", STEPS["step6.2"].rstrip() + ";")


def bridge_pre_order(ctx, log):
    # BRIDGE の前の並びに戻す（選んだチャンクを抜き、元から 10 件にあったならその位置に戻す。
    # 10 件の外から入れたときは 9 件になる。BRIDGE_POSITION 位以上にあって動かさなかったときはそのまま）
    pid, was = log.get("picked_chunk"), log.get("was_in_top")
    if pid is None or (was and was <= BRIDGE_POSITION):
        return list(ctx)
    rest = [c for c in ctx if c["chunk_id"] != pid]
    if was:
        rest.insert(was - 1, next(c for c in ctx if c["chunk_id"] == pid))
    return rest


def bridge_name_forms(g, title):
    # 2 つ目の記事名の表記: そのまま・末尾の括弧（曖昧さ回避）を除いた形・1 段目の答え。比べるときは norm() をかける
    # （短すぎる表記はどこにでも一致するので、記事名を拾うときと同じ最小の長さ未満は使わない）
    base = re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", title)
    forms = {norm(s) for s in [title, base, *g.get("bridge_names", [])]}
    return {f for f in forms if len(f) >= HOP2_MIN_TITLE_CHARS}


def bridge_diag(comp_qids, blog, inputs):
    # 2 段の問いで、2 つ目の記事（gold_titles[1:]）を選べなかった理由を 1 つに分ける（BRIDGE_DIAG_NAMES の順に最初に当てはまるもの）。
    # 1 段目の記事（gold_titles[0]）の位置は BRIDGE の前の並びで見る（0 = 10 件に無い）
    out = {}
    for q in comp_qids:
        log, g = blog[q], GOLD[q]
        seconds, first = g["gold_titles"][1:], g["gold_titles"][0]
        pre = bridge_pre_order(inputs[q]["contexts"], log)
        d = {
            "first_rank": next((i + 1 for i, c in enumerate(pre) if c["title"] == first), 0),
            "top_titles": [c["title"] for c in pre[:BRIDGE_SOURCE_TOP]],
        }
        if log.get("picked_title") in seconds:
            _a = norm(g["answer"])
            _pick = get_chunks([log["picked_chunk"]])[0]
            d.update(bucket="1", answer_in_pick=bool(_a) and _a in norm(_pick["text"]))
        elif any(t in seconds for t in log.get("shortlist", [])):
            d["bucket"] = "2"
        elif any(t in seconds for t in log.get("candidates", [])):
            d["bucket"] = "3"
        else:
            top = [c["text"] for c in pre[:BRIDGE_SOURCE_TOP]]
            raw = [t for t in seconds if any(t in x for x in top)]
            forms = set().union(*(bridge_name_forms(g, t) for t in seconds))

            def _has(texts, forms=forms):
                return any(f in norm(x) for x in texts for f in forms)

            if raw:
                t = raw[0]
                why = (
                    "質問に含まれる"
                    if t in g["question"]
                    else "1 位の記事そのもの"
                    if pre and t == pre[0]["title"]
                    else "年・日付"
                    if BRIDGE_SKIP_TITLE.fullmatch(t)
                    else "記事名の長さが範囲外"
                    if not HOP2_MIN_TITLE_CHARS <= len(t) <= HOP2_MAX_TITLE_CHARS
                    else "拾う数の上限で打ち切り"
                    if len(log.get("candidates", [])) >= BRIDGE_SCAN_TITLES
                    else "長い記事名と重なる"
                )
                d.update(bucket="4a", why=why)
            elif _has(top):
                d["bucket"] = "4b"
            elif _has(c["text"] for c in pre[BRIDGE_SOURCE_TOP:]):
                d["bucket"] = "4c"
            else:
                _ids = TITLE_CHUNKS.get(first, [])[:BRIDGE_DIAG_MAX_CHUNKS]
                d["bucket"] = "4d" if _has(c["text"] for c in get_chunks(_ids)) else "4e"
        out[q] = d

    def _rk(r):
        return (
            "1 位" if r == 1 else "2〜3 位" if 2 <= r <= 3 else "4〜10 位" if r else "10 件に無い"
        )

    print(
        f"[diag] 2 段の問い {len(out)} 問で 2 つ目の記事を選べたか（拾う範囲 = BRIDGE の前の並びの上位 {BRIDGE_SOURCE_TOP} 件）。"
        "かっこ内 = 1 段目の記事の位置 1 位 / 2〜3 位 / 4〜10 位 / 10 件に無い"
    )
    for b, name in BRIDGE_DIAG_NAMES.items():
        ds = [d for d in out.values() if d["bucket"] == b]
        rk = Counter(_rk(d["first_rank"]) for d in ds)
        extra = (
            f"。選んだチャンクに正解文字列 {sum(d['answer_in_pick'] for d in ds)}"
            if b == "1"
            else f"。理由 {dict(Counter(d['why'] for d in ds))}"
            if b == "4a" and ds
            else ""
        )
        print(
            f"  {b} {name}: {len(ds)}（{rk['1 位']} / {rk['2〜3 位']} / {rk['4〜10 位']} / {rk['10 件に無い']}）{extra}"
        )
    for b in list(BRIDGE_DIAG_NAMES)[1:]:
        for q in [q for q, d in out.items() if d["bucket"] == b][:BRIDGE_DIAG_EXAMPLES]:
            log = blog[q]
            print(
                f"  [{b}] {GOLD[q]['question']}  正解記事 {GOLD[q]['gold_titles']}  1 段目の答え {GOLD[q].get('bridge_names', [])}"
                f"\n      上位の記事 {out[q]['top_titles']} → 絞った {log.get('shortlist', [])} → 選んだ {log.get('picked_title')!r}"
            )
    return out


def bridge_report(items, bridge_log, tag="[bridge]", examples=None):
    # BRIDGE の候補の [bridge] の行（2 段目の資料を 1 件置いた結果 = 提出用ノートの BRIDGE_LOG）。items = 問い（generation_inputs の形）、
    # bridge_log = 問いの文 → 記録、examples = 表示する問いの例の数（None なら BRIDGE_EXAMPLES）。q_id → 記録を返す。
    # 選んだ記事が正解記事か（2 段の問いでは 1 つ目以外の正解記事か）、選んだチャンクが元はどこにあったか（0 = 10 件に無かった）
    examples = BRIDGE_EXAMPLES if examples is None else examples
    _blog = {it["q_id"]: bridge_log.get(it["question"], {}) for it in items}

    def _bgold(q, log=_blog):
        return log[q].get("picked_title") in GOLD[q]["gold_titles"]

    def _bsecond(q, log=_blog):
        return log[q].get("picked_title") in GOLD[q]["gold_titles"][1:]

    _bq = list(_blog)
    _bcomp = [q for q in _bq if GOLD[q]["type"] == "compositional"]
    _bpick = [q for q in _bq if _blog[q].get("picked_title")]
    _bfrom = Counter(
        "10 件に無い"
        if _blog[q]["was_in_top"] == 0
        else "上（動かさない）"
        if _blog[q]["was_in_top"] <= BRIDGE_POSITION
        else "下から移した"
        for q in _bpick
    )
    _nc = sorted(len(_blog[q].get("candidates", [])) for q in _bq)
    print(
        f"{tag} 1 件を選んだ問い {len(_bpick)} / {len(_bq)}（拾った記事の数 中央値 {_nc[len(_nc) // 2]}）。"
        f"選んだ記事が正解記事 {sum(_bgold(q) for q in _bpick)}。元の位置 {dict(_bfrom)}"
    )
    if _bcomp:
        print(
            f"{tag} 2 段の問い {len(_bcomp)} 問: 選んだ {sum(q in _bpick for q in _bcomp)}、"
            f"選んだ記事が 2 つ目以降の正解記事 {sum(_bsecond(q) for q in _bcomp)}、"
            f"絞った記事に 2 つ目以降の正解記事が入った {sum(any(t in GOLD[q]['gold_titles'][1:] for t in _blog[q].get('shortlist', [])) for q in _bcomp)}、"
            f"拾った記事に入った {sum(any(t in GOLD[q]['gold_titles'][1:] for t in _blog[q].get('candidates', [])) for q in _bcomp)}"
        )
    if any("alias" in _blog[q] for q in _bq):
        # 括弧付きの記事名も拾った候補（提出用ノートの BRIDGE_ALIAS。記録の alias = 括弧を除いた名前で当てて足した記事）:
        # 足した問いの数と、足した問いでの記事の数。2 段の問いでは、足した記事に 2 つ目以降の正解記事がある問い（この候補の的）で、
        # その記事が絞った記事に残ったか・選んだか。数だけを出し、問いの例は出さない
        _aq = [q for q in _bq if _blog[q].get("alias")]
        _an = sorted(len(_blog[q]["alias"]) for q in _aq)
        _ag = {
            q: [t for t in _blog[q]["alias"] if t in GOLD[q]["gold_titles"][1:]]
            for q in _bcomp
            if _blog[q].get("alias")
        }
        _ag = {q: ts for q, ts in _ag.items() if ts}
        print(
            f"{tag} 括弧付きの記事: 候補に足した問い {len(_aq)} / {len(_bq)}"
            f"（足した記事の数 中央値 {_an[len(_an) // 2] if _an else 0}・最大 {_an[-1] if _an else 0}）"
            + (
                f"。2 段の問い {len(_bcomp)} 問で、足した記事に 2 つ目以降の正解記事がある {len(_ag)}、"
                f"そのうち絞った記事に残った {sum(any(t in _blog[q].get('shortlist', []) for t in ts) for q, ts in _ag.items())}・"
                f"選んだ {sum(_blog[q].get('picked_title') in ts for q, ts in _ag.items())}"
                if _bcomp
                else ""
            )
        )
    if _bcomp and BRIDGE_PICK != "rerank":
        # 選び方を変えた候補: 同じ問いで "rerank"（run026）なら選んだ記事（BRIDGE_LOG の rerank_title）と比べる
        def _rsecond(q, log=_blog):
            return log[q].get("rerank_title") in GOLD[q]["gold_titles"][1:]

        _diff = [q for q in _bcomp if _blog[q].get("picked_title") != _blog[q].get("rerank_title")]
        print(
            f"{tag} 選び方 {BRIDGE_PICK}: 2 段の問いで 2 つ目以降の正解記事を選んだ "
            f"{sum(_bsecond(q) for q in _bcomp)}（rerank なら {sum(_rsecond(q) for q in _bcomp)}）。"
            f"rerank と違う記事 {len(_diff)} 問（正解に変わった {sum(_bsecond(q) and not _rsecond(q) for q in _diff)}・"
            f"正解から外れた {sum(_rsecond(q) and not _bsecond(q) for q in _diff)}）"
        )
        if BRIDGE_PICK == "qwen":
            print(
                f"{tag} Qwen の答えが読めず rerank の記事にした問い "
                f"{sum(bool(_blog[q].get('picked_title')) and _blog[q].get('qwen_title') is None for q in _bq)} / {len(_bq)}"
            )
        for _q in _diff[:examples]:
            print(
                f"  {GOLD[_q]['question']}  正解記事 {GOLD[_q]['gold_titles']}"
                f"\n    rerank {_blog[_q].get('rerank_title')!r} → {BRIDGE_PICK} {_blog[_q].get('picked_title')!r}"
                f"（絞った {_blog[_q].get('shortlist', [])}）"
            )
    if _bcomp and BRIDGE_CHUNK != "rerank":
        # 置くチャンクの選び方を変えた候補: 2 つ目以降の正解記事を選んだ 2 段の問いで、置いたチャンクと
        # "rerank"（run026）なら置くチャンク（BRIDGE_LOG の rerank_chunk）に正解文字列があるか
        _bok = [q for q in _bcomp if _bsecond(q) and "rerank_chunk" in _blog[q]]
        _cids = list(
            dict.fromkeys(
                c for q in _bok for c in (_blog[q]["picked_chunk"], _blog[q]["rerank_chunk"])
            )
        )
        _ctext = dict(zip(_cids, get_chunks(_cids), strict=True))

        def _ans_in(q, cid, ct=_ctext):
            a = norm(GOLD[q]["answer"])
            return bool(a) and a not in YES_NO_JA and a in norm(ct[cid]["text"])

        _chg = [q for q in _bok if _blog[q]["picked_chunk"] != _blog[q]["rerank_chunk"]]
        print(
            f"{tag} チャンク {BRIDGE_CHUNK}: 2 段の問いで 2 つ目以降の正解記事を選んだ {len(_bok)} 問のうち、"
            f"置いたチャンクに正解文字列 {sum(_ans_in(q, _blog[q]['picked_chunk']) for q in _bok)}"
            f"（rerank なら {sum(_ans_in(q, _blog[q]['rerank_chunk']) for q in _bok)}）。"
            f"rerank と違うチャンク {len(_chg)} 問（正解文字列が入った "
            f"{sum(_ans_in(q, _blog[q]['picked_chunk']) and not _ans_in(q, _blog[q]['rerank_chunk']) for q in _chg)}・"
            f"外れた {sum(_ans_in(q, _blog[q]['rerank_chunk']) and not _ans_in(q, _blog[q]['picked_chunk']) for q in _chg)}）"
        )
        for _q in _chg[:examples]:
            _l = _blog[_q]
            print(
                f"  {GOLD[_q]['question']}  正解 {GOLD[_q]['answer']!r}  記事 {_l['picked_title']!r}"
                + (f"  採点に使った文 {_l['strip_query']!r}" if "strip_query" in _l else "")
                + f"\n    rerank {_ctext[_l['rerank_chunk']]['text'][:60]!r}"
                f"\n    → {BRIDGE_CHUNK} {_ctext[_l['picked_chunk']]['text'][:60]!r}"
            )
    if _bcomp:
        # 置くチャンクの選び方の余地（記録だけ。数だけを出し、問いの例は出さない）: 2 つ目以降の正解記事を選んだ 2 段の問いで、
        # 置いたチャンクに正解文字列が無いとき、同じ記事の先頭 BRIDGE_MAX_CHUNKS チャンク（置くチャンクを選ぶ範囲）の別のチャンクにあるか。
        # あるなら、最初にあるのは記事の中の何番目のチャンクか（1 = 先頭チャンク）
        _pok = [q for q in _bcomp if _bsecond(q)]
        _part = {
            q: list(TITLE_CHUNKS.get(_blog[q]["picked_title"], [])[:BRIDGE_MAX_CHUNKS])
            for q in _pok
        }
        _pids = list(
            dict.fromkeys(
                [_blog[q]["picked_chunk"] for q in _pok] + [c for q in _pok for c in _part[q]]
            )
        )
        _ptext = dict(zip(_pids, get_chunks(_pids), strict=True)) if _pids else {}

        def _pans(q, cid, ct=_ptext):
            a = norm(GOLD[q]["answer"])
            return bool(a) and a not in YES_NO_JA and a in norm(ct[cid]["text"])

        _phit = [q for q in _pok if _pans(q, _blog[q]["picked_chunk"])]
        _pmiss = [q for q in _pok if q not in _phit]
        _pwhere = {q: [i + 1 for i, c in enumerate(_part[q]) if _pans(q, c)] for q in _pmiss}
        _pother = [q for q in _pmiss if _pwhere[q]]
        _pfirst = Counter(
            "先頭チャンク"
            if _pwhere[q][0] == 1
            else "2〜5 番目"
            if _pwhere[q][0] <= 5
            else "6 番目より後ろ"
            for q in _pother
        )
        print(
            f"{tag} 置くチャンク: 2 段の問いで 2 つ目以降の正解記事を選んだ {len(_pok)} 問のうち、"
            f"置いたチャンクに正解文字列がある {len(_phit)} / 無い {len(_pmiss)}。"
            f"無い {len(_pmiss)} 問のうち、同じ記事の先頭 {BRIDGE_MAX_CHUNKS} チャンクの別のチャンクにある {len(_pother)}"
            f"（最初にある場所 {dict(_pfirst)}）/ どのチャンクにも無い {len(_pmiss) - len(_pother)}"
        )
    if globals().get("BRIDGE_TOP1"):
        # 1 位の資料の記事も 2 つ目の記事の候補に足した候補（提出用ノートの BRIDGE_TOP1）: 足した問いの数と、選ぶ役がその記事を選んだ数。
        # 2 段の問いでは、1 位の資料の記事が 2 つ目以降の正解記事である問い（この候補の的）で、選んだか・置いたチャンクに正解文字列があるか。
        # 絞った記事（shortlist）には足した記事が入り、拾った記事（candidates）には入らないので、上の行の「絞った」は「拾った」より多くなりうる
        _tq = [q for q in _bq if _blog[q].get("top1_title")]
        _tpick = [q for q in _tq if _blog[q].get("picked_title") == _blog[q]["top1_title"]]
        print(
            f"{tag} 1 位の記事: 候補に足した {len(_tq)} / {len(_bq)} 問、選ぶ役がその記事を選んだ {len(_tpick)}"
            f"（2 段 {sum(q in _bcomp for q in _tpick)}・ほか {sum(q not in _bcomp for q in _tpick)}）"
        )
        _tgold = [q for q in _bcomp if _blog[q].get("top1_title") in GOLD[q]["gold_titles"][1:]]
        if _tgold:
            _tok = [q for q in _tgold if q in _tpick]
            _tids = list(dict.fromkeys(_blog[q]["picked_chunk"] for q in _tok))
            _ttext = dict(zip(_tids, get_chunks(_tids), strict=True)) if _tids else {}

            def _tans(q, ct=_ttext, log=_blog):
                a = norm(GOLD[q]["answer"])
                return (
                    bool(a) and a not in YES_NO_JA and a in norm(ct[log[q]["picked_chunk"]]["text"])
                )

            print(
                f"{tag} 1 位の記事: 2 段の問いで、足した記事が 2 つ目以降の正解記事 {len(_tgold)} 問のうち、"
                f"選んだ {len(_tok)}、置いたチャンクに正解文字列 {sum(_tans(q) for q in _tok)}"
            )
    if globals().get("BRIDGE_LEAD"):
        # 先頭チャンクも置いた候補（提出用ノートの BRIDGE_LEAD）: 足した数と、足す前にあった位置。
        # 2 つ目以降の正解記事を選んだ 2 段の問いでは、選んだチャンク・先頭チャンクに正解文字列があるか
        _lq = [q for q in _bpick if "lead_chunk" in _blog[q]]
        _ladd = [q for q in _lq if "lead_was_in_top" in _blog[q]]
        _lfrom = Counter(
            "10 件に無い"
            if _blog[q]["lead_was_in_top"] == 0
            else "上（動かさない）"
            if _blog[q]["lead_was_in_top"] <= BRIDGE_POSITION + 1
            else "下から移した"
            for q in _ladd
        )
        print(
            f"{tag} 先頭チャンク: 選んだ {len(_lq)} 問のうち、選んだチャンクが先頭チャンク {len(_lq) - len(_ladd)}、"
            f"先頭チャンクも置いた {len(_ladd)}（足す前の位置 {dict(_lfrom)}）"
        )
        _lok = [q for q in _bcomp if _bsecond(q) and "lead_chunk" in _blog[q]]
        if _lok:
            _lids = list(
                dict.fromkeys(
                    c for q in _lok for c in (_blog[q]["picked_chunk"], _blog[q]["lead_chunk"])
                )
            )
            _ltext = dict(zip(_lids, get_chunks(_lids), strict=True))

            def _lans(q, cid, ct=_ltext):
                a = norm(GOLD[q]["answer"])
                return bool(a) and a not in YES_NO_JA and a in norm(ct[cid]["text"])

            _lp = [_lans(q, _blog[q]["picked_chunk"]) for q in _lok]
            _ll = [_lans(q, _blog[q]["lead_chunk"]) for q in _lok]
            print(
                f"{tag} 先頭チャンク: 2 段の問いで 2 つ目以降の正解記事を選んだ {len(_lok)} 問のうち、"
                f"正解文字列が選んだチャンクにある {sum(_lp)} / 先頭チャンクにある {sum(_ll)} / "
                f"どちらかにある {sum(a or b for a, b in zip(_lp, _ll, strict=True))}"
            )
    for _q in (_bcomp + [q for q in _bq if q not in _bcomp])[:examples]:
        _l = _blog[_q]
        print(
            f"  {GOLD[_q]['question']}  正解記事 {GOLD[_q]['gold_titles']}"
            f"\n    拾った {_l.get('candidates', [])[:10]} → 絞った {_l.get('shortlist', [])}"
            f" → 選んだ {_l.get('picked_title')!r}（元の位置 {_l.get('was_in_top')}）"
        )
    return _blog


def kind_report(items, rows, cutoffs, tag="[種類]"):
    # JEMHopQA の [種類] の行。items = 問い（generation_inputs の形）、rows = retrieval_rows(items, cutoffs)
    # 種類ごとの「正解記事がすべて上位 k 件にある割合」（2 段 = compositional / 比較・はい/いいえ = それ以外）
    _crow = [r for r in rows.values() if r["type"] == "compositional"]
    _orow = [r for r in rows.values() if r["type"] != "compositional"]
    for _tn, _tr in (("2 段", _crow), ("比較・はい/いいえ", _orow)):
        if _tr:
            print(
                f"{tag} {_tn} {len(_tr)} 問の all_titles: "
                + " / ".join(
                    f"@{k} {mean(r[f'all_titles@{k}'] for r in _tr):.3f}"
                    for k in cutoffs
                    if k in (3, 5, 10)
                )
            )
    # 種類ごとの「要るチャンクがすべて上位 k 件にある割合」（記事でなくチャンクで数える。2026-11-17 ユーザーの指摘:
    # 2 つの記事が入っていても、答えに要るチャンクが入っているとは限らない）。
    # 要るチャンク = evidence_chunks（derivations の 1 行ごとに、主語の記事で目的語の文字列を含む最初のチャンク。無ければ先頭チャンク）。
    # 2 段 = 1 つ目の記事の「2 つ目の記事名が出るチャンク」と 2 つ目の記事の「答えのチャンク」/ 比較 = 2 つの記事それぞれの「比べる事実のチャンク」。
    # 同じ事実が同じ記事の別のチャンクにもあるときは数えないので厳しめ（all_titles は甘め）。先頭チャンクで代えた行は当て推量なので、
    # 全部の行を文字列で見つけた問いだけの割合も出す。2 段は答えのチャンク（derivations の最後の行）だけの割合も出す
    if "TITLE_CHUNKS" not in globals():  # 提出用ノートは BRIDGE のときだけ作る
        globals()["TITLE_CHUNKS"] = build_title_chunks()
    _evr = {}  # q_id → (要るチャンクの順位（1 始まり、無ければ 0）, 全部の行を文字列で見つけたか, 答えのチャンクの順位)
    for it in items:
        _g = GOLD[it["q_id"]]
        _ids = [c["chunk_id"] for c in it["contexts"]]
        _e, _how = evidence_chunks(_g)
        _a, _ = evidence_chunks({"derivations": _g["derivations"][-1:]})
        _evr[it["q_id"]] = (
            [_ids.index(c["chunk_id"]) + 1 if c["chunk_id"] in _ids else 0 for c in _e],
            bool(_how) and all(h == "文字列" for h in _how),
            [_ids.index(c["chunk_id"]) + 1 if c["chunk_id"] in _ids else 0 for c in _a],
        )
    _ks = [k for k in cutoffs if k in (3, 5, 10)]
    for _tn, _comp in (("2 段", True), ("比較・はい/いいえ", False)):
        _tq = [q for q, r in rows.items() if (r["type"] == "compositional") == _comp]
        if not _tq:
            continue
        _sq = [q for q in _tq if _evr[q][1]]
        print(
            f"{tag} {_tn} {len(_tq)} 問の 要るチャンクが全部ある: "
            + " / ".join(
                f"@{k} {mean(bool(_evr[q][0]) and all(0 < r <= k for r in _evr[q][0]) for q in _tq):.3f}"
                for k in _ks
            )
            + f"（全部の行を文字列で見つけた {len(_sq)} 問に限ると "
            + " / ".join(
                f"@{k} {mean(all(0 < r <= k for r in _evr[q][0]) for q in _sq):.3f}" for k in _ks
            )
            + "）"
        )
        if _comp:
            print(
                f"{tag} {_tn} {len(_tq)} 問の 答えのチャンクがある: "
                + " / ".join(
                    f"@{k} {mean(bool(_evr[q][2]) and all(0 < r <= k for r in _evr[q][2]) for q in _tq):.3f}"
                    for k in _ks
                )
            )


def chunk_moves(logs, qtype):
    # BRIDGE_CHUNK = "qwen"（2026-11-25 に足した）: 置くチャンクを選ぶ役の動き。logs = q_id → BRIDGE の記録、qtype = q_id → 問いの種類。
    # 記事を選んだ（picked_title あり）/ 聞いた（見せた候補 chunk_cands が 2 件以上）/ 候補 1 のまま（qwen_chunk == 1）/
    # 変えた（qwen_chunk が 2 以上。番号ごとにも）/ 読めない答え（聞いたのに qwen_chunk が None）
    out = {}
    for g, keep in (("全部の問い", None), ("2 段の問い", "compositional")):
        sel = [lg for q, lg in logs.items() if keep is None or qtype[q] == keep]
        asked = [lg for lg in sel if len(lg.get("chunk_cands") or []) > 1]
        nums = Counter(lg["qwen_chunk"] for lg in asked if lg.get("qwen_chunk") is not None)
        out[g] = {
            "n": len(sel),
            "picked": sum(bool(lg.get("picked_title")) for lg in sel),
            "asked": len(asked),
            "kept": nums.get(1, 0),
            "changed": sum(v for k, v in nums.items() if k >= 2),
            "by_number": {str(k): v for k, v in sorted(nums.items()) if k >= 2},
            "unreadable": sum(lg.get("qwen_chunk") is None for lg in asked),
        }
    return out


def chunk_report(name, logs_eval, logs_train):
    # [chunk 1] の表（BRIDGE_CHUNK = "qwen" の検索だけ）。人の問いで両方の半分を回したときは、学習に回した半分も別の行に出す
    # （選び手は学習に回した半分の問い = bjw も学習に使った）。数だけを出し、問いの例は出さない
    parts = [("評価に使う半分" if logs_train is not None else "-", logs_eval, GOLD)]
    if logs_train is not None:
        parts.append(("学習に回した半分", logs_train, JEM_OTHER))
    print(
        f"[chunk 1] {name}: 置くチャンクを選ぶ役の動き（記事を選んだ問い / 聞いた問い = 見せた候補が 2 件以上 / 候補 1 のまま /"
        " 変えた（番号ごとの数）/ 読めない答え = 聞いたのに読めなかった）"
    )
    print(
        "| 問い | 半分 | 問数 | 記事を選んだ | 聞いた | 候補 1 のまま | 変えた | 変えた番号 | 読めない答え |"
    )
    print("|---" * 9 + "|")
    rec = {}
    for half, logs, gold in parts:
        rec[half] = chunk_moves(logs, {q: gold[q]["type"] for q in logs})
        for g, c in rec[half].items():
            _nums = " / ".join(f"{k}: {v}" for k, v in c["by_number"].items()) or "-"
            print(
                f"| {g} | {half} | {c['n']} | {c['picked']} | {c['asked']} | {c['kept']} | {c['changed']} | {_nums}"
                f" | {c['unreadable']} |"
            )
    return rec


RETRIEVAL_RESULTS, GEN_INPUTS, PROBE_RESULTS = {}, {}, {}
CHUNK_MOVES = {}  # BRIDGE_CHUNK = "qwen" の検索の候補 → [chunk 1] の数（無い形では空のまま）
RET_ROWS = {}  # 検索の候補 → 問いごとの行（syn の段ごとの落とし方 stage_stats が bridge_diag を読む）
for _name, _ov in RETRIEVAL_VARIANTS.items():
    print(f"\n===== 検索: {_name} {_ov}")
    retrieval_pass(_ov, f"{BASE_RUN_ID}/retrieval/{_name}", EVAL_QUESTIONS_PATH, GOLD)
    if RECALL_PROBE:
        _t = time.time()
        PROBE_RESULTS[_name] = recall_probe(generation_inputs, RECALL_CUTOFFS)
        print(f"[probe] 各検索の上位 {max(RECALL_CUTOFFS)} 件を測った（{time.time() - _t:.0f} s）")

    if _ov.get("MULTIHOP_LLM"):
        # 2 段目の検索語の例（JEMHopQA 由来。提出用ノートでは表示しない）。比較型以外を先頭から
        _hq = dict(zip((it["q_id"] for it in generation_inputs), MULTIHOP_QUERIES, strict=True))
        _ex = [q for q in GOLD if GOLD[q].get("type") != "comparison"][:12]
        print(f"[multihop] 検索語が空の問い: {sum(not v for v in _hq.values())} / {len(_hq)}")
        for _q in _ex:
            print(f"  {GOLD[_q]['question']}  →  {_hq.get(_q)!r}")
        if _ov.get("MULTIHOP_THINK"):
            # thinking の末尾（閉じる直前）の例。考えが途中の名前にたどり着いているかを見る
            _ht = dict(
                zip((it["q_id"] for it in generation_inputs), MULTIHOP_THINK_TEXTS, strict=True)
            )
            for _q in _ex[:4]:
                print(f"  --- {GOLD[_q]['question']}\n  …{_ht[_q][-400:]!r}")
    if _ov.get("HOP2Q_LINK"):
        # リンクの先の記事（1 段目の候補に無いもの）を 2 段目の候補に足した結果。正解記事が候補に入ったか・7〜10 位に入ったか
        _log = {
            it["q_id"]: HOP2Q_LINK_LOG.get(it["question"], {"linked": [], "picked": []})
            for it in generation_inputs
        }
        _comp = [it for it in generation_inputs if GOLD[it["q_id"]]["type"] == "compositional"]

        def _hit(key, items, log=_log):
            return sum(
                any(t in GOLD[it["q_id"]]["gold_titles"] for t in log[it["q_id"]][key])
                for it in items
            )

        _nl = sorted(len(v["linked"]) for v in _log.values())
        print(
            f"[hop2q_link] 足した記事の数: 中央値 {_nl[len(_nl) // 2]} / 最大 {_nl[-1]}。"
            f"正解記事が候補に入った問い {_hit('linked', generation_inputs)} / {len(generation_inputs)}"
            f"（2 段の問い {_hit('linked', _comp)} / {len(_comp)}）、"
            f"そのうち 7〜10 位に入った問い {_hit('picked', generation_inputs)}（2 段 {_hit('picked', _comp)}）"
        )
        for _it in _comp[:8]:
            _l = _log[_it["q_id"]]
            print(
                f"  {_it['question']}  正解記事 {GOLD[_it['q_id']]['gold_titles']}"
                f"\n    足した {_l['linked'][:10]} → 7〜10 位 {_l['picked']}"
            )
    _blog, _bdiag = {}, {}
    if _ov.get("BRIDGE"):
        # 2 段目の資料を 1 件置いた結果（提出用ノートの BRIDGE_LOG）。選んだ記事が正解記事か（2 段の問いでは 1 つ目以外の正解記事か）、
        # 選んだチャンクが元はどこにあったか（0 = 10 件に無かった）
        _blog = bridge_report(generation_inputs, BRIDGE_LOG)
        _bcomp = [q for q in _blog if GOLD[q]["type"] == "compositional"]
        if BRIDGE_DIAG and _bcomp:
            _bdiag = bridge_diag(_bcomp, _blog, {it["q_id"]: it for it in generation_inputs})
    _rscore = {}
    if _ov.get("BRIDGE") and BRIDGE_ROUTER is not None:
        # 判定器（提出用ノートの BRIDGE_ROUTER）: 種類ごとに BRIDGE をかけた問いの数と、router.py が保存した点
        # （WORK_DIR/router/<名前>/scores.jsonl。学習に使っていない問いだけ）との照合
        _thr = BRIDGE_ROUTERS[BRIDGE_ROUTER]["threshold"]
        _rscore = {it["q_id"]: BRIDGE_ROUTER_SCORES[it["question"]] for it in generation_inputs}
        _byt = Counter((GOLD[q]["type"], s >= _thr) for q, s in _rscore.items())
        print(
            f"[router] {BRIDGE_ROUTER}（しきい値 {_thr:.3f}）: BRIDGE をかけた問い "
            + " / ".join(
                f"{t} {_byt[(t, True)]} / {_byt[(t, True)] + _byt[(t, False)]}"
                for t in sorted({GOLD[q]["type"] for q in _rscore})
            )
        )
        _sp = os.path.join(WORK_DIR, "router", BRIDGE_ROUTER, "scores.jsonl")
        if os.path.isfile(_sp):
            with open(_sp, encoding="utf-8") as f:
                _saved = {
                    r["q_id"]: r["lr"]
                    for r in map(json.loads, f)
                    if r["set"] != "train" and r["q_id"] in _rscore
                }
            _d = sorted(abs(_rscore[q] - s) for q, s in _saved.items())
            _flip = [q for q, s in _saved.items() if (_rscore[q] >= _thr) != (s >= _thr)]
            print(
                f"[router] router.py の点と照合: {len(_saved)} / {len(_rscore)} 問、点の差 中央値 "
                f"{_d[len(_d) // 2] if _d else 0:.1e}・最大 {_d[-1] if _d else 0:.1e}、判定が違う問い {len(_flip)}"
            )
            for _q in _flip[:5]:
                print(f"  {GOLD[_q]['question']}  点 {_rscore[_q]:+.3f}（保存 {_saved[_q]:+.3f}）")
        else:
            print(f"[router] {_sp} が無いので照合しない")
    GEN_INPUTS[_name] = generation_inputs
    _cutoffs = [k for k in (1, 3, 5, 10, 15, 20) if k <= CONTEXT_TOP_K]
    _rows = retrieval_rows(generation_inputs, _cutoffs)
    # BRIDGE: 問いごとの選んだ記事と元の位置（per_question.jsonl に残す）
    for _q, _l in _blog.items():
        _rows[_q].update(
            bridge_title=_l.get("picked_title"),
            bridge_title_gold=_l.get("picked_title") in GOLD[_q]["gold_titles"],
            bridge_from=_l.get("was_in_top"),
        )
    for _q, _s in _rscore.items():  # 判定器の点（しきい値以上の問いだけに BRIDGE をかけた）
        _rows[_q]["bridge_router_score"] = _s
    # BRIDGE_DIAG: 2 つ目の記事を選べなかった理由と、1 段目の記事の位置
    for _q, _d in _bdiag.items():
        _rows[_q].update(bridge_diag=_d["bucket"], bridge_first_rank=_d["first_rank"])
    # 回答モデルに渡す資料の並び（2026-11-22 に足した。後から位置で数え直すため。保存だけで、画面にも表にも出さない）:
    # ctx_ids / ctx_titles = 渡す資料のチャンクの番号 / 記事名（順位の順。context_edit で並べ替える候補では、並べ替える前の並び）、
    # bridge_picked_chunk = 選ぶ役（BRIDGE）が選んだチャンクの番号（選んだ問いだけ。置く前にどこにあったかは bridge_from）
    for _it in generation_inputs:
        _rows[_it["q_id"]].update(
            ctx_ids=[int(c["chunk_id"]) for c in _it["contexts"]],
            ctx_titles=[c["title"] for c in _it["contexts"]],
        )
    for _q, _l in _blog.items():
        if _l.get("picked_chunk") is not None:
            _rows[_q]["bridge_picked_chunk"] = int(_l["picked_chunk"])
    # BRIDGE の記録（2026-11-24 に足した。an_census が 2 つ目の記事がどこまで通ったかを数えるため。保存だけで、画面にも表にも出さない）:
    # 記事名だけ = 拾った記事・絞った記事・rerank が選ぶ記事・選ぶ役の答え（読めなければ null）・候補に足した 1 位の資料の記事
    for _q, _l in _blog.items():
        _rows[_q].update(
            bridge_candidates=list(_l.get("candidates") or []),
            bridge_shortlist=list(_l.get("shortlist") or []),
            bridge_rerank_title=_l.get("rerank_title"),
            bridge_qwen_title=_l.get("qwen_title"),
            bridge_top1_title=_l.get("top1_title"),
        )
    # BRIDGE_CHUNK = "qwen"（2026-11-25 に足した）: 置くチャンクを選ぶ役に見せた候補の chunk_id（候補 1 = "rerank" が置くチャンク）と、
    # 選んだ番号（1 始まり。聞かなかった・読めないときは null）。"qwen" でない検索の記録には無いので、保存も前と同じ
    for _q, _l in _blog.items():
        if "chunk_cands" in _l:
            _rows[_q].update(
                bridge_chunk_cands=[int(c) for c in _l["chunk_cands"]],
                bridge_qwen_chunk=_l.get("qwen_chunk"),
            )
    _keys = [f"{m}@{k}" for k in _cutoffs for m in ("all_titles", "title_recall", "answer_in_ctx")]
    if EVAL_SET == "syn":
        _keys += [f"{m}@{k}" for k in _cutoffs for m in ("gold_chunk", "answer_chunk")]
    RETRIEVAL_RESULTS[_name] = {
        "overrides": _ov,
        "context_top_k": CONTEXT_TOP_K,
        "metrics": summarize(_rows, _keys),
    }
    save_rows(os.path.join(RUN_DIR, "per_question.jsonl"), _rows)
    RET_ROWS[_name] = _rows
    print(json.dumps(RETRIEVAL_RESULTS[_name]["metrics"]["all"], ensure_ascii=False))
    # 上位の資料に記事が何種類あるか（同じ記事のチャンクが上位を埋めていないか）と、2 段の問いで正解記事が上位 5 件にそろう割合
    _na10 = sorted(len({c["title"] for c in it["contexts"][:10]}) for it in generation_inputs)
    _na5 = sorted(len({c["title"] for c in it["contexts"][:5]}) for it in generation_inputs)
    _dup3 = sum(
        max(Counter(c["title"] for c in it["contexts"][:10]).values(), default=0) >= 3
        for it in generation_inputs
    )
    _crow = [r for r in _rows.values() if r["type"] == "compositional"]
    # 資料が 5 件未満の候補（CONTEXT_TOP_K 3 など）は @3 で出す
    _c5 = max(k for k in _cutoffs if k <= 5)
    print(
        f"[記事] 上位 10 件の記事の数: 中央値 {_na10[len(_na10) // 2]}（最小 {_na10[0]}）、上位 5 件: 中央値 {_na5[len(_na5) // 2]}。"
        f"同じ記事のチャンクが 3 件以上ある問い {_dup3} / {len(generation_inputs)}。"
        f"2 段の問いの all_titles@{_c5} {mean(r[f'all_titles@{_c5}'] for r in _crow):.3f}"
        f" / answer_in_ctx@1 {mean(r['answer_in_ctx@1'] for r in _crow):.3f}"
    )
    if EVAL_SET == "jemhopqa":
        kind_report(generation_inputs, _rows, _cutoffs)
    _chunk_train = (
        None  # BRIDGE_CHUNK = "qwen" の検索で、学習に回した半分の BRIDGE の記録（q_id → 記録）
    )
    if JEM_OTHER:
        # JEM_BRIDGE_BOTH: 学習に回した半分だけの検索をもう 1 回回し、評価の半分と合わせた両方の半分で [bridge] と [種類] の行を出す
        # （検索側の数だけ。問いの例は出さない）。生成に渡す資料（GEN_INPUTS）と上の数・保存は評価の半分のまま
        _eval_inputs, _eval_blog = generation_inputs, dict(globals().get("BRIDGE_LOG") or {})
        bm25 = reranker = None  # 次の検索の前にメモリを空ける
        free_gpu()
        print(f"\n===== 検索: {_name}（学習に回した半分 {len(JEM_OTHER)} 問。JEM_BRIDGE_BOTH）")
        retrieval_pass(
            _ov, f"{BASE_RUN_ID}/retrieval/{_name}/train_half", JEM_OTHER_QUESTIONS_PATH, JEM_OTHER
        )
        _both = _eval_inputs + generation_inputs
        print(
            f"----- 両方の半分 {len(_both)} 問（評価の半分 {len(_eval_inputs)} + 学習に回した半分 "
            f"{len(generation_inputs)}）の検索側の数。生成・生成の表・差の表は評価の半分だけ"
        )
        with gold_with(JEM_OTHER):
            if _ov.get("BRIDGE"):
                bridge_report(_both, {**_eval_blog, **BRIDGE_LOG}, "[bridge 両方の半分]", 0)
            kind_report(_both, retrieval_rows(_both, _cutoffs), _cutoffs, "[種類 両方の半分]")
        if any("chunk_cands" in _l for _l in _blog.values()):
            _chunk_train = {
                it["q_id"]: (globals().get("BRIDGE_LOG") or {}).get(it["question"], {})
                for it in generation_inputs
            }
        generation_inputs = _eval_inputs
    if any("chunk_cands" in _l for _l in _blog.values()):
        CHUNK_MOVES[_name] = chunk_report(_name, _blog, _chunk_train)
    bm25 = reranker = None  # 次の候補の前にメモリを空ける
    free_gpu()

# %% [markdown]
# ## 生成の候補を順に実行する
#
# 提出用ノートの `[step7.1]` `[step7.2]` で vLLM を1回だけ起動し、候補ごとに
# サンプリング設定・プロンプト・検索結果を差し替えて `[step8.1]` を実行する。

# %%
# [eval5.1 generation]
SAMPLING_KEYS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "presence_penalty": "presence_penalty",
    "repetition_penalty": "repetition_penalty",
    "max_new_tokens": "max_tokens",
}
SPEC_KEYS = {"enable_thinking", "use_structured_outputs"}  # 生成のたびに参照される設定

GENERATION_RESULTS = {}
GEN_ROWS = {}  # 候補 → 問いごとの行（較正で対の差のばらつきを測る）
SYN_GEN_KEYS = [
    "chunk_exact",
    "chunk_answer_article",
    "score_em",
    "score_contains",
    "score_em_article",
]
# JEMHopQA の 2 段の問いの根拠○の印（answer_side_marks。q_id → 答えの側のチャンクの chunk_id の集合）。JEMHopQA 以外は空
ANS_SIDE = answer_side_marks(list(GOLD)) if EVAL_SET == "jemhopqa" and GENERATION_VARIANTS else {}
# JEMHopQA の derivations の行ごとの位置の印（derivation_marks。q_id → 行ごとの chunk_id の集合）。JEMHopQA 以外は空。
# 問いごとの位置（position_fields）を生成の per_question.jsonl に足すだけで、画面の表・保存する数は変えない（an_form の [8]・[9] が読む）
DERIV_MARKS = derivation_marks(list(GOLD)) if EVAL_SET == "jemhopqa" and GENERATION_VARIANTS else {}
if GENERATION_VARIANTS:
    run_step("step7.1")
    _bad_ov = set(GENERATOR_OVERRIDE) - {"model", "revision", "max_model_len"}
    if _bad_ov:
        raise ValueError(
            f"GENERATOR_OVERRIDE で変えられるのは model / revision / max_model_len だけ: {_bad_ov}"
        )
    GENERATOR.update(GENERATOR_OVERRIDE)
    print("生成モデル（候補に model が無いとき）:", GENERATOR["model"], GENERATOR["revision"])
    BASE_PROMPT, BASE_GENERATOR = answer_prompt, dict(GENERATOR)
    # 同じモデルの候補を続けて生成する（モデルの読み込みは 1 回 5 分ほどかかる）。並びは最初に出てきた順
    _model_order = list(
        dict.fromkeys(json.dumps(v.get("model", {}), sort_keys=True) for v in GENERATION_VARIANTS)
    )
    _variants = sorted(
        GENERATION_VARIANTS,
        key=lambda v: _model_order.index(json.dumps(v.get("model", {}), sort_keys=True)),
    )
    _loaded = None

    for _v in _variants:
        _mkey = json.dumps(_v.get("model", {}), sort_keys=True)
        if _mkey != _loaded:
            if _loaded is not None:
                # 前のモデルの vLLM を止めて GPU を空ける（提出用ノートの多段検索と同じやり方）
                try:
                    generator.llm.llm_engine.engine_core.shutdown()
                except Exception as e:  # 版によって無い場合は del と gc に任せる
                    print("[shutdown]", repr(e))
                del generator
                free_gpu()
            GENERATOR = dict(BASE_GENERATOR, **_v.get("model", {}))
            print(f"\n===== 回答モデル: {GENERATOR['model']} {GENERATOR['revision']}")
            # [step7.2] が generation_config.json を書く場所（モデルごと）
            RUN_DIR = os.path.join(BASE_DIR, "model", GENERATOR["revision"][:8])
            os.makedirs(RUN_DIR, exist_ok=True)
            run_step("step7.2")
            BASE_SAMPLING, MODEL_SPEC, _loaded = dict(generator.sampling), dict(GENERATOR), _mkey
        _gov, _edit, _cedit = _v.get("generator", {}), _v.get("prompt_edit"), _v.get("context_edit")
        print(
            f"\n===== 生成: {_v['name']}（検索 {_v['retrieval']}）{_gov} {getattr(_edit, '__name__', '')}"
            f" {getattr(_cedit, '__name__', '')}"
        )
        _bad = [k for k in _gov if k not in SAMPLING_KEYS and k not in SPEC_KEYS]
        if _bad:
            raise ValueError(f"{_bad} は vLLM の起動設定なので候補ごとには変えられない")
        generator.sampling = dict(
            BASE_SAMPLING, **{SAMPLING_KEYS[k]: x for k, x in _gov.items() if k in SAMPLING_KEYS}
        )
        generator.spec = dict(MODEL_SPEC, **{k: x for k, x in _gov.items() if k in SPEC_KEYS})
        answer_prompt = (lambda q, c, e=_edit: e(BASE_PROMPT(q, c))) if _edit else BASE_PROMPT
        _orig_inputs = GEN_INPUTS[_v["retrieval"]]
        generation_inputs = _cedit(_orig_inputs) if _cedit else _orig_inputs
        if _cedit:
            _moved = sum(
                a["contexts"] != b["contexts"]
                for a, b in zip(generation_inputs, _orig_inputs, strict=True)
            )
            print(f"[{_cedit.__name__}] 資料の並びを変えた問い: {_moved} / {len(_orig_inputs)}")
        # 資料を増やすとプロンプトが長くなるので、トークン数を確かめる（max_model_len を超えると生成が止まる）
        _tok = generator.llm.get_tokenizer()
        _plen = sorted(
            len(_tok(answer_prompt(it["question"], it["contexts"]))["input_ids"])
            for it in generation_inputs
        )
        _limit = GENERATOR["max_model_len"] - GENERATOR["max_new_tokens"]
        print(
            f"プロンプトのトークン数: 中央値 {_plen[len(_plen) // 2]} / 最大 {_plen[-1]}"
            f"（上限の目安 {_limit}、超えるもの {sum(n > _limit for n in _plen)} 問）"
        )
        RUN_DIR = os.path.join(BASE_DIR, "generation", _v["name"])
        os.makedirs(RUN_DIR, exist_ok=True)
        run_step("step8.1")

        # 生成の位置の項目を数える並び: ふつうは並べ替える前の検索結果（oracle_* などの診断 = 上に置いたら合うようになった問いが分かる）。
        # rank_given の付いた並べ替え（ctx_tail_rev）は、回答モデルに渡した並び（2026-11-22 に足した）
        _given = bool(getattr(_cedit, "rank_given", False))
        _rank_inputs = generation_inputs if _given else _orig_inputs
        _rows = answer_rows(submission, generation_inputs, rank_inputs=_rank_inputs)
        for _s in (
            submission
        ):  # 根拠○（印のある問いだけ）: 根拠に選んだチャンクが答えの側のチャンクのどれか
            if ANS_SIDE.get(_s["q_id"]):
                _rows[_s["q_id"]]["ans_side_chunk"] = float(
                    _s["chunk"] is not None and int(_s["chunk"]) in ANS_SIDE[_s["q_id"]]
                )
        # 位置（JEMHopQA だけ）: syn の gold_chunk_rank と同じ並びでの印のチャンクの位置。ふつうは並べ替える前の検索結果（_orig_inputs）、
        # rank_given の並べ替えは回答モデルに渡した並び（_rank_inputs）
        _pos_ctx = {it["q_id"]: it["contexts"] for it in _orig_inputs}
        if _given:
            _pos_ctx = {it["q_id"]: it["contexts"] for it in _rank_inputs}
        for _q, _dm in DERIV_MARKS.items():
            if _q in _rows:
                _rows[_q].update(
                    position_fields(_pos_ctx[_q], _dm, ANS_SIDE[_q] if _q in ANS_SIDE else None)
                )
        # 回答モデルに渡した並びの chunk_id（元の並びは検索の per_question.jsonl の ctx_ids）
        if _given:
            for _it in generation_inputs:
                if _it["q_id"] in _rows:
                    _rows[_it["q_id"]]["ctx_ids_given"] = [
                        int(c["chunk_id"]) for c in _it["contexts"]
                    ]
        _probe = getattr(_cedit, "probe", None)
        if _probe is not None:
            # 検索の段階で選んだ並びの答えと、本番の生成（[step8.1]）の答えが同じか（温度 0 なので同じはず）
            _diff = sum(
                (_probe[s["q_id"]]["answers"][_probe[s["q_id"]]["chosen"]] or "")
                != (s["answer"] or "")
                for s in submission
            )
            print(
                f"[{_cedit.__name__}] 選んだ並びでの答えと本番の生成の答えが違う問い: {_diff} / {len(submission)}"
            )
            write_json(os.path.join(RUN_DIR, "context_edit_probe.json"), _probe)
            del _cedit.probe
        GENERATION_RESULTS[_v["name"]] = {
            "retrieval": _v["retrieval"],
            "model": {k: MODEL_SPEC[k] for k in sorted(MODEL_KEYS)},
            "model_override": bool(_v.get("model")),
            "lb": _v.get("lb"),
            "generator": _gov,
            "prompt_edit": getattr(_edit, "__name__", None),
            "context_edit": getattr(_cedit, "__name__", None),
            # 並べ替えの値（ctx_tail_rev の CTX_REV_FROM など）と、位置の項目を渡した並びで数えたか。どちらも、その並べ替えの候補にだけ付ける
            **({"context_edit_params": _cedit.params} if getattr(_cedit, "params", None) else {}),
            **({"rank_given": True} if _given else {}),
            "metrics": summarize(
                _rows,
                ["em", "contains", "contains_yn", "char_f1", "abstain", "chunk_in_gold"]
                + (SYN_GEN_KEYS if EVAL_SET == "syn" else []),
            ),
            "pred_len_median": sorted(len(r["pred"]) for r in _rows.values())[len(_rows) // 2],
            "breakdown": breakdown(_rows),
            "rank": rank_stats(_rows),
            "chunk": chunk_stats(_rows),
            # syn: 段ごとの落とし方（正解のチャンクの順位ごと・2 つ目の記事を選べたかごと）
            "stage": stage_stats(_rows, RET_ROWS[_v["retrieval"]]) if EVAL_SET == "syn" else None,
        }
        if (
            EVAL_SET == "jemhopqa"
        ):  # 根拠○（2 段の問いで、答えの側のチャンクに印を付けられた問いだけ）
            GENERATION_RESULTS[_v["name"]]["evidence"] = answer_side_stats(_rows, ANS_SIDE)
        # [yn] はい・いいえの問い（正解が YES・NO）の答えの書き方（2026-11-27 に足した）。JEMHopQA だけ。その問いが無ければ保存しない
        _yn = yn_stats(_rows) if EVAL_SET == "jemhopqa" else None
        if _yn:
            GENERATION_RESULTS[_v["name"]]["yn"] = _yn
        save_rows(os.path.join(RUN_DIR, "per_question.jsonl"), _rows)
        if getattr(_cedit, "__name__", "").startswith("oracle_"):  # 根拠のチャンク（診断の記録）
            write_json(
                os.path.join(RUN_DIR, "oracle_evidence.json"),
                {
                    q: {
                        "chunk_ids": [c["chunk_id"] for c in v["evidence"]],
                        "how": v["how"],
                        "given_rank": v["given_rank"],
                    }
                    for q, v in ORACLE_LOG.items()
                },
            )
        GEN_ROWS[_v["name"]] = _rows
        print(json.dumps(GENERATION_RESULTS[_v["name"]]["metrics"]["all"], ensure_ascii=False))
        print(chunk_line(GENERATION_RESULTS[_v["name"]]["chunk"]))
        if GENERATION_RESULTS[_v["name"]].get("evidence", {}).get("n_comp"):
            print(answer_side_line(GENERATION_RESULTS[_v["name"]]["evidence"]))

# %% [markdown]
# ## 比較表

# %%
# [eval6.1 summary]
import hashlib

_src_hash = hashlib.sha1("".join(STEPS[k] for k in sorted(STEPS)).encode()).hexdigest()[:12]
SUMMARY = {
    "eval_id": EVAL_ID,
    "split": EVAL_SPLIT,
    "eval_half": EVAL_HALF,
    "eval_set": EVAL_SET,
    "n_questions": len(EVAL_ITEMS),
    "baseline_notebook": BASELINE_NOTEBOOK,
    "baseline_code_sha1": _src_hash,
    "base_generator": BASE_GENERATOR if GENERATION_VARIANTS else None,
    "retrieval": RETRIEVAL_RESULTS,
    "generation": GENERATION_RESULTS,
    "recall_probe": PROBE_RESULTS,
}
if JEM_OTHER:  # JEM_BRIDGE_BOTH: [bridge]・[種類] の行を両方の半分でも出した（表示だけ。ここの数は評価の半分だけ）
    SUMMARY["jem_bridge_both"] = {"n_train_half": len(JEM_OTHER)}
write_json(os.path.join(BASE_DIR, "summary.json"), SUMMARY)


def cell(m, typ, key):
    v = m[typ].get(key)
    return "-" if v is None else f"{v:.3f}"


# 位置の項目を回答モデルに渡した並びで数えた候補（ctx_tail_rev など。rank_given）。順位で分ける表の説明に 1 行足す（無ければ足さない）
_rank_given_names = [n for n, r in GENERATION_RESULTS.items() if r.get("rank_given")]
RANK_GIVEN_NOTE = (
    f"（ただし {'・'.join(_rank_given_names)} は並べ替え自体を確かめる候補なので、回答モデルに渡した並びの順位で分ける）"
    if _rank_given_names
    else ""
)


print(f"評価 {EVAL_ID}: {EVAL_SET} {len(EVAL_ITEMS)} 問 / 提出用ノートのコード {_src_hash}")
if GENERATION_VARIANTS:
    print(
        "生成モデル（候補に model が無いとき）:",
        BASE_GENERATOR["model"],
        BASE_GENERATOR["revision"],
    )
print("\n検索（all = 全体, comp = compositional）")
_rk = [
    "all_titles@5",
    "all_titles@10",
    "all_titles@20",
    "answer_in_ctx@5",
    "answer_in_ctx@10",
    "answer_in_ctx@20",
]
print("| 候補 | 変更 | " + " | ".join(_rk) + " | comp all_titles@10 |")
print("|---" * (len(_rk) + 3) + "|")
for _name, _r in RETRIEVAL_RESULTS.items():
    _m = _r["metrics"]
    print(
        f"| {_name} | {_r['overrides']} | "
        + " | ".join(cell(_m, "all", k) for k in _rk)
        + f" | {cell(_m, 'compositional', 'all_titles@10')} |"
    )
for _name, _probe in PROBE_RESULTS.items():
    print(
        f"\nリランク前の候補（検索 {_name}）: 各検索単体・RRF 統合（fused）・和集合（union）の上位 k 件に正解が入る割合"
    )
    _ks = list(RECALL_CUTOFFS)
    print(
        "| 検索 | "
        + " | ".join(f"answer_in_ctx@{k}" for k in _ks)
        + " | "
        + " | ".join(f"all_titles@{k}" for k in _ks)
        + " | comp all_titles@最大 |"
    )
    print("|---" * (2 * len(_ks) + 2) + "|")
    for _lname, _p in _probe.items():
        _m, _pk = _p["metrics"], _p["cutoffs"]
        if _lname == "union":
            _k = _pk[0]
            print(
                f"| union（全検索の上位 {max(_ks)} 件の和、最大 {_k} 件） | "
                + " | ".join("-" for _ in _ks[:-1])
                + f" | {cell(_m, 'all', f'answer_in_ctx@{_k}')} | "
                + " | ".join("-" for _ in _ks[:-1])
                + f" | {cell(_m, 'all', f'all_titles@{_k}')} | "
                + f"{cell(_m, 'compositional', f'all_titles@{_k}')} |"
            )
            continue
        print(
            f"| {_lname} | "
            + " | ".join(cell(_m, "all", f"answer_in_ctx@{k}") for k in _ks)
            + " | "
            + " | ".join(cell(_m, "all", f"all_titles@{k}") for k in _ks)
            + f" | {cell(_m, 'compositional', f'all_titles@{max(_ks)}')} |"
        )
if GENERATION_RESULTS:
    print("\n生成")
    _gk = ["em", "contains", "contains_yn", "char_f1", "abstain", "chunk_in_gold"]
    print(
        "contains_yn = contains に加えて、比較型の YES / NO を回答の先頭の「はい」「いいえ」でも一致とみなす"
    )
    # 本番に近いのは compositional（2 つの記事をたどって文字列で答える問い）。比較型（2 択・YES/NO）は手元で大きく動いても
    # 本番に効かなかった（analysis_v1_v6: v6 の em +15 問のうち 9 問が比較型）。生成モデルの判断は compositional の em を主に見る
    print(
        "| 候補 | 検索 | 変更 | "
        + " | ".join(_gk)
        + " | **compositional em** | 比較型 contains_yn | 回答長の中央値 |"
    )
    print("|---" * (len(_gk) + 6) + "|")
    for _name, _r in GENERATION_RESULTS.items():
        _change = {
            **({"model": _r["model"]["revision"][:8]} if _r.get("model_override") else {}),
            **_r["generator"],
            **({"prompt": _r["prompt_edit"]} if _r["prompt_edit"] else {}),
            **({"contexts": _r["context_edit"]} if _r.get("context_edit") else {}),
        }
        print(
            f"| {_name} | {_r['retrieval']} | {_change or '-'} | "
            + " | ".join(cell(_r["metrics"], "all", k) for k in _gk)
            + f" | {cell(_r['metrics'], 'compositional', 'em')}"
            + f" | {cell(_r['metrics'], 'comparison', 'contains_yn')} | {_r['pred_len_median']} |"
        )
    print("\n内訳（生成モデルに渡した資料に正解文字列があったか）")
    print(
        "あり群の取りこぼし = 生成側の失敗、なし群 = 検索側の失敗。比較型（YES/NO）はなし群に入りやすい"
    )
    print(
        "| 候補 | あり: 問数 | あり: contains | あり: em | あり: abstain | なし: 問数（うち比較型） | なし: contains | なし: contains_yn | なし: abstain |"
    )
    print("|---" * 9 + "|")
    for _name, _r in GENERATION_RESULTS.items():
        _i, _o = _r["breakdown"]["in_ctx"], _r["breakdown"]["not_in_ctx"]

        def _f(v):
            return "-" if v is None else f"{v:.3f}"

        print(
            f"| {_name} | {_i['n']} | {_f(_i['contains'])} | {_f(_i['em'])} | {_f(_i['abstain'])} | "
            f"{_o['n']}（{_o['comparison']}） | {_f(_o['contains'])} | {_f(_o['contains_yn'])} | "
            f"{_f(_o['abstain'])} |"
        )
if GENERATION_RESULTS:
    print(
        "\n順位（資料 10 件の何番目か）: 正解を含む最初の資料の順位別の contains / 根拠に 1 位を選んだ割合 / 比較型の回答の先頭"
    )
    print("（context_edit で並べ替えた候補は、並べ替える前の順位で分ける）")
    if RANK_GIVEN_NOTE:
        print(RANK_GIVEN_NOTE)
    print(
        "| 候補 | "
        + " | ".join(f"{b}: 問数 | {b}: contains" for b, _, _ in RANK_BUCKETS)
        + " | 根拠=1位 | 比較型 はい / いいえ / その他 |"
    )
    print("|---" * (2 * len(RANK_BUCKETS) + 3) + "|")
    for _name, _r in GENERATION_RESULTS.items():
        _k = _r["rank"]
        print(
            f"| {_name} | "
            + " | ".join(
                f"{_k[b]['n']} | {'-' if _k[b]['contains'] is None else format(_k[b]['contains'], '.3f')}"
                for b, _, _ in RANK_BUCKETS
            )
            + f" | {_k['pred_rank0']} | {_k['yn']['はい']} / {_k['yn']['いいえ']} / {_k['yn']['その他']} |"
        )
if GENERATION_RESULTS:
    print(
        "\n順位ごとの内訳（並べ替える前の順位で分ける）: 1位に正解 = 渡した並びで正解文字列を含む資料が 1 位にあった割合。"
        "2段 / 比較 = 問いの種類、正しい記事 / 別の記事 = 正解文字列を含む最初の資料が正解記事のものか（別の記事 = 偶然の一致）、"
        "文字列1件 / 2件以上 = 10 件のうち正解文字列を含む資料の数。各 問数 / contains"
    )
    if RANK_GIVEN_NOTE:
        print(RANK_GIVEN_NOTE)
    _dg = ["2段", "比較", "正しい記事", "別の記事", "文字列1件", "2件以上"]
    print("| 候補 | 順位 | 問数 | 1位に正解 | contains | " + " | ".join(_dg) + " |")
    print("|---" * (len(_dg) + 5) + "|")
    for _name, _r in GENERATION_RESULTS.items():
        for _b, _, _ in RANK_BUCKETS[:3]:
            _k = _r["rank"][_b]
            _d = _k["detail"]

            def _c(x):
                return "-" if x is None else f"{x:.2f}"

            print(
                f"| {_name} | {_b} | {_k['n']} | {_c(_d['top1_given'])} | {_c(_k['contains'])} | "
                + " | ".join(f"{_d[g]['n']} / {_c(_d[g]['contains'])}" for g in _dg)
                + " |"
            )
if GENERATION_RESULTS:
    print(
        "\n根拠に選んだ資料（chunk）: 正解が YES / NO でない問いで、選んだ資料に正解文字列があるか。"
        "本番の点は 0.5 刻みなので、chunk も採点されているならここが chunk の点に近い。"
        "資料× のうち 10 件に正解あり = 選び方の誤り、正解記事 = 同じ記事の別のチャンクを選んだ"
    )
    print(
        "| 候補 | 問数 | 資料に正解 | em○資料○ | em○資料× | em×資料○ | em×資料× | contains○資料× "
        "| 資料× のうち 10 件に正解あり | 資料× のうち正解記事 | 資料を選ばない |"
    )
    print("|---" * 11 + "|")
    for _name, _r in GENERATION_RESULTS.items():
        _c = _r["chunk"]
        print(
            f"| {_name} | {_c['n']} | {_c['has_answer']} | {_c['em_has']} | {_c['em_lacks']} | {_c['noem_has']} "
            f"| {_c['noem_lacks']} | {_c['contains_lacks']} | {_c['lacks_in_ctx']} | {_c['lacks_gold_article']} "
            f"| {_c['null']} |"
        )
if any(_r.get("evidence", {}).get("n_comp") for _r in GENERATION_RESULTS.values()):
    print(
        "\n根拠○（JEMHopQA の 2 段の問い）: 答えの側のチャンク = derivations の最後の行の主語の記事（答えが書いてある記事）の先頭 "
        f"{ORACLE_MAX_CHUNKS} チャンクのうち、正解の文字列を含むもの全部。印を付けられた問い（1 つ以上見つかった問い）だけで数え、"
        "根拠に選んだチャンクがそのどれかなら根拠○（本番の「根拠のチャンクの番号」の見立て）"
    )
    print("比較の問い（はい・いいえ など）は対象外（答えの側のチャンクが決まらない）")
    print("| 候補 | 2 段の問い | 印のある問い | 根拠○ | 根拠○の割合 | em○根拠○ | em○根拠× |")
    print("|---" * 7 + "|")
    for _name, _r in GENERATION_RESULTS.items():
        _e = _r["evidence"]
        print(
            f"| {_name} | {_e['n_comp']} | {_e['n']} | {_e['ok']} | "
            f"{'-' if _e['rate'] is None else format(_e['rate'], '.3f')} | {_e['em_ok']} | {_e['em_ng']} |"
        )
if any(_r.get("yn") for _r in GENERATION_RESULTS.values()):
    # [yn] はい・いいえの問い（正解が YES・NO）の答えの書き方（2026-11-27 に足した。数だけ。問いの文・回答の例は出さない）
    print(
        "\n[yn] はい・いいえの問い（正解が YES・NO）の答えの書き方: 回答は前後の空白だけを除いて見る（norm しない）。上から順に最初に当てはまるものに数える。"
        "字まで = 回答が字まで YES か NO（正解と同じ = そのうち正解と字まで同じ）/ norm で = 字までは違うが norm すると yes か no（Yes・YES。など）/ "
        "はい…・いいえ… = 「はい」「いいえ」で始まる / その他 = 残り。chunk_id が null = その問いのうち根拠を選ばなかった数"
        "（「資料を選ばない」はこの問いを数えない）"
    )
    print(
        "| [yn] 候補 | 問数 | 字まで YES・NO | うち YES | うち NO | うち正解と同じ | norm で yes・no | はい… | いいえ… | その他 | chunk_id が null |"
    )
    print("|---" * (len(YN_KEYS) + 1) + "|")
    for _name, _r in GENERATION_RESULTS.items():
        if _r.get("yn"):
            print(f"| [yn] {_name} | " + " | ".join(str(_r["yn"][k]) for k in YN_KEYS) + " |")
if EVAL_SET == "syn":
    print(
        "\nsyn（配布チャンクから作った問い）: gold_chunk@k = 正解のチャンクそのものが上位 k 件にあるか、"
        "answer_chunk@k = 同じ記事で答えを含むチャンクがあるか"
    )
    _sk = [f"{m}@{k}" for m in ("gold_chunk", "answer_chunk") for k in (1, 3, 5, 10)]
    print("| 候補 | " + " | ".join(_sk) + " | answer_in_ctx@1 | answer_in_ctx@10 |")
    print("|---" * (len(_sk) + 3) + "|")
    for _name, _r in RETRIEVAL_RESULTS.items():
        _m = _r["metrics"]
        print(
            f"| {_name} | "
            + " | ".join(cell(_m, "all", k) for k in _sk)
            + f" | {cell(_m, 'all', 'answer_in_ctx@1')} | {cell(_m, 'all', 'answer_in_ctx@10')} |"
        )
    if GENERATION_RESULTS:
        print(
            "\nchunk_exact = 根拠に選んだ資料が正解のチャンクそのもの、chunk_answer_article = 同じ記事で答えを含むチャンク。"
            "score_em / score_contains = 本番の点の見立て（answer と chunk_exact を半分ずつ。answer は em 型 / contains 型）"
        )
        _gk2 = [
            "em",
            "contains",
            "char_f1",
            "chunk_exact",
            "chunk_answer_article",
            "score_em",
            "score_contains",
            "score_em_article",
        ]
        print(
            "score_em_article = answer（em）と、同じ記事で答えを含むチャンクを選べたか（chunk_answer_article）を半分ずつ"
        )
        print("| 候補 | 検索 | " + " | ".join(_gk2) + " |")
        print("|---" * (len(_gk2) + 2) + "|")
        for _name, _r in GENERATION_RESULTS.items():
            print(
                f"| {_name} | {_r['retrieval']} | "
                + " | ".join(cell(_r["metrics"], "all", k) for k in _gk2)
                + " |"
            )
        print(
            "\n段ごとの落とし方（問いの種類ごと。数は問いの数）: 正解のチャンクが、並べ替える前の検索結果の何位にあったかで分ける"
            "（context_edit で並べ替えた候補も並べ替える前の順位で分ける = 上に置いたら合うようになった問いの数が分かる）。"
            "答え○ = contains、根拠○ = 根拠に選んだ資料が正解のチャンクそのもの"
        )
        if RANK_GIVEN_NOTE:
            print(RANK_GIVEN_NOTE)
        print("| 候補 | 種類 | 正解のチャンク | 問数 | 答え○ | em | 根拠○ |")
        print("|---" * 7 + "|")
        for _name, _r in GENERATION_RESULTS.items():
            for _typ, _st in _r["stage"].items():
                for _b, _c in _st["by_rank"].items():
                    print(
                        f"| {_name} | {_typ} | {_b} | {_c['n']} | {_c['contains']} | {_c['em']} | {_c['chunk_exact']} |"
                    )
        if any(
            "by_bridge" in _st for _r in GENERATION_RESULTS.values() for _st in _r["stage"].values()
        ):
            print(
                "\n2 つ目の記事を選べたかごと（BRIDGE_DIAG の区分。数は問いの数）。"
                "A あり = 1 つ目の記事のチャンク A（2 つ目の記事名が出てくる）が検索結果にある問いの数（種類の全体で）"
            )
            print("| 候補 | 種類 | 2 つ目の記事 | 問数 | 答え○ | em | 根拠○ | A あり |")
            print("|---" * 8 + "|")
            for _name, _r in GENERATION_RESULTS.items():
                for _typ, _st in _r["stage"].items():
                    for _b, _c in _st.get("by_bridge", {}).items():
                        print(
                            f"| {_name} | {_typ} | {_b} | {_c['n']} | {_c['contains']} | {_c['em']} | {_c['chunk_exact']} "
                            f"| {_st['bridge_chunk_in']} / {_st['n']} |"
                        )
        # 落とし方の 3 分け。並べ替えた候補（context_edit）は、検索の落としを消した後の数なので出さない
        for _name, _r in GENERATION_RESULTS.items():
            if _r.get("context_edit"):
                continue
            for _typ, _st in _r["stage"].items():
                _l = _st["loss"]
                print(
                    f"[落とし方] {_name} {_typ} {_st['n']} 問: 検索で落とした（正解のチャンクも同じ記事の答え入りのチャンクも無い）"
                    f" {_l['retrieval']}（うち答えは合った {_l['retrieval_but_right']}）/ 回答モデルで落とした（あるのに答えが違う）"
                    f" {_l['reader']} / 答えが正しい {_l['right']}（うち根拠も正解のチャンク {_l['right_and_chunk']}）"
                )


def avg_ranks(xs):
    # 順位（同点は平均の順位）
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out, i = [0.0] * len(xs), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(xs, ys):
    rx, ry = avg_ranks(xs), avg_ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return None if not sx or not sy else cov / (sx * sy)


def paired_se(rows_a, rows_b, key):
    # 同じ問いでの差の平均の標準誤差（問いごとの差の標準偏差 / √n）
    d = [rows_a[q][key] - rows_b[q][key] for q in rows_a]
    m = sum(d) / len(d)
    return (sum((x - m) ** 2 for x in d) / max(len(d) - 1, 1)) ** 0.5 / len(d) ** 0.5


def sign(x):
    return (x > 0) - (x < 0)


# 物差しの較正: 本番の点（lb）を書いた候補で、手元の指標が本番の順位を再現するか
CALIBRATION = {}
_cal = [(n, r) for n, r in GENERATION_RESULTS.items() if r.get("lb") is not None]
if len(_cal) >= 3:
    _cal.sort(key=lambda x: x[1]["lb"])
    _ck = ["em", "contains", "char_f1"] + (
        ["score_em", "score_em_article", "score_contains", "chunk_exact", "chunk_answer_article"]
        if EVAL_SET == "syn"
        else ["contains_yn"]
    )
    _pairs = [
        (a, b)
        for i, a in enumerate(_cal)
        for b in _cal[i + 1 :]
        if abs(a[1]["lb"] - b[1]["lb"]) >= CAL_MIN_GAP
    ]
    print(f"\n物差しの較正: 本番の点（1/602 単位）を書いた {len(_cal)} 候補（本番の点の順）")
    print("| 候補 | 検索 | 本番 | " + " | ".join(_ck) + " |")
    print("|---" * (len(_ck) + 3) + "|")
    for _n, _r in _cal:
        print(
            f"| {_n} | {_r['retrieval']} | {_r['lb']} | "
            + " | ".join(cell(_r["metrics"], "all", k) for k in _ck)
            + " |"
        )
    print(
        f"\n順位の相関（スピアマン）と、本番で {CAL_MIN_GAP} 単位以上差がある {len(_pairs)} 組の向きの一致。"
        f"目安: 相関 {CAL_MIN_SPEARMAN} 以上かつ一致 {CAL_MIN_AGREE:.0%} 以上（結果を見る前に決めた）。"
        "対の差の標準誤差 = 同じ問いでの差のばらつき（中央値、点）。手元の差がこの 2 倍より小さい組は見分けられていない"
    )
    print("| 指標 | 順位の相関 | 向きの一致 | 手元で同点 | 対の差の標準誤差 | 目安 |")
    print("|---" * 6 + "|")
    for _k in _ck:
        _xs = [_r["metrics"]["all"][_k] for _, _r in _cal]
        _rho = spearman(_xs, [_r["lb"] for _, _r in _cal])
        _agree, _ties, _ses = 0, 0, []
        for (_na, _ra), (_nb, _rb) in _pairs:
            _dx = _ra["metrics"]["all"][_k] - _rb["metrics"]["all"][_k]
            _ties += _dx == 0
            _agree += sign(_dx) == sign(_ra["lb"] - _rb["lb"])
            _ses.append(paired_se(GEN_ROWS[_na], GEN_ROWS[_nb], _k))
        _rate = _agree / len(_pairs) if _pairs else None
        _se = sorted(_ses)[len(_ses) // 2] if _ses else None
        _ok = (
            _rho is not None
            and _rate is not None
            and _rho >= CAL_MIN_SPEARMAN
            and _rate >= CAL_MIN_AGREE
        )
        CALIBRATION[_k] = {
            "spearman": None if _rho is None else round(_rho, 4),
            "agree": _agree,
            "pairs": len(_pairs),
            "ties": _ties,
            "paired_se_median": None if _se is None else round(_se, 4),
            "pass": _ok,
        }
        print(
            f"| {_k} | {'-' if _rho is None else f'{_rho:.3f}'} | {_agree} / {len(_pairs)}"
            f"{'' if _rate is None else f'（{_rate:.0%}）'} | {_ties} | "
            f"{'-' if _se is None else f'{_se:.3f}'} | {'合格' if _ok else '-'} |"
        )
    print("\n向きが逆の組（本番で下の候補 → 上の候補との手元の差。指標ごと）:")
    for _k in _ck:
        _bad = []
        for (_na, _ra), (_nb, _rb) in _pairs:
            _dx = _rb["metrics"]["all"][_k] - _ra["metrics"]["all"][_k]
            if sign(_dx) != sign(_rb["lb"] - _ra["lb"]):
                _bad.append(f"{_na}({_ra['lb']})→{_nb}({_rb['lb']}) {_dx:+.3f}")
        print(f"- {_k}: {', '.join(_bad) if _bad else 'なし'}")
    write_json(
        os.path.join(BASE_DIR, "calibration.json"),
        {
            "min_gap": CAL_MIN_GAP,
            "min_spearman": CAL_MIN_SPEARMAN,
            "min_agree": CAL_MIN_AGREE,
            "candidates": {n: r["lb"] for n, r in _cal},
            "metrics": CALIBRATION,
        },
    )

# syn: 比べる相手との差。syn は「回答モデルを固定し、検索の並びを変える変更」の下見にだけ使う（batch043 / 044 の較正）。
# 決まり（2026-11-11、結果を見る前に決めた）: score_contains を 1 段 / 2 段の問いに分けて比べる。
# どちらかが標準誤差の 2 倍以上悪い → 悪い（本番に出さない）。悪いものが無く、どちらかが 2 倍以上良い → 良い（本番で確かめる）。それ以外 → 見分けられない
SYN_GROUPS = {
    "1段": "single",
    "2段": "compositional",
    "比較": "comparison",
    "年月日": "date",  # syn d1 の date1（1 段）と date2（2 段）。2026-11-22 に足した
    "年だけ": "year",  # syn d1 の year1
}
# 判定に使う区分（上の決まりのまま）。「年月日」「年だけ」は行を出して保存するだけで、判定には入れない
SYN_VERDICT_GROUPS = ("1段", "2段", "比較")


def diff_se(rows_a, rows_b, key, qids):
    # 同じ問いでの差の平均（a − b）と、その標準誤差
    d = [rows_a[q][key] - rows_b[q][key] for q in qids]
    if not d:
        return None, None
    m = sum(d) / len(d)
    return m, (sum((x - m) ** 2 for x in d) / max(len(d) - 1, 1)) ** 0.5 / len(d) ** 0.5


def syn_verdict(parts):
    # parts: 区分 → (差, 標準誤差)。差が標準誤差の 2 倍以上（差が 0 のときは数えない）を見分けられたとみなす
    sig = {g: d != 0 and abs(d) >= 2 * se for g, (d, se) in parts.items() if d is not None}
    if any(sig[g] and parts[g][0] < 0 for g in sig):
        return "悪い"
    if any(sig[g] and parts[g][0] > 0 for g in sig):
        return "良い"
    return "見分けられない"


SYN_VERDICTS = {}
if EVAL_SET == "syn" and len(GEN_ROWS) >= 2:
    # 比べる相手: 候補に "base" を書いたらその候補、無ければ最初の候補
    _dk = ["score_contains", "score_em", "contains", "em", "chunk_exact"]
    _groups = {
        g: [q for q in GOLD if GOLD[q]["type"] == t]
        for g, t in SYN_GROUPS.items()
        if any(GOLD[q]["type"] == t for q in GOLD)
    }
    print(
        "\n比べる相手との差: 同じ問いでの差の平均 ± 標準誤差。* = 標準誤差の 2 倍以上の差（見分けられる）。"
        "判定 = score_contains で、1 段 / 2 段のどちらかが * 付きで悪い → 悪い、悪いものが無くどちらかが * 付きで良い → 良い。"
        "回答モデルが違う組は参考（syn は回答モデルの比較に使わない）"
    )
    _extra_groups = [g for g in _groups if g not in SYN_VERDICT_GROUPS]
    if _extra_groups:  # d1 を読んだときだけ出る行
        print(
            f"{'・'.join(_extra_groups)} = 年月日を答える問い（syn d1。年月日 = date1・date2、年だけ = year1）。"
            "1 段・2 段の行には混ぜない。行を出すだけで判定には入れない（全体の行には入る）"
        )
    print("| 候補 | 比べる相手 | 回答モデル | 区分 | 問数 | " + " | ".join(_dk) + " | 判定 |")
    print("|---" * (len(_dk) + 6) + "|")
    for _i, _v in enumerate(GENERATION_VARIANTS):
        _base = _v.get("base") or (GENERATION_VARIANTS[0]["name"] if _i else None)
        if _base is None:
            continue
        _n, _rows, _brows = _v["name"], GEN_ROWS[_v["name"]], GEN_ROWS[_base]
        _same = GENERATION_RESULTS[_n]["model"] == GENERATION_RESULTS[_base]["model"]
        _parts = {
            g: diff_se(_rows, _brows, "score_contains", qs)
            for g, qs in _groups.items()
            if g in SYN_VERDICT_GROUPS
        }
        _verdict = syn_verdict(_parts) if _same else "-"
        SYN_VERDICTS[_n] = {
            "base": _base,
            "same_model": _same,
            "verdict": _verdict,
            "score_contains": {g: [round(d, 4), round(se, 4)] for g, (d, se) in _parts.items()},
        }
        if _extra_groups:  # d1 の区分の score_contains（判定には入れない。記録だけ）
            _xd = {g: diff_se(_rows, _brows, "score_contains", _groups[g]) for g in _extra_groups}
            SYN_VERDICTS[_n]["score_contains_date"] = {
                g: [round(d, 4), round(se, 4)] for g, (d, se) in _xd.items()
            }
        for _g, _qs in [("全体", list(_rows))] + list(_groups.items()):
            _cells = []
            for _k in _dk:
                _d, _se = diff_se(_rows, _brows, _k, _qs)
                _cells.append(f"{_d:+.3f} ± {_se:.3f}{' *' if _d and abs(_d) >= 2 * _se else ''}")
            print(
                f"| {_n} | {_base} | {'同じ' if _same else '違う'} | {_g} | {len(_qs)} | "
                + " | ".join(_cells)
                + f" | {_verdict if _g == '全体' else ''} |"
            )
    write_json(os.path.join(BASE_DIR, "syn_verdicts.json"), SYN_VERDICTS)

# JEMHopQA: 比べる相手との差（2026-11-20 に足した。表示と保存だけで、判定は出さない）。比べる相手は syn と同じ
# （候補に "base" を書いたらその候補、無ければ最初の候補）。区分ごとに、正解の数の差（候補 − 比べる相手）と、
# 同じ問いでの差の平均 ± 標準誤差（diff_se）。* = 差が標準誤差の 2 倍以上（差が 0 のときは付けない）
JEM_GROUPS = {"2段": "compositional", "比較": "comparison"}
JEM_DIFFS = {}
if EVAL_SET == "jemhopqa" and len(GEN_ROWS) >= 2:
    _jk = ["em", "contains", "contains_yn"]
    _jgroups = {
        g: [q for q in GOLD if GOLD[q]["type"] == t]
        for g, t in JEM_GROUPS.items()
        if any(GOLD[q]["type"] == t for q in GOLD)
    }
    # 根拠○（2026-11-22 に足した）: 2 段の問いのうち、答えの側のチャンクに印を付けられた問いだけ（印は候補によらず同じ）
    _jev = [q for q in _jgroups.get("2段", []) if ANS_SIDE.get(q)]
    print(
        "\n比べる相手との差（JEMHopQA。記録だけで、判定は出さない）: 各欄 = 正解の数の差（候補 − 比べる相手）"
        "（同じ問いでの差の平均 ± 標準誤差）。* = 標準誤差の 2 倍以上の差"
    )
    if _jev:
        print(
            f"根拠○ = 2 段の行だけ。答えの側のチャンクに印を付けられた {len(_jev)} 問で、根拠に選んだチャンクが印のどれか"
            "（上の「根拠○」の表と同じ）。比較の問い（はい・いいえ など）は対象外"
        )
    print(
        "| 候補 | 比べる相手 | 回答モデル | 区分 | 問数 | "
        + " | ".join(_jk)
        + (f" | 根拠○（2 段の印のある {len(_jev)} 問）" if _jev else "")
        + " |"
    )
    print("|---" * (len(_jk) + 5 + bool(_jev)) + "|")
    for _i, _v in enumerate(GENERATION_VARIANTS):
        _base = _v.get("base") or (GENERATION_VARIANTS[0]["name"] if _i else None)
        if _base is None:
            continue
        _n, _rows, _brows = _v["name"], GEN_ROWS[_v["name"]], GEN_ROWS[_base]
        _same = GENERATION_RESULTS[_n]["model"] == GENERATION_RESULTS[_base]["model"]
        JEM_DIFFS[_n] = {"base": _base, "same_model": _same, "groups": {}}
        for _g, _qs in [("全体", list(_rows))] + list(_jgroups.items()):
            _cells, _rec = [], {"n": len(_qs)}
            for _k in _jk + (["ans_side_chunk"] if _jev and _g == "2段" else []):
                _kq = _jev if _k == "ans_side_chunk" else _qs  # 根拠○は印のある問いだけ
                _d, _se = diff_se(_rows, _brows, _k, _kq)
                # 行の値は 0.0 / 1.0（真偽値でも 0 / 1 として数える）
                _dn = round(sum(float(_rows[q][_k]) - float(_brows[q][_k]) for q in _kq))
                _sig = bool(_d) and abs(_d) >= 2 * _se
                _rec[_k] = {
                    "count_diff": _dn,
                    "mean_diff": round(_d, 4),
                    "se": round(_se, 4),
                    "sig": _sig,
                }
                if _k == "ans_side_chunk":
                    _rec[_k]["n"] = len(_jev)
                _cells.append(f"{_dn:+d}（{_d:+.3f} ± {_se:.3f}{' *' if _sig else ''}）")
            if _jev and _g != "2段":
                _cells.append("-")
            JEM_DIFFS[_n]["groups"][_g] = _rec
            print(
                f"| {_n} | {_base} | {'同じ' if _same else '違う'} | {_g} | {len(_qs)} | "
                + " | ".join(_cells)
                + " |"
            )
    write_json(os.path.join(BASE_DIR, "jem_diffs.json"), JEM_DIFFS)

# 置くチャンクを選ぶ役（BRIDGE_CHUNK = "qwen"。2026-11-25 に足した）: 検索の記録に見せた候補（bridge_chunk_cands）がある検索の候補だけ。
# 無い形（いままでの設定）では何も出さず、何も保存しない。数だけを出し、問いの例は出さない（人の問いの評価に使う半分・syn の dev 側）。
# 比べる相手の検索 = その検索を使う生成の候補の「比べる相手」の生成が使う検索（同じ問いどうし。生成の表と同じ決め方）
CHUNK_DIFFS = {}
_chunk_q = [
    n for n, rows in RET_ROWS.items() if any("bridge_chunk_cands" in r for r in rows.values())
]
if _chunk_q:
    _gname = {v["name"]: v for v in GENERATION_VARIANTS}
    _gpairs = []  # (生成の候補, 比べる相手の生成, その検索, 比べる相手の検索)
    for _i, _v in enumerate(GENERATION_VARIANTS):
        _base = _v.get("base") or (GENERATION_VARIANTS[0]["name"] if _i else None)
        if _base is not None and _v["retrieval"] in _chunk_q:
            _r0 = _gname[_base]["retrieval"]
            if _r0 != _v["retrieval"]:
                _gpairs.append((_v["name"], _base, _v["retrieval"], _r0))

    def _ans_in_text(
        q, cid, ct
    ):  # [bridge] の「置くチャンク」と同じ判定（評価ノートの norm・正解が はい / いいえ の問いは数えない）
        a = norm(GOLD[q]["answer"])
        return bool(a) and a not in YES_NO_JA and a in norm(ct[cid]["text"])

    def _is_ans_chunk(q, cid, ct):  # syn: 置いたチャンクが答えのチャンク（answer_chunk_ids）
        return cid in GOLD[q]["answer_chunks"]

    def _four(qs, fn, new, old, ct):
        # (直した = 比べる相手 無い → この検索 ある, 壊した = ある → 無い, 両方 ある, 両方 無い)
        pairs = [(fn(q, old[q], ct), fn(q, new[q], ct)) for q in qs]
        return {
            "n": len(pairs),
            "fixed": sum(b and not a for a, b in pairs),
            "broken": sum(a and not b for a, b in pairs),
            "both": sum(a and b for a, b in pairs),
            "neither": sum(not a and not b for a, b in pairs),
        }

    for _r, _r0 in dict.fromkeys((r, r0) for _, _, r, r0 in _gpairs):
        _nr, _or = RET_ROWS[_r], RET_ROWS[_r0]
        _comp = [q for q in _nr if q in _or and GOLD[q]["type"] == "compositional"]

        def _got(rows, q):  # 2 つ目以降の正解記事を選び、チャンクを置いた
            return (
                rows[q].get("bridge_title") in GOLD[q]["gold_titles"][1:]
                and rows[q].get("bridge_picked_chunk") is not None
            )

        _both = [q for q in _comp if _got(_nr, q) and _got(_or, q)]
        _one = sum(_got(_nr, q) != _got(_or, q) for q in _comp)
        _chg = [q for q in _both if (_nr[q].get("bridge_qwen_chunk") or 1) >= 2]
        _same_bad = sum(
            (_nr[q].get("bridge_qwen_chunk") or 1) < 2
            and _nr[q]["bridge_picked_chunk"] != _or[q]["bridge_picked_chunk"]
            for q in _both
        )
        _new = {q: int(_nr[q]["bridge_picked_chunk"]) for q in _both}
        _old = {q: int(_or[q]["bridge_picked_chunk"]) for q in _both}
        _ids = list(dict.fromkeys(list(_new.values()) + list(_old.values())))
        _ct = dict(zip(_ids, get_chunks(_ids), strict=True)) if _ids else {}
        _judges = [("正解文字列", _ans_in_text)] + (
            [("答えのチャンク", _is_ans_chunk)] if EVAL_SET == "syn" else []
        )
        _rec = {
            "n_comp": len(_comp),
            "only_one_picked": _one,
            "same_but_differs": _same_bad,
            "rows": {},
        }
        print(
            f"\n[chunk 2] {_r} 対 {_r0}（比べる相手の検索）: 2 つ目以降の正解記事を両方が選んだ 2 段の問いで、置いたチャンクに"
            " 正解文字列があるか"
            + (" / 答えのチャンクか" if EVAL_SET == "syn" else "")
            + "（比べる相手 → この検索）"
        )
        print(
            "| 問い | 判定 | 問数 | 直した（無い → ある） | 壊した（ある → 無い） | 両方 ある | 両方 無い |"
        )
        print("|---" * 7 + "|")
        for _jn, _fn in _judges:
            for _rn, _qs in (("両方が正解記事を選んだ", _both), ("うち選ぶ役が変えた", _chg)):
                _c = _four(_qs, _fn, _new, _old, _ct)
                _rec["rows"][f"{_rn}/{_jn}"] = _c
                print(
                    f"| {_rn} | {_jn} | {_c['n']} | {_c['fixed']} | {_c['broken']} | {_c['both']} | {_c['neither']} |"
                )
        print(
            f"  2 段の問い {len(_comp)} 問のうち、片方だけが正解記事を選んだ問い {_one}（記事を選ぶ役は同じなので、ふつうは 0）"
        )
        if _same_bad:
            print(
                f"  注意: 選ぶ役が変えていない（候補 1 のまま・聞かなかった・読めない）のに、置いたチャンクが比べる相手と違う問いが {_same_bad}"
                "（同じチャンクのはず。検索が同じに動いていない）"
            )
        CHUNK_DIFFS.setdefault("compare", {})[f"{_r}/{_r0}"] = _rec
    _cgroups = SYN_GROUPS if EVAL_SET == "syn" else JEM_GROUPS
    for _n, _b, _r, _r0 in _gpairs:
        _rows, _brows, _nr = GEN_ROWS[_n], GEN_ROWS[_b], RET_ROWS[_r]
        _chg = [
            q for q in _rows if q in _brows and (_nr.get(q, {}).get("bridge_qwen_chunk") or 1) >= 2
        ]
        _grps = [("全体", _chg)] + [
            (g, [q for q in _chg if GOLD[q]["type"] == t])
            for g, t in _cgroups.items()
            if any(GOLD[q]["type"] == t for q in GOLD)
        ]
        _rec = {}
        print(
            f"\n[chunk 3] {_n} 対 {_b}: 選ぶ役が置くチャンクを変えた問い（候補 1 から替えた問い）の em（比べる相手 → この候補）"
        )
        print("| 区分 | 変えた問い | 良くなった（× → ○） | 悪くなった（○ → ×） | 変わらず |")
        print("|---" * 5 + "|")
        for _g, _qs in _grps:
            _up = sum(not _brows[q]["em"] and bool(_rows[q]["em"]) for q in _qs)
            _down = sum(bool(_brows[q]["em"]) and not _rows[q]["em"] for q in _qs)
            _rec[_g] = {
                "n": len(_qs),
                "better": _up,
                "worse": _down,
                "same": len(_qs) - _up - _down,
            }
            print(f"| {_g} | {len(_qs)} | {_up} | {_down} | {len(_qs) - _up - _down} |")
        CHUNK_DIFFS.setdefault("em", {})[f"{_n}/{_b}"] = _rec
    CHUNK_DIFFS["moves"] = CHUNK_MOVES
    write_json(os.path.join(BASE_DIR, "chunk_diffs.json"), CHUNK_DIFFS)
print("\n保存先:", BASE_DIR)

# 比較が終わったら GPU を手放す（AUTO_RELEASE。表示した結果はこのセルの出力に残り、解放の前に Drive に保存される）。
# AUTO_RELEASE = False のときは、次の比較に備えて vLLM をメモリから外す（次回は Ctrl+F9 を1回押すだけで済む）
if globals().get("AUTO_RELEASE"):
    release_runtime("\n比較が終わった")
else:
    print("\n比較が終わった。次回に備えてランタイムを再起動する")
    time.sleep(15)
    os.kill(os.getpid(), 9)
