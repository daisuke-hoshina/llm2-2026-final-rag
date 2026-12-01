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
# # 問いを書く役を LoRA で学習し、マージして Hugging Face に置く（合成の 2 段の問いを作るための書き手）
#
# 2026-11-18（ユーザーと合意）: 機械的に作る 2 段の問いは、たどり方 7 つ × 問う値 9 種類の型だけ。JEMHopQA の 2 段の問いで
# 両方がこの型に近いのは 24%（an_rel）。型を足すのでなく、問いを Qwen3.5-0.8B に書かせて広げる。
# ただし素の Qwen3.5-0.8B の問いは質が足りない（s2: 12,000 チャンク → 往復の確かめの後 1,240、読んだ 15 問で良い 8 問）。
# そこで、人が書いた問い（JSQuAD・JaQuAD = 使用可能データセット一覧の 5 番・4 番）で、
# 「資料（記事名 + 本文）と答え → 問い」を学習させた書き手を作る。
#
# - 入力: `qg_prompt(記事名, 本文, 答え)` を chat template に通したもの（user 1 発話、`enable_thinking=False`）
# - 出力: `{"question": "<問い>"}` と終わりの記号。損失は出力の部分だけ
# - 答えを指定して書かせる形にする理由: 使うときに、答えを機械的に選べる（本文に出てくる記事名・年月日・数）。
#   答えに 2 つ目の記事名を指定すれば、たどる側の問い（「X を設計したのは誰ですか？」）も同じ書き手で作れる
#
# ## 学習データのふるい（機械的。人手での選別はしない）
#
# 答えが本文にある / 疑問文（「？」「か」で終わる。終わりは「？」にそろえる）/ 問いに記事名が入っている /
# 問いに答えが入っていない / 長さ / 重複を除く。記事名のハッシュで 1 割を検証に回す（同じ記事が学習と検証に分かれない）。
#
# ## 検証と線（結果を見る前に決めた）
#
# - ふるいの後の学習例が `MIN_TRAIN` 未満なら、学習の前に止まる（問いに記事名が入る例が少なすぎる。相談する）
# - 検証損失が学習の前（素の Qwen）より下がること。下がらなければ先へ進む前に相談する
# - 書き手の質の線（往復の確かめを通った問い 20 問を読んで良いものが 15 問以上）は、配布チャンクで問いを作るノートで見る。
#   ここでは、検証の例に書かせた問いを `N_SAMPLE` 個出す（記事名・答え・人が書いた問い・書き手の問い）
#
# ## q2-t1（2026-11-21、ユーザーの決定）: ふるいを全部通った問いを手本に、書き手を学習し直す
#
# q1-t1 の書き手が syn_q2 で書いた問いのうち、ふるい（syn_q2 の規則と往復の確かめ、syn_q2v の規則と読み手）を全部通ったのは
# q3 で 16,179 問中 2,186 問（13.5%）。通った問い（q3x の **train 1,723 行だけ**。dev は物差しなので読まない）を手本にして、
# 通る割合を上げ、崩れた問いを減らす（機械的に選んだ自分の出力での学習）。
# q2w は規則 9〜13 を通していない（「ふるいを全部通った」に当たらない）ので、既定では使わない（`SYN_ADD_Q2W` で足せる）。
#
# 見込み: 新しい例 = 問う側 1,723 + たどる側 1,150〜1,250（同じ組 (A, Y) の行は 1 つ）= 約 2,900〜3,000（検証に約 5%）。
# 元の例を同じ数足して約 5,500〜5,700 例 → 約 690〜710 更新。A100 で 70〜90 分（q1-t1 は 2,000 更新で 140 分。新しい例は入力が長い）
#
# - 元: **q1-t1 の書き手**（`qwen3.5-0.8b-rag-qgen@6d364073`）から続ける。新しい LoRA を付けて学習し、q1-t1 の重みに足し込む
# - 新しい例: 2 段の問い 1 行から 2 つ。`syn_q2` が書き手を呼んだときと同じ入力（`qg_prompt` と chat template）で、出力は書き手が書いた問いそのまま
#   - たどる側（hop1）: 記事名 = 記事 X、本文 = チャンク A、答え = 記事 Y の記事名 → `hop1_question`
#   - 問う側（hop2）: 記事名 = 記事 Y、本文 = チャンク B、答え = 選んだ答え → `hop2_question`
#   - チャンクの本文は配布チャンクから chunk_id で引く（syn_q2・syn_q2v と同じ読み方）。同じ入力と問いの例は 1 つにする
# - 検証: 新しい例は Y の記事名のハッシュで 1/20（約 5%。同じ Y の例は学習と検証に分かれない）。元の例は q1-t1 の検証 300 例のまま
# - 学習例: 新しい例の学習側すべて + q1-t1 の学習例 16,000 から同じ数（`SEED` の乱数で選ぶ。元の書き方を忘れないため）。1 エポック。
#   バッチ・学習率・LoRA は q1-t1 と同じ。新しい例はチャンクが長いので、長さの上限だけ `MAX_LEN_NEW`（元の例は q1-t1 と同じ `MAX_LEN`）
# - 線（結果を見る前に決めた。当たっても止めない = 相談する）: 元の例の検証損失が q1-t1 の 0.6540 から 1 割を超えて悪くならない /
#   新しい例の検証損失が学習前（= q1-t1）より下がる。ほんとうの線は次の問い作り（syn_q2 → syn_q2v）で、
#   ふるいを通る割合が 13.5% より上がる・新しく読む 20 問で 1 段目 15 以上・2 段目 15 以上（このノートの外）
# - 保存: チェックポイントは `qgen/train/q2-t1`（q1-t1 と混ざらない）。HF は同じ repo の新しいコミット + タグ `q2-t1`
#   （q1-t1 の 6d364073 は消さない・上書きしない）
# - q1-t1 の設定は `QG_RUN = "q1-t1"` で戻せる（学習例の作り方と設定はコミット 1256f38 の版と同じ）
#
# ## 使い方
#
# 1. ランタイムのタイプ: **A100（なければ L4）**、ランタイムのバージョン **2026.07**
# 2. Colab のシークレットに `HF_TOKEN`（書き込み権限。q2-t1 は非公開の q1-t1 を読むのにも使う）と、
#    q2-t1 では `HF_READ_TOKEN`（配布チャンクの取得。提出用ノートの `[step1.3]` が使う）があること
# 3. **Ctrl+F9**。初回はインストール後にランタイムが止まり、Colab に「セッションがクラッシュしました」と出る（予定どおり）
#    → **もう一度 Ctrl+F9**
# 4. `QG_TRAIN DONE` と `model` / `revision` が出て、最後に「QG_TRAIN の全部のセルが終わった」と出たら終わり。
#    そのあと 120 秒待ってランタイムを解放する。途中で切れても、もう一度 Ctrl+F9 すれば Drive のチェックポイントから続ける
#
# ## ルール上の注意
#
# - 学習はすべてこの Colab 上で行う（ルール 6.4）。学習データは JSQuAD・JaQuAD（使用可能データセット一覧の URL から取得、コミット固定）と、
#   q2-t1 では、配布チャンクを資料に Qwen3.5-0.8B の派生（q1-t1 の書き手）が書いた合成の問い（機械的なふるいを通ったもの）だけ
# - データの処理は機械的なものだけ（ふるい・形式の統一）。内容を見て選ぶことはしない
# - 書き手で作る合成データの入力には、人が書いた問いや答えを入れない（配布チャンクと機械的に選んだ答えだけ）。これは問いを作るノートの側で守る
# - 最終モデルの構造は元と同一（LoRA は学習中だけ。最後に差分を足し込む）。config・chat template は変えない
# - HF のリポジトリは非公開で作る。11/30 17:00 までに置き、それ以降は更新しない
# - コンペの質問ファイルは読み込まない

# %%
# [qg0.1 setup]
import glob
import hashlib
import importlib.metadata as md
import json
import math
import os
import random
import re
import shutil
import time

from google.colab import drive, userdata
from IPython.utils.capture import capture_output

os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error")


def take_secret(name):
    # Colab のシークレットを、ユーザーが画面の前にいる最初の方のセルで 1 回だけ取る（値は表示しない）。
    # 2026-11-21: 80 分の学習の後、HF に置くセルの userdata.get が、タブが後ろにあったために時間切れで止まった
    try:
        value = userdata.get(name)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"Colab のシークレット {name} を取れない（{type(e).__name__}）。左の鍵アイコンに {name} があり、"
            "このノートからのアクセスを許可しているかを確かめて、タブを前に出したまま、もう一度 Ctrl+F9"
        ) from None
    if not value:
        raise RuntimeError(
            f"Colab のシークレット {name} が空。左の鍵アイコンで値を確かめて、もう一度 Ctrl+F9"
        )
    return value


# 書き込み権限。元のモデル（q1-t1）の読み込みと HF に置くセルが使う
HF_TOKEN = take_secret("HF_TOKEN")
BASELINE_NOTEBOOK = (
    "/content/drive/MyDrive/Colab Notebooks/松尾研究室 LLM 2026/応用/Copy of rag_baseline.ipynb"
)
# MANUAL のとき、このノートが使うもの（インストールの手順を提出用ノートの元から借りるだけ。学習データは GitHub から取る）
MANUAL_NEEDS = [
    "マイドライブ/Colab Notebooks/松尾研究室 LLM 2026/応用/Copy of rag_baseline.ipynb（ファイル）",
]

# --- manual begin ---
# Drive をマウントできないとき（2026-11-17: 許可を VM に渡す段が「credential propagation was unsuccessful」で、どのノートでも
# どのブラウザでも通らなかった）は、止めずに MANUAL = True で続ける。/content/drive/MyDrive/… はただの VM のフォルダになり、
# 要るファイルは Drive の画面（drive.google.com）から手で落として上げたものを使う（need_path が足りないものを言って、その場で受け取る）。
# 学習の記録（CKPT_DIR）は VM と一緒に消えるので、残るのはノートの出力と HF に上げたモデルだけ。
# Drive をマウントできたときは今までと同じ（need_path は「ある」ことを確かめるだけ）
MANUAL_STAGE = (
    "/content/manual_uploads"  # 手で上げたファイルの置き場（ランタイムを止めても消えない）
)
try:
    drive.mount("/content/drive", force_remount=False)
    MANUAL = False
except Exception as _e:  # noqa: BLE001
    MANUAL = True
    print(f"Drive をマウントできない（{_e}）→ 手で上げたファイルで続ける")


def _plain_name(p):
    # ブラウザが同じ名前に付ける「 (1)」を除いた名前
    return re.sub(r" \(\d+\)(?=(\.[^./]+)?$)", "", os.path.basename(p))


def _expect_ok(path, kind, expect):
    if kind == "file":
        return os.path.isfile(path)
    return os.path.isdir(path) and all(glob.glob(os.path.join(path, e)) for e in expect)


def _from_stage(path, kind, expect):
    # 置き場のファイルから path を作る。ファイル = 同じ名前のファイル（zip の中でもよい）。フォルダ = zip の中の同じ名前のフォルダ
    # （Drive の画面でフォルダをダウンロードすると zip になり、中に <フォルダ名>/ が入る。上のフォルダごと落とした zip でもよい）。
    # 同じ名前のフォルダが別の場所にもありうるので、上のフォルダの名前も合うものを先に使い、expect のファイルがあるものだけ採る
    import zipfile

    name, parent = os.path.basename(path), os.path.basename(os.path.dirname(path))
    staged = sorted(glob.glob(os.path.join(MANUAL_STAGE, "*")), key=os.path.getmtime, reverse=True)
    if kind == "file":
        for f in staged:
            if os.path.isfile(f) and _plain_name(f) == name:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                shutil.copy(f, path)
                return True
    cands = []  # (点, zip, フォルダまでの部品の数 / ファイルの名前)
    for f in staged:
        if not (os.path.isfile(f) and zipfile.is_zipfile(f)):
            continue
        with zipfile.ZipFile(f) as z:
            for m in z.namelist():
                parts = m.split("/")
                if m.endswith("/") or ".." in parts:
                    continue
                if kind == "file":
                    if parts[-1] == name:
                        cands.append((2 if parts[-2:-1] == [parent] else 1, f, m))
                    continue
                for i in range(len(parts) - 1):
                    if parts[i] == name:
                        score = 2 if parts[i - 1 : i] == [parent] else (1 if i == 0 else 0)
                        cands.append((score, f, "/".join(parts[: i + 1]) + "/"))
    for score, f, key in sorted(set(cands), key=lambda c: (-c[0], staged.index(c[1]), c[2])):
        if score < 1:
            continue
        tmp = path + ".manual_tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(f) as z:
            if kind == "file":
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with z.open(key) as src, open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                return True
            for m in z.namelist():
                if not m.startswith(key) or m.endswith("/") or ".." in m.split("/"):
                    continue
                out = os.path.join(tmp, *m[len(key) :].split("/"))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with z.open(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        if _expect_ok(tmp, kind, expect):
            shutil.rmtree(path, ignore_errors=True)
            os.replace(tmp, path)
            return True
        shutil.rmtree(tmp, ignore_errors=True)
    return False


def need_path(path, kind, what, expect=()):
    # path（kind = "file" | "dir"）があることを確かめる。MANUAL のときは、無ければ手で上げたファイルから作り、
    # それも無ければ何が要るかを言って、その場で受け取る（ファイルを選ぶボタンが出る）
    if _expect_ok(path, kind, expect):
        return
    if not MANUAL:
        raise FileNotFoundError(f"{what} が Drive に無い: {path}（{list(expect)}）")
    os.makedirs(MANUAL_STAGE, exist_ok=True)
    shown = path.replace("/content/drive/MyDrive/", "マイドライブ/")
    for asked in (False, True):
        if _from_stage(path, kind, expect) and _expect_ok(path, kind, expect):
            print(f"[手で上げたファイル] {what} → {path}")
            return
        if asked:
            break
        print(
            f"[手で上げる] {what} が要る。Drive の画面（drive.google.com）で「{shown}」を右クリック → ダウンロードして、"
            "下の「ファイルを選択」で選ぶ（フォルダは zip のまま。まとめて選んでよい）。このノートが使うもの:"
        )
        for line in MANUAL_NEEDS:
            print("  -", line)
        from google.colab import files

        cwd = os.getcwd()
        os.chdir(MANUAL_STAGE)
        try:
            files.upload()
        finally:
            os.chdir(cwd)
    raise FileNotFoundError(
        f"{what} が、上げたファイルの中に無い: {shown}（フォルダなら {list(expect)} が入っているもの）"
    )


# --- manual end ---
need_path(BASELINE_NOTEBOOK, "file", "提出用ノートの元")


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


def apply_overrides(src, overrides):
    # syn_q2 と同じ。"NAME = ..." の 1 行代入を置き換える。該当行がちょうど 1 つでなければ止める
    for name, value in overrides.items():
        pattern = re.compile(rf"^{re.escape(name)} = .*$", re.M)
        hits = pattern.findall(src)
        if len(hits) != 1:
            raise ValueError(f"{name} の代入行が {len(hits)} 個ある（1個のみ対応）")
        src = pattern.sub(lambda _m, n=name, v=value: f"{n} = {v!r}", src)
    return src


STEP_LOG_PATH = "/content/qg_train_steps.log"


def run_step(tag, src=None, quiet=False):
    # syn_q2 と同じ。提出用ノートのセルを、このノートの名前空間で実行する。出力はログに回す（q2-t1 の配布チャンクの取得だけに使う）
    t0 = time.time()
    with capture_output(display=True) as cap:
        res = get_ipython().run_cell(src if src is not None else STEPS[tag])
    log = cap.stdout + cap.stderr
    with open(STEP_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{tag}] {time.strftime('%H:%M:%S')}\n{log}")
    if not res.success:
        print("\n".join(log.splitlines()[-40:]))
        err = res.error_in_exec or res.error_before_exec
        raise RuntimeError(f"[{tag}] の実行で失敗した: {err!r}（全出力は {STEP_LOG_PATH}）")
    if not quiet:
        print(f"  [{tag}] {time.time() - t0:.0f} s")


def cached_wheel_step(src):
    # eval_jemhopqa と同じ。vLLM の wheel を Drive の控えから入れる（無ければ GitHub API から取り、SHA-256 を照らして控える）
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


import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("bf16 が使える GPU が無い。ランタイムのタイプで A100 か L4 を選ぶこと")
if not (torch.version.cuda or "").startswith("12"):
    raise RuntimeError("ランタイムのバージョンを 2026.07 にすること")
print("GPU:", torch.cuda.get_device_name(0), "/ torch", torch.__version__)

PEFT_VERSION = "0.21.2"  # sft_train と同じ（0.17.1 は transformers 5 で落ちる）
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
            res = get_ipython().run_cell(
                cached_wheel_step(load_steps(BASELINE_NOTEBOOK)["step0.1"])
            )
        if not res.success or not (installed("vllm") or "").startswith("0.26.0"):
            print(cap.stdout[-3000:])
            raise RuntimeError("インストールに失敗した")
    get_ipython().system(f"pip install -q peft=={PEFT_VERSION} > /tmp/pip_peft.log 2>&1")
    # Colab に最初から入っている torchao は peft 0.21 が「古すぎる」として落ちる。量子化は使わないので削除する（sft_train と同じ）
    get_ipython().system("pip uninstall -y -q torchao > /tmp/pip_torchao.log 2>&1")
    if installed("peft") != PEFT_VERSION or installed("torchao"):
        print(open("/tmp/pip_peft.log").read()[-3000:])
        raise RuntimeError("peft のインストールに失敗した")
    # 線形注意の高速カーネル（無くても動くが遅い）。入らなくても続行する
    get_ipython().system("pip install -q flash-linear-attention > /tmp/pip_fla.log 2>&1")
    print(
        "インストール完了。ランタイムを止める（Colab に「セッションがクラッシュしました」と出るのは予定どおり）"
        " → もう一度 Ctrl+F9"
    )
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
# [qg1.1 config]
# 学習の回。"q2-t1"（2026-11-21）= ふるいを全部通った問い（q3x の train）を手本に、q1-t1 から続けて学習する /
# "q1-t1"（2026-11-18）= JSQuAD・JaQuAD の人が書いた問いで、素の Qwen から学習した書き手（6d364073）。設定は下の分かれ道に残してある
QG_RUN = "q2-t1"
# True: 試運転（各データの先頭だけ・数ステップだけ。HF には -smoke で置く）
SMOKE = False

MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
HF_REPO_NAME = "qwen3.5-0.8b-rag-qgen"  # 自分のアカウントの下に作る（非公開）

# 取得元（使用可能データセット一覧の URL。コミットは sft_data と同じ）
SOURCES = {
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
# ふるいの条件（機械的）
MIN_Q_CHARS, MAX_Q_CHARS = 8, 100
MAX_A_CHARS = 30
MIN_TITLE_CHARS = 2
MIN_TRAIN = 8000  # ふるいの後の学習例がこれ未満なら止まる（結果を見る前に決めた線）
N_TRAIN_MAX = 16000  # 学習に使う例の上限（乱数で選ぶ。1 周 = 2,000 更新）
VAL_MAX = 300  # 検証に使う例の上限（記事名のハッシュで 1 割のうち、ハッシュの小さい順）
N_SAMPLE = 20  # 学習後に、検証の例で書かせて出す問いの数
N_CHECK = (
    100  # 学習後に、書かせた問いの形（JSON・？で終わる・記事名あり・答えなし）を数える検証の例の数
)
GEN_MAX_NEW = 80  # 書かせる問いの最大トークン数

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05  # sft_train / judge_train / bridge_train と同じ
# 言語モデル部分の線形層（通常の注意・線形注意・MLP）。画像側と MTP には付けない（sft_train と同じ）
LORA_TARGET = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)"
)
LR, WARMUP_RATIO, EPOCHS = 1e-4, 0.05, 1
GRAD_ACCUM = 8
MAX_LEN = 1024  # これより長い例（トークン）は除く
VAL_MOD = 10  # 記事名のハッシュが VAL_MOD で割り切れる例を検証に回す（約 1 割）
EVAL_EVERY, SAVE_EVERY = 500, 50  # 更新ステップ単位
SEED = 0

# q1-t1 の書き手（q2-t1 の元。HF の保護リビジョン = 消さない・上書きしない）と、その学習後の検証損失（元の例の検証 300 例。2026-11-18 の記録）
Q1T1_MODEL = "daisuke-hoshina/qwen3.5-0.8b-rag-qgen"
Q1T1_REVISION = "6d3640734abdece8267f32f9a647a059b0d020f6"
Q1T1_VAL_LOSS = 0.6540
# syn_q2 の書き手の頼み方の sha1（syn_q2 の WRITER_PROMPT_SHA1）。新しい例の入力がそれと同じ頼み方であることを確かめる
WRITER_PROMPT_SHA1 = "d7a5ea2951a6"
# True: q2w の train（927 行）も手本に足す。q2w は規則 9〜13 を通していないので、既定はオフ（2026-11-21 の決定）
SYN_ADD_Q2W = False
if QG_RUN == "q1-t1":
    QG_DATA_ID = "q1"  # 学習データの作り方の名前。ふるいや書式を変えたら変える
    RUN_NAME = "t1"  # 学習の名前。設定を変えて学習し直すときは変える
    # 素の Qwen から学習する
    INIT_MODEL, INIT_REVISION, INIT_LABEL = MODEL_ID, REVISION, "素の Qwen"
    SYN_SOURCES = {}  # 書き手が書いた問いは使わない
    HF_TAG = None  # HF のタグは付けない（q1-t1 のときのまま）
elif QG_RUN == "q2-t1":
    QG_DATA_ID, RUN_NAME = "q2", "t1"
    INIT_MODEL, INIT_REVISION, INIT_LABEL = Q1T1_MODEL, Q1T1_REVISION, "q1-t1"  # q1-t1 から続ける
    # 手本にする問い: WORK_DIR/syn/<id>/train.jsonl（dev.jsonl は物差しなので読まない）と、その行の数（違えば止まる）
    SYN_SOURCES = {"q3x": 1723}
    if SYN_ADD_Q2W:
        SYN_SOURCES["q2w"] = 927
    HF_TAG = "q2-t1"  # HF の新しいコミットに付けるタグ（SMOKE のときは -smoke の repo に付ける）
else:
    raise ValueError(f"QG_RUN は 'q1-t1' か 'q2-t1': {QG_RUN!r}")
if SYN_SOURCES:
    # q2-t1 は配布チャンクを取る（提出用ノートの [step1.3] が HF_READ_TOKEN を読む）。無ければ学習の前に分かるよう、ここで 1 回取っておく
    HF_READ_TOKEN = take_secret("HF_READ_TOKEN")
NEW_VAL_MOD = 20  # 新しい例の検証 = Y の記事名のハッシュが NEW_VAL_MOD で割り切れる例（約 5%）
MAX_LEN_NEW = (
    2048  # 新しい例の長さの上限（トークン。チャンクは最大 2,000 字）。元の例は MAX_LEN のまま
)
MIX_OLD = 1.0  # 混ぜる元の例の数 = 新しい例（学習側）の数 × MIX_OLD
OLD_VAL_LINE = (
    1.1  # 線: 学習後の元の例の検証損失が Q1T1_VAL_LOSS × これ以下（超えたら相談。止めはしない）
)
SYN_SMOKE_ROWS = 40  # SMOKE のとき、手本の各ファイルから読む行の数

if SMOKE:
    N_TRAIN_MAX, MIN_TRAIN, VAL_MAX, N_SAMPLE, N_CHECK = 64, 16, 8, 3, 4
    EVAL_EVERY, SAVE_EVERY, MAX_STEPS, GRAD_ACCUM = 4, 4, 6, 2
    SOURCES = {k: v[:1] for k, v in SOURCES.items()}
else:
    MAX_STEPS = None

DATA_NAME = QG_DATA_ID + ("-smoke" if SMOKE else "")
TAG = f"{DATA_NAME}-{RUN_NAME}"
WORK_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_work"
CKPT_DIR = f"{WORK_DIR}/qgen/train/{TAG}"
os.makedirs(CKPT_DIR, exist_ok=True)
print("学習:", TAG, "/ チェックポイント:", CKPT_DIR)
if SYN_SOURCES:
    print(
        f"元のモデル: {INIT_MODEL}@{INIT_REVISION}（{INIT_LABEL}）/ 手本: {SYN_SOURCES} / HF のタグ: {HF_TAG}"
    )

# %% [markdown]
# ## 学習例を作る
#
# JSQuAD・JaQuAD を取得し、機械的にふるって「記事名・本文・答え → 問い」の例にする（q1-t1 の学習例と検証の例そのもの）。
# q2-t1 では、そのあとに手本の問い（q3x の train。`SYN_ADD_Q2W` なら q2w の train も）から新しい例を作り、q1-t1 の学習例から同じ数を混ぜる。

# %%
# [qg2.1 examples]
import unicodedata
import urllib.request
from collections import Counter

from transformers import AutoTokenizer


def qg_prompt(title, text, answer):
    # 書き手への頼み方。問いを作るノートも同じ文を使う（result.json の prompt_template_sha1 で確かめる）
    return (
        "資料を読み、「答え」が答えになる質問を1つ書いてください。\n"
        "- 質問は、資料の内容だけで答えが1つに決まるものにする\n"
        "- 質問には記事名を入れる\n"
        "- 質問に答えの語句を入れない\n"
        '- 出力は JSON で {"question": "<質問>"} だけ\n\n'
        f"記事名: {title}\n本文: {text}\n答え: {answer}"
    )


def norm_match(s):
    # 一致判定だけに使う正規化（NFKC と空白の除去。sft_data と同じ）
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


def strip_paren(title):
    # 記事名の終わりの（）を除く（「林家三平 (2代目)」→「林家三平」）
    return re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", title).strip() or title


def unify_question(q):
    # 疑問文の終わりを「？」にそろえる（形式の統一）。疑問文でなければ None
    q = re.sub(r"[?？]+$", "？", (q or "").strip())
    if q.endswith("か。"):
        q = q[:-1] + "？"
    elif q.endswith("か"):
        q += "？"
    return q if q.endswith("？") else None


def parse_squad(body, source):
    # SQuAD 形式。JSQuAD の context は「記事名 [SEP] 本文」なので分ける。JaQuAD は記事の title を使う
    out = []
    for art in json.loads(body)["data"]:
        for para in art["paragraphs"]:
            title, text = art.get("title") or "", para["context"]
            if " [SEP] " in text:
                title, text = text.split(" [SEP] ", 1)
            for qa in para["qas"]:
                if qa.get("is_impossible") or not qa.get("answers"):
                    continue
                out.append(
                    {
                        "source": source,
                        "src_id": str(qa["id"]),
                        "title": title.strip(),
                        "text": text.strip(),
                        "question": qa["question"],
                        "answer": qa["answers"][0]["text"].strip(),
                    }
                )
    return out


def sift(rows):
    # 機械的なふるい。残した例（question は終わりをそろえたもの）と、落とした理由ごとの数を返す
    kept, why, seen = [], Counter(), set()
    for r in rows:
        title, a = strip_paren(r["title"]), r["answer"]
        q = unify_question(r["question"])
        nq, na, nt = norm_match(q), norm_match(a), norm_match(title)
        if not a or len(a) > MAX_A_CHARS:
            why["答えの長さ"] += 1
        elif na not in norm_match(r["text"]):
            why["答えが本文に無い"] += 1
        elif q is None:
            why["疑問文でない"] += 1
        elif not MIN_Q_CHARS <= len(q) <= MAX_Q_CHARS:
            why["問いの長さ"] += 1
        elif len(title) < MIN_TITLE_CHARS or nt not in nq:
            why["問いに記事名が無い"] += 1
        elif na in nq:
            why["問いに答え"] += 1
        elif (r["text"], na) in seen or nq in seen:
            why["重複"] += 1
        else:
            seen.update([(r["text"], na), nq])
            kept.append(dict(r, question=q))
    return kept, why


def is_val(title):
    return title_hash(title) % VAL_MOD == 0


def title_hash(title):
    return int(hashlib.sha1(f"qgen-val-v1:{title}".encode()).hexdigest(), 16)


def answer_text(question):
    return json.dumps({"question": question}, ensure_ascii=False)


RAW, SHA = [], {}
t0 = time.time()
for _name, _urls in SOURCES.items():
    _h = hashlib.sha256()
    for _u in _urls:
        with urllib.request.urlopen(_u) as _r:
            _body = _r.read()
        _h.update(_body)
        RAW += parse_squad(_body, _name)
    SHA[_name] = _h.hexdigest()
print(f"取得 {dict(Counter(r['source'] for r in RAW))}（{time.time() - t0:.0f} s）")
RECS, WHY = sift(RAW)
print(f"ふるい: {len(RAW)} → {len(RECS)} {dict(Counter(r['source'] for r in RECS))}")
print("  落とした理由:", dict(WHY.most_common()))
PROMPT_SHA1 = hashlib.sha1(qg_prompt("{記事名}", "{本文}", "{答え}").encode()).hexdigest()[:12]

tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
END = "<|im_end|>"
if END not in tok.get_vocab():
    raise RuntimeError(f"{END} が語彙に無い")
END_ID = tok.convert_tokens_to_ids(END)


def build(r):
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": qg_prompt(r["title"], r["text"], r["answer"])}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    t_ids = tok(answer_text(r["question"]) + END, add_special_tokens=False)["input_ids"]
    return dict(r, prefix_ids=p_ids, input_ids=p_ids + t_ids, n_target=len(t_ids))


# 検証 = 記事名のハッシュで 1 割（ハッシュの小さい順に VAL_MAX 例）。学習 = 残りから乱数で N_TRAIN_MAX 例
_val = sorted(
    (r for r in RECS if is_val(r["title"])), key=lambda r: (title_hash(r["title"]), r["src_id"])
)
_train = [r for r in RECS if not is_val(r["title"])]
random.Random(SEED).shuffle(_train)
N_TRAIN_ALL, N_VAL_ALL = len(_train), len(_val)
if N_TRAIN_ALL < MIN_TRAIN:
    raise RuntimeError(
        f"ふるいの後の学習例が {N_TRAIN_ALL} で、決めた線 {MIN_TRAIN} に届かない。学習の前に相談する（落とした理由は上の行）"
    )
t0 = time.time()
TRAIN = [e for e in map(build, _train[:N_TRAIN_MAX]) if len(e["input_ids"]) <= MAX_LEN]
VAL = [e for e in map(build, _val[:VAL_MAX]) if len(e["input_ids"]) <= MAX_LEN]
lens = sorted(len(e["input_ids"]) for e in TRAIN)
print(
    f"学習に使える例 {N_TRAIN_ALL} → 使う {len(TRAIN)} {dict(Counter(e['source'] for e in TRAIN))} / "
    f"検証に使える例 {N_VAL_ALL} → 使う {len(VAL)}（記事 {len({e['title'] for e in VAL})} 種）（{time.time() - t0:.0f} s）"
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
    repr(tok.decode(TRAIN[0]["input_ids"][-TRAIN[0]["n_target"] - 12 :])),
)
print("学習例の例（先頭 5）:")
for e in TRAIN[:5]:
    print(f"  [{e['source']}] 記事名 {e['title']} / 答え {e['answer']} / 問い {e['question']}")
if not VAL or not TRAIN:
    raise RuntimeError("学習か検証の例が無い")


def syn_val(y_title):
    # 新しい例の検証の分け方: Y の記事名のハッシュ（同じ Y の例は学習と検証に分かれない）
    return (
        int(hashlib.sha1(f"qgen-q2-val-v1:{y_title}".encode()).hexdigest(), 16) % NEW_VAL_MOD == 0
    )


def syn_examples(rows, read_chunk):
    # 手本の 2 段の問い（(手本の名前, 行) の列）から、syn_q2 が書き手を呼んだときと同じ入力の例を作る。1 行から 2 つ:
    # たどる側 hop1 = qg_prompt(記事 X, チャンク A の本文, 記事 Y の記事名) → hop1_question
    # 問う側 hop2 = qg_prompt(記事 Y, チャンク B の本文, 答え) → hop2_question
    # 同じ組 (A, Y) の行はたどる側が同じなので、同じ入力と問いの例は 1 つにする
    out, seen, why = [], set(), Counter()
    for sid, r in rows:
        a, b = read_chunk(r["bridge_chunk_id"]), read_chunk(r["gold_chunk_id"])
        if a["title"] != r["bridge_title"] or b["title"] != r["title"]:
            raise RuntimeError(f"チャンクの記事名が問いの記録と違う: {sid} {r['q_id']}")
        for hop, c, title, answer, question in (
            ("hop1", a, r["bridge_title"], r["title"], r["hop1_question"]),
            ("hop2", b, r["title"], r["answer"], r["hop2_question"]),
        ):
            if not isinstance(question, str) or not question:
                raise RuntimeError(f"{hop} の問いが無い: {sid} {r['q_id']}")
            key = (hop, int(c["chunk_id"]), answer, question)
            if key in seen:
                why[f"{hop} 同じ例"] += 1
                continue
            seen.add(key)
            out.append(
                {
                    "source": f"{sid}:{hop}",
                    "src_id": f"{r['q_id']}:{hop}",
                    "title": title,
                    "text": c["text"],
                    "answer": answer,
                    "question": question,
                    "y": r["title"],
                }
            )
    return out, why


VAL_NEW, NEW_INFO = [], {}
if SYN_SOURCES:
    import numpy as np

    if MANUAL:
        raise RuntimeError(
            "q2-t1 は Drive の手本の問いと配布チャンクの控えを読む。Drive をマウントできないときは動かない"
        )
    if PROMPT_SHA1 != WRITER_PROMPT_SHA1:
        raise RuntimeError(
            f"qg_prompt() の sha1 {PROMPT_SHA1} が syn_q2 の書き手の頼み方 {WRITER_PROMPT_SHA1} と違う"
        )
    TRAIN_Q1 = TRAIN  # q1-t1 の学習例そのもの（ここから同じ数を混ぜる）
    # 手本の問い（train だけ。dev は物差しなので開かない）
    SYN_ROWS = []
    for _sid, _n_expect in SYN_SOURCES.items():
        _path = os.path.join(WORK_DIR, "syn", _sid, "train.jsonl")
        with open(_path, encoding="utf-8") as f:
            _rows = [json.loads(line) for line in f if line.strip()]
        if SMOKE:
            _rows = _rows[:SYN_SMOKE_ROWS]
        elif len(_rows) != _n_expect:
            raise RuntimeError(f"{_path} の行が {len(_rows)}（{_n_expect} のはず）")
        SYN_ROWS += [(_sid, r) for r in _rows]
    # 配布チャンクを取る（syn_q2・syn_q2v と同じ = 提出用ノートの [step1.1]〜[step1.3]。インデックスは取らない）。
    # 提出用ノートのセルがこのノートの設定を書き換えていないことを確かめる
    _cfg_before = {
        k: v
        for k, v in globals().items()
        if k.isupper() and isinstance(v, (bool, int, float, str, tuple, list, dict, type(None)))
    }
    STEPS = load_steps(BASELINE_NOTEBOOK)
    run_step("step1.1", apply_overrides(STEPS["step1.1"], {"RUN_ID": f"qgen/train/{TAG}/_run"}))
    run_step("step1.2")
    run_step("step1.3", apply_overrides(STEPS["step1.3"], {"SELECTED_INDEXES": []}))
    _changed = sorted(k for k, v in _cfg_before.items() if globals().get(k) != v)
    if _changed:
        raise RuntimeError(f"提出用ノートのセルが、このノートの設定を書き換えた: {_changed}")
    CHUNK_FILES = sorted(
        f
        for f in os.listdir(globals()["CHUNKS_DIR"])
        if f.startswith("chunks-") and f.endswith(".jsonl")
    )
    CHUNK_OFFSETS = np.load(os.path.join(globals()["INDEX_ROOT"], "chunk_offsets.npy"))
    _handles = {}

    def read_chunk(cid):
        # 提出用ノートの get_chunks と同じ取り出し方（1 件ずつ。syn_q2・syn_q2v と同じ）
        file_no, offset, length = CHUNK_OFFSETS[int(cid)]
        name = CHUNK_FILES[int(file_no)]
        if name not in _handles:
            _handles[name] = open(os.path.join(globals()["CHUNKS_DIR"], name), "rb")
        fh = _handles[name]
        fh.seek(int(offset))
        c = json.loads(fh.read(int(length)))
        if int(c["chunk_id"]) != int(cid):
            raise RuntimeError(
                f"chunk_offsets.npy の {cid} 番目のチャンクの chunk_id が {c['chunk_id']}"
            )
        return c

    t0 = time.time()
    _new, NEW_WHY = syn_examples(SYN_ROWS, read_chunk)
    _built = [build(r) for r in _new]
    _long = [e for e in _built if len(e["input_ids"]) > MAX_LEN_NEW]
    _ok = [e for e in _built if len(e["input_ids"]) <= MAX_LEN_NEW]
    VAL_NEW = [e for e in _ok if syn_val(e["y"])]
    TRAIN_NEW = [e for e in _ok if not syn_val(e["y"])]
    if not VAL_NEW or not TRAIN_NEW:
        raise RuntimeError("新しい例の学習か検証が無い")
    # 元の例から同じ数（SEED の乱数で選ぶ）を混ぜ、順番を混ぜる
    N_OLD_MIX = min(len(TRAIN_Q1), round(len(TRAIN_NEW) * MIX_OLD))
    OLD_MIX = random.Random(SEED).sample(TRAIN_Q1, N_OLD_MIX)
    TRAIN = TRAIN_NEW + OLD_MIX
    random.Random(SEED + 1).shuffle(TRAIN)
    _lens = sorted(len(e["input_ids"]) for e in _ok)
    NEW_INFO = {
        "rows": dict(Counter(s for s, _ in SYN_ROWS)),
        "examples": dict(Counter(e["source"] for e in _new)),
        "dropped": dict(NEW_WHY),
        "too_long": len(_long),
        "over_q1_max_len": sum(len(e["input_ids"]) > MAX_LEN for e in _ok),
        "train_new": dict(Counter(e["source"] for e in TRAIN_NEW)),
        "val_new": dict(Counter(e["source"] for e in VAL_NEW)),
        "val_new_y": len({e["y"] for e in VAL_NEW}),
        "old_mix": N_OLD_MIX,
    }
    print(
        f"手本の問い {NEW_INFO['rows']} 行 → 新しい例 {NEW_INFO['examples']}（同じ例として除いた {NEW_INFO['dropped']}、"
        f"{MAX_LEN_NEW} トークンを超えて除いた {len(_long)}。{time.time() - t0:.0f} s）"
    )
    print(
        f"新しい例の学習 {len(TRAIN_NEW)} {NEW_INFO['train_new']} / 検証 {len(VAL_NEW)} {NEW_INFO['val_new']}"
        f"（Y {NEW_INFO['val_new_y']} 種。全体の {len(VAL_NEW) / len(_ok):.1%}）"
    )
    print(
        f"新しい例のトークン長: 中央値 {_lens[len(_lens) // 2]} / 90% {_lens[int(len(_lens) * 0.9)]} / 最大 {_lens[-1]}"
        f"（q1-t1 の上限 {MAX_LEN} を超える例 {NEW_INFO['over_q1_max_len']}）"
    )
    print(
        f"学習例: 新しい例 {len(TRAIN_NEW)} + q1-t1 の学習例から {N_OLD_MIX}（{len(TRAIN_Q1)} から乱数で）= {len(TRAIN)} /"
        f" 検証: 元の例 {len(VAL)}（q1-t1 の検証と同じ）・新しい例 {len(VAL_NEW)}"
    )
    print("新しい例の例（学習側の先頭 4）:")
    for e in TRAIN_NEW[:4]:
        print(f"  [{e['source']}] 記事名 {e['title']} / 答え {e['answer']} / 問い {e['question']}")

steps_per_epoch = max(1, len(TRAIN) // GRAD_ACCUM)
TOTAL_STEPS = MAX_STEPS or steps_per_epoch * EPOCHS
print("更新ステップ数:", TOTAL_STEPS)

# %% [markdown]
# ## モデルを読み込み、LoRA を付ける

# %%
# [qg3.1 model]
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForImageTextToText, get_cosine_schedule_with_warmup

torch.manual_seed(SEED)
DEV = "cuda"
# 元のモデル（q1-t1 = 素の Qwen、q2-t1 = q1-t1 の書き手）。q1-t1 の repo は非公開なので HF_TOKEN で読む
HF_READ = {} if INIT_MODEL == MODEL_ID else {"token": HF_TOKEN}
base = AutoModelForImageTextToText.from_pretrained(
    INIT_MODEL, revision=INIT_REVISION, dtype=torch.bfloat16, **HF_READ
).to(DEV)
print("元のモデル:", f"{INIT_MODEL}@{INIT_REVISION}（{INIT_LABEL}）")
base.config.use_cache = False
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base.enable_input_require_grads()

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


def seq_loss(ids_list, n_target):
    # 末尾 n_target トークンの交差エントロピー（平均）。語彙が大きい（約 25 万）ので、末尾の位置だけロジットを作る
    ids = torch.tensor([ids_list], device=DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, logits_to_keep=n_target + 1)
    logits = out.logits[0, :-1].float()
    return F.cross_entropy(logits, ids[0, -n_target:])


def example_loss(e):
    return seq_loss(e["input_ids"], e["n_target"])


@torch.no_grad()
def evaluate(examples):
    model.eval()
    losses = [example_loss(e).item() for e in examples]
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def write_question(prefix_ids):
    # 貪欲に 1 トークンずつ書かせる（終わりの記号か GEN_MAX_NEW まで）。数十例だけに使うので、キャッシュなしの素朴な回し方
    ids = list(prefix_ids)
    for _ in range(GEN_MAX_NEW):
        x = torch.tensor([ids], device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, logits_to_keep=1)
        nxt = int(out.logits[0, -1].float().argmax())
        if nxt == END_ID:
            break
        ids.append(nxt)
    return tok.decode(ids[len(prefix_ids) :])


def parse_question(text):
    # 書き手の出力 {"question": "..."} から問いを取り出す。JSON でなければ None
    try:
        q = json.loads(text)["question"]
    except (ValueError, KeyError, TypeError):
        return None
    return q if isinstance(q, str) else None


# %% [markdown]
# ## 学習
#
# 1 例ずつ流し、`GRAD_ACCUM` 例ごとに更新する。`SAVE_EVERY` ステップごとに Drive へ保存し、切れたらそこから続ける。
# 学習の前（= 元のモデル）と、`EVAL_EVERY` ステップごと・最後に、検証損失を出す（q2-t1 は元の例と新しい例を別々に）。

# %%
# [qg4.1 train]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, math.ceil(TOTAL_STEPS * WARMUP_RATIO), TOTAL_STEPS)
LOG_PATH = os.path.join(CKPT_DIR, "log.jsonl")
STATE_PATH = os.path.join(CKPT_DIR, "state.pt")


def log_eval(step, label):
    rec = {"step": step, "val_loss": evaluate(VAL)}
    if VAL_NEW:
        rec["val_new_loss"] = evaluate(VAL_NEW)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if VAL_NEW:
        print(
            f"[{label}] step {step} 検証損失 元の例 {rec['val_loss']:.4f}（{len(VAL)} 例）"
            f" / 新しい例 {rec['val_new_loss']:.4f}（{len(VAL_NEW)} 例）",
            flush=True,
        )
    else:
        print(f"[{label}] step {step} 検証損失 {rec['val_loss']:.4f}（{len(VAL)} 例）", flush=True)
    return rec


def line_report(before, after):
    # q2-t1 の線（結果を見る前に決めた）。当たっても止めない（相談する）。(全部通ったか, 表示する行) を返す
    lim = Q1T1_VAL_LOSS * OLD_VAL_LINE
    ok_old = after["val_loss"] <= lim
    ok_new = after["val_new_loss"] < before["val_new_loss"]
    lines = [
        f"線 1: 元の例の検証損失 {after['val_loss']:.4f}（学習前 {before['val_loss']:.4f}。q1-t1 の記録 {Q1T1_VAL_LOSS:.4f} の"
        f" {OLD_VAL_LINE} 倍 = {lim:.4f} 以下）→ "
        + ("通った" if ok_old else "相談（1 割を超えて悪くなった。止めはしない）"),
        f"線 2: 新しい例の検証損失 {before['val_new_loss']:.4f} → {after['val_new_loss']:.4f}（学習前より下がる）→ "
        + ("通った" if ok_new else "相談（下がっていない。止めはしない）"),
    ]
    return ok_old and ok_new, lines


step = 0
if os.path.isfile(STATE_PATH):
    st = torch.load(STATE_PATH, map_location=DEV, weights_only=False)
    set_peft_model_state_dict(model, st["lora"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    step = st["step"]
    print(f"チェックポイントから再開: step {step}")
    with open(LOG_PATH) as f:
        BEFORE = next(r for r in map(json.loads, f) if r.get("step") == 0 and "val_loss" in r)
else:
    BEFORE = log_eval(0, f"学習前 = {INIT_LABEL}")


def save_state():
    tmp = STATE_PATH + ".tmp"
    torch.save(
        {
            "lora": get_peft_model_state_dict(model),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "step": step,
        },
        tmp,
    )
    os.replace(tmp, STATE_PATH)


model.train()
t0, run_loss = time.time(), []
while step < TOTAL_STEPS:
    batch = [TRAIN[(step * GRAD_ACCUM + i) % len(TRAIN)] for i in range(GRAD_ACCUM)]
    for e in batch:
        loss = example_loss(e) / GRAD_ACCUM
        loss.backward()
        run_loss.append(loss.item() * GRAD_ACCUM)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    with open(LOG_PATH, "a") as f:
        f.write(
            json.dumps(
                {
                    "step": step,
                    "train_loss": sum(run_loss[-GRAD_ACCUM:]) / GRAD_ACCUM,
                    "lr": sched.get_last_lr()[0],
                }
            )
            + "\n"
        )
    if step % SAVE_EVERY == 0 or step == TOTAL_STEPS:
        save_state()
    if step % 25 == 0:
        el = time.time() - t0
        eta = el / max(1, len(run_loss)) * GRAD_ACCUM * (TOTAL_STEPS - step)
        print(
            f"step {step}/{TOTAL_STEPS} train {sum(run_loss[-GRAD_ACCUM * 25 :]) / len(run_loss[-GRAD_ACCUM * 25 :]):.4f}"
            f" / 残り約 {eta / 60:.0f} 分",
            flush=True,
        )
    if step % EVAL_EVERY == 0 and step != TOTAL_STEPS:
        log_eval(step, "途中")
AFTER = log_eval(step, "学習後")
print("学習終了")
LINES_OK, LINES = None, []
if VAL_NEW:
    LINES_OK, LINES = line_report(BEFORE, AFTER)
    for _line in LINES:
        print(_line)
else:
    print(f"検証損失: 素の Qwen {BEFORE['val_loss']:.4f} → 学習後 {AFTER['val_loss']:.4f}")
    if AFTER["val_loss"] >= BEFORE["val_loss"]:
        print(
            "注意: 学習後も検証損失が素の Qwen より下がっていない（決めた線を満たさない）。先へ進む前に相談する"
        )

# %% [markdown]
# ## 元の重みに足し込んで保存する
#
# `sft_train` / `bridge_train` と同じ。transformers の `save_pretrained` は使わず、元の safetensors に LoRA の差分 `B·A·(alpha/r)` を足し、
# 同じファイル名・同じ重みの名前・同じ dtype で書き出す。config・tokenizer・chat template は元のファイルをそのまま使う。
# q2-t1 の「元」は q1-t1 の書き手（q1-t1 の差分を足し込んだ重みに、q2-t1 の差分を足す。構造は素の Qwen と同じ）。

# %%
# [qg5.1 merge]
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE_DIR = snapshot_download(
    INIT_MODEL,
    revision=INIT_REVISION,
    local_dir="/content/base_model"
    if INIT_MODEL == MODEL_ID
    else f"/content/init_{INIT_REVISION[:8]}",
    **HF_READ,
)
OUT_DIR = f"/content/merged_{TAG}"
shutil.rmtree(OUT_DIR, ignore_errors=True)
os.makedirs(OUT_DIR)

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
print(f"足し込んだ重み {n_merged} 個。重みの名前・形・dtype は元と一致")

# 足し込んだモデルを読み直し、LoRA 付きのモデルと検証損失がほぼ同じか確かめる（q2-t1 は新しい例の検証も 50 例）
check = VAL[:50] + VAL_NEW[:50]
lora_val = evaluate(check)
opt = None
del model, base
torch.cuda.empty_cache()
model = AutoModelForImageTextToText.from_pretrained(OUT_DIR, dtype=torch.bfloat16).to(DEV)
merged_val = evaluate(check)
print(f"検証損失（{len(check)} 例）: LoRA 付き {lora_val:.4f} / 足し込み後 {merged_val:.4f}")
if abs(merged_val - lora_val) > 0.05 * max(1.0, lora_val):
    raise RuntimeError("足し込み後の損失がずれている。マージの手順を確認すること")

# %% [markdown]
# ## 検証の例に問いを書かせる（足し込んだモデルで）
#
# 形の数（JSON で出る・「？」で終わる・記事名が入っている・答えが入っていない）と、読むための例を出す。
# ここで失敗しても HF には置く（書き手の質の線は、配布チャンクで問いを作るノートで見る）。
# q2-t1 は新しい例の検証でも出す（「人」= 手本の問い。記事名 = たどる側は X・問う側は Y、答え = たどる側は Y の記事名）。


# %%
# [qg5.2 samples]
def shapes_and_samples(examples, what):
    shape, samples = Counter(), []
    t0 = time.time()
    for e in examples[:N_CHECK]:
        raw = write_question(e["prefix_ids"])
        q = parse_question(raw)
        shape["書かせた例"] += 1
        if q is None:
            shape["JSON でない"] += 1
        else:
            nq = norm_match(q)
            shape["JSON で出た"] += 1
            shape["？で終わる"] += q.endswith("？")
            shape["記事名が入っている"] += norm_match(strip_paren(e["title"])) in nq
            shape["答えが入っていない"] += norm_match(e["answer"]) not in nq
            shape["人が書いた問いと同じ"] += nq == norm_match(e["question"])
        samples.append(
            {
                "title": e["title"],
                "answer": e["answer"],
                "human": e["question"],
                "written": q,
                "raw": raw,
            }
        )
    print(
        f"書かせた問いの形（{what}の先頭 {shape['書かせた例']} 例、{time.time() - t0:.0f} s）: {dict(shape)}"
    )
    print(f"読むための例（先頭 {N_SAMPLE} 例）:")
    for s in samples[:N_SAMPLE]:
        print(f"  記事名 {s['title']} / 答え {s['answer']}")
        print(f"    人: {s['human']}")
        print(
            f"    書き手: {s['written'] if s['written'] is not None else '(JSON でない) ' + s['raw'][:80]}"
        )
    return shape, samples


SHAPE, SAMPLES, SHAPE_NEW, SAMPLES_NEW = Counter(), [], Counter(), []
try:
    model.eval()
    SHAPE, SAMPLES = shapes_and_samples(VAL, "検証")
    if VAL_NEW:
        SHAPE_NEW, SAMPLES_NEW = shapes_and_samples(VAL_NEW, "新しい例の検証")
except Exception as _e:  # noqa: BLE001
    print(f"問いを書かせる確かめで失敗した（HF には置く）: {_e!r}")

# %% [markdown]
# ## Hugging Face に置く

# %%
# [qg6.1 push]
from huggingface_hub import HfApi

# アップロードは別のプロセスで動かし、UPLOAD_TIMEOUT_S 秒で打ち切って UPLOAD_TRIES 回までやり直す
# （2026-11-21 の朝、dpo_train の 2 本とも upload_folder が表示なしで 1 時間以上止まった。ふだんは 13〜17 秒）。
# 打ち切った回が HF ではコミットまで済んでいたときは、次の回は同じ中身を上げることになり、upload_folder は空のコミットを作らずに
# いまの最新のコミット（= 済んでいた回のコミット）の sha を返す（huggingface_hub 0.36・2.4 の create_commit の「変更なし」の扱い）。
# トークンは子のプロセスの環境変数で渡す（コマンドの引数・表示には出さない）
UPLOAD_TIMEOUT_S = 600  # 1 回の上限（秒）
UPLOAD_TRIES = 3
UPLOAD_TICK_S = 60  # 待っている間、この秒数ごとに 1 行出す
UPLOAD_SCRIPT = (
    "import os, sys\n"
    "from huggingface_hub import HfApi\n"
    "info = HfApi(token=os.environ['HF_TOKEN']).upload_folder("
    "repo_id=sys.argv[1], folder_path=sys.argv[2], commit_message=sys.argv[3])\n"
    "print('UPLOAD_OID', info.oid, flush=True)\n"
)


def upload_folder_retry(token, repo_id, folder_path, commit_message):
    # 上げたコミットの sha を返す。UPLOAD_TRIES 回とも打ち切りかエラーなら止まる
    import re
    import signal
    import subprocess
    import sys
    import tempfile

    env = dict(os.environ, HF_TOKEN=token or "", HF_HUB_DISABLE_PROGRESS_BARS="1")
    for n in range(1, UPLOAD_TRIES + 1):
        t0 = time.time()
        print(
            f"アップロード {n} / {UPLOAD_TRIES} 回目を始めた（{UPLOAD_TIMEOUT_S} 秒で打ち切る）",
            flush=True,
        )
        with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
            proc = subprocess.Popen(
                [sys.executable, "-c", UPLOAD_SCRIPT, repo_id, folder_path, commit_message],
                stdout=out,
                stderr=err,
                env=env,
                start_new_session=True,  # 打ち切るときに、子が作ったプロセスもまとめて止める
            )
            code = None
            while code is None and time.time() - t0 < UPLOAD_TIMEOUT_S:
                try:
                    code = proc.wait(
                        timeout=min(UPLOAD_TICK_S, UPLOAD_TIMEOUT_S - (time.time() - t0))
                    )
                except subprocess.TimeoutExpired:
                    if time.time() - t0 < UPLOAD_TIMEOUT_S:
                        print(
                            f"  {n} 回目: {time.time() - t0:.0f} 秒（まだ終わっていない）",
                            flush=True,
                        )
            if code is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                print(
                    f"アップロード {n} 回目: {time.time() - t0:.0f} 秒で打ち切った（止まっていた）",
                    flush=True,
                )
                continue
            out.seek(0)
            err.seek(0)
            m = re.search(r"^UPLOAD_OID ([0-9a-f]{40})$", out.read(), re.M)
            if code == 0 and m:
                print(
                    f"アップロード {n} 回目: {time.time() - t0:.0f} 秒で終わった（{m.group(1)}）",
                    flush=True,
                )
                return m.group(1)
            last = (err.read().strip().splitlines() or ["（エラーの表示なし）"])[-1]
            if token:
                last = last.replace(token, "***")
            print(
                f"アップロード {n} 回目: {time.time() - t0:.0f} 秒でエラー（{last[:300]}）",
                flush=True,
            )
    raise RuntimeError(
        f"アップロードが {UPLOAD_TRIES} 回とも止まった。もう一度 Ctrl+F9（チェックポイントから再開する）"
    )


# トークンは最初のセルで取ったもの（HF_TOKEN）を使う（2026-11-21: 長い学習の後、このセルの userdata.get がタブが後ろにあって時間切れで止まった）。
# このセルを単独で実行したとき（HF_TOKEN が無い）だけ取り直す
if not globals().get("HF_TOKEN"):
    try:
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception as _e:  # noqa: BLE001
        raise RuntimeError(
            f"HF_TOKEN を取れない（{type(_e).__name__}）。タブを前に出して、もう一度 Ctrl+F9（チェックポイントから再開する）"
        ) from None
api = HfApi(token=HF_TOKEN)
user = api.whoami()["name"]
repo_id = f"{user}/{HF_REPO_NAME}" + ("-smoke" if SMOKE else "")
_n_src = dict(Counter(e["source"] for e in TRAIN))
if SYN_SOURCES:
    # q2-t1: 元は q1-t1 の書き手。学習データは、q1-t1 が配布チャンクから書いた問い（機械的なふるいを全部通ったもの）と q1-t1 の学習例の一部
    _md_from = (
        f"`{MODEL_ID}`（revision `{REVISION}`）から作った問いの書き手 `{INIT_MODEL}`（revision `{INIT_REVISION}`、q1-t1）を"
        "さらに LoRA で追加学習し、差分をその重みに足し込んだモデル。"
    )
    _md_data = (
        f"- 学習データ（例 {len(TRAIN)}: {_n_src}）: (1) 運営配布の日本語 Wikipedia チャンクを資料に q1-t1 が書いた問いのうち、"
        "機械的なふるい（形の規則・往復の確かめ・読み手で答え直す確かめ）を全部通ったもの。\n"
        f"  入力は書いたときと同じ（記事名・本文・答え）、出力は書いた問いそのまま。{len(TRAIN) - NEW_INFO['old_mix']} 例"
        f"（検証 {len(VAL_NEW)} は別の記事）/ (2) q1-t1 の学習例（JSQuAD と JaQuAD の学習用の問いを機械的にふるったもの）から乱数で"
        f" {NEW_INFO['old_mix']} 例（検証 {len(VAL)} は別の記事）"
    )
    _md_attr = "- 運営配布の日本語 Wikipedia チャンク（CC BY-SA 4.0）。改変あり（問いの書き手による問いの生成と、機械的なふるい）\n"
else:
    _md_from = f"`{MODEL_ID}`（revision `{REVISION}`）を LoRA で追加学習し、差分を元の重みに足し込んだモデル。"
    _md_data = (
        "- 学習データ: JSQuAD と JaQuAD の学習用の問いを機械的にふるったもの（答えが本文にある・疑問文・問いに記事名が入っている・\n"
        f"  問いに答えが入っていない・長さ・重複を除く。疑問文の終わりは「？」にそろえた）。例 {len(TRAIN)}（{_n_src}。検証 {len(VAL)} は別の記事）"
    )
    _md_attr = ""

readme = f"""---
license: apache-2.0
base_model: {MODEL_ID}
---

# {repo_id.split("/")[1]}

{_md_from}
構造・config・tokenizer・chat template は元のモデルと同一。
東大 松尾・岩澤研 LLM講座2 2026 最終課題（RAG コンペ）の開発モデル。
資料（記事名と本文）と答えを読み、その答えになる質問を 1 つ書く役（出力は JSON `{{"question": "<質問>"}}`）。
配布 Wikipedia チャンクから合成の学習データ（質問）を作るのに使う。回答の生成や検索には使わない。

- 学習: `{TAG}`。LoRA r={LORA_R}, alpha={LORA_ALPHA}, lr={LR}, 実効バッチ {GRAD_ACCUM}, 更新 {TOTAL_STEPS} ステップ。損失は出力の部分だけ
{_md_data}

## 使用データと帰属表示

- JSQuAD (JGLUE)（https://github.com/yahoojapan/JGLUE ）is licensed under CC BY-SA 4.0
  （https://creativecommons.org/licenses/by-sa/4.0/ ）。Modified: filtered and reformatted for training.
- JaQuAD（https://github.com/SkelterLabsInc/JaQuAD ）is licensed under CC BY-SA 3.0 Unported
  （https://creativecommons.org/licenses/by-sa/3.0/ ）。Modified: filtered and reformatted for training.
{_md_attr}"""
with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme)

api.create_repo(repo_id, private=True, exist_ok=True)
sha = upload_folder_retry(HF_TOKEN, repo_id, OUT_DIR, f"{TAG}")
if HF_TAG:
    # 新しいコミットにタグを付ける（前のコミット = q1-t1 の 6d364073 はそのまま残る）。付けられなくても revision の sha で使える
    try:
        api.create_tag(repo_id, tag=HF_TAG, revision=sha)
        print(f"HF のタグ {HF_TAG} → {sha}")
    except Exception as _e:  # noqa: BLE001
        print(f"HF のタグ {HF_TAG} を付けられなかった（revision の sha で使う）: {_e!r}")
result = {
    "tag": TAG,
    "repo_id": repo_id,
    "revision": sha,
    "prompt_template_sha1": PROMPT_SHA1,
    "sources_sha256": SHA,
    "sift": {"raw": len(RAW), "kept": len(RECS), "dropped": dict(WHY)},
    "n": {"train_all": N_TRAIN_ALL, "val_all": N_VAL_ALL, "train": len(TRAIN), "val": len(VAL)},
    "before": BEFORE,
    "after": AFTER,
    "lora_val_loss": lora_val,
    "merged_val_loss": merged_val,
    "total_steps": TOTAL_STEPS,
    "shape": dict(SHAPE),
    "samples": SAMPLES[:N_SAMPLE],
}
if SYN_SOURCES:
    result.update(
        {
            "qg_run": QG_RUN,
            "hf_tag": HF_TAG,
            "init": {"model": INIT_MODEL, "revision": INIT_REVISION},
            "syn": NEW_INFO,
            "n_val_new": len(VAL_NEW),
            "lines_ok": LINES_OK,
            "lines": LINES,
            "shape_new": dict(SHAPE_NEW),
            "samples_new": SAMPLES_NEW[:N_SAMPLE],
        }
    )
with open(os.path.join(CKPT_DIR, "result.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"QG_TRAIN DONE {repo_id}@{sha}")
print("問いを作るノートに書く値:")
print(f'    "model": "{repo_id}",')
print(f'    "revision": "{sha}",')
print(f'    頼み方の sha1: "{PROMPT_SHA1}"')
if SYN_SOURCES:
    print(
        f"{TAG}（元 {INIT_LABEL}）。書かせた問いの形: 元の例 {dict(SHAPE)} / 新しい例 {dict(SHAPE_NEW)}"
    )
    for _line in LINES:
        print(_line)
else:
    print(
        f"検証損失: 素の Qwen {BEFORE['val_loss']:.4f} → 学習後 {AFTER['val_loss']:.4f} / 書かせた問いの形: {dict(SHAPE)}"
    )

# %% [markdown]
# ## 終わったらランタイムを解放する
#
# ここまで来たら、学習したモデルは HF に上がっている。出力が Drive のノートに保存されるのを待ってから、ランタイムを解放する（GPU の課金を止める）。
# 途中のセルがエラーで止まったときはここまで来ないので、解放しない。

# %%
# [qg7.1 release]
import sys  # noqa: E402

AUTO_RELEASE = True  # False: 解放しない（続けて同じランタイムを使うとき）
RELEASE_WAIT_S = 120  # 解放の前に待つ秒数（ノートの出力が Drive に保存されるのを待つ）
print("QG_TRAIN の全部のセルが終わった")
if AUTO_RELEASE and not SMOKE and "google.colab" in sys.modules:
    from google.colab import runtime

    print(f"{RELEASE_WAIT_S} 秒後にランタイムを解放する（GPU の課金を止める）")
    time.sleep(RELEASE_WAIT_S)
    runtime.unassign()
