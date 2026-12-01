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
#     name: python3
# ---

# %% [markdown] id="cell-0"
# # BM25 / Ruri / BGE-M3 / Qwen 組み合わせ RAG ベースライン
#
# **目的**: 日本語 Wikipedia のチャンク（約100万件）から根拠を検索し、短答式の質問301問に答える。この notebook は配布済みインデックスを使い、正解を含まない質問ファイルで推論して提出ファイルを作る。採点は行わない。
#
# | 項目 | 内容 |
# |---|---|
# | 質問数 | 301問 |
# | チャンク | 1,003,139件（日本語 Wikipedia 49,043記事を約500文字ごとに分割） |
# | 実行環境 | Google Colab（GPU: T4、ランタイムのバージョン 2026.07） |
#
# **回答の形式**: 生成モデルは、回答と、その根拠にしたチャンクの ID を1つだけ出力する。
#
# ```json
# {"answer": "1803年9月28日", "chunk_id": 500276}
# ```
#
# **提出形式**: `submission.json` に、`q_id`・`answer`・`chunk` の3項目だけを持つ JSON 配列を保存する。評価は別の運営用スクリプトで行う。
#
# **ベースラインの構成**: Hugging Face のデータセットから取得したインデックスをそのまま使うので、インデックスの作成は不要である。検索は BM25・Ruri・BGE-M3・Qwen から任意の組み合わせを選べる。デフォルトは Ruri 単体・リランカーなし。
#
# | 工程 | 設定 |
# |---|---|
# | BM25 | SudachiPy（SplitMode C、辞書形）で分かち書きし、Okapi BM25（k1 = 1.2、b = 0.75）で上位100件 |
# | 埋め込み検索 | Ruri / BGE-M3 / Qwen のうち選択した各モデルで上位100件 |
# | 統合 | 検索を2つ以上選んだ場合だけ、各検索の順位を等重みの RRF（k = 60）で統合して上位100件。1つなら順位をそのまま使う |
# | リランク | 使う場合（`USE_RERANKER = True`）は、`RERANKER_NAME` で選んだリランカー（Ruri / BGE / Qwen。デフォルトは Ruri）で統合結果の上位50件を並べ替え、上位10件を使う。 |
# | 回答生成 | `Qwen/Qwen3.5-0.8B` を vLLM で実行。サンプリングはモデルカードの推奨値、thinking 無効、最大1024トークン、出力は JSON スキーマで制約 |
#
# **事前に済ませておくこと**:
# - Hugging Face のアカウントを作り、データセット [`bumbuboon/llm-course-final-2026`](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) のページで利用条件に同意する
# - Hugging Face の[トークン設定ページ](https://huggingface.co/settings/tokens)で Read 権限のトークンを作り、Colab の左の鍵アイコン（シークレット）に `HF_READ_TOKEN` という名前で追加して「ノートブックからのアクセス」を有効にする。データとインデックスの取得に使う。書き込み権限は不要
# - Colab のメニュー「ランタイム」→「ランタイムのタイプを変更」で、ハードウェア アクセラレータに **T4 GPU** を選び、ライブラリの版を固定するためにランタイムのバージョンに **2026.07** を選ぶ。最新版を選ぶと、Colab の更新でライブラリが変わり動かなくなることがある

# %% [markdown] id="cell-1"
# ## データの置き場所
#
# 質問は、マイドライブの `LLM講座最終コンペ_work/questions.json`（設定セルの `WORK_DIR` の下）から読み込む。JSON 配列の各要素は `{"q_id": "q001", "question": "質問文"}` の2項目だけで、正解や根拠 ID は含まない。
#
# Drive にこのファイルがない場合だけ、Hugging Face の `data/questions.json` を取得して同じ場所に保存する。ファイルがすでにあればそのまま使い、上書きしない。
#
# チャンクとインデックスは、Hugging Face から Colab のローカルディスク（`/content/rag_data`）に取得する。
#
# 実行結果は `LLM講座最終コンペ_work/<RUN_ID>/` に保存する。提出ファイル `submission.json` のほか、検索設定の `retrieval_config.json` と生成設定の `generation_config.json` を置く。

# %% [markdown] id="_gVgaiaf6AYO"
# ## 利用ルール
#
# ### 使用できる深層学習モデル
#
# エンコーダ・リランカー・LLM のいずれも、以下のリストにあるモデルだけを使用できる。
#
# | 用途 | モデルID |
# |---|---|
# | エンコーダ | `cl-nagoya/ruri-v3-310m` |
# | エンコーダ | `BAAI/bge-m3` |
# | エンコーダ | `Qwen/Qwen3-Embedding-0.6B` |
# | リランカー | `cl-nagoya/ruri-v3-reranker-310m` |
# | リランカー | `BAAI/bge-reranker-v2-m3` |
# | リランカー | `Qwen/Qwen3-Reranker-0.6B` |
# | LLM | `Qwen/Qwen3.5-0.8B` |
#
# ### 禁止事項
#
# - 外部 API の使用は一切禁止する。
# - 配布チャンクの本文や分割を変更することは禁止する。
# - 配布外データ（Web 検索、別のコーパス、出典の Wikipedia 記事など）を参照することは禁止する。
# - リストにない深層学習モデルを使用することは禁止する。エンコーダ・リランカー・LLM のすべてが対象である。
# - 指定されたもの以外のエンコーダで埋め込みを作成することは禁止する。
#   - ただし、指定されたエンコーダを学習した派生モデルは使用でき、それで埋め込みを作成してよい。
# - `Qwen/Qwen3.5-0.8B` 以外の LLM で、質問文やチャンクの加工・アノテーションを行うことは禁止する。
# - `Qwen/Qwen3.5-0.8B` 以外の LLM による推論・生成は禁止する。
# - 深層学習以外の機械学習モデルも、Colab 以外で実行することは禁止する。
#
# ### 許可事項
#
# 以下は、上記のモデル・データ・実行環境の制約の範囲で許可する。
#
# - 検索パラメータの変更。
# - 指定された範囲内でのエンコーダの切り替え。
# - ハイブリッド検索（複数の検索方式の組み合わせ）。
# - 指定されたエンコーダの学習。
# - 指定されたリランカーの学習。
# - マルチクエリ。
# - エージェンティックサーチ。
# - 推論パラメータの変更。
# - プロンプトの調整。
# - 深層学習以外の機械学習モデルを Colab 上で実行すること。
#
# マルチクエリやエージェンティックサーチで LLM を使う場合も、使用できる LLM は `Qwen/Qwen3.5-0.8B` だけである。

# %% [markdown] id="cell-2"
# ## Step 0: 環境セットアップ
#
# vLLM（LLM 推論）と SudachiPy（分かち書き）を、版を固定して入れる。
#
# - vLLM は PyPI 版が CUDA 13 用で、このランタイムの torch（CUDA 12 系）と組み合わせられないため、GitHub から入れる。
# - vLLM が torch を入れ替えることを防ぐため、torch を固定する。
# - torchcodec が vLLM の読み込みを妨げるため外す。
# - 依存関係の警告（numba、protobuf など）が出るが、Colab に最初から入っている別のパッケージに関するもので、この notebook の処理には影響しない。

# %% id="cell-3"
# [step0.1 setup-install]  ←  このセルの名前（以降のセルも1行目に名前を記載）
VLLM_WHEEL = "https://github.com/vllm-project/vllm/releases/download/v0.26.0/vllm-0.26.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
# !printf "torch==2.11.0\ntorchvision==0.26.0\n" > /tmp/constraints.txt
# !pip install -q "$VLLM_WHEEL" "sudachipy==0.6.11" "sudachidict-core==20260428" -c /tmp/constraints.txt > /tmp/pip_install.log 2>&1
print("exit code:", _exit_code)   # 直前の pip install の終了コード（0 なら成功）
# !pip uninstall -y -q torchcodec
# !tail -3 /tmp/pip_install.log

# %% [markdown] id="cell-4"
# **⚠ 上のセルの実行後、「ランタイム」→「セッションを再起動する」を実施し、下の [step1.1 config] 以降を実行する。**
#
# vLLM は、インストール前に読み込まれた torch などのモジュールが残っていると正しく初期化できないため。

# %% [markdown] id="cell-5"
# ## Step 1: BM25 / Ruri / BGE-M3 / Qwen を自由に組み合わせる
#
# 設定セルの `RETRIEVERS` に、使いたい検索だけを並べる。空でない15通りの組み合わせに対応する。
#
# ```python
# RETRIEVERS = ["qwen"]                        # 単体
# RETRIEVERS = ["ruri", "bge"]                # 埋め込み同士
# RETRIEVERS = ["bm25", "bge", "qwen"]        # 3種類
# RETRIEVERS = ["bm25", "ruri", "bge", "qwen"] # 全部
# ```
#
# 各検索の候補数は `BM25_TOP_K`・`RURI_TOP_K`・`BGE_TOP_K`・`QWEN_TOP_K` で個別に指定する。検索が2つ以上なら等重みの RRF で統合し、1つなら順位をそのまま使う。統合後の候補数は `FUSED_TOP_K` である。リランカーを使うかどうかは `USE_RERANKER` で、使うリランカーは `RERANKER_NAME`（`"ruri"`・`"bge"`・`"qwen"`）で選ぶ。デフォルトは `RETRIEVERS = ["ruri"]`、`USE_RERANKER = False`（Ruri 単体・リランカーなし）である。
#
# インデックスは、Hugging Face のデータセットの `index/` の下にある次のフォルダから取得する。BM25 は `bm25-sudachi-c/`、Ruri は `ruri-v3-310m/`、BGE-M3 は `bge-m3/`、Qwen は `qwen3-embedding-0.6b/` である。
#
# 質問の埋め込み設定は `EMBED_CONFIGS` で指定する。デフォルト値は配布インデックスの `index_config.json` と同じである。model・revision・pooling・normalize・trust_remote_code は文書ベクトルを作ったときと揃える必要がある。異なる場合は検索精度が下がる。文書ベクトルを別の設定で作り直した場合は、`EMB_INDICES` をそのインデックスに変え、`EMBED_CONFIGS` も合わせる。`query_prefix`・`max_length` は質問側だけの設定なので、変更可能である。
#
# 追加学習したモデルなどで独自の埋め込み検索を加える場合は、新しい名前を `RETRIEVERS` に入れ、同じ名前で `EMB_INDICES`・`EMBED_CONFIGS`・`RETRIEVER_TOP_K` に設定を加える。`RETRIEVERS` が空の場合、同じ名前が重複している場合、設定が足りない場合は、設定セルがエラーで止まる。
#
# 出力フォルダ名は `RUN_ID` で指定する。条件を変えて結果を残す場合は `RUN_ID` も変える。設定を変えたときは、ランタイムを再起動して設定セルから実行し直す。

# %% id="cell-6"
# [step1.1 config]
# =====================================================================
# 1. 検索の組み合わせと実行名
# =====================================================================
# ここだけ変更すれば単体・任意の組み合わせで実行できる。
RETRIEVERS = ["bm25", "ruri", "bge", "qwen"]  # run007: ["bm25", "ruri"] → 4 種すべて（run006: ["ruri"] → ["bm25", "ruri"]）。選択肢: "bm25", "ruri", "bge", "qwen"（独自の埋め込み検索を加えた場合はその名前）
# 例: ["qwen"] / ["ruri", "bge"] / ["bm25", "ruri", "bge", "qwen"]
RUN_ID = "run057"

# =====================================================================
# 2. インデックス
# =====================================================================
BM25_INDEX = "bm25-sudachi-c"     # index/ 直下のフォルダ名
EMB_INDICES = {"ruri": "ruri-v3-310m", "bge": "bge-m3", "qwen": "qwen3-embedding-0.6b"}

# =====================================================================
# 3. モデル
# =====================================================================
# 質問の埋め込みに使う設定。デフォルト値は配布インデックスの index_config.json と同じ。
# 注意: model・revision・pooling・normalize・trust_remote_code は、文書ベクトルを作ったときと同じにすること。
#       違ってもエラーにはならず、検索精度だけが大きく下がる。
#       文書ベクトルを別の設定で作り直した場合は、EMB_INDICES をそのインデックスに変え、ここも合わせる。
#       query_prefix・max_length は質問側だけの設定なので、変えて試せる。
# index_config.json と食い違う項目は [step3.2 embedding] で表示する。
EMBED_CONFIGS = {
    "ruri": {
        "model": "cl-nagoya/ruri-v3-310m",
        "revision": "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3",
        "query_prefix": "検索クエリ: ",
        "pooling": "mean",            # "mean" | "cls" | "last"
        "normalize": True,            # True: L2 正規化（内積 = コサイン類似度）
        "max_length": 8192,
        "trust_remote_code": False,
    },
    "bge": {
        "model": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "query_prefix": "",
        "pooling": "cls",
        "normalize": True,
        "max_length": 8192,
        "trust_remote_code": False,
    },
    "qwen": {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "query_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "pooling": "last",
        "normalize": True,
        "max_length": 8192,
        "trust_remote_code": False,
    },
}
EMBED_BATCH_SIZE = 1              # 質問埋め込みのバッチサイズ（T4の長い質問にも配慮）
DENSE_QUERY_BATCH_SIZE = 32       # 行列検索時にまとめて処理する質問数

# リランカーの設定。kind は計算方法: "cross_encoder"（Ruri・BGE）| "qwen3"（Qwen3-Reranker の yes / no 判定）
RERANKER_CONFIGS = {
    "ruri": {
        "model": "cl-nagoya/ruri-v3-reranker-310m",
        "revision": "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1",
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 4,
    },
    # ruri を JSQuAD / JaQuAD / NIILC の train で追加学習したもの（rr_train r1-t1）
    "ruri_ft": {
        "model": "daisuke-hoshina/ruri-v3-reranker-310m-rag-ft",
        "revision": "04c9b6fbea6d8b65b0ee61f7c615d4da79c3c5a0",
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 4,
    },
    # ruri を JSQuAD / JaQuAD の train で追加学習したもの（rr_train r2-t1。正例 = 問いの元記事と同じタイトルで正解を含む候補）
    "ruri_ft2": {
        "model": "daisuke-hoshina/ruri-v3-reranker-310m-rag-ft",
        "revision": "3fd63e7cfcd8c681a06f0572605e3070fb1477b2",
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 4,
    },
    # ruri を JEMHopQA（手元評価に残す半分を除く 514 問）で追加学習したもの（rr_train j1-t1。正例 = 正解記事のチャンク。途中の記事も含む）
    "ruri_jem1": {
        "model": "daisuke-hoshina/ruri-v3-reranker-310m-rag-ft",
        "revision": "a682f66aae0d83211c99e09d1eb819f778677f17",
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 4,
    },
    "bge": {
        "model": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 4,
    },
    "qwen": {
        "model": "Qwen/Qwen3-Reranker-0.6B",
        "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        "kind": "qwen3",
        "instruction": "Given a web search query, retrieve relevant passages that answer the query",
        "max_length": 1024,           # 指示文と書式の分だけ長くなるため、Ruri・BGE より長くする
        "batch_size": 4,
    },
}
USE_RERANKER = True               # run003: False → True（False: 統合結果の上位をそのまま使う）
RERANKER_NAME = "ruri"            # run011 で ruri_ft にして 0.37874（−0.053）→ ruri に戻す。USE_RERANKER = True のときに使うリランカー: "ruri" | "ruri_ft" | "bge" | "qwen"

DEVICE = "auto"                   # 検索側のモデルの置き場所: "auto" | "cuda" | "cpu"

# =====================================================================
# 4. 検索と生成のパラメータ
# =====================================================================
FUSION = "rrf"                    # 複数の検索結果の統合方法（Step 5 の fuse を参照）
BM25_K1 = 1.2
BM25_B = 0.75
BM25_TOP_K = 100                  # BM25 の候補数
RURI_TOP_K = 100                  # Ruri の候補数
BGE_TOP_K = 100                   # BGE-M3 の候補数
QWEN_TOP_K = 100                  # Qwen の候補数
# 検索名ごとの候補数。独自の埋め込み検索を加えた場合は、ここにも同じ名前で候補数を加える
RETRIEVER_TOP_K = {"bm25": BM25_TOP_K, "ruri": RURI_TOP_K, "bge": BGE_TOP_K, "qwen": QWEN_TOP_K}
RRF_K = 60
FUSED_TOP_K = 100                 # 統合後に残す件数
RERANK_CANDIDATES = 100           # run004: 50 → 100（リランクにかける件数（統合結果の上位から））
CONTEXT_TOP_K = 10                # run012 で 20 にして 0.43023（横ばい）→ run013 は run008 と同じ 10 に戻す（生成モデルに渡すチャンク数）
# リランク後の順位に、統合結果（リランク前）の順位を混ぜる重み。0 はリランカーの点数だけで並べる（従来どおり）。
# w > 0 のとき、順位 = 1 / (RRF_K + リランク順位) + w / (RRF_K + 統合順位) の大きい順
RERANK_PRIOR_WEIGHT = 0.0
# リランカーの組み合わせ（[] = 使わない = 従来どおり）。RERANKER_NAME で並べた上位 RERANK_ENSEMBLE_TOP 件を、ここに挙げたリランカー
# （RERANKER_CONFIGS の名前）でも採点し、RERANKER_NAME を含む各リランカーの順位を RRF（1 / (RRF_K + 順位) の和）でまとめて並べ直す。
# それより下の順位と、HOP2Q の採点し直し（RERANKER_NAME だけで行う）は変えない（batch040 で評価）
RERANK_ENSEMBLE = []
RERANK_ENSEMBLE_TOP = 20
# 同じ記事のチャンクを上位に入れる数の上限（None = 上限なし = 従来どおり）。リランク後の順で、同じ記事のチャンクが上限に達したら
# それ以降のその記事のチャンクを後ろへ回す（それぞれの相対順は保つ）。複数の記事を読む問いで、1 つの記事のチャンクが上位を埋めて
# 2 つ目の記事が押し出されるのを防ぐ。HOP2Q の 7〜10 位も、1〜6 位と合わせて同じ上限を守る（batch040 で評価）
MAX_CHUNKS_PER_ARTICLE = None     # run023 で 2（batch040: all_titles@5 0.640→0.789。本番 0.46844、run020 より −0.005）→ run024: None（run020 に戻す）
# 2 段階の検索（batch007 で評価中。既定は使わない）。リランク上位 HOP2_SOURCE_TOP 件の本文に現れる
# 記事タイトル（最長一致）を拾い、その記事の先頭チャンクを候補に足して、元の質問でリランクし直す。
# 「A の監督の出身地は？」のように、1 段目の資料に 2 段目の記事名が出てくる問いを狙う。リランカー必須
HOP2 = False                      # run021 で True（0.45349、横ばい）→ run022 は False
HOP2_SOURCE_TOP = 3               # タイトルを探す資料の数（リランク後の上位から）
HOP2_MAX_TITLES = 20              # 足す記事の上限
HOP2_MIN_TITLE_CHARS = 2          # これより短いタイトルは拾わない
HOP2_MAX_TITLE_CHARS = 40         # 本文を走査するときのタイトルの最大長
# LLM を使う 2 段階の検索（batch017 で評価中。既定は使わない）。1 段目のリランク上位 MULTIHOP_SOURCE_TOP 件と質問を
# Qwen3.5-0.8B（MULTIHOP_MODEL）に読ませて「次に調べる検索語」を書かせ、その語で検索 → 統合 →（質問 + 検索語で）リランクする。
# 生成モデルに渡す資料 = 1 段目の上位 CONTEXT_TOP_K - MULTIHOP_SLOTS 件 + 2 段目の上位 MULTIHOP_SLOTS 件（重複は除いて 1 段目の続きで埋める）。
# 「A の作者の出身地は？」のように、質問に 2 段目の記事名が出てこない問いを狙う。リランカー必須
MULTIHOP_LLM = False               # run022 で True（run020 の HOP2Q を LLM の検索語に置き換え。0.46179、−0.0116）→ run023: False（run020 の HOP2Q tail に戻す）
MULTIHOP_SOURCE_TOP = 3           # LLM に読ませる 1 段目の資料の数
MULTIHOP_SLOTS = 4                # run022: run020 の HOP2Q_SLOTS と同じ 4（7〜10 位）。 生成モデルに渡す資料のうち 2 段目に割り当てる数
MULTIHOP_MODEL = {"model": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17",
                  "max_model_len": 4096, "max_new_tokens": 64, "gpu_memory_utilization": 0.4}
# True: 検索語を thinking モードで考えてから書かせる（検索の段階の LLM。回答生成は配布コードのまま thinking なし）。
# 1 回目: 最大 MULTIHOP_THINK_TOKENS トークン考えさせる。2 回目: 考えた内容（</think> の前まで。終わらなければ上限まで）の
# 後ろに "</think>" を付けて閉じ、続けて {"query": ...} を JSON の形に制約して書かせる（1 回の生成を区切るだけで、候補を複数作って選ぶのではない）。
# batch035: 上限 1024・閉じる処理なしでは 161 問すべて考えが終わらず、検索語が空だった（0.8B は thinking でループしやすい = モデルカード）
MULTIHOP_THINK = False
MULTIHOP_THINK_TOKENS = 2048      # 1 回目（thinking）の上限
MULTIHOP_THINK_PRESENCE_PENALTY = 1.5   # モデルカードの thinking の推奨値。同じ考えの繰り返しを抑える
MULTIHOP_THINK_MAX_MODEL_LEN = 8192     # プロンプト（資料 3 件）+ thinking + 検索語が収まる長さ
# Qwen3.5-0.8B をリランカーとして使う（運営 Q&A 行 30 で許可）。最終の上位 QWEN_RERANK_TOP 件を 1 件ずつ読ませ、
# 「この資料に質問の答えが書かれているか」を「はい」「いいえ」の確率で判定させる。最も「はい」らしい資料を 1 位に上げる
# （1 位の資料より p(はい) が QWEN_RERANK_MARGIN 以上大きいときだけ。他の資料の並びは変えない）。
# 回答モデルは 1 位の資料しかほぼ読めない（JEMHopQA で正解が 1 位 0.70 / 2〜3 位 0.42 / 4〜10 位 0.13）ので、答えのある資料を 1 位に置く
# run027: 判定役を「はい / いいえ」に LoRA 学習した Qwen3.5-0.8B（judge_train q1-t1。学習 = syn s2 train の 1 段の問い 612 問。素の Qwen は batch035 で悪化）
QWEN_RERANK = False               # run027: False → True（0.47176、−0.012）→ run028: False に戻す
QWEN_RERANK_TOP = 10
QWEN_RERANK_MARGIN = 0.0
QWEN_RERANK_MODEL = {"model": "daisuke-hoshina/qwen3.5-0.8b-rag-judge", "revision": "baf3f2d579add856f12c32bed45203431d5aba24", "max_model_len": 4096, "gpu_memory_utilization": 0.4}   # 1 行（評価ノートの上書きは 1 行の代入だけ効く）。素の Qwen: "Qwen/Qwen3.5-0.8B" @ 2fc06364715b967f1860aea9cf38778875588b17
# True: 判定器 BRIDGE_ROUTER が 2 段とみた問い（BRIDGE をかける問い）には QWEN_RERANK をかけない（資料の並びはそのまま）。
# 判定役は 1 段の問いだけで学習したので、2 段の問いでは答えの資料（2 つ目の記事。問いの名前が出てこない）を 1 位から外す
# （batch058: JEMHopQA eval 半分で、1 位に答えがある 2 段の問い 14 → 6）。BRIDGE = True と BRIDGE_ROUTER が要る
QWEN_RERANK_SKIP_2HOP = False     # run027: 新設・True（既定 False = すべての問いにかける）→ run028: False に戻す
# 1 段目の最上位の資料を質問に足して、残りの候補を同じリランカーで採点し直す 2 段階の並べ替え（学習なし。既定は使わない）。
# 生成モデルに渡す資料 = 1 段目の上位 CONTEXT_TOP_K - HOP2Q_SLOTS 件 + 採点し直した上位 HOP2Q_SLOTS 件
# （最上位の資料と同じ記事のチャンクは除く。足りなければ 1 段目の続きで埋める）。
# 「A の監督の出身地は？」で、A の記事に書かれた監督の記事を、質問だけでなく A の記事の文面とあわせて探す。リランカー必須
HOP2Q = True                      # run017 で True・after_top1（0.39867、−0.045）→ run018 False → run020: True・tail → run021 / run022: False → run023 / run024: True・tail（run020 と同じ）→ run029: False（run008 の検索に戻す。回答モデル v1-fr1 を run008 と比べるため）→ run030: True・tail（run028 の検索に戻す）
HOP2Q_SOURCE_CHARS = 300          # 質問に足す最上位の資料の本文の長さ（先頭から）
HOP2Q_SLOTS = 4                   # 生成モデルに渡す資料のうち、採点し直した順で入れる数
HOP2Q_POSITION = "tail"           # 入れる位置。"tail": 10 件の後ろ（batch024）| "after_top1": 1 位の直後（2〜5 位）
# True: 採点し直す候補に、上位 HOP2_SOURCE_TOP 件の本文に記事名が出てくる記事（1 段目の候補に無いもの。拾い方は HOP2 と同じ
# hop2_titles）の先頭チャンクを足す。HOP2Q は 1 段目の候補（元の質問で集めた RERANK_CANDIDATES 件）の中しか採点し直せないので、
# 質問と言葉が重ならない 2 段目の記事（「長瀬智也の所属グループ」→ TOKIO）が候補に無いと 7〜10 位に入らない（batch039 で評価）
HOP2Q_LINK = False
# 2 段目の資料を 1 件だけ取ってきて BRIDGE_POSITION 位に置く（学習なし。既定は使わない。batch050 / 051 で評価）。リランカー必須。
# 最終の並びの上位 BRIDGE_SOURCE_TOP 件の本文に出てくる記事名（最長一致。拾い方は hop2_titles と同じ。質問に出てくる記事・1 位の資料の
# 記事そのもの・年や日付だけの記事名は除く。2 位以下の資料の記事・1 段目の候補にある記事は除かない）を、出てくる順に BRIDGE_SCAN_TITLES 記事まで集め、
# 各記事の先頭チャンクを「記事名 + 質問」で採点して上位 BRIDGE_MAX_TITLES 記事に絞る。その記事のチャンク（chunk_id の小さい順に
# BRIDGE_MAX_CHUNKS 件まで）を同じく「記事名 + 質問」で採点し、最も高い 1 件を BRIDGE_POSITION 位に入れる
# （10 件の中にあればそこへ移す。BRIDGE_POSITION 位より上にあれば動かさない。無ければ入れて最後の 1 件を外す）。
# 「西郷輝彦の長女の生年月日は？」で、上位の資料に出てくる「辺見えみり」の記事から、生年月日の載ったチャンクを取ってくる
BRIDGE = True                     # run026: False → True（判定器 r1 が 2 段と判定した問いだけ）→ run029: False（run008 の検索に戻す）→ run030: True（run028 の検索に戻す）
# run051: 3 → 5・30 → 50・5 → 8（案 2 = 2 つ目の記事の候補を広げる: 記事名を拾う資料（選ぶ役に見せる資料も）3 → 5 件・拾う記事 30 → 50・絞る記事 5 → 8。下の選ぶ役 b34w-t1 と組。確かめ = batch112・batch113）
BRIDGE_SOURCE_TOP = 5             # 記事名を探す資料の数（最終の並びの上位から）
BRIDGE_SCAN_TITLES = 50           # 先頭チャンクで採点する記事の数（本文に出てくる順。「日本」「歌手」など一般の語の記事も拾うため多めに）
BRIDGE_MAX_TITLES = 8             # チャンクを採点する記事の数（先頭チャンクの点の高い順）
# run050: 30 → 100（選んだ記事の先頭 100 チャンクまで採点して、置くチャンクを選ぶ。確かめ = batch108・batch111）
BRIDGE_MAX_CHUNKS = 100           # 1 記事から採点するチャンクの数（chunk_id の小さい順 = 記事の先頭から）
BRIDGE_POSITION = 2               # 入れる位置（1 始まり）
# 2 つ目の記事の選び方（batch054 で比べる）。"rerank": 絞った記事のチャンクを「記事名 + 質問」で採点し、最も高い 1 件（run026）。
# 2 つ目の記事のチャンクには 1 つ目の名前がまず出てこないので、問いの後半（オーナー・創業者など）に合う別の記事を選ぶことがある
# （batch053: JEMHopQA train 半分の 2 段 60 問中 14）。そこで 1 段目の資料に書かれたつながりで記事を選ぶ 2 案:
# "qwen": 素の Qwen3.5-0.8B（BRIDGE_QWEN_MODEL）に上位 BRIDGE_SOURCE_TOP 件の資料と質問を読ませ、絞った記事から次に調べる記事を
#   1 つ選ばせる（出力は絞った記事名のどれかに制約。Qwen の出力は記事を選ぶのにだけ使い、資料・質問には入れない）。
# "sentence": 上位 BRIDGE_SOURCE_TOP 件の資料で記事名が出てくる文を質問とリランカーで比べた点（文が複数あれば最大）と、
#   記事の先頭チャンクの点（1 回目の採点）の和が最も高い記事を選ぶ。
# "qwen" / "sentence" は、選んだ記事のチャンクのうち「記事名 + 質問」の点が最も高いものを置く（BRIDGE_CHUNK = "rerank" のとき）
# run034: "rerank" → "qwen"（選ぶ役は下の BRIDGE_QWEN_MODEL = 学習したもの。変えるのは 2 つ目の記事の選び方だけで、ほかは run032 と同じ）
# run035: "rerank" に戻した（run032 と同じ）→ run036: "qwen"（run034 = 最高の設定に戻す。コミット 8174814 と同じ）
BRIDGE_PICK = "qwen"
# B（2026-11-14）: 選ぶ役を JEMHopQA の 2 段の問い（手元評価の問いは除く）で学習したもの（bridge_data / bridge_train）に替えられる。
# 1 行（評価ノートの上書きは 1 行の代入だけ効く）
# run034: 素の Qwen/Qwen3.5-0.8B@2fc06364 → b2-t1 f893eba3（素の Qwen から、配布チャンクで機械的に作った 2 段の問い 1,021 例で学習。
# 検証 142 例で正しい記事を選んだ数 rerank 97 / 素の Qwen 117 / 学習後 140）。max_model_len などは同じ
# run035: 素の Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17 に戻した（run032 と同じ）→ run036: 学習した選ぶ役 f893eba3 に戻す（run034 と同じ）
# run040: → b3-t1 3200c314（BRIDGE_TOP1 = True の候補の形 = 絞った 5 記事 + 1 位の資料の記事 で、b2-t1 と同じ問い・同じ設定で学習し直したもの。
# 検証 151 例で rerank 102 / 素の Qwen 121 / 学習後 148。うち 1 位の資料の記事が正解の 9 例で 8、それ以外の 142 例で 140 = b2-t1 と同じ）
# run048: → b34-t1 1813098a（b3 の機械的な問い 1,114 例 + 書き手の問いの 843 例 b4 で学習し直した選ぶ役。変えるのは revision だけ（ほかの項目は同じ）。
#   学習後の検証で正解記事を選んだ数（いまの選ぶ役 3200c314 → 学習後）: b3 151 例 148 → 148・b4 86 例 79 → 84。検索のほかの値は最高の run043 と同じ。確かめは batch102・batch103）
# run051: → b34w-t1 67531783（広い形の候補で学習し直した選ぶ役）・max_model_len 4096 → 8192（広い形はプロンプトが長い。学習側の実測は中央値 1,660・最大 2,762 トークン。超える問いが 1 つでもあると vLLM が止まるので余裕を取る）。確かめ = batch112・batch113
BRIDGE_QWEN_MODEL = {"model": "daisuke-hoshina/qwen3.5-0.8b-rag-bridge", "revision": "67531783860acf1d90a2d64f7c9b2be6f6c7d4a3", "max_model_len": 8192, "max_new_tokens": 64, "gpu_memory_utilization": 0.4}
# 選んだ記事の中で置くチャンクの選び方（batch059 で比べる。記事の選び方 BRIDGE_PICK は変えない）。
# "rerank": 記事のチャンクを「記事名 + 質問」で採点し、最も高い 1 件（run026）。質問に 1 段目の名前が入るので
#   （「西郷輝彦の長女の生年月日は？」の西郷輝彦）、2 つ目の記事の中でも 1 段目の名前が出てくるチャンク（辺見えみりの記事の家族の段落）が
#   高くなり、問われた事実（生年月日）のチャンクが来ないことがある（batch053: 正しい記事を選んだ 22 問中 9 問は答えの無いチャンク）。
# "strip": チャンクだけ「記事名 + 質問から上位 BRIDGE_SOURCE_TOP 件の資料の記事名を除いた文」で採点し直す（例「辺見えみり の長女の生年月日は？」。
#   記事名は末尾の括弧を除いた形も除く。何も除けない・除くと何も残らない問いは "rerank" と同じチャンク）/
# "lead": 記事の先頭チャンク（生年月日・出身・所属などの概要が多い）を置く。"qwen" とは組み合わせない
# 2026-11-21: "strip" を "qwen" と組めるようにした。理由 = 書き手の 2 段の問い dev 278 問で、2 つ目の記事を正しく選んだ 213 問のうち 77 問は
#   置いたチャンクに答えが無い（74 問は同じ記事の別のチャンクにある。batch087）。既定は "rerank" のまま。"qwen" と組むときも、記事の絞り方・
#   選ぶ役に渡す候補とその順は "rerank" と同じで、選ぶ役が選んだ記事（読めない答えなら "rerank" の記事）のチャンクだけを strip の文で採点し直す
#   （BRIDGE_TOP1 で足した 1 位の資料の記事なら、いま 1 位にあるチャンクを除く）。BRIDGE_LEAD・PAIR とは組み合わせない（組んだ動きを確かめていない）
# run047: "rerank" → "strip"（2026-11-22。設定で変えるのはここだけ = 選ぶ役が選んだ 2 つ目の記事の中で 2 位に置くチャンクの決め方。回答モデルは最高の run043 の q2wr のまま。
#   確かめ（対照 = run043 そのもの r40_q2wr、候補 r40s_q2wr）: batch098 1 段 s2 622 問 score_contains −0.002 ± 0.004・書き手の 2 段 dev 278 問 +0.027 ± 0.010
#   （答え○ 213 → 221、根拠に正解のチャンクを選んだ問い 159 → 167）、batch099 JEMHopQA 161 問 全体 em 63 → 62
#   run043 のノート（コミット d92718f）に、strip を "qwen" と組めるようにした直し（コミット 57a354e）を足して作った。run046 の回答モデル q2rh は本番 −1 刻みで採らなかった）
# run048: "strip" → "rerank" に戻した（run043 と同じ）。run047（strip）は本番 0.67774（408 / 602、最高の run043 の 409 から −1 刻み）で採らない。
#   strip のコード（コミット 57a354e）は残してある（"rerank" のときの動きは run043 と同じ）
BRIDGE_CHUNK = "rerank"
# 選んだ記事の先頭チャンクも置くか（2026-11-17）。False: 置かない（run034 まで）/ True: 選んだチャンクを BRIDGE_POSITION 位に置いたあと、
# 同じ記事の先頭チャンクを次の位（BRIDGE_POSITION + 1 位）に置く。先頭チャンクが選んだチャンクそのものなら 1 件のまま。10 件の中にあればそこへ移す
# （BRIDGE_POSITION + 1 位より上にあれば動かさない）。無ければ入れて最後の 1 件を外す。
# ねらい: 正しい記事を選んでも、置くチャンクが答えのチャンクでないことがある（機械的な 2 段の問いで 127 / 1,021 = 12%。答えは先頭チャンクにある）。
# JEMHopQA train 半分では、答えの文字列があるのは最も高いチャンク 13 / 先頭チャンク 11（22 問中）で、最も高い方だけが当たる問いもあるので、入れ替えずに足す
# run038: False → True（変えるのはここだけ。ほかは run034 = 最高の設定と同じ）
# run039: True（新しい最高 run037 = 判定器なし と違うのはここだけ。全部の問いで、選んだ記事の先頭チャンクも 3 位に置く）= 0.60465（364 / 602、−2 刻み）で採らない
# run041: False に戻す（検索は最高の run037 と同じ）
BRIDGE_LEAD = False
# 1 位の資料の記事も 2 つ目の記事の候補に入れるか（B-2、2026-11-17）。False: 入れない（run039 まで。bridge_titles は 1 位の資料の記事を除く）/
# True: 絞った記事（BRIDGE_MAX_TITLES 件まで）の後ろに、1 位の資料の記事を足す。問いに名前が出てくる記事・年や日付だけの記事名は、ほかの候補と同じく足さない。
# その記事が選ばれたら、その記事のチャンクのうち、いま 1 位にあるチャンク以外で「記事名 + 質問」の点が最も高い 1 件を置く。
# ねらい: 2 つ目の記事の別のチャンクが 1 位に来ている問い（機械的な 2 段の問いで 95 / 1,170 = 8.1%。例: 『戦場にかける橋』の監督の生年 →
# 1 位がデヴィッド・リーンの別のチャンク）では、いまは正しい記事を選べない。候補の形が変わるので、この形で学習し直した選ぶ役（BRIDGE_QWEN_MODEL）と組で使う
# run040: False → True（B-2。最高の run037 と違うのは、ここと選ぶ役 BRIDGE_QWEN_MODEL の revision だけ）
BRIDGE_TOP1 = True
# 括弧付きの記事名も 2 つ目の記事の候補に拾うか（2026-11-22）。False: 拾わない（run049 まで。bridge_titles は本文に記事名と一字一句同じ形で
# 出てくる記事だけを拾う）/ True: bridge_titles の最長一致で、記事名そのものに加えて、記事名の末尾の括弧書き（全角・半角）を除いた名前
# （[step5.1] の TITLE_ALIASES）にも当て、当たったら、その名前の括弧付きの記事を記事名の順に BRIDGE_ALIAS_MAX 件まで候補に足す
# （括弧なしの同名の記事があれば、それも今までどおり入る）。質問に出てくる名前・1 位の資料の記事・すでに拾った記事・年や日付だけの名前は足さない。
# 1 つの名前から足すのは、その名前が最初に当たったときの 1 回だけ。足した記事も BRIDGE_SCAN_TITLES の数に数える。
# ねらい: 括弧付きの記事名（「鋼の錬金術師 (実写映画)」「明日があるさ (テレビドラマ)」「僕たちがやりました (曲)」など）は、本文には括弧なしの
# 名前でしか出てこないので、いまは候補に入らない。足した記事は今までの候補と同じく絞り込み（BRIDGE_MAX_TITLES）にかける。
# 絞り込みの採点・選ぶ役への入力の作り方は変えない。既定 False = 今と同じ動き（候補・記録・採点・表示・保存する設定）
BRIDGE_ALIAS = False
BRIDGE_ALIAS_MIN_CHARS = 3        # 括弧を除いた名前がこれより短い記事は足さない（「愛 (曲)」のような短い名前が本文のあちこちに当たって候補があふれるのを避ける）
BRIDGE_ALIAS_MAX = 5              # 1 つの名前から足す記事の上限（順は記事名の文字列の順）
# 問いに記事名が 2 つ出る はい・いいえ / 「どちら」の問いの扱い（N1、2026-11-19 合意）。False: 何もしない（run040 まで）/
# True: 問いの文から記事名を拾い（pair_scan）、記事名を除いた残りの文が「どちら」「どっち」を含むか、疑問詞が無く「か」で終わる（はい・いいえで答える）問いで、
# 上位 CONTEXT_TOP_K 件に同じ記事のチャンクがある名前が「A と B」「A は B より」の形で並ぶ（または、ちょうど 2 つ）とき、それぞれの記事のチャンクのうち
# 「記事名 + 質問」の点が最も高い 1 件ずつを、問いに出てくる順に 1 位と 2 位に置く。その問いには BRIDGE をかけない（2 つ目の記事のチャンクを足さない）。
# 当たらない問い（「何年」「誰」「どこ」などを問う問い・記事名が 2 つ無い問い）は 1 字も変わらない。
# ねらい: 比較・はい・いいえの問いは、要る 2 記事が 10 件にあっても上位にそろわず（上位 3 件にそろうのは 4 割）、回答モデルは 1 位の人か「はい」を答える。
# 検索だけ（batch060・068）・回答モデルだけ（run010・run025）は効かなかったので、この並びで学習した回答モデルと組で使う
# run055: False → True（PAIR だけを足す。2026-11-27）。batch122（人の評価の半分 161 問）で対照 r40pcw_q2wprd との差 = 比較 contains_yn +2・2 段 em ±0・全体 em +2
PAIR = True
# BRIDGE をかける問いを選ぶ判定器。None: 全部の問いにかける（batch050 / 051。1 段の問いで score_contains −0.010 ± 0.004）。
# "r1": repo の router.py で学習したロジスティック回帰（深層学習でない ML モデル。2026-11-12）。問いを検索と同じ Ruri
# （EMBED_CONFIGS["ruri"]。学習時の設定 = "embed" と同じであること）で埋め込み、点 = 埋め込み · w + b がしきい値以上の問いだけにかける。
# 学習: 2 段 = JEMHopQA の 2 段の問い 386 問（手元評価の eval 半分を除く）、1 段 = syn s2 の train 618・JSQuAD の train 1,000・NIILC 1,000 問。
# C = 0.01（交差検証）。w・b は標準化を係数に畳み込んだもの（w = float32 リトルエンディアン 768 個の base64）。
# しきい値 = 交差検証で、学習の 2 段の問いの 8 割を拾う値。手元評価: JEMHopQA eval 半分の 2 段を拾う割合 0.774、syn s2 の 1 段を誤って拾う割合 0.066
# "r2": 作り方は r1 と同じ（2026-11-16）。学習の例だけ足した: 2 段 = JEMHopQA 386 問 + chunks から機械的に作った 2 段の問い（syn_m2 の m2b・m2c）344 問、
# 1 段 = r1 の 3 種 + 同じ人物にその人自身の値を問う 1 段の問い（syn_m2 の m2r）600 問。C = 0.1（交差検証）。しきい値 = 交差検証で JEMHopQA の 2 段の 8 割を拾う値。
# 手元評価: JEMHopQA eval 半分の 2 段 0.774、syn s2 の 1 段の誤り 0.082、学習に使っていない機械的な 2 段 0.929（r1 0.778）、逆向きの 1 段の誤り 0.005（r1 0.662）
# run037: "r2" → None = 全部の問いに 2 つ目の記事を足す（変えるのはここだけ。ほかは run034 = 最高の設定と同じ。選ぶ役は学習した f893eba3 のまま）。
# ねらい: 判定器が 2 段と見ない問いの取りこぼし。手元では小さい（機械的な 2 段の見逃し 7%、JEMHopQA の拾わない 12 問は足しても変わらず）が、
# 本番の言い回しでの見逃しは手元のどの物差しでも測れない。損は 1 段の問いに出る（batch051: score_contains −0.010 ± 0.004）。
# 2026-11-17 ユーザーと合意: 課題文が質問を「複数記事を参照して回答可能」と説明しているので、この run に限り 1 段の確かめは記録だけにして本番で決める
# run038: "r2" に戻す（run034 と同じ。run037 の本番の点はまだ無いので、次の案は run034 から作る）
# run039: None（run037 = 0.60797 = 366 / 602、run034 より +45 刻みで採った。ここからは判定器なしが土台）
BRIDGE_ROUTER = None
BRIDGE_ROUTERS = {
    "r1": {
        "embed": {"model": "cl-nagoya/ruri-v3-310m", "revision": "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3",
                  "query_prefix": "検索クエリ: ", "pooling": "mean", "normalize": True, "max_length": 8192,
                  "trust_remote_code": False},
        "b": 2.9933612438843293,
        "threshold": 1.20559248200151,
        "w": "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",
    },
    "r2": {
        "embed": {"model": "cl-nagoya/ruri-v3-310m", "revision": "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3",
                  "query_prefix": "検索クエリ: ", "pooling": "mean", "normalize": True, "max_length": 8192,
                  "trust_remote_code": False},
        "b": 3.181293167563446,
        "threshold": 1.1879088077370188,
        "w": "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",
    },
}

# =====================================================================
# 5. データの取得元・結果の保存先と実行範囲
# =====================================================================
HF_REPO = "bumbuboon/llm-course-final-2026"   # データとインデックスを置いた Hugging Face のデータセット
HF_REVISION = "main"              # データセットのブランチ
LOCAL_DATA = "/content/rag_data"  # データとインデックスの取得先（Colab のローカルディスク）
DRIVE_ROOT = "/content/drive/MyDrive"
WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_work"       # 自分の作業フォルダ（Drive）
QUESTION_LIMIT = None             # 例: 10 にすると先頭10問だけ実行する（動作確認用）
# 配布データとインデックスの Drive 上の控え（2 回目以降は HF ではなくここからコピーする。中身は配布物そのまま）。
# None にすると毎回 HF から取得する
DATA_CACHE_DIR = WORK_DIR + "/rag_cache"

# =====================================================================
# ここから下は派生値。編集不要。
# =====================================================================
CHUNKS_DIR = LOCAL_DATA + "/data/chunks"
QUESTIONS_PATH = WORK_DIR + "/questions.json"
INDEX_ROOT = LOCAL_DATA + "/index"   # 配布済みインデックスの取得先
DENSE_NAMES = [name for name in RETRIEVERS if name != "bm25"]
RUN_DIR = WORK_DIR + "/" + RUN_ID
if USE_RERANKER and RERANKER_NAME not in RERANKER_CONFIGS:
    raise ValueError("RERANKER_NAME の %r の設定が RERANKER_CONFIGS にない" % RERANKER_NAME)
RERANKER = RERANKER_CONFIGS[RERANKER_NAME] if USE_RERANKER else None
if HOP2 and not USE_RERANKER:
    raise ValueError("HOP2 = True にはリランカーが要る（USE_RERANKER = True にすること）")
if MULTIHOP_LLM and (not USE_RERANKER or HOP2 or not 0 < MULTIHOP_SLOTS < CONTEXT_TOP_K):
    raise ValueError("MULTIHOP_LLM = True には USE_RERANKER = True・HOP2 = False・0 < MULTIHOP_SLOTS < CONTEXT_TOP_K が要る")
if QWEN_RERANK and not 0 < QWEN_RERANK_TOP <= CONTEXT_TOP_K:
    raise ValueError("QWEN_RERANK_TOP は 1 以上 CONTEXT_TOP_K 以下")
if QWEN_RERANK and QWEN_RERANK_SKIP_2HOP and not (BRIDGE and BRIDGE_ROUTER is not None):
    raise ValueError("QWEN_RERANK_SKIP_2HOP = True には BRIDGE = True と BRIDGE_ROUTER（2 段の問いを決める判定器）が要る")
if MULTIHOP_THINK and not MULTIHOP_LLM:
    raise ValueError("MULTIHOP_THINK = True には MULTIHOP_LLM = True が要る")
if MULTIHOP_THINK and MULTIHOP_THINK_TOKENS + MULTIHOP_MODEL["max_new_tokens"] + 2048 > MULTIHOP_THINK_MAX_MODEL_LEN:
    raise ValueError("MULTIHOP_THINK_MAX_MODEL_LEN が足りない（プロンプト 2048 + thinking + 検索語が収まる長さにする）")
if HOP2Q and HOP2Q_POSITION not in ("tail", "after_top1"):
    raise ValueError("HOP2Q_POSITION は \"tail\" か \"after_top1\"")
if HOP2Q and (not USE_RERANKER or HOP2 or MULTIHOP_LLM or not 0 < HOP2Q_SLOTS < CONTEXT_TOP_K):
    raise ValueError("HOP2Q = True には USE_RERANKER = True・HOP2 = False・MULTIHOP_LLM = False・0 < HOP2Q_SLOTS < CONTEXT_TOP_K が要る")
if HOP2Q_LINK and not HOP2Q:
    raise ValueError("HOP2Q_LINK = True には HOP2Q = True が要る")
if BRIDGE and (not USE_RERANKER or not 1 <= BRIDGE_POSITION <= CONTEXT_TOP_K
               or min(BRIDGE_SOURCE_TOP, BRIDGE_SCAN_TITLES, BRIDGE_MAX_TITLES, BRIDGE_MAX_CHUNKS) < 1):
    raise ValueError("BRIDGE = True には USE_RERANKER = True・1 <= BRIDGE_POSITION <= CONTEXT_TOP_K・ほかの BRIDGE_* は 1 以上が要る")
if BRIDGE_PICK not in ("rerank", "qwen", "sentence"):
    raise ValueError("BRIDGE_PICK は \"rerank\" / \"qwen\" / \"sentence\": %r" % BRIDGE_PICK)
if BRIDGE_CHUNK not in ("rerank", "strip", "lead"):
    raise ValueError("BRIDGE_CHUNK は \"rerank\" / \"strip\" / \"lead\": %r" % BRIDGE_CHUNK)
if BRIDGE and BRIDGE_PICK == "qwen" and BRIDGE_CHUNK == "lead":   # 2026-11-21: "strip" は組めるようにした
    raise ValueError("BRIDGE_PICK = \"qwen\" は BRIDGE_CHUNK = \"rerank\" / \"strip\" とだけ組み合わせる")
if BRIDGE and BRIDGE_CHUNK == "strip" and (BRIDGE_LEAD or PAIR):
    raise ValueError("BRIDGE_CHUNK = \"strip\" は BRIDGE_LEAD = False・PAIR = False とだけ組み合わせる（組んだ動きを確かめていない）")
if BRIDGE and BRIDGE_LEAD and BRIDGE_POSITION >= CONTEXT_TOP_K:
    raise ValueError("BRIDGE_LEAD = True は BRIDGE_POSITION + 1 位が CONTEXT_TOP_K 件の中にあること")
if BRIDGE and BRIDGE_TOP1 and BRIDGE_PICK != "qwen":
    raise ValueError("BRIDGE_TOP1 = True は BRIDGE_PICK = \"qwen\" とだけ組み合わせる（この形で学習し直した選ぶ役と組で使う）")
if BRIDGE_ALIAS and (not BRIDGE or min(BRIDGE_ALIAS_MIN_CHARS, BRIDGE_ALIAS_MAX) < 1):
    raise ValueError("BRIDGE_ALIAS = True には BRIDGE = True と、1 以上の BRIDGE_ALIAS_MIN_CHARS・BRIDGE_ALIAS_MAX が要る")
if BRIDGE and BRIDGE_ROUTER is not None:
    if BRIDGE_ROUTER not in BRIDGE_ROUTERS:
        raise ValueError("BRIDGE_ROUTER は None か BRIDGE_ROUTERS の名前: %r" % BRIDGE_ROUTER)
    _diff = {k: (v, EMBED_CONFIGS["ruri"].get(k)) for k, v in BRIDGE_ROUTERS[BRIDGE_ROUTER]["embed"].items()
             if EMBED_CONFIGS["ruri"].get(k) != v}
    if _diff:
        raise ValueError("判定器 %s を学習したときの Ruri の設定と EMBED_CONFIGS['ruri'] が違う（学習時, この実行）: %r"
                         % (BRIDGE_ROUTER, _diff))
if RERANK_ENSEMBLE and (not USE_RERANKER or RERANK_ENSEMBLE_TOP < 2 or len(set(RERANK_ENSEMBLE)) != len(RERANK_ENSEMBLE)
                        or any(n not in RERANKER_CONFIGS or n == RERANKER_NAME for n in RERANK_ENSEMBLE)):
    raise ValueError("RERANK_ENSEMBLE には USE_RERANKER = True と、RERANKER_NAME 以外の RERANKER_CONFIGS の名前（重複なし）が要る。"
                     "RERANK_ENSEMBLE_TOP は 2 以上")
if MAX_CHUNKS_PER_ARTICLE is not None and (type(MAX_CHUNKS_PER_ARTICLE) is not int or MAX_CHUNKS_PER_ARTICLE < 1):
    raise ValueError("MAX_CHUNKS_PER_ARTICLE は None か 1 以上の整数")

# RETRIEVERS の確認: 空・重複は禁止。埋め込み検索は、同じ名前の設定が3つの辞書にそろっている必要がある
if not RETRIEVERS:
    raise ValueError("RETRIEVERS が空である。使う検索を1つ以上指定すること")
_duplicates = sorted({name for name in RETRIEVERS if RETRIEVERS.count(name) > 1})
if _duplicates:
    raise ValueError("RETRIEVERS に同じ名前が重複している: %s" % _duplicates)
for name in RETRIEVERS:
    _tables = {"RETRIEVER_TOP_K": RETRIEVER_TOP_K} if name == "bm25" else {
        "EMB_INDICES": EMB_INDICES, "EMBED_CONFIGS": EMBED_CONFIGS, "RETRIEVER_TOP_K": RETRIEVER_TOP_K}
    _missing = [table for table, values in _tables.items() if name not in values]
    if _missing:
        raise ValueError("RETRIEVERS の %r の設定が %s にない。同じ名前で設定を加えること"
                         % (name, "・".join(_missing)))


print("RUN_ID     :", RUN_ID, "->", RUN_DIR)
print("RETRIEVERS :", RETRIEVERS, "/ FUSION:", FUSION if len(RETRIEVERS) > 1 else "なし")
print("TOP_K      :", {name: RETRIEVER_TOP_K[name] for name in RETRIEVERS})
print("BM25_INDEX :", BM25_INDEX if "bm25" in RETRIEVERS else "使わない")
print("EMB_INDICES:", {name: EMB_INDICES[name] for name in DENSE_NAMES})
print("RERANKER   :", "%s（%s）" % (RERANKER_NAME, RERANKER["model"]) if USE_RERANKER else "使わない")

# %% id="cell-7"
# [step1.2 env-check]
# ライブラリの版と GPU を確認する。想定と違う場合は警告を出す（結果は retrieval_config.json に記録する）
import importlib.metadata as _md
import platform
import torch

EXPECTED_VERSIONS = {"torch": "2.11.0", "vllm": "0.26.0"}

ENV = {"python": platform.python_version()}
for _pkg in ("torch", "transformers", "vllm", "sudachipy"):
    try:
        ENV[_pkg] = _md.version(_pkg)
    except _md.PackageNotFoundError:
        ENV[_pkg] = None
ENV["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
for _k, _v in ENV.items():
    print("  %-13s %s" % (_k, _v))
for _pkg, _want in EXPECTED_VERSIONS.items():
    if not (ENV.get(_pkg) or "").startswith(_want):
        print("[警告] %s の版が想定（%s）と違う: %s。ランタイムのバージョン 2026.07 を選び、[step0.1 setup-install] からやり直すこと"
              % (_pkg, _want, ENV.get(_pkg)))
if not ENV["gpu"]:
    # run033: 警告だけでなく止める。GPU なしでも動いてしまい、検索のリランクだけで丸 1 日かかる（run032 の 1 回目がこれで一晩無駄になった）。結果は変わらない
    raise RuntimeError("GPU が使えない。ランタイムのタイプで T4 GPU を選ぶこと（GPU なしのまま進むと [step6.1] が終わらない）")

# %% id="cell-8"
# [step1.3 storage]
# 1) 配布済みデータと選択した検索インデックスをReadトークンで取得する
# 2) Drive をマウントし、作業フォルダ（実行結果の保存先）を作る
import json, os, time
from huggingface_hub import snapshot_download, hf_hub_download


def write_json(path, value):
    # 一時ファイルに書いてから置き換える（途中で止まっても壊れたファイルを残さない）
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def get_secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except ImportError:
        value = os.environ.get(name)   # Colab 以外の環境
    except Exception:
        value = None
    if value is None:
        raise RuntimeError("Colab のシークレットに %s がない。左の鍵アイコンから追加し、"
                           "「ノートブックからのアクセス」を有効にすること" % name)
    return value


HF_READ_TOKEN = get_secret("HF_READ_TOKEN")
os.environ["HF_TOKEN"] = HF_READ_TOKEN   # モデルの取得にも使う（トークンなしだと遅く、警告も出る）
# 選択した検索のインデックスのフォルダ名
SELECTED_INDEXES = ([BM25_INDEX] if "bm25" in RETRIEVERS else []) + [EMB_INDICES[name] for name in DENSE_NAMES]

try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except ImportError:
    print("[storage] Colab 以外の環境である。DRIVE_ROOT 以下をそのまま使う")
os.makedirs(WORK_DIR, exist_ok=True)

import fnmatch, shutil

# 取得の単位: 本文データ一式と、選んだインデックスのフォルダごと
FETCH_UNITS = {"data": ["data/chunks/chunks-*.jsonl", "data/ATTRIBUTION.jsonl", "data/LICENSE.md", "index/chunk_offsets.npy"]}
FETCH_UNITS.update({"index-" + folder: ["index/%s/*" % folder] for folder in SELECTED_INDEXES})


def unit_files(root, patterns):
    # root の下で patterns に合うファイルの {相対パス: バイト数}
    out = {}
    for dirpath, _, names in os.walk(root):
        if "/.cache" in dirpath + "/":
            continue
        for name in names:
            rel = os.path.relpath(os.path.join(dirpath, name), root)
            if any(fnmatch.fnmatch(rel, p) for p in patterns):
                out[rel] = os.path.getsize(os.path.join(root, rel))
    return out


def copy_files(src_root, dst_root, files):
    for rel in files:
        os.makedirs(os.path.dirname(os.path.join(dst_root, rel)), exist_ok=True)
        shutil.copyfile(os.path.join(src_root, rel), os.path.join(dst_root, rel))


def fetch_unit(unit, patterns):
    # ローカルにそろっていれば何もしない → Drive の控えがあればコピー → なければ HF から取得して控えを作る
    local_mark = os.path.join(LOCAL_DATA, ".fetched", unit + ".json")
    if os.path.isfile(local_mark):
        return "ローカルにある"
    cache_mark = os.path.join(DATA_CACHE_DIR, ".complete", unit + ".json") if DATA_CACHE_DIR else None
    if cache_mark and os.path.isfile(cache_mark):
        with open(cache_mark) as f:
            files = json.load(f)["files"]
        copy_files(DATA_CACHE_DIR, LOCAL_DATA, files)
        got = unit_files(LOCAL_DATA, patterns)
        if all(got.get(rel) == size for rel, size in files.items()):
            write_json(local_mark, {"files": files, "source": "drive"})
            return "Drive からコピー（%d ファイル）" % len(files)
        print("[storage] %s: Drive の控えの大きさが合わない。HF から取り直す" % unit)
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=LOCAL_DATA,
                      allow_patterns=patterns, token=HF_READ_TOKEN)
    files = unit_files(LOCAL_DATA, patterns)
    if not files:
        raise FileNotFoundError("%s: HF から取得したファイルが無い（%s）" % (unit, patterns))
    os.makedirs(os.path.dirname(local_mark), exist_ok=True)
    write_json(local_mark, {"files": files, "source": "hf"})
    if cache_mark:
        copy_files(LOCAL_DATA, DATA_CACHE_DIR, files)
        os.makedirs(os.path.dirname(cache_mark), exist_ok=True)
        write_json(cache_mark, {"files": files, "hf_repo": HF_REPO, "hf_revision": HF_REVISION})  # 最後に書く = 控えが完成した印
        return "HF から取得して Drive に控えた（%d ファイル）" % len(files)
    return "HF から取得（%d ファイル）" % len(files)


t0 = time.time()
for _unit, _patterns in FETCH_UNITS.items():
    _t = time.time()
    print("[storage] %s: %s（%.0f s）" % (_unit, fetch_unit(_unit, _patterns), time.time() - _t), flush=True)
print("[storage] 取得した（%.0f s）" % (time.time() - t0))

# 選択したインデックスがそろっていて、作成が完了しているか確認する
INDEX_CONFIGS = {}
for folder in SELECTED_INDEXES:
    cfg_path = os.path.join(INDEX_ROOT, folder, "index_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError("index/%s/index_config.json がない。BM25_INDEX・EMB_INDICES を確認すること" % folder)
    with open(cfg_path) as f:
        INDEX_CONFIGS[folder] = json.load(f)
    if INDEX_CONFIGS[folder].get("status") != "complete":
        raise RuntimeError("index/%s は作成が完了していない（status=%s）" % (folder, INDEX_CONFIGS[folder].get("status")))
    print("[storage] index/%s: type=%s status=complete" % (folder, INDEX_CONFIGS[folder].get("type")))


# %% [markdown] id="cell-9"
# ## Step 2: データの読み込み
#
# 質問と、チャンクの位置の表（`chunk_offsets.npy`）を読み込む。`QUESTION_LIMIT` を指定した場合は、先頭の質問だけを実行対象（`TARGET_QUESTIONS`）にする。`get_chunks(chunk_ids)` で、指定した chunk_id のチャンクをローカルディスクのファイルから取り出せる。

# %% id="lbP5QmUYRmQ_"
# [step2.1 data]
import numpy as np


_questions_missing = not os.path.isfile(QUESTIONS_PATH)
_questions_source = QUESTIONS_PATH
if _questions_missing:
    _questions_source = hf_hub_download(
        repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
        filename="data/questions.json", token=HF_READ_TOKEN)
with open(_questions_source, encoding="utf-8") as f:
    questions = json.load(f)
if _questions_missing:
    write_json(QUESTIONS_PATH, questions)
    print("[data] Hugging Face から質問を取得して保存した:", QUESTIONS_PATH)
else:
    print("[data] Drive の質問ファイルを使う:", QUESTIONS_PATH)

TARGET_QUESTIONS = questions[:QUESTION_LIMIT]   # 実行対象の質問（QUESTION_LIMIT で先頭だけに絞れる）

CHUNK_FILES = sorted(f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl"))


OFFSETS_PATH = os.path.join(INDEX_ROOT, "chunk_offsets.npy")
CHUNK_OFFSETS = np.load(OFFSETS_PATH)
N_CHUNKS = len(CHUNK_OFFSETS)
_handles = {}


def get_chunks(chunk_ids):
    out = []
    for cid in chunk_ids:
        file_no, offset, length = CHUNK_OFFSETS[int(cid)]
        name = CHUNK_FILES[int(file_no)]
        if name not in _handles:
            _handles[name] = open(os.path.join(CHUNKS_DIR, name), "rb")
        fh = _handles[name]
        fh.seek(int(offset))
        out.append(json.loads(fh.read(int(length))))
    return out


print("[data] 質問 %d（実行対象 %d）/ チャンク %d（%d ファイル）"
      % (len(questions), len(TARGET_QUESTIONS), N_CHUNKS, len(CHUNK_FILES)))


# %% [markdown] id="cell-11"
# ## Step 3: 配布済みインデックスの読み込み
#
# ### 3.1 BM25
#
# 配布済みの転置インデックスを読み込む。`BM25_K1`・`BM25_B` は、読み込み時に各語の重みへ反映する。`RETRIEVERS` に `bm25` がなければ読み込まない。

# %% id="cell-12"
# [step3.1 bm25]

_SUDACHI = None


def sudachi_tokenize(text):
    # SplitMode C で分割して辞書形にする。空白と補助記号（句読点など）は除く
    global _SUDACHI
    from sudachipy import Dictionary, Tokenizer
    if _SUDACHI is None:
        _SUDACHI = Dictionary().create()
    return [m.dictionary_form() for m in _SUDACHI.tokenize(text, Tokenizer.SplitMode.C)
            if m.part_of_speech()[0] not in {"空白", "補助記号"}]


class BM25:
    def __init__(self, path, k1=BM25_K1, b=BM25_B):
        z = np.load(os.path.join(path, "bm25_tf.npz"))
        self.indptr, self.indices = z["indptr"], z["indices"]
        tf = z["data"].astype(np.float32)
        doclen = np.load(os.path.join(path, "bm25_doclen.npy")).astype(np.float32)
        with open(os.path.join(path, "bm25_vocab.txt")) as f:
            self.vocab = {t: i for i, t in enumerate(f.read().split("\n")[:-1])}
        n = len(doclen)
        df = np.diff(self.indptr)
        idf = np.maximum(np.log((n - df + 0.5) / (df + 0.5)), 1e-6).astype(np.float32)
        norm = k1 * (1 - b + b * doclen / doclen.mean())
        term = np.repeat(np.arange(len(df), dtype=np.int32), df)   # 各要素がどの語か
        self.weights = idf[term] * tf * (k1 + 1) / (tf + norm[self.indices])
        self.n = n

    def search(self, query, k=BM25_TOP_K):
        # 戻り値: [(chunk_id, スコア), ...] をスコアの高い順に
        terms = {self.vocab[t] for t in sudachi_tokenize(query) if t in self.vocab}
        if not terms:
            return []
        scores = np.zeros(self.n, dtype=np.float32)
        for j in terms:
            s, e = self.indptr[j], self.indptr[j + 1]
            scores[self.indices[s:e]] += self.weights[s:e]
        k = min(k, int((scores > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        return [(int(d), float(scores[d])) for d in sorted(top.tolist(), key=lambda d: (-scores[d], d))]


bm25 = None
if "bm25" in RETRIEVERS:
    t0 = time.time()
    bm25 = BM25(os.path.join(INDEX_ROOT, BM25_INDEX))
    print("[bm25] %s: %dチャンク / %d語（%.0f s）" % (BM25_INDEX, bm25.n, len(bm25.vocab), time.time() - t0))
else:
    print("[bm25] 使わない（RETRIEVERS に bm25 がない）")

# %% [markdown] id="cell-13"
# ### 3.2 選択した埋め込みモデルの設定を照合する
#
# Ruri は平均、BGE-M3 は CLS、Qwen は最後の有効トークンでプーリングする。
# 質問の埋め込みには設定セルの `EMBED_CONFIGS` を使い、各インデックスの設定 JSON（`index_config.json`）と項目ごとに照合する。
# 文書ベクトル作成時と違う項目は `[警告]`、質問側だけの項目（`query_prefix`・`max_length`）の変更は `[変更]` として表示する。

# %% id="cell-14"
# [step3.2 embedding]
import gc


def pick_device():
    if DEVICE != "auto":
        return DEVICE
    return "cuda" if torch.cuda.is_available() else "cpu"


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Encoder:
    def __init__(self, spec):
        from transformers import AutoModel, AutoTokenizer
        self.spec, self.prefix, self.device = spec, spec["query_prefix"], pick_device()
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        kw = dict(revision=spec["revision"], trust_remote_code=spec["trust_remote_code"])
        self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], **kw)
        self.tokenizer.padding_side = "right"  # CLS/mean/lastすべてで文書作成時の方式と揃える
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("padding 用のトークンがない")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(spec["model"], dtype=dtype, attn_implementation="sdpa", **kw).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, texts, batch_size=EMBED_BATCH_SIZE):
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [self.prefix + t for t in texts[i:i + batch_size]]
            tok = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=self.spec["max_length"], return_tensors="pt").to(self.device)
            hidden = self.model(**tok).last_hidden_state
            mask = tok["attention_mask"]
            if self.spec["pooling"] == "mean":
                m = mask.unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * m).sum(1) / m.sum(1).clamp_min(1)
            elif self.spec["pooling"] == "cls":
                vec = hidden[:, 0]
            else:   # "last"（Qwen）: 右詰めのpaddingなので、最後の有効トークンは有効トークン数 - 1 の位置
                last = mask.sum(1) - 1
                if (last < 0).any():
                    raise ValueError("有効トークンがない入力がある")
                vec = hidden[torch.arange(len(batch), device=hidden.device), last]
            vec = vec.float()
            if self.spec["normalize"]:
                vec = torch.nn.functional.normalize(vec, p=2, dim=1)
            out.append(vec.cpu().numpy())
        return np.concatenate(out)


QUERY_ONLY_KEYS = {"query_prefix", "max_length"}   # 文書ベクトルと揃えなくてよい項目

# 選択した全モデルについて、EMBED_CONFIGS とインデックス作成時の設定を照合する。実際のモデル読み込みは次の検索セル。
DENSE_INDEXES = {}
for name in DENSE_NAMES:
    folder = os.path.join(INDEX_ROOT, EMB_INDICES[name])
    spec, built = EMBED_CONFIGS[name], INDEX_CONFIGS[EMB_INDICES[name]]["embed"]   # [step1.3 storage] で読み込み済み
    if spec["pooling"] not in ("mean", "cls", "last"):
        raise ValueError('EMBED_CONFIGS["%s"]["pooling"] は "mean" | "cls" | "last" のいずれかにすること: %r'
                         % (name, spec["pooling"]))
    DENSE_INDEXES[name] = {"folder": folder, "embed": spec, "index_embed": built}
    print("[embedding]", name, folder, spec["model"], spec["pooling"])
    for key in spec:
        if spec[key] == built.get(key):
            continue
        if key in QUERY_ONLY_KEYS:
            print("  [変更] %s: 質問側の %s を変えている（インデックス %r / この実行 %r）" % (name, key, built.get(key), spec[key]))
        else:
            print("  [警告] %s: %s が文書ベクトル作成時と違う（インデックス %r / この実行 %r）。検索精度が大きく下がる"
                  % (name, key, built.get(key), spec[key]))


# %% [markdown] id="cell-17"
# ## Step 4: 埋め込み検索とリランカーの準備
#
# 実行対象の質問を各モデルで埋め込み、文書ベクトルをシャード単位で検索して上位候補を保持する。
# モデル間でベクトルは混ぜず、各モデルの検索順位は Step 5 で定義する `fuse` で統合する。
# リランカーを使う設定なら、続くセルでリランカーを読み込む。

# %% id="cell-18"
# [step4.1 dense-search]
import re


def document_shards(folder):
    # 数字部分で並べるだけ。配列は検索時に各ファイルを1回ずつ読み込む。
    found = []
    for name in os.listdir(folder):
        match = re.fullmatch(r"emb_(\d+)\.npy", name)
        if match:
            found.append((int(match.group(1)), name))
    return [name for _, name in sorted(found)]


def search_dense_index(name, queries):
    # 検索モデルは1つずつ、文書ベクトルは1シャードずつ読み込む。
    if not queries:
        return {}
    entry = DENSE_INDEXES[name]
    folder, spec = entry["folder"], entry["embed"]
    files = document_shards(folder)
    device = pick_device()
    k = min(RETRIEVER_TOP_K[name], N_CHUNKS)
    encoder = q_gpu = block = sim = best_scores = best_ids = None
    try:
        encoder = Encoder(spec)
        q_array = encoder.encode(queries)
        # 質問ベクトルを作った後はモデルを解放し、文書検索のメモリを空ける。
        del encoder
        free_gpu()
        q_gpu = torch.from_numpy(q_array).to(device)
        best_scores = torch.full((len(queries), k), -torch.inf, device=device)
        best_ids = torch.full((len(queries), k), -1, device=device, dtype=torch.long)
        offset = 0
        for file in files:
            arr = np.load(os.path.join(folder, file), allow_pickle=False)
            block = torch.from_numpy(arr).to(device, dtype=torch.float32)
            for start in range(0, len(queries), DENSE_QUERY_BATCH_SIZE):
                stop = min(start + DENSE_QUERY_BATCH_SIZE, len(queries))
                sim = q_gpu[start:stop] @ block.T
                vals, ids = torch.topk(sim, min(k, len(arr)), dim=1)
                ids += offset
                candidates = torch.cat((best_scores[start:stop], vals), dim=1)
                candidate_ids = torch.cat((best_ids[start:stop], ids), dim=1)
                selected, order = torch.topk(candidates, k, dim=1)
                best_scores[start:stop] = selected
                best_ids[start:stop] = candidate_ids.gather(1, order)
                del sim, vals, ids, candidates, candidate_ids, selected, order
            offset += len(arr)
            del arr, block
        ids_list = best_ids.cpu().tolist()
        scores_list = best_scores.cpu().tolist()
        return {query: list(zip(ids_list[i], scores_list[i])) for i, query in enumerate(queries)}
    finally:
        encoder = q_gpu = block = sim = best_scores = best_ids = None
        free_gpu()


# 実行対象の質問だけ検索し、上位k件の結果を保持する。
# 同じ質問文は一度だけ処理する。
_query_texts = list(dict.fromkeys(q["question"] for q in TARGET_QUESTIONS))
DENSE_RESULTS = {}
for name in DENSE_NAMES:
    t0 = time.time()
    DENSE_RESULTS[name] = search_dense_index(name, _query_texts)
    print("[dense]", name, len(_query_texts), "問 / top %d / %.0f s" % (RETRIEVER_TOP_K[name], time.time() - t0))


# %% id="cell-19"
# [step4.2 reranker]
class Reranker:
    # Qwen3-Reranker の公式の書式。質問と文書を渡し、次の語が "yes" になる確率をスコアにする
    QWEN3_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
                    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, spec):
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
        self.spec, self.device = spec, pick_device()
        self.fp32 = self.device == "cpu"
        dtype = torch.float32 if self.fp32 else torch.float16
        if spec["kind"] == "qwen3":
            self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"], padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(
                spec["model"], revision=spec["revision"], dtype=dtype).to(self.device).eval()
            self.no_yes = [self.tokenizer.convert_tokens_to_ids(t) for t in ("no", "yes")]
            self.prefix = self.tokenizer.encode(self.QWEN3_PREFIX, add_special_tokens=False)
            self.suffix = self.tokenizer.encode(self.QWEN3_SUFFIX, add_special_tokens=False)
        elif spec["kind"] == "cross_encoder":
            self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
            self.model = AutoModelForSequenceClassification.from_pretrained(
                spec["model"], revision=spec["revision"], dtype=dtype).to(self.device).eval()
        else:
            raise ValueError("RERANKER の kind が不明である: %r" % spec["kind"])

    def _tokenize(self, query, batch):
        queries = query if isinstance(query, list) else [query] * len(batch)   # score_pairs は組ごとの質問のリストを渡す
        if self.spec["kind"] == "qwen3":
            texts = ["<Instruct>: %s\n<Query>: %s\n<Document>: %s" % (self.spec["instruction"], q, p)
                     for q, p in zip(queries, batch)]
            enc = self.tokenizer(texts, padding=False, truncation="longest_first", return_attention_mask=False,
                                 max_length=self.spec["max_length"] - len(self.prefix) - len(self.suffix))
            enc["input_ids"] = [self.prefix + ids + self.suffix for ids in enc["input_ids"]]
            return self.tokenizer.pad(enc, padding=True, return_tensors="pt").to(self.device)
        return self.tokenizer(queries, batch, padding=True, truncation=True,
                              max_length=self.spec["max_length"], return_tensors="pt").to(self.device)

    def _forward(self, tok):
        if self.spec["kind"] == "qwen3":
            # 最後の位置の "no" と "yes" の logits だけを使う（全位置の語彙 logits は計算しない）
            logits = self.model(**tok, logits_to_keep=1).logits[:, -1, self.no_yes].float()
            return logits, torch.softmax(logits, dim=1)[:, 1]
        logits = self.model(**tok).logits.float()
        return logits, logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]

    @torch.inference_mode()
    def score(self, query, passages):
        scores = []
        for i in range(0, len(passages), self.spec["batch_size"]):
            tok = self._tokenize(query, passages[i:i + self.spec["batch_size"]])
            logits, col = self._forward(tok)
            if not torch.isfinite(logits).all() and not self.fp32:
                # float16 で NaN / inf が出たときだけ float32 で計算し直す
                self.model.float()
                self.fp32 = True
                logits, col = self._forward(tok)
            scores.extend(col.cpu().tolist())
        return scores

    @torch.inference_mode()
    def score_pairs(self, pairs):
        # (質問, 文書) の組ごとに採点する。質問が組ごとに違うとき（BRIDGE の「記事名 + 質問」）に使う。計算は score と同じ
        scores = []
        for i in range(0, len(pairs), self.spec["batch_size"]):
            batch = pairs[i:i + self.spec["batch_size"]]
            tok = self._tokenize([q for q, _ in batch], [p for _, p in batch])
            logits, col = self._forward(tok)
            if not torch.isfinite(logits).all() and not self.fp32:
                self.model.float()
                self.fp32 = True
                logits, col = self._forward(tok)
            scores.extend(col.cpu().tolist())
        return scores


reranker = Reranker(RERANKER) if USE_RERANKER else None
print("[reranker]", "%s（%s）" % (RERANKER_NAME, RERANKER["model"]) if USE_RERANKER else "使わない")
# RERANK_ENSEMBLE の追加のリランカー（[step6.1] の検索が終わったら外す）
ensemble_rerankers = {name: Reranker(RERANKER_CONFIGS[name]) for name in RERANK_ENSEMBLE} if USE_RERANKER else {}
if ensemble_rerankers:
    print("[reranker] 組み合わせ: %s の上位 %d 件を %s でも採点する" % (RERANKER_NAME, RERANK_ENSEMBLE_TOP, "・".join(ensemble_rerankers)))

# %% [markdown] id="cell-20"
# ## Step 5: 検索・統合・リランクの定義
#
# **検索**（`retrieve`）: 1問ごとに次の順で処理し、生成モデルに渡す資料の dict のリストを返す。
#
# 1. **各検索**: `RETRIEVERS` に入っている検索を実行する。どの検索も `[(chunk_id, スコア), ...]` をスコアの高い順に返す
#    - `bm25`（`bm25.search`）: 上位 `BM25_TOP_K` 件
#    - `ruri` / `bge` / `qwen`: Step 4 で事前に検索した上位 `RURI_TOP_K` / `BGE_TOP_K` / `QWEN_TOP_K` 件を使う
# 2. **統合**（`fuse`）: 検索が1つだけならその結果をそのまま使う。2つ以上なら `FUSION` の方法でまとめ、上位 `FUSED_TOP_K` 件を残す。ベースラインは RRF（`score = Σ 1 / (RRF_K + 順位)`）
# 3. **リランク**: リランカーを使う場合は、統合結果の上位 `RERANK_CANDIDATES` 件について質問と `タイトル\n本文` の関連度を計算して並べ替え、上位 `CONTEXT_TOP_K` 件を残す。使わない場合は、統合結果の上位 `CONTEXT_TOP_K` 件をそのまま使う
#
# 検索を足すときは、同じ形の戻り値を返す関数を書いて `SEARCHERS` に登録する。統合方法を足すときは、`FUSIONS` に関数を登録して `FUSION` で名前を指定する。各検索のスコアも渡しているので、順位ではなくスコアを使う方法も書ける。
#
# `retrieve()` の戻り値は、最終順位順の `[{"chunk_id": ..., "title": ..., "text": ...}, ...]` である。リランカーの有無にかかわらず同じ形になる。

# %% id="cell-21"
# [step5.1 pipeline]

SEARCHERS = {}
if "bm25" in RETRIEVERS:
    SEARCHERS["bm25"] = lambda query: bm25.search(query)
for name in DENSE_NAMES:
    SEARCHERS[name] = DENSE_RESULTS[name].__getitem__


def rrf(results, k=RRF_K):
    # results: {検索名: [(chunk_id, スコア), ...]}。順位だけを使う
    scores = {}
    for ranked in results.values():
        for rank, (cid, _) in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


# 統合方法の一覧。FUSION で名前を指定する。戻り値は chunk_id のリスト（関連が高い順）
FUSIONS = {
    "rrf": rrf,
}


def fuse(results):
    if len(results) == 1:   # 検索が1つなら統合しない
        ranked = [cid for cid, _ in next(iter(results.values()))]
    else:
        ranked = FUSIONS[FUSION](results)
    return ranked[:FUSED_TOP_K]


def build_title_lead():
    # 記事タイトル → その記事の先頭チャンク（同じタイトルで chunk_id が最小のもの）
    lead = {}
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                if c["title"] not in lead or c["chunk_id"] < lead[c["title"]]:
                    lead[c["title"]] = c["chunk_id"]
    return lead


def build_title_chunks():
    # 記事タイトル → その記事のチャンクの chunk_id（小さい順。先頭が build_title_lead の先頭チャンク）
    chunks = {}
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                chunks.setdefault(c["title"], []).append(c["chunk_id"])
    for ids in chunks.values():
        ids.sort()
    return chunks


if (BRIDGE or PAIR) and "TITLE_CHUNKS" not in globals():   # 一度だけ作る（同じランタイムで再実行するときは使い回す）
    _t0 = time.time()
    TITLE_CHUNKS = build_title_chunks()
    print("[bridge] 記事タイトル %d 件のチャンクの表を作った（%.0f 秒）" % (len(TITLE_CHUNKS), time.time() - _t0))
if (HOP2 or HOP2Q_LINK) and "TITLE_LEAD" not in globals():   # 一度だけ作る（同じランタイムで再実行するときは使い回す）
    _t0 = time.time()
    TITLE_LEAD = ({t: ids[0] for t, ids in TITLE_CHUNKS.items()} if "TITLE_CHUNKS" in globals()
                  else build_title_lead())
    print("[hop2] 記事タイトル %d 件の先頭チャンクの表を作った（%.0f 秒）" % (len(TITLE_LEAD), time.time() - _t0))


def hop2_titles(query, contexts):
    # 上位の資料の本文から記事タイトルを最長一致で拾う。質問に出てくるもの・すでに候補にある記事は除く
    pool_titles = {c["title"] for c in contexts}
    found = []
    for c in contexts[:HOP2_SOURCE_TOP]:
        text, i = c["text"], 0
        while i < len(text):
            for n in range(min(HOP2_MAX_TITLE_CHARS, len(text) - i), HOP2_MIN_TITLE_CHARS - 1, -1):
                if text[i:i + n] in TITLE_LEAD:
                    break
            else:
                i += 1
                continue
            title = text[i:i + n]
            i += n
            if title in pool_titles or title in query or title in found:
                continue
            found.append(title)
            if len(found) >= HOP2_MAX_TITLES:
                return found
    return found


HOP2Q_LINK_LOG = {}   # HOP2Q_LINK: 質問 → 足した記事名と、7〜10 位に入った記事名（評価ノートが集計に使う。提出物には使わない）
BRIDGE_LOG = {}       # BRIDGE: 質問 → 拾った記事名・絞った記事名・選んだチャンク（評価ノートが集計に使う。提出物には使わない）
BRIDGE_PENDING = {}   # BRIDGE_PICK == "qwen": 質問 → Qwen に選ばせる前の並び・記事ごとの最も高いチャンク・候補の順
# 年・年代・世紀・月日・元号だけの記事名（「1947年」「2月5日」「昭和」）。本文に多く出てきて、2 段目の記事にはならないので拾わない
BRIDGE_SKIP_TITLE = re.compile(r"[0-9]+(年|年代|世紀|月|日|月[0-9]+日)?|(明治|大正|昭和|平成|令和)([0-9]+|元)?年?")


def build_title_aliases():
    # BRIDGE_ALIAS: 末尾の括弧書きを除いた名前 → 括弧付きの記事名のリスト（記事名の文字列の順）。括弧の形は全角・半角の末尾の括弧書き
    # （dpo_train の cite_core・syn_q2 の core_title と同じ正規表現）。除くと空になるもの・BRIDGE_ALIAS_MIN_CHARS 字より短いもの・
    # 年や日付だけのもの（BRIDGE_SKIP_TITLE に全体で当たる）は入れない
    out = {}
    for t in TITLE_CHUNKS:
        s = re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", t)
        if s == t:   # 末尾に括弧書きが無い記事
            continue
        s = s.strip()
        if s and len(s) >= BRIDGE_ALIAS_MIN_CHARS and not BRIDGE_SKIP_TITLE.fullmatch(s):
            out.setdefault(s, []).append(t)
    return {s: sorted(ts) for s, ts in out.items()}


TITLE_ALIASES = {}   # BRIDGE_ALIAS: 括弧を除いた名前 → 括弧付きの記事名。False のときは空のまま（bridge_titles も使わない）
if BRIDGE and BRIDGE_ALIAS:   # 中身が BRIDGE_ALIAS_MIN_CHARS で変わるので、このセルを実行するたびに作り直す（記事名だけを見るので速い）
    _t0 = time.time()
    TITLE_ALIASES = build_title_aliases()
    print("[bridge] 括弧付きの記事名の表を作った: 括弧を除いた名前 %d・記事 %d（%.1f 秒）"
          % (len(TITLE_ALIASES), sum(len(ts) for ts in TITLE_ALIASES.values()), time.time() - _t0))


def bridge_titles(query, top, added=None):
    # 上位の資料の本文から記事タイトルを最長一致で拾う（hop2_titles と同じ拾い方）。質問に出てくるもの・1 位の資料の記事そのもの・
    # 年や日付だけのものは除く。2 位以下の資料の記事や 1 段目の候補に入っている記事は除かない
    # （2 つ目の記事は来ているが、問われた事実のチャンクが来ていない問いも拾う）。
    # BRIDGE_ALIAS: 最長一致を「記事名そのもの」か「TITLE_ALIASES のキー（括弧を除いた名前）」の長い方で取る。当たった文字列が
    # 記事名なら今までどおり。キーなら、その括弧付きの記事を記事名の順に BRIDGE_ALIAS_MAX 件まで足す（キーが質問に出てくるとき・
    # 1 位の資料の記事・すでに拾った記事は足さない。1 つのキーから足すのは最初に当たったときだけ）。足した記事名は added にも入れる。
    # BRIDGE_ALIAS = False なら aliases は空で、今までと同じ
    aliases = TITLE_ALIASES if BRIDGE_ALIAS else {}
    skip = {top[0]["title"]} if top else set()
    found, expanded = [], set()
    for c in top:
        text, i = c["text"], 0
        while i < len(text):
            for n in range(min(HOP2_MAX_TITLE_CHARS, len(text) - i), HOP2_MIN_TITLE_CHARS - 1, -1):
                if text[i:i + n] in TITLE_CHUNKS or text[i:i + n] in aliases:
                    break
            else:
                i += 1
                continue
            title = text[i:i + n]
            i += n
            if title in TITLE_CHUNKS and not (title in skip or title in query or title in found
                                              or BRIDGE_SKIP_TITLE.fullmatch(title)):
                found.append(title)
                if len(found) >= BRIDGE_SCAN_TITLES:
                    return found
            if title in aliases and title not in expanded and title not in query:
                expanded.add(title)
                n_add = 0
                for t in aliases[title]:
                    if n_add >= BRIDGE_ALIAS_MAX:
                        break
                    if t in skip or t in found:
                        continue
                    found.append(t)
                    n_add += 1
                    if added is not None:
                        added.append(t)
                    if len(found) >= BRIDGE_SCAN_TITLES:
                        return found
    return found


def bridge_top1_title(query, contexts):
    # BRIDGE_TOP1: 候補に足す 1 位の資料の記事（足さないときは None）。質問に出てくるもの・年や日付だけのものは、bridge_titles と同じく足さない
    if not BRIDGE_TOP1 or not contexts:
        return None
    title = contexts[0]["title"]
    return None if title in query or BRIDGE_SKIP_TITLE.fullmatch(title) else title


def bridge_place(query, contexts):
    # 2 段目の資料を 1 件選び、BRIDGE_POSITION 位に置く。contexts は最終の並び（CONTEXT_TOP_K 件まで）
    alias = [] if BRIDGE_ALIAS else None   # BRIDGE_ALIAS: 括弧付きの記事として足した記事名（記録だけ）
    titles = bridge_titles(query, contexts[:BRIDGE_SOURCE_TOP], alias)
    top1 = bridge_top1_title(query, contexts)
    log = {"candidates": titles, "shortlist": [], "picked_title": None, "picked_chunk": None, "was_in_top": None}
    if BRIDGE_ALIAS:   # False のときの記録は今までと同じ形
        log["alias"] = alias
    BRIDGE_LOG[query] = log
    if not titles and top1 is None:
        return contexts
    # 1 回目: 各記事の先頭チャンクを「記事名 + 質問」で採点し、記事を絞る
    leads = get_chunks([TITLE_CHUNKS[t][0] for t in titles])
    s1 = reranker.score_pairs([(t + " " + query, c["title"] + "\n" + c["text"]) for t, c in zip(titles, leads)]) if titles else []
    short = sorted(range(len(titles)), key=lambda j: (-s1[j], j))[:BRIDGE_MAX_TITLES]
    log["shortlist"] = [titles[j] for j in short]
    # 2 回目: 絞った記事のチャンクを同じく採点し、記事ごとに最も高い 1 件を残す
    pool = [(titles[j], cid) for j in short for cid in TITLE_CHUNKS[titles[j]][:BRIDGE_MAX_CHUNKS]]
    if top1 is not None:   # 1 位の資料の記事も採点する。いま 1 位にあるチャンクは除く（置いても並びが変わらないため）
        pool += [(top1, cid) for cid in TITLE_CHUNKS[top1][:BRIDGE_MAX_CHUNKS] if cid != contexts[0]["chunk_id"]]
        if pool and pool[-1][0] == top1:   # 1 位のチャンクのほかにチャンクがある記事だけ、候補の最後に足す
            log["shortlist"].append(top1)
            log["top1_title"] = top1
    if not pool:
        return contexts
    chunks = get_chunks([cid for _, cid in pool])
    s2 = reranker.score_pairs([(t + " " + query, c["title"] + "\n" + c["text"]) for (t, _), c in zip(pool, chunks)])
    best = {}   # 記事名 → ((−点, chunk_id), チャンク)
    for (t, _), c, s in zip(pool, chunks, s2):
        key = (-s, c["chunk_id"])
        if t not in best or key < best[t][0]:
            best[t] = (key, c)
    log["rerank_title"] = min(best, key=lambda t: best[t][0])   # "rerank" が選ぶ記事（どの選び方でも残す）
    if BRIDGE_PICK == "rerank":   # 最も高いチャンク（run026）
        title = log["rerank_title"]
    elif BRIDGE_PICK == "sentence":
        lead = {titles[j]: float(s1[j]) for j in short}
        sent = bridge_sentence_scores(query, contexts[:BRIDGE_SOURCE_TOP], log["shortlist"])
        title = max(log["shortlist"], key=lambda t: (sent[t] + lead[t], -log["shortlist"].index(t)))
        log["sentence_scores"] = sent
    else:   # "qwen": [step6.1] で全部の問いをまとめて Qwen に選ばせる（bridge_qwen_pick）。ここでは置かない
        # 候補の順 = 絞った記事を本文に出てくる順に。BRIDGE_TOP1 で足した 1 位の資料の記事は最後
        BRIDGE_PENDING[query] = {"contexts": contexts, "best": best,
                                 "order": [t for t in titles if t in best] + ([top1] if top1 in best else [])}
        return contexts
    return bridge_insert(query, contexts, bridge_chunk(query, contexts, title, best[title][1]))


def bridge_strip_query(query, top):
    # 質問から上位の資料の記事名（1 段目の名前）を除く。末尾の括弧（曖昧さ回避）を除いた形も除く。長い名前から順に除く
    names = set()
    for c in top:
        names |= {c["title"], re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", c["title"])}
    out = query
    for n in sorted(names, key=lambda n: (-len(n), n)):
        if len(n) >= HOP2_MIN_TITLE_CHARS:
            out = out.replace(n, " ")
    return re.sub(r"\s+", " ", out).strip()


def bridge_chunk(query, contexts, title, pick):
    # BRIDGE_CHUNK: 選んだ記事 title の中で置くチャンク。pick = 「記事名 + 質問」の点が最も高いチャンク（"rerank" = run026）
    log = BRIDGE_LOG[query]
    log["rerank_chunk"] = pick["chunk_id"]   # "rerank" なら置くチャンク（どのチャンクの選び方でも残す）
    if BRIDGE_CHUNK == "lead":
        return get_chunks([TITLE_CHUNKS[title][0]])[0]
    if BRIDGE_CHUNK == "strip":
        q2 = bridge_strip_query(query, contexts[:BRIDGE_SOURCE_TOP])
        log["strip_query"] = q2
        if q2 == query or len(re.sub(r"\W", "", q2)) < 2:   # 何も除けない・何も残らない
            return pick
        # BRIDGE_TOP1 で足した 1 位の資料の記事なら、いま 1 位にあるチャンクを除く（bridge_place が採点した範囲と同じ。2026-11-21、"qwen" と組むとき）
        skip = contexts[0]["chunk_id"] if title == log.get("top1_title") else None
        chunks = get_chunks([cid for cid in TITLE_CHUNKS[title][:BRIDGE_MAX_CHUNKS] if cid != skip])
        s = reranker.score_pairs([(title + " " + q2, c["title"] + "\n" + c["text"]) for c in chunks])
        return min(zip(s, chunks), key=lambda x: (-x[0], x[1]["chunk_id"]))[1]
    return pick


def bridge_put(contexts, chunk, pos):
    # chunk を pos（0 始まり）に置く。返すのは（並び, 元の順位。1 始まり、10 件に無ければ 0）
    ids = [c["chunk_id"] for c in contexts]
    if chunk["chunk_id"] in ids:
        at = ids.index(chunk["chunk_id"])
        if at <= pos:   # すでにその位以上にある
            return contexts, at + 1
        rest = contexts[:at] + contexts[at + 1:]
        return rest[:pos] + [chunk] + rest[pos:], at + 1
    return (contexts[:pos] + [chunk] + contexts[pos:])[:CONTEXT_TOP_K], 0


def bridge_insert(query, contexts, pick):
    # 選んだチャンク pick を BRIDGE_POSITION 位に置く。BRIDGE_LEAD なら、同じ記事の先頭チャンクも次の位に置く
    log = BRIDGE_LOG[query]
    log["picked_title"], log["picked_chunk"] = pick["title"], pick["chunk_id"]
    out, log["was_in_top"] = bridge_put(contexts, pick, BRIDGE_POSITION - 1)
    if BRIDGE_LEAD:
        lead = get_chunks([TITLE_CHUNKS[pick["title"]][0]])[0]
        log["lead_chunk"] = lead["chunk_id"]
        if lead["chunk_id"] != pick["chunk_id"]:   # 選んだチャンクが先頭チャンクなら足さない
            out, log["lead_was_in_top"] = bridge_put(out, lead, BRIDGE_POSITION)
    return out


def bridge_mention_sentences(text, title):
    # 本文で title が出てくる文（「。」か改行で区切る。記事名の中の「。」では切らない）。重なりは除く
    out, i = [], text.find(title)
    while i >= 0:
        a = max(text.rfind("。", 0, i), text.rfind("\n", 0, i)) + 1
        ends = [j for j in (text.find("。", i + len(title)), text.find("\n", i + len(title))) if j >= 0]
        out.append(text[a:min(ends) + 1 if ends else len(text)].strip())
        i = text.find(title, i + len(title))
    return list(dict.fromkeys(s for s in out if s))


def bridge_sentence_scores(query, top, titles):
    # BRIDGE_PICK == "sentence": 記事名ごとに、上位の資料でその名前が出てくる文を「資料の記事名 + 文」として質問と比べた点の最大
    # （出てこなければ -1e9。拾った記事名は上位の資料の本文から取っているので、ふつうは出てくる）
    pairs, owner = [], []
    for t in titles:
        for c in top:
            for s in bridge_mention_sentences(c["text"], t):
                pairs.append((query, c["title"] + "\n" + s))
                owner.append(t)
    out = {t: -1e9 for t in titles}
    for t, s in zip(owner, reranker.score_pairs(pairs) if pairs else []):
        out[t] = max(out[t], float(s))
    return out


def bridge_qwen_prompt(question, contexts, titles):
    docs = "\n\n".join("[%d] %s\n%s" % (i + 1, c["title"], c["text"]) for i, c in enumerate(contexts))
    return ("次の質問に答えるには、資料に出てくる人物・作品・組織・地名などのうち 1 つについて、さらに調べる必要があります。"
            "資料を読んで、答えにたどり着くために次に調べるものを、候補から 1 つ選んでください。\n"
            'JSONだけを返してください。形式: {"title":"候補の名前"}\n\n'
            "資料:\n" + docs + "\n\n質問: " + question + "\n\n候補: " + " / ".join(titles))


def bridge_qwen_pick(items):
    # BRIDGE_PICK == "qwen": retrieve() が残した問い（BRIDGE_PENDING）で、Qwen3.5-0.8B（vLLM）に次に調べる記事を
    # 候補（絞った記事。本文に出てくる順）から選ばせ、その記事の最も高いチャンクを置く。読めない答えは "rerank" の記事にする。
    # BRIDGE_CHUNK = "strip" なら、置くチャンクは選んだ記事の中で bridge_chunk() が選び直す（2026-11-21）
    pend = [(i, BRIDGE_PENDING[it["question"]]) for i, it in enumerate(items) if it["question"] in BRIDGE_PENDING]
    if not pend:
        return items
    import contextlib, importlib
    try:   # [step7.2] と同じ Colab 向けの回避策
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    t0 = time.time()
    spec = BRIDGE_QWEN_MODEL
    free_gpu()
    llm = LLM(model=spec["model"], revision=spec["revision"], dtype="float16", max_model_len=spec["max_model_len"],
              gpu_memory_utilization=spec["gpu_memory_utilization"], enforce_eager=True, seed=42,
              limit_mm_per_prompt={"image": 0, "video": 0})
    try:
        params = [SamplingParams(max_tokens=spec["max_new_tokens"], temperature=0.0, seed=42,
                                 structured_outputs=StructuredOutputsParams(json={
                                     "type": "object", "properties": {"title": {"enum": p["order"]}},
                                     "required": ["title"], "additionalProperties": False}))
                  for _, p in pend]
        conversations = [[{"role": "user", "content": bridge_qwen_prompt(items[i]["question"], p["contexts"][:BRIDGE_SOURCE_TOP],
                                                                         p["order"])}] for i, p in pend]
        outs = llm.chat(conversations, params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception as e:   # 版によって無い場合は del と gc に任せる
            print("[bridge] shutdown:", repr(e))
        del llm
        free_gpu()
    out, n_bad = list(items), 0
    for (i, p), o in zip(pend, outs):
        q = items[i]["question"]
        try:
            t = json.loads(o.outputs[0].text).get("title")
        except (json.JSONDecodeError, AttributeError):
            t = None   # max_new_tokens で切れた等
        BRIDGE_LOG[q]["qwen_title"] = t if t in p["best"] else None
        if t not in p["best"]:
            n_bad += 1
            t = BRIDGE_LOG[q]["rerank_title"]
        if BRIDGE_CHUNK == "strip":   # "rerank" なら置くチャンクは BRIDGE_LOG の rerank_chunk、strip の文は strip_query に残る
            ctx = bridge_insert(q, p["contexts"], bridge_chunk(q, p["contexts"], t, p["best"][t][1]))
        else:
            ctx = bridge_insert(q, p["contexts"], p["best"][t][1])
        out[i] = dict(items[i], contexts=[{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx])
    if BRIDGE_ROUTER is None and not PAIR:
        print("[bridge] Qwen が記事を選んだ: %d 問（読めない答え %d、%.0f s）" % (len(pend), n_bad, time.time() - t0))
    else:   # run034: 判定器を使うときは、選ばせた問いの数を出さない（本番の問いのうち 2 段とみた割合を数えないため。QWEN_RERANK_SKIP_2HOP と同じ扱い）。PAIR も同じ（PAIR が当たった問いの数が引き算で分かるため）
        print("[bridge] Qwen が記事を選んだ（読めない答え %d、%.0f s）" % (n_bad, time.time() - t0))
    return out


def bridge_router_scores(questions):
    # 判定器 BRIDGE_ROUTER の点（問いの Ruri の埋め込み · w + b）。埋め込みは検索と同じ Encoder・設定（[step1.1] で学習時と同じことを確かめた）
    import base64
    spec = BRIDGE_ROUTERS[BRIDGE_ROUTER]
    w = np.frombuffer(base64.b64decode(spec["w"]), dtype="<f4").astype(np.float64)
    enc = Encoder(EMBED_CONFIGS["ruri"])
    try:
        vecs = enc.encode(list(questions)).astype(np.float64)
    finally:
        del enc
        free_gpu()
    if vecs.shape[1] != len(w):
        raise ValueError("判定器の重みの数 %d と埋め込みの次元 %d が違う" % (len(w), vecs.shape[1]))
    return {q: float(s) for q, s in zip(questions, vecs @ w + spec["b"])}


# BRIDGE_ROUTER: 質問 → 判定器の点（評価ノートが照合に使う。提出物には使わない）。
# 本番の問いのうち何問にかけたかは表示も保存もしない（本番の問いの種類の割合を数えないため）
BRIDGE_ROUTER_SCORES = {}
if BRIDGE and BRIDGE_ROUTER is not None:
    _t0 = time.time()
    BRIDGE_ROUTER_SCORES = bridge_router_scores(sorted({q["question"] for q in TARGET_QUESTIONS}))
    print("[bridge] 判定器 %s の点を出した（%.0f 秒）" % (BRIDGE_ROUTER, time.time() - _t0))


def bridge_wanted(query):
    # BRIDGE をこの問いにかけるか。BRIDGE_ROUTER が None なら全部の問いにかける
    if BRIDGE_ROUTER is None:
        return True
    if query not in BRIDGE_ROUTER_SCORES:   # TARGET_QUESTIONS 以外の問い（評価ノートの診断など）
        BRIDGE_ROUTER_SCORES.update(bridge_router_scores([query]))
    return BRIDGE_ROUTER_SCORES[query] >= BRIDGE_ROUTERS[BRIDGE_ROUTER]["threshold"]


def ensemble_order(query, contexts, order):
    # RERANK_ENSEMBLE: 上位 RERANK_ENSEMBLE_TOP 件を追加のリランカーでも採点し、各リランカーの順位を RRF でまとめて並べ直す
    head = order[:RERANK_ENSEMBLE_TOP]
    texts = [contexts[i]["title"] + "\n" + contexts[i]["text"] for i in head]
    fused_rr = {i: 1.0 / (RRF_K + r) for r, i in enumerate(head, 1)}   # RERANKER_NAME の順位
    for extra_reranker in ensemble_rerankers.values():
        s = extra_reranker.score(query, texts)
        ranked = sorted(range(len(head)), key=lambda j, s=s: (-s[j], contexts[head[j]]["chunk_id"]))
        for r, j in enumerate(ranked, 1):
            fused_rr[head[j]] += 1.0 / (RRF_K + r)
    return sorted(head, key=lambda i: (-fused_rr[i], contexts[i]["chunk_id"])) + order[len(head):]


def cap_per_article(order, contexts):
    # MAX_CHUNKS_PER_ARTICLE: 上から順に、同じ記事のチャンクが上限に達したらそれ以降のその記事のチャンクを後ろへ回す（相対順は保つ）
    count, head, tail = {}, [], []
    for i in order:
        title = contexts[i]["title"]
        if count.get(title, 0) < MAX_CHUNKS_PER_ARTICLE:
            count[title] = count.get(title, 0) + 1
            head.append(i)
        else:
            tail.append(i)
    return head + tail


# PAIR: 質問 → 問いの形・拾った記事名・置いたチャンク（評価ノートが集計に使う。提出物には使わない。当たった問いの数は表示も保存もしない）
PAIR_LOG = {}
PAIR_WHICH = re.compile(r"どちら|どっち")
PAIR_WH = re.compile(r"何|なに|誰|だれ|どこ|いつ|いくつ|いくら|どの|どれ|どんな|どう|なぜ|どなた")
PAIR_YN_END = re.compile(r"か[\s?？。]*$")
# 「A と B」の A と B の間（閉じかっこ・つなぐ語・開きかっこ）
PAIR_JOIN = re.compile(r"[\s」』）)]*(?:と|や|、|,|および|及び|または|又は)[\s、]*[「『（(]*")
# 「A は B より」の A と B の間、B の直後
PAIR_THAN_HEAD = re.compile(r"[\s」』）)]*(?:は|が|のほうが|の方が)[\s、]*[「『（(]*")
PAIR_THAN_TAIL = re.compile(r"[\s」』）)]*より")


def build_pair_core():
    # 末尾のかっこ（曖昧さ回避）を除いた名前 → 記事名。その名前になる記事が 1 つだけで、その名前そのものの記事が無いものだけ
    core = {}
    for t in TITLE_CHUNKS:
        s = re.sub(r"\s*[（(][^（）()]*[)）]\s*$", "", t)
        if s and s != t:
            core.setdefault(s, []).append(t)
    return {s: ts[0] for s, ts in core.items() if len(ts) == 1 and s not in TITLE_CHUNKS}


if PAIR and "PAIR_CORE" not in globals():   # 一度だけ作る
    PAIR_CORE = build_pair_core()


def pair_scan(query):
    # 問いの文から記事名を最長一致で拾う（bridge_titles と同じ拾い方を問いの文にかける。末尾のかっこを除いた名前でも引く）。
    # 返すのは [(記事名, 始まり, 終わり)]（出てくる順。同じ記事は最初の 1 つ）と、記事名を除いた残りの文
    spans, rest, i = [], [], 0
    while i < len(query):
        for n in range(min(HOP2_MAX_TITLE_CHARS, len(query) - i), HOP2_MIN_TITLE_CHARS - 1, -1):
            s = query[i:i + n]
            t = s if s in TITLE_CHUNKS else PAIR_CORE.get(s)
            if t is not None:
                break
        else:
            rest.append(query[i])
            i += 1
            continue
        if BRIDGE_SKIP_TITLE.fullmatch(s):   # 年や日付だけの名前は記事名とみない（文に残す）
            rest.append(s)
        elif all(t != u for u, _, _ in spans):
            spans.append((t, i, i + n))
        i += n
    return spans, "".join(rest)


def pair_kind(rest):
    # 問いの形（記事名を除いた残りの文で見る）。"which": 「どちら」「どっち」/ "yn": 疑問詞が無く「か」で終わる（はい・いいえで答える）/ None: それ以外
    if PAIR_WHICH.search(rest):
        return "which"
    if not PAIR_WH.search(rest) and PAIR_YN_END.search(rest):
        return "yn"
    return None


def pair_pick(query, spans, top_titles):
    # 置く 2 記事。上位の資料に同じ記事のチャンクがある名前だけ残す（「日本」「俳優」のような一般の語の記事を除く）。
    # 「A と B」「A は B より」の形で並ぶ 2 つがあればそれ、無ければ残った名前がちょうど 2 つのときだけ。決まらなければ None
    kept = [x for x in spans if x[0] in top_titles]
    for (t1, _, b1), (t2, a2, b2) in zip(kept, kept[1:]):
        between = query[b1:a2]
        if PAIR_JOIN.fullmatch(between) or (PAIR_THAN_HEAD.fullmatch(between) and PAIR_THAN_TAIL.match(query, b2)):
            return [t1, t2]
    return [t for t, _, _ in kept] if len(kept) == 2 else None


def pair_place(query, contexts):
    # PAIR: 当たった問いは、2 記事のチャンクを 1 位と 2 位に置いた並びを返す。当たらない問いは None（呼び出し側は今までどおり進む）。
    # contexts は最終の並び（CONTEXT_TOP_K 件まで、BRIDGE の前）
    spans, rest = pair_scan(query)
    kind = pair_kind(rest)
    log = {"kind": kind, "scanned": [t for t, _, _ in spans], "titles": None, "chunks": None}
    PAIR_LOG[query] = log
    if kind is None or len(spans) < 2:
        return None
    titles = pair_pick(query, spans, {c["title"] for c in contexts})
    if titles is None:
        return None
    pool = [(t, cid) for t in titles for cid in TITLE_CHUNKS[t][:BRIDGE_MAX_CHUNKS]]
    chunks = get_chunks([cid for _, cid in pool])
    scores = reranker.score_pairs([(t + " " + query, c["title"] + "\n" + c["text"]) for (t, _), c in zip(pool, chunks)])
    best = {}   # 記事名 → ((−点, chunk_id), チャンク)
    for (t, _), c, x in zip(pool, chunks, scores):
        key = (-x, c["chunk_id"])
        if t not in best or key < best[t][0]:
            best[t] = (key, c)
    head = [best[t][1] for t in titles]   # 問いに出てくる順
    ids = {c["chunk_id"] for c in head}
    log["titles"], log["chunks"] = titles, [c["chunk_id"] for c in head]
    return (head + [c for c in contexts if c["chunk_id"] not in ids])[:CONTEXT_TOP_K]


def retrieve(query):
    # 検索側の出口は、最終順位順のchunk_id・title・textを持つdictのリスト。
    fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
    candidate_ids = fused[:RERANK_CANDIDATES] if reranker is not None else fused[:CONTEXT_TOP_K]
    contexts = get_chunks(candidate_ids)
    if reranker is not None and contexts:
        scores = reranker.score(query, [c["title"] + "\n" + c["text"] for c in contexts])
        if HOP2:
            # 1 段目の順位で上位の資料からタイトルを拾い、足した記事も元の質問で採点して全体を並べ直す
            ranked = [contexts[i] for i in sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))]
            extra = get_chunks([TITLE_LEAD[t] for t in hop2_titles(query, ranked)])
            if extra:
                scores = scores + reranker.score(query, [c["title"] + "\n" + c["text"] for c in extra])
                contexts = contexts + extra
        order = sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))
        if RERANK_PRIOR_WEIGHT:
            # contexts は統合結果の順（HOP2 で足した記事はその後ろ）なので、添字 + 1 が統合順位
            rr_rank = {i: r for r, i in enumerate(order, 1)}
            mixed = [1.0 / (RRF_K + rr_rank[i]) + RERANK_PRIOR_WEIGHT / (RRF_K + i + 1) for i in range(len(contexts))]
            order = sorted(range(len(contexts)), key=lambda i: (-mixed[i], contexts[i]["chunk_id"]))
        if ensemble_rerankers and order:
            order = ensemble_order(query, contexts, order)
        if MAX_CHUNKS_PER_ARTICLE:
            order = cap_per_article(order, contexts)
        if HOP2Q and order:
            # 最上位の資料の記事名と本文の先頭を質問に足し、1 段目で残らなかった候補（同じ記事は除く）を採点し直す
            top = contexts[order[0]]
            keep = order[:CONTEXT_TOP_K - HOP2Q_SLOTS]
            if HOP2Q_LINK:
                # 上位の資料の本文に名前が出てくる記事（1 段目の候補に無いもの）の先頭チャンクを、採点し直す候補の後ろに足す
                n_pool = len(contexts)
                linked = get_chunks([TITLE_LEAD[t] for t in hop2_titles(query, [contexts[i] for i in order])])
                contexts = contexts + linked
                order = order + list(range(n_pool, len(contexts)))
            rest = [i for i in order[len(keep):] if contexts[i]["title"] != top["title"]]
            if rest:
                query2 = query + "\n" + top["title"] + "\n" + top["text"][:HOP2Q_SOURCE_CHARS]
                scores2 = reranker.score(query2, [contexts[i]["title"] + "\n" + contexts[i]["text"] for i in rest])
                extra = sorted(range(len(rest)), key=lambda j: (-scores2[j], contexts[rest[j]]["chunk_id"]))
                if MAX_CHUNKS_PER_ARTICLE:   # 1〜6 位と合わせて、同じ記事のチャンクが上限を超えないものだけを上から選ぶ
                    count, picked = {}, []
                    for i in keep:
                        count[contexts[i]["title"]] = count.get(contexts[i]["title"], 0) + 1
                    for j in extra:
                        title = contexts[rest[j]]["title"]
                        if count.get(title, 0) < MAX_CHUNKS_PER_ARTICLE and len(picked) < HOP2Q_SLOTS:
                            count[title] = count.get(title, 0) + 1
                            picked.append(j)
                    extra = picked
                extra = [rest[j] for j in extra[:HOP2Q_SLOTS]]
                if HOP2Q_LINK:
                    HOP2Q_LINK_LOG[query] = {"linked": [c["title"] for c in linked],
                                             "picked": [contexts[i]["title"] for i in extra if i >= n_pool]}
                if HOP2Q_POSITION == "after_top1":   # 1 位の直後に入れ、1 段目の 2 位以下は後ろへ
                    order = keep[:1] + extra + keep[1:] + [i for i in order[len(keep):] if i not in extra]
                else:
                    order = keep + extra + [i for i in order[len(keep):] if i not in extra]
                if MAX_CHUNKS_PER_ARTICLE:   # 2 段目で枠が埋まらなかったとき、上限を超える同じ記事のチャンクで埋めない（選んだものの位置は変わらない）
                    order = cap_per_article(order, contexts)
        contexts = [contexts[i] for i in order[:CONTEXT_TOP_K]]
        paired = pair_place(query, contexts) if PAIR and contexts else None
        if paired is not None:   # PAIR が当たった問いには BRIDGE をかけない
            contexts = paired
        elif BRIDGE and contexts and bridge_wanted(query):
            contexts = bridge_place(query, contexts)
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]


def multihop_prompt(question, contexts):
    docs = "\n\n".join("[%d] %s\n%s" % (i + 1, c["title"], c["text"]) for i, c in enumerate(contexts))
    return ("次の質問に答えるには、資料に書かれていない別の事柄を調べる必要があるかもしれません。"
            "資料を読んで、次に検索すべき語句を短く書いてください。資料に出てくる人物・作品・地名などの名前と、"
            "質問で問われている事柄を組み合わせてください（例: 「夏目漱石 出身地」）。\n"
            'JSONだけを返してください。形式: {"query":"検索語句"}\n\n'
            "資料:\n" + docs + "\n\n質問: " + question)


def multihop_think_prompt(question, contexts):
    docs = "\n\n".join("[%d] %s\n%s" % (i + 1, c["title"], c["text"]) for i, c in enumerate(contexts))
    return ("次の質問に答えるには、2 つの事柄を順に調べる必要があるかもしれません。"
            "まず資料を読んで、答えに至る途中の人物・作品・組織・地名などの名前を特定してください。"
            "次に、その名前と質問で問われている事柄を組み合わせて、次に検索すべき語句を短く作ってください（例: 「渋沢栄一 出身地」）。"
            "途中の名前が資料に無ければ、質問の中心となる名前と問われている事柄で作ってください。\n"
            '最後に JSON だけを書いてください。形式: {"query":"検索語句"}\n\n'
            "資料:\n" + docs + "\n\n質問: " + question)


def make_hop_queries(items):
    # 1 段目の資料と質問から、2 段目の検索語を Qwen3.5-0.8B（vLLM）で書かせる。使い終わったら GPU から外す
    import contextlib, importlib
    try:   # [step7.2] と同じ Colab 向けの回避策
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    spec = MULTIHOP_MODEL
    free_gpu()
    max_len = MULTIHOP_THINK_MAX_MODEL_LEN if MULTIHOP_THINK else spec["max_model_len"]
    llm = LLM(model=spec["model"], revision=spec["revision"], dtype="float16", max_model_len=max_len,
              gpu_memory_utilization=spec["gpu_memory_utilization"], enforce_eager=True, seed=42,
              limit_mm_per_prompt={"image": 0, "video": 0})
    try:
        schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
                  "additionalProperties": False}
        json_params = SamplingParams(max_tokens=spec["max_new_tokens"], temperature=0.0, seed=42,
                                     structured_outputs=StructuredOutputsParams(json=schema))
        make_prompt = multihop_think_prompt if MULTIHOP_THINK else multihop_prompt
        conversations = [[{"role": "user", "content": make_prompt(it["question"], it["contexts"][:MULTIHOP_SOURCE_TOP])}]
                         for it in items]
        if MULTIHOP_THINK:
            # 1 回目: thinking。モデルカードの thinking の推奨値（temperature 0.6 / top_p 0.95 / top_k 20）。seed を固定するので再実行しても同じ
            think_params = SamplingParams(max_tokens=MULTIHOP_THINK_TOKENS, temperature=0.6, top_p=0.95, top_k=20,
                                          presence_penalty=MULTIHOP_THINK_PRESENCE_PENALTY, seed=42)
            firsts = llm.chat(conversations, think_params, use_tqdm=False, chat_template_kwargs={"enable_thinking": True})
            tok = llm.get_tokenizer()
            end_id = tok.convert_tokens_to_ids("</think>")
            close_ids = tok.encode("\n</think>\n\n", add_special_tokens=False)
            prompts, lengths, n_closed = [], [], 0
            for o in firsts:
                ids = list(o.outputs[0].token_ids)
                if end_id in ids:   # 自分で考えを閉じた。閉じる前までを使う
                    ids = ids[:ids.index(end_id)]
                    n_closed += 1
                while ids and ids[-1] in tok.all_special_ids:
                    ids.pop()
                lengths.append(len(ids))
                prompts.append({"prompt_token_ids": list(o.prompt_token_ids) + ids + close_ids})
            globals()["MULTIHOP_THINK_TEXTS"] = [tok.decode(p["prompt_token_ids"][len(o.prompt_token_ids):])
                                                 for p, o in zip(prompts, firsts)]
            print("[multihop] thinking: 自分で閉じた %d / %d 問、長さ 中央値 %d / 最大 %d トークン"
                  % (n_closed, len(firsts), sorted(lengths)[len(lengths) // 2], max(lengths)))
            # 2 回目: 閉じた後に検索語を JSON で書かせる
            outs = llm.generate(prompts, json_params, use_tqdm=False)
        else:
            outs = llm.chat(conversations, json_params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception as e:   # 版によって無い場合は del と gc に任せる
            print("[multihop] shutdown:", repr(e))
        del llm
        free_gpu()
    queries = []
    for o in outs:
        try:
            q = json.loads(o.outputs[0].text).get("query")
        except (json.JSONDecodeError, AttributeError):
            q = None   # max_new_tokens で切れた等。2 段目を使わない
        queries.append(q.strip() if isinstance(q, str) else "")
    return queries


def multihop_expand(items):
    # items: 1 段目の generation_inputs。2 段目の資料を MULTIHOP_SLOTS 件差し込んだものと、検索語のリストを返す
    t0 = time.time()
    queries = make_hop_queries(items)
    print("[multihop] 検索語を作った: %d 問中 %d 問（%.0f s）" % (len(items), sum(map(bool, queries)), time.time() - t0))
    if torch.cuda.is_available():
        print("[multihop] LLM を外した後の GPU の空き: %.1f / %.1f GB" % tuple(x / 2**30 for x in torch.cuda.mem_get_info()))
    uniq = list(dict.fromkeys(q for q in queries if q))
    hop_dense = {name: search_dense_index(name, uniq) for name in DENSE_NAMES}
    out = []
    for it, hq in zip(items, queries):
        first = it["contexts"]
        if not hq:
            out.append(it)
            continue
        fused = fuse({name: bm25.search(hq) if name == "bm25" else hop_dense[name][hq] for name in RETRIEVERS})
        keep = first[:CONTEXT_TOP_K - MULTIHOP_SLOTS]
        seen = {c["chunk_id"] for c in keep}
        cands = get_chunks([cid for cid in fused[:RERANK_CANDIDATES] if cid not in seen])
        extra = []
        if cands:
            scores = reranker.score(it["question"] + "\n" + hq, [c["title"] + "\n" + c["text"] for c in cands])
            extra = [cands[i] for i in sorted(range(len(cands)), key=lambda i: (-scores[i], cands[i]["chunk_id"]))[:MULTIHOP_SLOTS]]
        contexts = keep + extra
        seen |= {c["chunk_id"] for c in extra}
        for c in first[len(keep):]:   # 2 段目で足りない分は 1 段目の続きで埋める
            if len(contexts) >= CONTEXT_TOP_K:
                break
            if c["chunk_id"] not in seen:
                contexts.append(c)
                seen.add(c["chunk_id"])
        out.append(dict(it, contexts=[{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]))
    print("[multihop] 2 段目の検索とリランクが終わった（合計 %.0f s）" % (time.time() - t0))
    return out, queries


def qwen_rerank_prompt(question, c):
    return ("次の資料を読んで、質問の答えがこの資料に書かれているかを判定してください。"
            "書かれていれば「はい」、書かれていなければ「いいえ」とだけ答えてください。\n\n"
            "資料: " + c["title"] + "\n" + c["text"] + "\n\n質問: " + question)


def qwen_rerank(items):
    # items: generation_inputs。上位 QWEN_RERANK_TOP 件の p(はい) を測り、最も高い資料を 1 位に上げたものを返す
    import contextlib, importlib, math
    try:   # [step7.2] と同じ Colab 向けの回避策
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass
    from vllm import LLM, SamplingParams
    t0 = time.time()
    spec = QWEN_RERANK_MODEL
    # QWEN_RERANK_SKIP_2HOP: 判定器が 2 段とみた問いは判定しない（vLLM を起動する前に決める。点は [step5.1] で出してある）
    skip = {i for i, it in enumerate(items) if QWEN_RERANK_SKIP_2HOP and bridge_wanted(it["question"])}
    pairs = [(i, j) for i, it in enumerate(items) if i not in skip for j in range(min(QWEN_RERANK_TOP, len(it["contexts"])))]
    if not pairs:   # 判定する組が無い（全部の問いを外した、など）。vLLM を起動しない
        print("[qwen_rerank] 判定する資料が無いので並びを変えない")
        return list(items), {}
    free_gpu()
    llm = LLM(model=spec["model"], revision=spec["revision"], dtype="float16", max_model_len=spec["max_model_len"],
              gpu_memory_utilization=spec["gpu_memory_utilization"], enforce_eager=True, seed=42,
              limit_mm_per_prompt={"image": 0, "video": 0})
    try:
        tok = llm.get_tokenizer()
        yes_id = tok.encode("はい", add_special_tokens=False)[0]
        no_id = tok.encode("いいえ", add_special_tokens=False)[0]
        if yes_id == no_id:
            raise RuntimeError("「はい」と「いいえ」の先頭トークンが同じ")
        # 1 トークンだけ出させ、上位 20 個の対数確率から「はい」「いいえ」の先頭トークンの値を読む
        # （どちらも上位 20 個に無ければ、その資料は p(はい) = 0.5 とみなす）
        params = SamplingParams(max_tokens=1, temperature=0.0, seed=42, logprobs=20)
        conversations = [[{"role": "user", "content": qwen_rerank_prompt(items[i]["question"], items[i]["contexts"][j])}]
                         for i, j in pairs]
        outs = llm.chat(conversations, params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception as e:
            print("[qwen_rerank] shutdown:", repr(e))
        del llm
        free_gpu()
    p_yes, n_missing = {}, 0
    for (i, j), o in zip(pairs, outs):
        lp = o.outputs[0].logprobs[0]
        a = lp[yes_id].logprob if yes_id in lp else None
        b = lp[no_id].logprob if no_id in lp else None
        if a is None and b is None:
            n_missing += 1
            p_yes[(i, j)] = 0.5
        else:
            a, b = (-1e4 if a is None else a), (-1e4 if b is None else b)
            p_yes[(i, j)] = 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, b - a))))
    out, moved = [], 0
    for i, it in enumerate(items):
        n = min(QWEN_RERANK_TOP, len(it["contexts"]))
        if n == 0 or i in skip:
            out.append(it)
            continue
        best = max(range(n), key=lambda j: (p_yes[(i, j)], -j))
        if best != 0 and p_yes[(i, best)] - p_yes[(i, 0)] > QWEN_RERANK_MARGIN:
            ctx = list(it["contexts"])
            ctx.insert(0, ctx.pop(best))
            out.append(dict(it, contexts=ctx))
            moved += 1
        else:
            out.append(it)
    if QWEN_RERANK_SKIP_2HOP:   # かけた問い・組の数は出さない（本番の問いのうち 2 段とみた割合を数えないため）
        print("[qwen_rerank] 1 位を入れ替えた問い %d（はい・いいえが上位に無い組 %d、%.0f s）" % (moved, n_missing, time.time() - t0))
    else:
        print("[qwen_rerank] %d 問中 %d 問で 1 位を入れ替えた（%d 組を判定、はい・いいえが上位に無い組 %d、%.0f s）"
              % (len(items), moved, len(pairs), n_missing, time.time() - t0))
    return out, p_yes



# %% [markdown] id="cell-22"
# ## Step 6: 検索結果を共通形式にまとめる
#
# 検索設定を `retrieval_config.json` に保存してから、実行対象の質問（`TARGET_QUESTIONS`）について `retrieve()` を実行する。`retrieve()` が検索・統合・リランク・本文取得まで行い、最終順位順の資料を返すので、ここでは質問 ID と質問文を付けて次の `generation_inputs`（dict のリスト）にまとめる。`generation_inputs` 自体はファイルに保存しない。
#
# ```python
# generation_inputs = [
#     {
#         "q_id": "q001",
#         "question": "質問文",
#         "contexts": [
#             {"chunk_id": 456, "title": "記事タイトル", "text": "本文"}
#         ],
#     }
# ]
# ```
#
# `contexts` は、回答生成モデルへ提示する順に並ぶ。リランカーの有無にかかわらず同じ形式である。
# 独自の検索処理を使う場合も、この形式のデータを用意すれば Step 7 以降を実行できる。形式は続くセル（`[step6.2 validate]`）で検証する。
# 質問数・資料数はこのインターフェースでは固定しない。資料が0件の場合も扱える。

# %% id="RvtajxXORmRA"
# [step6.1 retrieval]

retrieval_config = {
    "bm25_index": BM25_INDEX if "bm25" in RETRIEVERS else None,
    "dense_indexes": {name: {"index": EMB_INDICES[name], "embed": DENSE_INDEXES[name]["embed"],
                             "index_embed": DENSE_INDEXES[name]["index_embed"]} for name in DENSE_NAMES},
    "reranker": RERANKER if USE_RERANKER else None,
    "params": {"retrievers": RETRIEVERS, "fusion": FUSION if len(RETRIEVERS) > 1 else None, "bm25_k1": BM25_K1, "bm25_b": BM25_B,
               "retriever_top_k": {name: RETRIEVER_TOP_K[name] for name in RETRIEVERS}, "rrf_k": RRF_K, "fused_top_k": FUSED_TOP_K,
               "rerank_candidates": RERANK_CANDIDATES, "context_top_k": CONTEXT_TOP_K},
}
if HOP2:   # 2 段階の検索を使ったときだけ記録する（使わないときは従来と同じ内容）
    retrieval_config["params"]["hop2"] = {"source_top": HOP2_SOURCE_TOP, "max_titles": HOP2_MAX_TITLES,
                                          "min_title_chars": HOP2_MIN_TITLE_CHARS, "max_title_chars": HOP2_MAX_TITLE_CHARS}
if RERANK_PRIOR_WEIGHT:   # 統合順位を混ぜたときだけ記録する
    retrieval_config["params"]["rerank_prior_weight"] = RERANK_PRIOR_WEIGHT
if MULTIHOP_LLM:   # LLM を使う 2 段階の検索を使ったときだけ記録する
    retrieval_config["params"]["multihop_llm"] = {"source_top": MULTIHOP_SOURCE_TOP, "slots": MULTIHOP_SLOTS, "model": MULTIHOP_MODEL}
if MULTIHOP_LLM and MULTIHOP_THINK:
    retrieval_config["params"]["multihop_llm"]["think"] = {"max_tokens": MULTIHOP_THINK_TOKENS, "presence_penalty": MULTIHOP_THINK_PRESENCE_PENALTY,
                                                         "max_model_len": MULTIHOP_THINK_MAX_MODEL_LEN, "close": "budget"}
if QWEN_RERANK:
    retrieval_config["params"]["qwen_rerank"] = {"top": QWEN_RERANK_TOP, "margin": QWEN_RERANK_MARGIN, "model": QWEN_RERANK_MODEL}
    if QWEN_RERANK_SKIP_2HOP:   # 2 段とみた問いを外したときだけ記録する
        retrieval_config["params"]["qwen_rerank"]["skip_2hop"] = True
if HOP2Q:   # 2 段階の並べ替えを使ったときだけ記録する
    retrieval_config["params"]["hop2q"] = {"source_chars": HOP2Q_SOURCE_CHARS, "slots": HOP2Q_SLOTS, "position": HOP2Q_POSITION}
if HOP2Q and HOP2Q_LINK:   # 2 段目の候補に足す記事の拾い方（HOP2 と同じ設定値）
    retrieval_config["params"]["hop2q"]["link"] = {"source_top": HOP2_SOURCE_TOP, "max_titles": HOP2_MAX_TITLES,
                                                   "min_title_chars": HOP2_MIN_TITLE_CHARS, "max_title_chars": HOP2_MAX_TITLE_CHARS}
if RERANK_ENSEMBLE:   # リランカーを組み合わせたときだけ記録する
    retrieval_config["params"]["rerank_ensemble"] = {"rerankers": {n: RERANKER_CONFIGS[n] for n in RERANK_ENSEMBLE},
                                                     "top": RERANK_ENSEMBLE_TOP, "fusion": "rrf", "rrf_k": RRF_K}
if BRIDGE:   # 2 段目の資料を 1 件置いたときだけ記録する
    retrieval_config["params"]["bridge"] = {"source_top": BRIDGE_SOURCE_TOP, "scan_titles": BRIDGE_SCAN_TITLES,
                                            "max_titles": BRIDGE_MAX_TITLES, "max_chunks": BRIDGE_MAX_CHUNKS,
                                            "position": BRIDGE_POSITION, "skip_title": BRIDGE_SKIP_TITLE.pattern,
                                            "min_title_chars": HOP2_MIN_TITLE_CHARS, "max_title_chars": HOP2_MAX_TITLE_CHARS}
if BRIDGE and BRIDGE_PICK != "rerank":   # 2 つ目の記事の選び方（"rerank" = run026 のときは従来と同じ内容）
    retrieval_config["params"]["bridge"]["pick"] = BRIDGE_PICK
    if BRIDGE_PICK == "qwen":
        retrieval_config["params"]["bridge"]["qwen_model"] = BRIDGE_QWEN_MODEL
if BRIDGE and BRIDGE_CHUNK != "rerank":   # 記事の中のチャンクの選び方（"rerank" = run026 のときは従来と同じ内容）
    retrieval_config["params"]["bridge"]["chunk"] = BRIDGE_CHUNK
if BRIDGE and BRIDGE_LEAD:   # 選んだ記事の先頭チャンクも次の位に置く（False = run034 までのときは従来と同じ内容）
    retrieval_config["params"]["bridge"]["lead"] = True
if BRIDGE and BRIDGE_TOP1:   # 1 位の資料の記事も候補に入れる（False = run039 までのときは従来と同じ内容）
    retrieval_config["params"]["bridge"]["top1"] = True
if BRIDGE and BRIDGE_ALIAS:   # 括弧付きの記事名も候補に拾う（False = run049 までのときは従来と同じ内容）
    retrieval_config["params"]["bridge"]["alias"] = {"min_chars": BRIDGE_ALIAS_MIN_CHARS, "max": BRIDGE_ALIAS_MAX}
if BRIDGE and BRIDGE_ROUTER is not None:   # 判定器の設定（かけた問いの数は残さない）
    import hashlib
    retrieval_config["params"]["bridge"]["router"] = {
        "name": BRIDGE_ROUTER, "embed": BRIDGE_ROUTERS[BRIDGE_ROUTER]["embed"], "b": BRIDGE_ROUTERS[BRIDGE_ROUTER]["b"],
        "threshold": BRIDGE_ROUTERS[BRIDGE_ROUTER]["threshold"],
        "w_sha256": hashlib.sha256(BRIDGE_ROUTERS[BRIDGE_ROUTER]["w"].encode()).hexdigest()}
if MAX_CHUNKS_PER_ARTICLE:   # 同じ記事のチャンク数に上限をかけたときだけ記録する
    retrieval_config["params"]["max_chunks_per_article"] = MAX_CHUNKS_PER_ARTICLE
os.makedirs(RUN_DIR, exist_ok=True)
write_json(os.path.join(RUN_DIR, "retrieval_config.json"), dict(retrieval_config, env=ENV))
# 検索側の最終出力。このリスト以降は検索方式・リランカーの有無に依存しない。
generation_inputs = [
    {"q_id": q["q_id"], "question": q["question"], "contexts": retrieve(q["question"])}
    for q in TARGET_QUESTIONS
]
if ensemble_rerankers:   # 組み合わせに使った追加のリランカーを外す（回答生成の前に GPU を空ける）
    ensemble_rerankers = {}
    free_gpu()
if BRIDGE and BRIDGE_PICK == "qwen":   # retrieve() が残した問いで、Qwen に 2 つ目の記事を選ばせて置く
    generation_inputs = bridge_qwen_pick(generation_inputs)
if MULTIHOP_LLM:
    generation_inputs, MULTIHOP_QUERIES = multihop_expand(generation_inputs)
    write_json(os.path.join(RUN_DIR, "multihop_queries.json"),
               [{"q_id": it["q_id"], "query": q} for it, q in zip(generation_inputs, MULTIHOP_QUERIES)])
if QWEN_RERANK:   # 2 段目まで決まった最終の資料を、Qwen の判定で並べ直す（資料の中身・件数は変えない）
    generation_inputs, QWEN_RERANK_SCORES = qwen_rerank(generation_inputs)
print("検索完了:", len(generation_inputs))


# %% id="_sC5k4-4VyYY"
# [step6.2 validate]

# 検索側と回答生成側の共通インターフェース。件数や検索方法は固定しない。
def validate_generation_inputs(items):
    if not isinstance(items, list):
        raise ValueError("generation_inputs は dict のリストにすること")
    seen_questions = set()
    for i, item in enumerate(items):
        label = "generation_inputs[%d]" % i
        if not isinstance(item, dict) or not {"q_id", "question", "contexts"} <= item.keys():
            raise ValueError(label + " に q_id・question・contexts が必要である")
        qid = item["q_id"]
        if not isinstance(qid, str) or not qid or qid in seen_questions:
            raise ValueError(label + ".q_id は重複のない空でない文字列にすること")
        seen_questions.add(qid)
        if not isinstance(item["question"], str):
            raise ValueError(label + ".question は文字列にすること")
        if not isinstance(item["contexts"], list):
            raise ValueError(label + ".contexts は dict のリストにすること")
        seen_chunks = set()
        for j, context in enumerate(item["contexts"]):
            path = label + ".contexts[%d]" % j
            if not isinstance(context, dict) or not {"chunk_id", "title", "text"} <= context.keys():
                raise ValueError(path + " に chunk_id・title・text が必要である")
            cid = context["chunk_id"]
            if type(cid) is not int or cid < 0 or cid in seen_chunks:
                raise ValueError(path + ".chunk_id は質問内で重複のない非負整数にすること")
            seen_chunks.add(cid)
            if not isinstance(context["title"], str) or not isinstance(context["text"], str):
                raise ValueError(path + " の title・text は文字列にすること")
    return items


validate_generation_inputs(generation_inputs)

# %% [markdown] id="cell-15"
# ## Step 7: 推論設定と回答生成モデルの起動
#
# 次のセルで、回答生成のプロンプトとハイパーパラメータをまとめて指定する。`answer_prompt()` の文章や資料の並べ方、`GENERATOR` の生成設定、`SEED`、`GEN_BATCH_SIZE` を変更できる。モデル ID と revision は利用ルールにより固定である。
#
# 検索方法を変える場合は検索側を編集し、最終出力を `generation_inputs` の共通形式に合わせる。

# %% id="z3uyLq_lTLWU"
# [step7.1 generation-config] 編集可: プロンプト・生成ハイパーパラメータ
# 回答生成モデルはコンペのルールで Qwen/Qwen3.5-0.8B に固定（model と revision は変更不可）
GENERATOR = {
    # run008: Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17 → 追加学習したモデル（ルール 6.1・6.3 の 5）。
    # sft_data / sft_train ノートで JSQuAD・JaQuAD・NIILC から作ったデータで LoRA 学習し、元の重みに足し込んだもの
    "model": "daisuke-hoshina/qwen3.5-0.8b-rag-dpo",  # run043: DPO の repo に戻す（下の revision の説明）。run042: GRPO の repo。run016: SFT v1 を元に DPO（d1-v1-r1）= qwen3.5-0.8b-rag-dpo → run029: SFT の repo（v1-fr1）→ run030: GRPO の repo（run028 の 192c538b を元に学習）→ run031: DPO の repo に戻す
    # run009: 257b8c83（v1、Ruri 単体の検索で作ったデータ）→ 1e8597a3（v2-r1、run008 と同じ検索で作ったデータ。本番 0.40864）
    # run010: → c9ac1166（v1 + TyDi 日本語 YES/NO 249 件。手元評価 contains_yn 0.259→0.436）
    # run011: → 257b8c83 に戻す（v1 = run008）。変えるのはリランカー（ruri → ruri_ft）だけ
    # run013: → 8e4bfa84（v4 = v1 のデータで資料の並びを問いごとにランダムにして学習。手元評価 batch016 は em 0.247→0.226）
    # run024: 866bf9eb（run019〜023）→ DPO 4 周目 0b8abb33（866bf9eb を元に d5-dpo3r2 の組 964。batch041 em 0.342→0.342、contains_yn 0.491→0.515、並びを変えても答えが 1 種類 69→83 / 161。本番 0.46844、−0.005）
    # run025: → c1 580a3363（866bf9eb を元に、m1 の train 側の比較の問いで機械的に作った組 1,671 の DPO。batch049 比較型 contains_yn 0.583→0.722、batch048 s2 1 段 score_contains −0.007 ± 0.006。本番 0.46345、−0.010）
    # run026: → 866bf9eb に戻す（run020 と同じ。変えるのは検索の BRIDGE + 判定器 r1 だけ）
    # run028: → m2b 192c538b（866bf9eb を元に「誰の事実か」を追う 2 段の問いの組 186 の DPO。batch061 2 段 em 23→24 / 53、batch062 s2 score_contains −0.008 ± 0.005）
    # run029: → SFT v1-fr1 00359f23（v1 と同じデータを、LoRA を付けていた層の全部の値で学習。検索は run008 と同じ = HOP2Q・BRIDGE なし。batch063 em 42 → 43 / 161。run028 の 192c538b は最高のまま）
    # run030: → GRPO d5-g2 f4f500f9（run028 の 192c538b を元に、d5 の問いに 8 通りずつ答えさせ、同じ問いの中で点の高い答えを強める学習を 24 回 = 96 更新。検索は run028 と同じ。batch064 em 64 → 65 / 161）
    # run031: → m2cd 936ae84a（run028 の 192c538b を元に、新しい種類の 2 段の問い = 没年・血液型・身長・グループ・相方・師事・親会社と、落としていた問い・名前を答える問いの組 122 の DPO、18 更新。検索は run028 と同じ）
    # run032: → m2b 192c538b に戻す（run028 と同じ。変えるのは検索の判定器 r1 → r2 だけ）
    # run033: → m2br e1c26bbf（m2b と同じ元 866bf9eb から、m2b の組 186 に「逆向きの組」186 = 1 位の値が正しい 1 段の問い を合わせた DPO、63 更新。検索は run032 と同じ = 変えるのは回答モデルだけ）
    # run034: → m2b 192c538b に戻す（run032 と同じ。変えるのは 2 つ目の記事の選び方 BRIDGE_PICK・BRIDGE_QWEN_MODEL だけ）
    # run041: → m2cd 936ae84a（run031 と同じモデル。検索は最高の run037 と同じ = 変えるのは回答モデルだけ。run031 の −3 刻みは、2 つ目の記事のチャンクを
    #   判定器が選んだ問いにだけ置いていた頃の点。全部の問いに置くいまの検索の上で試し直す。run037 の回答モデルは 192c538b）
    # run040: → m2b 192c538b に戻す（run037 と同じ。変えるのは検索の BRIDGE_TOP1 と選ぶ役だけ）
    # run042: → GRPO d5-g2 f4f500f9（run030 と同じモデル。検索は最高の run040 と同じ = 変えるのは回答モデルだけ。run030 の −1 刻みは、2 つ目の記事のチャンクを
    #   判定器が選んだ問いにだけ置いていた頃の点。run037 の検索の上では batch077 全体 em 66 → 68 / 161、batch078 1 段 score_contains +0.000 ± 0.006。
    #   run040 の検索の上の確かめは batch079・batch080）
    # run043: → q2wr-m2b-r1 1a96d2e0（run040 の 192c538b を元に、書き手のモデルで作った 2 段の問いに答えさせて作った組 219 + 1 位の資料が正しい 1 段の問いの組を同じ数、
    #   DPO 6 エポック 138 更新、検証のうち 2 段の組の margin 1.472。2 段の組だけで学習した a84fee11 は手元の 1 段の問いで線に当たったので出していない。
    #   検索は最高の run040 と同じ = 変えるのは回答モデルだけ。確かめは batch085・batch086）
    # run050: → q2wprd-m2b-r1 c6a33dba（q2wpr の組に、年月日の書き方の組 dt1-m2b を足して学習した回答モデル。変えるのは revision だけ。確かめ = batch110・batch111）
    "revision": "c6a33dba919722399efee16a6e381150793b8e98",  # run015: v1-clean1（bca273af、0.39369、−0.038）。run016: v1（257b8c83）を元にした DPO cac084a8。run018: DPO 3 周目 d4-dpo1-r1 b87411b7（0.45017）。run019: 同じ組で 3 エポック d4-dpo1-r2（batch030 em 0.304→0.329、batch031 0.710→0.723）
    "max_new_tokens": 1024,
    # サンプリング: モデルカードの推奨値（non-thinking モード・テキスト）
    "temperature": 0.0,           # run002: 1.0 → 0.0（greedy）
    "top_p": 1.0,
    "top_k": 20,
    "min_p": 0.0,
    # run036: 2.0 → 0.0（変えるのはここだけ。ほかは run034 = 最高の設定と同じ。run035 は run032 を土台に同じ変更をしたもので、提出していない）。presence_penalty は、その回答の中で一度出た字句をもう一度出しにくくする（温度 0 でも効く）。
    # 出力は {"answer": ..., "chunk_id": ...} で、chunk_id は資料 10 件の番号から選んで書くので、答えや前の桁で使った数字を含む番号が不利になり、
    # 同じ数字・同じ字が続く答え（1999年、佐々木）にも同じ力がかかる。学習（SFT・DPO）はこの設定なしで教えている。
    # 0 と比べたのは batch002（学習前の素のモデル、差なし）だけだった → batch071（JEMHopQA 161 問）em 64 → 64、batch072（s2 622 問）score_contains +0.002 ± 0.002 = 壊れていない
    # run037: 2.0 に戻す（run034 と同じ。run036 の本番の点はまだ無いので、次の案は run034 から作る）
    # run057: 2.0 → 0.0（変えるのはここだけ。ほかは run055 = 最高の設定と同じ。2026-11-29）。温度 0 では繰り返しを防ぐ役目がほぼ無く、同じ字・数字が続く答え（1999年・佐々木）と、
    #   答えで使った数字を含むチャンク番号に不利がかかる。回答モデルはこの設定なしで学習している。確かめ = batch135（人 161 問）・batch136（合成 1,032 問）
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "max_model_len": 8192,        # run012 で 16384 にした（資料 20 件用）→ run013 は資料 10 件なので run008 と同じ 8192 に戻す。入力+出力の最大トークン数
    "gpu_memory_utilization": 0.5,
    "dtype": "float16",           # T4 は bfloat16 非対応
    "enforce_eager": True,        # True: CUDA グラフを使わない（Qwen3.5 は T4 で False にすると初期化に失敗する）
    "enable_thinking": False,     # True: thinkingを有効にする
    "use_structured_outputs": True, # False: 出力JSONスキーマの制約を使わない
    "text_only": True,            # True: 画像・動画の入力を無効にする（画像も扱えるモデルの起動が速くなる）
}

SEED = 42
GEN_BATCH_SIZE = 10               # 何問ずつまとめて生成するか（1バッチごとに提出ファイルへ途中結果を保存）


def answer_prompt(question, contexts):
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    return (
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + context_text + "\n\n質問: " + question
    )

print("GENERATOR:", GENERATOR["model"], "/ batch:", GEN_BATCH_SIZE)


# %% [markdown] id="OR2KtWScTLWU"
# ## ここから下は編集不要
#
# ここから下のセルは、そのまま実行する。
#
# ### モデル起動
#
# 生成設定を `generation_config.json` に保存し、リランカーと BM25 を解放してから回答生成モデルを起動する。プロンプトとハイパーパラメータは、上の推論設定セルの値を使う。

# %% id="cell-16"
# [step7.2 generator] 編集不要

# [step7.1 generation-config] の生成設定を、検索設定とは別に保存する。
write_json(os.path.join(RUN_DIR, "generation_config.json"), {
    "generator": GENERATOR, "seed": SEED, "batch_size": GEN_BATCH_SIZE,
})


def answer_schema(contexts):
    # 出力を {"answer": 文字列, "chunk_id": 渡した資料の chunk_id か null} の JSON に制約する
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "chunk_id": {"enum": [c["chunk_id"] for c in contexts] + [None]},
        },
        "required": ["answer", "chunk_id"],
        "additionalProperties": False,
    }


def parse_answer(raw):
    # 生成モデルの出力から (answer, chunk_id) を取り出す。読み取れないものは None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        answer, cid = payload.get("answer"), payload.get("chunk_id")
    else:
        # max_new_tokens に達して JSON が途中で切れた場合: answer を書けたところまで取り出す
        m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
        answer, cid = None, None
        if m:
            try:
                answer = json.loads('"' + m.group(1) + '"')
            except json.JSONDecodeError:
                answer = m.group(1)
    if not isinstance(answer, str):
        answer = None
    if isinstance(cid, str) and cid.strip().isdigit():   # "123" のような数字だけの文字列は整数に直す
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return answer, cid


class VLLMGenerator:
    def __init__(self, spec):
        self.spec = spec
        import contextlib, importlib
        # Colab 向けの回避策: Colab の出力は fileno() に対応しないため、vLLM の標準出力の抑制を無効にする
        try:
            m = importlib.import_module("vllm.utils.system_utils")
            if hasattr(m, "suppress_stdout"):
                m.suppress_stdout = contextlib.nullcontext
        except ImportError:
            pass
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        extra = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if spec["text_only"] else {}
        self.llm = LLM(model=spec["model"], revision=spec["revision"], dtype=spec["dtype"],
                       max_model_len=spec["max_model_len"], gpu_memory_utilization=spec["gpu_memory_utilization"],
                       enforce_eager=spec["enforce_eager"], seed=SEED, **extra)
        self.sampling = dict(max_tokens=spec["max_new_tokens"], seed=SEED, **{k: spec[k] for k in (
            "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")})
        self.SamplingParams, self.StructuredOutputsParams = SamplingParams, StructuredOutputsParams

    def generate(self, prompts, schemas):
        # schemas: プロンプトごとの JSON スキーマ
        params = [self.SamplingParams(
            **self.sampling, structured_outputs=self.StructuredOutputsParams(json=s) if self.spec["use_structured_outputs"] else None)
            for s in schemas]
        conversations = [[{"role": "user", "content": p}] for p in prompts]
        outs = self.llm.chat(conversations, params, use_tqdm=True,
                             chat_template_kwargs={"enable_thinking": self.spec["enable_thinking"]})
        return [o.outputs[0].text for o in outs]


# 検索とリランクが終わったので、リランカーと BM25 を解放してから vLLM を起動する。
reranker = None
bm25 = None
free_gpu()
t0 = time.time()
generator = VLLMGenerator(GENERATOR)
print("[generator] %s (%.0f s)" % (GENERATOR["model"], time.time() - t0))


# %% [markdown] id="cell-24"
# ## Step 8: 共通入力から回答生成・提出ファイル保存
#
# `generation_inputs` だけからプロンプトと出力 JSON スキーマを作り、回答を生成する。資料の追加取得や検索結果の再参照は行わない。
# 回答は提出形式で `submission.json` に保存する。実行のたびに最初から上書きし、採点は行わない。
# `GEN_BATCH_SIZE` 問を生成するたびに保存するので、途中で中断しても生成済みの回答は残る。

# %% id="OQPSyxeARmRB"
# [step8.1 generation] 編集不要
SUBMISSION_PATH = os.path.join(RUN_DIR, "submission.json")
# 1バッチ生成するごとに、それまでの回答で提出ファイルを上書きする。中断しても完了分が残る。
submission = []
write_json(SUBMISSION_PATH, submission)   # 前回の実行結果が残らないように最初に空にする
for start in range(0, len(generation_inputs), GEN_BATCH_SIZE):
    batch = generation_inputs[start:start + GEN_BATCH_SIZE]
    prompts = [answer_prompt(item["question"], item["contexts"]) for item in batch]
    outputs = generator.generate(prompts, [answer_schema(item["contexts"]) for item in batch])
    if len(outputs) != len(batch):
        raise ValueError("生成件数が質問数と一致しない")
    for item, raw in zip(batch, outputs):
        answer, cid = parse_answer(raw)
        submission.append({"q_id": item["q_id"], "answer": answer, "chunk": cid})
    write_json(SUBMISSION_PATH, submission)
    print("[generation] %d / %d 問を保存した" % (len(submission), len(generation_inputs)))
print("提出ファイル:", SUBMISSION_PATH)
