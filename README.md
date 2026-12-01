# LLM講座2 2026 最終課題（Wikipedia RAG コンペ）提出コード

東大 松尾・岩澤研 LLM講座2 2026 の最終課題で、提出に使った検索・推論コードと学習用コード。
最終スコア 0.70598（425 / 602 点）。どのノートも Google Colab で実行した（データの処理・学習・推論はすべて Colab）。
`.ipynb` が Colab で開くノート、同じ名前の `.py` は jupytext（percent 形式）で対にした同じ中身。

## 推論（提出時のコード）

| ノート | 内容 |
|---|---|
| `notebook.ipynb` | 運営配布の `rag_baseline.ipynb` の検索部分を変えたもの（最終提出 run057）。回答の生成は、回答モデルを替えて presence_penalty を 0 にしたほかは配布のまま（プロンプトも配布のまま）。提出ファイルを出す部分は配布のまま。T4 で約 1 時間 45〜50 分 |

検索の流れ: BM25・Ruri v3・BGE-M3・Qwen3-Embedding の 4 種を RRF で統合 → ruri-v3-reranker で並べ替え → HOP2Q（1 位のチャンクで質問を補った再検索を 7〜10 位に）→ BRIDGE（記事選択モデルが選んだ 2 つ目の記事のチャンクを 2 位に）/ 比較の質問は PAIR（質問に出る 2 記事のチャンクを 1・2 位に）→ 回答モデル。

## 学習済みモデル（Hugging Face）

| モデル | リポジトリ @ リビジョン |
|---|---|
| 回答モデル（推論で使用） | [daisuke-hoshina/qwen3.5-0.8b-rag-dpo](https://huggingface.co/daisuke-hoshina/qwen3.5-0.8b-rag-dpo/tree/c6a33dba919722399efee16a6e381150793b8e98) @ `c6a33dba919722399efee16a6e381150793b8e98` |
| 記事選択モデル（推論で使用） | [daisuke-hoshina/qwen3.5-0.8b-rag-bridge](https://huggingface.co/daisuke-hoshina/qwen3.5-0.8b-rag-bridge/tree/67531783860acf1d90a2d64f7c9b2be6f6c7d4a3) @ `67531783860acf1d90a2d64f7c9b2be6f6c7d4a3` |
| 質問生成モデル（学習データの合成だけに使用） | [daisuke-hoshina/qwen3.5-0.8b-rag-qgen](https://huggingface.co/daisuke-hoshina/qwen3.5-0.8b-rag-qgen/tree/6d3640734abdece8267f32f9a647a059b0d020f6) @ `6d3640734abdece8267f32f9a647a059b0d020f6` |
| 回答モデルの 1 段目（SFT） | [daisuke-hoshina/qwen3.5-0.8b-rag-sft](https://huggingface.co/daisuke-hoshina/qwen3.5-0.8b-rag-sft/tree/257b8c83f5c0b4d21a5ee65535e7d5a6687fb643) @ `257b8c83f5c0b4d21a5ee65535e7d5a6687fb643` |

どれも Qwen/Qwen3.5-0.8B（revision `2fc06364715b967f1860aea9cf38778875588b17`）に LoRA をかけ、差分を元の重みに足し込んだもの。
各リポジトリの main は提出後の実験の版のことがあるので、上のリビジョンを使う。各リビジョンの README に、その段の学習の設定と学習データを書いてある。

## 学習用コード

各ノートの既定の設定は最後に回した実験のままになっている。最終モデルを作り直すときは、ノート冒頭の名前（`SFT_DATA_ID`・`DATA_ID`・`SAMPLE_TAG`・`SYN_ID`・`BRIDGE_DATA_ID` など）を下の表の名前に合わせる。

| ノート | 役割 | 最終モデルで使った名前 |
|---|---|---|
| `sft_data` | 問いに提出用ノートと同じ検索をかけ、資料 10 件と正解・根拠のチャンクを付ける（SFT と DPO の問いの元） | `v1`・`d1`・`d4`・`m2b`・`q2wp`・`dt1`・`m2r` |
| `sft_train` | 回答モデルの SFT | `v1-r1` → rag-sft @ `257b8c83` |
| `dpo_sample` | 回答モデルに同じ問いを温度 0 で 1 回・温度 1.0 で 8 回答えさせ、良い答えと悪い答えの組を作る | `d1-v1`・`d4-dpo1`・`m2b-dpo3r2`・`q2wp-m2b`・`dt1-m2b` |
| `dpo_train` | 回答モデルの DPO（4 回重ねた） | `d1-v1-r1` → `cac084a8` / `d4-dpo1-r2` → `866bf9eb` / `m2b-dpo3r2-r1` → `192c538b` / `q2wprd-m2b-r1` → `c6a33dba`（組 = `q2wp-m2b`・`dt1-m2b`・`m2r-dpo3r2`） |
| `syn_m2` | 配布チャンクから規則で 2 段の質問と、1 段を守る組の質問を作る（LLM なし） | `m2`・`m2r` |
| `syn_date` | 配布チャンクから規則で年月日の質問を作る（LLM なし） | `d1` |
| `qg_train` | 質問生成モデルの学習（JSQuAD・JaQuAD） | `q1-t1` → rag-qgen @ `6d364073` |
| `syn_q2` | 質問生成モデルで 1 段の質問を書かせ、規則でつないで 2 段の質問を作る | `q2` |
| `syn_q2v` | `syn_q2` の質問を、規則と回答モデルの答えでふるい直す | `q2w` |
| `bridge_data` | 記事選択モデルの学習データ（規則で作った 2 段の質問と、生成した 2 段の質問） | `b3w`・`b4w` |
| `bridge_train` | 記事選択モデルの学習 | `b34w-t1` → rag-bridge @ `67531783` |

## 手元評価

| ノート | 役割 |
|---|---|
| `syn_data` | 配布チャンクから 1 段の質問を作る（手元評価用） |
| `syn_mech` | 配布チャンクから複数の記事を参照する質問を規則で作る（手元評価用） |
| `eval_jemhopqa` | JEMHopQA と合成した質問で、検索から回答までを設定ごとに比べる |
| `eval_config_a`・`eval_config_b` | `eval_jemhopqa` が読み込む設定 |

手元評価に使った質問（JEMHopQA の評価用の半分と、合成した質問の dev）の記事は、学習データから除いた。

## データ

運営配布のチャンク（日本語 Wikipedia、CC BY-SA 4.0）と、運営の使用可能データセット一覧にあるデータセット（JSQuAD・JaQuAD・NIILC・AutoWikiQA・JEMHopQA）だけを使った。データ・モデルの重み・提出ファイルはこのリポジトリに含めない。
