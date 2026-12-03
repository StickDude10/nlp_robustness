# Third-Party Dataset & Model Licenses

The original source code and scripts in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)).  
All third-party datasets stored under `data/` and external pretrained checkpoints used by the scripts remain subject to their respective upstream licenses and usage terms summarized below.

---

## 1. Datasets (`data/`)

| Language | Dataset Used | Files in `data/` | Official Source | License / Terms of Use |
|---|---|---|---|---|
| **English** | **TweetEval — Sentiment** | `train_text.txt`, `train_labels.txt`, `val_text.txt`, `val_labels.txt`, `test_text.txt`, `test_labels.txt`, `mapping.txt` | [`cardiffnlp/tweeteval`](https://github.com/cardiffnlp/tweeteval) | Released by TweetEval without additional repository restrictions; subject to upstream source dataset terms (SemEval-2017 Task 4) and Twitter/X data policies. |
| **Hindi** | **HindiMD** | `HindiMD_train.csv`, `HindiMD_dev.csv`, `HindiMD_test.csv` | [IIT Patna AI-NLP-ML Resources](https://www.iitp.ac.in/~ai-nlp-ml/resources.html) ([`HindiMD.zip`](https://www.iitp.ac.in/~ai-nlp-ml/resources/data/HindiMD.zip)) | **Research purposes only.** Citation to Mamta et al. (LREC 2022) is required upon use. |
| **Marathi** | **MahaSent-GT** *(generic tweets subset of L3Cube-MahaSent-MD)* | `tweets-train.csv`, `tweets-valid.csv`, `tweets-test.csv` | [`l3cube-pune/MarathiNLP` (`L3Cube-MahaSent-MD`)](https://github.com/l3cube-pune/MarathiNLP/tree/main/L3Cube-MahaSent-MD) | **CC BY-NC-SA 4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International); released for research and non-commercial purposes only. |

> **Note on repository redistribution:** Because **HindiMD** (research-only) and **MahaSent-GT / L3Cube-MahaSent-MD** (`CC BY-NC-SA 4.0`) impose non-commercial / research-only terms and **TweetEval** derives from Twitter/X posts, any downstream or commercial use of `data/` is prohibited without obtaining appropriate permissions from the original dataset authors and platform rights holders.

---

## 2. Required Dataset Citations

* **TweetEval (English):**  
  F. Barbieri, J. Camacho-Collados, L. Neves, and L. Espinosa-Anke, "TweetEval: Unified benchmark and comparative evaluation for tweet classification," in *Findings of the Association for Computational Linguistics: EMNLP 2020*, pp. 1644–1650, 2020. DOI: [`10.18653/v1/2020.findings-emnlp.148`](https://doi.org/10.18653/v1/2020.findings-emnlp.148).
* **HindiMD (Hindi):**  
  Mamta, A. Ekbal, P. Bhattacharyya, T. Saha, A. Kumar, and S. Srivastava, "HindiMD: A multi-domain corpora for low-resource sentiment analysis," in *Proceedings of the Thirteenth Language Resources and Evaluation Conference (LREC 2022)*, pp. 7061–7070, 2022. ACL Anthology: [`2022.lrec-1.764`](https://aclanthology.org/2022.lrec-1.764/).
* **L3Cube-MahaSent-MD / MahaSent-GT (Marathi):**  
  A. Pingle, A. Vyawahare, I. Joshi, R. Tangsali, and R. Joshi, "L3Cube-MahaSent-MD: A multi-domain Marathi sentiment analysis dataset and transformer models," in *Proceedings of the 37th Pacific Asia Conference on Language, Information and Computation (PACLIC)*, pp. 274–281, 2023. `arXiv:2306.13888`. ACL Anthology: [`2023.paclic-1.28`](https://aclanthology.org/2023.paclic-1.28/). *(This study uses only the `MahaSent-GT` generic Marathi tweets subset.)*

---

## 3. Pretrained Models (Downloaded at Runtime, Not Committed)

* **`bert-base-multilingual-cased` (mBERT):** Hosted on Hugging Face Hub under the **Apache-2.0 License**.
* **`google/muril-base-cased` (MuRIL):** Hosted on Hugging Face Hub under the **Apache-2.0 License**.
