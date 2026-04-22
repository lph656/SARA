```
# SARA: Semantic Anchoring and Representation Alignment for Medical Knowledge Editing

This repository contains the implementation of **SARA**, a framework for medical knowledge editing in large language models, designed to improve **semantic-aware knowledge invocation** and **consistency-aware knowledge injection**.

---

## 📌 Overview

SARA addresses two key challenges in medical knowledge editing:

- **Semantic misalignment** during knowledge invocation  
- **Cross-expression inconsistency** during knowledge injection  

It introduces two core modules:

- **SAR (Semantic Anchored Routing)**: Enables precise knowledge invocation via semantic matching  
- **SCI (Semantic Consistency Injection)**: Improves generalization across diverse expressions  

---

## ⚙️ Environment Setup

Please install dependencies following the base framework (EasyEdit):

​```bash
pip install -r requirements.txt
```

Make sure you have access to the required pretrained models (e.g., Meditron-7B) and datasets.

------

## 🚀 Usage

The main entry scripts are located in:

```
./test/使用方法.txt
```

### 📊 MedVersa Experiments

```
sh run_wise_editing_repeat_1.sh 0 1 medversa_500set ./outputs_repeat
sh run_wise_editing_repeat_2.sh 1 10 medversa_500set ./outputs_repeat
sh run_wise_editing_repeat_3.sh 2 50 medversa_500set ./outputs_repeat
sh run_wise_editing_repeat_4.sh 3 100 medversa_500set ./outputs_repeat
```

### 📊 MedCF++ Experiments

```
sh run_wise_editing_repeat_1.sh 0 1 medcf++_500set ./outputs_repeat
sh run_wise_editing_repeat_2.sh 1 10 medcf++_500set ./outputs_repeat
sh run_wise_editing_repeat_3.sh 2 50 medcf++_500set ./outputs_repeat
sh run_wise_editing_repeat_4.sh 3 100 medcf++_500set ./outputs_repeat
```

------

## 📖 Argument Description

Each script follows the format:

```
sh run_wise_editing_repeat_X.sh <gpu_id> <edit_num> <dataset> <output_dir>
```

| Argument     | Description                                          |
| ------------ | ---------------------------------------------------- |
| `gpu_id`     | GPU index                                            |
| `edit_num`   | Number of edits (1, 10, 50, 100)                     |
| `dataset`    | Dataset name (`medversa_500set` or `medcf++_500set`) |
| `output_dir` | Output directory                                     |

------

## 📂 Output

All results will be saved in:

```
./outputs_repeat
```

Including:

- Editing results
- Evaluation metrics (Efficacy, Generality, Locality)
- Logs

------

## 📊 Supported Datasets

- **MedVersa**: Diverse medical QA dataset
- **MedCF++**: Pharmacology-focused dataset

------

## 📈 Evaluation Metrics

- **Efficacy (Eff.)**: Accuracy of edited knowledge
- **Generality (Gen.)**: Performance on paraphrased inputs
- **Locality (Loc.)**: Preservation of unrelated knowledge
- **Avg.**: Average of the above

------

## ⚠️ Notes

- Recommended GPU memory ≥ 24GB
- Large-scale edits (50 / 100) may take longer time
- Dataset and model paths may require manual configuration

------

## ⭐ Acknowledgement

This project is built upon the **EasyEdit** framework and is inspired by the **WISE** method for lifelong model editing. We thank the original authors for their open-source contributions.

- EasyEdit: https://github.com/zjunlp/EasyEdit
- WISE: https://github.com/zjunlp/WISE

Our implementation extends WISE by incorporating **Semantic Anchored Routing (SAR)** and **Semantic Consistency Injection (SCI)**.