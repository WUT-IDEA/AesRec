# AesRec

AesRec is a dataset for aesthetics-aligned outfit recommendation and fashion aesthetic assessment. It extends outfit-item relationship data with multi-dimensional item-level and outfit-level aesthetic ratings, enabling evaluation of how well recommendation models understand visual appeal, design quality, material texture, wearability, and outfit coordination.

## Contributors

- Wenxin Ye, Wuhan University of Technology, China
- Lin Li, Wuhan University of Technology, China
- Wnag Gao, Jianghan University, China
- Ming Li, York University, Canada / Wuhan University of Technology, China
- Yang Shen, Wuhan University of Technology, China
- Kanghong Wang, Wuhan University of Technology, China
- Jimmy Xiangji Huang, York University, Canada

## Repository Structure

| File or directory | Description |
|---|---|
| `AesRec/` | Main dataset directory. |
| `AesRec/user_item.txt` | User-item interaction records. |
| `AesRec/user_bundle_train.txt` | User-outfit interaction records for the training split. |
| `AesRec/user_bundle_tune.txt` | User-outfit interaction records for the validation/tuning split. |
| `AesRec/user_bundle_test.txt` | User-outfit interaction records for the test split. |
| `AesRec/bundle_item.txt` | Outfit-to-item composition records. |
| `AesRec/item_data.txt` | Item metadata, including category ID, image URL, and product title or description. |
| `AesRec/qwen3_vl_plus.json` | Full Chinese annotation file with numerical ratings and textual rationales. |
| `AesRec/qwen3_vl_plus_en.json` | English-schema benchmark annotation file with IDs and numerical ratings only. |
| `AesRec/prompt.txt` | Chinese aesthetic rating prompt used during annotation. |
| `AesRec/prompt-en.txt` | English version of the aesthetic rating prompt. |
| `AesRec/data_loader.py` | Data loading utilities for interactions, outfit composition, item metadata, and aesthetic scores. |
| `val/polve.csv` | Validation results on an external-source dataset, as described in the paper. |

## Data Files

### Interaction Files

`AesRec/user_item.txt` stores user-item interactions:

```text
user_id	item_id
```

Example:

```text
0	151
0	270
```

`AesRec/user_bundle_train.txt`, `AesRec/user_bundle_tune.txt`, and `AesRec/user_bundle_test.txt` store user-outfit interactions for the train, validation/tuning, and test splits:

```text
user_id	bundle_id
```

Example:

```text
0	348
0	1275
```

### Outfit-Item Composition

`AesRec/bundle_item.txt` stores outfit-to-item membership, one outfit-item pair per line:

```text
bundle_id	item_id
```

Example:

```text
0	3546
0	13168
0	17515
```

### Item Metadata

`AesRec/item_data.txt` stores one item per line:

```text
item_id,category_id,image_url,item_title_or_description
```

Example:

```text
0,17,http://gw.alicdn.com/imgextra/...,TENNCO原创 「霓虹」文艺风牛皮小圆包V型设计粗线斜挎手拎女包
```

The dataset references product images by URL. Please respect the terms of the original image providers when downloading or redistributing images.

### Prompt Files

`AesRec/prompt.txt` contains the Chinese annotation prompt, and `AesRec/prompt-en.txt` provides its English version. These files document the rating dimensions, score anchors, and requested JSON output format used during aesthetic annotation.

### Aesthetic Scoring Results (JSON)

`AesRec/qwen3_vl_plus_en.json` is the recommended annotation file for benchmark evaluation. It is a JSON object keyed by outfit ID, e.g. `"0"`, `"1"`, and each outfit entry uses English field names.

Each outfit contains:

- `item level`: a list of item-level aesthetic ratings.
- `outfit level`: an outfit-level aesthetic rating object.

Each `item level` entry contains:

- `Item-ID`
- `item-level impression`
- `silhouette`
- `chromaticity`
- `materialit`
- `craftsmanship`
- `wearability`

Each `outfit level` object contains:

- `outfit-level impression`
- `silhouette`
- `chromaticity`
- `materialit`
- `craftsmanship`
- `wearability`
- `stylistic synergy`
- `visual harmony`

`AesRec/qwen3_vl_plus.json` is also provided as the full Chinese annotation file. It contains the same numerical ratings together with Chinese textual rationales (`item description` and `outfit description`). The English-schema benchmark file removes these textual rationale fields and keeps only IDs and numerical scores.

Example:

```json
{
  "0": {
    "item level": [
      {
        "Item-ID": "3546",
        "item-level impression": 6,
        "silhouette": 5,
        "chromaticity": 7,
        "materialit": 6,
        "craftsmanship": 5,
        "wearability": 5
      }
    ],
    "outfit level": {
      "outfit-level impression": 6,
      "silhouette": 6,
      "chromaticity": 7,
      "materialit": 5,
      "craftsmanship": 5,
      "wearability": 6,
      "stylistic synergy": 5,
      "visual harmony": 5
    }
  }
}
```

## Rating Dimensions

### Item-Level Dimensions

| English field             | Chinese field                   | Meaning                                                                                 |
| ------------------------- | ------------------------------- | --------------------------------------------------------------------------------------- |
| `item-level impression` | `单品整体吸引力与完成度`      | Overall item attractiveness, completeness, style consistency, and market acceptability. |
| `silhouette`            | `设计与剪裁`                  | Design, cut, proportion, structure, and pattern-making quality.                         |
| `chromaticity`          | `色彩与图案` / `色彩与质感` | Color coordination, visual pattern control, and color-level expressiveness.             |
| `materialit`            | `材质与质感`                  | Material appearance, texture, drape, stiffness, and perceived quality.                  |
| `craftsmanship`         | `工艺与细节`                  | Stitching, joining, trims, finishing, and detail execution.                             |
| `wearability`           | `实用性与舒适度`              | Scenario fit, comfort, durability, and ease of styling.                                 |

### Outfit-Level Dimensions

| English field               | Chinese field              | Meaning                                                                                   |
| --------------------------- | -------------------------- | ----------------------------------------------------------------------------------------- |
| `outfit-level impression` | `套装整体吸引力与完成度` | Overall outfit attractiveness, completeness, style consistency, and market acceptability. |
| `silhouette`              | `设计与剪裁`             | Overall silhouette, proportion, structural balance, and design stability.                 |
| `chromaticity`            | `色彩与图案`             | Overall color coordination, pattern harmony, and visual impact.                           |
| `materialit`              | `材质与质感`             | Overall material expression, texture clarity, and perceived quality.                      |
| `craftsmanship`           | `工艺与细节`             | Overall construction quality, trims, and detail handling.                                 |
| `wearability`             | `实用性与舒适度`         | Outfit-level scenario suitability, ergonomics, and functional practicality.               |
| `stylistic synergy`       | `搭配互补性`             | Complementarity among items in style, color, silhouette, material, and proportion.        |
| `visual harmony`          | `整体协调性`             | Unified style, seasonality, visual rhythm, and target-scenario consistency.               |

All ratings use an integer scale from 1 to 10, where 1 indicates a severe failure and 10 indicates an exemplary or near-ideal result.

## Data Loader

We provide a data loader (data_loader.py) to load relationship data as matrices and aesthetic data as arrays for ease of use.

## Aesthetic Evaluating

We provide the evaluation code (evaluate_aesthetic.py) for two metrics: aesthetic metric and ranking exposure.

## Data Notes

- Outfit IDs and item IDs are stored as strings in JSON files.
- The English-schema file is not a full English translation of the Chinese file. It is a score-only benchmark version with English field names.
- The Chinese file contains textual rationales; the English-schema file intentionally removes these fields for cleaner benchmark use.
- `val/polve.csv` reports validation results on an external-source dataset, as described in the paper.

## Citation

If you use AesRec in your research, please cite it in your paper.

## Contact

For questions, issues, or citation updates, please open a GitHub issue or contact the maintainers listed in the paper.
