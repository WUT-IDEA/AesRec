# AesRec

## Citation
If you use this dataset, please cite it in your paper.

## Contributors
- Wenxin Ye, Wuhan University of Technology, China
- Lin Li, Wuhan University of Technology, China
- Ming Li, York University, Canada/ Wuhan University of Technology, China
- Yang Shen, Wuhan University of Technology, China
- Kanghong Wang, Wuhan University of Technology, China
- Jimmy Xiangji Huang, York University, Canada

## Data Description
AesRec is a benchmark dataset for aesthetics-aligned outfit recommendation. The data originates from the POG dataset on Alibaba's iFashion (Taobao) platform, and, based on its user interaction and outfit structure, adds multi-dimensional quantitative aesthetic scoring at the item/outfit level.

Each dataset contains files as follows:

### Relationship information
- `user_item.txt`: interaction information between users and items  
  - **format**: `[user_index][\t][item_index]` (one interaction per line)

- `user_bundle_train.txt`: user-bundle interactions for training set  
  - **format**: `[user_index][\t][bundle_index]`

- `user_bundle_tune.txt`: user-bundle interactions for validation/tuning set  
  - **format**: `[user_index][\t][bundle_index]`

- `user_bundle_test.txt`: user-bundle interactions for test set  
  - **format**: `[user_index][\t][bundle_index]`

- `bundle_item.txt`: bundle composition (bundle-to-item membership)  
  - **format**: `[bundle_index][\t][item_index]` (one membership per line)

- `outfit_data.txt`: another compact outfit composition file (outfit-to-items)  
  - **format**: `[outfit_index],[item_index_1];[item_index_2];...`  
  - Example: `0,3548;13185;17533`

### Meta information
- `item_data.txt`: item metadata (CSV-like, comma-separated)  
  - **format**: `item_id,category_id,image_url,title_or_description`  
  - Example: `36504,11,http://...png,yeah jewelry官方店 原创设计首饰...`

### Aesthetic scoring results (JSON)
- `extracted_json_data.json`: aesthetic scoring outputs for outfits and their items  
  - **format**: JSON object keyed by outfit index (string), e.g. `"0"`, `"1"`, ...  
  - Each entry typically contains:
    - `单件服装评分`: list of per-item scores (e.g. `整体评分`, `设计与剪裁`, `色彩与图案`, `材质与质感`, `工艺与细节`, `实用性与舒适度`)
    - `套装整体评分`: overall outfit score (and sub-dimensions such as `搭配互补性`, `整体协调性`)

## Data Loader
We provide a data loader (data_loader.py) to load relationship data as matrices and aesthetic data as arrays for ease of use.


