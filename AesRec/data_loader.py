

import os
import json
import numpy as np
import scipy.sparse as sp
from typing import Dict, Tuple, Optional


class AesRecDataLoader:
    
    def __init__(self, data_dir: str = None, verbose: bool = True):
        
        if data_dir is None:

            script_dir = os.path.dirname(os.path.abspath(__file__))
            data_dir = os.path.join(script_dir, 'AesRec')
        
        self.data_dir = data_dir
        self.verbose = verbose
        

        self.num_users = None
        self.num_bundles = None
        self.num_items = None
        

        self.user_item_matrix = None
        self.user_bundle_train_matrix = None
        self.user_bundle_tune_matrix = None
        self.user_bundle_test_matrix = None
        self.bundle_item_matrix = None
        

        self.outfit_aesthetic_scores = None  
        self.item_aesthetic_scores = None   
        
        if self.verbose:
            print("=" * 80)
            print("AesRec Dataset Data Loader")
            print("=" * 80)
            print(f"📁 数据目录: {self.data_dir}")
    
    def _print_info(self, message: str, level: str = "INFO"):
        """打印信息"""
        if self.verbose:
            prefix = {
                "INFO": "✅",
                "WARNING": "⚠️ ",
                "ERROR": "❌",
                "STAT": "📊"
            }.get(level, "ℹ️ ")
            print(f"{prefix} {message}")
    
    def load_relationship_matrices(self) -> Dict[str, sp.csr_matrix]:

        self._print_info("开始加载关系矩阵...")
        

        self._print_info("加载 user-item 交互矩阵...")
        user_item_pairs = self._load_pairs('user_item.txt')
        self.user_item_matrix = self._pairs_to_matrix(
            user_item_pairs, 
            matrix_type='user_item'
        )
        

        self._print_info("加载 bundle-item 组成矩阵...")
        bundle_item_pairs = self._load_pairs('bundle_item.txt')
        self.bundle_item_matrix = self._pairs_to_matrix(
            bundle_item_pairs,
            matrix_type='bundle_item'
        )
        

        self._print_info("加载 user-bundle 交互矩阵（训练集）...")
        user_bundle_train_pairs = self._load_pairs('user_bundle_train.txt')
        self.user_bundle_train_matrix = self._pairs_to_matrix(
            user_bundle_train_pairs,
            matrix_type='user_bundle'
        )
        
        self._print_info("加载 user-bundle 交互矩阵（验证集）...")
        user_bundle_tune_pairs = self._load_pairs('user_bundle_tune.txt')
        self.user_bundle_tune_matrix = self._pairs_to_matrix(
            user_bundle_tune_pairs,
            matrix_type='user_bundle'
        )
        
        self._print_info("加载 user-bundle 交互矩阵（测试集）...")
        user_bundle_test_pairs = self._load_pairs('user_bundle_test.txt')
        self.user_bundle_test_matrix = self._pairs_to_matrix(
            user_bundle_test_pairs,
            matrix_type='user_bundle'
        )
        

        self._print_statistics()
        
        return {
            'user_item': self.user_item_matrix,
            'user_bundle_train': self.user_bundle_train_matrix,
            'user_bundle_tune': self.user_bundle_tune_matrix,
            'user_bundle_test': self.user_bundle_test_matrix,
            'bundle_item': self.bundle_item_matrix
        }
    
    def _load_pairs(self, filename: str) -> list:
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        pairs = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) >= 2:
                    pairs.append((int(parts[0]), int(parts[1])))
        
        return pairs
    
    def _pairs_to_matrix(self, pairs: list, matrix_type: str) -> sp.csr_matrix:
        if not pairs:
            raise ValueError(f"没有找到 {matrix_type} 的数据对")
        
        pairs_array = np.array(pairs, dtype=np.int32)
        
        if matrix_type == 'user_item':
            max_user = pairs_array[:, 0].max()
            max_item = pairs_array[:, 1].max()
            if self.num_users is None:
                self.num_users = max_user + 1
            if self.num_items is None:
                self.num_items = max_item + 1
            shape = (self.num_users, self.num_items)
            
        elif matrix_type == 'bundle_item':
            max_bundle = pairs_array[:, 0].max()
            max_item = pairs_array[:, 1].max()
            if self.num_bundles is None:
                self.num_bundles = max_bundle + 1
            if self.num_items is None:
                self.num_items = max_item + 1
            shape = (self.num_bundles, self.num_items)
            
        elif matrix_type == 'user_bundle':
            max_user = pairs_array[:, 0].max()
            max_bundle = pairs_array[:, 1].max()
            if self.num_users is None:
                self.num_users = max_user + 1
            if self.num_bundles is None:
                self.num_bundles = max_bundle + 1
            shape = (self.num_users, self.num_bundles)
        else:
            raise ValueError(f"未知的矩阵类型: {matrix_type}")
        
        values = np.ones(len(pairs), dtype=np.float32)
        matrix = sp.coo_matrix(
            (values, (pairs_array[:, 0], pairs_array[:, 1])),
            shape=shape
        ).tocsr()
        
        return matrix
    
    def _print_statistics(self):
        if not self.verbose:
            return
        
        self._print_info("数据统计信息:", "STAT")
        print(f"  👥 用户数: {self.num_users:,} (从关系矩阵推断: max_user_index + 1)")
        print(f"  📦 套装数: {self.num_bundles:,} (从关系矩阵推断: max_bundle_index + 1)")
        print(f"  👕 单品数: {self.num_items:,} (从关系矩阵推断: max_item_index + 1)")
        
        item_data_path = os.path.join(self.data_dir, 'item_data.txt')
        if os.path.exists(item_data_path):
            with open(item_data_path, 'r', encoding='utf-8') as f:
                item_data_lines = len([l for l in f if l.strip()])
            print(f"  📄 item_data.txt 行数: {item_data_lines:,}")
            if item_data_lines != self.num_items:
                print(f"     ⚠️  注意: item_data.txt 行数与推断的单品数不同（item_id可能不连续）")
        print()
        
        print("  📊 矩阵密度:")
        if self.user_item_matrix is not None:
            density = self.user_item_matrix.nnz / (self.num_users * self.num_items)
            print(f"    user-item: {density:.6f} ({self.user_item_matrix.nnz:,} 个交互)")
        
        if self.bundle_item_matrix is not None:
            density = self.bundle_item_matrix.nnz / (self.num_bundles * self.num_items)
            print(f"    bundle-item: {density:.6f} ({self.bundle_item_matrix.nnz:,} 个关系)")
        
        if self.user_bundle_train_matrix is not None:
            density = self.user_bundle_train_matrix.nnz / (self.num_users * self.num_bundles)
            print(f"    user-bundle (train): {density:.6f} ({self.user_bundle_train_matrix.nnz:,} 个交互)")
        
        if self.user_bundle_tune_matrix is not None:
            density = self.user_bundle_tune_matrix.nnz / (self.num_users * self.num_bundles)
            print(f"    user-bundle (tune): {density:.6f} ({self.user_bundle_tune_matrix.nnz:,} 个交互)")
        
        if self.user_bundle_test_matrix is not None:
            density = self.user_bundle_test_matrix.nnz / (self.num_users * self.num_bundles)
            print(f"    user-bundle (test): {density:.6f} ({self.user_bundle_test_matrix.nnz:,} 个交互)")
        print()
    
    def load_aesthetic_scores(self) -> Dict[str, np.ndarray]:
        self._print_info("开始加载美学评分数据...")
        
        json_path = os.path.join(self.data_dir, 'extracted_json_data.json')
        if not os.path.exists(json_path):
            self._print_info(f"美学评分文件不存在: {json_path}", "WARNING")
            return {}
        
        with open(json_path, 'r', encoding='utf-8') as f:
            aesthetic_data = json.load(f)
        
        if self.num_bundles is None:
            max_outfit_id = max(int(k) for k in aesthetic_data.keys())
            self.num_bundles = max_outfit_id + 1
            self._print_info(f"从美学评分数据推断套装数: {self.num_bundles:,}")
        
        outfit_dimensions = ['整体评分', '设计与剪裁', '色彩与图案', '材质与质感', 
                            '工艺与细节', '实用性与舒适度', '搭配互补性', '整体协调性']
        item_dimensions = ['整体评分', '设计与剪裁', '色彩与图案', '材质与质感', 
                          '工艺与细节', '实用性与舒适度']
        
        outfit_scores_dict = {}  
        outfit_scores_multi_dim = {}  
        item_scores_dict = {}  
        item_scores_multi_dim = {}  
        item_score_counts = {}  
        
        for outfit_id_str, outfit_data in aesthetic_data.items():
            outfit_id = int(outfit_id_str)
            
            if '套装整体评分' in outfit_data:
                outfit_score_data = outfit_data['套装整体评分']
                overall_score = outfit_score_data.get('整体评分', 0.0)
                outfit_scores_dict[outfit_id] = float(overall_score)
                
                outfit_scores_multi_dim[outfit_id] = {}
                for dim in outfit_dimensions:
                    if dim in outfit_score_data:
                        outfit_scores_multi_dim[outfit_id][dim] = float(outfit_score_data[dim])
            
            if '单件服装评分' in outfit_data:
                for item_score_data in outfit_data['单件服装评分']:
                    item_id = int(item_score_data.get('服装ID', -1))
                    if item_id >= 0:
                        item_overall_score = float(item_score_data.get('整体评分', 0.0))
                        
                        if item_id not in item_scores_multi_dim:
                            item_scores_multi_dim[item_id] = {dim: [] for dim in item_dimensions}
                            item_score_counts[item_id] = 0
                        
                        for dim in item_dimensions:
                            if dim in item_score_data:
                                item_scores_multi_dim[item_id][dim].append(float(item_score_data[dim]))
                        
                        if item_id in item_scores_dict:
                            item_scores_dict[item_id] += item_overall_score
                        else:
                            item_scores_dict[item_id] = item_overall_score
                        
                        item_score_counts[item_id] += 1
        
        for item_id in item_scores_multi_dim.keys():
            for dim in item_dimensions:
                if item_scores_multi_dim[item_id][dim]:
                    item_scores_multi_dim[item_id][dim] = sum(item_scores_multi_dim[item_id][dim]) / len(item_scores_multi_dim[item_id][dim])
                else:
                    item_scores_multi_dim[item_id][dim] = 0.0
            
            if item_score_counts[item_id] > 1:
                item_scores_dict[item_id] = item_scores_dict[item_id] / item_score_counts[item_id]
        
        outfit_scores_array = np.zeros(self.num_bundles, dtype=np.float32)
        for outfit_id, score in outfit_scores_dict.items():
            if outfit_id < self.num_bundles:
                outfit_scores_array[outfit_id] = score
        
        if self.num_items is None:
            if item_scores_dict:
                unique_item_count = len(item_scores_dict)
                max_item_id = max(item_scores_dict.keys())
                self.num_items = unique_item_count  
                self._print_info(f"从美学评分数据推断单品数: {self.num_items:,} (实际唯一item数量, 最大item索引: {max_item_id}, 索引不连续)")
            else:
                self.num_items = 0
                self._print_info("从美学评分数据推断单品数: 0 (未找到item评分数据)")
        
        max_item_id = max(item_scores_dict.keys()) if item_scores_dict else 0
        array_size = max_item_id + 1
        
        item_scores_array = np.zeros(array_size, dtype=np.float32)
        for item_id, score in item_scores_dict.items():
            if item_id < array_size:
                item_scores_array[item_id] = score
        
        self.outfit_aesthetic_scores = outfit_scores_dict
        self.item_aesthetic_scores = item_scores_dict
        
        num_outfits_with_scores = np.sum(outfit_scores_array > 0)
        num_items_with_scores = np.sum(item_scores_array > 0)
        
        items_in_multiple_outfits = sum(1 for count in item_score_counts.values() if count > 1)
        total_item_appearances = sum(item_score_counts.values())
        
        self._print_info("美学评分统计:", "STAT")
        print(f"  🎨 有评分的套装数: {num_outfits_with_scores:,} / {self.num_bundles:,} ({100*num_outfits_with_scores/self.num_bundles:.2f}%)")
        print(f"  🎨 有评分的单品数: {num_items_with_scores:,} / {self.num_items:,} ({100*num_items_with_scores/self.num_items:.2f}%)")
        print(f"  📦 单品总出现次数: {total_item_appearances:,} (平均每个单品出现在 {total_item_appearances/num_items_with_scores:.2f} 个套装中)")
        print(f"  🔄 在多个套装中出现的单品数: {items_in_multiple_outfits:,} (评分取平均值)")
        if num_outfits_with_scores > 0:
            print(f"  📊 套装平均美学评分: {np.mean(outfit_scores_array[outfit_scores_array > 0]):.2f}")
        if num_items_with_scores > 0:
            print(f"  📊 单品平均美学评分: {np.mean(item_scores_array[item_scores_array > 0]):.2f}")
        
        print(f"\n  📐 套装评分维度 ({len(outfit_dimensions)}个): {', '.join(outfit_dimensions)}")
        print(f"  📐 单品评分维度 ({len(item_dimensions)}个): {', '.join(item_dimensions)}")
        
        if 0 in outfit_scores_multi_dim:
            print(f"\n  📋 示例 - 套装0的所有维度评分:")
            for dim, score in outfit_scores_multi_dim[0].items():
                print(f"     {dim}: {score:.2f}")
        
        print()
        
        return {
            'outfit_scores': outfit_scores_array,
            'item_scores': item_scores_array,
            'outfit_scores_dict': outfit_scores_dict,
            'item_scores_dict': item_scores_dict,
            'outfit_scores_multi_dim': outfit_scores_multi_dim,
            'item_scores_multi_dim': item_scores_multi_dim
        }
    
    def load_all(self) -> Dict:
        self._print_info("=" * 80)
        self._print_info("开始加载完整数据集...")
        self._print_info("=" * 80)
        
        matrices = self.load_relationship_matrices()
        
        aesthetic_scores = self.load_aesthetic_scores()
        
        self._print_info("=" * 80)
        self._print_info("数据加载完成！")
        self._print_info("=" * 80)
        
        return {
            'matrices': matrices,
            'aesthetic_scores': aesthetic_scores,
            'num_users': self.num_users,
            'num_bundles': self.num_bundles,
            'num_items': self.num_items
        }

def main():
    
    loader = AesRecDataLoader(verbose=True)
    
    data = loader.load_all()
    
    # 使用示例
    print("\n" + "=" * 80)
    print("数据使用示例:")
    print("=" * 80)
    
    matrices = data['matrices']
    aesthetic_scores = data['aesthetic_scores']
    
    print("\n1. 访问关系矩阵:")
    print(f"   user_item 矩阵形状: {matrices['user_item'].shape}")
    print(f"   bundle_item 矩阵形状: {matrices['bundle_item'].shape}")
    print(f"   user_bundle_train 矩阵形状: {matrices['user_bundle_train'].shape}")
    
    print("\n2. 访问美学评分数组（整体评分维度）:")
    if aesthetic_scores:
        print(f"   outfit_scores 数组形状: {aesthetic_scores['outfit_scores'].shape}")
        print(f"   item_scores 数组形状: {aesthetic_scores['item_scores'].shape}")
        print(f"   示例：套装0的整体美学评分 = {aesthetic_scores['outfit_scores'][0]:.2f}")
    
    print("\n3. 访问多维度美学评分:")
    if aesthetic_scores and 'outfit_scores_multi_dim' in aesthetic_scores:
        if 0 in aesthetic_scores['outfit_scores_multi_dim']:
            print(f"   套装0的所有维度评分:")
            for dim, score in aesthetic_scores['outfit_scores_multi_dim'][0].items():
                print(f"     {dim}: {score:.2f}")
    
    print("\n4. 示例：获取用户0交互的所有套装")
    user_id = 0
    user_bundles = matrices['user_bundle_train'][user_id].nonzero()[1]
    print(f"   用户 {user_id} 在训练集中交互了 {len(user_bundles)} 个套装")
    if len(user_bundles) > 0:
        print(f"   前5个套装ID: {user_bundles[:5]}")
        if aesthetic_scores:
            scores = [aesthetic_scores['outfit_scores'][b] for b in user_bundles[:5] if b < len(aesthetic_scores['outfit_scores'])]
            if scores:
                print(f"   对应的整体美学评分: {[f'{s:.2f}' for s in scores]}")
    
    print("\n" + "✅" * 40)
    print(" " * 30 + "示例完成！")
    print("✅" * 40 + "\n")


if __name__ == "__main__":
    main()

