
import os
import json
import yaml
import torch
import numpy as np
from tqdm import tqdm
from collections import defaultdict

from utility import Datasets
from models.AesRec import AesRec


class AestheticRecommendationEvaluator:

    
    def __init__(self, model, dataset, device='cuda'):

        self.model = model.to(device)
        self.model.eval()
        self.dataset = dataset
        self.device = device
        
        self.aesthetic_scores = dataset.aesthetic_scores
        self.outfit_scores = self._convert_outfit_scores()
        
        self.aesthetic_median = self._compute_aesthetic_median()
        print(f"✅ 美学得分中位数: {self.aesthetic_median:.2f}")
        
        self.user_history_scores = self._precompute_user_history_scores()
        
    def _convert_outfit_scores(self):
        outfit_scores = {}
        for k, v in self.aesthetic_scores.get('outfit_scores', {}).items():
            outfit_scores[int(k)] = v
        return outfit_scores
    
    def _compute_aesthetic_median(self):
        scores = []
        for outfit_id, outfit_data in self.outfit_scores.items():
            score = outfit_data.get('overall', 0.0)
            scores.append(score)
        return np.median(scores) if scores else 5.0
    
    def _get_outfit_aesthetic_score(self, outfit_id):
        outfit_data = self.outfit_scores.get(int(outfit_id), {})
        return outfit_data.get('overall', 0.0)
    
    def _precompute_user_history_scores(self):
        user_scores = {}
        u_b_graph = self.dataset.graphs[0]
        
        for user_id in range(self.dataset.num_users):
            user_outfits = u_b_graph[user_id].nonzero()[1]
            if len(user_outfits) > 0:
                scores = [self._get_outfit_aesthetic_score(oid) 
                         for oid in user_outfits]
                user_scores[user_id] = np.mean(scores)
            else:
                user_scores[user_id] = 0.0
        
        return user_scores
    
    def _split_aesthetic_groups(self):
        high_group = set()
        low_group = set()
        
        for outfit_id, outfit_data in self.outfit_scores.items():
            score = outfit_data.get('overall', 0.0)
            
            if score >= self.aesthetic_median:
                high_group.add(outfit_id)
            else:
                low_group.add(outfit_id)
        
        print(f"✅ 高美学组套装数: {len(high_group)}")
        print(f"✅ 低美学组套装数: {len(low_group)}")
        
        return high_group, low_group
    
    @torch.no_grad()
    def _generate_recommendations(self, k=80):
    
        print(f"\n{'='*60}")
        print(f"生成Top-{k}推荐...")
        print(f"{'='*60}")
        
        self.model.eval()
        
        rs = self.model.propagate(test=True)
        
        recommendations = {}
        test_loader = self.dataset.test_loader
        
        print(f"处理 {len(test_loader)} 个批次...")
        
        for batch_idx, (users, ground_truth_u_b, train_mask_u_b) in enumerate(
            tqdm(test_loader, desc="生成推荐")
        ):
            users = users.to(self.device)
            train_mask_u_b = train_mask_u_b.to(self.device)
            ground_truth_u_b = ground_truth_u_b.to(self.device)
            
            pred_b = self.model.evaluate(rs, users)
            
            pred_b = pred_b - 1e8 * train_mask_u_b
            
            _, top_indices = torch.topk(pred_b, k, dim=1)
            
            for i, user_id in enumerate(users):
                user_id = user_id.item()
                
                ground_truth = ground_truth_u_b[i].nonzero(as_tuple=True)[0].cpu().tolist()
                
                predictions = top_indices[i].cpu().tolist()
                
                recommendations[user_id] = {
                    'ground_truth': ground_truth,
                    'predictions': predictions
                }
        
        print(f"✅ 为 {len(recommendations)} 个用户生成了推荐")
        return recommendations
    
    def compute_exposure(self, ranking_list, group_items):
        exposure = 0.0
        for rank, outfit_id in enumerate(ranking_list, 1):
            if outfit_id in group_items:
                exposure += 1.0 / rank
        return exposure
    
    def evaluate(self, k_list=[10, 20, 40, 80]):
        print("="*80)
        print(" " * 30 + "开始评估")
        print("="*80)
        
        # 生成推荐
        max_k = max(k_list)
        recommendations = self._generate_recommendations(k=max_k)
        
        # 分组
        high_aesthetic_group, low_aesthetic_group = self._split_aesthetic_groups()
        
        results = {}
    
        for k in k_list:
            print(f"\n{'='*60}")
            print(f"评估K={k}...")
            print(f"{'='*60}")
            
            aesthetic_scores = []
            delta_scores = []
            expo_high_list = []
            expo_low_list = []
            
            for user_id, rec_data in tqdm(recommendations.items(), desc=f"计算K={k}的指标"):
                predictions = rec_data['predictions']
                
                top_k = predictions[:k]
                rec_aesthetic_scores = [self._get_outfit_aesthetic_score(oid) 
                                       for oid in top_k]
                avg_aesthetic_score = np.mean(rec_aesthetic_scores)
                aesthetic_scores.append(avg_aesthetic_score)
                
                user_history_score = self.user_history_scores.get(user_id, 0.0)
                delta_scores.append(avg_aesthetic_score - user_history_score)
                
                expo_high = self.compute_exposure(top_k, high_aesthetic_group)
                expo_low = self.compute_exposure(top_k, low_aesthetic_group)
                expo_high_list.append(expo_high)
                expo_low_list.append(expo_low)
            
            results[f'AestheticScore@{k}'] = np.mean(aesthetic_scores)
            results[f'ΔAestheticScore@{k}'] = np.mean(delta_scores)
            results[f'Expo(Gh)@{k}'] = np.mean(expo_high_list)
            results[f'Expo(Glh)@{k}'] = np.mean(expo_low_list)
            
            avg_expo_high = results[f'Expo(Gh)@{k}']
            avg_expo_low = results[f'Expo(Glh)@{k}']
            if avg_expo_high + avg_expo_low > 0:
                expo_gap = (avg_expo_high - avg_expo_low) / (avg_expo_high + avg_expo_low)
            else:
                expo_gap = 0.0
            results[f'ExpoGap@{k}'] = expo_gap
            
            print(f"✅ AestheticScore@{k}: {results[f'AestheticScore@{k}']:.4f}")
            print(f"✅ ΔAestheticScore@{k}: {results[f'ΔAestheticScore@{k}']:+.4f}")
            print(f"✅ ExpoGap@{k}: {results[f'ExpoGap@{k}']:+.4f}")
        
        return results
    
    def print_results(self, results, k_list=[10, 20, 40, 80]):
        print("\n" + "="*100)
        print(" " * 40 + "评估结果汇总")
        print("="*100)
        
        print("\n【美学得分指标 (Aesthetic Score Metrics)】")
        print(f"{'K':<10} {'AestheticScore@K':<20} {'ΔAestheticScore@K':<20}")
        print(f"{'':10} {'(绝对得分)':<20} {'(相对历史)':<20}")
        print("-" * 50)
        for k in k_list:
            score = results[f'AestheticScore@{k}']
            delta = results[f'ΔAestheticScore@{k}']
            delta_str = f"{delta:+.4f}"
            print(f"{k:<10} {score:<20.4f} {delta_str:<20}")
        
        print("\n【排名曝光指标 (Ranking Exposure Metrics)】")
        print(f"{'K':<10} {'Expo(Gh)@K':<15} {'Expo(Glh)@K':<15} {'ExpoGap@K':<15}")
        print(f"{'':10} {'(高美学组)':<15} {'(低美学组)':<15} {'(差距)':<15}")
        print("-" * 55)
        for k in k_list:
            expo_h = results[f'Expo(Gh)@{k}']
            expo_l = results[f'Expo(Glh)@{k}']
            gap = results[f'ExpoGap@{k}']
            gap_str = f"{gap:+.4f}"
            print(f"{k:<10} {expo_h:<15.4f} {expo_l:<15.4f} {gap_str:<15}")
        
        print("\n" + "="*100)
        
        print("\n【关键发现】")
        k20_aes = results['AestheticScore@20']
        k20_delta = results['ΔAestheticScore@20']
        k20_gap = results['ExpoGap@20']
        history_aes = k20_aes - k20_delta
        
        print(f"1. 推荐列表平均美学得分: {k20_aes:.2f} (历史数据: {history_aes:.2f})")
        
        if history_aes > 0:
            improvement_pct = (k20_delta / history_aes) * 100
            print(f"2. 美学得分提升: {k20_delta:+.2f} ({improvement_pct:+.1f}%)")
        else:
            print(f"2. 美学得分提升: {k20_delta:+.2f}")
        
        print(f"3. 高美学组曝光优势: ExpoGap@20={k20_gap:+.4f}")
        
        if k20_gap > 0:
            print("   → ✅ 模型成功提升了高美学套装的排名曝光")
        elif k20_gap > -0.1:
            print("   → ⚠️  模型对高美学套装的排名提升有限")
        else:
            print("   → ❌ 模型未能有效提升高美学套装的排名")
    
    def save_results(self, results, output_path='evaluation_results.json'):
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        output_data = {
            'metadata': {
                'dataset': self.dataset.name,
                'num_users': self.dataset.num_users,
                'num_bundles': self.dataset.num_bundles,
                'num_items': self.dataset.num_items,
                'aesthetic_median': float(self.aesthetic_median)
            },
            'results': results
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)
        
        print(f"\n✅ 结果已保存到: {output_path}")
    
    def generate_comparison_table(self, results, k_list=[10, 20, 40, 80]):
        print("\n" + "="*120)
        
        print(f"\n{'Model':<15} {'K=10':<25} {'K=20':<25} {'K=40':<25} {'K=80':<25}")
        print(f"{'Metric':<15} {'Aes/ΔAes':<25} {'Aes/ΔAes':<25} {'Aes/ΔAes':<25} {'Aes/ΔAes':<25}")
        print("-" * 115)
        
        row = f"{'AesRec':<15}"
        for k in k_list:
            aes = results[f'AestheticScore@{k}']
            delta = results[f'ΔAestheticScore@{k}']
            row += f" {aes:.2f}/{delta:+.2f}        "
        print(row)
        
        print()
        print(f"{'Model':<15} {'K=10':<25} {'K=20':<25} {'K=40':<25} {'K=80':<25}")
        print(f"{'Metric':<15} {'ExpoGap':<25} {'ExpoGap':<25} {'ExpoGap':<25} {'ExpoGap':<25}")
        print("-" * 115)
        
        row = f"{'AesRec':<15}"
        for k in k_list:
            gap = results[f'ExpoGap@{k}']
            row += f" {gap:+.4f}                  "
        print(row)
        
        print("="*120)


def load_model_from_checkpoint(checkpoint_dir, dataset_conf):
    print("="*60)
    print("加载训练好的模型...")
    print("="*60)
    
    model_files = []
    for root, dirs, files in os.walk(checkpoint_dir):
        for file in files:
            if not file.endswith('.json'):
                model_files.append(os.path.join(root, file))
    
    if not model_files:
        raise FileNotFoundError(f"在 {checkpoint_dir} 中未找到模型文件")
    
    model_path = model_files[0]
    print(f"✅ 找到模型文件: {model_path}")
    
    conf_path = model_path.replace('model', 'conf')
    if not os.path.exists(conf_path):
        conf_dir = os.path.dirname(model_path).replace('model', 'conf')
        if os.path.exists(conf_dir):
            conf_files = [f for f in os.listdir(conf_dir) if not f.startswith('.')]
            if conf_files:
                conf_path = os.path.join(conf_dir, conf_files[0])
    
    print(f"✅ 找到配置文件: {conf_path}")
    
    with open(conf_path, 'r') as f:
        model_conf = json.load(f)
    
    full_conf = {**dataset_conf, **model_conf}
    
    return model_path, full_conf


def main():
    print("🚀" * 30)
    print(" " * 15 + "AesRec美学导向服装推荐系统评估")
    print("🚀" * 30)
    
    config_path = 'config.yaml'
    dataset_name = 'Fashion_100'
    checkpoint_dir = './checkpoints/Fashion_100/AesRec/model'
    output_dir = './evaluation_results'
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"\n✅ 使用设备: {device}")
    
    try:
        print("\n" + "="*60)
        print("加载配置文件...")
        print("="*60)
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        dataset_conf = config[dataset_name]
        dataset_conf['dataset'] = dataset_name
        dataset_conf['device'] = device
        
        print(f"✅ 数据集: {dataset_name}")
        print(f"✅ 数据路径: {dataset_conf['data_path']}")
        
        print("\n" + "="*60)
        print("加载数据集...")
        print("="*60)
        
        dataset = Datasets(dataset_conf)
        
        print(f"✅ 数据集加载完成:")
        print(f"   用户数: {dataset.num_users}")
        print(f"   套装数: {dataset.num_bundles}")
        print(f"   单品数: {dataset.num_items}")
        
        model_path, model_conf = load_model_from_checkpoint(
            checkpoint_dir, dataset_conf
        )
        
        model = AesRec(
            model_conf,
            dataset.graphs,
            dataset.aesthetic_scores,
            dataset.item_categories
        ).to(device)
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        print("✅ 模型加载完成")
        
        evaluator = AestheticRecommendationEvaluator(
            model=model,
            dataset=dataset,
            device=device
        )
        
        k_list = dataset_conf.get('topk', [10, 20, 40, 80])
        results = evaluator.evaluate(k_list=k_list)
        
        evaluator.print_results(results, k_list=k_list)
        
        evaluator.generate_comparison_table(results, k_list=k_list)
            
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f'{dataset_name}_evaluation.json')
        evaluator.save_results(results, output_path)
        
        print("\n" + "✅" * 30)
        print(" " * 20 + "评估完成！")
        print("✅" * 30)
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()