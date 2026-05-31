from surprise import accuracy
from surprise.model_selection import train_test_split
from collections import defaultdict
import numpy as np

class Evaluator:
    def __init__(self, algo, dataset):
        self.algo = algo
        self.dataset = dataset

    def evaluate(self):
        print("Evaluating Advanced Recommendation Metrics...")
        trainset, testset = train_test_split(self.dataset, test_size=0.25)
        self.algo.fit(trainset)
        predictions = self.algo.test(testset)
        
        rmse = accuracy.rmse(predictions, verbose=False)
        mae = accuracy.mae(predictions, verbose=False)
        
        metrics = self.calculate_advanced_metrics(predictions, k=10, threshold=3.5)
        metrics['RMSE'] = rmse
        metrics['MAE'] = mae
        
        print("\n--- Evaluation Report ---")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
            
        return metrics

    def calculate_advanced_metrics(self, predictions, k=10, threshold=3.5):
        user_est_true = defaultdict(list)
        for uid, _, true_r, est, _ in predictions:
            user_est_true[uid].append((est, true_r))

        precisions, recalls, ndcgs, ap, rr = [], [], [], [], []
        
        for uid, user_ratings in user_est_true.items():
            user_ratings.sort(key=lambda x: x[0], reverse=True)
            
            n_rel = sum((true_r >= threshold) for (_, true_r) in user_ratings)
            n_rec_k = sum((est >= threshold) for (est, _) in user_ratings[:k])
            n_rel_and_rec_k = sum(((true_r >= threshold) and (est >= threshold))
                                  for (est, true_r) in user_ratings[:k])
            
            p_at_k = n_rel_and_rec_k / n_rec_k if n_rec_k != 0 else 0
            r_at_k = n_rel_and_rec_k / n_rel if n_rel != 0 else 0
            precisions.append(p_at_k)
            recalls.append(r_at_k)
            
            # NDCG
            dcg = 0
            idcg = 0
            ideal_ratings = sorted([true_r for _, true_r in user_ratings], reverse=True)[:k]
            for i, r in enumerate(ideal_ratings):
                idcg += (2**r - 1) / np.log2(i + 2)
            
            for i, (_, true_r) in enumerate(user_ratings[:k]):
                dcg += (2**true_r - 1) / np.log2(i + 2)
                
            ndcgs.append(dcg / idcg if idcg > 0 else 0)
            
            # Average Precision (AP) for MAP
            hits = 0
            sum_precs = 0
            first_hit = 0
            for i, (est, true_r) in enumerate(user_ratings[:k]):
                if true_r >= threshold and est >= threshold:
                    hits += 1
                    sum_precs += hits / (i + 1.0)
                    if first_hit == 0:
                        first_hit = i + 1
            ap.append(sum_precs / min(len(user_ratings), k) if hits > 0 else 0)
            
            # Reciprocal Rank (MRR)
            rr.append(1.0 / first_hit if first_hit > 0 else 0)

        mean_p = np.mean(precisions)
        mean_r = np.mean(recalls)
        f1 = 2 * (mean_p * mean_r) / (mean_p + mean_r) if (mean_p + mean_r) > 0 else 0
        
        return {
            'Precision@10': mean_p,
            'Recall@10': mean_r,
            'F1@10': f1,
            'NDCG@10': np.mean(ndcgs),
            'MAP@10': np.mean(ap),
            'MRR': np.mean(rr)
        }
