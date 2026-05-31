from surprise import accuracy
from surprise.model_selection import train_test_split
from collections import defaultdict
import numpy as np

class Evaluator:
    def __init__(self, algo, dataset):
        self.algo = algo
        self.dataset = dataset

    def evaluate(self):
        print("Evaluating model...")
        trainset, testset = train_test_split(self.dataset, test_size=0.25)
        self.algo.fit(trainset)
        predictions = self.algo.test(testset)
        
        rmse = accuracy.rmse(predictions, verbose=True)
        mae = accuracy.mae(predictions, verbose=True)
        
        precisions, recalls, ndcgs = self.metrics_at_k(predictions, k=10, threshold=3.5)
        
        mean_precision = np.mean(list(precisions.values()))
        mean_recall = np.mean(list(recalls.values()))
        mean_ndcg = np.mean(list(ndcgs.values()))
        f1_score = 2 * (mean_precision * mean_recall) / (mean_precision + mean_recall) if (mean_precision + mean_recall) > 0 else 0
        
        print(f"Precision@10: {mean_precision:.4f}")
        print(f"Recall@10:    {mean_recall:.4f}")
        print(f"F1@10:        {f1_score:.4f}")
        print(f"NDCG@10:      {mean_ndcg:.4f}")
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'Precision@10': mean_precision,
            'Recall@10': mean_recall,
            'F1@10': f1_score,
            'NDCG@10': mean_ndcg
        }

    def metrics_at_k(self, predictions, k=10, threshold=3.5):
        user_est_true = defaultdict(list)
        for uid, _, true_r, est, _ in predictions:
            user_est_true[uid].append((est, true_r))

        precisions, recalls, ndcgs = {}, {}, {}
        for uid, user_ratings in user_est_true.items():
            user_ratings.sort(key=lambda x: x[0], reverse=True)
            
            n_rel = sum((true_r >= threshold) for (_, true_r) in user_ratings)
            n_rec_k = sum((est >= threshold) for (est, _) in user_ratings[:k])
            n_rel_and_rec_k = sum(((true_r >= threshold) and (est >= threshold))
                                  for (est, true_r) in user_ratings[:k])
            
            precisions[uid] = n_rel_and_rec_k / n_rec_k if n_rec_k != 0 else 0
            recalls[uid] = n_rel_and_rec_k / n_rel if n_rel != 0 else 0
            
            # NDCG Calculation
            dcg = 0
            idcg = 0
            # Ideal IDCG
            ideal_ratings = sorted([true_r for _, true_r in user_ratings], reverse=True)[:k]
            for i, r in enumerate(ideal_ratings):
                idcg += (2**r - 1) / np.log2(i + 2)
            
            # Actual DCG
            for i, (_, true_r) in enumerate(user_ratings[:k]):
                dcg += (2**true_r - 1) / np.log2(i + 2)
                
            ndcgs[uid] = dcg / idcg if idcg > 0 else 0

        return precisions, recalls, ndcgs
