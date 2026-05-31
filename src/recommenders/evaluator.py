from surprise import accuracy
from surprise.model_selection import train_test_split
from collections import defaultdict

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
        
        precisions, recalls = self.precision_recall_at_k(predictions, k=10, threshold=3.5)
        
        # Average precision and recall over all users
        mean_precision = sum(prec for prec in precisions.values()) / len(precisions)
        mean_recall = sum(rec for rec in recalls.values()) / len(recalls)
        
        print(f"Precision@10: {mean_precision:.4f}")
        print(f"Recall@10: {mean_recall:.4f}")
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'Precision@10': mean_precision,
            'Recall@10': mean_recall
        }

    def precision_recall_at_k(self, predictions, k=10, threshold=3.5):
        """Return precision and recall at k metrics for each user"""
        user_est_true = defaultdict(list)
        for uid, _, true_r, est, _ in predictions:
            user_est_true[uid].append((est, true_r))

        precisions = dict()
        recalls = dict()
        for uid, user_ratings in user_est_true.items():
            user_ratings.sort(key=lambda x: x[0], reverse=True)
            n_rel = sum((true_r >= threshold) for (_, true_r) in user_ratings)
            n_rec_k = sum((est >= threshold) for (est, _) in user_ratings[:k])
            n_rel_and_rec_k = sum(((true_r >= threshold) and (est >= threshold))
                                  for (est, true_r) in user_ratings[:k])
            precisions[uid] = n_rel_and_rec_k / n_rec_k if n_rec_k != 0 else 0
            recalls[uid] = n_rel_and_rec_k / n_rel if n_rel != 0 else 0

        return precisions, recalls
