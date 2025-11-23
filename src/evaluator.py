"""
Evaluation Metrics for Image Captioning
Implements BLEU, METEOR, ROUGE, and CIDEr metrics
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import Counter
import re
import math


class CaptionEvaluator:
    """Evaluator for image captioning metrics"""

    def __init__(self):
        """Initialize the evaluator"""
        pass

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Simple tokenization"""
        return re.findall(r'\w+', text.lower())

    def bleu_score(
        self,
        reference: str,
        candidate: str,
        n: int = 4,
        weights: Tuple[float] = None
    ) -> float:
        """
        Calculate BLEU score

        Args:
            reference: Ground truth caption
            candidate: Generated caption
            n: Maximum n-gram size (default: 4)
            weights: Weights for n-grams (default: uniform)

        Returns:
            BLEU score (0-1)
        """
        if weights is None:
            weights = tuple([1.0 / n] * n)

        ref_tokens = self.tokenize(reference)
        cand_tokens = self.tokenize(candidate)

        # Calculate brevity penalty
        ref_len = len(ref_tokens)
        cand_len = len(cand_tokens)

        if cand_len == 0:
            return 0.0

        if cand_len > ref_len:
            bp = 1.0
        else:
            bp = math.exp(1 - ref_len / cand_len)

        # Calculate n-gram precisions
        precisions = []
        for i in range(1, n + 1):
            ref_ngrams = self._get_ngrams(ref_tokens, i)
            cand_ngrams = self._get_ngrams(cand_tokens, i)

            if len(cand_ngrams) == 0:
                precisions.append(0.0)
                continue

            # Count matches
            matches = 0
            for ngram in cand_ngrams:
                if ngram in ref_ngrams:
                    matches += min(cand_ngrams[ngram], ref_ngrams[ngram])

            precision = matches / sum(cand_ngrams.values())
            precisions.append(precision)

        # Calculate geometric mean
        if min(precisions) == 0:
            return 0.0

        log_precisions = [w * math.log(p) for w, p in zip(weights, precisions)]
        geo_mean = math.exp(sum(log_precisions))

        return bp * geo_mean

    def _get_ngrams(self, tokens: List[str], n: int) -> Counter:
        """Get n-grams from tokens"""
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i + n])
            ngrams.append(ngram)
        return Counter(ngrams)

    def meteor_score(self, reference: str, candidate: str) -> float:
        """
        Simplified METEOR score

        Args:
            reference: Ground truth caption
            candidate: Generated caption

        Returns:
            METEOR score (0-1)
        """
        ref_tokens = set(self.tokenize(reference))
        cand_tokens = set(self.tokenize(candidate))

        if len(cand_tokens) == 0:
            return 0.0

        # Calculate matches
        matches = len(ref_tokens & cand_tokens)

        # Precision and recall
        precision = matches / len(cand_tokens) if len(cand_tokens) > 0 else 0
        recall = matches / len(ref_tokens) if len(ref_tokens) > 0 else 0

        # F-mean (harmonic mean with recall weighted higher)
        alpha = 0.9  # Weight for recall
        if precision + recall == 0:
            return 0.0

        fmean = (precision * recall) / (alpha * precision + (1 - alpha) * recall)

        return fmean

    def rouge_l_score(self, reference: str, candidate: str) -> float:
        """
        Calculate ROUGE-L score (Longest Common Subsequence)

        Args:
            reference: Ground truth caption
            candidate: Generated caption

        Returns:
            ROUGE-L F1 score (0-1)
        """
        ref_tokens = self.tokenize(reference)
        cand_tokens = self.tokenize(candidate)

        if len(ref_tokens) == 0 or len(cand_tokens) == 0:
            return 0.0

        # Calculate LCS length
        lcs_length = self._lcs_length(ref_tokens, cand_tokens)

        # Precision and recall
        precision = lcs_length / len(cand_tokens) if len(cand_tokens) > 0 else 0
        recall = lcs_length / len(ref_tokens) if len(ref_tokens) > 0 else 0

        # F1 score
        if precision + recall == 0:
            return 0.0

        f1 = 2 * precision * recall / (precision + recall)

        return f1

    def _lcs_length(self, seq1: List[str], seq2: List[str]) -> int:
        """Calculate longest common subsequence length"""
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i - 1] == seq2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        return dp[m][n]

    def cider_score(
        self,
        reference: str,
        candidate: str,
        n: int = 4,
        sigma: float = 6.0
    ) -> float:
        """
        Simplified CIDEr score (Consensus-based Image Description Evaluation)

        Args:
            reference: Ground truth caption
            candidate: Generated caption
            n: Maximum n-gram size
            sigma: Gaussian penalty parameter

        Returns:
            CIDEr score
        """
        ref_tokens = self.tokenize(reference)
        cand_tokens = self.tokenize(candidate)

        if len(cand_tokens) == 0:
            return 0.0

        scores = []

        for i in range(1, n + 1):
            ref_ngrams = self._get_ngrams(ref_tokens, i)
            cand_ngrams = self._get_ngrams(cand_tokens, i)

            # TF-IDF weighting (simplified)
            ref_vec = self._tfidf_vector(ref_ngrams)
            cand_vec = self._tfidf_vector(cand_ngrams)

            # Cosine similarity
            similarity = self._cosine_similarity(ref_vec, cand_vec)
            scores.append(similarity)

        # Average over n-gram sizes
        return np.mean(scores) if scores else 0.0

    def _tfidf_vector(self, ngram_counts: Counter) -> Dict:
        """Simple TF-IDF vector"""
        total = sum(ngram_counts.values())
        if total == 0:
            return {}

        tfidf = {}
        for ngram, count in ngram_counts.items():
            tf = count / total
            # Simplified IDF (would need document collection for real IDF)
            idf = 1.0
            tfidf[ngram] = tf * idf

        return tfidf

    def _cosine_similarity(self, vec1: Dict, vec2: Dict) -> float:
        """Calculate cosine similarity between two vectors"""
        if not vec1 or not vec2:
            return 0.0

        # Get common keys
        common_keys = set(vec1.keys()) & set(vec2.keys())

        if not common_keys:
            return 0.0

        # Calculate dot product
        dot_product = sum(vec1[k] * vec2[k] for k in common_keys)

        # Calculate magnitudes
        mag1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
        mag2 = math.sqrt(sum(v ** 2 for v in vec2.values()))

        if mag1 == 0 or mag2 == 0:
            return 0.0

        return dot_product / (mag1 * mag2)

    def evaluate(
        self,
        reference: str,
        candidate: str
    ) -> Dict[str, float]:
        """
        Evaluate caption with all metrics

        Args:
            reference: Ground truth caption
            candidate: Generated caption

        Returns:
            Dictionary of all metric scores
        """
        return {
            'BLEU-1': self.bleu_score(reference, candidate, n=1),
            'BLEU-2': self.bleu_score(reference, candidate, n=2),
            'BLEU-3': self.bleu_score(reference, candidate, n=3),
            'BLEU-4': self.bleu_score(reference, candidate, n=4),
            'METEOR': self.meteor_score(reference, candidate),
            'ROUGE-L': self.rouge_l_score(reference, candidate),
            'CIDEr': self.cider_score(reference, candidate)
        }

    def evaluate_batch(
        self,
        references: List[str],
        candidates: List[str]
    ) -> Dict[str, float]:
        """
        Evaluate a batch of captions

        Args:
            references: List of ground truth captions
            candidates: List of generated captions

        Returns:
            Dictionary of average metric scores
        """
        assert len(references) == len(candidates), "Mismatched lengths"

        all_scores = []
        for ref, cand in zip(references, candidates):
            scores = self.evaluate(ref, cand)
            all_scores.append(scores)

        # Average scores
        avg_scores = {}
        for metric in all_scores[0].keys():
            avg_scores[metric] = np.mean([s[metric] for s in all_scores])

        return avg_scores


def demo():
    """Demo function to test evaluation metrics"""
    print("=" * 80)
    print("Caption Evaluation Metrics Demo")
    print("=" * 80)

    evaluator = CaptionEvaluator()

    # Test cases
    test_cases = [
        {
            "reference": "a cat sitting on a red chair in a cozy room",
            "candidate": "a cat sitting on a chair in a room",
            "description": "Good match"
        },
        {
            "reference": "a cat sitting on a red chair in a cozy room",
            "candidate": "a dog playing in the park",
            "description": "Poor match"
        },
        {
            "reference": "a cartoon character flying through the sky with colorful balloons",
            "candidate": "a cartoon character with balloons flying in the sky",
            "description": "Word reordering"
        }
    ]

    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"Test Case {i}: {test['description']}")
        print(f"{'='*80}")
        print(f"\nReference: {test['reference']}")
        print(f"Candidate: {test['candidate']}")

        scores = evaluator.evaluate(test['reference'], test['candidate'])

        print("\nScores:")
        for metric, score in scores.items():
            print(f"  {metric:10s}: {score:.4f}")


if __name__ == "__main__":
    demo()
