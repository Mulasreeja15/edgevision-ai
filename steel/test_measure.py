import unittest
import torch
from measure import metrics


class CheckMatching(unittest.TestCase):
    def test_match_and_wrong_class(self):
        truth = dict(
            labels=torch.arange(1, 7),
            boxes=torch.tensor([[i, 0, i + 1, 1] for i in range(6)], dtype=torch.float),
        )
        pred = dict(**truth, scores=torch.ones(6))
        self.assertEqual(metrics([(truth, pred)])["map50"], 1)
        pred["labels"] = pred["labels"].roll(1)
        self.assertEqual(metrics([(truth, pred)])["map50"], 0)

    def test_duplicate(self):
        labels = torch.arange(1, 7).repeat_interleave(2)
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [3.0, 3.0, 4.0, 4.0]] * 6)
        truth = dict(labels=labels, boxes=boxes)
        pred = dict(
            labels=labels, boxes=boxes[0:1].repeat(12, 1), scores=torch.ones(12)
        )
        self.assertEqual(metrics([(truth, pred)])["map50"], round(51 / 101, 5))
