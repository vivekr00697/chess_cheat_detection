"""Unit tests for the independent validation split logic."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate_independence as evaluation


def synthetic_data():
    rows = []
    for game_number in range(10):
        label = game_number % 2
        for side in range(2):
            rows.append({
                "game_id": f"game-{game_number}",
                "player_id": f"player-{game_number}-{side}",
                "flagged": label,
                "elo": 1500 + game_number * 10 + side,
                "avg_time": 10.0 + side,
                "time_spread": 2.0,
                "avg_loss": 30.0 + label,
                "best_rate": 0.4,
                "blunder_rate": 0.1,
                "time_cv": 0.2,
                "median_loss": 20.0,
                "max_best_streak": 3,
                "loss_balanced": 25.0,
                "loss_late": 35.0,
            })
    return pd.DataFrame(rows)


class IndependentSplitTests(unittest.TestCase):
    def test_connected_components_join_shared_players_and_games(self):
        frame = pd.DataFrame({
            "player_id": ["p1", "p2", "p2", "p3"],
            "game_id": ["g1", "g1", "g2", "g3"],
        })
        components = evaluation.connected_components(frame)
        self.assertEqual(components.iloc[0], components.iloc[1])
        self.assertEqual(components.iloc[1], components.iloc[2])
        self.assertNotEqual(components.iloc[2], components.iloc[3])

    def test_component_folds_have_no_player_or_game_overlap(self):
        frame = synthetic_data()
        components = evaluation.connected_components(frame)
        splits, reason = evaluation.make_splits(
            frame, "player_and_game_disjoint", components.to_numpy()
        )
        self.assertIsNone(reason)
        self.assertEqual(len(splits), len(evaluation.SEEDS) * evaluation.N_SPLITS)
        for split in splits:
            train = frame.iloc[split["train_idx"]]
            test = frame.iloc[split["test_idx"]]
            self.assertTrue(set(train["player_id"]).isdisjoint(test["player_id"]))
            self.assertTrue(set(train["game_id"]).isdisjoint(test["game_id"]))

    def test_player_protocol_has_no_player_overlap(self):
        frame = synthetic_data()
        splits, reason = evaluation.make_splits(
            frame, "player_disjoint", frame["player_id"].to_numpy()
        )
        self.assertIsNone(reason)
        for split in splits:
            self.assertEqual(split["player_overlap"], 0)

    def test_game_protocol_has_no_game_overlap(self):
        frame = synthetic_data()
        splits, reason = evaluation.make_splits(
            frame, "game_disjoint", frame["game_id"].to_numpy()
        )
        self.assertIsNone(reason)
        for split in splits:
            self.assertEqual(split["game_overlap"], 0)


if __name__ == "__main__":
    unittest.main()
