import unittest

import numpy as np

from gamestate import GameState
from minimax import Minimax
from montecarlotreesearch import MonteCarloTreeSearch
from player import Player
from rolloutstrategyhelper import RolloutStrategyHelper


def make_state(board, turn):
    p1 = Player('P1', None)
    p2 = Player('P2', None)
    return GameState(np.array([p1, p2]), turn=turn, game_board=np.array(board, dtype=float))


class GameStateTests(unittest.TestCase):
    def test_win_on_full_board_is_not_a_draw(self):
        # P1 completes the top row with the last move; the board is full but P1 won.
        game_state = make_state([[1, 1, 1], [-1, -1, 1], [1, -1, -1]], turn=-1)
        self.assertTrue(game_state.is_game_over)
        self.assertEqual(game_state.winner.name, 'P1')

    def test_full_board_without_winner_is_a_draw(self):
        game_state = make_state([[1, -1, 1], [1, -1, -1], [-1, 1, 1]], turn=-1)
        self.assertTrue(game_state.is_game_over)
        self.assertEqual(game_state.winner.name, 'Draw')

    def test_game_in_progress_has_no_winner(self):
        game_state = make_state([[1, 0, 0], [0, -1, 0], [0, 0, 0]], turn=1)
        self.assertFalse(game_state.is_game_over)
        self.assertIsNone(game_state.winner)


class RolloutStrategyTests(unittest.TestCase):
    def test_takes_winning_diagonal_move(self):
        game_state = make_state([[1, 0, 0], [0, 1, 0], [0, 0, 0]], turn=1)
        self.assertEqual(RolloutStrategyHelper.get_heuristic_move(game_state), 8)

    def test_takes_winning_inverse_diagonal_move(self):
        game_state = make_state([[0, 0, 1], [0, 1, 0], [0, 0, 0]], turn=1)
        self.assertEqual(RolloutStrategyHelper.get_heuristic_move(game_state), 6)

    def test_blocks_opponent_diagonal(self):
        game_state = make_state([[-1, 0, 0], [0, -1, 0], [0, 0, 0]], turn=1)
        self.assertEqual(RolloutStrategyHelper.get_defensive_move(game_state), 8)


class SearchTests(unittest.TestCase):
    def test_mcts_takes_the_immediate_win(self):
        game_state = make_state([[1, 1, 0], [-1, -1, 0], [0, 0, 0]], turn=1)
        self.assertEqual(MonteCarloTreeSearch.get_best_move(game_state, 200), 2)

    def test_minimax_takes_the_immediate_win(self):
        game_state = make_state([[1, 1, 0], [-1, -1, 0], [0, 0, 0]], turn=1)
        self.assertEqual(Minimax.get_best_move(game_state), 2)


if __name__ == '__main__':
    unittest.main()
