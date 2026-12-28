import unittest
from unittest import mock

import numpy as np

from drawplayer import SingletonDrawPlayer
from gamestate import GameState
from minimax import Minimax
from montecarlotreesearch import MonteCarloTreeSearch
from montecarlotreesearchnode import MonteCarloTreeSearchNode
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
    def setUp(self):
        np.random.seed(0)

    def test_final_move_is_the_most_visited_not_the_luckiest(self):
        game_state = make_state(np.zeros((3, 3)), turn=1)

        def fake_select(root, c):
            if not root.children.size:
                for action, visits, wins in ((0, 1, 1), (1, 40, 36)):
                    child = MonteCarloTreeSearchNode(game_state.make_move(action), root, action)
                    child.visits, child.wins[game_state.current_player] = visits, wins
                    root.children = np.append(root.children, child)
            return root

        with mock.patch.object(MonteCarloTreeSearchNode, 'select', fake_select):
            self.assertEqual(MonteCarloTreeSearch.get_best_move(game_state, 1), 1)

    def test_search_needs_at_least_one_simulation(self):
        with self.assertRaisesRegex(ValueError, 'at least 1'):
            MonteCarloTreeSearch.get_best_move(make_state(np.zeros((3, 3)), turn=1), 0)

    def test_draw_is_worth_half_a_win(self):
        root = MonteCarloTreeSearchNode(make_state(np.zeros((3, 3)), turn=1), None)
        child = root.expand()
        child.backpropagate(SingletonDrawPlayer)
        child.backpropagate(root.game_state.players[1])
        self.assertEqual(child.win_ratio, 0.25)

    def test_finished_game_is_terminal_before_any_rollout(self):
        won = make_state([[1, 1, 1], [-1, -1, 0], [0, 0, 0]], turn=-1)
        node = MonteCarloTreeSearchNode(won, None)
        self.assertTrue(node.is_terminal)
        self.assertIs(node.select(c=1), node)

    def test_mcts_takes_the_immediate_win(self):
        game_state = make_state([[1, 1, 0], [-1, -1, 0], [0, 0, 0]], turn=1)
        self.assertEqual(MonteCarloTreeSearch.get_best_move(game_state, 200), 2)

    def test_minimax_takes_the_immediate_win(self):
        game_state = make_state([[1, 1, 0], [-1, -1, 0], [0, 0, 0]], turn=1)
        self.assertEqual(Minimax.get_best_move(game_state), 2)


if __name__ == '__main__':
    unittest.main()
