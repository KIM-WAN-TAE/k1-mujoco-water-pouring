import unittest
import numpy as np
from policy.common.rewards import advantages, quality, rewards


class RewardTests(unittest.TestCase):
    def test_quality_prefers_close_contact(self):
        q = quality([[0, 0, 20], [0.12, 0, 20], [0, 0, 0]])
        np.testing.assert_allclose(q, [1.0, 0.5, 0.25])

    def test_terminal_bonus_only_applies_to_last_action(self):
        events = dict(success=False, closed=None, new_seat=False, false_turn=False)
        samples = [[0, 0, 20]] * 32
        base = rewards(samples, [0, 16], events)
        passed = rewards(samples, [0, 16], dict(events, success=True))
        np.testing.assert_allclose(passed - base, [0, 8])

    def test_gae_discount_preserves_elapsed_time(self):
        def initial(steps, ticks):
            r = np.zeros(steps + 1)
            r[-1] = 1.0
            adv, returns = advantages(r, np.zeros_like(r), step_ticks=ticks)
            np.testing.assert_allclose(returns, adv)
            return adv[0]
        self.assertAlmostEqual(initial(2, 8), initial(1, 16))
