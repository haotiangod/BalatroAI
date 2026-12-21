"""Training-only counters. Never returned to the policy or replay buffer."""
import csv
import numpy as np


class EpisodeMeter:
    fields = ("steps", "skips", "clears", "shops", "plays", "discards", "moves",
              "draw_rows", "lookahead_rows", "hand_searches", "joker_searches",
              "first_skip", "second_skip", "max_ante", "last_blind")

    def __init__(self, root, n):
        self.path = root / "outcomes.csv"
        self.data = np.zeros((n, len(self.fields)), dtype=np.int64)
        self.returns = np.zeros(n, dtype=np.float64)
        self.pending = []
        self.prev_shop = np.zeros(n, dtype=bool)
        if not self.path.exists():
            self.pending.append(("batch_step", "final_ante", "won", "truncated", "return", *self.fields))

    def before(self, obs, action):
        g, pv, sub = obs["global"], obs["g_pv"], obs["sub_play"]
        a = self.data
        a[:, 0] += 1
        a[:, 1] += action == 1
        a[:, 4] += action == 2
        a[:, 5] += action == 3
        a[:, 6] += np.isin(action, (7, 16, 18))
        a[:, 7] += (sub[:, :, 12] > 0).sum(1)
        a[:, 8] += (sub[:, :, 27] > 0).sum(1)
        a[:, 9] += pv[:, 24] > 0
        a[:, 10] += pv[:, 38] > 0
        ante = np.rint(g[:, 17] * g[:, 20] * 8).astype(np.int64)
        for j in range(2):
            a[:, 11+j] |= ((ante == 1) & (action == 1) & (g[:, 6+j] > 0))
        a[:, 13] = np.maximum(a[:, 13], ante)
        live = g[:, 9] > 0
        a[live, 14] = 1 + g[live, 10:13].argmax(1)
        self.shop = g[:, 3] > 0

    def after(self, step, arrays, done):
        self.returns += arrays["reward"]
        self.data[:, 2] += arrays["blind_cleared"] > 0
        # Count transitions into a shop, including returning from a pack.
        self.data[:, 3] += self.shop & ~self.prev_shop
        self.prev_shop = self.shop & ~done
        for i in np.flatnonzero(done):
            self.pending.append((step, int(arrays["final_ante"][i]), int(arrays["final_won"][i]),
                                 int(arrays["truncated"][i]), round(self.returns[i], 7), *self.data[i]))
        self.data[done] = 0
        self.returns[done] = 0

    def flush(self):
        with self.path.open("a", newline="", encoding="utf8") as f:
            csv.writer(f).writerows(self.pending)
        self.pending.clear()

