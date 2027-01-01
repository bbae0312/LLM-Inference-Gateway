"""Fixed memory latency distributions for one gateway process."""
from bisect import bisect_left
from itertools import accumulate


class LatencyHistogram:
    # Milliseconds, inclusive. The final counter holds all larger observations.
    bounds = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2000, 5000,
              10000, 30000, 60000, 120000)

    def __init__(self):
        self._counts = [0] * (len(self.bounds) + 1)

    def observe(self, milliseconds: float) -> None:
        self._counts[bisect_left(self.bounds, milliseconds)] += 1

    def snapshot(self) -> dict:
        totals = list(accumulate(self._counts))
        count = totals.pop()

        def upper(percent):
            if not count:
                return None
            rank = (count * percent + 99) // 100
            index = bisect_left(totals, rank)
            return self.bounds[index] if index < len(self.bounds) else None

        return {
            "count": count,
            "cumulative": [{"le_ms": limit, "count": n}
                           for limit, n in zip(self.bounds, totals)],
            "overflow": self._counts[-1],
            "p50_upper_ms": upper(50),
            "p95_upper_ms": upper(95),
        }
