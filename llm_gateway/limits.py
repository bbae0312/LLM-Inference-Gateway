"""Bound active and waiting requests within one server process."""
import asyncio
import math
from contextlib import asynccontextmanager
from time import perf_counter


class Overloaded(Exception):
    pass


class RequestExpired(Exception):
    """The shared queue and generation budget has run out."""


class RequestBudget:
    def __init__(self, seconds):
        self.loop = asyncio.get_running_loop()
        self.deadline = None if seconds is None else self.loop.time() + seconds

    def check(self):
        if self.deadline is not None and self.loop.time() >= self.deadline:
            raise RequestExpired()

    @asynccontextmanager
    async def enforce(self):
        """Use the same absolute cutoff for each wait, without timing out SSE writes."""
        self.check()
        timer = asyncio.timeout_at(self.deadline)
        try:
            async with timer:
                yield
        except TimeoutError:
            if timer.expired():
                raise RequestExpired() from None
            raise
        self.check()


class Admission:
    def __init__(self, concurrency, queue_size, queue_timeout):
        if concurrency < 1 or queue_size < 0 or not math.isfinite(queue_timeout) or queue_timeout <= 0:
            raise ValueError("invalid admission limits")
        self.slots = asyncio.Semaphore(concurrency)
        self.queue_size = queue_size
        self.queue_timeout = queue_timeout
        self.active = 0
        self.waiting = 0

    @asynccontextmanager
    async def acquire(self):
        start = perf_counter()
        if self.slots.locked():
            if self.waiting >= self.queue_size:
                raise Overloaded()
            self.waiting += 1
            try:
                async with asyncio.timeout(self.queue_timeout):
                    await self.slots.acquire()
            except TimeoutError:
                raise Overloaded() from None
            finally:
                self.waiting -= 1
        else:
            await self.slots.acquire()

        self.active += 1
        try:
            yield (perf_counter() - start) * 1000
        finally:
            self.active -= 1
            self.slots.release()
