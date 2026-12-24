"""Avoid nested BLAS pools when the transport kernel parallelizes over energy."""
from functools import wraps

from threadpoolctl import threadpool_limits


def single_threaded_blas(function):
    @wraps(function)
    def call(*args, **kwargs):
        with threadpool_limits(limits=1, user_api="blas"):
            return function(*args, **kwargs)
    return call
