import numba


def jit(func):
    # Numba does not see edits to a cached function's helpers in other files, so a
    # compiled function calls only compiled functions of its own module. Nor does it
    # see a change of the options below: delete the caches, *.nbi and *.nbc, then.
    try:
        return numba.njit(cache=True)(func)
    except RuntimeError:
        # No writable place for the cache: compile again in every process.
        return numba.njit(func)
