"""BLIP idle unload, now over the helper process (SPEC-ADDON-228 item 6, SPEC-ADDON-229 item 11,
invariant I4).

``memory.blip_idle_unload`` governs how long the helper lives after the end of its last
request. The cases are those of the in-process version, each kept as a case over the manager
with an injected clock: the "loaded" state is a live helper, "unload" is the helper process
having exited and been reaped.
"""

from __future__ import annotations

import pytest

from tests.blip_helper_doubles import (
    env,  # noqa: F401
    is_reaped,
    is_running,
    make_image,
    pillow_real,  # noqa: F401
    state_of,
    timed,
    wait_for,
)


def _warm(env):  # noqa: F811
    """A live helper that finished its last request at the clock's current time."""
    manager = env.start_blip()
    assert env.caption(make_image()) is not None
    pid = env.last_pid()
    assert is_running(pid)
    return manager, pid


class TestUnloadModel:
    """SPEC-ADDON-228 item 7: ``unload_model`` asks the manager to stop the helper, without waiting."""

    def test_unload_when_loaded(self, env):  # noqa: F811
        """SPEC-ADDON-228 I4: a live helper is stopped and reaped, and the call does not wait for it."""
        from app.workers import blip

        _, pid = _warm(env)
        env.directive(stop_delay=1.0)

        _, elapsed = timed(blip.unload_model)

        assert elapsed < 0.1
        assert wait_for(lambda: is_reaped(pid), 10), "the helper was not stopped and reaped"

    def test_unload_when_not_loaded_is_safe(self, env):  # noqa: F811
        """SPEC-ADDON-228 I4: with no helper alive, unload does nothing, raises nothing, starts nothing."""
        from app.workers import blip

        env.start_blip()

        blip.unload_model()

        assert env.starts() == []


class TestCheckIdleUnload:
    """SPEC-ADDON-228 item 6 and SPEC-ADDON-229 item 11: ``check_idle_unload``."""

    def test_no_unload_when_timeout_zero(self, env):  # noqa: F811
        """SPEC-ADDON-228 I4: timeout=0 disables idle unload entirely."""
        from app.workers import blip

        env.settings(blip_idle_unload=0)
        _, pid = _warm(env)
        env.clock.advance(10**6)

        blip.check_idle_unload()

        assert not wait_for(lambda: not is_running(pid), 1.0), "a helper was stopped with blip_idle_unload=0"
        assert env.caption(make_image(seed=2)) is not None
        assert len(env.starts()) == 1, "the next caption must be answered by the same helper"

    def test_no_unload_when_not_loaded(self, env):  # noqa: F811
        """SPEC-ADDON-228 I4: skip gracefully when no helper is alive; nothing is started."""
        from app.workers import blip

        env.settings(blip_idle_unload=300)
        env.start_blip()
        env.clock.advance(10**6)

        blip.check_idle_unload()

        assert env.starts() == []

    def test_no_unload_when_recently_used(self, env):  # noqa: F811
        """SPEC-ADDON-228 I4: the helper stays if its last request ended within the idle window."""
        from app.workers import blip

        env.settings(blip_idle_unload=300)
        _, pid = _warm(env)
        env.clock.advance(100)

        blip.check_idle_unload()

        assert not wait_for(lambda: not is_running(pid), 1.0)

    def test_unload_when_idle_exceeded(self, env):  # noqa: F811
        """SPEC-ADDON-228 I4: the helper exits once the idle time exceeds the timeout, and the call returns at once."""
        from app.workers import blip

        env.settings(blip_idle_unload=300)
        manager, pid = _warm(env)
        env.clock.advance(400)

        _, elapsed = timed(blip.check_idle_unload)

        assert elapsed < 0.1
        assert wait_for(lambda: is_reaped(pid), 10), "the idle helper did not exit"
        assert wait_for(lambda: state_of(manager) == "absent", 5)

    def test_unload_exact_boundary(self, env):  # noqa: F811
        """SPEC-ADDON-228 I4: just under the threshold does not unload."""
        from app.workers import blip

        env.settings(blip_idle_unload=300)
        _, pid = _warm(env)
        env.clock.advance(299)

        blip.check_idle_unload()

        assert not wait_for(lambda: not is_running(pid), 1.0)

    def test_idle_exactly_at_the_timeout_does_not_unload(self, env):  # noqa: F811
        """SPEC-ADDON-229 item 11: 'longer than' is strict."""
        from app.workers import blip

        env.settings(blip_idle_unload=300)
        _, pid = _warm(env)
        env.clock.advance(300)

        blip.check_idle_unload()

        assert not wait_for(lambda: not is_running(pid), 1.0)

    def test_one_second_over_the_timeout_unloads(self, env):  # noqa: F811
        """SPEC-ADDON-229 item 11: the boundary from the other side."""
        from app.workers import blip

        env.settings(blip_idle_unload=300)
        _, pid = _warm(env)
        env.clock.advance(301)

        blip.check_idle_unload()

        assert wait_for(lambda: is_reaped(pid), 10)


@pytest.mark.parametrize("timeout", [1, 60, 300, 3600])
def test_spec_addon_228_i4_the_threshold_is_the_configured_value(env, timeout):  # noqa: F811
    """SPEC-ADDON-228 I4: the idle limit is ``memory.blip_idle_unload``, whatever its value."""
    from app.workers import blip

    env.settings(blip_idle_unload=timeout)
    _, pid = _warm(env)
    env.clock.advance(timeout - 0.5)
    blip.check_idle_unload()
    assert not wait_for(lambda: not is_running(pid), 0.7), f"stopped half a second before {timeout}s"

    env.clock.advance(1.0)
    blip.check_idle_unload()

    assert wait_for(lambda: is_reaped(pid), 10), f"not stopped half a second after {timeout}s"
