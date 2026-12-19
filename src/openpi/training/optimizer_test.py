"""Regression tests for extending a 30k AdamW run without resetting its count."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest

from openpi.training import optimizer


def test_resume_cosine_boundaries():
    original = optimizer.CosineDecaySchedule()
    extended = optimizer.ResumeCosineDecaySchedule(original).create()
    for step in (0, 1_000, 15_000, 29_999):
        assert extended(step) == pytest.approx(float(original.create()(step)))
    for step, lr in [(30_000, 2.5e-6), (32_500, 6.25e-6), (35_000, 1e-5), (167_500, 5.25e-6), (300_000, 5e-7)]:
        assert extended(step) == pytest.approx(lr)
    assert original == optimizer.CosineDecaySchedule(1_000, 2.5e-5, 30_000, 2.5e-6)


@pytest.mark.parametrize("step", [30_000, 80_000])
def test_restore_adamw_count_and_moments(tmp_path, step):
    original = optimizer.CosineDecaySchedule()
    extended = optimizer.ResumeCosineDecaySchedule(original)
    previous = original if step == 30_000 else extended
    tx = optimizer.AdamW().create(previous.create())
    params = jnp.array([1.0])
    _, state = tx.update(params, tx.init(params), params)
    state = optax.tree_utils.tree_set(state, count=jnp.int32(step))
    resumed = optimizer.AdamW().create(extended.create())
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(tmp_path / "state", state)
        restored = checkpointer.restore(tmp_path / "state", item=resumed.init(params))
    for before, after in zip(jax.tree.leaves(state), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(before, after)
    updates, _ = resumed.update(params, restored, params)
    unit_updates, _ = optimizer.AdamW().create(optax.constant_schedule(1.0)).update(params, state, params)
    np.testing.assert_allclose(updates, unit_updates * extended.create()(step), rtol=1e-6)
