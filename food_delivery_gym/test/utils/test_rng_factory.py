import numpy as np

from food_delivery_gym.main.utils.rng_factory import RngFactory


def test_next_n_matches_repeated_next():
    seed = 101010
    n = 12
    sequential = RngFactory(seed=seed)
    batched = RngFactory(seed=seed)

    draws_seq = [rng.random(5) for rng in (sequential.next() for _ in range(n))]
    draws_batch = [rng.random(5) for rng in batched.next_n(n)]

    assert len(draws_batch) == n
    for a, b in zip(draws_seq, draws_batch):
        np.testing.assert_array_equal(a, b)

    # Estado da fábrica após o lote: o próximo filho também coincide.
    np.testing.assert_array_equal(sequential.next().random(3), batched.next().random(3))


def test_next_n_zero_and_one():
    factory = RngFactory(seed=7)
    assert factory.next_n(0) == []
    only = factory.next_n(1)
    assert len(only) == 1
    assert only[0].random() >= 0.0
