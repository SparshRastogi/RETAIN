import math
import random

import numpy as np
import pytest
import torch

import retain.memory.slots as slots_module
from retain.config import config_from_dict
from retain.memory.slots import (
    SlotMemory, apply_write, decide, eviction_order, frames_before, new_bank, prepare_tokens, similarity,
    token_centers,
)
from retain.types import ADD, UPDATE


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def fp16_tokens(n, d, seed):
    """Unit tokens stored in float16, as prepare_tokens makes them."""
    raw = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float16)
    return prepare_tokens(raw, "cpu", torch.float16)


def memory(num_slots=4, theta=0.725, buffer_sec=20.0, gap=1.0):
    cfg = config_from_dict({"memory": {"num_slots": num_slots, "theta": theta, "buffer_sec": buffer_sec,
                                       "observation_gap_sec": gap}})
    return SlotMemory(cfg, 2, "cpu")


def vec(*rows):
    return torch.tensor(rows, dtype=torch.float32).to(torch.float16)


def write(mem, tokens, frame, rows=None):
    n = tokens.shape[0]
    rows = np.arange(n) if rows is None else np.asarray(rows)
    return mem.write(tokens, np.full((n, 2), 0.5, np.float32), frame, np.float32(frame / 5.0), rows)


# ------------------------------------------------------------------------------------------------ tokens

def test_prepare_tokens_normalises_in_float32_then_stores_float16():
    raw = np.random.default_rng(0).standard_normal((5, 8)).astype(np.float16)
    got = prepare_tokens(raw, "cpu", torch.float16)
    want = (torch.from_numpy(raw).float() / torch.from_numpy(raw).float().norm(dim=1, keepdim=True)).half()
    assert got.dtype == torch.float16
    assert torch.equal(got, want)


def test_prepare_tokens_normalises_on_cpu_before_moving_to_device(monkeypatch):
    seen = []
    real = slots_module.F.normalize

    def spy(x, *args, **kwargs):
        seen.append((x.device.type, x.dtype))
        return real(x, *args, **kwargs)

    monkeypatch.setattr(slots_module.F, "normalize", spy)
    raw = np.random.default_rng(1).standard_normal((3, 4)).astype(np.float16)
    got = prepare_tokens(raw, "meta", torch.float16)
    assert seen == [("cpu", torch.float32)]
    assert got.device.type == "meta" and got.dtype == torch.float16


def test_prepare_tokens_rejects_non_finite():
    with pytest.raises(ValueError):
        prepare_tokens(np.array([[np.inf, 1.0]], np.float16), "cpu", torch.float16)


def test_token_centers_flip_yx_and_scale():
    got = token_centers(np.array([[259, 0], [0, 518]], np.int16), 518)
    assert got.dtype == np.float32
    assert got.tolist() == [[0.0, np.float32(259 / 518)], [1.0, 0.0]]


def test_frames_before_is_read_before_write():
    frames = [0, 2, 5, 7, 10]
    assert frames_before(frames, 5) == 2  # the frame at the query frame is not yet written
    assert frames_before(frames, 6) == 3
    assert frames_before(frames, 0) == 0
    assert frames_before(frames, 99) == 5


# ------------------------------------------------------------------------------------------------ decide

def reference_actions(bank, x, theta):
    """The reference rule: logits [skip -2, 20 (c1 - theta), -20 (c1 - theta)], argmax (first index on ties)."""
    sim = similarity(bank, x)
    top = sim.topk(min(2, sim.shape[1]), dim=-1)
    used = bool(bank.used.any())
    c1 = top.values[:, 0] if used else torch.zeros(x.shape[0])
    upd = (20.0 * (c1 - theta)) if used else torch.full_like(c1, -math.inf)
    return torch.stack([torch.full_like(c1, -2.0), upd, -20.0 * (c1 - theta)], dim=-1).argmax(-1)


def test_empty_bank_adds_everything():
    bank = new_bank(4, 2, "cpu")
    actions, nearest, best = decide(bank, vec([1, 0], [1, 0]), 0.725)
    assert actions.tolist() == [ADD, ADD]
    assert nearest.tolist() == [0, 0] and best.tolist() == [0.0, 0.0]


def test_theta_equality_counts_as_update_in_float32():
    bank = new_bank(2, 2, "cpu")
    bank.a[0] = torch.tensor([1.0, 0.0])
    bank.used[0] = True
    theta32 = float(np.float32(0.725))
    below = float(np.nextafter(np.float32(theta32), np.float32(0)))
    for c, want in ((theta32, UPDATE), (below, ADD)):
        # a float32 slot vector whose product with e0 is exactly c
        bank.a[1] = torch.tensor([c, 0.0])
        bank.used[1] = True
        bank.used[0] = False
        x = torch.tensor([[1.0, 0.0]])
        actions, nearest, best = decide(bank, x, 0.725)
        assert float(best[0]) == c
        assert actions.tolist() == [want] == reference_actions(bank, x, 0.725).tolist()


def test_decide_matches_reference_logits_on_random_banks():
    rng = random.Random(0)
    for case in range(30):
        bank = new_bank(6, 4, "cpu")
        used = [j for j in range(6) if rng.random() < 0.6]
        bank.a[used] = unit(torch.randn(len(used), 4, generator=torch.Generator().manual_seed(case)))
        bank.used[used] = True
        x = fp16_tokens(5, 4, case)
        assert torch.equal(decide(bank, x, 0.5)[0], reference_actions(bank, x, 0.5))


def test_nearest_tie_takes_topk_first_index():
    bank = new_bank(3, 2, "cpu")
    bank.a[1] = bank.a[2] = torch.tensor([1.0, 0.0])
    bank.used[1:] = True
    _, nearest, _ = decide(bank, torch.tensor([[1.0, 0.0]]), 0.5)
    want = similarity(bank, torch.tensor([[1.0, 0.0]])).topk(2, dim=-1).indices[:, 0]
    assert nearest.tolist() == want.tolist()


# ------------------------------------------------------------------------------------------------ eviction

def test_eviction_is_oldest_first_and_skips_protected():
    bank = new_bank(4, 2, "cpu")
    bank.used[:] = True
    bank.t_last[:] = torch.tensor([3.0, 1.0, 2.0, 0.0])
    protected = torch.tensor([False, False, False, True])
    assert eviction_order(bank, protected, 2, 4.0).tolist() == [1, 2]
    assert eviction_order(bank, protected, 0, 4.0).numel() == 0
    with pytest.raises(RuntimeError):
        eviction_order(bank, protected, 4, 4.0)


def test_eviction_ties_follow_torch_topk():
    bank = new_bank(6, 2, "cpu")
    bank.used[:] = True
    bank.t_last[:] = torch.tensor([1.0, 1.0, 2.0, 1.0, 1.0, 2.0])
    protected = torch.zeros(6, dtype=torch.bool)
    protected[3] = True
    key = (5.0 * (4.0 - bank.t_last).clamp(min=0).log1p()).masked_fill(protected, -math.inf)
    assert eviction_order(bank, protected, 3, 4.0).tolist() == key[None].topk(3, dim=1).indices[0].tolist()


def test_eviction_key_clamps_future_times():
    bank = new_bank(2, 2, "cpu")
    bank.used[:] = True
    bank.t_last[:] = torch.tensor([9.0, 1.0])  # slot 0 later than now: age 0, never preferred
    assert eviction_order(bank, torch.zeros(2, dtype=torch.bool), 1, 2.0).tolist() == [1]


# ------------------------------------------------------------------------------------------------ apply

def naive_apply(bank, x, t, f, actions, nearest, evict, mu=0.5):
    """Per-slot Python version of the write rule."""
    a, t_last, f_last, t_add = bank.a.clone(), bank.t_last.clone(), bank.f_last.clone(), bank.t_add.clone()
    n_upd, used = bank.n_upd.clone(), bank.used.clone()
    k = used.shape[0]
    for j in range(k):
        toks = [i for i in range(x.shape[0]) if actions[i] == UPDATE and nearest[i] == j]
        if toks:
            a[j] = unit((1 - mu) * a[j] + mu * x[toks].float().mean(0))
            t_last[j], f_last[j], n_upd[j] = t, f, n_upd[j] + len(toks)
    adds = [i for i in range(x.shape[0]) if actions[i] == ADD]
    targets = [j for j in range(k) if not bank.used[j]] + list(evict)
    for i, j in zip(adds, targets):
        a[j], t_last[j], t_add[j], f_last[j], n_upd[j], used[j] = x[i].float(), t, t, f, 1.0, True
    return a, t_last, f_last, t_add, n_upd, used


def test_apply_matches_naive_loop_on_random_streams():
    rng, evictions, updates = random.Random(1), 0, 0
    for case in range(5):
        k = rng.choice([3, 5, 8])
        bank = new_bank(k, 6, "cpu")
        for step in range(15):
            n = rng.randint(0, k)
            x = fp16_tokens(n, 6, 100 * case + step)
            actions, nearest, _ = decide(bank, x, 0.3)
            updated = torch.zeros(k, dtype=torch.bool)
            updated[nearest[actions == UPDATE]] = True
            need = max(0, int((actions == ADD).sum()) - int((~bank.used).sum()))
            evict = eviction_order(bank, updated, need, float(step))
            want = naive_apply(bank, x, float(step), 5 * step, actions, nearest, evict.tolist())
            got, _ = apply_write(bank, x, torch.full((n, 2), 0.5), 5 * step, float(step), actions, nearest, evict, 0.5)
            for g, w in zip((got.a, got.t_last, got.f_last, got.t_add, got.n_upd, got.used), want):
                assert torch.allclose(g.double(), w.double(), atol=1e-6)
            evictions += need
            updates += int((actions == UPDATE).sum())
            bank = got
    assert evictions > 0 and updates > 0


def test_apply_does_not_mutate_the_input_bank():
    bank = new_bank(2, 2, "cpu")
    x = vec([1, 0])
    before = bank.a.clone(), bank.used.clone()
    apply_write(bank, x, torch.zeros(1, 2), 0, 0.0, torch.tensor([ADD]), torch.tensor([0]),
                torch.zeros(0, dtype=torch.long), 0.5)
    assert torch.equal(bank.a, before[0]) and torch.equal(bank.used, before[1])


def test_update_merges_mean_of_tokens_and_counts_tokens():
    mem = memory(num_slots=2, theta=0.5)
    write(mem, vec([1, 0]), 0)
    x = vec([0.6, 0.8], [0.8, 0.6])
    fw = write(mem, x, 2)
    assert fw.actions.tolist() == [UPDATE, UPDATE] and fw.slots.tolist() == [0, 0]
    bank = mem.bank
    want = unit(0.5 * torch.tensor([1.0, 0.0]) + 0.5 * x.float().mean(0))
    assert torch.allclose(bank.a[0], want, atol=1e-7)
    assert float(bank.n_upd[0]) == 3.0  # tokens, not frames
    assert int(bank.f_last[0]) == 2 and float(bank.t_add[0]) == 0.0
    assert not bool(bank.used[1])


def test_add_stores_fp16_rounded_token_without_renormalising():
    mem = memory(num_slots=2)
    x = vec([0.6, 0.8])
    write(mem, x, 0)
    assert torch.equal(mem.bank.a[0], x[0].float())
    assert float(mem.bank.a[0].norm()) != 1.0  # fp16 rounding is kept


def test_same_frame_tokens_do_not_see_each_other():
    mem = memory(num_slots=4)
    fw = write(mem, vec([1, 0], [1, 0]), 0)
    assert fw.actions.tolist() == [ADD, ADD] and fw.slots.tolist() == [0, 1]


def test_free_slots_first_then_eviction_order_and_updated_slots_survive():
    mem = memory(num_slots=3, theta=0.9)
    write(mem, vec([1, 0]), 0)        # slot 0 at t 0.0
    write(mem, vec([0, 1]), 2)        # slot 1 at t 0.4
    fw = write(mem, vec([1, 0], [-1, 0], [-0.6, -0.8]), 5)  # update 0, two ADDs: free slot 2, then evict 1
    assert fw.actions.tolist() == [UPDATE, ADD, ADD]
    assert fw.slots.tolist() == [0, 2, 1] and fw.evicted == (1,)
    assert int(mem.bank.f_last[0]) == 5


def test_more_tokens_than_slots_fails():
    mem = memory(num_slots=2)
    with pytest.raises(ValueError):
        write(mem, vec([1, 0], [0, 1], [1, 1]), 0)


def test_frames_must_increase_and_tokens_must_be_store_dtype():
    mem = memory()
    write(mem, vec([1, 0]), 5)
    with pytest.raises(ValueError):
        write(mem, vec([1, 0]), 5)
    with pytest.raises(ValueError):
        mem.write(torch.tensor([[1.0, 0.0]]), np.zeros((1, 2), np.float32), 7, 1.4, np.array([0]))


def test_empty_frame_changes_nothing():
    mem = memory()
    write(mem, vec([1, 0]), 0)
    before = mem.bank
    fw = write(mem, torch.zeros(0, 2, dtype=torch.float16), 2)
    assert fw.actions.size == 0 and mem.bank is before


def test_centres_mean_on_update_and_token_centre_on_add():
    mem = memory(num_slots=2, theta=0.5)
    mem.write(vec([1, 0]), np.array([[0.2, 0.4]], np.float32), 0, 0.0, np.array([0]))
    mem.write(vec([1, 0], [0.8, 0.6]), np.array([[0.4, 0.4], [0.6, 0.8]], np.float32), 2, 0.4, np.array([1, 2]))
    assert torch.allclose(mem.bank.c_last[0], torch.tensor([0.5, 0.6]))


# ------------------------------------------------------------------------------------------------ observations

def test_gap_rule_is_on_integer_native_frames():
    mem = memory(num_slots=2, theta=0.5)  # g = 1 s = 5 native frames
    write(mem, vec([1, 0]), 0, rows=[10])
    write(mem, vec([1, 0]), 5, rows=[11])      # 5 frames later: continues
    obs = mem.observation(0)
    assert (obs.start_frame, obs.last_frame, obs.n_writes) == (0, 5, 2)
    write(mem, vec([1, 0]), 11, rows=[12])     # 6 frames later: a new observation
    obs = mem.observation(0)
    assert (obs.start_frame, obs.n_writes) == (11, 1)
    assert obs.start_sec == float(np.float32(11 / 5.0)) == obs.last_sec
    assert [w.token_row for w in obs.writes] == [12]


def test_writes_record_rows_and_cosines():
    mem = memory(num_slots=2, theta=0.5)
    write(mem, vec([1, 0]), 0, rows=[7])
    write(mem, vec([0.8, 0.6]), 2, rows=[8])
    first, second = mem.observation(0).writes
    assert (first.frame, first.token_row, first.pre_cos) == (0, 7, None)
    assert first.post_cos == pytest.approx(1.0)
    x, a_prev, a_post = vec([0.8, 0.6])[0].double(), torch.tensor([1.0, 0.0]).double(), mem.bank.a[0].double()
    assert second.token_row == 8
    assert second.pre_cos == pytest.approx(float(x @ a_prev / x.norm()), abs=1e-12)
    assert second.post_cos == pytest.approx(float(x @ a_post / (x.norm() * a_post.norm())), abs=1e-12)


def test_update_writer_is_token_closest_after_write_first_on_ties():
    mem = memory(num_slots=3, theta=0.5)
    write(mem, vec([1, 0]), 0)
    write(mem, vec([0.6, 0.8], [1, 0], [1, 0]), 2, rows=[20, 21, 22])
    assert mem.observation(0).writes[-1].token_row == 21


def test_duplicate_add_tokens_attribute_to_first_row():
    mem = memory(num_slots=2)
    write(mem, vec([1, 0], [1, 0]), 0, rows=[30, 31])
    assert mem.observation(0).writes[0].token_row == 30
    assert mem.observation(1).writes[0].token_row == 30  # the reference attribution by vector equality


def test_writes_are_pruned_to_the_buffer_but_counted():
    mem = memory(num_slots=1, theta=0.5, buffer_sec=1.0, gap=1.0)  # horizon 5 native frames
    for i, f in enumerate([0, 2, 5, 7, 10]):
        write(mem, vec([1, 0]), f, rows=[i])
    obs = mem.observation(0)
    assert [w.frame for w in obs.writes] == [7, 10]  # frames > 10 - 5
    assert obs.n_writes == 5 and obs.start_frame == 0


def test_evicted_slot_starts_a_new_observation():
    mem = memory(num_slots=1, theta=0.9)
    write(mem, vec([1, 0]), 0, rows=[0])
    write(mem, vec([1, 0]), 2, rows=[1])
    fw = write(mem, vec([0, 1]), 5, rows=[2])
    assert fw.evicted == (0,)
    obs = mem.observation(0)
    assert (obs.start_frame, obs.n_writes, obs.writes[0].pre_cos) == (5, 1, None)


def test_observation_of_unused_slot_fails():
    with pytest.raises(ValueError):
        memory().observation(0)


def test_slots_used():
    mem = memory(num_slots=4)
    write(mem, vec([1, 0], [0, 1]), 0)
    assert mem.slots_used() == 2


def test_update_writer_takes_first_of_identical_tokens():
    import torch
    from retain.memory.slots import update_writer

    xs = torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.3, 0.4], [0.6, 0.8]])
    cand = torch.tensor([False, True, True, True])
    # rows 1 and 3 are identical; fp32 rounding may rank the later copy one ULP higher
    cos = torch.tensor([0.0, 0.99, 0.5, torch.nextafter(torch.tensor(0.99), torch.tensor(2.0)).item()])
    assert update_writer(cos, cand, xs) == 1


def test_update_writer_keeps_the_best_distinct_token():
    import torch
    from retain.memory.slots import update_writer

    xs = torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.8, 0.6]])
    cand = torch.tensor([True, True, True])
    cos = torch.tensor([0.2, 0.7, 0.9])
    assert update_writer(cos, cand, xs) == 2
    assert update_writer(torch.tensor([0.9, 0.9, 0.1]), cand, xs) == 0   # distinct tokens: first row on exact ties
