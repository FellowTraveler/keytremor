import numpy as np
import torch

from keytremor.models import adapt, cnn, nets


def bn_means(net):
    return [m.running_mean.clone() for m in net.modules() if isinstance(m, torch.nn.BatchNorm1d)]


def test_adabn_reestimates_statistics_and_leaves_the_original_alone():
    torch.manual_seed(0)
    net = nets.build("rescnn", 6).eval()
    before = bn_means(net)
    xt = 3.0 + torch.randn(300, 6, 104)  # a "new surface": shifted input statistics
    out = adapt.adapted(net, xt)
    assert all(torch.equal(a, b) for a, b in zip(before, bn_means(net)))
    first = next(m for m in out.modules() if isinstance(m, torch.nn.BatchNorm1d))
    assert not first.training and first.num_batches_tracked > 0
    assert not torch.allclose(bn_means(out)[0], before[0])


def test_cnn_adapts_only_on_a_whole_session():
    torch.manual_seed(0)
    m = cnn.CNN(arch="rescnn", device="cpu", adapt=True)
    m.nets, m.scale = [nets.build("rescnn", 6).eval()], np.ones(6, np.float32)
    plain = cnn.CNN(arch="rescnn", device="cpu")
    plain.nets, plain.scale = m.nets, m.scale
    rng = np.random.default_rng(0)
    few = (2.0 + rng.standard_normal((cnn.ADAPT_MIN - 1, 104, 6))).astype(np.float32)
    many = (2.0 + rng.standard_normal((cnn.ADAPT_MIN, 104, 6))).astype(np.float32)
    assert np.allclose(m.predict_proba(few), plain.predict_proba(few))
    assert not np.allclose(m.predict_proba(many), plain.predict_proba(many))
    assert np.allclose(m.predict_proba(many).sum(axis=1), 1)
