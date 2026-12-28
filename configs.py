"""Settings per dataset."""


def _view(power, alpha, beta, gamma):
    return dict(power=power, alpha=alpha, beta=beta, gamma=gamma)


CONFIGS = {
    "uwave": dict(
        train=dict(width=64, layer_norm=False, versions=8, temperature=0.2, dropout=0.3, schedule="onecycle", lr=1e-3),
        encoder_view=_view(1, 0.03, 1, 0), n_kernels=4000, kernel_view=_view(0.5, 0.3, 1, 1), weight=0.5),
    "har": dict(
        train=dict(width=64, layer_norm=False, versions=8, temperature=0.1, dropout=0.3, schedule="onecycle", lr=1e-3),
        encoder_view=_view(1, 0.003, 1, 0), n_kernels=4000, kernel_view=_view(1, 0.1, 1, 1), weight=4),
    "dsa": dict(
        train=dict(width=128, layer_norm=True, versions=4, temperature=0.5, dropout=0.1, schedule="step", lr=5e-4),
        encoder_view=_view(1, 0.03, 0.7, 0), n_kernels=2000, kernel_view=_view(1, 0.1, 1, 1), weight=0.5),
    "wisdm": dict(
        train=dict(width=128, layer_norm=False, versions=4, temperature=0.2, dropout=0.5, schedule="onecycle", lr=5e-4),
        encoder_view=_view(1, 0.0003, 0.7, 1), n_kernels=4000, kernel_view=_view(0.5, 0.01, 0.7, 1), weight=0.5),
    "grabmyo": dict(
        train=dict(width=128, layer_norm=True, versions=8, temperature=0.2, dropout=0.3, schedule="onecycle", lr=1e-3),
        encoder_view=_view(0.5, 0.0003, 0.7, 0), n_kernels=4000, kernel_view=_view(0.5, 0.01, 1, 1), weight=1),
}


# Appendix comparison. These settings were selected on the released windows.
GRABMYO_TSCIL = dict(
    train=dict(CONFIGS["grabmyo"]["train"], layer_norm=False),
    encoder_view=_view(0.5, 0.0003, 0.7, 1), include_std=True,
    n_kernels=4000, kernel_view=_view(0.5, 0.01, 1, 1), weight=4,
)
