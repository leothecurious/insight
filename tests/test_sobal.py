import torch

from insight.models.sobal import GRUPredictor, MeNet5, SobalWM

B, T, A, D = 3, 4, 2, 8


def test_sobal_rollout_starts_from_the_first_embedding_and_steps_the_gru_in_action_order():
    """A rollout that misaligned actions with steps, or that started the GRU from something other than the
    first frame's embedding, would still train; nothing but this test would show it."""
    torch.manual_seed(0)
    model = SobalWM(
        encoder=MeNet5(in_channels=3, width=1, embed_dim=D),
        predictor=GRUPredictor(action_dim=A, embed_dim=D),
        action_encoder=torch.nn.Identity(),
    ).eval()
    pixels, actions = torch.randn(B, T, 3, 28, 28), torch.randn(B, T, A)
    first = model.encode({"pixels": pixels[:, :1]})["emb"]

    predicted = model.rollout({"pixels": pixels[:, None, :1]}, actions[:, None])["predicted_emb"]

    # Their formulation (models.py:478-493): one nn.GRU over the actions, started at the first embedding.
    gru = torch.nn.GRU(A, D)
    gru.load_state_dict({f"{k}_l0": v for k, v in model.predictor.cell.state_dict().items()})
    with torch.no_grad():
        expected = gru(actions.transpose(0, 1), first[:, 0][None])[0]
    torch.testing.assert_close(predicted[:, 0, 0], first[:, 0])
    torch.testing.assert_close(predicted[:, 0, 1:], expected.transpose(0, 1))
