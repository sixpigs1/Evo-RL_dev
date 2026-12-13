from types import SimpleNamespace

import pytest
import torch

from lerobot.utils.train_utils import load_training_state, save_checkpoint


@pytest.mark.parametrize("include_state", [True, False])
def test_value_checkpoint_can_save_resume_state(tmp_path, include_state):
    def save_model_files(directory):
        directory.mkdir(parents=True, exist_ok=True)

    model = torch.nn.Linear(2, 1)
    model.save_pretrained = save_model_files
    cfg = SimpleNamespace(peft=None, save_pretrained=save_model_files)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()

    save_checkpoint(tmp_path, 3, cfg, model, optimizer, scheduler, include_training_state=include_state)
    assert (tmp_path / "pretrained_model").is_dir()
    if not include_state:
        with pytest.raises(NotADirectoryError, match="training_state"):
            load_training_state(tmp_path, optimizer, scheduler)
        return

    resumed_optimizer = torch.optim.AdamW(model.parameters(), lr=1.0)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=1, gamma=0.5)
    step, resumed_optimizer, resumed_scheduler = load_training_state(
        tmp_path, resumed_optimizer, resumed_scheduler
    )
    assert step == 3
    assert resumed_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    assert resumed_optimizer.state
    assert resumed_scheduler.state_dict() == scheduler.state_dict()
